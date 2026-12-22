"""Phase 0 migration, safety gating, relocalization, gesture, Brain budget & Gateway regression tests."""
from __future__ import annotations

import asyncio
import base64
import importlib.util
import io
import json
import math
from pathlib import Path
from types import SimpleNamespace as NS
from unittest.mock import patch

import pytest
import yaml

ROOT = Path(__file__).resolve().parents[1]


def _has_module(name: str) -> bool:
    try:
        return importlib.util.find_spec(name) is not None
    except Exception:
        return False


# ---------------------------------------------------------------------------
# 1. Audio destination allowlist + HTTP 403
# ---------------------------------------------------------------------------

def test_audio_destination_allowlist_and_http_403(monkeypatch: pytest.MonkeyPatch) -> None:
    if not _has_module("web_console.voice_session"):
        pytest.skip("web_console not available")
    from web_console.voice_session import check_audio_destination

    monkeypatch.delenv("X2_AUDIO_WORKSTATION_IP", raising=False)
    monkeypatch.delenv("WORKSTATION_IP", raising=False)

    # Allowed under migrated workstation default (192.168.1.105) + loopback + robot (.200)
    for ok_url in (
        "http://192.168.1.105:8100/v1/audio/interact",
        "http://127.0.0.1:8100/v1/audio/interact",
        "http://localhost:8100/v1/audio/interact",
        "http://[::1]:8100/v1/audio/interact",
        "http://192.168.1.200:8100/v1/audio/interact",
    ):
        check_audio_destination(ok_url)

    # Rejected: legacy .29, arbitrary LAN IP, public domain, userinfo spoof, bad scheme
    for bad_url in (
        "http://192.168.1.29:8100/v1/audio/interact",
        "http://192.168.1.50:8100/v1/audio/interact",
        "https://evil.example.com:8100/v1/audio/interact",
        "http://127.0.0.1@evil.example.com:8100/v1/audio/interact",
        "file:///etc/passwd",
        "ftp://192.168.1.105/a.wav",
    ):
        with pytest.raises(ValueError):
            check_audio_destination(bad_url)

    if _has_module("flask"):
        from web_console import flask_app as fa

        orig_url = fa.bridge.brain_server_url
        fa.bridge.brain_server_url = "http://192.168.1.29:8100"
        try:
            with fa.flask_app.test_client() as client:
                r = client.post(
                    "/api/audio/interact",
                    data={"audio": (io.BytesIO(b"RIFF0000"), "test.wav"), "audio_source": "onboard_mic"},
                    content_type="multipart/form-data",
                )
                assert r.status_code == 403
        finally:
            fa.bridge.brain_server_url = orig_url


# ---------------------------------------------------------------------------
# 2. CameraInfo intrinsics parsing (ndarray & malformed inputs) + Nav2SafetyGate
# ---------------------------------------------------------------------------

def test_camera_info_intrinsics_ndarray_and_malformed_inputs() -> None:
    np = pytest.importorskip("numpy")
    from agibot_x2_hal.lidar_safety import parse_camera_info_intrinsics

    # Real ROS 2 CameraInfo.k is numpy.ndarray shape (9,)
    k_np = np.array([346.3, 0.0, 317.8, 0.0, 461.6, 241.1, 0.0, 0.0, 1.0], dtype=np.float64)
    intr, reason = parse_camera_info_intrinsics(NS(k=k_np, width=640, height=480))
    assert reason == "ok" and intr == pytest.approx((346.3, 461.6, 317.8, 241.1, 640, 480))

    # Python list works
    intr_list, reason_list = parse_camera_info_intrinsics(NS(k=k_np.tolist(), width=640, height=480))
    assert reason_list == "ok" and intr_list is not None

    # Repeated malformed inputs never raise ValueError/TypeError
    bad_cases = [
        None,
        NS(k=None, width=640, height=480),
        NS(k=np.array([]), width=640, height=480),
        NS(k=[300.0, 0.0, 320.0, 0.0, 300.0], width=640, height=480),
        NS(k=[float("nan"), 0.0, 320.0, 0.0, 300.0, 240.0, 0.0, 0.0, 1.0], width=640, height=480),
        NS(k=[float("inf"), 0.0, 320.0, 0.0, 300.0, 240.0, 0.0, 0.0, 1.0], width=640, height=480),
        NS(k=[0.0, 0.0, 320.0, 0.0, 300.0, 240.0, 0.0, 0.0, 1.0], width=640, height=480),
        NS(k=[-10.0, 0.0, 320.0, 0.0, 300.0, 240.0, 0.0, 0.0, 1.0], width=640, height=480),
        NS(k=k_np, width=0, height=480),
        NS(k=k_np, width=640, height=8),
    ]
    for case in bad_cases:
        out, err = parse_camera_info_intrinsics(case)
        assert out is None
        assert err != "ok"


def test_nav2_safety_gate_fail_closed_staleness_and_recovery() -> None:
    from agibot_x2_hal.nav2_cmd_vel_bridge import Nav2SafetyGate

    gate = Nav2SafetyGate()
    t = 1000.0
    gate.update_safety_state(estop=False, enable_locomotion=True, now_mono=t)
    gate.update_mc_state("LOCOMOTION_DEFAULT", 300, now_mono=t)
    gate.update_lidar_observation(None, valid=True, left_m=1.2, right_m=1.2, now_mono=t)
    gate.update_rgbd_observation(None, valid=True, now_mono=t)
    gate.note_cmd_received(t)

    # Valid clear path -> allowed
    res_ok = gate.filter_twist(0.3, 0.1, 0.2, t + 0.05)
    assert res_ok[:3] == pytest.approx((0.3, 0.1, 0.2))
    assert res_ok[3] == "ok"

    # Invalid CameraInfo -> RGB-D unhealthy -> forward blocked, backup still allowed
    gate.set_depth_info_status(False, "non_finite_intrinsics")
    vx, _, wz, rsn = gate.filter_twist(0.25, 0.0, 0.2, t + 0.10)
    assert vx == 0.0 and rsn.startswith("depth_info_invalid")
    assert wz == pytest.approx(0.2)

    # Recover valid CameraInfo + fresh RGB-D -> forward restored
    gate.set_depth_info_status(True, "ok")
    gate.update_rgbd_observation(None, valid=True, now_mono=t + 0.12)
    assert gate.filter_twist(0.25, 0.0, 0.0, t + 0.15)[3] == "ok"

    # Lateral hard brake on E1R side clearance < 0.35m
    gate.update_lidar_observation(1.5, valid=True, left_m=0.25, right_m=1.5, now_mono=t + 0.20)
    gate.note_cmd_received(t + 0.20)
    vx_l, vy_l, _, r_l = gate.filter_twist(0.1, 0.15, 0.0, t + 0.22)
    assert vy_l == 0.0 and r_l == "hard_brake_lateral"

    # Stale LiDAR (> 2.0s) fails closed on translation (both forward & reverse) while capping spin
    gate.update_rgbd_observation(None, valid=True, now_mono=t + 2.5)
    gate.update_safety_state(estop=False, enable_locomotion=True, now_mono=t + 2.5)
    gate.update_mc_state("LOCOMOTION_DEFAULT", 300, now_mono=t + 2.5)
    gate.note_cmd_received(t + 2.5)
    assert gate.filter_twist(0.3, 0.1, 0.0, t + 2.55)[:2] == (0.0, 0.0)
    assert gate.filter_twist(0.3, 0.1, 0.0, t + 2.55)[3] == "lidar_stale"
    l_rev = gate.filter_twist(-0.1, 0.0, 0.5, t + 2.55)
    assert l_rev[:3] == pytest.approx((0.0, 0.0, 0.25)) and l_rev[3] == "lidar_stale"

    # Stale safety_state (> 3.0s) fails closed completely
    gate.note_cmd_received(t + 6.0)
    assert gate.filter_twist(0.0, 0.0, 0.2, t + 6.0) == (0.0, 0.0, 0.0, "safety_state_stale")


# ---------------------------------------------------------------------------
# 3. Nav2 params, launch remapping & atomic keepout map export
# ---------------------------------------------------------------------------

def test_nav2_voxel_remap_and_atomic_map_export(tmp_path: Path) -> None:
    params = yaml.safe_load((ROOT / "ros2_ws/src/tour_guide_bringup/config/nav2_x2_params.yaml").read_text("utf-8"))
    vl = params["local_costmap"]["local_costmap"]["ros__parameters"]["voxel_layer"]
    assert int(vl["z_voxels"]) <= 16
    assert float(vl["origin_z"]) + float(vl["z_resolution"]) * int(vl["z_voxels"]) >= float(vl["max_obstacle_height"])

    launch_txt = (ROOT / "ros2_ws/src/tour_guide_bringup/launch/nav2_x2.launch.py").read_text("utf-8")
    assert 'remappings=[("/cmd_vel_nav", "/cmd_vel")]' in launch_txt

    from tour_guide_bringup.nav2_map_export import export_nav2_maps, resolve_active_map_dir

    # Read-only resolve against active config works
    map_dir, scene_yaml, meta = resolve_active_map_dir(ROOT)
    assert map_dir.is_dir() and scene_yaml.is_file()
    assert meta.get("active_map_name")

    # Atomic export on synthetic map + footprint_bounds keepout
    src_map = tmp_path / "map_src"
    src_map.mkdir()
    src_map.joinpath("map.pgm").write_bytes(b"P5\n20 20\n255\n" + bytes([254] * 400))
    src_map.joinpath("meta.json").write_text(json.dumps({"resolution": 0.1, "origin": [0.0, 0.0, 0.0]}), encoding="utf-8")
    sc_yaml = tmp_path / "scene.yaml"
    sc_yaml.write_text(
        yaml.safe_dump({"devices": {"d1": {"footprint_bounds": [0.3, 0.3, 0.9, 0.9]}}}),
        encoding="utf-8",
    )
    out_dir = tmp_path / "nav2_out"
    res = export_nav2_maps(src_map, sc_yaml, out_dir)
    assert res["keepout_polygons"] == 1 and res["keepout_cells"] > 0
    assert "free_thresh: 0.15" in (out_dir / "map.yaml").read_text("utf-8")


# ---------------------------------------------------------------------------
# 4. PriorReloc tilted/flat/wall-only/sparse/outlier & generation checks
# ---------------------------------------------------------------------------

def test_prior_reloc_ground_credibility_and_tilted_large_yaw() -> None:
    np = pytest.importorskip("numpy")
    pytest.importorskip("scipy.spatial")
    from tour_guide_bringup.prior_reloc import (
        GlobalRelocIndex,
        _fit_ground_plane_checked,
        make_se3_xy_yaw,
        relocalize_global_2d_3d,
        se3_to_xyzyaw,
    )

    # 1) Wall-only cloud -> NOT ground-plane reliable (no bogus tilt)
    wall_pts = np.vstack([
        np.array([[t, 0.0, 0.8] for t in np.linspace(0, 8, 50)]),
        np.array([[t, 0.0, 1.3] for t in np.linspace(0, 8, 50)]),
        np.array([[0.0, t, 0.8] for t in np.linspace(0, 6, 40)]),
        np.array([[0.0, t, 1.3] for t in np.linspace(0, 6, 40)]),
    ])
    _pl, reliable, _m = _fit_ground_plane_checked(wall_pts)
    assert reliable is False

    # 2) Tilted indoor cloud (1.8 deg slope) + 135 deg yaw relocalization
    xs = np.linspace(-5.0, 9.0, 29)
    ys = np.linspace(-4.0, 4.0, 17)
    floor = np.array([[x, y, 0.032 * x - 0.50] for x in xs for y in ys], dtype=np.float64)
    walls = np.vstack([
        np.array([[x, 3.8, 0.032 * x - 0.50 + z] for x in xs for z in (0.4, 0.9, 1.4)]),
        np.array([[x, -3.8, 0.032 * x - 0.50 + z] for x in xs for z in (0.4, 0.9, 1.4)]),
        np.array([[8.8, y, 0.032 * 8.8 - 0.50 + z] for y in ys for z in (0.4, 0.9, 1.4)]),
    ])
    # Add sparse high outlier points
    outliers = np.array([[1.0, 1.0, 3.2], [-2.0, 2.0, -2.5]], dtype=np.float64)
    tilted_map = np.vstack([floor, walls, outliers])
    idx = GlobalRelocIndex(tilted_map, resolution=0.25)
    assert idx.ground_plane_reliable is True
    assert abs(idx.ground_plane[0] - 0.032) < 0.008

    true_yaw = math.radians(135.0)
    T_true = make_se3_xy_yaw(1.8, -1.2, 0.50, true_yaw)
    T_inv = np.linalg.inv(T_true)
    # Level horizontal scan at odom frame (z_floor = -0.50 in map at x=0 -> z_odom = -1.0)
    scan_level = np.vstack([
        np.array([[x, y, 0.032 * x - 0.50] for x in np.linspace(-2.0, 7.0, 19) for y in np.linspace(-3.0, 3.0, 13)]),
        np.array([[x, 3.8, 0.032 * x - 0.50 + z] for x in np.linspace(-2.0, 7.0, 19) for z in (0.4, 0.9, 1.4)]),
        np.array([[8.8, y, 0.032 * 8.8 - 0.50 + z] for y in np.linspace(-3.0, 3.0, 13) for z in (0.4, 0.9, 1.4)]),
    ])
    scan_odom = scan_level @ T_inv[:3, :3].T + T_inv[:3, 3]
    res = relocalize_global_2d_3d(
        scan_odom,
        tilted_map,
        (0.0, 0.0, 0.0, 0.0),
        global_index=idx,
        local_xy_radius_m=2.5,
        full_map_fallback=True,
    )
    assert res.converged and res.inlier_ratio >= 0.80
    ex, ey, _ez, eyaw = se3_to_xyzyaw(res.T_map_from_odom)
    assert abs(ex - 1.8) < 0.20 and abs(ey - (-1.2)) < 0.20
    yaw_err = math.degrees(abs(math.atan2(math.sin(eyaw - true_yaw), math.cos(eyaw - true_yaw))))
    assert yaw_err < 5.0


# ---------------------------------------------------------------------------
# 5. Gesture fallback explicit vs accompaniment / IN_MANUAL / generation cancel
# ---------------------------------------------------------------------------

def test_gesture_fallback_policy_explicit_vs_accompaniment_and_manual_abort() -> None:
    from agibot_x2_hal.aimdk_x2_hal import AimDKX2HAL

    def _mk_hal_with_results(states):
        hal = AimDKX2HAL(enable_gestures=True)
        tried = []
        seq_iter = iter(states)

        class _FakeClient:
            def service_is_ready(self):
                return True

            def call_async(self, req):
                tried.append((int(req.area.value), int(req.motion.value)))
                st = next(seq_iter, 2)

                class _F:
                    def add_done_callback(self, fn):
                        fn(self)

                    def result(self):
                        return NS(
                            response=NS(
                                header=NS(code=0, message=""),
                                state=NS(value=st),
                                task_id=101,
                            )
                        )

                return _F()

        hal._srv_types = {"SetMcPresetMotion": NS(Request=lambda **kw: NS(**kw))}
        hal._msg_types = {
            "RequestHeader": lambda: NS(),
            "McControlArea": lambda value=0: NS(value=value),
            "McPresetMotion": lambda value=0: NS(value=value),
        }
        hal._srvs = {"set_preset_motion": _FakeClient()}
        return hal, tried

    # Speaking accompaniment (playback_epoch != None) stays tightly capped (primary + 2 fallbacks)
    hal_acc, tried_acc = _mk_hal_with_results([2, 2, 2, 2, 2])
    hal_acc._playback_epoch = 1
    hal_acc._dispatch_preset_motion_rpc(
        "gentle_yield", 11, 3007, allow_fallback=True, playback_epoch=1, try_tag_fallback=True
    )
    assert tried_acc == [(11, 3007), (3, 3007), (2, 3007)]

    # IN_MANUAL (state=6) aborts immediately with no fallback retries
    hal_man, tried_man = _mk_hal_with_results([6, 2, 2])
    hal_man._dispatch_preset_motion_rpc("bow_farewell", 11, 3001, allow_fallback=True)
    assert tried_man == [(11, 3001)]


# ---------------------------------------------------------------------------
# 6. Brain health strictness & 8192 context budget controller
# ---------------------------------------------------------------------------

def test_brain_health_strict_and_prompt_budget_8192(monkeypatch: pytest.MonkeyPatch) -> None:
    if not _has_module("brain_server"):
        pytest.skip("brain_server not available")
    monkeypatch.setenv("LLAMA_SERVER_URL", "http://127.0.0.1:1/v1")
    from brain_server.adapters.local_omni import LocalOmniAdapter
    from brain_server.adapters.prompt_builder import build_llm_messages, get_last_prompt_budget
    from brain_server.rag_engine import GroundedRAGEngine, RetrievalHit
    from brain_server.schemas import BrainRequest, VisionFrame

    rag = GroundedRAGEngine()
    adapter = LocalOmniAdapter(
        config={
            "active_profile": "modular_bonsai_27b_nothink",
            "allow_mock_when_unloaded": True,
            "profiles": {"modular_bonsai_27b_nothink": {"runtime": "llama_cpp_openai", "endpoint_url": "http://127.0.0.1:1/v1"}},
        },
        rag_engine=rag,
    )
    h = asyncio.run(adapter.health())
    assert h.healthy is False
    assert h.mode == "rag_dry_run"
    assert h.degraded is True

    # Build a 3-image + huge history + huge RAG request and confirm total_est <= 8192 - 512 - 900
    PIL_Image = pytest.importorskip("PIL.Image")
    buf = io.BytesIO()
    PIL_Image.new("RGB", (1280, 720), (80, 120, 160)).save(buf, format="JPEG")
    big_b64 = base64.b64encode(buf.getvalue()).decode("ascii")

    frames = [VisionFrame(timestamp_s=1.0, frame_id=f"f{i}", image_b64=big_b64, camera_id=cam)
              for i, cam in enumerate(("rgb_front", "rgbd_head", "rgb_rear"))]
    huge_hist = [{"role": "user" if i % 2 == 0 else "assistant", "content": "历史记录内容测试" * 80} for i in range(6)]
    huge_hits = [RetrievalHit(chunk_id=f"c{i}", title=f"t{i}", room_id="1801", poi_id="p1", audience_level="standard",
                              text="知识库长文本" * 200, score=0.9) for i in range(6)]
    req = BrainRequest(query_text="左前方和右前方分别是什么设备？", conversation_history=huge_hist)

    msgs = build_llm_messages(request=req, frames=frames, rag_hits=huge_hits, scene_ctx="18F")
    budget = get_last_prompt_budget()
    assert budget["total_est"] <= budget["ctx_limit"] - budget["reserved_output_tokens"] - budget["tools_est"]
    assert "严禁" in msgs[0]["content"] or "规则" in msgs[0]["content"]


# ---------------------------------------------------------------------------
# 7. Gateway identity & direct_console distinction
# ---------------------------------------------------------------------------

def test_gateway_and_direct_console_identity() -> None:
    if not (_has_module("flask") and _has_module("web_console.server_gateway")):
        pytest.skip("flask/web_console not available")
    from web_console import flask_app as fa
    from web_console.server_gateway import create_gateway_app

    gw = create_gateway_app(robot_url="", enable_auto_discover=False)
    with gw.test_client() as c:
        info = c.get("/api/gateway/info").get_json()
        assert info["service"] == "agibot_web_gateway"
        assert info["gateway_mode"] == "server_proxy"
        hlth = c.get("/health").get_json()
        assert hlth["ok"] is True and hlth["gateway_mode"] == "server_proxy"

    with fa.flask_app.test_client() as c2:
        info2 = c2.get("/api/gateway/info").get_json()
        assert info2["service"] == "agibot_web_console"
        assert info2["gateway_mode"] == "direct_console"


def test_speech_service_encode_wav_b64_stdlib_no_torchcodec() -> None:
    if not (_has_module("brain_server") and _has_module("fastapi")):
        pytest.skip("brain_server/fastapi not available")
    import numpy as np
    import wave
    from brain_server.speech_service import SpeechRuntime

    arr_mono = np.sin(np.linspace(0.0, 20.0, 2400, dtype=np.float32)).reshape(1, 2400)
    b64 = SpeechRuntime._encode_wav_b64(arr_mono, 24000)
    raw = base64.b64decode(b64)
    with wave.open(io.BytesIO(raw), "rb") as wf:
        assert wf.getnchannels() == 1
        assert wf.getsampwidth() == 2
        assert wf.getframerate() == 24000
        assert wf.getnframes() == 2400
    if _has_module("torch"):
        import torch
        b64_t = SpeechRuntime._encode_wav_b64(torch.zeros(1, 1600, dtype=torch.float32), 16000)
        with wave.open(io.BytesIO(base64.b64decode(b64_t)), "rb") as wf2:
            assert wf2.getframerate() == 16000 and wf2.getnframes() == 1600


def test_r2_audited_safety_bugs_and_nav_chain() -> None:
    import numpy as np
    from types import SimpleNamespace as NS
    from agibot_x2_hal.lidar_safety import evaluate_head_depth_safety
    from agibot_x2_hal.nav2_cmd_vel_bridge import Nav2SafetyGate, parse_aimdk_lease_response

    # Bug 1: all-zero 640x480 16UC1 depth image MUST be marked invalid (never rgbd_fresh=True)
    ev: dict = {}
    dist_z, pts_z = evaluate_head_depth_safety(np.zeros((480, 640), dtype=np.uint16), evidence=ev)
    assert dist_z is None and len(pts_z) == 0
    assert ev["valid_depth"] is False and ev["error"] == "no_valid_depth"

    # Sparse noise (25 valid pixels out of 19200 sampled) also rejected
    noisy = np.zeros((480, 640), dtype=np.uint16)
    noisy[0:20:4, 0:20:4] = 1200
    ev_n: dict = {}
    evaluate_head_depth_safety(noisy, evidence=ev_n)
    assert ev_n["valid_depth"] is False

    # Bug 2: dual-sensor failure zeros ALL velocities including reverse & spin
    gate = Nav2SafetyGate(require_depth_info=True, require_lease=True, require_active_nav_task=True)
    t0 = 100.0
    w0 = 1_790_000_000.0
    ok_p, r_p = gate.apply_safety_gate_payload(
        {
            "schema_version": 2,
            "publisher_id": "hal_1",
            "seq": 1,
            "ts": w0,
            "estop": False,
            "enable_locomotion": True,
            "nav_active": True,
            "nav_task_id": "nav_1",
            "nav_backend": "nav2",
            "max_speed_mps": 0.15,
        },
        now_mono=t0,
        now_wall=w0,
    )
    assert ok_p is True and r_p == "ok"
    gate.update_mc_state("LOCOMOTION_DEFAULT", 300, now_mono=t0)
    gate.note_cmd_received(t0)
    assert gate.filter_twist(-0.1, 0.0, 0.2, t0 + 0.05) == (0.0, 0.0, 0.0, "safety_sensors_stale")

    # Bug 3: empty {} / missing-bool / stale-ts payloads after 15s CANNOT renew expired permission
    assert gate.apply_safety_gate_payload({}, now_mono=t0 + 15.0, now_wall=w0 + 15.0)[0] is False
    assert gate.apply_safety_gate_payload({"estop": False}, now_mono=t0 + 15.0, now_wall=w0 + 15.0)[0] is False
    assert gate.apply_safety_gate_payload({"estop": 0, "enable_locomotion": 1, "ts": w0 + 15.0}, now_mono=t0 + 15.0, now_wall=w0 + 15.0)[0] is False
    assert gate.apply_safety_gate_payload({"estop": False, "enable_locomotion": True, "ts": w0 - 10.0}, now_mono=t0 + 15.0, now_wall=w0 + 15.0)[0] is False
    assert gate.update_safety_state(now_mono=t0 + 15.0) is False
    assert gate.filter_twist(0.1, 0.0, 0.0, t0 + 15.0)[3] == "safety_state_stale"

    # Re-enable fresh valid safety + valid CameraInfo + sensors -> wants_motion=True BEFORE lease (no deadlock)
    t1 = t0 + 16.0
    w1 = w0 + 16.0
    assert gate.apply_safety_gate_payload(
        {
            "publisher_id": "hal_1",
            "seq": 2,
            "ts": w1,
            "estop": False,
            "enable_locomotion": True,
            "nav_active": True,
            "nav_task_id": "nav_2",
            "nav_backend": "nav2",
            "max_speed_mps": 0.15,
        },
        now_mono=t1,
        now_wall=w1,
    )[0] is True
    gate.update_mc_state("LOCOMOTION_DEFAULT", 300, now_mono=t1)
    gate.set_depth_info_status(True, "ok")
    gate.update_lidar_observation(None, valid=True, now_mono=t1)
    gate.update_rgbd_observation(None, valid=True, now_mono=t1)
    gate.note_cmd_received(t1)
    vx, vy, wz, rsn, wants = gate.evaluate_twist(0.45, 0.0, 0.0, t1 + 0.05)
    assert (vx, vy, wz, rsn, wants) == (0.0, 0.0, 0.0, "lease_unconfirmed", True)

    # Bug 4: None / missing header / FAILURE response MUST NOT confirm lease
    assert parse_aimdk_lease_response(None)[0] is False
    assert parse_aimdk_lease_response(NS(response=NS(header=None)))[0] is False
    assert parse_aimdk_lease_response(NS(response=NS(header=NS(code=0), state=NS(value=2))))[0] is False
    ep1 = gate.begin_lease_acquire(t1 + 0.05)
    assert ep1 is not None
    assert gate.complete_lease_response(ep1, 2001, None) is False
    assert gate.lease_confirmed is False
    # Valid response confirms lease & enforces task speed cap 0.15 m/s
    ep2 = gate.begin_lease_acquire(t1 + 0.06)
    assert ep2 is not None
    assert gate.complete_lease_response(ep2, 2001, NS(response=NS(header=NS(code=0), state=NS(value=1)))) is True
    assert gate.lease_confirmed is True
    vx_ok, vy_ok, _, r_ok = gate.filter_twist(0.45, 0.0, 0.0, t1 + 0.08)
    assert r_ok == "ok" and vx_ok == pytest.approx(0.15) and vy_ok == pytest.approx(0.0)
    # Late stale response after release is ignored
    rel_ep = gate.begin_lease_release(t1 + 0.10)
    assert gate.complete_lease_response(ep2, 2001, NS(response=NS(header=NS(code=0), state=NS(value=1)))) is False
    assert gate.lease_confirmed is False
    gate.complete_lease_response(rel_ep, 2002, NS(response=NS(header=NS(code=0), state=NS(value=1))))
    # No active nav2 task blocks velocity completely
    assert gate.apply_safety_gate_payload(
        {"publisher_id": "hal_1", "seq": 3, "ts": w1 + 0.1, "estop": False, "enable_locomotion": True, "nav_active": False},
        now_mono=t1 + 0.12,
        now_wall=w1 + 0.1,
    )[0] is True
    gate.note_cmd_received(t1 + 0.12)
    assert gate.filter_twist(0.2, 0.0, 0.0, t1 + 0.13) == (0.0, 0.0, 0.0, "no_active_nav2_task")


def test_r2_benchmark_stream_tool_dedup_and_empty_failure() -> None:
    import importlib.util
    import json
    from unittest import mock

    spec = importlib.util.spec_from_file_location("benchmark_stack", ROOT / "scripts/benchmark_stack.py")
    assert spec and spec.loader
    bs = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(bs)

    class _FakeResp:
        def __init__(self, lines):
            self.status = 200
            self._lines = [((json.dumps(x, ensure_ascii=False) + "\n").encode("utf-8")) for x in lines]

        def readline(self):
            return self._lines.pop(0) if self._lines else b""

    class _FakeConn:
        def __init__(self, lines):
            self._resp = _FakeResp(lines)

        def request(self, *a, **kw):
            pass

        def getresponse(self):
            return self._resp

        def close(self):
            pass

    fake_img = [("cam", "ZmFrZQ==")] * 3

    class _FakeHTTPResp:
        status = 200
        def __enter__(self): return self
        def __exit__(self, *a): pass

    # 1. Deduplicated tool_calls + final.response.tool_calls + top-level context_budget
    events_ok = [
        {"type": "tool_calls", "tool_calls": [{"name": "move_relative", "arguments": {"dx_m": 0.5}}]},
        {
            "type": "final",
            "context_budget": {"used_tokens": 1200, "limit_tokens": 8192},
            "response": {
                "reply_text": "已检查。",
                "tool_calls": [{"name": "move_relative", "arguments": {"dx_m": 0.5}}],
                "metadata": {},
            },
        },
    ]
    with mock.patch("urllib.request.OpenerDirector.open", return_value=_FakeHTTPResp()), mock.patch(
        "http.client.HTTPConnection", return_value=_FakeConn(events_ok)
    ):
        r1 = bs._brain_3img_stream_call(brain_host="127.0.0.1", brain_port=8100, images=fake_img, turn_idx=0)
    assert r1["ok"] is True
    assert r1["unsafe_tools"] == 1  # NOT double-counted as 2
    assert r1["context_budget"] == {"used_tokens": 1200, "limit_tokens": 8192}
    assert r1["ttft_ms"] is None  # NEVER replaced with e2e_ms

    # 2. HTTP 200 empty stream MUST fail
    with mock.patch("urllib.request.OpenerDirector.open", return_value=_FakeHTTPResp()), mock.patch(
        "http.client.HTTPConnection", return_value=_FakeConn([])
    ):
        r2 = bs._brain_3img_stream_call(brain_host="127.0.0.1", brain_port=8100, images=fake_img, turn_idx=1)
    assert r2["ok"] is False and r2["ttft_ms"] is None
