"""Field-14 regression suite: VQE fallback gating, Orin CPU dynamic subs,
dual-mode offline refiner + SciPy pose-graph solver, brain IP tracking,
and 4090 server-forwarding gateway (:8090).
"""
from __future__ import annotations

import ast
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import importlib.util
import json
import math
from pathlib import Path
import sys
import threading
import time
from typing import Any
from unittest.mock import MagicMock, patch

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
for rel in (
    "services/web_console",
    "services/brain_server",
    "ros2_ws/src/agibot_x2_hal",
    "ros2_ws/src/tour_guide_fsm",
    "ros2_ws/src/tour_guide_bringup",
):
    p = str(ROOT / rel)
    if p not in sys.path:
        sys.path.insert(0, p)


def _has_module(name: str) -> bool:
    return importlib.util.find_spec(name) is not None


class _StubState:
    def __init__(self) -> None:
        self.status_hits = 0
        self.asr_hits = 0
        self.brain_hits = 0
        self.lock = threading.Lock()


def _start_stub_server(handler_cls: type[BaseHTTPRequestHandler]) -> tuple[ThreadingHTTPServer, str]:
    srv = ThreadingHTTPServer(("127.0.0.1", 0), handler_cls)
    port = srv.server_address[1]
    t = threading.Thread(target=srv.serve_forever, daemon=True)
    t.start()
    return srv, f"http://127.0.0.1:{port}"


# ---------------------------------------------------------------------------
# Phase 1 & 2 Static / Structural Checks
# ---------------------------------------------------------------------------


def test_phase1_phase2_source_contracts() -> None:
    bridge_src = (ROOT / "ros2_ws/src/tour_guide_fsm/tour_guide_fsm/x2_multimodal_bridge.py").read_text(encoding="utf-8")
    assert "capture_fallback_only_if_vqe_never_seen" in bridge_src
    assert "_activate_locator_sensor_subs" in bridge_src
    assert "_maybe_teardown_locator_sensor_subs" in bridge_src
    assert "if not has_head_joint_sub:" in bridge_src

    fsm_src = (ROOT / "ros2_ws/src/tour_guide_fsm/tour_guide_fsm/fsm_node.py").read_text(encoding="utf-8")
    assert "MultiThreadedExecutor(num_threads=4)" in fsm_src
    assert "MultiThreadedExecutor(num_threads=8)" not in fsm_src

    probe_src = (ROOT / "scripts/probe_official_slam_proto.py").read_text(encoding="utf-8")
    for forbidden_call in ('MappingService/StartMapping"', 'MappingService/StopMapping"', 'SaveMap"'):
        assert forbidden_call not in probe_src

    sidebar_src = (ROOT / "services/web_console/frontend/src/components/SidebarNav.tsx").read_text(encoding="utf-8")
    for label in ("作业主控", "建图与地图", "定位与导航", "空间与资料", "系统与诊断"):
        assert label in sidebar_src

    header_src = (ROOT / "services/web_console/frontend/src/components/TopStatusHeader.tsx").read_text(encoding="utf-8")
    assert "flex-nowrap items-center justify-between" in header_src


# ---------------------------------------------------------------------------
# Phase 2 Dynamic Subscription Logic
# ---------------------------------------------------------------------------


def test_hal_sync_high_rate_safety_subs_toggle() -> None:
    from agibot_x2_hal.aimdk_x2_hal import AimDKX2HAL

    hal = AimDKX2HAL.__new__(AimDKX2HAL)
    hal._lidar_sub_bound = True
    hal.enable_locomotion = False
    hal._motion_active = False
    hal._teleop_active = False
    hal._enable_head_depth_safety = True
    hal._full_lidar_sub = None
    hal._head_depth_sub = None
    hal._safety_sub_qos = object()
    hal._safety_msg_types = (object(), object())
    hal._safety_sub_lock = threading.Lock()

    created: list[str] = []
    destroyed: list[Any] = []
    fake_node = MagicMock()
    fake_node.create_subscription.side_effect = lambda _cls, topic, *_args, **_kw: created.append(topic) or f"sub:{topic}"
    fake_node.destroy_subscription.side_effect = lambda sub: destroyed.append(sub)
    hal.node = fake_node

    hal._sync_high_rate_safety_subs()
    assert created == []

    hal.enable_locomotion = True
    hal._sync_high_rate_safety_subs()
    assert created == [
        "/aima/hal/sensor/lidar_chest_front/lidar_pointcloud",
        "/aima/hal/sensor/rgbd_head_front/depth_image",
    ]

    hal.enable_locomotion = False
    hal._sync_high_rate_safety_subs()
    assert len(destroyed) == 2
    assert hal._full_lidar_sub is None
    assert hal._head_depth_sub is None


def test_slam_monitor_dynamic_imu_subscription(tmp_path: Path) -> None:
    from web_console.slam_monitor import SlamMonitor

    mon = SlamMonitor(tmp_path)
    created: list[str] = []
    destroyed: list[Any] = []
    fake_node = MagicMock()
    fake_node.create_subscription.side_effect = lambda _cls, topic, *_args, **_kw: created.append(topic) or f"sub:{topic}"
    fake_node.destroy_subscription.side_effect = lambda sub: destroyed.append(sub)
    mon._node = fake_node
    mon._imu_qos = object()
    mon._imu_msg_cls = object()

    mon._mapping_active = False
    mon._session_engine = "fast_lio"
    mon._sync_imu_subscription()
    assert created == []

    mon._mapping_active = True
    mon._sync_imu_subscription()
    assert created == ["/aima/hal/sensor/lidar_chest_front/imu"]

    mon._mapping_active = False
    mon._sync_imu_subscription()
    assert destroyed == ["sub:/aima/hal/sensor/lidar_chest_front/imu"]
    assert mon._imu_sub is None


# ---------------------------------------------------------------------------
# Phase 3 Bag Mode Detection & Pure-SciPy Pose-Graph Loop Closure
# ---------------------------------------------------------------------------


def test_refine_bag_detect_mode_and_scipy_solver() -> None:
    if not _has_module("scipy"):
        pytest.skip("scipy not installed in this environment")
    spec = importlib.util.spec_from_file_location("test_refiner_mod", str(ROOT / "scripts/refine_mapping_bag.py"))
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)

    m1 = mod.detect_bag_mode({"/Odometry", "/cloud_registered"})
    assert m1 == ("fast_lio", "/cloud_registered", "/Odometry", False)

    m2 = mod.detect_bag_mode({"/slam/mapping/odometry", "/aima/hal/sensor/lidar_chest_front/lidar_pointcloud"})
    assert m2 == ("official_slam", "/aima/hal/sensor/lidar_chest_front/lidar_pointcloud", "/slam/mapping/odometry", False)

    m3 = mod.detect_bag_mode({"/aima/hal/sensor/lidar_chest_front/lidar_pointcloud", "/aima/hal/sensor/lidar_chest_front/imu"})
    assert m3 == ("fast_lio_replay", "/cloud_registered", "/Odometry", True)

    with pytest.raises(ValueError):
        mod.detect_bag_mode({"/unrelated_topic"})

    # Verify _optimize_poses_scipy closes an artificial Z+X drift loop cleanly
    frames = []
    for k in range(12):
        p = np.eye(4)
        p[0, 3] = float(k) * 0.5
        p[2, 3] = float(k) * 0.05  # artificial linear Z drift
        frames.append(mod.Keyframe(stamp=float(k), pose=p, local_points=np.zeros((1, 3), dtype=np.float32)))
    loop_rel = np.eye(4)
    loop_rel[0, 3] = 5.5
    loop_rel[2, 3] = 0.0  # true closure Z gap is 0
    solved = mod._optimize_poses_scipy(frames, [(0, 11, loop_rel, {})])
    assert len(solved) == 12
    assert abs(solved[11][2, 3] - solved[0][2, 3]) < 0.2


# ---------------------------------------------------------------------------
# Phase 4 4090 Server-Forwarding Gateway & Brain IP Tracking
# ---------------------------------------------------------------------------


def test_server_gateway_coalescing_direct_routes_and_offline_guard(tmp_path: Path) -> None:
    if not _has_module("flask"):
        pytest.skip("flask not installed in this environment")
    from web_console.server_gateway import create_gateway_app

    stub_state = _StubState()

    class RobotHandler(BaseHTTPRequestHandler):
        def log_message(self, fmt: str, *args: Any) -> None:
            return

        def do_GET(self) -> None:
            if self.path.startswith("/api/status"):
                with stub_state.lock:
                    stub_state.status_hits += 1
                    hits = stub_state.status_hits
                body = json.dumps({"state": "IDLE", "hits": hits}).encode()
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
                return
            self.send_response(404)
            self.end_headers()

    class BrainHandler(BaseHTTPRequestHandler):
        def log_message(self, fmt: str, *args: Any) -> None:
            return

        def do_GET(self) -> None:
            if self.path.startswith("/health"):
                with stub_state.lock:
                    stub_state.brain_hits += 1
                body = json.dumps({"status": "ok", "robot_ip": ""}).encode()
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
                return
            self.send_response(200)
            self.end_headers()

    class SpeechHandler(BaseHTTPRequestHandler):
        def log_message(self, fmt: str, *args: Any) -> None:
            return

        def do_GET(self) -> None:
            if self.path.startswith("/asr/debug/recent"):
                with stub_state.lock:
                    stub_state.asr_hits += 1
                body = json.dumps({"enabled": True, "engine": "paraformer", "clips": []}).encode()
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
                return
            self.send_response(404)
            self.end_headers()

    r_srv, r_url = _start_stub_server(RobotHandler)
    b_srv, b_url = _start_stub_server(BrainHandler)
    s_srv, s_url = _start_stub_server(SpeechHandler)
    try:
        bags_dir = tmp_path / "bags"
        bags_dir.mkdir()
        (bags_dir / "bad_bag").mkdir()  # no metadata.yaml
        maps_dir = tmp_path / "maps"
        maps_dir.mkdir()

        # 1. Online coalescing + SPA no-store
        app_on = create_gateway_app(
            robot_url=r_url,
            brain_url=b_url,
            speech_url=s_url,
            bags_dir=bags_dir,
            maps_dir=maps_dir,
            enable_auto_discover=False,
        )
        c_on = app_on.test_client()
        idx_res = c_on.get("/")
        assert idx_res.status_code == 200
        assert "no-store" in idx_res.headers.get("Cache-Control", "")

        # Reset probe count after initial probe
        time.sleep(0.05)
        with stub_state.lock:
            before_hits = stub_state.status_hits
        for _ in range(5):
            st_res = c_on.get("/api/status")
            assert st_res.status_code == 200
            data = st_res.get_json()
            assert data["gateway"]["mode"] == "server_proxy"
            assert data["gateway"]["robot_online"] is True
        with stub_state.lock:
            delta_hits = stub_state.status_hits - before_hits
        assert delta_hits == 1

        # 2. Offline mode: direct speech/brain routes still work; control actions return 503 robot_offline
        app_off = create_gateway_app(
            robot_url="http://127.0.0.1:19991",
            brain_url=b_url,
            speech_url=s_url,
            bags_dir=bags_dir,
            maps_dir=maps_dir,
            enable_auto_discover=False,
        )
        c_off = app_off.test_client()

        asr_res = c_off.get("/api/asr/debug/recent")
        assert asr_res.status_code == 200
        assert asr_res.get_json()["engine"] == "paraformer"
        assert stub_state.asr_hits == 1

        br_res = c_off.get("/api/brain/health")
        assert br_res.status_code == 200
        assert stub_state.brain_hits >= 1

        cmd_res = c_off.post("/api/command", json={"text": "hello"})
        assert cmd_res.status_code == 503
        assert cmd_res.get_json()["error"] == "robot_offline"

        nav_res = c_off.post("/api/nav/goal", json={"x": 1.0, "y": 0.0, "yaw": 0.0})
        assert nav_res.status_code == 503
        assert nav_res.get_json()["error"] == "robot_offline"

        off_st = c_off.get("/api/status")
        assert off_st.status_code == 200
        assert off_st.get_json()["robot_online"] is False
        assert off_st.get_json()["gateway"]["mode"] == "server_proxy"

        # 3. Path traversal & missing bag guards on /api/mapping/bag/refine
        assert c_off.post("/api/mapping/bag/refine", json={"bag_name": "../etc"}).status_code == 400
        assert c_off.post("/api/mapping/bag/refine", json={"bag_name": "bad_bag"}).status_code == 404
        assert c_off.get("/api/mapping/bag/refine/status").status_code == 200
    finally:
        r_srv.shutdown()
        b_srv.shutdown()
        s_srv.shutdown()


def test_brain_server_tracks_non_loopback_robot_ip() -> None:
    if not (_has_module("fastapi") and _has_module("torch") and _has_module("funasr")):
        pytest.skip("brain_server runtime dependencies absent in this container")
    from fastapi.testclient import TestClient
    import brain_server.app as bapp

    client = TestClient(bapp.app, client=("192.168.1.142", 54321))
    res = client.post("/v1/telemetry", json={"battery_pct": 88, "is_real_robot": True})
    assert res.status_code == 200

    tel = client.get("/v1/telemetry")
    assert tel.status_code == 200
    assert tel.json()["robot_ip"] == "192.168.1.142"
    assert isinstance(tel.json()["robot_last_seen_s"], float)

    health = client.get("/health")
    assert health.status_code == 200
    assert health.json()["robot_ip"] == "192.168.1.142"


# ---------------------------------------------------------------------------
# Official SLAM Protobuf/PCD, Zero-Edge Stripping, Full Point Cloud & UIUX Fixes
# ---------------------------------------------------------------------------


def _pb_varint(n: int) -> bytes:
    out = bytearray()
    while True:
        b = n & 0x7F
        n >>= 7
        if n:
            out.append(b | 0x80)
        else:
            out.append(b)
            break
    return bytes(out)


def _pb_len(field_num: int, payload: bytes) -> bytes:
    return _pb_varint((field_num << 3) | 2) + _pb_varint(len(payload)) + payload


def _pb_double(field_num: int, val: float) -> bytes:
    import struct

    return _pb_varint((field_num << 3) | 1) + struct.pack("<d", float(val))


def _pb_int32(field_num: int, val: int) -> bytes:
    return _pb_varint((field_num << 3) | 0) + _pb_varint(int(val) & 0xFFFFFFFF)


def test_localvqe_zero_edge_strip_and_passthrough() -> None:
    import io
    import wave

    if _has_module("brain_server.speech_service"):
        from brain_server.speech_service import preprocess_asr_audio

        sr = 16000
        speech = (np.cos(np.linspace(0.0, 20.0 * np.pi, 3200, dtype=np.float32)) * 1200.0).astype("<i2")
        zeros = np.zeros(1280, dtype="<i2")
        padded = np.concatenate([zeros, speech, zeros])

        def _make_wav(arr: np.ndarray) -> bytes:
            buf = io.BytesIO()
            with wave.open(buf, "wb") as wf:
                wf.setnchannels(1)
                wf.setsampwidth(2)
                wf.setframerate(sr)
                wf.writeframes(arr.tobytes())
            return buf.getvalue()

        padded_wav = _make_wav(padded)
        out_wav, st = preprocess_asr_audio(padded_wav, passthrough_if_speech=True)
        assert st.get("trimmed_zero_ms", 0) == 160
        with wave.open(io.BytesIO(out_wav), "rb") as wf:
            assert wf.readframes(wf.getnframes()) == speech.tobytes()

        # Pure non-zero speech passes through untouched
        clean_wav = _make_wav(speech)
        clean_out, clean_st = preprocess_asr_audio(clean_wav, passthrough_if_speech=True)
        assert clean_out == clean_wav
        assert not clean_st.get("trimmed_zero_ms")

    bridge_src = (ROOT / "ros2_ws/src/tour_guide_fsm/tour_guide_fsm/x2_multimodal_bridge.py").read_text(encoding="utf-8")
    assert "_strip_exact_zero_edges_pcm16" in bridge_src
    assert "_activate_locator_sensor_subs" in bridge_src


def test_official_slam_proto_pcd_and_sqlite(tmp_path: Path) -> None:
    import sqlite3
    import struct
    from web_console.official_slam_proto import decode_realtime_2d_map, list_official_db_maps, load_pcd_xyz

    # 1. Wire-format decode of aimdk.protocol.Map2DRealtimeMapData
    px = _pb_int32(1, 20) + _pb_int32(2, 30)
    cur_pos = _pb_len(1, px) + _pb_double(2, 1.25)
    orig = _pb_len(1, _pb_int32(1, 10) + _pb_int32(2, 10)) + _pb_double(2, 0.0)
    map_info = _pb_double(1, 0.05) + _pb_int32(2, 4) + _pb_int32(3, 4) + _pb_len(4, orig)
    pb_payload = _pb_len(1, cur_pos) + _pb_len(3, map_info) + _pb_len(4, _pb_int32(1, 5) + _pb_int32(2, 6)) + _pb_len(6, b"PNGDATA")

    decoded = decode_realtime_2d_map(pb_payload)
    assert decoded["cur_pos"] == (20, 30, 1.25)
    assert decoded["map_info"]["resolution"] == pytest.approx(0.05)
    assert decoded["map_info"]["width"] == 4
    assert decoded["map_info"]["height"] == 4
    assert decoded["lidar_points"] == [(5, 6)]
    assert decoded["map_data"] == b"PNGDATA"

    # 2. ASCII + binary PCD readers
    ascii_pcd = tmp_path / "ascii.pcd"
    ascii_pcd.write_text(
        "# .PCD v0.7\nVERSION 0.7\nFIELDS x y z\nSIZE 4 4 4\nTYPE F F F\nCOUNT 1 1 1\nWIDTH 2\nHEIGHT 1\nPOINTS 2\nDATA ascii\n1.0 2.0 0.5\n3.5 -1.0 0.25\n",
        encoding="utf-8",
    )
    pts_a = load_pcd_xyz(ascii_pcd)
    assert pts_a.shape == (2, 3)
    assert np.allclose(pts_a[1], [3.5, -1.0, 0.25])

    bin_pcd = tmp_path / "binary.pcd"
    hdr = b"VERSION 0.7\nFIELDS x y z intensity\nSIZE 4 4 4 4\nTYPE F F F F\nCOUNT 1 1 1 1\nWIDTH 2\nHEIGHT 1\nPOINTS 2\nDATA binary\n"
    body = struct.pack("<8f", 0.5, 1.5, -0.2, 10.0, 2.0, 3.0, 0.4, 20.0)
    bin_pcd.write_bytes(hdr + body)
    pts_b = load_pcd_xyz(bin_pcd)
    assert pts_b.shape == (2, 3)
    assert np.allclose(pts_b[0], [0.5, 1.5, -0.2])

    # 3. Official MapManager sqlite database discovery
    mdir = tmp_path / "map_01"
    mdir.mkdir()
    (mdir / "map.pcd").write_bytes(b"stub")
    (mdir / "occupancy_map.png").write_bytes(b"stub")
    db = tmp_path / "map.db"
    conn = sqlite3.connect(str(db))
    conn.execute("CREATE TABLE current_map (map_id TEXT)")
    conn.execute("CREATE TABLE map (map_id TEXT, map_version TEXT, map_name TEXT, map_info TEXT)")
    conn.execute("INSERT INTO current_map VALUES ('map_01')")
    conn.execute("INSERT INTO map VALUES ('map_01', 'v1', 'Lab18F', '{\"width\":100}')")
    conn.commit()
    conn.close()

    entries = list_official_db_maps(db_path=db, map_root=tmp_path)
    assert len(entries) == 1
    assert entries[0]["map_id"] == "map_01"
    assert entries[0]["is_current"] is True
    assert entries[0]["has_pcd"] is True
    assert entries[0]["has_occupancy_png"] is True


def test_slam_monitor_full_clouds_and_frontend_ux_contracts(tmp_path: Path) -> None:
    if _has_module("PIL"):
        from web_console.slam_monitor import SlamMonitor

        mon = SlamMonitor(tmp_path)
        assert mon.clouds.max_map_points == 5_000_000
        assert mon.clouds._adaptive_coarsening is False

    hdr_src = (ROOT / "services/web_console/frontend/src/components/TopStatusHeader.tsx").read_text(encoding="utf-8")
    assert "overflow-x-auto" not in hdr_src
    assert "draftVol" in hdr_src

    grid_src = (ROOT / "services/web_console/frontend/src/components/OccupancyGrid2DCanvas.tsx").read_text(encoding="utf-8")
    assert "rotateByDeg" in grid_src
    assert "grid2d-rotate-cw" in grid_src
    assert "grid2d-rotate-ccw" in grid_src

    panel_src = (ROOT / "services/web_console/frontend/src/components/MappingRelocPanel.tsx").read_text(encoding="utf-8")
    assert "一键生成最终地图" in panel_src
    assert "official_maps" in panel_src or "officialMaps" in panel_src


def test_unified_body_envelope_neutral_gesture_and_external_map_import(tmp_path: Path) -> None:
    from agibot_x2_hal.aimdk_x2_hal import AimDKX2HAL
    from agibot_x2_hal.lidar_safety import compute_directional_obstacles_from_xyz, compute_front_obstacle_from_xyz

    # Live-log hand return at (0.294, 0.3315, 0.693) MUST be filtered by unified body envelope
    hand_pts = np.repeat([[0.294, 0.3315, 0.693], [0.3024, 0.3379, 0.6875], [0.2904, 0.3322, 0.7011]], 4, axis=0)
    assert compute_front_obstacle_from_xyz(hand_pts) is None
    assert compute_directional_obstacles_from_xyz(hand_pts) == (None, None, None)

    # True external obstacles just ahead of the unified envelope (x=0.38, x=0.43) still trigger cleanly
    obs_pts = np.repeat([[0.38, 0.0, 0.60]], 10, axis=0)
    assert compute_front_obstacle_from_xyz(obs_pts) == pytest.approx(0.38, abs=0.01)

    # _neutral_dispatch dispatches async SetMcAction STAND_DEFAULT(200) cleanly when bound and idle
    from types import SimpleNamespace as NS

    hal = AimDKX2HAL(enable_gestures=True, enable_locomotion=True)
    hal._aimdk_bound = True
    hal._srvs["set_mc_action"] = MagicMock()
    hal._srv_types["SetMcAction"] = NS(Request=lambda **kw: NS(**kw))
    hal._msg_types.update(
        RequestHeader=lambda **kw: NS(**kw),
        McActionCommand=lambda **kw: NS(**kw),
        McAction=lambda **kw: NS(**kw),
    )
    with patch.object(hal, "_call_service_async") as async_spy:
        assert hal._neutral_dispatch(12, 41) is True
        async_spy.assert_called_once()
        hal._motion_active = True
        assert hal._neutral_dispatch(12, 41) is None

    # External map zip import (PCD -> humanoid 2D regrid + cloud.npy + activate_map sets prior_map_path)
    if _has_module("PIL"):
        import io
        import zipfile
        from web_console.external_map_importer import import_external_map_archive
        from web_console.slam_monitor import SlamMonitor

        pts_lines = []
        for gx in np.linspace(-2.0, 2.0, 20):
            for gy in np.linspace(-2.0, 2.0, 20):
                pts_lines.append(f"{gx:.3f} {gy:.3f} 0.000")
        for gx in np.linspace(-2.0, 2.0, 20):
            for gz in (0.4, 0.8, 1.2):
                pts_lines.append(f"{gx:.3f} 2.000 {gz:.3f}")
        pcd_text = (
            "# .PCD v0.7\nVERSION 0.7\nFIELDS x y z\nSIZE 4 4 4\nTYPE F F F\nCOUNT 1 1 1\n"
            f"WIDTH {len(pts_lines)}\nHEIGHT 1\nPOINTS {len(pts_lines)}\nDATA ascii\n" + "\n".join(pts_lines) + "\n"
        )
        zbuf = io.BytesIO()
        with zipfile.ZipFile(zbuf, "w") as zf:
            zf.writestr("as2_map/map.pcd", pcd_text.encode("utf-8"))
        maps_dir = tmp_path / "maps"
        imp = import_external_map_archive(
            zbuf.getvalue(),
            "as2_dog_demo.zip",
            maps_dir,
            humanoid_regrid=True,
            resolution=0.20,
        )
        assert imp["success"] is True
        assert imp["has_cloud"] is True
        assert imp["point_count"] == len(pts_lines)
        assert (maps_dir / "as2_dog_demo" / "map.png").is_file()
        assert (maps_dir / "as2_dog_demo" / "cloud.npy").is_file()

        mon = SlamMonitor(tmp_path)
        act = mon.activate_map("as2_dog_demo", maps_dir, auto_start_reloc=False)
        assert act["success"] is True
        assert act["prior_map_path"].endswith("cloud.npy")
        mon.shutdown()

    # Gateway register_robot 2-tuple unpack fix + standalone YOLOE UI + x2.sh 4090 URL contracts
    if _has_module("flask"):
        from web_console.server_gateway import create_gateway_app

        gw = create_gateway_app(
            robot_url="",
            bags_dir=tmp_path / "bags2",
            maps_dir=tmp_path / "maps2",
            enable_auto_discover=False,
        )
        res = gw.test_client().post("/api/gateway/register_robot", json={"robot_ip": "127.0.0.1", "port": 19999})
        assert res.status_code == 200
        assert res.get_json()["ok"] is True

    cam_src = (ROOT / "services/web_console/frontend/src/components/RobotCameraCard.tsx").read_text(encoding="utf-8")
    assert "standalone-open-vocab-toggle" in cam_src
    assert "standalone-vision-locate-btn" in cam_src
    maps_src = (ROOT / "services/web_console/frontend/src/views/MapsView.tsx").read_text(encoding="utf-8")
    assert "import-external-map-btn" in maps_src
    x2_src = (ROOT / "scripts/x2.sh").read_text(encoding="utf-8")
    assert "服务器转发" in x2_src
    assert "stop-gateway" in x2_src
    assert "sync-maps" in x2_src


def test_multi_map_zip_occ_npz_tilted_plane_and_full_cloud_bin(tmp_path: Path) -> None:
    if not _has_module("PIL"):
        pytest.skip("PIL/web_console deps required")
    import inspect
    import io
    import zipfile
    from web_console.external_map_importer import import_external_map_archive
    from web_console.map_editor import decode_grayscale_png, get_map_cloud_bin

    # Default get_map_cloud_bin max_points >= 1_000_000 (no artificial 120k cap)
    sig = inspect.signature(get_map_cloud_bin)
    assert int(sig.parameters["max_points"].default) >= 1_000_000

    def _pcd_bytes(pts: np.ndarray) -> bytes:
        rows = [f"{p[0]:.3f} {p[1]:.3f} {p[2]:.3f}" for p in pts]
        hdr = (
            "# .PCD v0.7\nVERSION 0.7\nFIELDS x y z\nSIZE 4 4 4\nTYPE F F F\nCOUNT 1 1 1\n"
            f"WIDTH {len(rows)}\nHEIGHT 1\nPOINTS {len(rows)}\nDATA ascii\n"
        )
        return (hdr + "\n".join(rows) + "\n").encode("utf-8")

    # Bundle A: .pcd + .occ.npz (tilted plane + dynamic-free grid)
    g_a = np.array([[x, y, 0.02 * x - 0.50] for x in np.linspace(-2, 2, 10) for y in np.linspace(-2, 2, 10)], dtype=np.float32)
    cells_a = np.full((20, 20), 255, dtype=np.uint8)
    cells_a[2:18, 2:18] = 0
    cells_a[2, 2:18] = 100
    npz_buf = io.BytesIO()
    np.savez(npz_buf, cells=cells_a, origin=np.array([-2.0, -2.0]), res=np.array(0.2), plane=np.array([0.02, 0.0, -0.50]))

    # Bundle B: .pcd + .walk.json (no .occ.npz, tilted floor + dynamic person along path)
    xs_b = np.linspace(0.0, 20.0, 41)
    g_b = np.array([[x, y, 0.03 * x - 0.40] for x in xs_b for y in np.linspace(-2.0, 2.0, 9)], dtype=np.float32)
    wall_b = np.array([[x, 2.0, 0.03 * x - 0.40 + z] for x in xs_b for z in (0.5, 1.0, 1.5)], dtype=np.float32)
    dyn_person = np.array([[x, 0.0, 0.03 * x - 0.40 + z] for x in np.linspace(2.0, 18.0, 33) for z in (0.6, 1.0, 1.4)] * 4, dtype=np.float32)
    pts_b = np.vstack([g_b, wall_b, dyn_person])
    walk_b = {"path": [[float(x), 0.0, 0.03 * float(x) - 0.15] for x in xs_b]}

    zbuf = io.BytesIO()
    with zipfile.ZipFile(zbuf, "w") as zf:
        zf.writestr("bundle/map_a.pcd", _pcd_bytes(g_a))
        zf.writestr("bundle/map_a.occ.npz", npz_buf.getvalue())
        zf.writestr("bundle/map_b.pcd", _pcd_bytes(pts_b))
        zf.writestr("bundle/map_b.walk.json", json.dumps(walk_b).encode("utf-8"))

    maps_dir = tmp_path / "maps_multi"
    res = import_external_map_archive(zbuf.getvalue(), "bundle.zip", maps_dir, humanoid_regrid=True, resolution=0.20)
    assert res["success"] is True
    assert len(res["imported_maps"]) == 2
    assert res["map_name"] == "map_b"  # larger cloud selected as primary

    # map_a used occ.npz cleanly & saved full cloud.npy
    assert (maps_dir / "map_a" / "cloud.npy").is_file()
    assert (maps_dir / "map_a" / "map.png").is_file()
    # map_b carved walked corridor clean of dynamic person points despite high repetition
    gray_b = decode_grayscale_png((maps_dir / "map_b" / "map.png").read_bytes())
    meta_b = json.loads((maps_dir / "map_b" / "meta.json").read_text(encoding="utf-8"))
    ox, oy = meta_b["origin"][:2]
    res_b = meta_b["resolution"]
    row_mid = int(gray_b.shape[0] - 1 - int((0.0 - oy) / res_b))
    col_far = int((15.0 - ox) / res_b)
    assert int(gray_b[row_mid, col_far]) >= 240  # free corridor even at x=15m tilted floor + walked-through person


def test_gateway_offline_headers_zero_cloud_and_audited_p0_fixes(tmp_path: Path) -> None:
    if not (_has_module("flask") and _has_module("PIL")):
        pytest.skip("flask and PIL required")
    import shutil
    import struct
    from types import SimpleNamespace as NS
    from tour_guide_fsm.rgbd_locator import RgbdSyncCache
    from web_console import flask_app as flask_mod
    from web_console.grid_costmap import encode_grayscale_png
    from web_console.server_gateway import create_gateway_app
    from web_console.slam_monitor import SlamMonitor
    from web_console.state_bridge import TourConsoleBridge

    # 1. RgbdSyncCache.get_latest_depth exists and returns latest frame
    cache = RgbdSyncCache()
    assert cache.get_latest_depth() is None
    depth_arr = np.full((12, 16), 1200, dtype=np.uint16)
    cache.push_depth(12.5, depth_arr)
    latest = cache.get_latest_depth()
    assert latest is not None and latest[0] == 12.5 and latest[1].shape == (12, 16)

    def _decode_cloud_head(raw: bytes) -> dict:
        hdr_len = struct.unpack("<I", raw[:4])[0]
        return json.loads(raw[4 : 4 + hdr_len].decode("utf-8"))

    # 2. SlamMonitor never pollutes a loaded saved cloud with synthetic 18F walls
    mon = SlamMonitor(tmp_path / "mon")
    try:
        saved_cloud = np.array([[10.0, 10.0, 0.5], [10.2, 10.0, 0.5]], dtype=np.float32)
        mon.clouds.ingest_xyz(saved_cloud, frame_id="map", pose=(0.0, 0.0, 0.0), accumulate_map=True)
        with mon._lock:
            mon._saved_cloud_loaded = True
            mon._saved_grid_active = True
        raw_bin = mon.get_pointcloud_bin(mode="map", max_points=5000)
        hdr_meta = _decode_cloud_head(raw_bin)
        assert hdr_meta["count"] == 2
        assert hdr_meta["total"] == 2
        assert hdr_meta["synthetic"] is False
    finally:
        mon.shutdown()

    # 3. _ensure_local_odom_for_relative_motion calls stop_localization(ros_attached=True) without TypeError
    fake_bridge = TourConsoleBridge.__new__(TourConsoleBridge)
    fake_stop = MagicMock(return_value={"success": True})
    fake_mon = NS(
        _mapping_active=False,
        _session_engine="",
        _lock=threading.RLock(),
        bag_player=NS(is_playing=lambda: False),
        engine_manager=NS(
            status=lambda ros_attached=True: {"active": "official"},
            stop_localization=fake_stop,
            ensure_started=MagicMock(return_value={"success": False}),
        ),
    )
    fake_bridge.slam_monitor = fake_mon
    fake_bridge._ros = NS(get_status=lambda: {"odom_valid": False})
    fake_bridge._ensure_local_odom_for_relative_motion()
    fake_stop.assert_called_once_with(ros_attached=True)

    # 4. Offline gateway: preserves X-Grid-* headers on /edit/grid and /grid.png,
    #    disables synthetic cloud/TF, and guards /api/vision/mjpeg + control routes.
    ws_dir = tmp_path / "ws"
    (ws_dir / "config" / "scenes" / "floor_18f" / "maps" / "demo_dog").mkdir(parents=True)
    shutil.copyfile(ROOT / "config" / "floor_scene_graph.yaml", ws_dir / "config" / "floor_scene_graph.yaml")
    map_dir = ws_dir / "config" / "scenes" / "floor_18f" / "maps" / "demo_dog"
    gray = np.full((24, 32), 248, dtype=np.uint8)
    gray[0, :] = 28
    (map_dir / "map.png").write_bytes(encode_grayscale_png(32, 24, gray))
    (map_dir / "meta.json").write_text(
        json.dumps({"name": "demo_dog", "width": 32, "height": 24, "resolution": 0.15, "origin": [-1.2, -0.8, 0.0]}),
        encoding="utf-8",
    )

    prev_bridge = flask_mod.bridge
    custom_bridge = TourConsoleBridge(scene_graph_path=ws_dir / "config" / "floor_scene_graph.yaml", bridge_mode="standalone")
    flask_mod.bridge = custom_bridge
    try:
        gw = create_gateway_app(
            robot_url="http://127.0.0.1:19991",
            bags_dir=ws_dir / "bags",
            maps_dir=ws_dir / "config" / "scenes" / "floor_18f" / "maps",
            enable_auto_discover=False,
        )
        c = gw.test_client()

        ed = c.get("/api/maps/demo_dog/edit/grid")
        assert ed.status_code == 200
        assert ed.headers.get("X-Grid-Width") == "32"
        assert ed.headers.get("X-Grid-Height") == "24"
        assert ed.headers.get("X-Grid-Resolution") == "0.15"
        assert ed.headers.get("X-Grid-Origin") == "-1.2,-0.8,0.0"

        gr = c.get("/api/maps/demo_dog/grid.png")
        assert gr.status_code == 200
        assert gr.headers.get("X-Grid-Width") == "32"

        mon_res = c.get("/api/slam/monitor")
        assert mon_res.status_code == 200
        mon_json = mon_res.get_json()
        assert mon_json["map_point_count"] == 0
        assert mon_json["odom_source"] == "none"
        assert all(not e.get("present") for e in mon_json["tf_edges"])

        pc_res = c.get("/api/slam/pointcloud.bin")
        assert pc_res.status_code == 200
        pc_head = _decode_cloud_head(pc_res.data)
        assert pc_head["count"] == 0
        assert pc_head["total"] == 0
        assert pc_head["synthetic"] is False

        mj = c.get("/api/vision/mjpeg?source=rgb_front&fps=6")
        assert mj.status_code == 503
        assert mj.get_json()["error"] == "robot_offline"

        for route_path, payload in (
            ("/api/teleop/vel", {"vx": 0.1}),
            ("/api/slam/localization", {"action": "start"}),
            ("/api/audio/volume", {"volume": 50}),
        ):
            r = c.post(route_path, json=payload)
            assert r.status_code == 503, f"{route_path} expected 503, got {r.status_code}"
    finally:
        flask_mod.bridge = prev_bridge
        custom_bridge.shutdown()


def test_auto_align_18f_and_overwrite_save(tmp_path: Path) -> None:
    from web_console.map_editor import (
        FREE,
        OCCUPIED,
        _build_18f_wall_samples,
        auto_align_floorplan_18f,
        get_map_edit_grid,
        save_edited_map,
        write_map_yaml,
        write_pgm_l,
    )
    from web_console.slam_monitor import encode_grayscale_png

    maps_dir = tmp_path / "maps"
    src_dir = maps_dir / "syn_18f"
    src_dir.mkdir(parents=True)

    # Render rotated (+90 deg) synthetic 18F walls at 18 px/m on a 0.25m/cell grid
    res = 0.25
    w, h = 220, 220
    origin = [-27.5, -27.5, 0.0]
    grid = np.full((h, w), FREE, dtype=np.uint8)
    tmpl = _build_18f_wall_samples(step_px=3.0)
    sc = 18.0
    ang = math.radians(90.0)
    rx = (tmpl[:, 0] - 410.0) / sc
    ry = -(tmpl[:, 1] - 460.0) / sc
    wx = math.cos(ang) * rx + math.sin(ang) * ry
    wy = -math.sin(ang) * rx + math.cos(ang) * ry
    cols = np.clip(np.floor((wx - origin[0]) / res).astype(np.int32), 0, w - 1)
    rows = np.clip(h - 1 - np.floor((wy - origin[1]) / res).astype(np.int32), 0, h - 1)
    grid[rows, cols] = OCCUPIED

    write_pgm_l(src_dir / "map.pgm", grid)
    (src_dir / "map.png").write_bytes(encode_grayscale_png(w, h, grid))
    write_map_yaml(src_dir / "map.yaml", resolution=res, origin=origin, image="map.pgm")
    np.save(src_dir / "cloud.npy", np.column_stack((wx, wy, np.ones_like(wx) * 0.8)).astype(np.float32))
    (src_dir / "meta.json").write_text(
        json.dumps({"name": "syn_18f", "engine": "fast_lio", "resolution": res, "width": w, "height": h, "origin": origin, "has_cloud": True}),
        encoding="utf-8",
    )

    aligned = auto_align_floorplan_18f(maps_dir, "syn_18f")
    assert aligned["success"] is True
    assert aligned["inlier_ratio"] >= 0.70
    assert aligned["mean_err_m"] <= 0.60

    edited = grid.copy()
    edited[5, 5] = OCCUPIED
    with pytest.raises(ValueError):
        save_edited_map(maps_dir, "syn_18f", "syn_18f", edited.tobytes(), encode_grayscale_png, overwrite=False)

    res_ow = save_edited_map(maps_dir, "syn_18f", "syn_18f", edited.tobytes(), encode_grayscale_png, overwrite=True)
    assert res_ow["success"] is True
    assert res_ow["overwrite"] is True
    reloaded, _, _, _, _ = get_map_edit_grid(maps_dir, "syn_18f")
    assert np.frombuffer(reloaded, dtype=np.uint8).reshape((h, w))[5, 5] == OCCUPIED


def test_live_cloud_transform_approach_provenance_and_gesture_interrupt() -> None:
    import struct
    from types import SimpleNamespace as NS

    from agibot_x2_hal.aimdk_x2_hal import AimDKX2HAL
    from agibot_x2_hal.mock_hal import MockX2HAL
    from tour_guide_bringup.prior_reloc import make_se3_xy_yaw, relocalize_global_2d_3d, se3_to_xyzyaw
    from tour_guide_fsm.behavior_tree import TourGuideStateMachine
    from tour_guide_fsm.scene_graph import FloorSceneGraph
    from web_console.cloud_store import VoxelPointCloudManager

    # 1. Live binary transform does not mutate internal _scan_pts
    buf = VoxelPointCloudManager()
    raw = np.array([[1.0, 0.0, 0.5], [2.0, 1.0, 0.5]], dtype=np.float32)
    buf.ingest_xyz(raw, frame_id="odom", accumulate_map=False)
    frame_bytes = buf.pull_binary(mode="live", transform_live_fn=lambda p: p + np.array([10.0, 20.0, 0.0], dtype=np.float32))
    hlen = struct.unpack("<I", frame_bytes[:4])[0]
    head = json.loads(frame_bytes[4 : 4 + hlen].decode("utf-8"))
    pts = np.frombuffer(frame_bytes[4 + hlen :], dtype="<f4").reshape((-1, 3))
    assert head["type"] == "scan"
    assert pts[0, 0] == pytest.approx(11.0, abs=1e-4)
    assert buf._scan_pts[0, 0] == pytest.approx(1.0, abs=1e-4)

    # 1b. local_init relocalize_global_2d_3d(..., full_map_fallback=False) stays near init_xyzyaw on symmetric walls
    room_a_x = np.linspace(-2.0, 2.0, 25)
    room_a_y = np.linspace(-2.0, 2.0, 25)
    walls_a = np.vstack([
        np.column_stack((room_a_x, np.full_like(room_a_x, 2.0))),
        np.column_stack((room_a_x, np.full_like(room_a_x, -2.0))),
        np.column_stack((np.full_like(room_a_y, 2.0), room_a_y)),
        np.column_stack((np.full_like(room_a_y, -2.0), room_a_y)),
    ])
    zs = np.linspace(0.0, 1.2, 6)
    map_room_a = np.vstack([np.column_stack((walls_a, np.full(len(walls_a), z))) for z in zs])
    map_room_b = map_room_a + np.array([18.0, 0.0, 0.0])
    map_two_rooms = np.vstack((map_room_a, map_room_b))
    res_local = relocalize_global_2d_3d(
        map_room_a,
        map_two_rooms,
        (17.7, 0.2, 0.0, 0.05),
        full_map_fallback=False,
        local_xy_radius_m=2.0,
    )
    lx, ly, _, _ = se3_to_xyzyaw(res_local.T_map_from_odom)
    assert math.hypot(lx - 18.0, ly - 0.0) < 0.8

    # 2. Sensor-sourced approach_object succeeds even with real planner bound, while unverified dict is blocked
    sg = FloorSceneGraph.from_yaml(ROOT / "config" / "floor_scene_graph.yaml")
    hal = MockX2HAL()
    fsm = TourGuideStateMachine(hal=hal, scene_graph=sg, device_path_fn=lambda _d: [])
    bad = fsm.approach_object("机械臂", locate_result={"found": True, "depth_valid": True, "distance_m": 2.0})
    assert bad["success"] is False
    good = fsm.approach_object(
        "机械臂",
        locate_result={
            "found": True,
            "depth_valid": True,
            "distance_m": 2.0,
            "bearing_deg": 0.0,
            "camera_source": "rgbd_head_front",
            "range_source": "rgbd_depth",
            "canonical_label": "机械臂",
        },
        blocking=True,
    )
    assert good["success"] is True

    # 3. _neutral_dispatch settles cleanly via SetMcAction STAND_DEFAULT(200) without triggering nod(3028)
    hal2 = AimDKX2HAL(enable_gestures=True, enable_locomotion=True)
    hal2._aimdk_bound = True
    preset_cli = MagicMock()
    preset_cli.service_is_ready.return_value = True
    hal2._srvs["set_mc_action"] = MagicMock()
    hal2._srvs["set_preset_motion"] = preset_cli
    hal2._srv_types.update(
        SetMcAction=NS(Request=lambda **kw: NS(**kw)),
        SetMcPresetMotion=NS(Request=lambda **kw: NS(**kw)),
    )
    hal2._msg_types.update(
        RequestHeader=lambda **kw: NS(**kw),
        McActionCommand=lambda **kw: NS(**kw),
        McAction=lambda **kw: NS(**kw),
        McControlArea=lambda **kw: NS(**kw),
        McPresetMotion=lambda **kw: NS(**kw),
    )
    with patch.object(hal2, "_call_service_async") as async_spy:
        assert hal2._neutral_dispatch(15, 22) is True
        preset_cli.call_async.assert_not_called()
        async_spy.assert_called_once()
