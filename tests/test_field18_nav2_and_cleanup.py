"""Field-18 tests covering Phase 1 patch cleanup, Nav2 MPPI stack, safety gate, exporter, & prior_reloc smoothing."""
from __future__ import annotations

import asyncio
import json
import math
from pathlib import Path
import struct
import zlib

import pytest
import yaml


def _make_minimal_png_gray(path: Path, width: int, height: int, gray_fn) -> None:
    rows = bytearray()
    for r in range(height):
        rows.append(0)
        for c in range(width):
            rows.append(int(gray_fn(r, c)) & 0xFF)
    compressed = zlib.compress(bytes(rows))

    def _chunk(tag: bytes, payload: bytes) -> bytes:
        crc = zlib.crc32(tag + payload) & 0xFFFFFFFF
        return struct.pack(">I", len(payload)) + tag + payload + struct.pack(">I", crc)

    ihdr = struct.pack(">IIBBBBB", width, height, 8, 0, 0, 0, 0)
    png = b"\x89PNG\r\n\x1a\n" + _chunk(b"IHDR", ihdr) + _chunk(b"IDAT", compressed) + _chunk(b"IEND", b"")
    path.write_bytes(png)


def test_cloud_openai_health_and_real_mcp_tool_names() -> None:
    from brain_server.adapters.cloud_openai import CloudOpenAiAdapter
    from brain_server.agent import mcp_client, react_orchestrator

    adapter = CloudOpenAiAdapter(rag_engine=None)  # type: ignore[arg-type]
    h = asyncio.run(adapter.health())
    assert h.mode == "cloud_api"
    assert isinstance(h.healthy, bool)

    orch_src = Path(react_orchestrator.__file__).read_text(encoding="utf-8")
    client_src = Path(mcp_client.__file__).read_text(encoding="utf-8")
    for phantom in ("skill.turn_and_approach", "speech.explain_node", "expression.play_gesture"):
        if phantom == "speech.explain_node":
            assert phantom in orch_src
        else:
            assert phantom not in orch_src
            assert phantom not in client_src
    assert "motion.turn_and_approach" in orch_src
    assert '"body."' in client_src


def test_speech_service_quiet_rms_default() -> None:
    import inspect
    from brain_server.speech_service import SpeechRuntime, preprocess_asr_audio

    sig_pre = inspect.signature(preprocess_asr_audio)
    sig_rt = inspect.signature(SpeechRuntime.transcribe)
    assert sig_pre.parameters["min_rms"].default is None
    assert sig_rt.parameters["min_rms"].default is None


def test_sensor_geometry_single_source_of_truth() -> None:
    from agibot_x2_hal import lidar_safety, nav2_cmd_vel_bridge, sensor_geometry

    assert sensor_geometry.NAV2_HARD_BRAKE_FRONT_M == pytest.approx(0.48)
    assert lidar_safety.CHEST_LIDAR_GROUND_Z_M == pytest.approx(sensor_geometry.CHEST_LIDAR_GROUND_Z_M)
    gate = nav2_cmd_vel_bridge.Nav2SafetyGate()
    assert gate.hard_brake_front_m == pytest.approx(sensor_geometry.NAV2_HARD_BRAKE_FRONT_M)


def test_nav2_safety_gate_enforces_all_guardrails() -> None:
    from agibot_x2_hal.nav2_cmd_vel_bridge import Nav2SafetyGate

    gate = Nav2SafetyGate()
    now = 100.0
    gate.note_cmd_received(now)

    # 1. Locked chassis rejects movement
    assert gate.filter_twist(0.3, 0.0, 0.2, now) == (0.0, 0.0, 0.0, "locomotion_locked")

    # 2. Unlock + STAND_DEFAULT without fresh safety/MC/sensor heartbeats fails closed
    gate.update_safety_state(estop=False, enable_locomotion=True, now_mono=now)
    assert gate.filter_twist(0.3, 0.0, 0.0, now + 0.02) == (0.0, 0.0, 0.0, "mc_state_stale")

    gate.update_mc_state("STAND_DEFAULT", 200, now_mono=now)
    # Without sensors, ALL velocities (forward, lateral, reverse, rotation) fail closed
    assert gate.filter_twist(0.3, 0.1, 0.2, now + 0.02) == (0.0, 0.0, 0.0, "safety_sensors_stale")
    assert gate.filter_twist(-0.1, 0.0, 0.2, now + 0.02) == (0.0, 0.0, 0.0, "safety_sensors_stale")

    # Feed fresh clear E1R + RGB-D observations -> clamped movement allowed
    gate.update_lidar_observation(None, valid=True, now_mono=now)
    gate.update_rgbd_observation(None, valid=True, now_mono=now)
    vx, vy, wz, reason = gate.filter_twist(1.2, 0.5, -2.0, now + 0.05)
    assert reason == "ok"
    assert (vx, vy, wz) == pytest.approx((0.45, 0.20, -0.65))

    # 3. E-STOP overrides everything
    gate.update_safety_state(estop=True, enable_locomotion=True, now_mono=now + 0.06)
    assert gate.filter_twist(0.2, 0.0, 0.0, now + 0.06) == (0.0, 0.0, 0.0, "estop_active")
    gate.update_safety_state(estop=False, enable_locomotion=True, now_mono=now + 0.06)

    # 4. Disallowed or UNKNOWN MC posture blocks motion
    gate.update_mc_state("UNKNOWN", 0, now_mono=now + 0.07)
    assert gate.filter_twist(0.2, 0.0, 0.0, now + 0.07)[3].startswith("mc_posture_blocked")
    gate.update_mc_state("SIT_DOWN", 400, now_mono=now + 0.07)
    assert gate.filter_twist(0.2, 0.0, 0.0, now + 0.07)[3].startswith("mc_posture_blocked")
    gate.update_mc_state("LOCOMOTION_DEFAULT", 300, now_mono=now + 0.07)

    # 5. Forward hard brake below 0.48m zeros forward vx while allowing backup & spin recovery
    gate.update_lidar_observation(0.35, valid=True, now_mono=now + 0.08)
    vx_f, vy_f, wz_f, r_f = gate.filter_twist(0.3, 0.0, 0.4, now + 0.08)
    assert (vx_f, r_f) == (0.0, "hard_brake_forward")
    assert wz_f == pytest.approx(0.4)
    vx_b, _, _, r_b = gate.filter_twist(-0.15, 0.0, 0.0, now + 0.08)
    assert vx_b == pytest.approx(-0.15)
    assert r_b == "ok"
    gate.update_lidar_observation(None, valid=True, now_mono=now + 0.08)

    # 6. Watchdog timeout after >0.35s returns zeros
    assert gate.filter_twist(0.3, 0.0, 0.0, now + 0.40) == (0.0, 0.0, 0.0, "watchdog_timeout")

    # 7. RC override cooldown blocks motion for 3s
    gate.update_safety_state(estop=False, enable_locomotion=True, now_mono=now + 2.4)
    gate.update_mc_state("LOCOMOTION_DEFAULT", 300, now_mono=now + 2.4)
    gate.note_cmd_received(now + 1.0)
    gate.trigger_rc_override(now + 1.0)
    assert gate.filter_twist(0.2, 0.0, 0.0, now + 2.5) == (0.0, 0.0, 0.0, "rc_override_cooldown")
    gate.update_safety_state(estop=False, enable_locomotion=True, now_mono=now + 4.05)
    gate.update_mc_state("LOCOMOTION_DEFAULT", 300, now_mono=now + 4.05)
    gate.update_lidar_observation(None, valid=True, now_mono=now + 4.05)
    gate.update_rgbd_observation(None, valid=True, now_mono=now + 4.05)
    gate.note_cmd_received(now + 4.05)
    assert gate.filter_twist(0.2, 0.0, 0.0, now + 4.1)[:3] == pytest.approx((0.2, 0.0, 0.0))


def test_nav2_params_yaml_and_map_export(tmp_path: Path) -> None:
    root = Path(__file__).resolve().parents[1]
    params_path = root / "ros2_ws/src/tour_guide_bringup/config/nav2_x2_params.yaml"
    cfg = yaml.safe_load(params_path.read_text(encoding="utf-8"))

    for key in ("bt_navigator", "controller_server", "planner_server", "behavior_server", "local_costmap", "global_costmap", "velocity_smoother"):
        assert key in cfg
    assert cfg["controller_server"]["ros__parameters"]["FollowPath"]["plugin"] == "nav2_mppi_controller::MPPIController"
    assert cfg["planner_server"]["ros__parameters"]["GridBased"]["plugin"] == "nav2_smac_planner/SmacPlanner2D"
    assert cfg["global_costmap"]["global_costmap"]["ros__parameters"]["keepout_filter"]["plugin"] == "nav2_costmap_2d::KeepoutFilter"

    from tour_guide_bringup.nav2_map_export import export_nav2_maps

    map_dir = tmp_path / "src_map"
    map_dir.mkdir()
    # 20x20 grid at 0.1m/px -> covers [-1.0, 1.0] x [-1.0, 1.0]
    _make_minimal_png_gray(map_dir / "map.png", 20, 20, lambda r, c: 0 if r == 0 else 254)
    (map_dir / "meta.json").write_text(json.dumps({"resolution": 0.1, "origin": [-1.0, -1.0, 0.0]}), encoding="utf-8")

    scene_yaml = tmp_path / "scene.yaml"
    scene_yaml.write_text(
        yaml.safe_dump(
            {
                "nodes": {
                    "dev_a": {
                        "footprint_polygon": [[-0.25, -0.25], [0.25, -0.25], [0.25, 0.25], [-0.25, 0.25]],
                    }
                }
            }
        ),
        encoding="utf-8",
    )

    out_dir = tmp_path / "nav2_out"
    res = export_nav2_maps(map_dir, scene_yaml, out_dir)
    assert res["width"] == 20 and res["height"] == 20
    assert res["keepout_polygons"] == 1
    assert res["keepout_cells"] >= 16
    assert (out_dir / "map.pgm").is_file()
    assert (out_dir / "map.yaml").is_file()
    assert (out_dir / "keepout_mask.pgm").is_file()
    assert (out_dir / "keepout_mask.yaml").is_file()


def test_ros2_nav2_backend_mock_dispatch_and_cancel() -> None:
    from robot_mcp.adapters.nav_backends import DynamicAStarNavBackend, Ros2Nav2Backend

    sent_goals = []
    cancelled = []

    class _FakeGoalHandle:
        def cancel_goal_async(self):
            cancelled.append(True)

    class _FakeFuture:
        def done(self):
            return True

        def result(self):
            return _FakeGoalHandle()

    class _FakeActionClient:
        def wait_for_server(self, timeout_sec: float = 0.5) -> bool:
            return True

        def send_goal_async(self, goal):
            sent_goals.append(goal)
            return _FakeFuture()

    try:
        import nav2_msgs.action  # noqa: F401
    except Exception:
        pytest.skip("nav2_msgs not installed in this container")

    fb = DynamicAStarNavBackend()
    backend = Ros2Nav2Backend(fallback_backend=fb, action_client=_FakeActionClient())
    resp = backend.navigate_to_pose(x=2.5, y=-1.0, yaw=math.pi / 2.0, label="arm")
    assert resp["success"] is True
    assert resp["dispatched"] is True
    assert resp["backend"] == "ros2_nav2"
    assert len(sent_goals) == 1
    assert sent_goals[0].pose.pose.position.x == pytest.approx(2.5)
    assert sent_goals[0].pose.pose.position.y == pytest.approx(-1.0)

    c_resp = backend.cancel("test_stop")
    assert c_resp["ok"] is True
    assert len(cancelled) == 1


def test_prior_reloc_blend_and_jump_delta() -> None:
    pytest.importorskip("numpy")
    pytest.importorskip("rclpy")
    from tour_guide_bringup.prior_reloc import make_se3_xy_yaw, se3_to_xyzyaw
    from tour_guide_bringup.prior_reloc_node import _blend_se3, _pose_delta_xy_yaw

    t_old = make_se3_xy_yaw(0.0, 0.0, 0.0, math.radians(170.0))
    t_new = make_se3_xy_yaw(1.0, 0.0, 0.2, math.radians(-170.0))
    d_xy, d_yaw = _pose_delta_xy_yaw(t_old, t_new)
    assert d_xy == pytest.approx(1.0)
    assert math.degrees(d_yaw) == pytest.approx(20.0, abs=1e-4)

    blended = _blend_se3(t_old, t_new, alpha=0.5)
    bx, by, bz, byaw = se3_to_xyzyaw(blended)
    assert bx == pytest.approx(0.5)
    assert by == pytest.approx(0.0)
    assert bz == pytest.approx(0.1)
    assert abs(math.degrees(byaw)) == pytest.approx(180.0, abs=1e-3)
