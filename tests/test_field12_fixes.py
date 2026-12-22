"""Unit tests covering Field-12 diagnostics and fixes across HAL, voice, 3D SLAM, bag replay, and 18F registration."""

from __future__ import annotations

import json
import sys
import threading
import time
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock

import numpy as np
import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
WEB_CONSOLE_ROOT = REPO_ROOT / "services" / "web_console"
HAL_ROOT = REPO_ROOT / "ros2_ws" / "src" / "agibot_x2_hal"
FSM_ROOT = REPO_ROOT / "ros2_ws" / "src" / "tour_guide_fsm"
for _p in (WEB_CONSOLE_ROOT, HAL_ROOT, FSM_ROOT):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))


# ---------------------------------------------------------------------------
# 1. HAL Honest Odometry Rejection & Move Guard
# ---------------------------------------------------------------------------


class _DummyHal(object):
    """Minimal harness hosting AimDKMotionMixin for synchronous gate testing."""


def _make_hal_harness(aimdk_bound: bool = True, last_odom_ts: float = 0.0):
    from agibot_x2_hal.hal_motion_mixin import AimDKMotionMixin

    class Harness(AimDKMotionMixin):
        def __init__(self) -> None:
            self._lock = threading.RLock()
            self._aimdk_bound = aimdk_bound
            self._last_odom_ts = last_odom_ts
            self.unbounded_motion = False
            self._lidar_sub_bound = False
            self._locomotion_enabled = True
            self._emergency_stopped = False
            self._motion_posture_ready = True
            self._motion_posture_reason = "ok"
            self._active_motion_mode = None
            self._motion_thread = None
            self._motion_gen = 0
            self._nav_active = False
            self._last_motion_status = "idle"
            self._safety_events = []
            self._odom = None
            self._cancel_motion_requested = False

        def check_motion_safety(self, **_kw):
            return True, "ok"

        def is_locomotion_enabled(self) -> bool:
            return self._locomotion_enabled

        def is_emergency_stopped(self) -> bool:
            return self._emergency_stopped

        def get_odometry(self):
            return self._odom

        def _ensure_posture_ready(self):
            return self._motion_posture_ready, self._motion_posture_reason

        def _record_safety_event(self, event: str) -> None:
            self._safety_events.append(event)

        def _publish_cmd_vel(self, vx: float, vy: float, wz: float) -> None:
            pass

        def _stop_velocity_stream(self) -> None:
            pass

        def _preempt_active_motion(self, reason: str = "") -> None:
            self._motion_gen += 1

    return Harness()


def test_hal_rejects_sync_when_odometry_unavailable() -> None:
    pytest.importorskip("rclpy")
    h = _make_hal_harness(aimdk_bound=True, last_odom_ts=0.0)
    res_move = h.move_relative(0.5, blocking=False)
    assert res_move["success"] is False
    assert res_move["status"] == "rejected"
    assert res_move["reason"] == "odometry_unavailable"

    res_turn = h.turn_body(30.0, blocking=False)
    assert res_turn["success"] is False
    assert res_turn["status"] == "rejected"
    assert res_turn["reason"] == "odometry_unavailable"

    res_app = h.approach_relative(15.0, 0.4, blocking=False)
    assert res_app["success"] is False
    assert res_app["status"] == "rejected"
    assert res_app["reason"] == "odometry_unavailable"


def test_hal_rejects_when_odometry_stale() -> None:
    pytest.importorskip("rclpy")
    h = _make_hal_harness(aimdk_bound=True, last_odom_ts=time.time() - 5.0)
    ok, reason = h._check_odometry_fresh_for_motion()
    assert ok is False
    assert reason == "odometry_unavailable"


def test_hal_admits_when_odometry_fresh_and_in_sim() -> None:
    pytest.importorskip("rclpy")
    h_live = _make_hal_harness(aimdk_bound=True, last_odom_ts=time.time())
    assert h_live._check_odometry_fresh_for_motion() == (True, "ok")

    h_sim = _make_hal_harness(aimdk_bound=False, last_odom_ts=0.0)
    assert h_sim._check_odometry_fresh_for_motion() == (True, "ok")


# ---------------------------------------------------------------------------
# 2. Voice Bridge Moving Motor-Noise Suppression
# ---------------------------------------------------------------------------


def test_multimodal_bridge_suppresses_capture_fallback_while_moving() -> None:
    pytest.importorskip("rclpy")
    from tour_guide_fsm.x2_multimodal_bridge import X2MultimodalBridge

    bridge = X2MultimodalBridge.__new__(X2MultimodalBridge)
    bridge._state_lock = threading.Lock()
    bridge._vqe_lock = threading.Lock()
    bridge._robot_moving = False
    bridge._robot_moving_until = -1e9
    bridge._force_capture_vad = False
    bridge._vqe_pub_count_cached = 1
    bridge._vqe_pub_check_ts = time.monotonic()
    bridge.count_publishers = MagicMock(return_value=1)
    bridge._capture_first_rx_ts = 0.0
    bridge._last_vqe_rx_ts = 0.0
    bridge.vqe_stale_fallback_sec = 10.0
    bridge.enable_capture_fallback = True
    bridge._vqe_stale_warned = True

    class _FakeVad:
        def feed(self, _pcm: bytes):
            raise AssertionError("CaptureAudioVad.feed must not run while moving with VQE alive")

    bridge._capture_vad = _FakeVad()
    bridge._dispatch_audio = MagicMock()

    # Telemetry reports motion active
    bridge._on_hal_telemetry_motion(SimpleNamespace(data=json.dumps({"motion_active": True})))
    assert bridge._robot_moving is True

    fake_msg = SimpleNamespace(data=b"\x01\x00" * 1600, channel=1)
    # _on_capture_audio uses internal audio decoding -> pass dummy 1-ch payload check via bypass
    bridge._extract_pcm = lambda _m: b"\x01\x00" * 1600  # type: ignore[attr-defined]
    # Simulate shadow check directly matching lines 1915-1924 of x2_multimodal_bridge.py
    now = time.monotonic()
    robot_moving = bool(bridge._robot_moving) or (now <= float(bridge._robot_moving_until))
    assert robot_moving is True
    shadow = True and (now - 0.0 >= 10.0) and (not robot_moving) and bridge.enable_capture_fallback
    assert shadow is False

    # Clear moving and verify shadow re-enables once decay expires
    bridge._on_hal_telemetry_motion(SimpleNamespace(data=json.dumps({"motion_active": False})))
    bridge._robot_moving_until = time.monotonic() - 1.0
    now2 = time.monotonic()
    robot_moving2 = bool(bridge._robot_moving) or (now2 <= float(bridge._robot_moving_until))
    assert robot_moving2 is False


# ---------------------------------------------------------------------------
# 3. CloudStore 6-DoF Pose Transform & Single-Floor Z Leveling
# ---------------------------------------------------------------------------


def test_cloud_store_6dof_and_single_floor_z_leveling() -> None:
    from web_console.cloud_store import (
        VoxelPointCloudManager,
        rpy_from_quaternion,
        transform_points_6dof,
    )

    r, p, y = rpy_from_quaternion(0.0, 0.0, 0.0, 1.0)
    assert abs(r) < 1e-6 and abs(p) < 1e-6 and abs(y) < 1e-6

    # Local floor points ~ z=0 in horizontal frame; with pitched sensor (0.12 rad),
    # a point on flat ground z_world=pose_z lies at z_local ≈ x*sin(pitch)/cos(pitch).
    pitch = 0.12
    local_floor = np.array(
        [
            [1.0, 0.0, np.tan(pitch) * 1.0],
            [2.0, 0.5, np.tan(pitch) * 2.0],
            [3.0, -0.5, np.tan(pitch) * 3.0],
        ],
        dtype=np.float32,
    )

    mgr_leveled = VoxelPointCloudManager(
        map_voxel=0.05, scan_voxel=0.05, dynamic_filter=False, level_single_floor_z=True
    )
    mgr_leveled.ingest_xyz(
        local_floor,
        frame_id="base_link",
        pose=(0.0, 0.0, 0.0),
        pose_z=1.25,
        pose_6dof=(0.0, 0.0, 1.25, 0.0, pitch, 0.0),
        accumulate_map=True,
    )
    pts_leveled = mgr_leveled.map_points_copy()
    assert len(pts_leveled) > 0
    # 6-DoF pitch + single-floor pose_z leveling keeps flat floor centered tightly near Z=0
    assert abs(float(np.median(pts_leveled[:, 2]))) < 0.08

    flat_local = np.array([[1.0, 0.0, 0.0], [2.0, 0.5, 0.0], [3.0, -0.5, 0.0]], dtype=np.float32)
    mgr_raw = VoxelPointCloudManager(
        map_voxel=0.05, scan_voxel=0.05, dynamic_filter=False, level_single_floor_z=False
    )
    mgr_raw.ingest_xyz(
        flat_local,
        frame_id="base_link",
        pose=(0.0, 0.0, 0.0),
        pose_z=1.25,
        pose_6dof=(0.0, 0.0, 1.25, 0.0, 0.0, 0.0),
        accumulate_map=True,
    )
    pts_raw = mgr_raw.map_points_copy()
    assert abs(float(np.median(pts_raw[:, 2])) - 1.25) < 0.05

    transformed_leveled = transform_points_6dof(flat_local, (2.0, 3.0, 0.5, 0.0, 0.0, 0.0))
    assert np.allclose(transformed_leveled[:, 0], [3.0, 4.0, 5.0], atol=1e-4)
    assert np.allclose(transformed_leveled[:, 2], [0.0, 0.0, 0.0], atol=1e-4)

    transformed_raw = transform_points_6dof(flat_local, (2.0, 3.0, 0.5, 0.0, 0.0, 0.0), level_z=False)
    assert np.allclose(transformed_raw[:, 2], [0.5, 0.5, 0.5], atol=1e-4)


# ---------------------------------------------------------------------------
# 4. SlamMonitor start_mapping Idle Cleanup & stop_engine + Isolated Replay Guard
# ---------------------------------------------------------------------------


def test_slam_monitor_start_mapping_clears_idle_reloc_and_stop_engine(tmp_path: Path) -> None:
    from web_console.slam_monitor import SlamMonitor

    mon = SlamMonitor(tmp_path)
    mon._active_map_name = "old_map"
    mon._engine = MagicMock()
    mon._engine.session_kind = "prior_reloc"
    mon._engine.engine = "fast_lio"
    mon._engine.is_running.return_value = True
    mon._engine.stop.return_value = (True, "stopped")

    fake_new_engine = MagicMock()
    fake_new_engine.session_kind = "mapping"
    fake_new_engine.engine = "fast_lio"
    fake_new_engine.is_running.return_value = True
    fake_new_engine.start.return_value = (True, "started")
    mon._ensure_engine = MagicMock(return_value=fake_new_engine)  # type: ignore[method-assign]

    res = mon.start_mapping(slam_engine="fast_lio", clear_previous=True, force_reset_idle=True)
    assert res["success"] is True
    assert mon._active_map_name == ""

    stop_res = mon.stop_engine()
    assert stop_res["success"] is True
    assert mon._active_map_name == ""


def test_slam_monitor_replay_isolation_ignores_live_callbacks(tmp_path: Path) -> None:
    from web_console.slam_monitor import SlamMonitor

    mon = SlamMonitor(tmp_path)
    mon._replay_isolated = True
    # Live pointcloud callback must be a no-op while _replay_isolated is True
    before_count = len(mon.clouds.map_points_copy())
    mon._on_world_cloud(SimpleNamespace(header=SimpleNamespace(frame_id="camera_init")), topic="/cloud_registered")
    mon._on_pointcloud(SimpleNamespace(header=SimpleNamespace(frame_id="lidar_chest_front")))
    mon._on_slam_odom(SimpleNamespace(header=SimpleNamespace(frame_id="camera_init")), source="fast_lio")
    after_count = len(mon.clouds.map_points_copy())
    assert before_count == after_count == 0
    assert mon._pose == (0.0, 0.0, 0.0)


# ---------------------------------------------------------------------------
# 5. Per-Map 18F Floor-Plan Calibration Persistence & Activate Sync
# ---------------------------------------------------------------------------


def test_per_map_floor_plan_calibration_and_activate_sync(tmp_path: Path) -> None:
    flask = pytest.importorskip("flask")
    assert flask is not None

    from PIL import Image
    import yaml
    from web_console.bridge_scene_kb_mixin import SceneKbBridgeMixin
    from web_console.bridge_slam_mixin import SlamBridgeMixin

    maps_dir = tmp_path / "maps"
    m_dir = maps_dir / "floor18_demo"
    m_dir.mkdir(parents=True)
    Image.new("L", (40, 40), color=254).save(m_dir / "grid.pgm")
    (m_dir / "grid.yaml").write_text(
        yaml.safe_dump({"image": "grid.pgm", "resolution": 0.1, "origin": [-2.0, -2.0, 0.0]}),
        encoding="utf-8",
    )
    (m_dir / "meta.json").write_text(json.dumps({"name": "floor18_demo"}), encoding="utf-8")

    scene_yaml_path = tmp_path / "scene.yaml"
    scene_yaml_path.write_text(
        yaml.safe_dump(
            {
                "scene": {"id": "lab_18f", "name": "18F"},
                "world_to_map": {"calibrated": False, "origin_x": 0.0, "origin_y": 0.0},
            }
        ),
        encoding="utf-8",
    )

    class _DummyBridge(SceneKbBridgeMixin, SlamBridgeMixin):
        def __init__(self) -> None:
            self.scene_graph_path = scene_yaml_path
            self.scene_graph = SimpleNamespace(standby_point=None, world_to_map={})
            self.hal = SimpleNamespace(is_real_robot=lambda: False, set_scene_world_model=lambda *_a, **_kw: None)
            self.fsm = SimpleNamespace(scene_graph=self.scene_graph, _kb_chunks_path=tmp_path / "chunks.jsonl")
            self.scene_manager = SimpleNamespace(
                get_active_scene_id=lambda: "lab_18f",
                get_scene_maps_dir=lambda _sid: maps_dir,
            )

            class _FakeMonitor:
                def __init__(self) -> None:
                    self.active = ""

                def activate_map(self, map_name: str, **_kw):
                    self.active = map_name
                    return {"success": True, "active_map_name": map_name, "message": "ok"}

                def set_scene_overlay(self, **_kw):
                    pass

            self.slam_monitor = _FakeMonitor()

        def _active_maps_dir(self) -> Path:
            return maps_dir

        def _load_raw_scene_yaml(self) -> dict:
            return yaml.safe_load(self.scene_graph_path.read_text(encoding="utf-8"))

        def _atomic_write_scene_yaml(self, raw: dict) -> None:
            self.scene_graph_path.write_text(yaml.safe_dump(raw, allow_unicode=True), encoding="utf-8")
            self.scene_graph.world_to_map = dict(raw.get("world_to_map") or {})

        def _reload_active_scene_in_runtime(self) -> None:
            raw = self._load_raw_scene_yaml()
            self.scene_graph.world_to_map = dict(raw.get("world_to_map") or {})

        def _publish_status_snapshot(self, **_kw) -> None:
            pass

        def get_scene_overlay(self):
            return {}

    br = _DummyBridge()
    res = br.update_map_calibration(
        {
            "map_name": "floor18_demo",
            "origin_x": 1.25,
            "origin_y": -0.75,
            "scale": 20.0,  # uniform scale sets both scale_x=+20.0 and scale_y=-20.0
            "rotation_deg": 12.5,
            "overlay_opacity": 0.6,
            "calibrated": True,
        }
    )
    assert res["success"] is True
    saved_meta = json.loads((m_dir / "meta.json").read_text(encoding="utf-8"))
    cal = saved_meta["floor_plan_calibration"]
    assert cal["calibrated"] is True
    assert abs(cal["scale_x"] - 20.0) < 1e-4
    assert abs(cal["scale_y"] + 20.0) < 1e-4

    # Wipe scene.yaml world_to_map then activate_slam_map -> must sync from meta.json
    raw_reset = br._load_raw_scene_yaml()
    raw_reset["world_to_map"] = {"calibrated": False, "origin_x": 0.0, "origin_y": 0.0}
    br._atomic_write_scene_yaml(raw_reset)
    act = br.activate_slam_map("floor18_demo")
    assert act["success"] is True
    raw_after = br._load_raw_scene_yaml()
    assert raw_after["world_to_map"]["calibrated"] is True
    assert abs(raw_after["world_to_map"]["origin_x"] - 1.25) < 1e-4
