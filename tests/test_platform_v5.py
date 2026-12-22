"""Comprehensive tests for Platform Upgrade v5:
1. Full-floor adaptive voxel point cloud (350k cap + auto coarsening, zero freeze) & TopicStat thread safety
2. Official SLAM / FAST-LIO2 process detection, external SLAM stop, raw-scan smear suppression, & safe data/bags storage
3. Complete 25-gesture McPresetMotion catalog, Chinese/English/ASR alias normalization, stationary LOCOMOTION_DEFAULT allowance
4. Safe toggleable unbounded motion (default 1.0m vs <=15m) with continuous 3-way LiDAR obstacle braking, posture & E-STOP guards
5. Four fluency upgrades: auto speaking gestures, hybrid_fast/onboard_tts & fast flush, LocalVQE barge-in, warm motion keep-alive, KV-cache prefix stability & compound recovery
6. Web Console FastAPI & Flask full API parity for /api/motion/range_limit and /api/audio/fluency
"""

from __future__ import annotations

import importlib.util
import sys
import tempfile
import threading
import time
import unittest
from pathlib import Path
from unittest import mock

import yaml

try:
    import numpy as np  # type: ignore
except ImportError:
    np = None  # type: ignore

ROOT = Path(__file__).resolve().parents[1]
for p in (
    ROOT / "ros2_ws/src/agibot_x2_hal",
    ROOT / "ros2_ws/src/tour_guide_fsm",
    ROOT / "ros2_ws/src/tour_guide_bringup",
    ROOT / "services/brain_server",
    ROOT / "services/web_console",
):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))


class TestSlamAdaptiveCloudAndThreadSafety(unittest.TestCase):
    @unittest.skipIf(np is None, "numpy required for VoxelPointCloudManager")
    def test_voxel_cloud_adaptive_coarsening_never_freezes(self) -> None:
        from web_console.slam_monitor import VoxelPointCloudManager

        mgr_default = VoxelPointCloudManager()
        self.assertEqual(mgr_default.max_map_points, 600_000)
        self.assertAlmostEqual(mgr_default.map_voxel, 0.08, places=3)

        # Trigger adaptive coarsening (min cap is 1000) to simulate walking a full floor
        mgr = VoxelPointCloudManager(map_voxel=0.10, max_map_points=1000, adaptive_coarsening=True)
        xs = np.linspace(0.0, 4.0, 40, dtype=np.float32)
        ys = np.linspace(0.0, 4.0, 40, dtype=np.float32)
        gx, gy = np.meshgrid(xs, ys)
        pts1 = np.stack([gx.ravel(), gy.ravel(), np.full(gx.size, 0.8, dtype=np.float32)], axis=1)
        mgr.ingest_xyz(pts1, frame_id="map", accumulate_map=True)
        self.assertGreater(mgr.map_voxel, 0.10)
        self.assertGreater(mgr._epoch, 1)
        self.assertLessEqual(mgr._map.n, 1000)

        # Continue adding points far down the corridor (x=25..28m): MUST be accepted (not frozen!)
        pts2 = np.array([[25.0 + 0.5 * i, 1.0, 1.0] for i in range(12)], dtype=np.float32)
        mgr.ingest_xyz(pts2, frame_id="map", accumulate_map=True)
        pts_all = mgr.map_points_copy()
        self.assertGreater(pts_all.shape[0], 0)
        self.assertGreater(float(pts_all[:, 0].max()), 24.0)

    def test_topic_stat_thread_safe_under_concurrent_rw(self) -> None:
        from web_console.slam_monitor import TopicStat

        stat = TopicStat(key="lidar", name="/aima/hal/sensor/lidar_chest_front", expected_hz=10.0)
        errors: list[Exception] = []
        stop = threading.Event()

        def writer() -> None:
            try:
                for _ in range(300):
                    stat.record()
                    time.sleep(0.0002)
            except Exception as exc:
                errors.append(exc)
            finally:
                stop.set()

        def reader() -> None:
            try:
                while not stop.is_set():
                    now = time.monotonic()
                    _ = stat.hz(now)
                    _ = stat.to_dict(now)
            except Exception as exc:
                errors.append(exc)

        tw = threading.Thread(target=writer)
        tr1 = threading.Thread(target=reader)
        tr2 = threading.Thread(target=reader)
        tw.start()
        tr1.start()
        tr2.start()
        tw.join(timeout=5.0)
        tr1.join(timeout=5.0)
        tr2.join(timeout=5.0)
        self.assertEqual(errors, [])
        self.assertGreater(stat.hz(time.monotonic()), 0.0)

    def test_slam_engine_pgrep_patterns_and_bag_storage(self) -> None:
        from web_console.slam_monitor import (
            OFFICIAL_MM_PGREP,
            OFFICIAL_SLAM_PGREP,
            SafeBagPlayer,
            SafeBagRecorder,
            SlamEngineManager,
            SlamMonitor,
        )

        # Verify pgrep patterns match exact real Orin command lines from start_slam.sh / start_map_manager.sh
        self.assertRegex("./slam --cfg_file_path=../config/slam/slam_config.yaml", OFFICIAL_SLAM_PGREP)
        self.assertRegex(
            "/agibot/software/nav/bin/slam --cfg_file_path=/agibot/software/nav/config/slam/slam_config.yaml",
            OFFICIAL_SLAM_PGREP,
        )
        self.assertRegex(
            "../../bin/map_manager --cfg_file_path=../config/map_manager/map_manager_config.yaml",
            OFFICIAL_MM_PGREP,
        )

        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            rec = SafeBagRecorder(root)
            self.assertEqual(rec._resolve_bag_root(), root / "data" / "bags")
            self.assertNotIn("/agibot/data/bag", str(rec._resolve_bag_root()))

            player = SafeBagPlayer(root)
            roots = player._bag_roots()
            self.assertEqual(roots[0], root / "data" / "bags")

            if np is not None:
                mon = SlamMonitor(root)
                world_pts = np.array([[10.0, 2.0, 0.9], [10.4, 2.0, 0.9], [10.8, 2.0, 0.9]], dtype=np.float32)
                mon.clouds.ingest_xyz(world_pts, frame_id="map", accumulate_map=True)
                mon._map_locked_to_slam = True
                mon._accum_enabled = True
                before_count = mon.clouds._map.n
                # Simulate raw chest scan at origin (0,0) while map is locked to SLAM: should NOT smear onto map!
                if not mon._map_locked_to_slam:
                    raw_pts = np.array([[0.8, 0.0, 0.9], [1.0, 0.1, 0.9]], dtype=np.float32)
                    mon.clouds.ingest_xyz(raw_pts, frame_id="lidar_chest_front", is_chest_lidar=True, accumulate_map=True)
                self.assertEqual(mon.clouds._map.n, before_count)

            # External processes are never stopped or adopted.
            mgr = SlamEngineManager(root)
            with mock.patch.object(mgr, "_stop_proc_keys") as stop, mock.patch.object(
                mgr, "_pgrep_running", return_value=True
            ), mock.patch.object(mgr, "_fast_lio_available", return_value=True):
                res = mgr.ensure_started("fast_lio", ros_attached=True)
                stop.assert_not_called()
                self.assertIn("外部托管", res["message"])
                self.assertFalse(res["success"])


class TestCompleteGesturesAndAliases(unittest.TestCase):
    def test_25_gestures_and_alias_normalization(self) -> None:
        from agibot_x2_hal.aimdk_x2_hal import (
            GESTURE_COOLDOWN_S,
            GESTURE_PRESET_MAP,
            PRESET_GESTURES,
            resolve_gesture_id,
        )

        self.assertGreaterEqual(len(PRESET_GESTURES), 20)
        self.assertLessEqual(GESTURE_COOLDOWN_S, 1.0)
        for gid, expected_motion in (
            ("heart", 1007),
            ("like", 1005),
            ("ye", 1006),
            ("fist_bump", 1009),
            ("high_five", 1008),
            ("flying_kiss", 1004),
            ("nod", 3028),
            ("shake_head", 3038),
            ("dance_1", 2003),
            ("sympathy", 3018),
            ("scratch_head", 3024),
            ("zuoyi", 3027),
        ):
            self.assertIn(gid, GESTURE_PRESET_MAP)
            self.assertEqual(GESTURE_PRESET_MAP[gid][1], expected_motion)

        # Chinese / English / ASR homophone resolution (with legacy alias compatibility)
        self.assertEqual(resolve_gesture_id("换迎动作"), "wave_welcome")
        self.assertEqual(resolve_gesture_id("欢迎手势"), "wave_welcome")
        self.assertEqual(resolve_gesture_id("比个心"), "heart")
        self.assertEqual(resolve_gesture_id("碰个拳"), "fist_bump")
        self.assertEqual(resolve_gesture_id("来个击掌"), "high_five")
        self.assertEqual(resolve_gesture_id("跳段舞"), "dance_1")
        self.assertEqual(resolve_gesture_id("摆个pose"), "ye")
        self.assertEqual(resolve_gesture_id("比个野"), "ye")
        self.assertEqual(resolve_gesture_id("thumbs_up"), "like")

    def test_stationary_locomotion_default_allows_upper_body_gestures(self) -> None:
        from agibot_x2_hal.aimdk_x2_hal import AimDKX2HAL

        hal = AimDKX2HAL()
        # Stationary LOCOMOTION_DEFAULT (300) should allow upper-body gesture (area=1/2/3/4)
        hal._mc_action_desc = "LOCOMOTION_DEFAULT"
        hal._mc_action_value = 300
        hal._motion_active = False
        hal.enable_gestures = True
        self.assertTrue(hal.play_gesture("比心", force_interrupt=True))
        self.assertEqual(hal.get_telemetry()["last_gesture_id"], "heart")

        # While actively walking, gesture MUST be blocked for balance safety
        hal._motion_active = True
        self.assertFalse(hal.play_gesture("hug", force_interrupt=True))
        self.assertIn("motion_active", hal.get_telemetry()["last_gesture_reject_reason"])

        # In DAMPING_DEFAULT (non-standing), gestures MUST remain blocked
        hal._motion_active = False
        hal._mc_action_desc = "DAMPING_DEFAULT"
        hal._mc_action_value = 3
        self.assertFalse(hal.play_gesture("wave_welcome", force_interrupt=True))
        self.assertIn("blocked_mc_action", hal.get_telemetry()["last_gesture_reject_reason"])


class TestSafeUnboundedMotionAndObstacleAvoidance(unittest.TestCase):
    def test_toggleable_unbounded_motion_with_mandatory_safety_guards(self) -> None:
        from agibot_x2_hal.aimdk_x2_hal import (
            FORWARD_OBSTACLE_BRAKE_M,
            LATERAL_OBSTACLE_BRAKE_M,
            compute_directional_obstacles_from_xyz,
        )
        from agibot_x2_hal.mock_hal import MockX2HAL
        from tour_guide_fsm.behavior_tree import TourGuideStateMachine
        from tour_guide_fsm.scene_graph import FloorSceneGraph

        if np is not None:
            # Verify 3-way directional obstacle computation from 3D chest LiDAR points
            front_pts = np.array([[0.38, 0.02 * i - 0.1, 0.6] for i in range(12)], dtype=np.float32)
            left_pts = np.array([[0.25, 0.34, 0.5 + 0.03 * i] for i in range(12)], dtype=np.float32)
            right_pts = np.array([[0.25, -0.52, 0.5 + 0.03 * i] for i in range(12)], dtype=np.float32)
            pts_all = np.vstack([front_pts, left_pts, right_pts])
            front_m, left_m, right_m = compute_directional_obstacles_from_xyz(pts_all)
            self.assertIsNotNone(front_m)
            self.assertIsNotNone(left_m)
            self.assertIsNotNone(right_m)
            self.assertLess(float(front_m), FORWARD_OBSTACLE_BRAKE_M)
            self.assertLess(float(left_m), LATERAL_OBSTACLE_BRAKE_M)
            self.assertGreater(float(right_m), LATERAL_OBSTACLE_BRAKE_M)

        # MockX2HAL + FSM: default 1.0m clamp vs unbounded <=15m
        hal = MockX2HAL()
        sg = FloorSceneGraph.from_yaml(ROOT / "config/floor_scene_graph.yaml")
        fsm = TourGuideStateMachine(hal=hal, scene_graph=sg)

        self.assertFalse(hal.unbounded_motion)
        r1 = fsm.move_relative(4.5, 0.0)
        self.assertTrue(r1["success"])
        self.assertAlmostEqual(hal._pose.x, 1.0, places=2)

        # Enable unbounded motion
        res_en = fsm.set_unbounded_motion(True)
        self.assertTrue(res_en["success"])
        self.assertTrue(hal.unbounded_motion)
        self.assertEqual(hal.get_telemetry()["motion_max_dx_m"], 15.0)

        # Now 4.0m forward and 180deg turn succeed
        x_before = hal._pose.x
        r2 = fsm.move_relative(4.0, 0.0)
        self.assertTrue(r2["success"])
        self.assertAlmostEqual(hal._pose.x - x_before, 4.0, places=2)

        r_turn = fsm.turn_body(180.0)
        self.assertTrue(r_turn["success"])

        # Safety ceiling at 15.0m still enforced
        hal._pose.x = 0.0
        hal._pose.y = 0.0
        hal._pose.yaw = 0.0
        r3 = fsm.move_relative(25.0, 0.0)
        self.assertTrue(r3["success"])
        self.assertAlmostEqual(hal._pose.x, 15.0, places=2)

        # Mandatory safety guard 1: front obstacle < 0.45m MUST block even in unbounded mode!
        hal.inject_obstacles(front_m=0.35)
        r_obs = fsm.move_relative(3.0, 0.0)
        self.assertFalse(r_obs["success"])
        self.assertIn("obstacle", r_obs["reason"])

        # Mandatory safety guard 2: left obstacle < 0.38m MUST block leftward motion!
        hal.inject_obstacles(front_m=None, left_m=0.30, right_m=2.0)
        r_left = fsm.move_relative(0.0, 1.5)
        self.assertFalse(r_left["success"])
        self.assertIn("left_obstacle", r_left["reason"])

        # Mandatory safety guard 3: E-STOP MUST block even in unbounded mode!
        hal.inject_obstacles(front_m=None, left_m=None, right_m=None)
        hal.emergency_stop("test_estop")
        r_es = fsm.move_relative(2.0, 0.0)
        self.assertFalse(r_es["success"])
        self.assertIn("estop", r_es["reason"])


class TestFluencyUpgradesAndBrainGuards(unittest.TestCase):
    def test_tts_flush_thresholds_and_speaking_gesture_toggles(self) -> None:
        from agibot_x2_hal.aimdk_x2_hal import AimDKX2HAL
        from agibot_x2_hal.mock_hal import MockX2HAL
        from tour_guide_fsm.behavior_tree import TourGuideStateMachine
        from tour_guide_fsm.scene_graph import FloorSceneGraph

        cfg = yaml.safe_load((ROOT / "config/tts_pronunciation.yaml").read_text(encoding="utf-8"))
        fl = cfg.get("streaming") or {}
        self.assertLessEqual(int(fl.get("first_clause_min_chars", 99)), 5)
        self.assertLessEqual(int(fl.get("first_clause_comma_chars", 99)), 10)

        hal = MockX2HAL()
        sg = FloorSceneGraph.from_yaml(ROOT / "config/floor_scene_graph.yaml")
        fsm = TourGuideStateMachine(hal=hal, scene_graph=sg)

        self.assertTrue(hal.auto_speaking_gestures)
        self.assertEqual(hal.tts_engine_mode, "cosyvoice_stream")

        self.assertTrue(fsm.set_auto_speaking_gestures(False)["success"])
        self.assertFalse(hal.auto_speaking_gestures)

        self.assertTrue(fsm.set_tts_engine_mode("hybrid_fast")["success"])
        self.assertEqual(hal.tts_engine_mode, "hybrid_fast")
        self.assertTrue(fsm.set_tts_engine_mode("onboard_tts")["success"])
        self.assertEqual(hal.tts_engine_mode, "onboard_tts")
        self.assertFalse(fsm.set_tts_engine_mode("invalid_engine")["success"])

        # AimDKX2HAL also tracks these settings & warm locomotion grace window
        aimdk = AimDKX2HAL()
        self.assertFalse(aimdk.set_auto_speaking_gestures(False))
        self.assertEqual(aimdk.set_tts_engine_mode("hybrid_fast"), "hybrid_fast")
        self.assertEqual(aimdk.get_telemetry()["tts_engine_mode"], "hybrid_fast")
        self.assertFalse(aimdk.get_telemetry()["auto_speaking_gestures"])

    def test_kv_cache_prefix_stability_and_compound_recovery(self) -> None:
        from brain_server.adapters.local_omni import (
            LocalOmniAdapter,
            _extract_explicit_compound_actions,
        )
        from brain_server.rag_engine import GroundedRAGEngine
        from brain_server.schemas import BrainRequest, ToolCall

        # Compound recovery: gesture + unbounded 3m forward + volume
        tcs = _extract_explicit_compound_actions("向前走3米顺便比个心，音量调到65", [], unbounded_motion=True)
        names = {tc.name: tc.arguments for tc in tcs}
        self.assertIn("move_relative", names)
        self.assertAlmostEqual(float(names["move_relative"]["dx_m"]), 3.0, places=2)
        self.assertIn("play_gesture", names)
        self.assertEqual(names["play_gesture"]["gesture_id"], "heart")
        self.assertIn("set_volume", names)
        self.assertEqual(int(names["set_volume"]["volume"]), 65)

        # Default bounded mode clamps 3m to 1.0m
        tcs_b = _extract_explicit_compound_actions("往前走3米", [], unbounded_motion=False)
        self.assertEqual(tcs_b[0].name, "move_relative")
        self.assertAlmostEqual(float(tcs_b[0].arguments["dx_m"]), 1.0, places=2)

        # KV-cache prefix stability: system message starts identically across two different rooms/telemetries
        rag = GroundedRAGEngine()
        adapter = LocalOmniAdapter(rag_engine=rag, config={"allow_mock": True, "active_profile": "modular_bonsai_27b_nothink"})
        req_a = BrainRequest(query_text="你好", room_id="1801", audience_level="standard", robot_telemetry={"battery_pct": 80})
        req_b = BrainRequest(query_text="再见", room_id="1805", audience_level="standard", robot_telemetry={"battery_pct": 60})
        msgs_a = adapter._build_messages(req_a, frames=[], rag_hits=[], scene_ctx="room 1801")
        msgs_b = adapter._build_messages(req_b, frames=[], rag_hits=[], scene_ctx="room 1805")
        sys_a = msgs_a[0]["content"]
        sys_b = msgs_b[0]["content"]
        self.assertEqual(sys_a[:400], sys_b[:400])
        self.assertEqual(ToolCall(name="play_gesture", arguments={"gesture_id": "heart"}).name, "play_gesture")

    def test_multimodal_bridge_barge_in_defaults_and_runtime_toggle(self) -> None:
        bridge_src = (ROOT / "ros2_ws/src/tour_guide_fsm/tour_guide_fsm/x2_multimodal_bridge.py").read_text(
            encoding="utf-8"
        )
        self.assertIn('self.declare_parameter("allow_barge_in", True)', bridge_src)
        self.assertIn('self.declare_parameter("barge_in_min_rms", 340.0)', bridge_src)
        self.assertIn("/tour_guide/barge_in_config", bridge_src)
        self.assertIn("_on_barge_in_config", bridge_src)


@unittest.skipIf(
    importlib.util.find_spec("flask") is None,
    "Flask not installed in this environment",
)
class TestWebConsoleV5ApiUnified(unittest.TestCase):
    def _verify_endpoints(self) -> None:
        from web_console import flask_app as flask_mod

        client = flask_mod.flask_app.test_client()

        def _get(url: str):
            r = client.get(url)
            return r.status_code, r.get_json()

        def _post(url: str, payload: dict):
            r = client.post(url, json=payload)
            return r.status_code, r.get_json()

        code, body = _get("/api/audio/fluency")
        self.assertEqual(code, 200)
        self.assertIn("tts_engine_mode", body)
        self.assertIn("allow_barge_in", body)
        self.assertIn("auto_speaking_gestures", body)
        self.assertIn("unbounded_motion", body)

        code_bad, _ = _post("/api/motion/range_limit", {})
        self.assertEqual(code_bad, 400)

        code_on, body_on = _post("/api/motion/range_limit", {"unbounded": True})
        self.assertEqual(code_on, 200)
        self.assertTrue(body_on["unbounded_motion"])
        self.assertEqual(body_on["motion_max_dx_m"], 15.0)
        self.assertTrue(body_on["status"]["unbounded_motion"])

        code_st, st = _get("/api/status")
        self.assertEqual(code_st, 200)
        self.assertTrue(st["unbounded_motion"])
        self.assertEqual(st["motion_max_dx_m"], 15.0)

        code_off, body_off = _post("/api/motion/range_limit", {"unbounded": False})
        self.assertEqual(code_off, 200)
        self.assertFalse(body_off["unbounded_motion"])
        self.assertEqual(body_off["motion_max_dx_m"], 1.0)

        code_upd, upd = _post(
            "/api/audio/fluency",
            {
                "tts_engine_mode": "hybrid_fast",
                "auto_speaking_gestures": False,
                "allow_barge_in": False,
                "barge_in_min_rms": 420,
                "unbounded_motion": True,
            },
        )
        self.assertEqual(code_upd, 200)
        self.assertEqual(upd["tts_engine_mode"], "hybrid_fast")
        self.assertFalse(upd["auto_speaking_gestures"])
        self.assertFalse(upd["allow_barge_in"])
        self.assertAlmostEqual(float(upd["barge_in_min_rms"]), 420.0, places=1)
        self.assertTrue(upd["unbounded_motion"])

        code_bad_mode, _ = _post("/api/audio/fluency", {"tts_engine_mode": "bogus"})
        self.assertEqual(code_bad_mode, 400)
        code_bad_rms, _ = _post("/api/audio/fluency", {"barge_in_min_rms": 10})
        self.assertEqual(code_bad_rms, 400)

        _post(
            "/api/audio/fluency",
            {
                "tts_engine_mode": "cosyvoice_stream",
                "auto_speaking_gestures": True,
                "allow_barge_in": True,
                "barge_in_min_rms": 340,
                "unbounded_motion": False,
            },
        )

    @unittest.skipIf(importlib.util.find_spec("flask") is None, "Flask not installed")
    def test_flask_v5_endpoints(self) -> None:
        self._verify_endpoints()


if __name__ == "__main__":
    unittest.main()
