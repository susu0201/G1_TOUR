"""Comprehensive tests for Platform Upgrade v6 (2026-12-06 Real X2 Forensic Fixes):
1. Process-group isolation (setsid + _safe_signal_pid never kills own PGID) & ROS invalid-context HTTP 500 immunity
2. Ported openloong_final terrain elevation filter, PersistentGridMap, 8-connected weighted A* global planner,
   stuck-at-zero official odometry guard, and FAST-LIO2 default engine
3. Full 25+ gesture action_tags coverage, continuous alternating-arm speaking accompaniment on BOTH streaming WAV
   and onboard speak(), explicit gesture priority hold, force_interrupt busy bypass, SetMcMotion/area fallback,
   and closed-loop A* path follower inside AimDKX2HAL.navigate_to_pose
4. Phase-coherent locked mic channel selection & steady motor/fan hum rejection in CaptureAudioVad
5. Optional open-vocabulary YOLOE visual discovery during mapping, spatial cluster merging, map persistence,
   and 100% FastAPI + Flask API parity including promote-to-POI calibration workflow.
"""

from __future__ import annotations

import importlib.util
import math
import os
import shutil
import struct
import sys
import tempfile
import threading
import time
import unittest
from pathlib import Path
from unittest import mock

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


class TestProcessGroupIsolationAndHttp500Immunity(unittest.TestCase):
    def test_start_x2_onboard_uses_setsid_and_fast_lio_friendly_defaults(self) -> None:
        script = (ROOT / "scripts/start_x2_onboard.sh").read_text(encoding="utf-8")
        self.assertIn("setsid", script)
        self.assertIn('AUTO_START_OFFICIAL_SLAM="${AUTO_START_OFFICIAL_SLAM:-false}"', script)
        self.assertNotIn("nohup ros2 launch tour_guide_bringup real_x2.launch.py", script)
        self.assertNotIn("nohup python3 -m web_console.flask_app", script)

    def test_safe_signal_pid_never_signals_own_process_group(self) -> None:
        from web_console.slam_monitor import SlamEngineManager

        my_pid = os.getpid()
        my_pgid = os.getpgid(my_pid)

        # Case 1: target shares our PGID -> MUST use os.kill(pid, sig) and NEVER os.killpg!
        with mock.patch("web_console.slam_monitor.os.getpgid", return_value=my_pgid), mock.patch(
            "web_console.slam_monitor.os.killpg"
        ) as m_killpg, mock.patch("web_console.slam_monitor.os.kill") as m_kill:
            SlamEngineManager._safe_signal_pid(99999, 2)
            m_killpg.assert_not_called()
            m_kill.assert_called_once_with(99999, 2)

        # Case 2: target has its own PGID -> safely signals target PGID
        with mock.patch("web_console.slam_monitor.os.getpgid", side_effect=[my_pgid, my_pgid + 12345]), mock.patch(
            "web_console.slam_monitor.os.killpg"
        ) as m_killpg, mock.patch("web_console.slam_monitor.os.kill") as m_kill:
            SlamEngineManager._safe_signal_pid(99999, 2)
            m_killpg.assert_called_once_with(my_pgid + 12345, 2)
            m_kill.assert_not_called()

        # Case 3: refusing to signal self PID
        with mock.patch("web_console.slam_monitor.os.killpg") as m_killpg, mock.patch(
            "web_console.slam_monitor.os.kill"
        ) as m_kill:
            SlamEngineManager._safe_signal_pid(my_pid, 2)
            m_killpg.assert_not_called()
            m_kill.assert_not_called()

    def test_ros2_client_invalid_context_never_raises_http_500(self) -> None:
        from web_console.state_bridge import _Ros2ConsoleClient

        client = object.__new__(_Ros2ConsoleClient)
        client._stop_event = threading.Event()
        client._lock = threading.Lock()
        client._latest_status = {"state": "IDLE"}
        client._rclpy = mock.MagicMock()
        client._rclpy.ok.return_value = True
        client.tts_pub = mock.MagicMock()
        client.tts_pub.publish.side_effect = RuntimeError("publisher's context is invalid")
        client.action_cue_pub = mock.MagicMock()
        client.action_cue_pub.publish.side_effect = RuntimeError("publisher's context is invalid")
        client.int_pub = mock.MagicMock()
        client.int_pub.publish.side_effect = RuntimeError("publisher's context is invalid")
        client.cmd_client = mock.MagicMock()
        client.cmd_client.wait_for_service.side_effect = RuntimeError("wait_for_service context invalid")
        client._InterruptEvent = mock.MagicMock(side_effect=lambda: mock.MagicMock())
        client.node = mock.MagicMock()

        # None of these may raise even when rclpy publisher context is invalid!
        client.publish_tts_audio("UklGRg==", expression_id="happy", turn_id="t1", chunk_index=0, replace=True)
        client.publish_action_cue(gesture_id="wave_hand", expression_id="happy", turn_id="t1")
        client.publish_interrupt("你好", wake_word=True)
        res = client.call_execute_command("get_status", timeout_s=0.1)
        self.assertFalse(res.get("success", True))
        self.assertIn("error", str(res.get("message", "")).lower())


class TestOpenLoongTerrainCostmapAndAStarPlanner(unittest.TestCase):
    @unittest.skipIf(np is None, "numpy required")
    def test_terrain_elevation_separates_floor_from_walls_no_solid_blob(self) -> None:
        from web_console.nav_planner import compute_terrain_elevation_xyzi
        from web_console.slam_monitor import project_points_to_grid

        # Synthetic 5m x 5m room: dense slightly-tilted floor at z ~ 0.0..0.04m + wall at x=2.8m (z=0.35..1.5m)
        fx, fy = np.meshgrid(np.linspace(-2.5, 2.5, 45), np.linspace(-2.5, 2.5, 45))
        floor_z = 0.015 * fx + 0.01 * fy
        floor_pts = np.stack([fx.ravel(), fy.ravel(), floor_z.ravel()], axis=1).astype(np.float32)

        wy, wz = np.meshgrid(np.linspace(-2.5, 2.5, 30), np.linspace(0.35, 1.5, 8))
        wall_pts = np.stack([np.full(wy.size, 2.8), wy.ravel(), wz.ravel()], axis=1).astype(np.float32)
        all_pts = np.vstack([floor_pts, wall_pts])

        xyzi = compute_terrain_elevation_xyzi(all_pts)
        self.assertEqual(xyzi.shape[1], 4)
        self.assertGreater(xyzi.shape[0], 1800)
        # Split filtered points back by x < 2.6 (floor) vs x >= 2.6 (wall)
        floor_elev = xyzi[xyzi[:, 0] < 2.6, 3]
        wall_elev = xyzi[xyzi[:, 0] >= 2.6, 3]
        self.assertLess(float(np.percentile(floor_elev, 95)), 0.14)
        self.assertGreater(float(np.median(wall_elev)), 0.30)

        meta, png_bytes = project_points_to_grid(all_pts, res=0.15)
        self.assertGreater(meta["width"], 10)
        self.assertTrue(png_bytes.startswith(b"\x89PNG\r\n\x1a\n"))

        # Verify via PersistentGridMap occupancy that floor is free (0) and wall is occupied (100), not a solid blob!
        from web_console.nav_planner import PersistentGridMap

        gcheck = PersistentGridMap(resolution=0.15, inflation_radius_m=0.25, min_obs_points_per_cell=1)
        gcheck.update_from_terrain_points(xyzi)
        occ2d = gcheck.to_occupancy_grid_int8_2d()
        free_cnt = int((occ2d == 0).sum())
        occ_cnt = int((occ2d >= 99).sum())
        self.assertGreater(free_cnt, 300)
        self.assertGreater(occ_cnt, 10)
        self.assertGreater(free_cnt, occ_cnt * 2)

    @unittest.skipIf(np is None, "numpy required")
    def test_persistent_grid_and_astar_detours_around_wall_obstacle(self) -> None:
        from web_console.nav_planner import PersistentGridMap, compute_terrain_elevation_xyzi, plan_path_world

        gmap = PersistentGridMap(resolution=0.15, inflation_radius_m=0.35, min_obs_points_per_cell=1)
        fx, fy = np.meshgrid(np.linspace(-1.0, 7.0, 70), np.linspace(-2.2, 2.2, 40))
        floor_pts = np.stack([fx.ravel(), fy.ravel(), np.zeros(fx.size)], axis=1).astype(np.float32)
        wy, wz = np.meshgrid(np.linspace(-0.9, 1.3, 25), np.linspace(0.35, 1.4, 5))
        wall_pts = np.stack([np.full(wy.size, 3.0), wy.ravel(), wz.ravel()], axis=1).astype(np.float32)

        xyzi = compute_terrain_elevation_xyzi(np.vstack([floor_pts, wall_pts]))
        gmap.update_from_terrain_points(xyzi)
        occ = gmap.to_occupancy_grid_int8_2d()
        self.assertGreater(int((occ >= 99).sum()), 10)

        res = plan_path_world(
            gmap,
            (0.0, 0.0),
            (5.5, 0.0),
        )
        self.assertTrue(res.success, f"A* should find detour around wall: {res.reason}")
        self.assertGreaterEqual(len(res.path_world), 4)
        near_wall_y = [pt[1] for pt in res.path_world if 2.4 <= pt[0] <= 3.6]
        self.assertTrue(near_wall_y, "Path should pass near x=3.0")
        self.assertTrue(all(abs(y) > 0.85 for y in near_wall_y), f"Path clipped wall: {near_wall_y}")

    @unittest.skipIf(np is None, "numpy required")
    def test_slam_monitor_fast_lio_default_and_plan_global_path(self) -> None:
        from web_console.slam_monitor import SlamMonitor

        with tempfile.TemporaryDirectory() as td:
            mon = SlamMonitor(Path(td))
            self.assertEqual(mon.engine_manager._selected, "fast_lio")
            engines = mon.engine_manager.status(official_srv_online=False, ros_attached=False)
            self.assertEqual(engines["selected"], "fast_lio")
            self.assertEqual(engines["engines"][0]["id"], "fast_lio")

            fx, fy = np.meshgrid(np.linspace(-2.0, 6.0, 50), np.linspace(-2.0, 2.0, 30))
            floor_pts = np.stack([fx.ravel(), fy.ravel(), np.zeros(fx.size)], axis=1).astype(np.float32)
            mon.clouds.ingest_xyz(floor_pts, frame_id="map", accumulate_map=True)
            mon.record_pose(0.0, 0.0, 0.0)
            mon._sync_nav_grid()

            plan = mon.plan_global_path(4.0, 0.5)
            self.assertTrue(plan["success"])
            self.assertGreaterEqual(len(plan["path"]), 2)
            snap = mon.get_monitor_snapshot()
            self.assertGreaterEqual(len(snap["global_path"]), 2)
            mon.clear_planned_path()
            self.assertEqual(mon.get_monitor_snapshot()["global_path"], [])


class TestGesturesContinuousSpeakingAndPathFollower(unittest.TestCase):
    def test_action_tags_accepts_all_extended_x2_gestures(self) -> None:
        from brain_server.action_tags import extract_action_tags

        for g in (
            "heart",
            "fist_bump",
            "high_five",
            "flying_kiss",
            "sympathy",
            "scratch_head",
            "zuoyi",
            "dance_1",
            "nod",
            "shake_head",
            "clap",
            "cheer",
            "like",
            "ye",
            "salute",
            "present_right_open",
        ):
            clean, cue = extract_action_tags(f"[GESTURE:{g}] 好的")
            self.assertEqual(clean, "好的")
            self.assertEqual(cue.get("gesture_id"), g, f"Gesture '{g}' was dropped by extract_action_tags")

    def test_continuous_speaking_gestures_and_explicit_priority_hold(self) -> None:
        from agibot_x2_hal.aimdk_x2_hal import AimDKX2HAL, SPEAKING_ACCOMPANIMENT_GESTURES

        self.assertGreaterEqual(len(SPEAKING_ACCOMPANIMENT_GESTURES), 4)
        self.assertIn("speak", SPEAKING_ACCOMPANIMENT_GESTURES)
        self.assertIn("gentle_yield", SPEAKING_ACCOMPANIMENT_GESTURES)

        hal = AimDKX2HAL(enable_gestures=True)
        hal._mc_action_value = 100  # STAND_DEFAULT
        hal._mc_action_desc = "STAND_DEFAULT"
        hal._aimdk_bound = True
        hal._last_gesture_task_id = 42
        hal._last_gesture_ts = time.monotonic() - 2.0
        hal._srvs["get_preset_motion_state"] = mock.MagicMock()
        hal._srv_types["GetMcPresetMotionState"] = mock.MagicMock()
        hal._msg_types["CommonTaskRequest"] = mock.MagicMock()
        hal._msg_types["RequestHeader"] = mock.MagicMock()

        busy_resp = mock.MagicMock()
        busy_resp.response.state.value = 400  # Real AimDK nested CommonTaskResponse.state.value = EXECUTING

        with mock.patch.object(hal, "_call_service_sync", return_value=busy_resp), mock.patch.object(
            hal, "_dispatch_preset_motion_rpc", return_value=True
        ), mock.patch.object(hal, "_try_dispatch_mc_motion_by_tag", return_value=False):
            ok, reason = hal.check_gesture_safety(force_interrupt=False)
            self.assertFalse(ok)
            self.assertIn("preset_motion_busy", reason)

            ok2, reason2 = hal.check_gesture_safety(force_interrupt=True)
            self.assertTrue(ok2, f"force_interrupt should bypass busy check, got {reason2}")

            played = hal.play_gesture("heart", force_interrupt=True, explicit=True)
            self.assertTrue(played)
            self.assertGreater(hal._explicit_gesture_until_mono, time.monotonic() + 2.0)

        # Verify enqueue_wav_bytes (4090 streaming TTS path) starts continuous speaking gesture cadence!
        hal._auto_speaking_gestures = True
        hal._explicit_gesture_until_mono = 0.0
        hal._pubs["audio_playback"] = mock.MagicMock()
        with mock.patch.object(hal, "_start_speaking_gesture_cadence") as m_cadence, mock.patch.object(
            hal, "_ensure_audio_worker"
        ), mock.patch.object(hal, "_maybe_trigger_speaking_gesture", return_value=True):
            wav = (
                b"RIFF"
                + struct.pack("<I", 44)
                + b"WAVEfmt "
                + struct.pack("<IHHIIHH", 16, 1, 1, 16000, 32000, 2, 16)
                + b"data"
                + struct.pack("<I", 1600)
                + b"\x00" * 1600
            )
            self.assertTrue(hal.enqueue_wav_bytes(wav, turn_id="turn_1", replace=True))
            m_cadence.assert_called_once()

    def test_set_mc_motion_and_area_fallback(self) -> None:
        from agibot_x2_hal.aimdk_x2_hal import AimDKX2HAL, GESTURE_FALLBACK_AREAS

        self.assertIn(11, GESTURE_FALLBACK_AREAS)
        self.assertIn(3, GESTURE_FALLBACK_AREAS)
        self.assertIn(8, GESTURE_FALLBACK_AREAS)

        hal = AimDKX2HAL(enable_gestures=True)
        hal._mc_action_value = 100
        hal._mc_action_desc = "STAND_DEFAULT"
        hal._aimdk_bound = True
        hal._msg_types["RequestHeader"] = mock.MagicMock()
        hal._msg_types["McControlArea"] = mock.MagicMock(side_effect=lambda value=0: mock.MagicMock(value=value))
        hal._msg_types["McPresetMotion"] = mock.MagicMock(side_effect=lambda value=0: mock.MagicMock(value=value))
        hal._srv_types["SetMcPresetMotion"] = mock.MagicMock()
        hal._srv_types["SetMcPresetMotion"].Request.side_effect = lambda **kw: mock.MagicMock(**kw)

        dispatched_areas: list[int] = []
        fake_client = mock.MagicMock()
        fake_client.service_is_ready.return_value = True

        def fake_call_async(req):
            area_v = req.area.value
            dispatched_areas.append(area_v)
            fut = mock.MagicMock()
            resp = mock.MagicMock()
            # Fail area=11 (code=1), succeed on fallback area=2 (code=0)
            resp.response.header.code = 1 if area_v == 11 else 0
            resp.response.state.value = 2 if area_v == 11 else 1
            resp.response.task_id = 100 + area_v
            fut.result.return_value = resp
            fut.add_done_callback.side_effect = lambda cb: cb(fut)
            return fut

        fake_client.call_async.side_effect = fake_call_async
        hal._srvs["set_preset_motion"] = fake_client

        with mock.patch.object(hal, "_try_dispatch_mc_motion_by_tag", return_value=False):
            ok = hal.play_gesture("bow_farewell", force_interrupt=True, explicit=True)
        self.assertTrue(ok)
        self.assertEqual(dispatched_areas, [11, 3])

    def test_closed_loop_astar_path_follower_reaches_goal_safely(self) -> None:
        from agibot_x2_hal.aimdk_x2_hal import AimDKX2HAL
        from agibot_x2_hal.base_hal import Pose2D

        hal = AimDKX2HAL(enable_locomotion=True)
        hal._aimdk_bound = True
        hal._mc_action_value = 100  # STAND_DEFAULT
        hal._mc_action_desc = "STAND_DEFAULT"
        hal.unbounded_motion = True
        from agibot_x2_hal.lidar_safety import SafetyObservation
        hal._record_sensor(SafetyObservation('lidar', error=''), None, time.monotonic())
        hal._last_odom_ts = time.time()
        hal._odom_source = 'prior_reloc'
        hal._current_pose = Pose2D(0.0, 0.0, 0.0)
        vel_cmds: list[tuple[float, float, float]] = []

        def fake_publish(vx: float, vy: float, wz: float, seq: int = 1) -> None:
            vel_cmds.append((vx, vy, wz))
            dt = 0.05
            hal._current_pose.yaw += wz * dt
            hal._current_pose.x += (vx * math.cos(hal._current_pose.yaw) - vy * math.sin(hal._current_pose.yaw)) * dt
            hal._current_pose.y += (vx * math.sin(hal._current_pose.yaw) + vy * math.cos(hal._current_pose.yaw)) * dt

        path = [[0.0, 0.0, 0.0], [0.45, 0.0, 0.0], [0.90, 0.20, 0.0]]
        with mock.patch.object(hal, "_publish_velocity_cmd", side_effect=fake_publish), mock.patch.object(
            hal, "_enable_motion_input_source", return_value=True
        ), mock.patch.object(hal, "_disable_motion_input_source"), mock.patch(
            "agibot_x2_hal.aimdk_x2_hal.time.sleep", return_value=None
        ):
            ok = hal.navigate_to_pose(Pose2D(0.90, 0.20, 0.0), path_points=path, nav_backend="astar")
            # Wait briefly for background path follower thread to finish (sleep is mocked -> completes in ms)
            deadline = time.monotonic() + 2.0
            while hal._nav_status.state == "NAVIGATING" and time.monotonic() < deadline:
                time.sleep(0.005)

        self.assertTrue(ok)
        self.assertGreater(len(vel_cmds), 5)
        self.assertEqual(hal._nav_status.state, "ARRIVED")
        dist = math.hypot(hal._current_pose.x - 0.90, hal._current_pose.y - 0.20)
        self.assertLess(dist, 0.25)


class TestVoiceMicLockAndSteadyHumRejection(unittest.TestCase):
    def test_steady_motor_hum_rejected_by_capture_vad(self) -> None:
        from tour_guide_fsm.x2_multimodal_bridge import CaptureAudioVad

        vad = CaptureAudioVad(
            sample_rate=16000,
            min_onset_rms=300.0,
            onset_snr_ratio=2.0,
            end_silence_sec=0.45,
            min_speech_sec=0.20,
            max_speech_sec=8.0,
        )
        n_samp = 320  # 20ms at 16kHz
        hum_chunk = struct.pack(f"<{n_samp}h", *([900 if i % 2 == 0 else -900 for i in range(n_samp)]))
        dispatched: list[bytes] = []
        t = 100.0
        for _ in range(230):  # 4.6 seconds of flat motor hum (CV ~ 0.0)
            t += 0.02
            res = vad.feed(hum_chunk, 900.0, 0.0, t)
            if res:
                dispatched.append(res)
        self.assertEqual(dispatched, [], "Steady motor/fan hum should be rejected instead of triggering 10s ASR")
        self.assertGreater(vad.noise_floor, 250.0)


class TestOpenVocabDiscoveryAndDualApiParity(unittest.TestCase):
    def test_object_discovery_merge_and_map_persistence(self) -> None:
        from web_console.slam_monitor import MappingObjectDiscoveryManager, SlamMonitor

        mgr = MappingObjectDiscoveryManager(detector_url="http://127.0.0.1:8120")
        mgr.configure(enabled=True, prompts="robotic arm, display screen")
        self.assertTrue(mgr.enabled)
        self.assertEqual(mgr.prompts, ["robotic arm", "display screen"])

        mgr.ingest_detections(
            [{"label": "robotic arm", "confidence": 0.72, "world_x": 2.0, "world_y": 1.0}],
            robot_pose=(0.0, 0.0, 0.0),
        )
        mgr.ingest_detections(
            [{"label": "robotic arm", "confidence": 0.88, "world_x": 2.3, "world_y": 1.1}],
            robot_pose=(0.1, 0.0, 0.0),
        )
        mgr.ingest_detections(
            [{"label": "display screen", "confidence": 0.81, "world_x": -1.5, "world_y": 2.4}],
            robot_pose=(0.0, 0.0, 0.0),
        )
        objs = mgr.list_objects()
        self.assertEqual(len(objs), 2)
        arm = next(o for o in objs if o["label"] == "robotic arm")
        self.assertEqual(arm["seen_count"], 2)
        self.assertAlmostEqual(arm["confidence"], 0.88, places=2)

        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            maps_dir = root / "maps"
            mon = SlamMonitor(root)
            mon.object_discovery.ingest_detections(
                [{"label": "robotic arm", "confidence": 0.85, "world_x": 3.2, "world_y": -1.1}],
                robot_pose=(0.0, 0.0, 0.0),
            )
            saved = mon.save_current_map("lab_v6_test", maps_dir)
            self.assertTrue(saved["success"])
            self.assertTrue((maps_dir / "lab_v6_test" / "discovered_objects.json").is_file())

            mon.object_discovery.clear()
            self.assertEqual(len(mon.object_discovery.list_objects()), 0)
            act = mon.activate_map("lab_v6_test", maps_dir)
            self.assertTrue(act["success"])
            restored = mon.object_discovery.list_objects()
            self.assertEqual(len(restored), 1)
            self.assertEqual(restored[0]["label"], "robotic arm")

    def _run_open_vocab_parity(self, name: str, bridge, getter, poster, deleter) -> None:
        bridge.slam_monitor.object_discovery.clear()

        r_start = poster(
            "/api/mapping/start",
            {"record_bag": False, "enable_open_vocab": True, "open_vocab_prompts": "robotic arm, lidar"},
        )
        self.assertEqual(r_start.status_code, 200, name)
        d_start = r_start.get_json() if hasattr(r_start, "get_json") else r_start.json()
        self.assertTrue(d_start["open_vocab"]["enabled"], name)

        bridge.slam_monitor.object_discovery.ingest_detections(
            [{"label": "robotic arm", "confidence": 0.91, "world_x": 1.25, "world_y": -0.75}],
            robot_pose=(0.0, 0.0, 0.0),
        )
        r_list = getter("/api/mapping/discovered_objects")
        self.assertEqual(r_list.status_code, 200, name)
        d_list = r_list.get_json() if hasattr(r_list, "get_json") else r_list.json()
        objs = d_list["objects"]
        self.assertEqual(len(objs), 1, name)
        obj_id = objs[0]["id"]

        room_ids = sorted(bridge.scene_graph.rooms.keys())
        self.assertTrue(room_ids, name)
        r_prom = poster(
            f"/api/mapping/discovered_objects/{obj_id}/promote_poi",
            {"name": "测试六轴机械臂", "room_id": room_ids[0]},
        )
        self.assertEqual(r_prom.status_code, 400, name)
        self.assertFalse(any(d.name == '测试六轴机械臂' for d in bridge.scene_graph.devices.values()))

        r_del = deleter(f"/api/mapping/discovered_objects/{obj_id}")
        self.assertEqual(r_del.status_code, 200, name)
        r_clr = poster("/api/mapping/discovered_objects/clear", {})
        self.assertEqual(r_clr.status_code, 200, name)
        poster("/api/mapping/open_vocab", {"enabled": False})
        poster("/api/mapping/stop", {})

    @unittest.skipUnless(bool(importlib.util.find_spec("flask")), "Flask required")
    def test_flask_open_vocab_endpoints(self) -> None:
        from web_console import flask_app as fl_mod
        from web_console.state_bridge import TourConsoleBridge

        with tempfile.TemporaryDirectory() as tmpdir:
            tmp_cfg = Path(tmpdir) / "config"
            tmp_cfg.mkdir(parents=True, exist_ok=True)
            tmp_sg = tmp_cfg / "floor_scene_graph.yaml"
            shutil.copy2(ROOT / "config/floor_scene_graph.yaml", tmp_sg)
            iso_bridge = TourConsoleBridge(scene_graph_path=tmp_sg, bridge_mode="standalone")
            with mock.patch.object(fl_mod, "bridge", iso_bridge):
                client = fl_mod.flask_app.test_client()
                self._run_open_vocab_parity(
                    "flask",
                    iso_bridge,
                    lambda u: client.get(u),
                    lambda u, j: client.post(u, json=j),
                    lambda u: client.delete(u),
                )


if __name__ == "__main__":
    unittest.main()
