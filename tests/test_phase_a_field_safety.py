"""Local reproductions for floor projection, self returns and locator ownership."""
import asyncio
import math
import unittest
import time
from types import SimpleNamespace
from unittest.mock import AsyncMock, patch

try:
    import numpy as np
except ImportError:
    np = None

from agibot_x2_hal.aimdk_x2_hal import AimDKX2HAL
from agibot_x2_hal.base_hal import Pose2D
from agibot_x2_hal.lidar_safety import (
    HEAD_CAMERA_DEFAULT_PITCH_RAD, HEAD_CAMERA_GROUND_Z_M, HEAD_DEPTH_INTRINSICS,
    compute_directional_obstacles_from_xyz, compute_head_depth_front_obstacle_m,
)
from brain_server.vision_locator import locate_object_via_services
from tour_guide_fsm.rgbd_locator import RgbdObjectLocator, RgbdSyncCache, estimate_sector_range_m
from web_console.nav_planner import PersistentGridMap


class PhaseAFieldSafetyTests(unittest.TestCase):
    def test_odom_is_not_pnc_or_map_localization(self):
        h = AimDKX2HAL(enable_locomotion=True)
        h._aimdk_bound = True
        h._mc_action_desc = 'STAND_DEFAULT'
        h._last_odom_ts = time.time()
        h._odom_source = 'slam'
        telem = h.get_telemetry()
        self.assertTrue(telem['odom_valid'])
        self.assertFalse(telem['planner_online'] or telem['localization_valid'])
        self.assertFalse(h.navigate_to_pose(Pose2D(1., 0., 0.)))
        h._pnc_task_id = 7
        h._on_pnc_response(SimpleNamespace(task_status=4, task_id=6))
        self.assertNotEqual(h._nav_status.state, 'ARRIVED')
        h._on_pnc_response(SimpleNamespace(task_status=4, task_id=7))
        self.assertEqual(h._nav_status.state, 'ARRIVED')

    def test_odometry_loss_aborts_before_sending_velocity(self):
        h = AimDKX2HAL(enable_locomotion=True)
        h._aimdk_bound = True
        h._mc_action_desc = 'STAND_DEFAULT'
        with patch.object(h, '_prepare_for_locomotion') as enable:
            result = h.turn_body(30, blocking=True)
        self.assertEqual(result['reason'], 'odometry_unavailable')
        enable.assert_not_called()

    @unittest.skipIf(np is None, 'numpy is not installed')
    def test_sensor_freshness_is_not_transferable(self):
        from agibot_x2_hal.lidar_safety import SafetyObservation
        h = AimDKX2HAL(enable_locomotion=True)
        h._aimdk_bound = True
        h._mc_action_desc = 'STAND_DEFAULT'
        def front():
            return h.check_motion_safety(require_forward_clear=True)
        h._record_sensor(SafetyObservation('rgbd', error='', distance=.27), None, time.monotonic())
        self.assertIn('lidar_unavailable', front()[1])
        fields = [SimpleNamespace(name=n, offset=i*4, datatype=7) for i,n in enumerate('xyz')]
        msg = SimpleNamespace(fields=fields, point_step=12, width=32, height=1,
                              data=np.tile(np.array([.45, 0, 0], dtype='<f4'), 32).tobytes())
        h._on_chest_lidar(msg)
        self.assertIn('source=rgbd', front()[1])
        h._sensors['rgbd'].valid_mono -= 3
        self.assertIn('source=lidar', front()[1])
        lidar = h.get_telemetry()['safety_sensors']['lidar']
        self.assertEqual(lidar['hits'], 32)
        self.assertAlmostEqual(lidar['xyz'][0][0], .5526, places=3)
        h._last_lidar_mono -= 1
        msg.data = b''
        h._on_chest_lidar(msg)
        self.assertIn('lidar_unavailable', front()[1])
        self.assertEqual(lidar['last_valid_ts'], h._sensors['lidar'].valid_at)
        h._record_sensor(SafetyObservation('lidar', error='', distance=.72), None, time.monotonic())
        self.assertTrue(front()[0])
        h._sensors['lidar'].valid_mono -= 3
        self.assertFalse(h.check_motion_safety(require_left_clear=True)[0])

    @unittest.skipIf(np is None, "numpy is not installed")
    def test_floor_640x480_with_inverted_optical_image_and_low_obstacle(self):
        _, fy, _, cy, w, h = HEAD_DEPTH_INTRINSICS
        rows = np.arange(h)
        cv = (rows - (h - 1 - cy)) / fy
        pitch = HEAD_CAMERA_DEFAULT_PITCH_RAD
        z_per_m = math.sin(pitch) + math.cos(pitch) * cv
        depths = HEAD_CAMERA_GROUND_Z_M / np.maximum(z_per_m, 1e-6)
        floor = np.tile(np.where(depths <= 3, np.rint(depths * 1000), 0)[:, None], (1, w)).astype(np.uint16)
        self.assertIsNone(compute_head_depth_front_obstacle_m(floor[::-1, ::-1], stride=7))
        floor[200:315, 260:380] = 820
        detected = compute_head_depth_front_obstacle_m(floor[::-1, ::-1], stride=7)
        self.assertIsNotNone(detected)
        self.assertLess(detected, 0.72)

    @unittest.skipIf(np is None, "numpy is not installed")
    def test_body_mask_does_not_hide_obstacle_ahead(self):
        arms = np.repeat([[0.32, 0.26, 0.96]], 20, axis=0)
        self.assertEqual(compute_directional_obstacles_from_xyz(arms), (None, None, None))
        obstacle = np.repeat([[0.43, 0.26, 0.96]], 20, axis=0)
        self.assertEqual(compute_directional_obstacles_from_xyz(np.vstack((arms, obstacle))), (0.43, 0.26, None))
        grid = PersistentGridMap(resolution=0.08)
        self.assertFalse(grid.update_from_terrain_points(np.repeat([[0.30, 0, 0.5, 0.6]], 12, axis=0), robot_xy=(0, 0)))
        self.assertTrue(grid.update_from_terrain_points(np.repeat([[0.48, 0, 0.5, 0.6]], 12, axis=0), robot_xy=(0, 0)))

    def test_crowd_flag_clears_on_exit_and_cancel(self):
        hal = AimDKX2HAL()
        hal._nav_status.crowd_blocked = True
        with patch.object(hal, "_prepare_for_locomotion", return_value=(True, "")), patch.object(hal, "_disable_motion_input_source"):
            hal._run_path_follower(my_nav_epoch=hal._nav_epoch, target=Pose2D(0, 0, 0), path_points=[], max_speed_mps=0.2)
        self.assertFalse(hal._nav_status.crowd_blocked)
        hal._nav_status.crowd_blocked = True
        hal.cancel_navigation()
        self.assertFalse(hal._nav_status.crowd_blocked)

    def test_cadence_refuses_last_1_8_seconds_even_with_focus(self):
        hal = AimDKX2HAL(enable_gestures=True)
        hal.auto_speaking_gestures = True
        hal._audio_focus_held = True
        hal._playback_active_until_mono = 104.3  # 1.7 s left at the first cadence deadline
        now = [100.0]
        target = []

        def sleep(_seconds):
            now[0] += 2.6
            if now[0] > 104.3:
                hal._playback_epoch += 1

        module = "agibot_x2_hal.hal_audio_mixin"
        with (patch(module + ".threading.Thread", side_effect=lambda **kw: type("T", (), {"start": lambda _: target.append(kw["target"])})()),
              patch(module + ".time.monotonic", side_effect=lambda: now[0]), patch(module + "._hal_sleep", side_effect=sleep),
              patch.object(hal, "_maybe_trigger_speaking_gesture") as gesture):
            hal._start_speaking_gesture_cadence(hal._playback_epoch)
            target[0]()
            gesture.assert_not_called()

    @unittest.skipIf(np is None, "numpy is not installed")
    def test_head_miss_falls_back_in_same_request_and_range_is_not_motion_depth(self):
        cache = RgbdSyncCache()
        cache.push_rgb(10, b"head")
        cache.push_depth(10, np.full((80, 100), 1500, dtype=np.uint16))
        pts = [[0.4, 0, 1]] + [[2.1, y, 0.9] for y in np.linspace(-0.08, 0.08, 9)]
        observation = {"jpeg": b"front", "lidar_base_xyz": pts}
        with patch("tour_guide_fsm.rgbd_locator.rotate_jpeg_bytes", side_effect=lambda jpg, _: jpg):
            calls = []

            def detect(_url, payload, _timeout):
                calls.append(payload["return_polygon"])
                return {"image_width": 640, "detections": [] if payload["return_polygon"] else [
                    {"centroid_uv": [320, 180], "bbox_xyxy": [290, 100, 350, 250]}]}

            locator = RgbdObjectLocator(cache, image_rotate_deg=0, http_post_fn=detect,
                                        front_observation=lambda: observation)
            result = locator.locate_object("桌子")
        self.assertEqual(calls, [True, False])
        self.assertEqual(result["range_source"], "chest_e1r_sector")
        self.assertAlmostEqual(result["distance_m"], 2.10)
        self.assertFalse(result["depth_valid"])
        self.assertIsNone(estimate_sector_range_m(pts, math.radians(61), math.radians(8)))

    def test_brain_never_retries_via_detector(self):
        client = AsyncMock()
        client.post.side_effect = TimeoutError
        result = asyncio.run(locate_object_via_services("桌子", telemetry={"locator_url": "http://localhost:8095"},
                                                        http_client=client))
        self.assertFalse(result["found"])
        self.assertEqual(client.post.await_count, 1)
        self.assertEqual(client.post.call_args.args[0], "http://localhost:8095/locate")
