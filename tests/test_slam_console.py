"""Unit & route tests for the integrated SLAM 3D/2D Web Workbench, teleop watchdog, and POI capture."""

from __future__ import annotations

import importlib.util
import json
import shutil
import struct
import sys
import tempfile
import time
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
for p in (
    ROOT / "ros2_ws/src/agibot_x2_hal",
    ROOT / "ros2_ws/src/tour_guide_fsm",
    ROOT / "services/web_console",
):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from agibot_x2_hal.aimdk_x2_hal import AimDKX2HAL
from agibot_x2_hal.base_hal import Pose2D
from agibot_x2_hal.mock_hal import MockX2HAL
from tour_guide_fsm.behavior_tree import TourGuideStateMachine
from tour_guide_fsm.scene_graph import DEFAULT_SCENE_GRAPH_PATH, FloorSceneGraph
from web_console.state_bridge import TourConsoleBridge


class TestSlamWorkbench(unittest.TestCase):
    def test_voxel_pointcloud_decoding_incremental_pull_and_grid_projection(self) -> None:
        if importlib.util.find_spec("numpy") is None:
            self.skipTest("numpy not installed in this environment")
        import numpy as np
        from web_console.slam_monitor import (
            SafeBagRecorder,
            Synthetic18FEnvironment,
            VoxelPointCloudManager,
            cloud_xyz,
            encode_grayscale_png,
            project_points_to_grid,
            transform_chest_lidar_to_base,
        )

        # 1) Build fake ROS2 PointCloud2 struct (3 float32 points + 1 NaN filtered out)
        raw_pts = struct.pack("<3f3f3f3f", 1.0, 0.0, 0.5, 1.08, 0.08, 0.52, 2.0, -1.0, 1.2, float("nan"), 0.0, 0.0)
        fields = [
            SimpleNamespace(name="x", offset=0, datatype=7),
            SimpleNamespace(name="y", offset=4, datatype=7),
            SimpleNamespace(name="z", offset=8, datatype=7),
        ]
        msg = SimpleNamespace(width=4, height=1, point_step=12, row_step=48, is_bigendian=False, fields=fields, data=raw_pts)
        xyz = cloud_xyz(msg)
        self.assertIsNotNone(xyz)
        self.assertEqual(xyz.shape, (3, 3))

        # 2) Voxel accumulator incremental pull & clear
        mgr = VoxelPointCloudManager(map_voxel=0.2, scan_voxel=0.05, max_map_points=100)
        mgr.push_ros_message(msg)
        buf1 = mgr.pull_binary(mode="map", client_epoch=-1, offset=0, pose=(1.0, 2.0, 0.0))
        hlen = struct.unpack("<I", buf1[:4])[0]
        head1 = json.loads(buf1[4 : 4 + hlen].decode("utf-8"))
        self.assertEqual(head1["type"], "map")
        self.assertTrue(head1["reset"])
        self.assertEqual(head1["count"], 2)  # (1.0,0,0.5) & (1.08,0.08,0.52) fall into same 0.2m voxel, distinct 0.05m scan voxels

        # Second pull at offset=count returns 0 delta bytes
        buf2 = mgr.pull_binary(mode="map", client_epoch=head1["epoch"], offset=head1["count"], pose=(1.0, 2.0, 0.0))
        hlen2 = struct.unpack("<I", buf2[:4])[0]
        head2 = json.loads(buf2[4 : 4 + hlen2].decode("utf-8"))
        self.assertFalse(head2["reset"])
        self.assertEqual(head2["count"], 0)

        # Live scan pull
        buf_live = mgr.pull_binary(mode="live")
        hlen_l = struct.unpack("<I", buf_live[:4])[0]
        head_l = json.loads(buf_live[4 : 4 + hlen_l].decode("utf-8"))
        self.assertEqual(head_l["type"], "scan")
        self.assertEqual(head_l["count"], 3)

        new_epoch = mgr.clear()
        self.assertGreater(new_epoch, head1["epoch"])

        # 3) Synthetic 18F cloud -> height-band 2D grid -> valid PNG
        sim = Synthetic18FEnvironment()
        meta, png_bytes = project_points_to_grid(sim.scan_around(0.0, 0.0, radius_m=8.0), res=0.2)
        self.assertTrue(meta["available"])
        self.assertGreater(meta["width"], 8)
        self.assertTrue(png_bytes.startswith(b"\x89PNG\r\n\x1a\n"))

        tiny_png = encode_grayscale_png(4, 3, np.zeros((3, 4), dtype=np.uint8))
        self.assertTrue(tiny_png.startswith(b"\x89PNG\r\n\x1a\n"))

        # 3b) Chest E1R URDF Rx(-pi/2) transform maps floor y=+0.98 to z=0.0 and produces clean top-down grid
        raw_e1r = np.array(
            [
                [2.0, 0.98, 0.5],     # floor point in front
                [2.5, 0.98, -0.5],    # floor point in front
                [3.0, 0.28, 0.4],     # wall obstacle at z_base=0.70
                [3.0, -0.22, 0.4],    # wall obstacle at z_base=1.20
                [2.0, -5.00, 0.0],    # extreme ceiling noise -> filtered out (>3.4m)
            ],
            dtype=np.float32,
        )
        upright = transform_chest_lidar_to_base(raw_e1r[:1])
        self.assertAlmostEqual(float(upright[0, 0]), 2.102633, places=3)
        self.assertAlmostEqual(float(upright[0, 1]), 0.5, places=3)
        self.assertAlmostEqual(float(upright[0, 2]), 0.0, places=3)

        chest_mgr = VoxelPointCloudManager(map_voxel=0.1, scan_voxel=0.05, max_map_points=1000)
        # P0-1: accumulate_map=False refreshes live scan preview without mutating or clearing _map
        chest_mgr.ingest_xyz(raw_e1r, frame_id="lidar_chest_front", is_chest_lidar=True, accumulate_map=False)
        self.assertEqual(len(chest_mgr.map_points_copy()), 0)
        self.assertEqual(len(chest_mgr._scan_pts), 4)
        self.assertTrue(np.all(chest_mgr._scan_pts[:, 2] <= 3.45))
        # accumulate_map=True inserts all 4 transformed in-range points into _map
        chest_mgr.ingest_xyz(raw_e1r, frame_id="lidar_chest_front", is_chest_lidar=True, accumulate_map=True)
        chest_pts = chest_mgr.map_points_copy()
        self.assertEqual(len(chest_pts), 4)
        self.assertTrue(np.all(chest_pts[:, 2] <= 3.45))

        # 4) Whitelist bag prefix validation + storage auto-detect
        self.assertEqual(SafeBagRecorder.sanitize_prefix("floor18_test-01"), "floor18_test-01")
        self.assertEqual(SafeBagRecorder.detect_storage_id(search_globs=["/nonexistent/*mcap*"]), "sqlite3")
        with self.assertRaises(ValueError):
            SafeBagRecorder.sanitize_prefix("bad; rm -rf /")

    def test_teleop_watchdog_clamps_obstacle_brake_and_estop(self) -> None:
        # 1) MockX2HAL teleop locks, speed clamps, obstacle brake & watchdog expiration
        m = MockX2HAL(initial_pose=Pose2D(0.0, 0.0, 0.0))
        m.set_locomotion_enabled(False)
        locked = m.set_teleop_velocity(0.3, 0.0, 0.0)
        self.assertFalse(locked["success"])
        self.assertEqual(locked["reason"], "locomotion_locked_safe_mode")

        m.set_locomotion_enabled(True)
        res = m.set_teleop_velocity(2.0, -1.0, 1.5, timeout_s=0.2)
        self.assertTrue(res["success"])
        self.assertLessEqual(res["vx_mps"], 0.35)
        self.assertGreaterEqual(res["vy_mps"], -0.15)
        self.assertLessEqual(res["wz_rps"], 0.30)
        self.assertTrue(res["teleop_active"])

        m.inject_front_obstacle(0.32)
        blk = m.set_teleop_velocity(0.25, 0.0, 0.0)
        self.assertFalse(blk["success"])
        self.assertEqual(blk["reason"], "forward_obstacle_detected")
        m.inject_front_obstacle(None)

        m.set_teleop_velocity(0.25, 0.0, 0.0, timeout_s=0.15)
        time.sleep(0.18)
        m.step_navigation(0.05)
        self.assertFalse(m.get_telemetry()["teleop_active"])

        # 2) AimDKX2HAL teleop watchdog disables input source cleanly after timeout & E-STOP
        hal = AimDKX2HAL(enable_locomotion=True)
        hal._mc_action_desc = "STAND_DEFAULT"
        hal._mc_action_value = 0
        with mock.patch.object(hal, "_enable_motion_input_source", return_value=True) as m_en, mock.patch.object(
            hal, "_disable_motion_input_source"
        ) as m_dis:
            t_res = hal.set_teleop_velocity(0.8, 0.0, -0.9, timeout_s=0.15)
            self.assertTrue(t_res["success"])
            self.assertEqual(t_res["vx_mps"], 0.35)
            self.assertEqual(t_res["wz_rps"], -0.3)
            m_en.assert_called_once()
            time.sleep(0.28)
            self.assertGreaterEqual(m_dis.call_count, 1)
            self.assertFalse(hal.get_telemetry()["teleop_active"])

            hal.set_teleop_velocity(0.2, 0.0, 0.0, timeout_s=0.4)
            hal.emergency_stop("test_estop")
            self.assertFalse(hal.get_telemetry()["teleop_active"])

    def test_fsm_free_pose_navigation_and_multi_waypoint_mission(self) -> None:
        sg = FloorSceneGraph.from_yaml(DEFAULT_SCENE_GRAPH_PATH)
        hal = MockX2HAL(initial_pose=Pose2D(0.0, 0.0, 0.0))
        fsm = TourGuideStateMachine(hal=hal, scene_graph=sg)

        r_pose = fsm.navigate_to_pose(1.2, 0.0, yaw=0.5, label="大厅测试点")
        self.assertTrue(r_pose["success"])
        self.assertEqual(fsm.ctx.state, "NAVIGATING")
        for _ in range(30):
            fsm.tick(dt_s=0.2)
            if fsm.ctx.state == "IDLE":
                break
        self.assertEqual(fsm.ctx.state, "IDLE")
        self.assertAlmostEqual(hal.get_telemetry()["pose"]["x"], 1.2, places=2)

        r_wp = fsm.start_waypoint_mission(
            [
                {"x": 1.8, "y": 0.0, "yaw": 0.0, "label": "WP1"},
                {"room_id": "1801"},
            ]
        )
        self.assertTrue(r_wp["success"])
        self.assertEqual(r_wp["waypoint_total"], 2)
        for _ in range(120):
            fsm.tick(dt_s=0.2)
            if fsm.ctx.state == "EXPLAINING":
                break
        self.assertEqual(fsm.ctx.current_room_id, "1801")
        self.assertEqual(fsm.ctx.state, "EXPLAINING")

        r_cancel = fsm.cancel_navigation()
        self.assertTrue(r_cancel["success"])
        self.assertEqual(fsm.ctx.state, "IDLE")

    def test_bridge_poi_capture_and_world_to_map_calibration(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp_yaml = Path(tmpdir) / "floor_scene_graph.yaml"
            shutil.copy2(ROOT / "tests/fixtures/sample_scene_graph.yaml", tmp_yaml)
            bridge = TourConsoleBridge(scene_graph_path=tmp_yaml)

            targets = bridge.list_capturable_poi_targets()["targets"]
            ids = {t["id"] for t in targets}
            self.assertIn("standby_point", ids)
            self.assertIn("1803:entry", ids)
            self.assertIn("poi_1803_dexterous_hand", ids)

            # Move mock pose, test dry_run then real write
            bridge.hal._pose = Pose2D(3.21, -1.45, 0.785)
            prev_res = bridge.capture_poi_from_live_pose("1803:entry", dry_run=True)
            self.assertTrue(prev_res["dry_run"])
            self.assertEqual(prev_res["after"]["x"], 3.21)
            self.assertNotEqual(FloorSceneGraph.from_yaml(tmp_yaml).rooms["1803"].entry_anchor.x, 3.21)

            save_res = bridge.capture_poi_from_live_pose("1803:entry", dry_run=False)
            self.assertFalse(save_res["dry_run"])
            updated_sg = FloorSceneGraph.from_yaml(tmp_yaml)
            self.assertAlmostEqual(updated_sg.rooms["1803"].entry_anchor.x, 3.21, places=3)
            self.assertAlmostEqual(updated_sg.rooms["1803"].entry_anchor.y, -1.45, places=3)

            cal_res = bridge.update_map_calibration(
                {"origin_x": -1.5, "origin_y": 2.25, "scale_x": 20.0, "scale_y": -20.0, "rotation_deg": 15.0, "calibrated": True}
            )
            self.assertTrue(cal_res["success"])
            self.assertTrue(cal_res["world_to_map"]["calibrated"])
            reloaded = FloorSceneGraph.from_yaml(tmp_yaml)
            self.assertTrue(reloaded.world_to_map["calibrated"])
            self.assertAlmostEqual(reloaded.world_to_map["origin_x"], -1.5, places=3)

    @unittest.skipUnless(
        bool(importlib.util.find_spec("flask")) and bool(importlib.util.find_spec("numpy")),
        "Flask/numpy installed inside containers",
    )
    def test_flask_slam_nav_teleop_and_mjpeg_routes(self) -> None:
        from web_console import flask_app as flask_mod

        client = flask_mod.flask_app.test_client()

        r_bin = client.get("/api/slam/pointcloud.bin?mode=map&epoch=-1&offset=0")
        self.assertEqual(r_bin.status_code, 200)
        hlen = struct.unpack("<I", r_bin.data[:4])[0]
        head = json.loads(r_bin.data[4 : 4 + hlen].decode("utf-8"))
        self.assertEqual(head["type"], "map")
        self.assertGreater(head["count"], 0)

        r_clr = client.post("/api/slam/pointcloud/clear")
        self.assertEqual(r_clr.status_code, 200)
        self.assertTrue(r_clr.get_json()["success"])

        r_grid = client.get("/api/slam/grid")
        self.assertEqual(r_grid.status_code, 200)
        self.assertTrue(r_grid.get_json()["available"])

        r_png = client.get("/api/slam/grid.png")
        self.assertEqual(r_png.status_code, 200)
        self.assertTrue(r_png.data.startswith(b"\x89PNG\r\n\x1a\n"))

        r_mon = client.get("/api/slam/monitor")
        self.assertEqual(r_mon.status_code, 200)
        mon = r_mon.get_json()
        self.assertEqual(len(mon["topics"]), 9)
        self.assertEqual(len(mon["tf_edges"]), 3)

        r_mjpeg = client.get("/api/vision/mjpeg?source=rgbd_head&max_frames=1")
        self.assertEqual(r_mjpeg.status_code, 200)
        self.assertIn("multipart/x-mixed-replace", r_mjpeg.content_type)
        self.assertIn(b"--frame\r\nContent-Type: image/jpeg", r_mjpeg.data)

        r_goal = client.post("/api/nav/goal", json={"x": 1.5, "y": 0.5, "yaw": 0.2, "label": "G1"})
        self.assertEqual(r_goal.status_code, 200)
        self.assertTrue(r_goal.get_json()["result"]["success"])

        r_bad_goal = client.post("/api/nav/goal", json={"x": "bad", "y": 0.0})
        self.assertEqual(r_bad_goal.status_code, 400)

        r_wps = client.post("/api/nav/waypoints", json={"action": "start", "waypoints": [{"x": 1.0, "y": 0.0}]})
        self.assertEqual(r_wps.status_code, 200)
        self.assertTrue(r_wps.get_json()["result"]["success"])

        r_cancel = client.post("/api/nav/cancel")
        self.assertEqual(r_cancel.status_code, 200)

        r_vel = client.post("/api/teleop/vel", json={"vx": 0.2, "vy": 0.0, "wz": 0.1})
        self.assertEqual(r_vel.status_code, 200)
        self.assertTrue(r_vel.get_json()["result"]["success"])

        r_stop = client.post("/api/teleop/stop")
        self.assertEqual(r_stop.status_code, 200)

        r_tgts = client.get("/api/mapping/poi/targets")
        self.assertEqual(r_tgts.status_code, 200)
        self.assertGreater(len(r_tgts.get_json()["targets"]), 0)
        self.assertGreaterEqual(len(r_tgts.get_json()["targets"]), len(flask_mod.bridge.scene_graph.rooms))

        r_bad_bag = client.post("/api/mapping/bag", json={"action": "start", "prefix": "bad;cmd"})
        self.assertEqual(r_bad_bag.status_code, 400)


if __name__ == "__main__":
    unittest.main()
