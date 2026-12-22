"""Regression coverage for large-map search, process activation and offline loop refinement."""
from __future__ import annotations

import importlib.util
import math
import sys
import tempfile
from pathlib import Path
import unittest
from unittest.mock import Mock, patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "ros2_ws/src/tour_guide_bringup"))
HAS_STACK = all(importlib.util.find_spec(m) is not None for m in ("numpy", "scipy"))
HAS_GTSAM = importlib.util.find_spec("gtsam") is not None
HAS_ROS = importlib.util.find_spec("rosbag2_py") is not None


@unittest.skipUnless(HAS_STACK, "NumPy and SciPy required")
class TestLargeMapPyramid(unittest.TestCase):
    def test_negative_ground_and_large_map_pose(self):
        import numpy as np
        from tour_guide_bringup.prior_reloc import GlobalRelocIndex, make_se3_xy_yaw, relocalize_global_2d_3d, se3_to_xyzyaw

        rng = np.random.default_rng(23)
        floor = np.column_stack((rng.uniform(-25, 28, 1600), rng.uniform(-26, 25, 1600), np.full(1600, -1.2)))
        wall_z = np.linspace(-0.91, -0.04, 5)
        local_wall_xy = np.vstack((
            np.column_stack((np.linspace(12, 17.4, 80), np.full(80, 14.05))),
            np.column_stack((np.full(70, 12.0), np.linspace(14, 19, 70))),
            np.column_stack((np.linspace(15, 17.7, 46), np.linspace(17.8, 20, 46))),
            np.column_stack((np.linspace(13, 16, 43), np.full(43, 19.75))),
        ))
        walls = np.column_stack((np.repeat(local_wall_xy, len(wall_z), axis=0), np.tile(wall_z, len(local_wall_xy))))
        remote = walls - [35.5, 34.6, 0.0]
        remote = remote[remote[:, 0] < -20.2]
        bounded_floor = rng.uniform([11.5, 13.7, -1.2], [18, 21, -1.2], (230, 3))
        map_points = np.vstack((remote, walls, floor, bounded_floor, [[28, -26, -0.3], [-25, 25, -0.3]]))
        idx = GlobalRelocIndex(map_points)
        self.assertAlmostEqual(idx.floor_z, -1.2)
        self.assertGreaterEqual(idx.max_x - idx.min_x, 53)
        truth = make_se3_xy_yaw(14.76, 16.34, 0.41, math.radians(135))
        inv = np.linalg.inv(truth)
        scan = np.vstack((walls, bounded_floor)) @ inv[:3, :3].T + inv[:3, 3]
        r = relocalize_global_2d_3d(scan, map_points, (0.0, 0.0, 0.0, 0.0), global_index=idx)
        x, y, z, yaw = se3_to_xyzyaw(r.T_map_from_odom)
        self.assertGreater(r.inlier_ratio, 0.94)
        self.assertAlmostEqual(x, 14.76, delta=0.10, msg=str((x, y, z, math.degrees(yaw), r.rmse_m)))
        self.assertAlmostEqual(y, 16.34, delta=0.10)
        self.assertAlmostEqual(z, 0.41, delta=0.05)
        self.assertAlmostEqual(yaw, math.radians(135), delta=0.04)
        self.assertLess(r.rmse_m, 0.055, msg=str((x, y, z, math.degrees(yaw))))

    def test_branch_and_bound_matches_exhaustive_fine_grid(self):
        import numpy as np
        from tour_guide_bringup.prior_reloc import GlobalRelocIndex

        rng = np.random.default_rng(9)
        points = rng.uniform([-3, -4, -1.0], [5, 2, 0.6], (90, 3))
        idx = GlobalRelocIndex(points)
        scan = points[::7, :2] - [0.33, 0.74]
        yaws = np.linspace(-math.pi, math.pi, 11, endpoint=False)
        nx = np.arange(math.floor((idx.min_x - idx.ox) / idx.resolution), math.ceil((idx.max_x - idx.ox) / idx.resolution) + 1)
        ny = np.arange(math.floor((idx.min_y - idx.oy) / idx.resolution), math.ceil((idx.max_y - idx.oy) / idx.resolution) + 1)
        x, y, angle = (p.ravel() for p in np.meshgrid(idx.ox + (nx + 1e-5) * idx.resolution,
                                                     idx.oy + (ny + 1e-5) * idx.resolution, yaws))
        best_exhaustive = np.sort(idx.score_batch(scan, x, y, angle))[-12:][::-1]
        _, _, _, coarse = idx.search_pyramid(scan, yaws, keep=12)
        np.testing.assert_allclose(coarse, best_exhaustive, atol=1e-6)

    def test_height_search_disambiguates_identical_xy_rooms(self):
        import numpy as np
        from tour_guide_bringup.prior_reloc import GlobalRelocIndex

        rng = np.random.default_rng(1851)
        sc = rng.uniform([-2, -1, -0.9], [3, 1.4, 0.6], (130, 3))
        good = sc + [8, 9, 0.4]
        # An XY-identical room, but with different heights at the same wall locations.
        bad = np.column_stack((sc[:, :2] - [6, 4], rng.permutation(sc[:, 2])))
        idx = GlobalRelocIndex(np.vstack((bad, good)))
        x, y, yaw, score, z = idx.search_pyramid(sc[:, :2], np.array([0.0]),
                                                scan_local_z=sc[:, 2], map_z=[0.1, 0.4, 0.7])
        self.assertAlmostEqual(x[0], 8.0, delta=0.21)
        self.assertAlmostEqual(y[0], 9.0, delta=0.21)
        self.assertAlmostEqual(z[0], 0.4)
        self.assertGreater(score[0], 0.9)

    def test_online_grid_caps_points_without_coarsening(self):
        import numpy as np
        from web_console.cloud_store import VoxelPointCloudManager

        mgr = VoxelPointCloudManager(max_map_points=1000)
        x, y = np.meshgrid(np.linspace(0, 7, 50), np.linspace(0, 7, 50))
        mgr.ingest_xyz(np.column_stack((x.ravel(), y.ravel(), np.full(x.size, 0.8))))
        self.assertEqual(mgr.map_voxel, 0.08)
        self.assertEqual(len(mgr.map_points_copy()), 1000)
        self.assertTrue(mgr.dynamic_filter)
        self.assertEqual(mgr.min_static_hits, 3)

    @unittest.skipUnless(HAS_ROS, "ROS 2 Python modules required")
    def test_global_trigger_launches_prior_if_only_fastlio_is_online(self):
        from web_console.slam_monitor import SlamMonitor

        with tempfile.TemporaryDirectory() as td:
            monitor = SlamMonitor(Path(td))
            try:
                monitor._ros_attached = True
                monitor._active_prior_map_path = "/local/reference/cloud.npy"
                self.assertFalse(monitor.trigger_relocalization()['success'])
                monitor._reset_odom('fast_lio')
                monitor._trigger_reloc_pub = Mock()
                monitor._trigger_reloc_pub.get_subscription_count.side_effect = [0, 1, 1]
                with patch.object(monitor, "_call_official_mapping_rpc", return_value=(False, "unsupported")), \
                        patch.object(monitor, "_publish_prior_map_path", return_value=True) as handoff, \
                        patch.object(monitor.engine_manager, "ensure_started", return_value={"success": True}) as launch:
                    result = monitor.trigger_relocalization()
                launch.assert_called_once_with("fast_lio", ros_attached=True, enable_prior_reloc=True,
                                               prior_map_path="/local/reference/cloud.npy")
                handoff.assert_called_once_with("/local/reference/cloud.npy")
                self.assertTrue(result["prior_triggered"])
                self.assertEqual(monitor._trigger_reloc_pub.publish.call_args.args[0].data, "global")
            finally:
                monitor._ros_attached = False
                monitor.shutdown()

    @unittest.skipUnless(HAS_ROS and HAS_GTSAM, "ROS 2 Python and GTSAM 4.2 required")
    def test_synthetic_rosbag_closes_height_and_wall_drift(self):
        import numpy as np
        import rosbag2_py
        from builtin_interfaces.msg import Time
        from nav_msgs.msg import Odometry
        from rclpy.serialization import serialize_message
        from sensor_msgs_py.point_cloud2 import create_cloud_xyz32
        from std_msgs.msg import Header
        from scripts import refine_mapping_bag as offline

        rng = np.random.default_rng(61210)
        scatter = rng.uniform([0.3, -2.1, -0.22], [6.9, 5.8, 0.75], (1200, 3))
        scatter[:300, 0] = 0.8
        scatter[300:550, 1] = -1.3
        floor = rng.uniform([0.3, -2.1, -0.94], [6.9, 5.8, -0.94], (400, 3))
        world = np.vstack((scatter, floor))
        path = np.array([[0, 0], [1.8, 0], [3.6, 0.2], [5, 1.4], [5, 3.5], [3.3, 4.2],
                         [1.5, 4.0], [0.3, 2.6], [0.15, 1.15], [0, 0]])
        with tempfile.TemporaryDirectory() as td:
            bag, out = Path(td) / "input", Path(td) / "refined"
            writer = rosbag2_py.SequentialWriter()
            writer.open(rosbag2_py.StorageOptions(uri=str(bag), storage_id="sqlite3"), rosbag2_py.ConverterOptions("", ""))
            writer.create_topic(rosbag2_py.TopicMetadata(name=offline.SCAN, type="sensor_msgs/msg/PointCloud2", serialization_format="cdr"))
            writer.create_topic(rosbag2_py.TopicMetadata(name=offline.ODOM, type="nav_msgs/msg/Odometry", serialization_format="cdr"))
            for i, (x, y) in enumerate(path):
                s = 10 + i * 2
                header = Header(frame_id="odom", stamp=Time(sec=s))
                drift = i / (len(path) - 1) * np.array([0.45, 0.07, -0.41])
                msg = Odometry(header=header, child_frame_id="base_link")
                msg.pose.pose.orientation.w = 1.0
                msg.pose.pose.position.x, msg.pose.pose.position.y, msg.pose.pose.position.z = np.r_[x, y, 0.0] + drift
                writer.write(offline.ODOM, serialize_message(msg), s * 10**9)
                pc = create_cloud_xyz32(header, (world + drift).astype(np.float32))
                writer.write(offline.SCAN, serialize_message(pc), s * 10**9)
            del writer
            # Walk the CLI path from rosbag2 serialization through GTSAM and map/metrics export.
            with patch.object(sys, "argv", ["refine_mapping_bag.py", str(bag), str(out)]):
                offline.main()
            import json
            report = json.loads((out / "metrics.json").read_text())
            before, after = report["before"], report["after"]
            self.assertTrue((out / "cloud.npy").is_file())
            self.assertTrue((out / "map.pgm").is_file())
            self.assertGreater(before["loop_abs_z_residual_p95_m"], 0.28)
            self.assertLess(after["loop_abs_z_residual_p95_m"], 0.08)
            self.assertLess(after["wall_band_overlap_nn_p90_m"], before["wall_band_overlap_nn_p90_m"])
