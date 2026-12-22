"""Phase 2 regression & parity tests: terrain_analysis, prior_reloc, 3D/2D SLAM parity, localization lifecycle & L2 KB nav."""

from __future__ import annotations

import importlib.util
import json
import math
from pathlib import Path
import shutil
import sys
import tempfile
import unittest
from types import SimpleNamespace
from unittest import mock

REPO_ROOT = Path(__file__).resolve().parents[1]
for p in (
    REPO_ROOT / "services" / "web_console",
    REPO_ROOT / "services" / "brain_server",
    REPO_ROOT / "ros2_ws" / "src" / "agibot_x2_hal",
    REPO_ROOT / "ros2_ws" / "src" / "tour_guide_fsm",
    REPO_ROOT / "ros2_ws" / "src" / "tour_guide_bringup",
):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

try:
    import numpy as np  # type: ignore
except ImportError:  # pragma: no cover
    np = None  # type: ignore

try:
    from scipy.spatial import cKDTree  # type: ignore
except ImportError:  # pragma: no cover
    cKDTree = None  # type: ignore


def _make_fake_pc2_xyzi(xyzi: "np.ndarray", frame_id: str = "map") -> SimpleNamespace:
    arr = np.asarray(xyzi, dtype="<f4").reshape(-1, 4)
    fields = [
        SimpleNamespace(name="x", offset=0, datatype=7),
        SimpleNamespace(name="y", offset=4, datatype=7),
        SimpleNamespace(name="z", offset=8, datatype=7),
        SimpleNamespace(name="intensity", offset=12, datatype=7),
    ]
    return SimpleNamespace(
        header=SimpleNamespace(frame_id=frame_id),
        width=int(len(arr)),
        height=1,
        point_step=16,
        row_step=16 * int(len(arr)),
        is_bigendian=False,
        fields=fields,
        data=arr.tobytes(),
    )


class TestPhase2TerrainAnalysisAndLaunch(unittest.TestCase):
    def test_terrain_analysis_package_and_fast_lio_launch_wiring(self) -> None:
        pkg_dir = REPO_ROOT / "ros2_ws/src/terrain_analysis"
        self.assertTrue((pkg_dir / "CMakeLists.txt").is_file())
        self.assertTrue((pkg_dir / "package.xml").is_file())
        self.assertTrue((pkg_dir / "src/terrainAnalysis.cpp").is_file())
        ta_launch = (pkg_dir / "launch/terrain_analysis_humanoid.launch.py").read_text(encoding="utf-8")
        self.assertIn("/Odometry", ta_launch)
        self.assertIn("/cloud_registered", ta_launch)

        fl_launch = (REPO_ROOT / "ros2_ws/src/tour_guide_bringup/launch/fast_lio_x2.launch.py").read_text(encoding="utf-8")
        self.assertIn("enable_prior_reloc", fl_launch)
        self.assertIn("prior_map_path", fl_launch)
        self.assertIn("enable_terrain_analysis", fl_launch)
        self.assertIn("prior_reloc_node", fl_launch)
        self.assertIn("terrainAnalysis", fl_launch)
        self.assertIn("UnlessCondition(enable_prior_reloc)", fl_launch)

        setup_py = (REPO_ROOT / "ros2_ws/src/tour_guide_bringup/setup.py").read_text(encoding="utf-8")
        self.assertIn("prior_reloc_node = tour_guide_bringup.prior_reloc_node:main", setup_py)


class TestPhase2PriorRelocAndCloudStore(unittest.TestCase):
    @unittest.skipIf(np is None or cKDTree is None, "numpy and scipy required")
    def test_prior_reloc_npy_load_and_coarse_to_fine_icp_convergence(self) -> None:
        from tour_guide_bringup.prior_reloc import (
            load_prior_map,
            make_se3_xy_yaw,
            relocalize_coarse_to_fine,
            se3_to_xyzyaw,
        )

        # Build recognizable L-shaped corner + textured walls in map frame (floor + 2 walls + table edge)
        fx, fy = np.meshgrid(np.linspace(-2.0, 4.0, 25), np.linspace(-2.0, 4.0, 25))
        floor = np.column_stack((fx.ravel(), fy.ravel(), np.full(fx.size, -0.94)))
        wx = np.column_stack((np.full(120, 4.0), np.repeat(np.linspace(-2.0, 4.0, 30), 4), np.tile(np.linspace(-0.7, 0.8, 4), 30)))
        wy = np.column_stack((np.repeat(np.linspace(-2.0, 4.0, 30), 4), np.full(120, 4.0), np.tile(np.linspace(-0.7, 0.8, 4), 30)))
        pillar_ang = np.linspace(0, 2 * math.pi, 24, endpoint=False)
        pillar = np.column_stack((-1.0 + 0.35 * np.cos(pillar_ang), 2.0 + 0.35 * np.sin(pillar_ang), np.linspace(-0.7, 0.8, 24)))
        map_pts = np.vstack((floor, wx, wy, pillar)).astype(np.float32)

        with tempfile.TemporaryDirectory() as td:
            npy_path = Path(td) / "cloud.npy"
            np.save(npy_path, map_pts)
            loaded = load_prior_map(npy_path)
            self.assertEqual(loaded.shape, map_pts.shape)

        # True transform map<-odom: (dx=0.22, dy=-0.18, dz=0.04, dyaw=+18 deg)
        T_true = make_se3_xy_yaw(0.22, -0.18, 0.04, math.radians(18.0))
        T_odom_from_map = np.linalg.inv(T_true)
        scan_odom = loaded @ T_odom_from_map[:3, :3].T + T_odom_from_map[:3, 3]

        # Run coarse-to-fine ICP starting from identity guess
        res = relocalize_coarse_to_fine(scan_odom, loaded, (0.0, 0.0, 0.0, 0.0), yaw_search_deg=30.0, yaw_step_deg=6.0)
        self.assertTrue(res.converged)
        self.assertGreater(res.inlier_ratio, 0.85)
        self.assertLess(res.rmse_m, 0.03)
        rx, ry, rz, ryaw = se3_to_xyzyaw(res.T_map_from_odom)
        self.assertAlmostEqual(rx, 0.22, delta=0.05)
        self.assertAlmostEqual(ry, -0.18, delta=0.05)
        self.assertAlmostEqual(rz, 0.04, delta=0.04)
        self.assertAlmostEqual(ryaw, math.radians(18.0), delta=0.03)

    @unittest.skipIf(np is None, "numpy required")
    def test_cloud_store_subvoxel_coords_3d_spherical_carve_and_cloud_config(self) -> None:
        from web_console.cloud_store import VoxelPointCloudManager, clean_outliers_for_save, cloud_xyzi

        mgr = VoxelPointCloudManager()
        self.assertAlmostEqual(mgr.map_voxel, 0.08, places=3)
        self.assertTrue(mgr.dynamic_filter)
        self.assertEqual(mgr.min_static_hits, 3)

        # Sub-voxel real float coords are preserved (not quantized to (idx+0.5)*0.08)
        pt = np.array([[1.01, -0.49, 0.23]], dtype=np.float32)
        mgr.ingest_xyz(pt, frame_id="map", accumulate_map=True)
        out = mgr.map_points_copy()
        self.assertAlmostEqual(float(out[0, 0]), 1.01, places=3)
        self.assertAlmostEqual(float(out[0, 1]), -0.49, places=3)
        self.assertAlmostEqual(float(out[0, 2]), 0.23, places=3)

        # 3D spherical (180x50) ray-carving: low foreground tabletop beneath upper back wall MUST survive!
        mgr_dyn = VoxelPointCloudManager(dynamic_filter=True, min_static_hits=3)
        # Table at x=2.0, z=-0.35 (el ~ -9.9 deg), wall high up at x=5.0, z=+0.50 (el ~ +5.7 deg)
        tx, ty = np.meshgrid(np.linspace(1.7, 2.3, 6), np.linspace(-0.4, 0.4, 6))
        table_pts = np.column_stack((tx.ravel(), ty.ravel(), np.full(tx.size, -0.35, dtype=np.float32)))
        wy, wz = np.meshgrid(np.linspace(-0.8, 0.8, 12), np.linspace(0.35, 0.90, 6))
        high_wall = np.column_stack((np.full(wy.size, 5.0, dtype=np.float32), wy.ravel(), wz.ravel()))
        floor = np.column_stack((np.repeat(np.linspace(-1.0, 4.0, 10), 6), np.tile(np.linspace(-1.0, 1.0, 6), 10), np.full(60, -0.94)))
        # Insert table + wall on frame 1 (hits=1 for table, hits=1 for wall)
        mgr_dyn.ingest_xyz(
            np.vstack((floor, table_pts, high_wall)).astype(np.float32),
            frame_id="map",
            pose=(0.0, 0.0, 0.0),
            pose_z=0.0,
            accumulate_map=True,
            from_live_stream=True,
        )
        # Subsequent frames only scan upper wall (e.g. chest occluded or table thin) -> table elevation (-10 deg) NOT carved by +6 deg wall!
        for _ in range(3):
            mgr_dyn.ingest_xyz(
                np.vstack((floor, high_wall)).astype(np.float32),
                frame_id="map",
                pose=(0.0, 0.0, 0.0),
                pose_z=0.0,
                accumulate_map=True,
                from_live_stream=True,
            )
        surviving_table = [p for p in mgr_dyn._cand_voxels.values() if 1.6 <= p[0] <= 2.4 and p[2] < -0.20]
        self.assertGreater(len(surviving_table), 10, "3D spherical depth buffer must preserve lower tabletops beneath higher walls")

        # Test cloud_xyzi decoder
        pc2_xyzi = _make_fake_pc2_xyzi(np.array([[1.0, 2.0, -0.5, 0.35], [2.0, 0.0, -0.9, 0.02]], dtype=np.float32))
        dec = cloud_xyzi(pc2_xyzi)
        self.assertIsNotNone(dec)
        self.assertEqual(dec.shape, (2, 4))
        self.assertAlmostEqual(float(dec[0, 3]), 0.35, places=3)

        # SOR cleaner drops isolated spikes while preserving dense cloud
        rng = np.random.default_rng(11)
        dense = np.column_stack((rng.uniform(-2, 2, 700), rng.uniform(-2, 2, 700), np.zeros(700))).astype(np.float32)
        outliers = np.array([[50.0, 50.0, 3.0], [-40.0, 30.0, 4.0], [18.0, -25.0, 2.5]], dtype=np.float32)
        cleaned = clean_outliers_for_save(np.vstack((dense, outliers)))
        self.assertLess(len(cleaned), len(dense) + len(outliers))
        self.assertGreater(len(cleaned), 500)


class TestPhase2SlamLifecycleAndOfflineOpenVocab(unittest.TestCase):
    @unittest.skipIf(np is None, "numpy required")
    def test_terrain_map_ingestion_local_costmap_and_reloc_lifecycle(self) -> None:
        from web_console.slam_monitor import SlamMonitor

        mon = SlamMonitor(project_root=REPO_ROOT)
        try:
            # 1) has_active_slam_odom MUST return False if _map_locked_to_slam=True without fresh odom
            with mon._lock:
                mon._map_locked_to_slam = True
                mon._last_external_odom_mono = 0.0
                mon._external_odom_source = ""
            self.assertFalse(mon.has_active_slam_odom())

            # 2) stop_mapping keeps FAST-LIO2 running (localization continuity!)
            mon.engine_manager.ensure_started("fast_lio", ros_attached=False)
            mon._mapping_active = True
            mon._accumulate_enabled = True
            stop_res = mon.stop_mapping()
            self.assertTrue(stop_res["success"])
            self.assertFalse(stop_res["mapping_active"])
            self.assertFalse(mon._accumulate_enabled)
            self.assertEqual(mon.engine_manager._active, "fast_lio")

            # 3) /terrain_map ingestion + 2-frame occ_thresh=0.90 confirmation + clean local costmap on tilted floor
            mon._mapping_active = True
            mon._accumulate_enabled = True
            fx, fy = np.meshgrid(np.linspace(-2.0, 3.0, 20), np.linspace(-2.0, 2.0, 16))
            floor_xyzi = np.column_stack((fx.ravel(), fy.ravel(), np.full(fx.size, -0.94), np.full(fx.size, 0.02)))
            obs_xyzi = np.column_stack((np.full(20, 2.5), np.repeat(np.linspace(-1.0, 1.0, 10), 2), np.full(20, 0.20), np.full(20, 0.65)))
            msg_1frame = _make_fake_pc2_xyzi(np.vstack((floor_xyzi, obs_xyzi)))
            mon._on_terrain_map(msg_1frame)
            # 1 frame has logodds=0.85 <= 0.90 -> not yet confirmed occupied
            occ1 = mon._live_grid_map.to_occupancy_grid_int8_2d()
            self.assertEqual(int((occ1 == 100).sum()), 0)
            # 2nd frame confirms obstacles cleanly
            mon._on_terrain_map(msg_1frame)
            occ2 = mon._live_grid_map.to_occupancy_grid_int8_2d()
            self.assertGreater(int((occ2 == 100).sum()), 3)

            # Local costmap uses /terrain_map or tilted ground plane -> empty flat/tilted floor has zero obstacles!
            tilted = np.column_stack((fx.ravel(), fy.ravel(), -0.94 + 0.03 * fx.ravel())).astype(np.float32)
            with mon.clouds._lock:
                mon.clouds._scan_pts = tilted
            with mon._lock:
                mon._last_terrain_map_mono = 0.0
                mon._latest_terrain_xyzi = None
                mon._synth_costmap_cache.clear()
                mon._grid_meta = None
                mon._grid_png = None
            l_meta, _l_png, _ = mon._synthesize_costmap("local")
            self.assertEqual(l_meta["source"], "synthesized_local_window")
        finally:
            mon.shutdown()

    def test_offline_3tier_open_vocab_navigation_and_cloud_config_routes(self) -> None:
        from web_console.state_bridge import TourConsoleBridge

        with tempfile.TemporaryDirectory() as td:
            tmp_sg = Path(td) / "scene.yaml"
            shutil.copy2(REPO_ROOT / "tests/fixtures/sample_scene_graph.yaml", tmp_sg)
            bridge = TourConsoleBridge(scene_graph_path=tmp_sg, bridge_mode="standalone")
            try:
                # L1: calibrated POI matches directly -> source == 'scene_poi'
                l1 = bridge.resolve_semantic_navigation_target("灵巧手")
                self.assertIsNotNone(l1)
                self.assertEqual(l1["source"], "scene_poi")

                # L2: room highlights/description query in fixtures -> resolves to kb_room_anchor + post_arrival_visual_align!
                l2 = bridge.resolve_semantic_navigation_target("迎宾")
                self.assertIsNotNone(l2)
                self.assertEqual(l2["source"], "kb_room_anchor")
                self.assertTrue(l2["post_arrival_visual_align"])

                prep = bridge._prepare_approach_step({"object_name": "迎宾", "stop_distance_m": 1.0})
                self.assertEqual(prep["kind"], "room_then_visual")
                self.assertEqual(len(prep["steps"]), 2)
                self.assertEqual(prep["steps"][0]["name"], "navigate_pose")
                self.assertEqual(prep["steps"][1]["name"], "approach_object")
                self.assertTrue(prep["steps"][1]["arguments"]["visual_only"])

                if importlib.util.find_spec("flask") is not None:
                    from web_console.flask_app import create_app

                    app = create_app(custom_bridge=bridge)
                    cl = app.test_client()
                    r_get = cl.get("/api/slam/cloud_config")
                    self.assertEqual(r_get.status_code, 200)
                    r_post = cl.post("/api/slam/cloud_config", json={"dynamic_filter": True, "min_static_hits": 4})
                    self.assertEqual(r_post.status_code, 200)
                    cfg = r_post.get_json()["cloud_config"]
                    self.assertTrue(cfg["dynamic_filter"])
                    self.assertEqual(cfg["min_static_hits"], 4)
            finally:
                bridge.shutdown()


if __name__ == "__main__":
    unittest.main()
