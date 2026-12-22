"""Regression tests for Phase 6 fixes:
1. x2_multimodal_bridge.py syntax/import ordering + parameter initialization without NameError.
2. SlamEngineManager FAST-LIO2 launch command (no empty prior_map_path:= crash) & immediate crash detection.
3. OpenLoong-parity COSTMAP_LUT palette, obstacle-band live_scan_2d filtering & costmap invalidation on live updates.
"""

from __future__ import annotations

import os
from pathlib import Path
import py_compile
import tempfile
from types import SimpleNamespace
import unittest
from unittest import mock

try:
    import numpy as np  # type: ignore
except ImportError:  # pragma: no cover
    np = None  # type: ignore


REPO_ROOT = Path(__file__).resolve().parents[1]


class _FakeParamValue:
    def __init__(self, val):
        self.value = val
        if isinstance(val, bool):
            self.bool_value = val
        elif isinstance(val, int):
            self.integer_value = val
        elif isinstance(val, float):
            self.double_value = val
        else:
            self.string_value = str(val)


class _FakeParam:
    def __init__(self, val):
        self._pv = _FakeParamValue(val)

    def get_parameter_value(self):
        return self._pv


class TestPhase6AudioBridgeAndSlamVisuals(unittest.TestCase):
    def test_x2_multimodal_bridge_compiles_and_declares_params_without_nameerror(self) -> None:
        src_path = REPO_ROOT / "ros2_ws/src/tour_guide_fsm/tour_guide_fsm/x2_multimodal_bridge.py"
        with tempfile.TemporaryDirectory() as td:
            py_compile.compile(str(src_path), cfile=str(Path(td) / "bridge.pyc"), doraise=True)

        import tour_guide_fsm.x2_multimodal_bridge as mb

        params = {}
        fake_qos_enum = SimpleNamespace(BEST_EFFORT=1, VOLATILE=2, KEEP_LAST=3)

        class _HarnessBridge(mb.X2MultimodalBridge):
            def __init__(self):
                mb.X2MultimodalBridge.__init__(self)

            def declare_parameter(self, name, default):
                params[name] = default

            def get_parameter(self, name):
                if name == "enable_vision_bridge":
                    return _FakeParam(False)
                if name == "enable_audio_bridge":
                    return _FakeParam(False)
                if name == "enable_rgbd_locator":
                    return _FakeParam(False)
                if name == "status_topic":
                    return _FakeParam("")
                return _FakeParam(params[name])

            def create_publisher(self, *args, **kwargs):
                return SimpleNamespace(publish=lambda *_a, **_kw: None)

            def create_subscription(self, *args, **kwargs):
                return SimpleNamespace()

            def create_timer(self, *args, **kwargs):
                return SimpleNamespace()

            def get_logger(self):
                return SimpleNamespace(info=lambda *a: None, warn=lambda *a: None, warning=lambda *a: None)

        try:
            with (
                mock.patch("builtins.super", return_value=SimpleNamespace(__init__=lambda *_a, **_kw: None)),
                mock.patch.dict(os.environ, {"X2_VQE_MIN_RMS": "85.5", "X2_VQE_STITCH_WINDOW_S": "0.42"}),
                mock.patch.object(mb, "QoSProfile", side_effect=lambda **kw: SimpleNamespace(**kw)),
                mock.patch.object(mb, "ReliabilityPolicy", fake_qos_enum),
                mock.patch.object(mb, "DurabilityPolicy", fake_qos_enum),
                mock.patch.object(mb, "HistoryPolicy", fake_qos_enum),
            ):
                inst = _HarnessBridge()
        finally:
            pass

        self.assertAlmostEqual(inst.vqe_min_rms, 85.5, places=2)
        self.assertAlmostEqual(inst.vqe_stitch_window_s, 0.42, places=2)

    def test_fast_lio_launch_command_omits_empty_prior_map_and_detects_early_crash(self) -> None:
        from web_console.slam_engines import SlamEngineManager

        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            mgr = SlamEngineManager(root)
            spawned_cmds = []

            class _FakeAliveProc:
                pid = 424242
                returncode = None

                def poll(self):
                    return None

            def _fake_spawn(_self, _key, cmd, _log_name):
                spawned_cmds.append(cmd)
                return _FakeAliveProc()

            with (
                mock.patch.object(mgr, "_fast_lio_available", return_value=True),
                mock.patch.object(mgr, "_pgrep_running", return_value=False),
                mock.patch.object(mgr, "_stop_proc_keys"),
                mock.patch.object(SlamEngineManager, "_spawn_bg", autospec=True, side_effect=_fake_spawn),
            ):
                # 1) Mapping launch (no prior map) must NOT emit 'prior_map_path:='
                res_map = mgr.ensure_started("fast_lio", ros_attached=True, enable_prior_reloc=False, prior_map_path="")
                self.assertTrue(res_map["success"])
                self.assertIn("enable_prior_reloc:=false", spawned_cmds[-1])
                self.assertNotIn("prior_map_path:=", spawned_cmds[-1])

                # 2) Localization launch WITH prior map must include escaped path
                res_loc = mgr.ensure_started(
                    "fast_lio",
                    ros_attached=True,
                    enable_prior_reloc=True,
                    prior_map_path="/tmp/lab/cloud.npy",
                )
                self.assertTrue(res_loc["success"])
                self.assertIn("enable_prior_reloc:=true", spawned_cmds[-1])
                self.assertIn("prior_map_path:=/tmp/lab/cloud.npy", spawned_cmds[-1])

                # 3) Early launch failure resets _active='none' and returns success=False with log tail
                log_dir = root / "logs"
                log_dir.mkdir(parents=True, exist_ok=True)
                (log_dir / "fast_lio_x2.log").write_text("malformed launch argument error\n", encoding="utf-8")

                class _FakeDeadProc:
                    pid = 424243
                    returncode = 1

                    def poll(self):
                        return 1

                with mock.patch.object(
                    SlamEngineManager, "_spawn_bg", autospec=True, return_value=_FakeDeadProc()
                ):
                    res_fail = mgr.ensure_started("fast_lio", ros_attached=True, enable_prior_reloc=False)
                self.assertFalse(res_fail["success"])
                self.assertEqual(mgr._active, "none")
                self.assertIn("malformed launch argument error", res_fail["message"])

    @unittest.skipIf(np is None, "numpy required")
    def test_live_scan_2d_obstacle_band_filtering_and_openloong_costmap_lut(self) -> None:
        from web_console.grid_costmap import COSTMAP_LUT
        from web_console.slam_monitor import SlamMonitor

        # Verify OpenLoong costmap LUT contract: transparent free, steel-blue soft, terracotta lethal, coral-red wall
        self.assertEqual(int(COSTMAP_LUT[0, 3]), 0)
        self.assertEqual(int(COSTMAP_LUT[1, 3]), 0)
        self.assertGreater(int(COSTMAP_LUT[50, 2]), int(COSTMAP_LUT[50, 0]))
        self.assertGreater(int(COSTMAP_LUT[100, 0]), int(COSTMAP_LUT[100, 2]))
        self.assertGreater(int(COSTMAP_LUT[101, 0]), 200)

        with tempfile.TemporaryDirectory() as td:
            mon = SlamMonitor(project_root=Path(td))
            try:
                # Populate scan with floor (-0.94), ceiling (+2.10), and valid obstacle points (-0.30 at x=3.2)
                floor_pts = np.column_stack((np.linspace(0.5, 4.0, 25), np.zeros(25), np.full(25, -0.94)))
                ceil_pts = np.column_stack((np.linspace(0.5, 4.0, 15), np.ones(15), np.full(15, 2.10)))
                obs_pts = np.column_stack((np.full(25, 3.2), np.linspace(-1.0, 1.0, 25), np.full(25, -0.30)))
                scan = np.vstack((floor_pts, ceil_pts, obs_pts)).astype(np.float32)
                with mon.clouds._lock:
                    mon.clouds._scan_pts = scan

                snap = mon.get_monitor_snapshot()
                xs = [pt[0] for pt in snap["live_scan_2d"]]
                self.assertTrue(xs)
                self.assertTrue(all(abs(x - 3.2) < 0.05 for x in xs), f"Expected only obstacle points near x=3.2, got {xs}")

                # Verify _synthesize_costmap('global') refreshes when live_grid_version advances
                pts1 = np.column_stack(
                    (np.full(30, 2.0), np.linspace(-1.0, 1.0, 30), np.full(30, -0.3), np.full(30, 0.55))
                ).astype(np.float32)
                gnd = np.column_stack(
                    (np.linspace(0.2, 2.5, 30), np.zeros(30), np.full(30, -0.94), np.full(30, 0.02))
                ).astype(np.float32)
                with mon._live_grid_lock:
                    mon._live_grid_map.update_from_terrain_points(np.vstack((gnd, pts1)), robot_xy=(0.0, 0.0))
                    mon._live_grid_map.update_from_terrain_points(np.vstack((gnd, pts1)), robot_xy=(0.0, 0.0))
                mon._live_grid_version = 1
                meta1, _png1, ver1 = mon._synthesize_costmap("global")

                pts2 = np.column_stack(
                    (np.full(30, 4.5), np.linspace(-1.5, 1.5, 30), np.full(30, -0.3), np.full(30, 0.55))
                ).astype(np.float32)
                with mon._live_grid_lock:
                    mon._live_grid_map.update_from_terrain_points(np.vstack((gnd, pts2)), robot_xy=(0.0, 0.0))
                    mon._live_grid_map.update_from_terrain_points(np.vstack((gnd, pts2)), robot_xy=(0.0, 0.0))
                mon._live_grid_version = 2
                meta2, _png2, ver2 = mon._synthesize_costmap("global")
                self.assertIsNotNone(meta1)
                self.assertIsNotNone(meta2)
                self.assertGreater(ver2, ver1)
            finally:
                mon.shutdown()


if __name__ == "__main__":
    unittest.main()
