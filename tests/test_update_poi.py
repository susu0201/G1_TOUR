"""Unit tests for scripts/update_poi.py quaternion conversion and multi-target calibration."""

from __future__ import annotations

import contextlib
import io
import math
import shutil
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SCRIPTS_DIR = ROOT / "scripts"
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

import update_poi  # type: ignore


FIXTURE_SCENE_GRAPH = ROOT / "tests/fixtures/sample_scene_graph.yaml"


class TestUpdatePoi(unittest.TestCase):
    def test_quat_to_yaw(self) -> None:
        self.assertAlmostEqual(update_poi.quat_to_yaw(0.0, 0.0, 0.0, 1.0), 0.0, places=4)
        self.assertAlmostEqual(
            update_poi.quat_to_yaw(0.0, 0.0, math.sin(math.pi / 4), math.cos(math.pi / 4)),
            round(math.pi / 2, 4),
            places=3,
        )
        self.assertAlmostEqual(
            update_poi.quat_to_yaw(0.0, 0.0, math.sin(-math.pi / 4), math.cos(-math.pi / 4)),
            round(-math.pi / 2, 4),
            places=3,
        )
        yaw_pi = update_poi.quat_to_yaw(0.0, 0.0, 1.0, 0.0)
        self.assertAlmostEqual(abs(yaw_pi), round(math.pi, 4), places=3)

    def test_update_all_target_kinds_on_temp_copy(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp_yaml = Path(tmpdir) / "floor_scene_graph.yaml"
            shutil.copy2(FIXTURE_SCENE_GRAPH, tmp_yaml)

            # 1. Device POI absolute mark + relative delta fine-tune
            rc = update_poi.main(
                ["--config", str(tmp_yaml), "--poi", "poi_1803_dexterous_hand", "--x", "12.3456", "--y", "-2.5", "--yaw", "1.2345"]
            )
            self.assertEqual(rc, 0)
            rc = update_poi.main(
                ["--config", str(tmp_yaml), "--poi", "poi_1803_dexterous_hand", "--dx", "0.1", "--dy", "-0.2"]
            )
            self.assertEqual(rc, 0)
            data = update_poi.load_yaml(tmp_yaml)
            self.assertEqual(data["devices"]["poi_1803_dexterous_hand"]["pose"], {"x": 12.4456, "y": -2.7, "yaw": 1.2345})

            # 2. standby_point, corridor waypoint, room door & room entry
            self.assertEqual(
                update_poi.main(["--config", str(tmp_yaml), "--poi", "standby_point", "--x", "0.12", "--y", "0.34", "--yaw", "0.5"]),
                0,
            )
            self.assertEqual(
                update_poi.main(["--config", str(tmp_yaml), "--poi", "corridor_east_01", "--x", "4.2", "--y", "0.1", "--yaw", "0.0"]),
                0,
            )
            self.assertEqual(
                update_poi.main(["--config", str(tmp_yaml), "--poi", "1803:door", "--x", "9.1", "--y", "1.5", "--yaw", "1.57"]),
                0,
            )
            self.assertEqual(
                update_poi.main(["--config", str(tmp_yaml), "--poi", "1803:entry", "--x", "9.2", "--y", "3.1", "--yaw", "1.57"]),
                0,
            )

            data = update_poi.load_yaml(tmp_yaml)
            self.assertEqual(data["standby_point"]["x"], 0.12)
            self.assertEqual(data["standby_point"]["y"], 0.34)
            self.assertEqual(data["standby_point"]["yaw"], 0.5)
            self.assertEqual(data["corridor_waypoints"]["corridor_east_01"], {"x": 4.2, "y": 0.1, "yaw": 0.0})
            self.assertEqual(data["rooms"]["1803"]["door_waypoint"], {"x": 9.1, "y": 1.5, "yaw": 1.57})
            self.assertEqual(data["rooms"]["1803"]["entry_anchor"], {"x": 9.2, "y": 3.1, "yaw": 1.57})

    def test_validate_only_and_list(self) -> None:
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            rc = update_poi.main(["--config", str(FIXTURE_SCENE_GRAPH), "--list"])
        self.assertEqual(rc, 0)
        out = buf.getvalue()
        self.assertIn("standby_point", out)
        self.assertIn("poi_1803_dexterous_hand", out)
        self.assertIn("corridor_east_01", out)
        self.assertIn("<room_id>:door", out)

        with contextlib.redirect_stdout(io.StringIO()):
            self.assertEqual(
                update_poi.main(["--config", str(FIXTURE_SCENE_GRAPH), "--poi", "1803:entry", "--validate-only"]),
                0,
            )
        with contextlib.redirect_stderr(io.StringIO()):
            self.assertEqual(
                update_poi.main(["--config", str(FIXTURE_SCENE_GRAPH), "--poi", "nonexistent_poi", "--validate-only"]),
                1,
            )


if __name__ == "__main__":
    unittest.main()
