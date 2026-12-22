"""Unit tests for floor_scene_graph.yaml (1801-1814) and scripts/update_poi.py."""

from __future__ import annotations

import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
for p in (ROOT / "ros2_ws/src/agibot_x2_hal", ROOT / "ros2_ws/src/tour_guide_fsm"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from tour_guide_fsm.scene_graph import DEFAULT_SCENE_GRAPH_PATH, FloorSceneGraph


FIXTURE_SCENE_GRAPH = ROOT / "tests/fixtures/sample_scene_graph.yaml"
EMPTY_SKELETON_GRAPH = ROOT / "tests/fixtures/empty_14room_skeleton.yaml"


class TestSceneGraphAndPoiTool(unittest.TestCase):
    def test_all_14_rooms_and_devices_valid(self) -> None:
        # 1. Read-only structural integrity check on active field scene (supports 4-room calibrated 18F or future edits)
        sg_prod = FloorSceneGraph.from_yaml(DEFAULT_SCENE_GRAPH_PATH)
        self.assertGreaterEqual(len(sg_prod.rooms), 1)
        for dev in sg_prod.devices.values():
            self.assertIn(dev.room_id, sg_prod.rooms)
        for r in sg_prod.custom_routes:
            r_ids = r.get("room_ids", []) if isinstance(r, dict) else getattr(r, "room_ids", [])
            for rid in r_ids:
                self.assertIn(rid, sg_prod.rooms)

        # 2. Empty 14-room skeleton fixture verifies clean default contract
        sg_skel = FloorSceneGraph.from_yaml(EMPTY_SKELETON_GRAPH)
        expected_rooms = [str(r) for r in range(1801, 1815)]
        for rid in expected_rooms:
            self.assertIn(rid, sg_skel.rooms, f"Missing room {rid}")
        self.assertEqual(sg_skel.devices, {})
        self.assertEqual(sg_skel.standby_point.x, 0.0)
        self.assertEqual(sg_skel.routes, {})
        self.assertEqual(sg_skel.custom_routes, [])
        self.assertEqual(sg_skel.expand_route(""), [])
        with self.assertRaises(KeyError):
            sg_skel.expand_route("default_full_tour")

        # 3. Sample fixture exercises rich device POIs + movable visual alignment metadata
        sg_fix = FloorSceneGraph.from_yaml(FIXTURE_SCENE_GRAPH)
        self.assertGreaterEqual(len(sg_fix.devices), 10)
        self.assertTrue(any(d.movable and d.visual_align.get("enabled") for d in sg_fix.devices.values()))

    def test_update_poi_on_temp_copy(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp_yaml = Path(tmpdir) / "floor_scene_graph.yaml"
            shutil.copy2(FIXTURE_SCENE_GRAPH, tmp_yaml)
            before = FloorSceneGraph.from_yaml(tmp_yaml).devices["poi_1803_dexterous_hand"].pose

            proc = subprocess.run(
                [
                    sys.executable,
                    str(ROOT / "scripts/update_poi.py"),
                    "--config",
                    str(tmp_yaml),
                    "--poi",
                    "poi_1803_dexterous_hand",
                    "--dx",
                    "0.25",
                    "--dy",
                    "-0.15",
                    "--dyaw",
                    "0.1",
                ],
                capture_output=True,
                text=True,
                check=True,
            )
            self.assertIn("Updated", proc.stdout)
            after = FloorSceneGraph.from_yaml(tmp_yaml).devices["poi_1803_dexterous_hand"].pose
            self.assertAlmostEqual(after.x, before.x + 0.25, places=3)
            self.assertAlmostEqual(after.y, before.y - 0.15, places=3)


if __name__ == "__main__":
    unittest.main()
