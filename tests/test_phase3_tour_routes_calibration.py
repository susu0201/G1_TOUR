"""Phase 3 unit tests: hierarchical stops, chained route preview, stdlib ingest, per-scene KB isolation, unified 2D UI."""

from __future__ import annotations

import dataclasses
import importlib.util
import io
import json
import shutil
import sys
import tempfile
import unittest
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
for p in (
    ROOT,
    ROOT / "ros2_ws/src/agibot_x2_hal",
    ROOT / "ros2_ws/src/tour_guide_fsm",
    ROOT / "services/brain_server",
    ROOT / "services/web_console",
):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from agibot_x2_hal.base_hal import Pose2D
from agibot_x2_hal.mock_hal import MockX2HAL
from data.knowledge_base.ingest import extract_text_from_file
from tour_guide_fsm.behavior_tree import TourGuideStateMachine
from tour_guide_fsm.scene_graph import FloorSceneGraph
from web_console.state_bridge import TourConsoleBridge

HAS_FLASK = importlib.util.find_spec("flask") is not None
SAMPLE_SG_PATH = ROOT / "tests/fixtures/sample_scene_graph.yaml"


class TestPhase3TourRoutesCalibration(unittest.TestCase):
    def _copy_minimal_scene_workspace(self, tmpdir: str) -> Path:
        root = Path(tmpdir)
        cfg = root / "config"
        cfg.mkdir(parents=True, exist_ok=True)
        shutil.copy2(SAMPLE_SG_PATH, cfg / "floor_scene_graph.yaml")
        return cfg / "floor_scene_graph.yaml"

    def test_scene_graph_hierarchical_stops_and_legacy_routes(self) -> None:
        sg = FloorSceneGraph.from_yaml(SAMPLE_SG_PATH)
        self.assertIsNone(sg.validate())
        sg.devices["poi_1803_bimanual_bench"] = dataclasses.replace(
            sg.devices["poi_1803_dexterous_hand"],
            poi_id="poi_1803_bimanual_bench",
            name="双臂遥操作工作台",
            pose=Pose2D(10.2, 3.8, 1.2),
        )

        # Hierarchical schema: room intro + multiple devices inside same room
        sg.custom_routes.append(
            {
                "route_id": "custom_multi_dev",
                "name": "多设备精讲",
                "stops": [
                    {
                        "room_id": "1803",
                        "poi_ids": ["poi_1803_dexterous_hand", "poi_1803_bimanual_bench"],
                        "include_room_intro": True,
                    },
                    {"room_id": "1806", "poi_ids": [], "include_room_intro": True},
                ],
                "return_to_standby": False,
            }
        )
        expanded = sg.expand_route_stops("custom_multi_dev")
        self.assertEqual(len(expanded), 4)
        self.assertEqual(expanded[0]["kind"], "room")
        self.assertEqual(expanded[1]["poi_id"], "poi_1803_dexterous_hand")
        self.assertEqual(expanded[2]["poi_id"], "poi_1803_bimanual_bench")
        self.assertEqual(expanded[3]["room_id"], "1806")
        self.assertFalse(sg.route_returns_to_standby("custom_multi_dev"))

        # Shorthand flat stop format also normalizes cleanly
        flat_expanded = sg.expand_stops_list(
            [
                {"kind": "room", "room_id": "1803"},
                {"kind": "device", "room_id": "1803", "poi_id": "poi_1803_dexterous_hand"},
            ]
        )
        self.assertEqual(len(flat_expanded), 2)
        self.assertEqual(flat_expanded[0]["kind"], "room")
        self.assertEqual(flat_expanded[1]["kind"], "device")
        self.assertEqual(flat_expanded[1]["poi_id"], "poi_1803_dexterous_hand")

        # Legacy route defaults to return_to_standby=True
        sg.routes["legacy_demo"] = ["1803", "1806"]
        default_expanded = sg.expand_route_stops("legacy_demo")
        self.assertGreaterEqual(len(default_expanded), 2)
        self.assertTrue(sg.route_returns_to_standby("legacy_demo"))

    def test_fsm_multi_stop_auto_advance_pause_resume_skip_and_standby(self) -> None:
        sg = FloorSceneGraph.from_yaml(SAMPLE_SG_PATH)
        sg.devices["poi_1803_bimanual_bench"] = dataclasses.replace(
            sg.devices["poi_1803_dexterous_hand"],
            poi_id="poi_1803_bimanual_bench",
            name="双臂遥操作工作台",
            pose=Pose2D(10.2, 3.8, 1.2),
        )
        sg.custom_routes.append(
            {
                "route_id": "demo_route",
                "name": "实验室联讲",
                "stops": [
                    {
                        "room_id": "1803",
                        "poi_ids": ["poi_1803_dexterous_hand", "poi_1803_bimanual_bench"],
                        "include_room_intro": True,
                    },
                ],
                "return_to_standby": True,
            }
        )
        hal = MockX2HAL()
        fsm = TourGuideStateMachine(hal=hal, scene_graph=sg)

        start = fsm.start_welcome_tour("demo_route")
        self.assertTrue(start["success"])
        progress = fsm.get_status_dict()["tour_progress"]
        self.assertEqual(progress["route_id"], "demo_route")
        self.assertEqual(progress["total_stops"], 3)
        self.assertEqual(progress["stop_index"], 0)
        self.assertEqual(progress["stops"][0]["status"], "active")

        # Tick until arrival + explanation finishes on Stop 0 (room intro) -> auto-advance to Stop 1
        advanced_to_stop1 = False
        for _ in range(160):
            fsm.tick(0.5)
            # MockX2HAL keeps _speaking=True until stop_speaking(); clear speech once explaining starts
            if fsm.ctx.state == "EXPLAINING" and getattr(fsm.hal, "_speaking", False):
                fsm.hal.stop_speaking()
            tp = fsm.get_status_dict()["tour_progress"]
            if tp["stop_index"] >= 1:
                advanced_to_stop1 = True
                break
        self.assertTrue(advanced_to_stop1)
        self.assertEqual(fsm.get_status_dict()["tour_progress"]["stops"][0]["status"], "done")

        # Pause & resume keeps current active route stop
        fsm.pause_tour()
        self.assertEqual(fsm.ctx.state, "PAUSED")
        fsm.resume_tour()
        self.assertEqual(fsm.get_status_dict()["tour_progress"]["stop_index"], 1)

        # Skip Stop 1 -> moves to Stop 2
        skip1 = fsm.skip_tour_stop()
        self.assertTrue(skip1["success"])
        tp = fsm.get_status_dict()["tour_progress"]
        self.assertEqual(tp["stops"][1]["status"], "skipped")
        self.assertEqual(tp["stop_index"], 2)

        # Finish or skip final stop -> return_to_standby triggers RETURNING -> STANDBY
        skip2 = fsm.skip_tour_stop()
        self.assertTrue(skip2["success"])
        self.assertEqual(fsm.ctx.state, "RETURNING")

    def test_bridge_hierarchical_routes_preview_path_and_scene_kb_isolation(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            sc_path = self._copy_minimal_scene_workspace(tmpdir)
            bridge = TourConsoleBridge(scene_graph_path=sc_path, bridge_mode="standalone")
            up_poi = bridge.upsert_scene_poi(
                {
                    "poi_id": "poi_1803_bimanual_bench",
                    "name": "双臂遥操作工作台",
                    "room_id": "1803",
                    "pose": {"x": 10.2, "y": 3.8, "yaw": 1.2},
                }
            )
            self.assertTrue(up_poi["success"])

            # Save hierarchical route with room intro + two devices in same room
            stops = [
                {"kind": "room", "room_id": "1803"},
                {"kind": "device", "room_id": "1803", "poi_id": "poi_1803_dexterous_hand"},
                {"kind": "device", "room_id": "1803", "poi_id": "poi_1803_bimanual_bench"},
            ]
            saved = bridge.save_custom_route(
                name="1803精细路线",
                stops=stops,
                return_to_standby=True,
                description="room + 2 devices",
            )
            self.assertTrue(saved["success"])
            rid = saved["route"]["route_id"]
            self.assertEqual(len(saved["route"]["stops"]), 3)
            self.assertTrue(saved["route"]["return_to_standby"])

            preview = bridge.preview_route_path(route_id=rid)
            self.assertTrue(preview["success"])
            self.assertEqual(preview["route_id"], rid)
            self.assertGreaterEqual(len(preview["polyline"]), 2)
            self.assertGreater(preview["total_distance_m"], 0.0)
            self.assertEqual(len(preview["stops"]), 3)

            # Deleting one device POI automatically prunes it from custom route stops
            del_poi = bridge.delete_scene_poi("poi_1803_bimanual_bench")
            self.assertTrue(del_poi["success"])
            routes_after = bridge.list_custom_routes()["custom_routes"]
            matched = next(r for r in routes_after if r["route_id"] == rid)
            self.assertEqual(len(matched["stops"]), 2)
            self.assertEqual(len(bridge.scene_graph.expand_route_stops(rid)), 2)

            # Per-scene KB isolation: default floor_18f vs custom scene
            default_raw, default_parsed = bridge._kb_dirs()
            self.assertEqual(default_raw.name, "raw")
            self.assertNotIn("scenes", default_raw.parts)

            c_res = bridge.create_scene(
                scene_id="phase3_expo",
                floor_name="Phase3测试层",
                map_source="slam_grid",
                activate=True,
            )
            self.assertTrue(c_res["success"])
            expo_raw, expo_parsed = bridge._kb_dirs()
            self.assertIn("scenes", expo_raw.parts)
            self.assertIn("phase3_expo", expo_raw.parts)
            self.assertIn("phase3_expo", expo_parsed.parts)

    def test_stdlib_docx_pptx_extract_and_bridge_helper(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            docx_path = tmp / "lab_intro.docx"
            with zipfile.ZipFile(docx_path, "w") as zf:
                zf.writestr(
                    "word/document.xml",
                    '<?xml version="1.0" encoding="UTF-8"?>'
                    '<w:document xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main">'
                    "<w:body><w:p><w:r><w:t>1803灵巧手实验室简介</w:t></w:r></w:p>"
                    "<w:p><w:r><w:t>支持触觉反馈抓取。</w:t></w:r></w:p></w:body></w:document>",
                )

            pptx_path = tmp / "slides.pptx"
            with zipfile.ZipFile(pptx_path, "w") as zf:
                zf.writestr(
                    "ppt/slides/slide1.xml",
                    '<?xml version="1.0" encoding="UTF-8"?>'
                    '<p:sld xmlns:p="http://schemas.openxmlformats.org/presentationml/2006/main" '
                    'xmlns:a="http://schemas.openxmlformats.org/drawingml/2006/main">'
                    "<p:cSld><p:spTree><p:sp><p:txBody><a:p><a:r><a:t>第一页：具身智能平台</a:t></a:r></a:p>"
                    "</p:txBody></p:sp></p:spTree></p:cSld></p:sld>",
                )

            docx_text = extract_text_from_file(docx_path)
            pptx_text = extract_text_from_file(pptx_path)
            self.assertIn("1803灵巧手实验室简介", docx_text)
            self.assertIn("支持触觉反馈抓取", docx_text)
            self.assertIn("第一页：具身智能平台", pptx_text)

            sc_path = self._copy_minimal_scene_workspace(tmpdir)
            bridge = TourConsoleBridge(scene_graph_path=sc_path, bridge_mode="standalone")
            ext_res = bridge.extract_kb_file("lab_intro.docx", docx_path.read_bytes())
            self.assertTrue(ext_res["success"])
            self.assertIn("1803灵巧手实验室简介", ext_res["text"])

    @unittest.skipIf(not HAS_FLASK, "flask not installed in this container")
    def test_flask_phase3_route_preview_and_kb_extract_endpoints(self) -> None:
        from web_console.flask_app import create_app

        with tempfile.TemporaryDirectory() as tmpdir:
            sc_path = self._copy_minimal_scene_workspace(tmpdir)
            bridge = TourConsoleBridge(scene_graph_path=sc_path, bridge_mode="standalone")
            app = create_app(custom_bridge=bridge)
            client = app.test_client()

            save_resp = client.post(
                "/api/routes",
                data=json.dumps(
                    {
                        "name": "API路线",
                        "stops": [
                            {"kind": "room", "room_id": "1803"},
                            {"kind": "device", "room_id": "1803", "poi_id": "poi_1803_dexterous_hand"},
                        ],
                        "return_to_standby": True,
                    }
                ),
                content_type="application/json",
            )
            self.assertEqual(save_resp.status_code, 200)
            saved_data = save_resp.get_json()
            rid = saved_data["route"]["route_id"]

            prev_get = client.get(f"/api/routes/{rid}/preview_path")
            self.assertEqual(prev_get.status_code, 200)
            self.assertTrue(prev_get.get_json()["success"])
            self.assertGreaterEqual(len(prev_get.get_json()["polyline"]), 2)

            prev_post = client.post(
                "/api/routes/preview_path",
                data=json.dumps({"room_ids": ["1803", "1806"], "return_to_standby": False}),
                content_type="application/json",
            )
            self.assertEqual(prev_post.status_code, 200)
            self.assertTrue(prev_post.get_json()["success"])

            buf = io.BytesIO()
            with zipfile.ZipFile(buf, "w") as zf:
                zf.writestr(
                    "word/document.xml",
                    '<w:document xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main">'
                    "<w:body><w:p><w:r><w:t>DOCX接口测试文本</w:t></w:r></w:p></w:body></w:document>",
                )
            buf.seek(0)
            ext_resp = client.post(
                "/api/kb/extract_file",
                data={"file": (buf, "upload_test.docx")},
                content_type="multipart/form-data",
            )
            self.assertEqual(ext_resp.status_code, 200)
            ext_json = ext_resp.get_json()
            self.assertTrue(ext_json["success"])
            self.assertIn("DOCX接口测试文本", ext_json["text"])

    def test_floorplan_svg_restored_with_slam_toggle(self) -> None:
        svg_path = ROOT / "services/web_console/frontend/src/components/FloorPlanMap18F.tsx"
        self.assertTrue(svg_path.is_file())
        tc_txt = (ROOT / "services/web_console/frontend/src/views/TaskControlView.tsx").read_text(encoding="utf-8")
        self.assertIn("FloorPlanMap18F", tc_txt)
        self.assertIn("OccupancyGrid2DCanvas", tc_txt)
        self.assertIn("map-view-toggle-svg", tc_txt)
        self.assertIn("map-view-toggle-slam", tc_txt)


if __name__ == "__main__":
    unittest.main()
