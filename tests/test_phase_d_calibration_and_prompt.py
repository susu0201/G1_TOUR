from __future__ import annotations

import importlib.util
import math
import os
from pathlib import Path
from types import SimpleNamespace
import shutil
import tempfile
import threading
import unittest
from unittest.mock import patch

from agibot_x2_hal.base_hal import NavStatus, Pose2D
from agibot_x2_hal.hal_motion_mixin import AimDKMotionMixin
from agibot_x2_hal.mock_hal import MockX2HAL
from brain_server import prompt_config
from brain_server.adapters.prompt_builder import build_llm_messages, get_readonly_prompt_protocol
from brain_server.schemas import BrainRequest
from tour_guide_fsm.behavior_tree import TourGuideStateMachine
from tour_guide_fsm.scene_graph import FloorSceneGraph, validate_device_calibration
from web_console.state_bridge import TourConsoleBridge

FIXTURE = Path(__file__).parent / "fixtures" / "sample_scene_graph.yaml"


class TestPhaseDPrompt(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.override = Path(tmp.name) / "prompt.local.yaml"
        env = patch.dict(os.environ, {"AGIBOT_SYSTEM_PROMPT_OVERRIDE": str(self.override)})
        env.start()
        self.addCleanup(env.stop)

    @staticmethod
    def prompt():
        return build_llm_messages(request=BrainRequest(query_text="测试"), frames=[], rag_hits=[],
                                  scene_ctx="内部地图", include_text_tool_protocol=True)[0]["content"]

    def test_default_hot_override_reset_and_protocol_protection(self):
        original = prompt_config.get_prompt_config()
        self.assertEqual(original["source"], "default")
        self.assertIn("智元灵犀 X2 Ultra", self.prompt())
        sections = {**original["sections"], "persona": "实时标记：{scene_scope}，字面 {任意括号}"}
        prompt_config.save_prompt_config(sections)
        self.assertEqual(prompt_config.get_prompt_config()["source"], "override")
        self.assertIn("实时标记：导览场景，字面 {任意括号}", self.prompt())
        self.assertIn("【受控工具调用协议】", self.prompt())
        self.assertIn("【受控工具调用协议】", get_readonly_prompt_protocol())
        with self.assertRaises(ValueError):
            prompt_config.save_prompt_config({**sections, "tool_protocol": "changed"})
        self.assertEqual(prompt_config.get_prompt_config()["sections"], sections)
        self.assertEqual(prompt_config.reset_prompt_config(), original)
        self.assertNotIn("实时标记", self.prompt())

    def test_invalid_override_and_default_file_are_safe(self):
        self.override.write_text("persona: ['wrong']\ntool_protocol: drop", encoding="utf-8")
        self.assertEqual(prompt_config.get_prompt_config()["source"], "invalid_override")
        self.assertIn("【受控工具调用协议】", self.prompt())
        with patch.dict(os.environ, {"AGIBOT_SYSTEM_PROMPT_OVERRIDE": str(prompt_config._DEFAULT_FILE)}):
            with self.assertRaises(ValueError):
                prompt_config.reset_prompt_config()
            with self.assertRaises(ValueError):
                prompt_config.save_prompt_config(prompt_config.get_prompt_config()["sections"])

    @unittest.skipUnless(importlib.util.find_spec("flask"), "Flask required")
    def test_console_forwards_only_editable_sections(self):
        from web_console.flask_app import flask_app

        with flask_app.test_client() as client:
            with patch("web_console.flask_app.http_get_raw", return_value=(200, {"source": "default"})):
                self.assertEqual(client.get("/api/prompt/config").json["source"], "default")
            with patch("web_console.flask_app.http_post_json", return_value={"source": "override"}) as upstream:
                self.assertEqual(client.post("/api/prompt/config", json={"sections": {}, "tool_protocol": "remove"}).status_code, 400)
                upstream.assert_not_called()
                self.assertEqual(client.post("/api/prompt/config", json={"sections": {}}).status_code, 200)
                self.assertTrue(upstream.call_args.args[0].endswith("/v1/prompt/config"))
                self.assertEqual(client.post("/api/prompt/reset").status_code, 200)
                self.assertTrue(upstream.call_args.args[0].endswith("/v1/prompt/reset"))


class TestPhaseDCalibration(unittest.TestCase):
    def test_reject_invalid_or_overlapping_calibration(self):
        for bounds in ([1, 2, 0, 3], [0, 0, math.nan, 1], [0, 0, 0.01, 1], [0, 0, 1, "2"]):
            with self.subTest(bounds=bounds), self.assertRaises(ValueError):
                validate_device_calibration({"footprint_bounds": bounds}, Pose2D(3, 3, 0))
        for pose in (Pose2D(.5, .5, 0), Pose2D(1.4, .5, 0), Pose2D(4, 4, math.nan)):
            with self.subTest(pose=pose), self.assertRaises(ValueError):
                validate_device_calibration({"footprint_bounds": [0, 0, 1, 1]}, pose)
        with self.assertRaises(ValueError):
            validate_device_calibration({"footprint_bounds": [0, 0, 1, 1], "arrival_tolerance_m": .9}, Pose2D(4, 4, 0))

    def test_scene_roundtrip_and_navigation_uses_stance_not_footprint_center(self):
        with tempfile.TemporaryDirectory() as td:
            path = Path(td) / "config" / "floor_scene_graph.yaml"
            path.parent.mkdir()
            shutil.copyfile(FIXTURE, path)
            bridge = TourConsoleBridge(scene_graph_path=path, bridge_mode="standalone")
            try:
                bridge.upsert_scene_poi({"poi_id": "two_step", "name": "工作台", "room_id": "1803",
                                         "pose": {"x": 3, "y": 2, "yaw": 1.5}, "footprint_bounds": [4, 1, 5, 2]})
                graph = FloorSceneGraph.from_yaml(bridge.scene_graph_path)
                device = graph.devices["two_step"]
                self.assertEqual(device.pose, Pose2D(3, 2, 1.5))
                self.assertEqual(device.footprint_bounds, [4, 1, 5, 2])
                self.assertEqual(device.arrival_tolerance_m, .45)
                found = next(d for d in bridge.get_slam_monitor_snapshot()["scene_overlay"]["devices"] if d["poi_id"] == "two_step")
                self.assertEqual(found["arrival_tolerance_m"], .45)
                hal = MockX2HAL(initial_pose=Pose2D(2.6, 2, 0))
                fsm = TourGuideStateMachine(hal=hal, scene_graph=graph)
                with patch.object(hal, "navigate_to_pose", wraps=hal.navigate_to_pose) as nav:
                    self.assertTrue(fsm.navigate_to_room("1803", "two_step")["success"])
                    self.assertEqual(nav.call_args.args[0], device.pose)
                    self.assertEqual(nav.call_args.kwargs["arrival_tolerance_m"], .45)
                    self.assertTrue(nav.call_args.kwargs["require_planner"])
                hal.inject_crowd_blocked(True)
                self.assertEqual(hal.step_navigation().state, "BLOCKED_CROWD")
                hal.inject_crowd_blocked(False)
                state = hal.step_navigation()
                self.assertEqual(state.state, "ARRIVED")
                self.assertEqual(state.current_pose, Pose2D(2.6, 2, 1.5))
            finally:
                bridge.shutdown()

    def test_real_hal_rejects_calibrated_goal_without_live_planner(self):
        fake = SimpleNamespace(_estop=False, max_speed_mps=.5, _last_pnc_ts=0, prefer_official_nav=True,
                               _aimdk_bound=True, _pubs={}, _lock=threading.RLock(), _nav_status=NavStatus())
        self.assertFalse(AimDKMotionMixin.navigate_to_pose(fake, Pose2D(3, 2, 0),
                                                           arrival_tolerance_m=.45, require_planner=True))
        self.assertIn("不执行直线跟随", fake._nav_status.reason)

    def test_free_polygon_device_footprint_roundtrip_and_concave_stance(self):
        l_poly = [[0.0, 0.0], [3.0, 0.0], [3.0, 1.0], [1.0, 1.0], [1.0, 3.0], [0.0, 3.0]]
        # Concave bay (2.2, 2.2) is 1.2m from the L-shaped edges (> 0.45m), though inside the 0..3 AABB
        bounds, tol = validate_device_calibration({"footprint_polygon": l_poly}, Pose2D(2.2, 2.2, 0.5))
        self.assertEqual(bounds, [0.0, 0.0, 3.0, 3.0])
        self.assertEqual(tol, 0.45)
        for bad_pose in (Pose2D(0.5, 0.5, 0.0), Pose2D(1.2, 2.0, 0.0)):
            with self.subTest(bad_pose=bad_pose), self.assertRaises(ValueError):
                validate_device_calibration({"footprint_polygon": l_poly}, bad_pose)
        with tempfile.TemporaryDirectory() as td:
            path = Path(td) / "config" / "floor_scene_graph.yaml"
            path.parent.mkdir()
            shutil.copyfile(FIXTURE, path)
            bridge = TourConsoleBridge(scene_graph_path=path, bridge_mode="standalone")
            try:
                bridge.upsert_scene_poi({
                    "poi_id": "l_bench",
                    "name": "转角实验台",
                    "room_id": "1803",
                    "pose": {"x": 2.2, "y": 2.2, "yaw": 0.5},
                    "footprint_polygon": l_poly,
                })
                graph = FloorSceneGraph.from_yaml(bridge.scene_graph_path)
                dev = graph.devices["l_bench"]
                self.assertEqual(dev.footprint_polygon, l_poly)
                self.assertEqual(dev.footprint_bounds, [0.0, 0.0, 3.0, 3.0])
                ov = next(d for d in bridge.get_slam_monitor_snapshot()["scene_overlay"]["devices"] if d["poi_id"] == "l_bench")
                self.assertEqual(ov["footprint_polygon"], l_poly)
            finally:
                bridge.shutdown()
