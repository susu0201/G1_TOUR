"""Unit tests for Phase 2 (time/weather/web_search + lab isolation), Phase 3 (4-guard motion), and Phase 4 polish."""

from __future__ import annotations

import asyncio
from datetime import datetime
import importlib.util
import json
import math
import os
import sys
import tempfile
import time
from types import SimpleNamespace
import unittest
from unittest import mock
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
for p in (
    ROOT / "ros2_ws/src/agibot_x2_hal",
    ROOT / "ros2_ws/src/tour_guide_fsm",
    ROOT / "services/brain_server",
    ROOT / "services/web_console",
):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from agibot_x2_hal.aimdk_x2_hal import AimDKX2HAL, compute_front_obstacle_from_xyz, transform_chest_lidar_to_base
from agibot_x2_hal.mock_hal import MockX2HAL
from brain_server.adapters.local_omni import LocalOmniAdapter, _build_openai_tools, _infer_tool_calls
from brain_server.rag_engine import GroundedRAGEngine
from brain_server.schemas import BrainRequest, TOUR_FUNCTION_TOOLS, ToolCall
from brain_server.vision_detector import VisionDetectorRuntime, expand_object_prompts
from brain_server.web_tools import (
    fetch_weather,
    format_local_time_context,
    get_web_search_config,
    is_lab_restricted_query,
    search_web_snippets,
    update_web_search_config,
)
from tour_guide_fsm.behavior_tree import TourGuideStateMachine
from tour_guide_fsm.scene_graph import FloorSceneGraph
from web_console.state_bridge import TourConsoleBridge


class _DummyFuture:
    def __init__(self, result_obj):
        self._res = result_obj

    def done(self) -> bool:
        return True

    def result(self):
        return self._res

    def add_done_callback(self, fn):
        fn(self)


class TestWebToolsAndMotion(unittest.TestCase):
    def setUp(self) -> None:
        self._orig_cfg = get_web_search_config()
        update_web_search_config(enabled=True, default_city="珠海")

    def tearDown(self) -> None:
        update_web_search_config(
            enabled=self._orig_cfg["enabled"],
            default_city=self._orig_cfg["default_city"],
        )

    def test_time_injection_and_web_config_tool_filtering(self) -> None:
        dt = datetime(2026, 12, 3, 14, 25)
        t_str = format_local_time_context(now=dt)
        self.assertIn("2026年12月03日", t_str)
        self.assertIn("星期四", t_str)
        self.assertIn("14:25", t_str)

        rag = GroundedRAGEngine()
        adapter = LocalOmniAdapter(config={"active_profile": "modular_bonsai_27b_nothink", "profiles": {}}, rag_engine=rag)
        msgs = adapter._build_messages(BrainRequest(query_text="现在几点了"), frames=[], rag_hits=[], scene_ctx="")
        self.assertIn("【当前本地时间】", msgs[0]["content"])
        self.assertIn("珠海", msgs[0]["content"])

        tools_on = _build_openai_tools(enable_web_search=True)
        names_on = {t["function"]["name"] for t in tools_on}
        self.assertIn("get_weather", names_on)
        self.assertIn("web_search", names_on)
        self.assertIn("turn_body", names_on)
        self.assertIn("move_relative", names_on)
        self.assertIn("approach_object", names_on)
        self.assertIn("stop_motion", names_on)

        # Numeric schema check for turn_body / move_relative
        by_name = {t["function"]["name"]: t["function"] for t in tools_on}
        self.assertEqual(by_name["turn_body"]["parameters"]["properties"]["angle_deg"]["type"], "number")
        self.assertEqual(by_name["move_relative"]["parameters"]["properties"]["dx_m"]["type"], "number")

        tools_off = _build_openai_tools(enable_web_search=False)
        names_off = {t["function"]["name"] for t in tools_off}
        self.assertNotIn("get_weather", names_off)
        self.assertNotIn("web_search", names_off)
        self.assertIn("navigate_to_room", names_off)

    def test_lab_isolation_guard_and_disabled_offline_degradation(self) -> None:
        sg = FloorSceneGraph.from_yaml()
        for restricted in (
            "1803 视触觉灵巧手参数是多少",
            "1806 实验室核聚变实验功率多少瓦",
            "18楼有哪些设备",
            "本实验室地下三层有什么",
            "poi_1803_dexterous_hand 功率",
        ):
            blocked, reason = is_lab_restricted_query(restricted, scene_graph=sg)
            self.assertTrue(blocked, f"Expected blocked for {restricted!r}, reason={reason}")

        for allowed in (
            "珠海今天天气怎么样",
            "最近具身智能有什么最新进展",
            "2026年诺贝尔物理学奖是谁",
        ):
            blocked, _ = is_lab_restricted_query(allowed, scene_graph=sg)
            self.assertFalse(blocked, f"Expected allowed for {allowed!r}")

        # Blocked query NEVER performs outbound HTTP
        with mock.patch("brain_server.web_tools._http_get_text") as net_mock:
            res_blocked = asyncio.run(search_web_snippets("1806 实验室的激光雷达功率是多少瓦", scene_graph=sg))
            self.assertFalse(res_blocked["ok"])
            self.assertTrue(res_blocked["blocked"])
            self.assertIn("未收录", res_blocked["summary_cn"])
            net_mock.assert_not_called()

        # Disabled toggle blocks both fetch_weather and search_web_snippets with zero HTTP
        update_web_search_config(enabled=False)
        with mock.patch("brain_server.web_tools._http_get_text") as net_mock:
            w_off = asyncio.run(fetch_weather())
            s_off = asyncio.run(search_web_snippets("具身智能最新进展"))
            self.assertFalse(w_off["ok"])
            self.assertTrue(w_off["disabled"])
            self.assertIn("已关闭联网", w_off["summary_cn"])
            self.assertFalse(s_off["ok"])
            self.assertTrue(s_off["disabled"])
            net_mock.assert_not_called()

        # Timeout / network exception degrades quickly & cleanly
        update_web_search_config(enabled=True, default_city="珠海")
        with mock.patch("brain_server.web_tools._http_get_text", side_effect=TimeoutError("timed out")):
            w_err = asyncio.run(fetch_weather())
            s_err = asyncio.run(search_web_snippets("今天新闻"))
            self.assertFalse(w_err["ok"])
            self.assertTrue(w_err["degraded"])
            self.assertIn("珠海", w_err["summary_cn"])
            self.assertFalse(s_err["ok"])
            self.assertTrue(s_err["degraded"])

    def test_cma_weather_zhuhai_and_bing_rss_parsing(self) -> None:
        cma_json = json.dumps(
            {
                "msg": "success",
                "code": 0,
                "data": {
                    "location": {"id": "59488", "name": "珠海", "path": "中国, 广东, 珠海"},
                    "now": {"temperature": 27.9, "feelst": 28.4, "humidity": 65.0, "windDirection": "东南风", "windScale": "微风", "lastUpdate": "2026/12/03 14:20"},
                    "daily": [{"dayText": "晴", "nightText": "多云", "high": 28.0, "low": 20.0}],
                },
            }
        )
        with mock.patch("brain_server.web_tools._http_get_text", return_value=cma_json) as net_mock:
            res = asyncio.run(fetch_weather(""))  # empty -> default 珠海 (59488)
        self.assertTrue(res["ok"])
        self.assertEqual(res["source"], "cma")
        self.assertEqual(res["city"], "珠海")
        self.assertEqual(res["temperature_c"], 27.9)
        self.assertIn("27.9", res["summary_cn"])
        self.assertIn("59488", net_mock.call_args.args[0])

        html_doc = """<html><body><ol id="b_results">
          <li class="b_algo"><h2><a href="https://example.com/1">具身智能HTML1</a></h2><p>2026年具身智能最新研究进展。</p></li>
          <li class="b_algo"><h2><a href="https://example.com/2">具身智能HTML2</a></h2><p>灵巧手视触觉策略突破。</p></li>
          <li class="b_algo"><h2><a href="https://example.com/3">具身智能HTML3</a></h2><p>大模型控制协同强化学习。</p></li>
          <li class="b_algo"><h2><a href="https://example.com/4">具身智能HTML4</a></h2><p>应被截断的第4条。</p></li>
        </ol></body></html>"""
        with mock.patch("brain_server.web_tools._http_get_text", return_value=html_doc):
            h_res = asyncio.run(search_web_snippets("具身智能 最新进展", max_results=3))
        self.assertTrue(h_res["ok"])
        self.assertEqual(h_res["source"], "bing_html")
        self.assertEqual(len(h_res["results"]), 3)
        self.assertNotIn("第4条", h_res["context_text"])

        rss_xml = """<?xml version="1.0" encoding="utf-8" ?>
        <rss version="2.0"><channel>
          <item><title>具身智能新进展1</title><link>https://example.com/1</link><description>人形机器人&amp;多模态融合。</description></item>
          <item><title>具身智能新进展2</title><link>https://example.com/2</link><description>灵巧手触觉传感突破。</description></item>
          <item><title>具身智能新进展3</title><link>https://example.com/3</link><description>端到端VLA策略提升。</description></item>
          <item><title>具身智能新进展4</title><link>https://example.com/4</link><description>应被截断的第4条。</description></item>
        </channel></rss>"""
        with mock.patch("brain_server.web_tools._http_get_text", side_effect=["<html></html>", rss_xml]):
            s_res = asyncio.run(search_web_snippets("具身智能 最新进展", max_results=3))
        self.assertTrue(s_res["ok"])
        self.assertEqual(s_res["source"], "bing_rss")
        self.assertEqual(len(s_res["results"]), 3)
        self.assertIn("3.", s_res["context_text"])
        self.assertNotIn("第4条", s_res["context_text"])

    def test_local_omni_two_turn_synthesis_and_lab_isolation(self) -> None:
        rag = GroundedRAGEngine()
        adapter = LocalOmniAdapter(
            config={
                "active_profile": "modular_bonsai_27b_nothink",
                "profiles": {
                    "modular_bonsai_27b_nothink": {
                        "runtime": "llama_cpp_openai",
                        "endpoint_url": "http://127.0.0.1:8110/v1",
                        "thinking_mode": "nothink",
                    }
                },
            },
            rag_engine=rag,
        )

        # Case A: Weather tool call -> Turn 2 synthesis with alternating roles
        call_msgs: list[list[dict]] = []

        async def _fake_stream_weather(endpoint, prof, messages, include_tools=True, on_text_delta=None):
            call_msgs.append(messages)
            if include_tools:
                return {
                    "content": "",
                    "reasoning": "",
                    "tool_calls": [ToolCall(name="get_weather", arguments={"city": "珠海"})],
                    "first_any_ms": 20.0,
                    "ttft_answer_ms": 25.0,
                    "total_ms": 30.0,
                }
            return {
                "content": "珠海现在天气晴，气温大约 27.9 摄氏度，微风很舒适。",
                "reasoning": "",
                "tool_calls": [],
                "first_any_ms": 15.0,
                "ttft_answer_ms": 15.0,
                "total_ms": 40.0,
            }

        with (
            mock.patch.object(adapter, "_probe_endpoint", return_value=True),
            mock.patch.object(adapter, "_call_openai_stream", side_effect=_fake_stream_weather),
            mock.patch(
                "brain_server.adapters.local_omni.fetch_weather",
                return_value={"ok": True, "city": "珠海", "summary_cn": "珠海当前天气晴，实时气温 27.9 摄氏度。"},
            ),
        ):
            resp = asyncio.run(adapter.interact(BrainRequest(query_text="今天珠海天气怎么样？")))
        self.assertTrue(resp.grounded)
        self.assertIn("27.9", resp.reply_text)
        self.assertTrue(resp.metadata["weather_result"]["ok"])
        # Verify Turn 2 strictly alternates system -> user -> assistant -> user (Jinja compatible)
        self.assertEqual([m["role"] for m in call_msgs[1]], ["system", "user", "assistant", "user"])

        # Case B: Model tries web_search on lab 1806 question -> blocked & grounded=False
        async def _fake_stream_blocked(endpoint, prof, messages, include_tools=True, on_text_delta=None):
            return {
                "content": "",
                "reasoning": "",
                "tool_calls": [ToolCall(name="web_search", arguments={"query": "1806 实验室核反应堆功率"})],
                "first_any_ms": 20.0,
                "ttft_answer_ms": 25.0,
                "total_ms": 30.0,
            }

        with (
            mock.patch.object(adapter, "_probe_endpoint", return_value=True),
            mock.patch.object(adapter, "_call_openai_stream", side_effect=_fake_stream_blocked),
        ):
            resp_blk = asyncio.run(adapter.interact(BrainRequest(query_text="1806 实验室核反应堆功率是多少？")))
        self.assertFalse(resp_blk.grounded)
        self.assertIn("未收录", resp_blk.reply_text)
        self.assertTrue(resp_blk.metadata["web_search_result"]["blocked"])
        self.assertEqual(resp_blk.tool_calls, [])

    def test_aimdk_motion_4layer_safety_guards_and_input_source_lifecycle(self) -> None:
        # 1) Chest E1R URDF Rx(-pi/2) extrinsic + Front LiDAR corridor distance computation
        x_b, y_b, z_b = transform_chest_lidar_to_base([(2.0, 0.98, 0.5)])[0]
        self.assertAlmostEqual(x_b, 2.102633, places=3)
        self.assertAlmostEqual(y_b, 0.5, places=3)
        self.assertAlmostEqual(z_b, 0.0, places=3)

        stray_pts = [(0.3, 0.0, 0.5)] * 4  # < 8 points ignored
        self.assertIsNone(compute_front_obstacle_from_xyz(stray_pts))
        obstacle_pts = [(0.38, 0.05 * ((i % 3) - 1), 0.6) for i in range(20)]
        self.assertAlmostEqual(compute_front_obstacle_from_xyz(obstacle_pts) or 0.0, 0.38, places=2)

        # 2) Boot default enable_locomotion=False rejects motion
        hal = AimDKX2HAL(enable_locomotion=False, enable_gestures=True)
        res_locked = hal.turn_body(30.0)
        self.assertFalse(res_locked["success"])
        self.assertEqual(res_locked["reason"], "locomotion_locked_safe_mode")

        # 3) Unlock locomotion, verify MC state whitelist & hardware guards
        hal.set_locomotion_enabled(True)
        for bad_desc, bad_val in [
            ("UNKNOWN", 0),
            ("PASSIVE_DEFAULT", 1),
            ("SOFT_EMERGENCY_STOP", 2),
            ("DAMPING_DEFAULT", 3),
            ("ZERO_TORQUE_DEFAULT", 4),
            ("SIT_DOWN_DEFAULT", 2000),
            ("CROUCH_DOWN_DEFAULT", 2002),
            ("LIE_DOWN_DEFAULT", 2004),
            ("VR_REMOTE_CONTROLLER", 400),
        ]:
            hal._mc_action_desc = bad_desc
            hal._mc_action_value = bad_val
            ok, _reason = hal.check_motion_safety()
            self.assertFalse(ok, f"Expected {bad_desc} to block motion")

        hal._mc_action_desc = "STAND_DEFAULT"
        hal._mc_action_value = 200
        hal._alert_count = 1
        self.assertFalse(hal.check_motion_safety()[0])
        hal._alert_count = 0

        hal._mc_fsm_state = 4  # Live X2 Ultra STAND_DEFAULT reports fsm_state=4; must allow motion
        self.assertTrue(hal.check_motion_safety()[0])
        hal._mc_fsm_state = 6  # McFsmState.TEST is normal boot state and must allow motion
        self.assertTrue(hal.check_motion_safety()[0])
        hal._mc_fsm_state = 2

        # Idle 'rc' input_source after standing up is allowed until exclusive override OR live velocity pulse
        hal._mc_input_source = "rc"
        self.assertTrue(hal.check_motion_safety()[0])

        hal._mc_input_source = "vr"
        self.assertFalse(hal.check_motion_safety()[0])
        hal._mc_input_source = "rc"

        hal._on_external_velocity(SimpleNamespace(source="rc", forward_velocity=0.25, lateral_velocity=0.0, angular_velocity=0.0))
        ok_override, reason_override = hal.check_motion_safety()
        self.assertFalse(ok_override)
        self.assertEqual(reason_override, "active_manual_override(rc)")
        hal._last_external_vel_mono = -1e9
        hal._mc_input_source = "interaction"

        # Obstacle < 0.45m blocks forward move_relative(dx > 0), allows backward dx < 0 and turn_body
        from agibot_x2_hal.lidar_safety import SafetyObservation
        hal._record_sensor(SafetyObservation('lidar', error='', distance=0.36), None, time.monotonic())
        res_obs = hal.move_relative(0.5, 0.0)
        self.assertFalse(res_obs["success"])
        self.assertIn("forward_obstacle", res_obs["reason"])
        self.assertTrue(hal.check_motion_safety(require_forward_clear=False)[0])

        # Clear obstacle and test STAND_DEFAULT:0 safety + ENABLE-first SetMcInputSource(interaction, 50, 1000) lifecycle
        hal._mc_action_desc = "STAND_DEFAULT"
        hal._mc_action_value = 0
        self.assertTrue(hal.check_motion_safety()[0])

        hal._record_sensor(SafetyObservation('lidar', error=''), None, time.monotonic())
        hal._aimdk_bound = True
        actions_log: list[int] = []
        input_srcs: list[tuple[str, int, int]] = []
        vel_cmds: list[tuple[float, float, float]] = []

        class _VelPub:
            def publish(self, msg):
                vel_cmds.append((float(msg.forward_velocity), float(msg.lateral_velocity), float(msg.angular_velocity)))

        hal._pubs["velocity"] = _VelPub()
        hal._msg_types["McLocomotionVelocity"] = lambda: SimpleNamespace(
            header=None, source="", forward_velocity=0.0, lateral_velocity=0.0, angular_velocity=0.0
        )
        hal._msg_types["MessageHeader"] = lambda **kw: SimpleNamespace(**kw)
        hal._msg_types["RequestHeader"] = lambda **kw: SimpleNamespace(**kw)
        hal._msg_types["CommonRequest"] = lambda **kw: SimpleNamespace(**kw)
        hal._msg_types["McInputAction"] = lambda value=0: SimpleNamespace(value=value)
        hal._msg_types["McInputSource"] = lambda **kw: SimpleNamespace(**kw)
        hal._srv_types["SetMcInputSource"] = SimpleNamespace(Request=lambda **kw: SimpleNamespace(**kw))

        class _InputSrcClient:
            def __init__(self, fail_first_enable: bool = False):
                self._fail_first_enable = fail_first_enable
                self._failed_once = False

            def wait_for_service(self, timeout_sec: float = 1.0) -> bool:
                return True

            def call_async(self, req):
                act = int(req.action.value)
                actions_log.append(act)
                input_srcs.append((str(req.input_source.name), int(req.input_source.priority), int(req.input_source.timeout)))
                if self._fail_first_enable and act == 2001 and not self._failed_once:
                    self._failed_once = True
                    return _DummyFuture(
                        SimpleNamespace(response=SimpleNamespace(header=SimpleNamespace(code=1), state=SimpleNamespace(value=2), message="not registered"))
                    )
                return _DummyFuture(
                    SimpleNamespace(response=SimpleNamespace(header=SimpleNamespace(code=0), state=SimpleNamespace(value=1), message="ok"))
                )

        hal._srvs["set_mc_input_source"] = _InputSrcClient(fail_first_enable=False)

        with mock.patch("agibot_x2_hal.aimdk_x2_hal.time.sleep", return_value=None):
            step_n = {"i": 0}
            orig_check = hal.check_motion_safety

            def _advance_odom(*args, **kwargs):
                step_n["i"] += 1
                if step_n["i"] >= 3:
                    hal._current_pose.x = 0.5
                    hal._last_odom_ts = time.time()
                return orig_check(*args, **kwargs)

            hal._last_odom_ts = time.time()
            with mock.patch.object(hal, "check_motion_safety", side_effect=_advance_odom):
                m_res = hal.move_relative(0.5, 0.0, blocking=True)

        self.assertTrue(m_res["success"])
        self.assertEqual(actions_log, [2001, 2002])
        self.assertTrue(all(src == ("interaction", 50, 1000) for src in input_srcs))
        self.assertGreaterEqual(len(vel_cmds), 4)
        self.assertEqual(vel_cmds[-3:], [(0.0, 0.0, 0.0)] * 3)

        # Fallback path: if initial ENABLE(2001) fails, falls back to ADD(1001) -> ENABLE(2001) -> DISABLE(2002)
        actions_log.clear()
        hal._current_pose.x = 0.0
        hal._srvs["set_mc_input_source"] = _InputSrcClient(fail_first_enable=True)
        with mock.patch("agibot_x2_hal.aimdk_x2_hal.time.sleep", return_value=None):
            step_fb = {"i": 0}
            orig_check_fb = hal.check_motion_safety

            def _advance_odom_fb(*args, **kwargs):
                step_fb["i"] += 1
                if step_fb["i"] >= 3:
                    hal._current_pose.x = 0.4
                    hal._last_odom_ts = time.time()
                return orig_check_fb(*args, **kwargs)

            hal._last_odom_ts = time.time()
            with mock.patch.object(hal, "check_motion_safety", side_effect=_advance_odom_fb):
                m_fb = hal.move_relative(0.4, 0.0, blocking=True)

        self.assertTrue(m_fb["success"])
        self.assertEqual(actions_log, [2001, 1001, 2001, 2002])

    def test_fsm_approach_object_and_obstacle_brake_mock_hal(self) -> None:
        sg = FloorSceneGraph.from_yaml()
        hal = MockX2HAL()
        fsm = TourGuideStateMachine(hal=hal, scene_graph=sg)

        # 3D valid: bearing=+30 deg, dist=1.8m, stop=0.3m (clamped to >=0.70m) -> dx=1.0m max
        fsm.locate_object_fn = lambda _q: {
            "found": True,
            "depth_valid": True,
            "canonical_label": "灭火器",
            "distance_m": 1.8,
            "bearing_deg": 30.0,
        }
        res_3d = fsm.handle_tool_call("approach_object", {"object_name": "灭火器", "stop_distance_m": 0.3})
        self.assertTrue(res_3d["success"])
        self.assertAlmostEqual(res_3d["bearing_deg"], 30.0, places=1)
        self.assertAlmostEqual(res_3d["dx_m"], 1.0, places=2)
        self.assertGreater(hal._pose.x, 0.7)
        self.assertGreater(hal._pose.y, 0.3)

        # 2D only: MUST turn toward bearing, MUST NOT move forward
        pose_before = (hal._pose.x, hal._pose.y)
        fsm.locate_object_fn = lambda _q: {
            "found": True,
            "depth_valid": False,
            "canonical_label": "白色小方块",
            "distance_m": None,
            "bearing_deg": -20.0,
        }
        res_2d = fsm.handle_tool_call("approach_object", {"object_name": "白色小方块"})
        self.assertTrue(res_2d["success"])
        self.assertEqual(res_2d["dx_m"], 0.0)
        self.assertEqual((hal._pose.x, hal._pose.y), pose_before)

        # Forward obstacle < 0.45m rejects move_relative
        hal.inject_front_obstacle(0.35)
        res_blk = fsm.handle_tool_call("move_relative", {"dx_m": 0.4})
        self.assertFalse(res_blk["success"])
        self.assertEqual(res_blk["reason"], "forward_obstacle_detected")

    def test_yoloe_compositional_cn_en_prompts(self) -> None:
        prompts_cube, map_cube = expand_object_prompts("白色小方块")
        self.assertIn("white small cube", prompts_cube)
        self.assertIn("white cube", prompts_cube)
        self.assertEqual(map_cube["white cube"], "白色小方块")

        prompts_en, map_en = expand_object_prompts("银色方形物体", prompt_en="silver square box")
        self.assertIn("silver square box", prompts_en)
        self.assertIn("silver square object", prompts_en)
        self.assertEqual(map_en["silver square box"], "银色方形物体")

    @unittest.skipUnless(
        bool(importlib.util.find_spec("fastapi")) and bool(importlib.util.find_spec("httpx")),
        "FastAPI/httpx installed inside containers",
    )
    def test_routes_web_search_config_telemetry_locator_and_low_conf_retry(self) -> None:
        from fastapi.testclient import TestClient  # type: ignore
        import brain_server.app as brain_app  # type: ignore
        import brain_server.vision_detector as det_mod  # type: ignore

        client_brain = TestClient(brain_app.app)
        h = client_brain.get("/health").json()
        self.assertIn("web_search_enabled", h)
        self.assertEqual(h["default_weather_city"], "珠海")
        self.assertIn("vision_detector", h)

        r_off = client_brain.post("/v1/web_search/config", json={"enabled": False, "default_city": "珠海"})
        self.assertEqual(r_off.status_code, 200)
        self.assertFalse(r_off.json()["enabled"])
        r_on = client_brain.post("/v1/web_search/config", json={"enabled": True})
        self.assertTrue(r_on.json()["enabled"])

        # Auto-derive locator_url from non-loopback client host on real robot telemetry
        brain_app._latest_robot_telemetry = {}
        with client_brain:
            # Direct call verifying client host derivation via FastAPI TestClient mock header / host check
            t_res = client_brain.post(
                "/v1/telemetry",
                json={"backend": "aimdk_x2_hal", "is_real_robot": True, "locator_url": "http://192.168.1.200:8095"},
            )
            self.assertEqual(t_res.status_code, 200)
        self.assertEqual(brain_app._latest_robot_telemetry.get("locator_url"), "http://192.168.1.200:8095")

        # Low-confidence retry in vision_detector (/v1/detect)
        if det_mod.app is not None:
            client_det = TestClient(det_mod.app)
            fake_runtime = mock.MagicMock(spec=VisionDetectorRuntime)
            fake_runtime.ready = True
            fake_runtime.device = "cuda:0"

            def _detect_side_effect(img, prompts, **kwargs):
                conf = float(kwargs.get("conf_thresh", 0.25))
                if conf > 0.2:
                    return {
                        "ok": True,
                        "image_width": 1280,
                        "image_height": 720,
                        "prompts": prompts,
                        "detections": [],
                        "infer_ms": 6.0,
                        "device": "cuda:0",
                    }
                return {
                    "ok": True,
                    "image_width": 1280,
                    "image_height": 720,
                    "prompts": prompts,
                    "detections": [
                        {
                            "label": "white cube",
                            "canonical_label": "白色小方块",
                            "conf": 0.19,
                            "bbox_xyxy": [600.0, 300.0, 680.0, 380.0],
                            "centroid_uv": [640.0, 340.0],
                            "polygon_uv": [],
                        }
                    ],
                    "infer_ms": 5.5,
                    "device": "cuda:0",
                }

            fake_runtime.detect_bgr.side_effect = _detect_side_effect
            with (
                mock.patch.object(det_mod, "runtime", fake_runtime),
                mock.patch.object(det_mod, "decode_image_b64", return_value="FAKE_IMG"),
            ):
                r_det = client_det.post("/v1/detect", json={"image_b64": "ZmFrZQ==", "query": "白色小方块"})
            self.assertEqual(r_det.status_code, 200)
            body = r_det.json()
            self.assertTrue(body.get("retried_low_conf"))
            self.assertTrue(body["detections"][0].get("low_confidence"))
            self.assertEqual(fake_runtime.detect_bgr.call_count, 2)

        # Web Console state_bridge command & web_search config proxy
        bridge = TourConsoleBridge()
        with mock.patch("web_console.state_bridge._http_post_json", return_value={"enabled": False, "default_city": "珠海"}):
            ws_upd = bridge.update_web_search_config(enabled=False)
            self.assertFalse(ws_upd["enabled"])
        cmd_loc = bridge.execute_command("set_locomotion_enabled", enabled=False)
        self.assertFalse(cmd_loc["result"]["enable_locomotion"])

    def test_set_expression_tool_end_to_end(self) -> None:
        tool_names = [t["name"] for t in TOUR_FUNCTION_TOOLS]
        self.assertIn("set_expression", tool_names)
        openai_tools = _build_openai_tools()
        expr_tool = next(t for t in openai_tools if t["function"]["name"] == "set_expression")
        self.assertIn("thinking", expr_tool["function"]["parameters"]["properties"]["expression_id"]["enum"])

        self.assertEqual(_infer_tool_calls("换个表情")[0].name, "set_expression")
        self.assertEqual(_infer_tool_calls("来个思考表情")[0].arguments["expression_id"], "thinking")
        self.assertEqual(_infer_tool_calls("恢复默认表情")[0].arguments["expression_id"], "blink")

        sg = FloorSceneGraph.from_yaml()
        hal = MockX2HAL()
        fsm = TourGuideStateMachine(hal=hal, scene_graph=sg)
        res_fsm = fsm.handle_tool_call("set_expression", {"expression_id": "thinking"})
        self.assertTrue(res_fsm["success"])
        self.assertEqual(hal.expression_history[-1], "thinking")

        bridge = TourConsoleBridge()
        res_cmd = bridge.execute_command("set_expression", poi_id="cute")
        self.assertTrue(res_cmd["result"]["success"])
        self.assertEqual(bridge.hal.expression_history[-1], "cute")

    def test_spoken_lab_guard_and_vision_cn_span_masking(self) -> None:
        from brain_server.vision_detector import expand_object_prompts
        from brain_server.web_tools import is_lab_restricted_query

        # Spoken Chinese room numbers & short lab devices must be guarded from public web search
        for q in ("带我去幺八零六机房", "1803 灵巧手参数", "算力节点显存多大", "康复外骨骼原理"):
            restricted, _reason = is_lab_restricted_query(q)
            self.assertTrue(restricted, f"Expected restricted for {q!r}")

        # "机器人" must NOT partially match "人" -> "person" after Chinese span masking
        prompts = expand_object_prompts("机器人")
        self.assertNotIn("person", prompts)
        self.assertTrue(any("robot" in p for p in prompts))

        # LocalOmni blocks lab-restricted web_search arguments even when user prompt itself looks generic
        with tempfile.TemporaryDirectory() as tmpdir:
            chunks = Path(tmpdir) / "chunks.jsonl"
            chunks.write_text("", encoding="utf-8")
            adapter = LocalOmniAdapter(
                config={
                    "active_profile": "modular_bonsai_27b_nothink",
                    "profiles": {
                        "modular_bonsai_27b_nothink": {
                            "runtime": "llama_cpp_openai",
                            "endpoint_url": "http://127.0.0.1:8110/v1",
                            "thinking_mode": "nothink",
                        }
                    },
                },
                rag_engine=GroundedRAGEngine(chunks_path=chunks),
            )

            async def _fake_stream(endpoint, prof, messages, include_tools=True, on_text_delta=None):
                return {
                    "content": "",
                    "reasoning": "",
                    "tool_calls": [ToolCall(name="web_search", arguments={"query": "幺八零六 算力机房 功率"})],
                    "first_any_ms": 10.0,
                    "ttft_answer_ms": 12.0,
                    "total_ms": 15.0,
                }

            with (
                mock.patch.object(adapter, "_probe_endpoint", return_value=True),
                mock.patch.object(adapter, "_call_openai_stream", side_effect=_fake_stream),
            ):
                resp = asyncio.run(adapter.interact(BrainRequest(query_text="帮我查一下这个功率多少")))
            self.assertFalse(resp.grounded)
            self.assertTrue(resp.metadata["web_search_result"]["blocked"])
            self.assertEqual(resp.tool_calls, [])


if __name__ == "__main__":
    unittest.main()
