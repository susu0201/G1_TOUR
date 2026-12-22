"""Comprehensive v7 forensic refactoring & P0 root-fix regression test suite."""

from __future__ import annotations

import asyncio
import base64
import importlib.util
import json
import math
import struct
import threading
import time
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

from tests.conftest import REPO_ROOT


class TestV7ActionsHalAndBridgeFixes(unittest.TestCase):
    def test_single_source_robot_actions_legal_aimdk_areas_and_sync(self) -> None:
        from agibot_x2_hal.gesture_catalog import (
            GESTURE_FALLBACK_AREAS,
            GESTURE_PRESET_MAP,
            SPEAKING_ACCOMPANIMENT_GESTURES,
        )
        from brain_server.action_catalog import (
            EMOTION_ALIASES,
            GESTURE_ALIASES,
            PROMPT_GESTURE_CUES,
            TOOL_GESTURE_IDS,
        )
        from brain_server.action_tags import extract_action_tags

        legal_areas = {1, 2, 3, 4, 8, 11, *range(21, 49)}
        for gid, (area_val, motion_val) in GESTURE_PRESET_MAP.items():
            self.assertIn(area_val, legal_areas, f"Illegal AimDK McControlArea {area_val} for '{gid}'")
            self.assertGreater(motion_val, 0)

        self.assertEqual(GESTURE_PRESET_MAP["bow_farewell"], (11, 3001), "bow_farewell(3001) uses MULTI_BODY=11 on lx2501_3_t2d5")
        self.assertEqual(GESTURE_PRESET_MAP["high_five"], (3, 1008), "high_five(1008) uses BOTH_HANDS=3 (SM_hit_clap)")
        for multi_gid in ("clap", "cheer", "gentle_yield", "dance_1", "sympathy", "nod", "shake_head"):
            self.assertEqual(GESTURE_PRESET_MAP[multi_gid][0], 11, f"{multi_gid} must use MULTI_BODY=11 on lx2501_3_t2d5")

        self.assertIn(11, GESTURE_FALLBACK_AREAS)
        self.assertIn(3, GESTURE_FALLBACK_AREAS)
        self.assertIn(3, GESTURE_FALLBACK_AREAS[11])
        self.assertGreaterEqual(len(SPEAKING_ACCOMPANIMENT_GESTURES), 4)

        for tid in TOOL_GESTURE_IDS:
            self.assertIn(tid, GESTURE_PRESET_MAP, f"Tool enum gesture '{tid}' missing from HAL catalog")
        for pcue in PROMPT_GESTURE_CUES:
            self.assertIn(pcue, GESTURE_PRESET_MAP, f"Prompt cue '{pcue}' missing from HAL catalog")

        # Alias normalization via single-source YAML
        clean, cue = extract_action_tags("[EMOTION:smile][GESTURE:wave] 欢迎光临")
        self.assertEqual(clean, "欢迎光临")
        self.assertEqual(cue.get("expression_id"), "happy")
        self.assertEqual(cue.get("gesture_id"), "wave_welcome")
        self.assertIn("happy", EMOTION_ALIASES)
        self.assertIn("wave", GESTURE_ALIASES)

    def test_aimdk_hal_fsm_state_4_vs_6_motion_status_interrupt_and_cancel_estop(self) -> None:
        from agibot_x2_hal.aimdk_x2_hal import MOTION_WARM_HOLD_S, AimDKX2HAL

        self.assertLess(MOTION_WARM_HOLD_S, 1.0)

        hal = AimDKX2HAL(enable_locomotion=True, enable_gestures=True)
        hal._mc_action_desc = "STAND_DEFAULT"
        hal._mc_action_value = 100
        hal._mc_input_source = "interaction"

        # Live X2 Ultra STAND_DEFAULT reports fsm_state=4; must NOT falsely reject motion or gestures
        hal._mc_fsm_state = 4
        self.assertTrue(hal.check_motion_safety()[0])
        self.assertTrue(hal.check_gesture_safety()[0])

        # McFsmState.TEST(6) is normal boot state and must allow both
        hal._mc_fsm_state = 6
        self.assertTrue(hal.check_motion_safety()[0])
        self.assertTrue(hal.check_gesture_safety()[0])

        # Dangerous posture (DAMPING/PASSIVE/SIT_DOWN/ZERO_TORQUE) or estop/alerts must block both
        hal._mc_fsm_state = 4
        hal._mc_action_desc = "DAMPING"
        self.assertFalse(hal.check_motion_safety()[0])
        self.assertFalse(hal.check_gesture_safety()[0])
        hal._mc_action_desc = "STAND_DEFAULT"

        # Nested GetMcPresetMotionState.Response unwrap (response.state.value)
        nested_busy = SimpleNamespace(response=SimpleNamespace(state=SimpleNamespace(value=400)))
        self.assertEqual(hal._extract_task_state_value(nested_busy), 400)
        nested_done = SimpleNamespace(response=SimpleNamespace(state=SimpleNamespace(value=1)))
        self.assertEqual(hal._extract_task_state_value(nested_done), 1)

        # motion_status player_state tracking from McState
        fake_mc = SimpleNamespace(
            action_info=SimpleNamespace(action_desc="STAND_DEFAULT", current_action=SimpleNamespace(value=100)),
            fsm_state=SimpleNamespace(current_state=2),
            input_source=SimpleNamespace(name="interaction"),
            motion_status=SimpleNamespace(
                player_state=SimpleNamespace(value=2),
                control_area=SimpleNamespace(value=11),
                motion="3004",
            ),
        )
        hal._on_mc_state(fake_mc)
        telem = hal.get_telemetry()
        self.assertEqual(telem["mc_motion_player_state"], 2)
        self.assertEqual(telem["mc_motion_area"], 11)
        self.assertEqual(telem["mc_motion_name"], "3004")

        # interrupt flag must not be hardcoded True in _dispatch_preset_motion_rpc
        sent_reqs: list = []
        hal._aimdk_bound = True
        hal._msg_types["RequestHeader"] = lambda **kw: SimpleNamespace(**kw)
        hal._msg_types["McControlArea"] = lambda value=0: SimpleNamespace(value=value)
        hal._msg_types["McPresetMotion"] = lambda value=0: SimpleNamespace(value=value)
        hal._srv_types["SetMcPresetMotion"] = SimpleNamespace(Request=lambda **kw: SimpleNamespace(**kw))

        class _Client:
            def service_is_ready(self) -> bool:
                return True

            def call_async(self, req):
                sent_reqs.append(req)
                fut = mock.MagicMock()
                fut.result.return_value = SimpleNamespace(
                    response=SimpleNamespace(header=SimpleNamespace(code=0), state=SimpleNamespace(value=1), task_id=77)
                )
                fut.add_done_callback.side_effect = lambda cb: cb(fut)
                return fut

        hal._srvs["set_preset_motion"] = _Client()
        self.assertTrue(hal._dispatch_preset_motion_rpc("wave_welcome", 2, 1002, interrupt=False, allow_fallback=False))
        self.assertFalse(sent_reqs[-1].interrupt)
        self.assertTrue(hal._dispatch_preset_motion_rpc("heart", 11, 3004, interrupt=True, allow_fallback=False))
        self.assertTrue(sent_reqs[-1].interrupt)

        # cancel_navigation must never clobber ESTOP
        hal.emergency_stop()
        self.assertTrue(hal._estop)
        hal.cancel_navigation()
        self.assertTrue(hal._estop)
        self.assertEqual(hal._nav_status.state, "ESTOP")

    def test_fsm_reentrant_cb_group_order_and_bridge_import_and_incremental_rms(self) -> None:
        fsm_src = (REPO_ROOT / "ros2_ws/src/tour_guide_fsm/tour_guide_fsm/fsm_node.py").read_text(encoding="utf-8")
        cb_pos = fsm_src.find("self._cb_group = ReentrantCallbackGroup()")
        hal_pos = fsm_src.find("AimDKX2HAL(")
        self.assertGreater(cb_pos, 0)
        self.assertGreater(hal_pos, cb_pos, "ReentrantCallbackGroup must be created BEFORE AimDKX2HAL(node=self)")

        bridge_src = (REPO_ROOT / "ros2_ws/src/tour_guide_fsm/tour_guide_fsm/x2_multimodal_bridge.py").read_text(
            encoding="utf-8"
        )
        self.assertIn("from agibot_x2_interfaces.msg import TourStatus", bridge_src)
        self.assertNotIn("tour_guide_msgs", bridge_src)

        from tour_guide_fsm.x2_multimodal_bridge import _pcm16_rms, _pcm16_sq_sum_and_count

        samples = [int(12000 * math.sin(i * 0.25)) for i in range(640)]
        pcm = struct.pack(f"<{len(samples)}h", *samples)
        c1, c2 = pcm[:640], pcm[640:]
        sq1, n1 = _pcm16_sq_sum_and_count(c1)
        sq2, n2 = _pcm16_sq_sum_and_count(c2)
        inc_rms = math.sqrt((sq1 + sq2) / (n1 + n2))
        self.assertLessEqual(abs(inc_rms - _pcm16_rms(pcm)), 1.0)


@unittest.skipUnless(bool(importlib.util.find_spec("numpy")), "numpy required for SLAM tests")
class TestV7SlamFigure1AndConsoleUnification(unittest.TestCase):
    def test_idle_non_accumulation_ros_synthetic_guard_and_odom_quarantine(self) -> None:
        import numpy as np
        from web_console.cloud_store import LightweightLidarOdometry
        from web_console.slam_monitor import SlamMonitor

        mon = SlamMonitor(REPO_ROOT)
        try:
            # 1) IDLE defaults to accumulate_enabled=False so parked robot does not smear
            self.assertFalse(mon._accumulate_enabled)

            # 2) When _ros_attached=True, synthetic 18F cloud must NEVER be injected
            mon._ros_attached = True
            mon.clear_pointcloud()
            pts_after = mon.get_pointcloud_bin(mode="map")
            self.assertEqual(mon.get_monitor_snapshot()["map_point_count"], 0)
            self.assertIsNotNone(pts_after)

            # 3) LightweightLidarOdometry rejects failed scan matches without smearing _map
            lo = LightweightLidarOdometry()
            lo.set_enabled(True)
            wall_x = np.full(120, 3.0, dtype=np.float32)
            wall_y = np.linspace(-2.0, 2.0, 120, dtype=np.float32)
            wall_z = np.full(120, 0.8, dtype=np.float32)
            pts1 = np.column_stack([wall_x, wall_y, wall_z])
            lo.update_from_base_cloud(pts1)
            initial_map_size = len(lo._map_cells)
            self.assertGreater(initial_map_size, 0)
            self.assertTrue(lo.last_match_ok)

            # Wildly shifted sparse scan with tiny overlap should fail scan matching and NOT pollute _map_cells
            bogus = np.array([[9.5, 9.5, 0.8], [9.6, 9.4, 0.8], [9.7, 9.3, 0.8]], dtype=np.float32)
            lo.update_from_base_cloud(bogus)
            self.assertEqual(len(lo._map_cells), initial_map_size)

            # 4) start_mapping auto-enables accumulation
            res = mon.start_mapping(slam_engine="lightweight", record_bag=False)
            self.assertTrue(res["success"])
            self.assertTrue(mon._accumulate_enabled)
            mon.stop_mapping()
        finally:
            mon.shutdown()

    def test_ground_dominance_and_trajectory_carving_clears_center_ghosts(self) -> None:
        import numpy as np
        from web_console.grid_costmap import project_points_to_grid_with_array

        # Build a clean empty room (x in [-4, 4], y in [-4, 4]):
        # - Dense floor ground points (z=0.02) everywhere in center
        # - Dense persistent perimeter walls at x=+/-3.5, y=+/-3.5 (z=0.8)
        # - Transient sparse ghost point in the walked center at (0.5, 0.0, 0.7)
        gx, gy = np.meshgrid(np.linspace(-3.0, 3.0, 35), np.linspace(-3.0, 3.0, 35))
        floor_pts = np.column_stack([gx.ravel(), gy.ravel(), np.full(gx.size, 0.02, dtype=np.float32)])

        wall_pts_list = []
        for s in np.linspace(-3.5, 3.5, 70):
            for z in (0.4, 0.7, 1.0, 1.3):
                wall_pts_list.append([3.5, s, z])
                wall_pts_list.append([-3.5, s, z])
                wall_pts_list.append([s, 3.5, z])
                wall_pts_list.append([s, -3.5, z])
        wall_pts = np.asarray(wall_pts_list, dtype=np.float32)
        ghost = np.array([[0.5, 0.0, 0.7]], dtype=np.float32)
        all_pts = np.vstack([floor_pts, wall_pts, ghost]).astype(np.float32)

        traj = [(x, 0.0) for x in np.linspace(-2.0, 2.0, 25)]
        meta, _png, gray = project_points_to_grid_with_array(all_pts, res=0.15, trajectory_xy=traj)
        self.assertTrue(meta["available"])

        ox, oy, _ = meta["origin"]
        res = meta["resolution"]
        h, w = gray.shape
        cx = int(round((0.5 - ox) / res))
        cy = int(round((0.0 - oy) / res))
        row = (h - 1) - cy
        self.assertEqual(int(gray[row, cx]), 248, "Walked center ghost must be carved FREE (248)")

        # Perimeter wall at (3.5, 0.0) must stay OCCUPIED (<= 40)
        wx = min(w - 1, max(0, int(round((3.5 - ox) / res))))
        self.assertLessEqual(int(gray[row, wx]), 40, "Persistent perimeter wall must remain OCCUPIED")

    def test_state_bridge_never_clobbers_active_slam_pose_with_hal_zero(self) -> None:
        from web_console.state_bridge import TourConsoleBridge

        bridge = TourConsoleBridge(bridge_mode="standalone")
        try:
            # Simulate ros2 bridge mode with active SLAM pose (3.2, -1.4) while HAL reports (0, 0, 0)
            bridge.bridge_mode = "ros2"
            bridge._ros = SimpleNamespace(
                get_status=lambda: {
                    "state": "IDLE",
                    "bridge_mode": "ros2",
                    "robot_pose": {"x": 0.0, "y": 0.0, "yaw": 0.0},
                },
                get_latest_dialogue_seq=lambda: 0,
            )
            with mock.patch.object(bridge.slam_monitor, "has_active_slam_odom", return_value=True), mock.patch.object(
                bridge.slam_monitor, "record_pose"
            ) as m_upd:
                st = bridge.get_status()
                self.assertEqual(st["bridge_mode"], "ros2")
                m_upd.assert_not_called()
        finally:
            bridge.shutdown()

    def test_bag_recorder_rlock_no_deadlock_and_engine_probe_cache(self) -> None:
        from web_console.slam_engines import SafeBagRecorder, SlamEngineManager

        rec = SafeBagRecorder(REPO_ROOT)
        # Stopping when idle must not deadlock and returns cleanly
        res_stop = rec.stop()
        self.assertFalse(res_stop["recording"])
        # Calling status inside start failure path must not deadlock (RLock)
        with mock.patch("shutil.which", return_value=None):
            res_start = rec.start(prefix="v7_test")
            self.assertFalse(res_start["success"])
            self.assertFalse(res_start["recording"])

        mgr = SlamEngineManager(REPO_ROOT)
        with mock.patch.object(mgr, "_pgrep_running", return_value=False) as m_pgrep:
            s1 = mgr.status()
            calls_after_first = m_pgrep.call_count
            s2 = mgr.status()
            self.assertEqual(m_pgrep.call_count, calls_after_first, "SlamEngineManager must cache probes within TTL")
            self.assertEqual(s1["selected"], s2["selected"])

    @unittest.skipUnless(bool(importlib.util.find_spec("flask")), "Flask required")
    def test_unified_flask_app_thumbnail_endpoint_and_no_fastapi_or_simulate(self) -> None:
        from web_console.flask_app import create_app
        from web_console.state_bridge import TourConsoleBridge

        # Dead duplicate FastAPI module must be deleted
        self.assertFalse((REPO_ROOT / "services/web_console/web_console/app.py").exists())

        bridge = TourConsoleBridge(bridge_mode="standalone")
        try:
            app = create_app(custom_bridge=bridge)
            cl = app.test_client()

            # Dead /api/simulate must return 404
            self.assertEqual(cl.post("/api/simulate", json={}).status_code, 404)

            # Seed discovered object with JPEG bytes -> monitor omits thumbnail_b64, thumbnail.jpg serves raw JPEG
            fake_jpg = b"\xff\xd8\xff\xe0\x00\x10JFIF\x00\x01\x01\x00\x00\x01\x00\x01\x00\x00\xff\xd9"
            mgr = bridge.slam_monitor.object_discovery
            with mgr._lock:
                mgr._objects.append({
                    "id": "obj_v7_1",
                    "label": "机械臂",
                    "raw_label": "robotic arm",
                    "world_x": 2.5,
                    "world_y": -1.2,
                    "world_z": 0.9,
                    "yaw": 0.0,
                    "confidence": 0.88,
                    "seen_count": 3,
                    "distance_m": 1.8,
                    "camera_id": "rgb_front",
                    "first_seen_at": time.time(),
                    "last_seen_at": time.time(),
                    "thumbnail_b64": base64.b64encode(fake_jpg).decode("ascii"),
                    "promoted_poi_id": "",
                    "promoted_room_id": "",
                })

            mon_resp = cl.get("/api/slam/monitor")
            self.assertEqual(mon_resp.status_code, 200)
            objs = mon_resp.get_json().get("discovered_objects") or []
            obj = next((o for o in objs if o["id"] == "obj_v7_1"), None)
            self.assertIsNotNone(obj)
            self.assertNotIn("thumbnail_b64", obj)
            self.assertTrue(obj["has_thumbnail"])
            self.assertEqual(obj["thumbnail_url"], "/api/mapping/discovered_objects/obj_v7_1/thumbnail.jpg")

            thumb_ok = cl.get("/api/mapping/discovered_objects/obj_v7_1/thumbnail.jpg")
            self.assertEqual(thumb_ok.status_code, 200)
            self.assertEqual(thumb_ok.data, fake_jpg)
            self.assertEqual(thumb_ok.mimetype, "image/jpeg")

            thumb_404 = cl.get("/api/mapping/discovered_objects/nonexistent_id/thumbnail.jpg")
            self.assertEqual(thumb_404.status_code, 404)
        finally:
            bridge.shutdown()


class TestV7BrainServerFixes(unittest.TestCase):
    def test_web_tools_independent_fallbacks_and_narrowed_lab_guard(self) -> None:
        from brain_server import web_tools

        # 1) Generic tech concept NOT in scene_graph must NOT be over-blocked by hardcoded lab keywords
        self.assertFalse(web_tools.is_lab_restricted_query("什么是数字孪生技术？")[0])
        self.assertFalse(web_tools.is_lab_restricted_query("灵巧手一般有多少个自由度？")[0])
        # Internal room/lab query MUST still be blocked
        self.assertTrue(web_tools.is_lab_restricted_query("1806 实验室有哪些设备？")[0])

        # 2) Weather fallback: CMA failure still recovers via wttr.in
        wttr_json = json.dumps(
            {
                "current_condition": [
                    {
                        "temp_C": "26",
                        "FeelsLikeC": "27",
                        "humidity": "65",
                        "windspeedKmph": "12",
                        "lang_zh": [{"value": "晴"}],
                    }
                ]
            }
        )

        async def _fake_weather_http(url: str, **kwargs) -> str:
            if "weather.cma.cn" in url:
                raise RuntimeError("cma down")
            return wttr_json

        with mock.patch.object(web_tools, "_http_get_text", side_effect=_fake_weather_http):
            w = asyncio.run(web_tools.fetch_weather("珠海"))
            self.assertTrue(w["ok"])
            self.assertIn("26", w["summary_cn"])

        # 3) Search fallback: Bing HTML failure still recovers via Bing RSS
        fake_rss = (
            "<?xml version='1.0' encoding='utf-8'?><rss><channel>"
            "<item><title>人形机器人进展</title><description>最新动态摘要</description>"
            "<link>https://example.com/news</link></item></channel></rss>"
        )

        async def _fake_search_http(url: str, **kwargs) -> str:
            if "format=rss" not in url:
                raise RuntimeError("bing html blocked")
            return fake_rss

        with mock.patch.object(web_tools, "_http_get_text", side_effect=_fake_search_http):
            s = asyncio.run(web_tools.search_web_snippets("人形机器人最新进展"))
            self.assertTrue(s["ok"])
            self.assertEqual(s["source"], "bing_rss")
            self.assertEqual(len(s["results"]), 1)

    def test_tts_normalizer_urls_acronyms_years_and_buffer_cap(self) -> None:
        from brain_server.tts_normalizer import StreamingSentenceBuffer, normalize_text_for_tts

        # URL with underscores and digits stays intact and is not mangled
        out_url = normalize_text_for_tts("请访问 https://example.com/a_b_123 查看文档")
        self.assertIn("https://example.com/a_b_123", out_url)

        # Meaningful technical acronyms in parentheses preserved (ROS2 -> 罗斯二, CUDA -> CUDA)
        out_acr = normalize_text_for_tts("本系统基于机器人操作系统(ROS2)与加速库(CUDA)")
        self.assertTrue("ROS" in out_acr or "罗斯二" in out_acr, f"ROS2 was stripped: {out_acr}")
        self.assertIn("CUDA", out_acr)

        # 4-digit year read digit-by-digit
        out_yr = normalize_text_for_tts("2026年12月欢迎光临")
        self.assertIn("二零二六年", out_yr)

        # Long unpunctuated text is hard-capped instead of buffering unboundedly
        buf = StreamingSentenceBuffer(first_clause_min_chars=6, max_sentence_chars=24)
        chunks = buf.push("这是一段完全没有任何标点符号的超长连续语音输出文本用于测试强制切句保护机制")
        self.assertGreaterEqual(len(chunks), 1)
        self.assertLessEqual(len(chunks[0]), 24)

    def test_vision_sampler_preserves_rgb_front_and_detector_masks_color_compounds(self) -> None:
        from brain_server.schemas import VisionFrame
        from brain_server.vision_detector import expand_object_prompts
        from brain_server.vision_sampler import DynamicVisionSampler

        sampler = DynamicVisionSampler(ring_buffer_max_frames=3, ring_buffer_seconds=10.0)
        sampler.submit_frame(
            VisionFrame(timestamp_s=10.0, frame_id="f0", camera_id="rgb_front", image_b64="FRONT_FRAME"),
            bypass_rate_limit=True,
        )
        for i in range(4):
            sampler.submit_frame(
                VisionFrame(timestamp_s=11.0 + i * 0.5, frame_id=f"b{i}", camera_id="browser", image_b64=f"B{i}"),
                bypass_rate_limit=True,
            )
        mv = sampler.get_multiview_keyframes(now_ts=13.0)
        self.assertTrue(any(f.camera_id == "rgb_front" for f in mv), "rgb_front must never be evicted by browser frames")

        # Non-color compounds must not become red/blue/white/black color attributes
        prompts_ir, _ = expand_object_prompts("红外相机")
        self.assertFalse(any(p.startswith("red ") for p in prompts_ir), f"Unexpected red prefix: {prompts_ir}")
        prompts_bt, _ = expand_object_prompts("蓝牙手柄")
        self.assertFalse(any(p.startswith("blue ") for p in prompts_bt), f"Unexpected blue prefix: {prompts_bt}")

    @unittest.skipUnless(
        bool(importlib.util.find_spec("fastapi")) and bool(importlib.util.find_spec("httpx")),
        "FastAPI + httpx required",
    )
    def test_brain_rag_reload_rejects_path_traversal(self) -> None:
        from fastapi.testclient import TestClient  # type: ignore
        from brain_server import app as brain_app_mod

        client = TestClient(brain_app_mod.app)
        resp = client.post("/v1/rag/reload", json={"scene_path": "../../etc/passwd"})
        self.assertEqual(resp.status_code, 400)


if __name__ == "__main__":
    unittest.main()
