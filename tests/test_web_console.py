"""Unit & API route tests for the Web Rescue Console."""

from __future__ import annotations

import importlib.util
import re
import shutil
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
for p in (
    ROOT / "ros2_ws/src/agibot_x2_hal",
    ROOT / "ros2_ws/src/tour_guide_fsm",
    ROOT / "services/web_console",
):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from tour_guide_fsm.scene_graph import DEFAULT_SCENE_GRAPH_PATH, FloorSceneGraph
from web_console.state_bridge import TourConsoleBridge


class TestWebConsole(unittest.TestCase):
    def test_rescue_bridge_commands(self) -> None:
        tmpdir_ctx = tempfile.TemporaryDirectory()
        self.addCleanup(tmpdir_ctx.cleanup)
        tmp_yaml = Path(tmpdir_ctx.name) / "floor_scene_graph.yaml"
        shutil.copy2(ROOT / "tests/fixtures/sample_scene_graph.yaml", tmp_yaml)
        bridge = TourConsoleBridge(scene_graph_path=tmp_yaml)
        init_status = bridge.get_status()
        self.assertIn("active_profile", init_status)
        self.assertIn("brain_mode", init_status)
        self.assertEqual(init_status["target_room_id"], "")

        rooms_payload = bridge.list_rooms_and_pois()
        self.assertEqual(len(rooms_payload["rooms"]), 14)

        r1 = bridge.execute_command("jump_room", room_id="1808")
        self.assertTrue(r1["result"]["success"])
        self.assertEqual(r1["status"]["target_room_id"], "1808")

        r2 = bridge.execute_command("pause")
        self.assertEqual(r2["status"]["state"], "PAUSED")

        r3 = bridge.execute_command("mute", enabled=True)
        self.assertTrue(r3["status"]["muted"])

        r4 = bridge.execute_command("offline_fallback", enabled=True)
        self.assertEqual(r4["status"]["active_backend"], "offline_fallback")

        r5 = bridge.execute_command("audience_level", audience_level="expert")
        self.assertEqual(r5["status"]["audience_level"], "expert")

        r6 = bridge.execute_command("interrupt_mode", interrupt_mode="one_on_one_free")
        self.assertEqual(r6["status"]["interrupt_mode"], "one_on_one_free")

        r7 = bridge.execute_command("return_standby")
        self.assertEqual(r7["status"]["state"], "RETURNING")

        bv = bridge.get_builtin_voice_status()
        self.assertTrue(bv["simulated"])
        self.assertFalse(bv["enabled"])
        bv_on = bridge.set_builtin_voice(True)
        self.assertTrue(bv_on["success"])
        self.assertTrue(bv_on["enabled"])
        self.assertTrue(bv_on["status"]["builtin_voice_enabled"])

        # /api/tts/stream bridge forwarding to ROS tts publisher when speak_on_robot=True
        fake_ros = mock.MagicMock()
        fake_ros.get_status.return_value = {
            "state": "IDLE",
            "muted": False,
            "is_real_robot": True,
            "vision_frames_available": True,
        }
        fake_ros._hal_telemetry = {"backend": "aimdk_x2_hal", "battery_pct": 85}
        fake_ros._lock = bridge._dialogue_lock
        bridge._ros = fake_ros
        with mock.patch(
            "web_console.state_bridge._iter_post_ndjson",
            return_value=iter(
                [
                    {"type": "audio_chunk", "index": 0, "wav_b64": "QUFB"},
                    {"type": "audio_chunk", "index": 1, "wav_b64": "QkJC"},
                    {"type": "done", "is_final": True},
                ]
            ),
        ):
            chunks = list(bridge.stream_tts_ndjson("测试试听", speak_on_robot=True))
        self.assertGreaterEqual(len(chunks), 2)
        self.assertEqual(fake_ros.publish_tts_audio.call_count, 2)
        first_call = fake_ros.publish_tts_audio.call_args_list[0]
        second_call = fake_ros.publish_tts_audio.call_args_list[1]
        self.assertEqual(first_call.kwargs["turn_id"], second_call.kwargs["turn_id"])
        self.assertTrue(first_call.kwargs["replace"])
        self.assertFalse(second_call.kwargs["replace"])
        bridge._ros = None

    def test_calibrate_poi_on_temp_copy(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp_yaml = Path(tmpdir) / "floor_scene_graph.yaml"
            shutil.copy2(ROOT / "tests/fixtures/sample_scene_graph.yaml", tmp_yaml)
            before = FloorSceneGraph.from_yaml(tmp_yaml).devices["poi_1803_dexterous_hand"].pose

            bridge = TourConsoleBridge(scene_graph_path=tmp_yaml)
            res = bridge.calibrate_poi("poi_1803_dexterous_hand", dx=0.25, dy=-0.15)
            self.assertTrue(res["success"])
            after = FloorSceneGraph.from_yaml(tmp_yaml).devices["poi_1803_dexterous_hand"].pose
            self.assertAlmostEqual(after.x, before.x + 0.25, places=3)
            self.assertAlmostEqual(after.y, before.y - 0.15, places=3)

    def test_vision_latest_and_map_calibration(self) -> None:
        bridge = TourConsoleBridge()
        rooms_payload = bridge.list_rooms_and_pois()
        self.assertIn("map_calibration", rooms_payload)
        cal = rooms_payload["map_calibration"]
        for key in ("calibrated", "origin_x", "origin_y", "scale_x", "scale_y", "rotation_deg", "svg_origin_x", "svg_origin_y"):
            self.assertIn(key, cal)

        with mock.patch("web_console.state_bridge._http_post_json", return_value={"accepted": True}), mock.patch(
            "web_console.state_bridge._http_get_raw", side_effect=OSError("offline")
        ):
            bridge.submit_vision_frame(image_b64="ZmFrZV9mcmFtZQ==", is_hd=True, reason="unit_test")
            latest = bridge.get_latest_vision_frame()
        self.assertTrue(latest["available"])
        self.assertEqual(latest["image_b64"], "ZmFrZV9mcmFtZQ==")
        self.assertEqual(latest["source"], "console_cache")
        self.assertTrue(latest["is_hd"])

    @unittest.skipUnless(
        bool(importlib.util.find_spec("flask")),
        "Flask installed",
    )
    def test_flask_tts_does_not_block_status_polling(self) -> None:
        import concurrent.futures
        import time
        from web_console import flask_app as flask_mod

        def _slow_tts(text: str, stream: bool = True, **kwargs):
            time.sleep(0.45)
            return {"tts_audio_b64": "AAA", "tts_ttfa_ms": 450.0, "sample_rate": 24000}

        with mock.patch.object(flask_mod.bridge, "synthesize_tts", side_effect=_slow_tts):
            with concurrent.futures.ThreadPoolExecutor(max_workers=2) as pool:
                fut_tts = pool.submit(
                    lambda: flask_mod.flask_app.test_client().post(
                        "/api/tts", json={"text": "阻塞测试", "stream": True}
                    )
                )
                time.sleep(0.05)
                t0 = time.perf_counter()
                st_resp = flask_mod.flask_app.test_client().get("/api/status")
                status_elapsed = time.perf_counter() - t0
                r_tts = fut_tts.result(timeout=5.0)
                self.assertEqual(st_resp.status_code, 200)
                self.assertEqual(r_tts.status_code, 200)
                self.assertLess(status_elapsed, 0.25, f"/api/status blocked during TTS: {status_elapsed:.3f}s")

    @unittest.skipUnless(
        bool(importlib.util.find_spec("flask")),
        "Flask installed",
    )
    def test_flask_routes(self) -> None:
        from web_console.flask_app import flask_app

        client = flask_app.test_client()
        root_resp = client.get("/")
        self.assertEqual(root_resp.status_code, 200)
        html_text = root_resp.get_data(as_text=True)
        for asset in re.findall(r'(?:src|href)="(/static/assets/[^"]+)"', html_text):
            asset_resp = client.get(asset)
            self.assertEqual(asset_resp.status_code, 200, f"Missing static bundle: {asset}")

        rooms_resp = client.get("/api/rooms")
        self.assertEqual(rooms_resp.status_code, 200)
        rooms_json = rooms_resp.get_json()
        self.assertGreaterEqual(len(rooms_json["rooms"]), 1)
        self.assertIn("map_calibration", rooms_json)
        self.assertIn("scale_x", rooms_json["map_calibration"])

        from web_console import flask_app as flask_mod_early
        with mock.patch.object(
            flask_mod_early.bridge,
            "get_latest_vision_frame",
            return_value={
                "available": True,
                "image_b64": "ZmFrZV9mbGFzaw==",
                "frame_id": "head_cam_2",
                "fps": 1.5,
                "ring_buffer_len": 2,
                "source": "brain_cache",
            },
        ):
            v_latest = client.get("/api/vision/latest")
            self.assertEqual(v_latest.status_code, 200)
            self.assertIn("no-store", v_latest.headers.get("Cache-Control", ""))
            self.assertTrue(v_latest.get_json()["available"])
            self.assertEqual(v_latest.get_json()["image_b64"], "ZmFrZV9mbGFzaw==")

        first_room_id = rooms_json["rooms"][0]["room_id"]
        cmd_resp = client.post("/api/command", json={"command": "jump_room", "room_id": first_room_id})
        self.assertEqual(cmd_resp.status_code, 200)
        self.assertEqual(cmd_resp.get_json()["status"]["target_room_id"], first_room_id)

        bad_tts = client.post("/api/tts", json={"text": ""})
        self.assertEqual(bad_tts.status_code, 400)

        bad_poi = client.post("/api/poi/calibrate", json={"poi_id": "nonexistent_poi", "x_offset": 0.1, "y_offset": 0.0})
        self.assertEqual(bad_poi.status_code, 400)

        clr_resp = client.delete("/api/dialogue")
        self.assertEqual(clr_resp.status_code, 200)
        self.assertEqual(client.get("/api/dialogue").get_json()["items"], [])

        tts_cfg = client.get("/api/tts/config")
        self.assertEqual(tts_cfg.status_code, 200)
        self.assertGreaterEqual(len(tts_cfg.get_json()["presets"]), 6)

        bad_tts_cfg = client.post("/api/tts/config", json={"speed": 2.5})
        self.assertEqual(bad_tts_cfg.status_code, 400)

        from web_console import flask_app as flask_mod
        mock_cfg = dict(tts_cfg.get_json(), preset_id="voice_alt_warm", speed=0.95)
        with mock.patch.object(flask_mod.bridge, "update_tts_config", return_value=mock_cfg):
            ok_tts_cfg = client.post("/api/tts/config", json={"preset_id": "voice_alt_warm", "speed": 0.95})
            self.assertEqual(ok_tts_cfg.status_code, 200)
            self.assertEqual(ok_tts_cfg.get_json()["preset_id"], "voice_alt_warm")

        fake_stream = [b'{"type":"audio_chunk","index":0,"wav_b64":"AAA"}\n']
        with mock.patch.object(flask_mod.bridge, "stream_tts_ndjson", return_value=iter(fake_stream)):
            r_tts_stream = client.post("/api/tts/stream", json={"text": "欢迎"})
            self.assertEqual(r_tts_stream.status_code, 200)
            self.assertIn("audio_chunk", r_tts_stream.get_data(as_text=True))

        fake_interact = ['{"type":"text_delta","delta":"你好"}\n'.encode("utf-8")]
        with mock.patch.object(flask_mod.bridge, "stream_interact_text_ndjson", return_value=iter(fake_interact)):
            r_int_stream = client.post("/api/interact/stream", json={"query_text": "你好"})
            self.assertEqual(r_int_stream.status_code, 200)
            self.assertIn("text_delta", r_int_stream.get_data(as_text=True))

        bv_get = client.get("/api/builtin_voice")
        self.assertEqual(bv_get.status_code, 200)
        bv_post = client.post("/api/builtin_voice", json={"enabled": True})
        self.assertEqual(bv_post.status_code, 200)
        self.assertTrue(bv_post.get_json()["enabled"])

    def test_bridge_telemetry_flattening_ros_status_and_offline_sync(self) -> None:
        from types import SimpleNamespace
        from web_console.state_bridge import _FSM_SPEAKING_TOOLS, _Ros2ConsoleClient

        # 1) Non-speaking navigation/pause tools must not suppress subsequent speech
        self.assertEqual(set(_FSM_SPEAKING_TOOLS), {"explain_device", "return_to_standby"})

        # 2) Standalone get_status flattens HAL telemetry fields cleanly
        bridge = TourConsoleBridge()
        bridge.hal.inject_door_closed(True)
        st = bridge.get_status()
        for key in ("robot_pose", "enable_locomotion", "enable_gestures", "door_closed", "crowd_blocked", "speaking"):
            self.assertIn(key, st)
        self.assertTrue(st["door_closed"])
        bridge.hal.inject_door_closed(False)

        # 3) Bidirectional offline_fallback <-> switch_brain_profile sync
        with mock.patch("web_console.state_bridge._http_post_json", return_value={"active_backend": "offline_fallback"}) as p_post:
            cmd_res = bridge.execute_command("offline_fallback", enabled=True)
            self.assertTrue(cmd_res["result"]["success"])
            self.assertEqual(cmd_res["status"]["active_backend"], "offline_fallback")
            self.assertTrue(any("/v1/backend/switch" in c.args[0] for c in p_post.call_args_list))

        with mock.patch("web_console.state_bridge._http_post_json", return_value={"active_backend": "local_omni", "active_profile": "modular_bonsai_27b_nothink"}):
            sw = bridge.switch_brain_profile("local_omni", "modular_bonsai_27b_nothink")
            self.assertFalse(bridge.fsm.ctx.offline_forced)
            self.assertEqual(sw["status"]["active_backend"], "local_omni")

        # 4) ROS _on_status keeps distinct target_room_id & promotes door_closed/crowd_blocked/speaking + pose fallback
        ros_stub = _Ros2ConsoleClient.__new__(_Ros2ConsoleClient)
        import threading

        ros_stub._lock = threading.Lock()
        ros_stub._active_profile = "modular_bonsai_27b_nothink"
        ros_stub._brain_mode = "live_gpu_inference"
        ros_stub._brain_server_url = "http://127.0.0.1:8100"
        ros_stub._last_probe_detail = "ok"
        ros_stub._vision_frames_available = False
        ros_stub._vision_ring_len = 0
        ros_stub._vision_detector_ready = False
        ros_stub._web_search_enabled = True
        ros_stub._default_weather_city = "珠海"
        ros_stub._hal_telemetry = {
            "backend": "aimdk_x2_hal",
            "door_closed": True,
            "crowd_blocked": False,
            "speaking": True,
            "pose": {"x": 1.2, "y": -0.5, "yaw": 0.3},
        }
        ros_stub._latest_status = {}
        msg = SimpleNamespace(
            state="NAVIGATING",
            current_room_id="1801",
            target_room_id="1804",
            current_poi_id="poi_1804_slam_cart",
            audience_level="standard",
            interrupt_mode="group_anti_false_trigger",
            brain_link_state="ONLINE",
            brain_rtt_ms=12.3,
            active_backend="local_omni",
            muted=False,
            detail_message="前往1804",
        )
        ros_stub._on_status(msg)
        ros_st = ros_stub.get_status()
        self.assertEqual(ros_st["current_room_id"], "1801")
        self.assertEqual(ros_st["target_room_id"], "1804")
        self.assertTrue(ros_st["door_closed"])
        self.assertFalse(ros_st["crowd_blocked"])
        self.assertTrue(ros_st["speaking"])
        self.assertEqual(ros_st["robot_pose"], {"x": 1.2, "y": -0.5, "yaw": 0.3})

    @unittest.skipUnless(
        bool(importlib.util.find_spec("flask")),
        "Flask installed inside containers",
    )
    def test_flask_unified_api_contract(self) -> None:
        from web_console import flask_app as flask_mod

        cl = flask_mod.flask_app.test_client()

        def _post(path: str, body: dict) -> tuple[int, dict, str]:
            r = cl.post(path, json=body, headers={"Origin": "http://192.168.1.50"})
            return r.status_code, dict(r.headers), r.get_data(as_text=True)

        # 1) /api/interact/stream defaults enable_tts=True and returns CORS header
        with mock.patch.object(flask_mod.bridge, "stream_interact_text_ndjson", return_value=iter([b'{"type":"final"}\n'])) as m_stream:
            code, headers, _txt = _post("/api/interact/stream", {"query_text": "你好"})
            self.assertEqual(code, 200)
            self.assertIn("access-control-allow-origin", {k.lower() for k in headers})
            self.assertTrue(m_stream.call_args.kwargs["enable_tts"])

        # 2) /api/vision/locate accepts query + prompt_en, and rejects invalid conf_thresh / empty name with 400
        with mock.patch.object(flask_mod.bridge, "locate_object", return_value={"found": True}) as m_loc:
            code_ok, _h, _t = _post("/api/vision/locate", {"query": "椅子", "prompt_en": "chair"})
            self.assertEqual(code_ok, 200)
            self.assertEqual(m_loc.call_args.kwargs["object_name"], "椅子")
            self.assertEqual(m_loc.call_args.kwargs["prompt_en"], "chair")

        code_empty, _h, _t = _post("/api/vision/locate", {"object_name": "   "})
        self.assertEqual(code_empty, 400)

        # 2b) SLAM navigation & teleop contract
        if importlib.util.find_spec("numpy"):
            with mock.patch.object(flask_mod.bridge, "navigate_to_pose", return_value={"result": {"success": True}, "status": {}}) as m_nav:
                code_nav, _h, _t = _post("/api/nav/goal", {"x": 1.2, "y": -0.4, "yaw": 0.5, "label": "T1"})
                self.assertEqual(code_nav, 200)
                self.assertEqual(m_nav.call_args.kwargs["x"], 1.2)
            code_bad_nav, _h, _t = _post("/api/nav/goal", {"x": 500.0, "y": 0.0})
            self.assertEqual(code_bad_nav, 400)

            with mock.patch.object(flask_mod.bridge, "send_teleop_velocity", return_value={"result": {"success": True}, "status": {}}) as m_tel:
                code_tel, _h, _t = _post("/api/teleop/vel", {"vx": 0.25, "vy": 0.0, "wz": -0.15})
                self.assertEqual(code_tel, 200)
                self.assertEqual(m_tel.call_args.kwargs["vx"], 0.25)
            code_bad_tel, _h, _t = _post("/api/teleop/vel", {"vx": "nan"})
            self.assertEqual(code_bad_tel, 400)

        # 3) Flask strict boolean / locate float validation rejects "false"->True & bad float->502 regressions
        with mock.patch.object(flask_mod.bridge, "set_builtin_voice", return_value={"enabled": False, "success": True}) as m_bv:
            r_str_false = cl.post("/api/builtin_voice", json={"enabled": "false"})
            self.assertEqual(r_str_false.status_code, 200)
            self.assertFalse(m_bv.call_args.kwargs["enabled"])
        r_bad_bv = cl.post("/api/builtin_voice", json={"enabled": "maybe"})
        self.assertEqual(r_bad_bv.status_code, 400)
        r_bad_loc = cl.post("/api/vision/locate", json={"object_name": "chair", "conf_thresh": "not-a-float"})
        self.assertEqual(r_bad_loc.status_code, 400)


if __name__ == "__main__":
    unittest.main()
