"""v9 Regression Suite:
1. 1:1 X2 Ultra (lx2501_3_t2d5) soc0/mc.log gesture calibration, motion=6001 random area 21..48,
   strict rclpy logger severity safety, and probe_x2_motions soc0 evidence gating.
2. Multimodal audio bridge VQE publisher-liveness lock + nested brain JSON response & no-cooldown empty/punct handling.
3. Open-vocab clustering, HSV color extraction, English prompt expansion, and dual-path semantic-map + RGB-D navigation.
4. LLM autonomous open-ended decisions and ordered chronological multi-step action sequence + cancellation.
"""

from __future__ import annotations

import importlib.util
import inspect
import io
import json
import sys
import tempfile
import threading
import time
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

REPO_ROOT = Path(__file__).resolve().parents[1]
for p in (
    REPO_ROOT / "services" / "brain_server",
    REPO_ROOT / "services" / "web_console",
    REPO_ROOT / "ros2_ws" / "src" / "agibot_x2_hal",
    REPO_ROOT / "ros2_ws" / "src" / "tour_guide_fsm",
    REPO_ROOT / "scripts",
):
    sp = str(p)
    if sp not in sys.path:
        sys.path.insert(0, sp)


class _StrictRclpyLogger:
    """Simulates ROS 2 Humble rclpy behavior: raising ValueError if the same source line switches severity."""

    def __init__(self) -> None:
        self._line_severity: dict[tuple[str, int], str] = {}
        self.records: list[tuple[str, str]] = []

    def _log(self, sev: str, msg: str) -> None:
        frame = inspect.stack()[2]
        key = (frame.filename, frame.lineno)
        prev = self._line_severity.get(key)
        if prev is not None and prev != sev:
            raise ValueError("Logger severity cannot be changed between calls.")
        self._line_severity[key] = sev
        self.records.append((sev, msg))

    def info(self, msg: str) -> None:
        self._log("info", str(msg))

    def warn(self, msg: str) -> None:
        self._log("warn", str(msg))

    def error(self, msg: str) -> None:
        self._log("error", str(msg))


class TestV9GesturesAndProber(unittest.TestCase):
    def test_soc0_calibrated_gestures_and_uninstalled_removed(self) -> None:
        from agibot_x2_hal.gesture_catalog import (
            GESTURE_PRESET_MAP,
            PRESET_GESTURES,
            SPEAKING_RANDOM_AREAS,
            SPEAKING_RANDOM_MOTION_ID,
            resolve_gesture_id,
        )
        from brain_server.action_catalog import TOOL_GESTURE_IDS

        expected_pairs = {
            "wave_welcome": (2, 1002),
            "raise_hand": (2, 1001),
            "shake_hand": (2, 1003),
            "flying_kiss": (2, 1004),
            "like": (2, 1005),
            "ye": (2, 1006),
            "heart": (2, 1007),
            "high_five": (3, 1008),
            "fist_bump": (2, 1009),
            "salute": (2, 1013),
            "dance_1": (11, 2003),
            "bow_farewell": (11, 3001),
            "gentle_yield": (11, 3007),
            "cheer": (11, 3011),
            "clap": (11, 3017),
            "sympathy": (11, 3018),
            "scratch_head": (11, 3024),
            "zuoyi": (11, 3027),
            "nod": (11, 3028),
            "shake_head": (11, 3038),
        }
        for gid, pair in expected_pairs.items():
            self.assertEqual(GESTURE_PRESET_MAP.get(gid), pair, f"Mismatch for {gid}")

        self.assertEqual(SPEAKING_RANDOM_MOTION_ID, 6001)
        self.assertEqual(SPEAKING_RANDOM_AREAS, tuple(range(21, 49)))
        self.assertEqual(GESTURE_PRESET_MAP["speak"][1], 6001)
        self.assertEqual(GESTURE_PRESET_MAP["present_right_open"][1], 6001)

        # Uninstalled firmware motion IDs must never appear in UI presets or LLM tool enums
        dead_motions = {3002, 3003, 3006, 3008, 3009, 3010, 3012, 3013, 3014, 3015, 3016, 3019, 2001, 2002, 4001, 4002}
        ui_motions = {int(g["motion_id"]) for g in PRESET_GESTURES}
        self.assertEqual(ui_motions & dead_motions, set())
        self.assertNotIn("photo_triple", TOOL_GESTURE_IDS)
        self.assertNotIn("sad_gesture", TOOL_GESTURE_IDS)
        self.assertEqual(resolve_gesture_id("拍照"), "ye")
        self.assertEqual(resolve_gesture_id("安慰"), "sympathy")
        self.assertEqual(resolve_gesture_id("作揖"), "zuoyi")

    def test_speaking_6001_non_repeating_area_and_strict_rclpy_logger(self) -> None:
        from agibot_x2_hal.aimdk_x2_hal import AimDKX2HAL

        hal = AimDKX2HAL(enable_gestures=True, gesture_cooldown_s=0.0)
        hal._aimdk_bound = True
        hal._mc_action_desc = "STAND_DEFAULT"
        hal._mc_action_value = 200
        hal._mc_fsm_state = 4
        strict_logger = _StrictRclpyLogger()
        hal.node = SimpleNamespace(
            get_logger=lambda: strict_logger,
            get_clock=lambda: SimpleNamespace(now=lambda: SimpleNamespace(to_msg=lambda: SimpleNamespace(sec=1, nanosec=0))),
        )

        sent_pairs: list[tuple[int, int]] = []
        done_cbs: list[tuple[object, object]] = []

        class _FakeClient:
            def service_is_ready(self) -> bool:
                return True

            def call_async(self, req: object) -> object:
                if hasattr(req, "area") and hasattr(req, "motion"):
                    sent_pairs.append((int(req.area.value), int(req.motion.value)))  # type: ignore[attr-defined]
                fut = SimpleNamespace()
                fut.add_done_callback = lambda cb: done_cbs.append((cb, fut))  # type: ignore[attr-defined]
                return fut

        hal._srv_types["SetMcPresetMotion"] = SimpleNamespace(
            Request=lambda **kw: SimpleNamespace(**kw)
        )
        hal._srv_types["PlayEmoji"] = SimpleNamespace(Request=lambda **kw: SimpleNamespace(**kw))
        hal._msg_types["RequestHeader"] = lambda **kw: SimpleNamespace(**kw)
        hal._msg_types["CommonRequest"] = lambda **kw: SimpleNamespace(**kw)
        hal._msg_types["McControlArea"] = lambda value=0: SimpleNamespace(value=value)
        hal._msg_types["McPresetMotion"] = lambda value=0: SimpleNamespace(value=value)
        hal._srvs["set_preset_motion"] = _FakeClient()
        hal._srvs["play_emoji"] = _FakeClient()

        areas_seen: list[int] = []
        for _ in range(5):
            ok = hal.play_gesture("speak", force_interrupt=True, explicit=False)
            self.assertTrue(ok)
            self.assertEqual(sent_pairs[-1][1], 6001)
            self.assertTrue(21 <= sent_pairs[-1][0] <= 48)
            areas_seen.append(sent_pairs[-1][0])
        for i in range(1, len(areas_seen)):
            self.assertNotEqual(areas_seen[i], areas_seen[i - 1], "Consecutive speak calls should avoid repeating the same area")

        # Exercise strict rclpy logger switching between info (ok) and warn (error) across callbacks
        # 1) _dispatch_preset_motion_rpc callback: error triggers fallback, then success finishes
        cb0, fut0 = done_cbs[0]
        fut0.result = lambda: SimpleNamespace(
            response=SimpleNamespace(task_id=10, header=SimpleNamespace(code=1, message="fail"), state=SimpleNamespace(value=2))
        )
        cb0(fut0)  # type: ignore[misc]
        self.assertEqual(len(sent_pairs), 5, 'A superseded RPC must never start a new gesture')
        current_cb, current_fut = done_cbs[-1]
        current_fut.result = fut0.result
        current_cb(current_fut)
        self.assertGreater(len(sent_pairs), 5, "Fallback area should be dispatched after error without ValueError")
        last_cb, last_fut = done_cbs[-1]
        last_fut.result = lambda: SimpleNamespace(
            response=SimpleNamespace(task_id=11, header=SimpleNamespace(code=0, message="ok"), state=SimpleNamespace(value=400))
        )
        last_cb(last_fut)  # type: ignore[misc]

        # 2) PlayEmoji ok then err under strict logger
        self.assertTrue(hal.set_head_expression("happy"))
        self.assertTrue(hal.set_head_expression("thinking"))
        emo_cbs = [pair for pair in done_cbs if hasattr(pair[1], "result") is False or pair[1] not in (fut0, last_fut)]
        # Last 2 added callbacks belong to play_emoji calls
        ec1, ef1 = done_cbs[-2]
        ef1.result = lambda: SimpleNamespace(success=True, message="ok", header=SimpleNamespace(code=0))
        ec1(ef1)  # type: ignore[misc]
        ec2, ef2 = done_cbs[-1]
        ef2.result = lambda: SimpleNamespace(success=False, message="busy", header=SimpleNamespace(code=2))
        ec2(ef2)  # type: ignore[misc]

        # 3) _set_mc_input_source_action ok then err under strict logger
        hal._srv_types["SetMcInputSource"] = SimpleNamespace(Request=lambda **kw: SimpleNamespace(**kw))
        hal._msg_types["McInputAction"] = lambda value=0: SimpleNamespace(value=value)
        hal._msg_types["McInputSource"] = lambda **kw: SimpleNamespace(**kw)
        hal._srvs["set_mc_input_source"] = SimpleNamespace()
        hal._call_service_sync = lambda *_a, **_kw: SimpleNamespace(code=0, state=SimpleNamespace(value=0), message="ok")
        self.assertTrue(hal._set_mc_input_source_action(100))
        hal._call_service_sync = lambda *_a, **_kw: SimpleNamespace(code=5, state=SimpleNamespace(value=2), message="rej")
        self.assertFalse(hal._set_mc_input_source_action(100))

    def test_probe_x2_motions_soc0_miner_and_no_evidence_refusal(self) -> None:
        spec = importlib.util.spec_from_file_location("probe_x2_motions", str(REPO_ROOT / "scripts/probe_x2_motions.py"))
        assert spec and spec.loader
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)

        with tempfile.TemporaryDirectory() as td:
            log_file = Path(td) / "mc.log"
            log_file.write_text(
                "\n".join(
                    [
                        "SetMcPresetMotion request motion=1005 area=2",
                        "[AniPlayer] playing SM_right_like.csv",
                        "SetMcPresetMotion request motion=3002 area=2",
                        "[AniPlayer] Animation path cannot be found!!!",
                        "SetMcPresetMotion request motion=6001 area=24",
                        "[AniPlayer] playing RM_speak24.csv",
                        "SetMcPresetMotion request motion=3028 area=11",
                        "[AniPlayer] playing NM_nod.csv",
                    ]
                ),
                encoding="utf-8",
            )
            ev = mod.mine_soc0_mc_logs(str(log_file))
            self.assertIn([1005, 2], ev["verified_pairs"])
            self.assertIn([6001, 24], ev["verified_pairs"])
            self.assertIn([3028, 11], ev["verified_pairs"])
            self.assertIn([3002, 2], ev["failed_pairs"])
            self.assertNotIn([3002, 2], ev["verified_pairs"])

            wl = mod.build_verified_whitelist(REPO_ROOT / "config/robot_actions.yaml", [], {}, soc0_evidence=ev)
            self.assertTrue(wl["has_probe_evidence"])
            self.assertIn("like", wl["verified_gesture_ids"])
            self.assertIn("nod", wl["verified_gesture_ids"])
            self.assertIn("present_right_open", wl["verified_gesture_ids"])

            # Refuse overwriting when neither ROS2 nor soc0 evidence exists
            out_wl = Path(td) / "out_verified.yaml"
            out_wl.write_text("keep_me: true\n", encoding="utf-8")
            with (
                patch.object(mod, "_inspect_filesystem_assets", return_value={"motion_list_yamls": [], "animation_csv_count": 0, "animation_csv_sample": []}),
                patch.object(mod, "mine_soc0_mc_logs", return_value={"log_files_scanned": 0, "verified_pairs": [], "failed_pairs": [], "verified_csvs": []}),
                patch.object(mod, "_query_ros2_readonly", return_value={"ros2_ok": False, "motions": [], "mc_state": None, "error": "none"}),
            ):
                rc = mod.main(["--write-verified", str(out_wl)])
                self.assertEqual(rc, 0)
                self.assertEqual(out_wl.read_text(encoding="utf-8"), "keep_me: true\n")


class TestV9AudioVqeAndResponseParsing(unittest.TestCase):
    def test_vqe_stays_locked_during_long_silence_when_publisher_alive(self) -> None:
        from tour_guide_fsm.x2_multimodal_bridge import CaptureAudioVad, PlayStateEchoGate, X2MultimodalBridge

        node = X2MultimodalBridge.__new__(X2MultimodalBridge)
        node.console_url = "http://127.0.0.1:8090"
        node.block_mic_when_paused = False
        node._robot_muted = False
        node._robot_paused = False
        node.enable_capture_fallback = True
        node.prefer_vqe_when_publisher_alive = True
        node.capture_vqe_idle_sec = 10.0
        node._vqe_topic = "/agent/process_audio_output"
        node._vqe_pub_count_cached = 0
        node._vqe_pub_check_ts = -1e9
        node._force_capture_vad = False
        node._play_state_gate = PlayStateEchoGate(max_playing_sec=25.0)
        node._capture_vad = CaptureAudioVad()
        node._state_lock = threading.Lock()
        node._audio_worker_busy = False
        node._audio_worker_cooldown_until = 0.0
        node._last_vqe_rx_ts = 10.0  # 90s idle (> capture_vqe_idle_sec=10s)
        node._last_vqe_hb_ts = 0.0
        node._last_vqe_stream_id = 1
        node._vqe_rx_count = 5
        node._capture_pkts_rx = 0
        node._last_capture_layout = None
        node._layout_changed_ts = 95.0
        node._layout_early_diag_logged = 2
        node._last_capture_diag_ts = 99.0
        node._last_diag_pkts = 0
        node._diag_max_mic_rms = 0.0
        node._diag_max_ref_rms = 0.0
        node._diag_max_ch0_rms = 0.0
        node._diag_max_ch1_rms = 0.0
        node._last_ref_active_ts = 0.0
        node._boost_until = 0.0
        node._capture_locked_mic_idx = 0
        node._audio_q = __import__("queue").Queue(maxsize=4)
        hbs: list[str] = []
        node.vqe_hb_pub = SimpleNamespace(publish=lambda msg: hbs.append(msg.data))
        node.get_logger = lambda: SimpleNamespace(info=lambda *_a: None, warn=lambda *_a: None)

        pub_alive = [1]
        node.count_publishers = lambda _topic: pub_alive[0]

        import struct

        loud_pkt = struct.pack("<" + "h" * (480 * 6), *([900, 0, 0, 0, 0, 0] * 480))
        msg = SimpleNamespace(
            data=SimpleNamespace(data=loud_pkt),
            info=SimpleNamespace(channels=6, sample_rate=16000),
            mic_channels=4,
            ref_channels=2,
        )

        with (
            patch("tour_guide_fsm.x2_multimodal_bridge.String", side_effect=lambda data="": SimpleNamespace(data=data)),
            patch("tour_guide_fsm.x2_multimodal_bridge.time.monotonic", return_value=100.0),
        ):
            for _ in range(12):
                node._on_audio_capture(msg)
            self.assertEqual(node._audio_q.qsize(), 0, "Should NOT trigger capture_vad while LocalVQE publisher is alive")
            self.assertFalse(node._capture_vad.is_speaking)
            self.assertTrue(any('"vqe_primary"' in h for h in hbs))

            # If official VQE publisher actually disappears, fallback engages after idle window
            pub_alive[0] = 0
            node._vqe_pub_check_ts = -1e9
            node._capture_vad.feed = lambda *_a, **_kw: b"\x01\x00" * 1600  # type: ignore[method-assign]
            node._on_audio_capture(msg)
            self.assertEqual(node._audio_q.qsize(), 1)

    def test_parse_interact_response_nested_brain_and_empty_punct_no_cooldown(self) -> None:
        from tour_guide_fsm.x2_multimodal_bridge import _is_empty_or_punct_transcript, _parse_interact_response

        self.assertTrue(_is_empty_or_punct_transcript("。"))
        self.assertTrue(_is_empty_or_punct_transcript("  ？！ "))
        self.assertFalse(_is_empty_or_punct_transcript("介绍一下机械臂"))

        tx, rep, is_empty = _parse_interact_response(
            {"brain": {"transcript": "挥挥手。", "reply_text": "好的，这就为您挥手。", "metadata": {}}, "status": {}}
        )
        self.assertEqual(tx, "挥挥手。")
        self.assertIn("挥手", rep)
        self.assertFalse(is_empty)

        tx2, _rep2, is_empty2 = _parse_interact_response(
            {"brain": {"transcript": "。", "reply_text": "", "metadata": {"empty_transcript": True}}}
        )
        self.assertEqual(tx2, "。")
        self.assertTrue(is_empty2)


class TestV9OpenVocabAndDualPathNav(unittest.TestCase):
    def test_discovery_color_clustering_and_semantic_nav_dual_path(self) -> None:
        from brain_server.vision_detector import expand_object_prompts
        from web_console.object_discovery import MappingObjectDiscoveryManager
        from web_console.state_bridge import TourConsoleBridge

        prompts_orange, _ = expand_object_prompts("橙色柜子")
        prompts_green, _ = expand_object_prompts("绿色幕布")
        self.assertTrue(any("orange" in p and "cabinet" in p for p in prompts_orange), f"got {prompts_orange}")
        self.assertTrue(any("green" in p and ("curtain" in p or "screen" in p) for p in prompts_green), f"got {prompts_green}")

        # Synthesize JPEG containing a vibrant orange box at [100, 100, 300, 300]
        jpg_bytes = b""
        if importlib.util.find_spec("cv2") and importlib.util.find_spec("numpy"):
            import cv2  # type: ignore
            import numpy as np  # type: ignore

            img = np.zeros((400, 500, 3), dtype=np.uint8)
            img[100:300, 100:300] = (0, 140, 255)  # BGR bright orange
            ok, enc = cv2.imencode(".jpg", img)
            self.assertTrue(ok)
            jpg_bytes = enc.tobytes()

        mgr = MappingObjectDiscoveryManager(detector_url="http://127.0.0.1:8120")
        # Duplicate cabinet/locker detections near each other must merge into 1 cluster
        mgr.ingest_detections(
            [
                {"label": "cabinet", "conf": 0.78, "bbox_xyxy": [100, 100, 300, 300], "world_x": 4.2, "world_y": -1.5},
                {"label": "locker", "conf": 0.61, "bbox_xyxy": [110, 105, 295, 295], "world_x": 4.3, "world_y": -1.6},
            ],
            robot_pose=(0.0, 0.0, 0.0),
            image_size=(500, 400),
            raw_jpeg_bytes=jpg_bytes,
            thumbnail_b64="dGVzdA==",
        )
        objs = mgr.list_objects()
        self.assertEqual(len(objs), 1)
        if jpg_bytes:
            self.assertEqual(objs[0]["color"], "orange")
            self.assertEqual(objs[0]["color_cn"], "橙色")
        self.assertEqual(objs[0]["bbox_xyxy"], [100.0, 100.0, 300.0, 300.0])

        # Semantic query matching
        hit = mgr.match_semantic_target("橙色柜子" if jpg_bytes else "柜子")
        self.assertIsNotNone(hit)
        assert hit is not None
        self.assertAlmostEqual(hit["world_x"], 4.2, delta=0.2)
        if jpg_bytes:
            self.assertIsNone(mgr.match_semantic_target("蓝色柜子"))

        # Dual-path StateBridge verification:
        # Approximate discovery coordinates are never a navigation target.
        bridge = TourConsoleBridge(bridge_mode="standalone", brain_server_url="http://127.0.0.1:18080")
        bridge.slam_monitor.object_discovery.load_list(mgr.export_list())
        # Ensure label explicitly carries color if cv2 isn't installed in a minimal env
        if not jpg_bytes:
            bridge.slam_monitor.object_discovery._objects[0]["color"] = "orange"
            bridge.slam_monitor.object_discovery._objects[0]["color_cn"] = "橙色"

        with patch.object(bridge, "locate_object", side_effect=AssertionError("Path 1 should NOT call live locate_object")):
            res_p1 = bridge._dispatch_tool_calls([{"name": "approach_object", "arguments": {"object_name": "橙色柜子"}}])
        self.assertFalse(res_p1[0]["result"]["success"])
        self.assertIn('估距', res_p1[0]['result']['message'])
        self.assertNotEqual(bridge.fsm.ctx.state, 'NAVIGATING')

        # Path 2: unmapped target falls back to live locate_object with expanded English prompt_en
        captured_locate: list[dict] = []

        def _fake_locate(obj_name: str, conf_thresh: float = 0.25, image_b64: str = "", prompt_en: str = ""):
            captured_locate.append({"object_name": obj_name, "prompt_en": prompt_en})
            return {"found": True, "depth_valid": True, "distance_m": 1.6, "bearing_deg": 5.0, "canonical_label": obj_name}

        bridge.fsm.set_locomotion_enabled(True)
        with patch.object(bridge, "locate_object", side_effect=_fake_locate):
            res_p2 = bridge._dispatch_tool_calls([{"name": "approach_object", "arguments": {"object_name": "绿色幕布"}}])
        self.assertTrue(captured_locate)
        self.assertIn("green", captured_locate[0]["prompt_en"].lower())
        self.assertTrue(res_p2[0]["result"]["success"])


class TestV9LlmAutonomyAndSequentialActions(unittest.TestCase):
    def test_autonomous_open_ended_decision_and_chronological_compound(self) -> None:
        from brain_server.adapters.prompt_builder import _extract_explicit_compound_actions

        seq = _extract_explicit_compound_actions("先左转30度，再往前走1米，然后挥手微笑", [])
        self.assertEqual(
            [tc.name for tc in seq],
            ["turn_body", "move_relative", "play_gesture", "set_expression"],
        )
        self.assertEqual(seq[0].arguments["angle_deg"], 30.0)
        self.assertEqual(seq[1].arguments["dx_m"], 1.0)
        self.assertEqual(seq[2].arguments["gesture_id"], "wave_welcome")
        self.assertEqual(seq[3].arguments["expression_id"], "happy")

        # Open-ended expression/gesture picks autonomous verified ID avoiding last used
        open_expr = _extract_explicit_compound_actions("换个表情", [], telemetry={"last_expression_id": "happy"})
        self.assertEqual(len(open_expr), 1)
        self.assertEqual(open_expr[0].name, "set_expression")
        self.assertNotEqual(open_expr[0].arguments["expression_id"], "happy")

        open_gest = _extract_explicit_compound_actions("随便来做个动作", [], telemetry={"last_gesture_id": "wave_welcome"})
        self.assertEqual(len(open_gest), 1)
        self.assertEqual(open_gest[0].name, "play_gesture")
        self.assertNotEqual(open_gest[0].arguments["gesture_id"], "wave_welcome")

        go_obj = _extract_explicit_compound_actions("前往橙色柜子", [])
        self.assertEqual(len(go_obj), 1)
        self.assertEqual(go_obj[0].name, "approach_object")
        self.assertIn("orange", go_obj[0].arguments.get("prompt_en", "").lower())

    def test_fsm_sequential_execution_order_and_estop_abort(self) -> None:
        from agibot_x2_hal.mock_hal import MockX2HAL
        from tour_guide_fsm.behavior_tree import TourGuideStateMachine
        from tour_guide_fsm.scene_graph import FloorSceneGraph

        hal = MockX2HAL()
        hal.set_locomotion_enabled(True)
        hal.set_gestures_enabled(True)
        fsm = TourGuideStateMachine(
            hal=hal,
            scene_graph=FloorSceneGraph.from_yaml(REPO_ROOT / "config" / "floor_scene_graph.yaml"),
        )

        order_log: list[str] = []
        orig_turn = hal.turn_body
        orig_move = hal.move_relative
        orig_gest = hal.play_gesture
        orig_expr = hal.set_head_expression

        def _turn(deg: float, blocking: bool = False):
            order_log.append("turn_start")
            time.sleep(0.03)
            res = orig_turn(deg, blocking=blocking)
            order_log.append("turn_done")
            return res

        def _move(dx: float, dy: float = 0.0, blocking: bool = False):
            order_log.append("move_start")
            time.sleep(0.03)
            res = orig_move(dx, dy, blocking=blocking)
            order_log.append("move_done")
            return res

        def _gest(gid: str, **kw):
            order_log.append("gest")
            return orig_gest(gid, **kw)

        def _expr(eid: str, **kw):
            order_log.append("expr")
            return orig_expr(eid, **kw)

        hal.turn_body = _turn  # type: ignore[method-assign]
        hal.move_relative = _move  # type: ignore[method-assign]
        hal.play_gesture = _gest  # type: ignore[method-assign]
        hal.set_head_expression = _expr  # type: ignore[method-assign]

        steps = [
            {"name": "turn_body", "arguments": {"angle_deg": 30}},
            {"name": "move_relative", "arguments": {"dx_m": 0.4}},
            {"name": "play_gesture", "arguments": {"gesture_id": "wave_welcome"}},
            {"name": "set_expression", "arguments": {"expression_id": "happy"}},
        ]
        res = fsm.start_action_sequence(steps, blocking=True)
        self.assertTrue(res["success"])
        self.assertEqual(order_log, ["turn_start", "turn_done", "move_start", "move_done", "gest", "expr"])

        # Mid-sequence emergency_stop / cancellation must abort remaining steps immediately
        order_log.clear()
        started_turn = threading.Event()

        def _slow_turn(deg: float, blocking: bool = False):
            order_log.append("slow_turn_start")
            started_turn.set()
            time.sleep(0.15)
            return orig_turn(deg, blocking=blocking)

        hal.turn_body = _slow_turn  # type: ignore[method-assign]
        fsm.start_action_sequence(steps, blocking=False)
        self.assertTrue(started_turn.wait(timeout=1.0))
        hal.emergency_stop("test_abort")
        fsm.cancel_action_sequence("estop")
        final_st = fsm.wait_for_sequence(timeout_s=2.0)
        self.assertFalse(final_st["running"])
        self.assertNotIn("move_start", order_log)
        self.assertNotIn("gest", order_log)


if __name__ == "__main__":
    unittest.main()
