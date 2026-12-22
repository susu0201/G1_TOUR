"""Phase 1 targeted verification tests: zero-duplicate TTS, Silero/FSMN-VAD, MC arbiter, 0.72m LiDAR+RGB-D safety."""

from __future__ import annotations

import base64
import importlib.util
import io
import json
import math
import queue
import struct
import sys
import threading
import time
import unittest
import wave
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

try:
    import numpy as np  # type: ignore
except ImportError:
    np = None  # type: ignore

ROOT = Path(__file__).resolve().parents[1]
for p in (
    ROOT / "ros2_ws/src/agibot_x2_hal",
    ROOT / "ros2_ws/src/tour_guide_fsm",
    ROOT / "services/brain_server",
    ROOT / "services/web_console",
):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))


def _encode_wav_pcm16(samples: list[int], sr: int = 16000) -> bytes:
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes(struct.pack(f"<{len(samples)}h", *samples))
    return buf.getvalue()


class _DummyFuture:
    def __init__(self, result: object) -> None:
        self._result = result

    def done(self) -> bool:
        return True

    def result(self) -> object:
        return self._result

    def add_done_callback(self, cb) -> None:
        cb(self)


class TestPhase1ZeroDuplicateTts(unittest.TestCase):
    def test_hal_mutual_exclusion_between_pcm_and_play_tts(self) -> None:
        from agibot_x2_hal.aimdk_x2_hal import AimDKX2HAL

        hal = AimDKX2HAL()
        hal._aimdk_bound = True
        hal._pubs["audio_playback"] = object()
        calls: list[tuple[str, str]] = []

        class _Client:
            def __init__(self, name: str) -> None:
                self._name = name

            def service_is_ready(self) -> bool:
                return True

            def call_async(self, req):
                tid = getattr(req, "trace_id", getattr(getattr(req, "tts_req", None), "trace_id", ""))
                calls.append((self._name, str(tid)))
                return _DummyFuture(SimpleNamespace(response=SimpleNamespace(header=SimpleNamespace(code=0))))

        hal._srvs = {
            "stop_audio": _Client("stop_audio"),
            "stop_tts": _Client("stop_tts"),
            "play_tts": _Client("play_tts"),
            "audio_focus": _Client("audio_focus"),
            "abandon_audio_focus": _Client("abandon_audio_focus"),
        }
        hal._srv_types = {
            "StopAudioPlay": SimpleNamespace(Request=lambda **kw: SimpleNamespace(**kw)),
            "StopTtsTraceId": SimpleNamespace(Request=lambda **kw: SimpleNamespace(**kw)),
            "PlayTts": SimpleNamespace(Request=lambda **kw: SimpleNamespace(**kw)),
            "RequestAudioFocus": SimpleNamespace(Request=lambda **kw: SimpleNamespace(**kw)),
            "AbandonAudioFocus": SimpleNamespace(Request=lambda **kw: SimpleNamespace(**kw)),
        }
        hal._msg_types = {
            "CommonRequest": lambda **kw: SimpleNamespace(**kw),
            "RequestHeader": lambda **kw: SimpleNamespace(**kw),
            "PlayTtsRequest": lambda **kw: SimpleNamespace(**kw),
            "TtsPriorityLevel": lambda **kw: SimpleNamespace(**kw),
            "FocusRequester": lambda **kw: SimpleNamespace(**kw),
        }

        # 1) Turn 1 & Turn 2 onboard PlayTts MUST bump _playback_epoch each time and stop PCM + prior trace_id
        self.assertTrue(hal.play_onboard_tts("你好"))
        ep1 = hal._playback_epoch
        tr1 = hal._active_tts_trace_id
        self.assertGreater(ep1, 0)
        self.assertTrue(tr1.startswith("tg_"))

        time.sleep(0.002)
        self.assertTrue(hal.play_onboard_tts("第二句"))
        ep2 = hal._playback_epoch
        self.assertGreater(ep2, ep1)
        self.assertIn(("stop_audio", ""), calls)
        self.assertIn(("stop_tts", tr1), calls)

        # 2) Enqueueing replacing PCM MUST stop active PlayTts trace_id and hal_audio PCM
        tr2 = hal._active_tts_trace_id
        calls.clear()
        self.assertTrue(hal._enqueue_pcm16k(b"\x01\x00" * 1600, turn_id="turn_pcm", replace=True))
        self.assertIn(("stop_audio", ""), calls)
        self.assertIn(("stop_tts", tr2), calls)
        self.assertEqual(hal._active_tts_trace_id, "")

    def test_state_bridge_blocks_stale_fallback_when_muted_or_preempted(self) -> None:
        from web_console.state_bridge import TourConsoleBridge, _FSM_SPEAKING_TOOLS

        self.assertIn("explain_device", _FSM_SPEAKING_TOOLS)

        bridge = TourConsoleBridge(bridge_mode="standalone", brain_server_url="http://127.0.0.1:18080")
        pub_calls: list[dict] = []
        cmd_calls: list[tuple[str, str]] = []
        fake_ros = SimpleNamespace(
            publish_tts_audio=lambda wav_b64, **kw: pub_calls.append({"wav_b64": wav_b64, **kw}),
            publish_action_cue=lambda **_kw: None,
            call_execute_command=lambda command, **kw: (cmd_calls.append((command, str(kw.get("poi_id", "")))) or {"success": True}),
            stop=lambda: None,
        )
        bridge._ros = fake_ros  # type: ignore[assignment]

        # Simulate mute race: ctx snapshot had speak_on_robot=True, streamed_audio_chunks=0, then robot muted
        turn_seq = bridge._start_interaction_turn()
        ctx = {
            "status": {"muted": False, "paused": False},
            "room_id": "",
            "poi_id": "",
            "audience_level": "standard",
            "speak_on_robot": True,
            "tts_engine_mode": "cosyvoice_stream",
        }
        stream_state = bridge._new_stream_state(turn_seq, "cosyvoice_stream")
        with mock.patch.object(bridge, "get_status", return_value={"muted": True, "paused": False}):
            with mock.patch.object(bridge, "_speak_reply_on_robot_async") as fb_spy:
                bridge._finalize_interaction_turn(
                    brain_resp={"turn_id": "t1", "reply_text": "这是回答。", "tool_calls": []},
                    ctx=ctx,
                    user_text="测试",
                    source="audio",
                    has_image=False,
                    streamed_audio_chunks=0,
                    turn_action_cue_applied=False,
                    stream_state=stream_state,
                )
                fb_spy.assert_not_called()
        self.assertEqual(pub_calls, [])

        # Simulate turn preemption: turn A superseded by turn B -> turn A's late audio_chunk is dropped!
        seq_a = bridge._start_interaction_turn()
        ss_a = bridge._new_stream_state(seq_a, "cosyvoice_stream")
        _seq_b = bridge._start_interaction_turn()
        fake_b64 = base64.b64encode(_encode_wav_pcm16([100, -100] * 400)).decode("ascii")
        bridge._handle_stream_robot_item(
            {"type": "audio_chunk", "turn_id": "tA", "index": 0, "wav_b64": fake_b64},
            speak_on_robot=True,
            stream_state=ss_a,
        )
        self.assertEqual(ss_a["streamed_audio_chunks"], 0)
        self.assertEqual(pub_calls, [])

        # Simulate locomotion tool suppression of speaking gesture on TTS chunks
        seq_c = bridge._start_interaction_turn()
        ss_c = bridge._new_stream_state(seq_c, "cosyvoice_stream")
        with mock.patch.object(bridge, "get_status", return_value={"muted": False, "paused": False}):
            with mock.patch.object(bridge, "_dispatch_tool_calls", return_value=[{"name": "move_relative", "result": {"success": True}}]):
                bridge._handle_stream_robot_item(
                    {"type": "tool_calls", "tool_calls": [{"name": "move_relative", "arguments": {"dx_m": 0.7}}]},
                    speak_on_robot=True,
                    stream_state=ss_c,
                )
                bridge._handle_stream_robot_item(
                    {"type": "audio_chunk", "turn_id": "tC", "index": 0, "wav_b64": fake_b64},
                    speak_on_robot=True,
                    stream_state=ss_c,
                )
        self.assertEqual(len(pub_calls), 1)
        self.assertTrue(pub_calls[0]["suppress_gesture"])


class TestPhase1AudioVadAndEchoGuard(unittest.TestCase):
    def test_silero_vad_onnx_and_echo_stitch_fixes(self) -> None:
        from tour_guide_fsm.silero_vad_onnx import SileroVadOnnx
        from tour_guide_fsm.x2_multimodal_bridge import PlayStateEchoGate, X2MultimodalBridge

        vad = SileroVadOnnx()
        if vad.available and np is not None:
            sil_rep = vad.score_pcm16_16k(b"\x00\x00" * 16000)
            self.assertFalse(sil_rep.is_speech)
            self.assertTrue(sil_rep.used_onnx)

        # PlayStateEchoGate refreshes >25s continuous playback when ref_rms active
        gate = PlayStateEchoGate()
        gate.on_play_state(1, 0.0)
        sp30, healed30 = gate.is_speaker_playing(30.0, 1200.0, use_ref_auto_heal=True)
        self.assertTrue(sp30)
        self.assertFalse(healed30)

        # Echo residual started during playback MUST be dropped on VAD_END unless barge-in verified!
        node = X2MultimodalBridge.__new__(X2MultimodalBridge)
        node._state_lock = threading.Lock()
        node.console_url = "http://127.0.0.1:8090"
        node.allow_barge_in = True
        node.suppress_vqe_during_playback = False
        node.barge_in_min_bytes = 6400
        node.barge_in_min_rms = 340.0
        node.min_speech_bytes = 3200
        node.max_speech_bytes = 320000
        node.vqe_min_rms = 35.0
        node.vqe_stitch_window_s = 0.0
        node.capture_vqe_idle_sec = 10.0
        node.vqe_stale_fallback_sec = 12.0
        node._play_state_gate = PlayStateEchoGate()
        node._play_state_gate.on_play_state(1, 1.0)
        node._capture_vad = SimpleNamespace(reset_speech=lambda: None, noise_floor=20.0)
        node._vqe_streams = {}
        node._last_vqe_stream_id = 0
        node._pcm_buf = bytearray()
        node._pcm_sq_sum = 0.0
        node._pcm_sample_count = 0
        node._in_speech = False
        node._barge_in_sent = False
        node._vqe_started_during_playback = False
        node._audio_worker_busy = False
        node._audio_worker_cooldown_until = 0.0
        node._boost_until = 0.0
        node._last_vqe_hb_ts = 0.0
        node._last_vqe_rx_ts = 0.0
        node._last_ref_active_ts = time.monotonic()
        node._vqe_rx_count = 0
        node._last_capture_layout = (6, 4, 2)
        node._robot_muted = False
        node._robot_paused = False
        node._builtin_voice_active = False
        node.block_mic_when_paused = True
        node._audio_q = queue.Queue(maxsize=4)
        node.vqe_hb_pub = SimpleNamespace(publish=lambda _m: None)
        node.get_logger = lambda: SimpleNamespace(info=lambda *_a: None, warn=lambda *_a: None)

        echo_chunk = struct.pack("<3200h", *([85, -85] * 1600))
        with mock.patch("tour_guide_fsm.x2_multimodal_bridge.String", side_effect=lambda data="": SimpleNamespace(data=data)):
            node._on_processed_audio(SimpleNamespace(stream_id=1, audio_vad_state=SimpleNamespace(value=1), audio_data=echo_chunk))
            self.assertTrue(node._vqe_streams[1]["started_during_playback"])
            node._on_processed_audio(SimpleNamespace(stream_id=1, audio_vad_state=SimpleNamespace(value=3), audio_data=echo_chunk))
        self.assertEqual(node._audio_q.qsize(), 0, "Echo residual rms=85 during playback MUST be dropped")

        # Key compatibility: both min_rms and barge_in_min_rms must update threshold
        node._on_barge_in_config(SimpleNamespace(data=json.dumps({"allow_barge_in": True, "min_rms": 510})))
        self.assertAlmostEqual(node.barge_in_min_rms, 510.0, places=1)
        node._on_barge_in_config(SimpleNamespace(data=json.dumps({"allow_barge_in": True, "barge_in_min_rms": 620, "vqe_stitch_window_s": 0.4})))
        self.assertAlmostEqual(node.barge_in_min_rms, 620.0, places=1)
        self.assertAlmostEqual(node.vqe_stitch_window_s, 0.4, places=2)

    @unittest.skipIf(np is None, "numpy required")
    def test_speech_service_silence_gate_and_separate_locks(self) -> None:
        if not importlib.util.find_spec("fastapi"):
            self.skipTest("fastapi required for speech_service")
        from brain_server.speech_service import SpeechRuntime, preprocess_asr_audio

        quiet_noise = [20, -20] * 4000  # rms ~ 6.1e-4 < 8.0e-4 gate
        wav_in = _encode_wav_pcm16(quiet_noise, sr=16000)
        _wav_out, stats = preprocess_asr_audio(wav_in, suffix=".wav")
        self.assertTrue(stats["is_silence"])
        self.assertFalse(stats["applied"])

        rt = SpeechRuntime()
        self.assertIsNot(rt._asr_lock, rt._tts_lock)
        rt.asr_ready = True
        rt.asr_model = mock.Mock()
        res = rt.transcribe(wav_in)
        self.assertEqual(res["text"], "")
        rt.asr_model.generate.assert_not_called()


class TestPhase1BipedalSafetyAndMcArbiter(unittest.TestCase):
    @unittest.skipIf(np is None, "numpy required")
    def test_072m_brake_self_arm_filter_and_head_depth_fusion(self) -> None:
        from agibot_x2_hal.aimdk_x2_hal import (
            FORWARD_OBSTACLE_BRAKE_M,
            FORWARD_OBSTACLE_SLOWDOWN_M,
            LATERAL_OBSTACLE_BRAKE_M,
            AimDKX2HAL,
        )
        from agibot_x2_hal.lidar_safety import (
            compute_front_obstacle_from_xyz,
            compute_head_depth_front_obstacle_m,
            fuse_front_obstacle_m,
        )

        self.assertAlmostEqual(FORWARD_OBSTACLE_BRAKE_M, 0.72, places=2)
        self.assertAlmostEqual(FORWARD_OBSTACLE_SLOWDOWN_M, 1.35, places=2)
        self.assertAlmostEqual(LATERAL_OBSTACLE_BRAKE_M, 0.45, places=2)

        # Self-arm points inside x=0.18..0.24m must NOT cause false 0.29m emergency stops
        arm_pts = np.array([[0.22, 0.05 * ((i % 3) - 1), 0.85] for i in range(15)], dtype=np.float32)
        self.assertIsNone(compute_front_obstacle_from_xyz(arm_pts))

        # Head depth covers low-height obstacle (600mm -> ~0.58m ahead) invisible to chest LiDAR
        depth_mm = np.full((72, 128), 3500, dtype=np.uint16)
        depth_mm[25:55, 48:80] = 620
        d_obs = compute_head_depth_front_obstacle_m(depth_mm, fx=69.2, fy=69.2, cx=64.0, cy=36.0, rotate_deg=0, stride=2)
        self.assertIsNotNone(d_obs)
        self.assertLess(float(d_obs), 0.72)
        self.assertEqual(fuse_front_obstacle_m(1.40, d_obs), round(float(d_obs), 3))

        # 10 Hz full-res LiDAR takes priority over 2 Hz downsampled stream
        hal = AimDKX2HAL()
        hal.set_locomotion_enabled(True)
        hal._last_full_lidar_mono = time.monotonic()
        with mock.patch("agibot_x2_hal.aimdk_x2_hal._extract_pointcloud2_xyz") as ext_mock:
            hal._on_chest_lidar(SimpleNamespace(), downsampled=True)
            ext_mock.assert_not_called()

    def test_mc_waist_idle_wait_and_post_walk_gesture_settle(self) -> None:
        from agibot_x2_hal.aimdk_x2_hal import AimDKX2HAL, POST_MOTION_GESTURE_SETTLE_S
        from tour_guide_fsm.behavior_tree import TourGuideStateMachine, _parse_move_relative_args
        from tour_guide_fsm.scene_graph import FloorSceneGraph

        self.assertEqual(_parse_move_relative_args({"steps": 2}), (0.7, 0.0))
        self.assertEqual(_parse_move_relative_args({"distance_m": 0.8}), (0.8, 0.0))

        hal = AimDKX2HAL(enable_locomotion=True, enable_gestures=True)
        hal._aimdk_bound = True
        hal._mc_action_desc = "STAND_DEFAULT"
        hal._mc_action_value = 200
        hal._mc_motion_player_state = 2  # PLAYING RM_speak26.csv

        mc_calls: list[int] = []
        poll_cnt = {"n": 0}

        def _fake_enable():
            return True

        hal._enable_motion_input_source = _fake_enable  # type: ignore[method-assign]
        hal._srv_types["SetMcAction"] = SimpleNamespace(Request=lambda **kw: SimpleNamespace(**kw))
        hal._msg_types["McActionCommand"] = lambda **kw: SimpleNamespace(**kw)
        hal._msg_types["McAction"] = lambda value=0: SimpleNamespace(value=value)
        hal._msg_types["RequestHeader"] = lambda **kw: SimpleNamespace(**kw)

        def _fake_set_mc_action(req):
            mc_calls.append(int(req.command.action.value))
            return _DummyFuture(SimpleNamespace(response=SimpleNamespace(header=SimpleNamespace(code=0))))

        hal._srvs["set_mc_action"] = SimpleNamespace(wait_for_service=lambda **_k: True, call_async=_fake_set_mc_action)

        # Simulate WaistOnlyController transitioning PLAYING -> IDLE after 2 checks
        def _spin_sleep(_s: float) -> None:
            poll_cnt["n"] += 1
            if poll_cnt["n"] >= 2:
                hal._mc_motion_player_state = 0

        with mock.patch("agibot_x2_hal.aimdk_x2_hal.time.sleep", side_effect=_spin_sleep):
            ok_prep, reason_prep = hal._prepare_for_locomotion(timeout_s=1.0)
        self.assertTrue(ok_prep, msg=reason_prep)
        self.assertEqual(hal._mc_motion_player_state, 0)
        self.assertIn(300, mc_calls, "Must explicitly request LOCOMOTION_DEFAULT(300) when exiting STAND_DEFAULT")

        # Post-walk 2.2s settle gate suppresses auto speaking gesture right after walk finishes
        hal._last_motion_end_mono = time.monotonic()
        hal._playback_epoch = 5
        hal._playback_active_until_mono = time.monotonic() + 10.
        self.assertFalse(hal._maybe_trigger_speaking_gesture(5))
        hal._last_motion_end_mono = time.monotonic() - (POST_MOTION_GESTURE_SETTLE_S + 0.5)
        hal._mc_action_desc = "STAND_DEFAULT"
        hal._mc_action_value = 200
        with mock.patch.object(hal, "play_gesture", return_value=True) as pg_mock:
            self.assertTrue(hal._maybe_trigger_speaking_gesture(5))
            pg_mock.assert_called_once()

        # Sequence queue pre-check rejects immediately when locomotion is locked
        hal_locked = AimDKX2HAL(enable_locomotion=False, enable_gestures=True)
        sg = FloorSceneGraph.from_yaml(ROOT / "config/floor_scene_graph.yaml")
        fsm = TourGuideStateMachine(hal=hal_locked, scene_graph=sg)
        res_seq = fsm.start_action_sequence([{"name": "move_relative", "arguments": {"dx_m": 0.7}}], blocking=False)
        self.assertFalse(res_seq["success"])
        self.assertEqual(res_seq["reason"], "locomotion_locked_safe_mode")

    def test_prompt_builder_humanoid_identity_and_bare_steps_regex(self) -> None:
        from brain_server.adapters.prompt_builder import build_llm_messages, _extract_explicit_compound_actions
        from brain_server.schemas import BrainRequest

        messages = build_llm_messages(request=BrainRequest(query_text="你是谁"), frames=[], rag_hits=[], scene_ctx="")
        self.assertIn("双足人形机器人", messages[0]["content"])
        tcs = _extract_explicit_compound_actions("走两步", [])
        self.assertEqual(len(tcs), 1)
        self.assertEqual(tcs[0].name, "move_relative")
        self.assertAlmostEqual(float(tcs[0].arguments["dx_m"]), 0.70, places=2)


if __name__ == "__main__":
    unittest.main()
