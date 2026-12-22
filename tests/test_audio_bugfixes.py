"""Regression tests for onboard audio cutoff fixes, built-in voice NFS permissions, and TTS consistency."""

from __future__ import annotations

import base64
import importlib.util
import io
import json
import os
import struct
import sys
import tempfile
import unittest
import wave
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
for p in (
    ROOT / "ros2_ws/src/agibot_x2_hal",
    ROOT / "ros2_ws/src/tour_guide_fsm",
    ROOT / "services/brain_server",
    ROOT / "services/web_console",
):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from agibot_x2_hal.agent_voice_ctl import _ensure_agent_config_writable, _write_agent_config_run_mode
from agibot_x2_hal.aimdk_x2_hal import AimDKX2HAL
from tour_guide_fsm.x2_multimodal_bridge import (
    CaptureAudioVad,
    PlayStateEchoGate,
    _maybe_downscale_jpeg,
    _pcm16_rms,
    _resolve_capture_layout,
    extract_capture_mic_and_ref,
    extract_outer_2ch_channels,
    normalize_utterance_pcm16,
)
from web_console.state_bridge import TourConsoleBridge


def _make_wav_b64(samples: int = 1600, sample_rate: int = 16000) -> str:
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        wf.writeframes(b"\x01\x00" * samples)
    return base64.b64encode(buf.getvalue()).decode("ascii")


class _FakeResponse:
    def __init__(self, lines: list[bytes]) -> None:
        self._lines = lines

    def __enter__(self) -> "_FakeResponse":
        return self

    def __exit__(self, *args: object) -> None:
        return None

    def __iter__(self):
        return iter(self._lines)


class TestAudioBugfixes(unittest.TestCase):
    def test_stream_brain_tts_preserves_epoch_across_all_chunks(self) -> None:
        hal = AimDKX2HAL(brain_server_url="http://127.0.0.1:8100")
        hal._aimdk_bound = True
        hal._pubs["audio_playback"] = object()
        hal._playback_epoch = 7
        hal._active_turn_id = "hal_7"

        wav_b64 = _make_wav_b64()
        ndjson_lines = [
            json.dumps({"type": "audio_chunk", "index": 0, "wav_b64": wav_b64}).encode("utf-8") + b"\n",
            json.dumps({"type": "audio_chunk", "index": 1, "wav_b64": wav_b64}).encode("utf-8") + b"\n",
            json.dumps({"type": "audio_chunk", "index": 2, "wav_b64": wav_b64}).encode("utf-8") + b"\n",
            json.dumps({"type": "done", "is_final": True, "total_chunks": 3}).encode("utf-8") + b"\n",
        ]

        with (
            mock.patch.object(hal, "_ensure_audio_worker"),
            mock.patch("urllib.request.urlopen", return_value=_FakeResponse(ndjson_lines)),
        ):
            ok = hal._stream_brain_tts_to_queue("测试三句话完整播报。", turn_id="hal_7", start_epoch=7)

        self.assertTrue(ok)
        self.assertEqual(hal._playback_epoch, 7)
        self.assertEqual(hal._audio_queue.qsize(), 3)
        queued_epochs = []
        queued_turns = []
        while not hal._audio_queue.empty():
            ep, tid, _pcm = hal._audio_queue.get_nowait()
            queued_epochs.append(ep)
            queued_turns.append(tid)
        self.assertEqual(queued_epochs, [7, 7, 7])
        self.assertEqual(queued_turns, ["hal_7", "hal_7", "hal_7"])

    def test_interact_audio_does_not_publish_post_stream_interrupt(self) -> None:
        bridge = TourConsoleBridge()
        fake_ros = mock.MagicMock()
        fake_ros.get_status.return_value = {
            "state": "IDLE",
            "muted": False,
            "current_room_id": "1801",
            "current_poi_id": "",
            "target_room_id": "",
            "audience_level": "standard",
            "is_real_robot": True,
            "vision_frames_available": False,
        }
        fake_ros._lock = bridge._dialogue_lock
        fake_ros._hal_telemetry = {"backend": "aimdk_x2_hal"}
        bridge._ros = fake_ros

        def _fake_post_ndjson(_url: str, on_item, **_kwargs):
            on_item({"type": "audio_chunk", "index": 0, "turn_id": "turn_1", "wav_b64": "QUFB"})
            on_item({"type": "audio_chunk", "index": 1, "turn_id": "turn_1", "wav_b64": "QkJC"})
            resp = {
                "turn_id": "turn_1",
                "transcript": "今天天气怎么样",
                "reply_text": "今天实验室运行正常，欢迎继续参观。",
                "grounded": True,
                "confidence": 0.95,
                "citations": [],
                "tool_calls": [],
                "metadata": {},
                "latency_ms": 120.0,
            }
            on_item({"type": "final", "turn_id": "turn_1", "response": resp})
            return resp

        with mock.patch("web_console.state_bridge._http_post_ndjson", side_effect=_fake_post_ndjson):
            out = bridge.interact_audio(b"RIFF\x00\x00\x00\x00WAVEfmt ", attach_recent_frames=False)

        self.assertEqual(out["brain"]["transcript"], "今天天气怎么样")
        self.assertEqual(fake_ros.publish_tts_audio.call_count, 2)
        self.assertTrue(fake_ros.publish_tts_audio.call_args_list[0].kwargs["replace"])
        self.assertFalse(fake_ros.publish_tts_audio.call_args_list[1].kwargs["replace"])
        fake_ros.publish_interrupt.assert_not_called()
        bridge._ros = None

    def test_pcm16_rms_discriminates_silence_and_speech(self) -> None:
        silence = b"\x00\x00" * 1600
        loud = struct.pack("<1600h", *([2000, -2000] * 800))
        self.assertEqual(_pcm16_rms(silence), 0.0)
        self.assertGreater(_pcm16_rms(loud), 1500.0)

    def test_stream_interact_calls_suppress_speak_right_before_tool_dispatch(self) -> None:
        bridge = TourConsoleBridge()
        fake_ros = mock.MagicMock()
        fake_ros.get_status.return_value = {
            "state": "IDLE",
            "muted": False,
            "current_room_id": "1801",
            "current_poi_id": "",
            "target_room_id": "",
            "audience_level": "standard",
            "is_real_robot": True,
            "vision_frames_available": False,
        }
        fake_ros._lock = bridge._dialogue_lock
        fake_ros._hal_telemetry = {"backend": "aimdk_x2_hal"}
        call_order: list[str] = []

        def _pub_tts(*args, **kwargs):
            call_order.append(f"publish_tts:{kwargs.get('chunk_index')}")

        def _exec_cmd(*args, **kwargs):
            cmd_name = kwargs.get("command") or (args[0] if args else "")
            call_order.append(f"cmd:{cmd_name}")
            return {"success": True, "state": "EXPLAINING", "message": "ok"}

        fake_ros.publish_tts_audio.side_effect = _pub_tts
        fake_ros.call_execute_command.side_effect = _exec_cmd
        bridge._ros = fake_ros

        fake_events = [
            {"type": "audio_chunk", "index": 0, "turn_id": "turn_exp", "wav_b64": "QUFB"},
            {"type": "audio_chunk", "index": 1, "turn_id": "turn_exp", "wav_b64": "QkJC"},
            {
                "type": "final",
                "turn_id": "turn_exp",
                "response": {
                    "turn_id": "turn_exp",
                    "reply_text": "现在为您介绍 1803 的视触觉灵巧手。",
                    "grounded": True,
                    "confidence": 0.95,
                    "citations": [],
                    "tool_calls": [{"name": "explain_device", "arguments": {"poi_id": "poi_1803_dexterous_hand"}}],
                    "metadata": {},
                    "latency_ms": 5000.0,
                },
            },
        ]

        with (
            mock.patch.dict(os.environ, {"X2_SPEAK_TEXT_REPLIES": "1"}),
            mock.patch("web_console.state_bridge._iter_post_ndjson", return_value=iter(fake_events)),
        ):
            out_events = list(bridge.stream_interact_text_ndjson("请正式讲解 1803 的视触觉灵巧手"))

        self.assertGreaterEqual(len(out_events), 3)
        self.assertEqual(
            call_order,
            ["publish_tts:0", "publish_tts:1", "cmd:suppress_speak", "cmd:explain_device"],
        )
        bridge._ros = None

    def test_capture_audio_vad_triggers_on_speech_and_blocks_speaker_echo(self) -> None:
        # Build synthetic 6-ch interleaved frames (4 mic + 2 ref @ 16kHz, 480 samples = 30ms/pkt)
        def _pkt(mic_amp: int, ref_amp: int) -> bytes:
            vals = []
            for s in range(480):
                m = mic_amp if (s % 2 == 0) else -mic_amp
                r = ref_amp if (s % 2 == 0) else -ref_amp
                vals.extend((m, m // 2, m // 2, m // 3, r, r))
            return struct.pack("<" + "h" * len(vals), *vals)

        quiet_pkt = _pkt(45, 0)
        mic_pcm, mic_rms, ref_rms = extract_capture_mic_and_ref(quiet_pkt)
        self.assertEqual(len(mic_pcm), 960)
        self.assertAlmostEqual(mic_rms, 45.0, delta=2.0)
        self.assertAlmostEqual(ref_rms, 0.0, delta=0.5)

        vad = CaptureAudioVad()
        t = 10.0
        # 1. Quiet room should not trigger
        for _ in range(15):
            t += 0.03
            self.assertIsNone(vad.feed(mic_pcm, mic_rms, ref_rms, t))
        self.assertFalse(vad.is_speaking)

        # 2. Loud mic while speaker reference is active MUST be blocked (no self-echo!)
        echo_pkt = _pkt(1200, 500)
        echo_mic, echo_mic_rms, echo_ref_rms = extract_capture_mic_and_ref(echo_pkt)
        self.assertGreater(echo_ref_rms, 400.0)
        for _ in range(25):
            t += 0.03
            self.assertIsNone(vad.feed(echo_mic, echo_mic_rms, echo_ref_rms, t))
        self.assertFalse(vad.is_speaking)
        # Continue quiet past ref_tail_sec so speaker tail expires cleanly
        for _ in range(25):
            t += 0.03
            self.assertIsNone(vad.feed(mic_pcm, mic_rms, ref_rms, t))

        # 3. Genuine speech burst (800 RMS for 0.6s) followed by 0.72s silence -> captures utterance
        speech_pkt = _pkt(800, 0)
        sp_mic, sp_rms, sp_ref_rms = extract_capture_mic_and_ref(speech_pkt)
        captured = None
        for _ in range(20):
            t += 0.03
            res = vad.feed(sp_mic, sp_rms, sp_ref_rms, t)
            if res is not None:
                captured = res
        self.assertTrue(vad.is_speaking)
        for _ in range(25):
            t += 0.03
            res = vad.feed(mic_pcm, mic_rms, ref_rms, t)
            if res is not None:
                captured = res
        self.assertIsNotNone(captured)
        assert captured is not None
        self.assertGreaterEqual(len(captured), vad.min_speech_bytes)
        norm = normalize_utterance_pcm16(sp_mic)
        self.assertGreater(_pcm16_rms(norm), _pcm16_rms(sp_mic))

    def test_agent_config_written_with_world_rw_permissions(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            cfg_path = Path(tmpdir) / "agent_config.yaml"
            cfg_path.write_text('{"run_mode": "normal"}\n', encoding="utf-8")
            os.chmod(cfg_path, 0o600)

            self.assertTrue(_ensure_agent_config_writable(cfg_path))
            self.assertEqual(cfg_path.stat().st_mode & 0o666, 0o666)

            self.assertTrue(_write_agent_config_run_mode(cfg_path, "only_voice"))
            self.assertEqual(cfg_path.stat().st_mode & 0o666, 0o666)
            data = json.loads(cfg_path.read_text(encoding="utf-8"))
            self.assertEqual(data["run_mode"], "only_voice")

    @unittest.skipUnless(
        bool(importlib.util.find_spec("torch"))
        and bool(importlib.util.find_spec("torchaudio"))
        and bool(importlib.util.find_spec("fastapi")),
        "torch/torchaudio/fastapi installed inside /opt/venvs/modular in tour_guide_brain",
    )
    def test_speech_runtime_deterministic_seed_and_uniform_speed(self) -> None:
        import torch  # type: ignore
        import brain_server.speech_service as speech_mod  # type: ignore

        rt = speech_mod.SpeechRuntime()
        calls: list[tuple[str, float, bool]] = []

        def _fake_infer(text: str, instruct: str, wav_path: str, zero_shot_spk_id: str, stream: bool, speed: float):
            calls.append((zero_shot_spk_id, float(speed), bool(stream)))
            yield {"tts_speech": torch.ones(1, 24000)}

        rt.tts_model = SimpleNamespace(
            sample_rate=24000,
            model=SimpleNamespace(token_hop_len=25, stream_scale_factor=1),
            frontend=SimpleNamespace(spk2info={"dummy": {}}),
            add_zero_shot_spk=lambda *_a: None,
            inference_instruct2=_fake_infer,
        )
        style = {
            "mode": "instruct2",
            "instruct_text": "用亲切自然、语速适中、清晰热情的科技展厅导览员语气说话<|endofprompt|>",
            "zero_shot_prompt_text": "",
            "prompt_wav": Path(ROOT / "config" / "tts_pronunciation.yaml"),
            "speed": 1.15,
            "cfg": {},
        }
        with (
            mock.patch.object(rt, "_ensure_speaker_cached", return_value="tg_testspk"),
            mock.patch.object(rt, "_seed_cosyvoice") as seed_mock,
            mock.patch.object(rt, "_apply_speed_waveform", side_effect=lambda w, sr, spd: w) as spd_mock,
        ):
            list(rt._iter_clause_audio_chunks("句一。", style, stream=True))
            list(rt._iter_clause_audio_chunks("句二。", style, stream=False))

        self.assertEqual(seed_mock.call_count, 2)
        self.assertEqual(seed_mock.call_args_list[0].args[0], seed_mock.call_args_list[1].args[0])
        self.assertEqual(calls[0][1], 1.0)
        self.assertEqual(calls[1][1], 1.0)
        self.assertEqual(spd_mock.call_count, 2)

    def test_aimdk_hal_abandons_audio_focus_on_stop_and_builtin_enable(self) -> None:
        class _DummyReqCls:
            class Request:
                def __init__(self, **kwargs):
                    self.__dict__.update(kwargs)

        hal = AimDKX2HAL()
        hal._aimdk_bound = True
        hal._srvs = {
            "audio_focus": object(),
            "abandon_audio_focus": object(),
            "stop_audio": object(),
        }
        hal._srv_types = {
            "RequestAudioFocus": _DummyReqCls,
            "AbandonAudioFocus": _DummyReqCls,
            "StopAudioPlay": _DummyReqCls,
        }
        hal._msg_types = {
            "FocusRequester": lambda **kwargs: SimpleNamespace(**kwargs),
        }
        calls: list[str] = []
        with (
            mock.patch.object(hal, "_make_common_request", return_value=SimpleNamespace()),
            mock.patch.object(hal, "_call_service_async", side_effect=lambda k, _r: calls.append(k)),
            mock.patch("agibot_x2_hal.aimdk_x2_hal.set_builtin_voice", return_value={"configured_mode": "normal", "effective_mode": "normal"}),
        ):
            hal._request_audio_focus()
            self.assertTrue(hal._audio_focus_held)
            hal.stop_speaking()
            self.assertFalse(hal._audio_focus_held)

            hal._request_audio_focus()
            self.assertTrue(hal._audio_focus_held)
            hal.set_builtin_cloud_interaction(True)
            self.assertFalse(hal._audio_focus_held)

        self.assertEqual(calls.count("audio_focus"), 2)
        self.assertEqual(calls.count("abandon_audio_focus"), 2)

    def test_capture_vad_play_state_echo_gate_blocks_zero_ref_echo(self) -> None:
        loud_zero_ref = struct.pack("<" + "h" * 960, *([900, 0, -900, 0] * 240))
        mic_pcm, mic_rms, ref_rms = extract_capture_mic_and_ref(
            loud_zero_ref, mic_channels=2, ref_channels=0, total_channels=2, mic_index=None
        )
        self.assertGreater(mic_rms, 800.0)
        self.assertEqual(ref_rms, 0.0)

        quiet_pcm = b"\x00\x00" * 480
        vad = CaptureAudioVad()
        t = 1.0
        for _ in range(25):
            t += 0.03
            self.assertIsNone(vad.feed(mic_pcm, mic_rms, ref_rms, t, speaker_playing=True))
        self.assertFalse(vad.is_speaking)
        for _ in range(10):
            t += 0.03
            self.assertIsNone(vad.feed(quiet_pcm, 30.0, 0.0, t, speaker_playing=False))

    def test_extract_capture_supports_outer_mic_2ch_and_auto_channel_select(self) -> None:
        self.assertEqual(_resolve_capture_layout(2, 0, 1), (2, 1, 1))
        self.assertEqual(_resolve_capture_layout(2, 0, 0), (2, 2, 0))
        self.assertEqual(_resolve_capture_layout(6, 4, 2), (6, 4, 2))

        vals_1m_1r = []
        for s in range(480):
            m = 700 if (s % 2 == 0) else -700
            r = 300 if (s % 2 == 0) else -300
            vals_1m_1r.extend((m, r))
        pkt_1m_1r = struct.pack("<" + "h" * len(vals_1m_1r), *vals_1m_1r)
        pcm_a, rms_a, ref_a = extract_capture_mic_and_ref(pkt_1m_1r, mic_channels=1, ref_channels=1, total_channels=2, mic_index=None)
        self.assertEqual(len(pcm_a), 960)
        self.assertAlmostEqual(rms_a, 700.0, delta=2.0)
        self.assertAlmostEqual(ref_a, 300.0, delta=2.0)

        vals_2m_0r = []
        for s in range(480):
            ch1 = 900 if (s % 2 == 0) else -900
            vals_2m_0r.extend((0, ch1))
        pkt_2m_0r = struct.pack("<" + "h" * len(vals_2m_0r), *vals_2m_0r)
        pcm_b, rms_b, ref_b = extract_capture_mic_and_ref(pkt_2m_0r, mic_channels=2, ref_channels=0, total_channels=2, mic_index=None)
        self.assertAlmostEqual(rms_b, 900.0, delta=2.0)
        self.assertEqual(ref_b, 0.0)
        self.assertAlmostEqual(_pcm16_rms(pcm_b), 900.0, delta=2.0)

        vad = CaptureAudioVad()
        t = 1.0
        for _ in range(40):
            t += 0.03
            vad.feed(b"\x00\x00" * 480, 120.0, 0.0, t)
        self.assertGreater(vad.noise_floor, 100.0)
        vad.reset()
        self.assertEqual(vad.noise_floor, 50.0)

    def test_capture_vad_rejects_short_transient_click(self) -> None:
        click_pcm = struct.pack("<480h", *([1000, -1000] * 240))
        quiet_pcm = b"\x00\x00" * 480
        vad = CaptureAudioVad()
        t = 5.0
        for _ in range(2):
            t += 0.03
            self.assertIsNone(vad.feed(click_pcm, 1000.0, 0.0, t))
        self.assertFalse(vad.is_speaking)
        for _ in range(25):
            t += 0.03
            self.assertIsNone(vad.feed(quiet_pcm, 30.0, 0.0, t))

        for _ in range(3):
            t += 0.03
            self.assertIsNone(vad.feed(click_pcm, 1000.0, 0.0, t))
        self.assertTrue(vad.is_speaking)
        emitted = None
        for _ in range(25):
            t += 0.03
            res = vad.feed(quiet_pcm, 30.0, 0.0, t)
            if res is not None:
                emitted = res
        self.assertIsNone(emitted)

    def test_play_state_echo_gate_auto_heals_stale_playing_when_ref_silent(self) -> None:
        gate = PlayStateEchoGate()
        gate.on_play_state(1, 10.0)
        self.assertTrue(gate.is_playing)
        # Active speaker reference prevents auto-heal
        for dt in (0.5, 1.0, 1.6, 2.2):
            playing, healed = gate.is_speaker_playing(10.0 + dt, ref_rms=500.0)
            self.assertTrue(playing)
            self.assertFalse(healed)

        # Simulated lost STOPED packet: ref_rms stays ~0.9 for >= 1.5s -> auto-heals
        playing_1, healed_1 = gate.is_speaker_playing(12.5, ref_rms=0.9)
        self.assertTrue(playing_1)
        self.assertFalse(healed_1)
        playing_2, healed_2 = gate.is_speaker_playing(14.05, ref_rms=0.9)
        self.assertFalse(playing_2)
        self.assertTrue(healed_2)
        self.assertFalse(gate.is_playing)

    def test_capture_vad_triggers_on_moderate_voice_under_live_noise_floor(self) -> None:
        quiet_pcm = struct.pack("<480h", *([78, -78] * 240))
        speech_pcm = struct.pack("<480h", *([350, -350] * 240))
        vad = CaptureAudioVad()
        t = 1.0
        for _ in range(30):
            t += 0.03
            self.assertIsNone(vad.feed(quiet_pcm, 78.0, 0.9, t))
        self.assertGreater(vad.noise_floor, 65.0)
        emitted = None
        for _ in range(15):  # 0.45s speech at 350 RMS
            t += 0.03
            self.assertIsNone(vad.feed(speech_pcm, 350.0, 0.9, t))
        self.assertTrue(vad.is_speaking)
        for _ in range(25):  # tail silence
            t += 0.03
            res = vad.feed(quiet_pcm, 78.0, 0.9, t)
            if res is not None:
                emitted = res
        self.assertIsNotNone(emitted)
        self.assertGreaterEqual(vad.last_utterance_peak_rms, 340.0)

    def test_maybe_downscale_jpeg_rotates_180_for_rgbd_vision_stream(self) -> None:
        if not importlib.util.find_spec("cv2"):
            self.skipTest("cv2 not installed in this environment")
        import cv2  # type: ignore
        import numpy as np  # type: ignore

        img = np.zeros((120, 200, 3), dtype=np.uint8)
        img[:40, :60] = (0, 255, 0)  # bright green block at top-left
        ok, enc = cv2.imencode(".jpg", img)
        self.assertTrue(ok)
        out_bytes = _maybe_downscale_jpeg(enc.tobytes(), max_width=100, quality=85, rotate_deg=180)
        decoded = cv2.imdecode(np.frombuffer(out_bytes, dtype=np.uint8), cv2.IMREAD_COLOR)
        self.assertIsNotNone(decoded)
        assert decoded is not None
        self.assertEqual(decoded.shape[1], 100)
        self.assertEqual(decoded.shape[0], 60)
        # After 180deg rotation, bright green block is at bottom-right (G channel highest there)
        self.assertGreater(int(decoded[-5, -5, 1]), int(decoded[5, 5, 1]) + 100)

    @unittest.skipUnless(
        bool(importlib.util.find_spec("fastapi")),
        "fastapi installed in brain/humble containers",
    )
    def test_brain_app_vision_sampler_accepts_065_fps_without_drops(self) -> None:
        import brain_server.app as app_mod  # type: ignore
        from brain_server.schemas import VisionFrame  # type: ignore

        sampler = app_mod.vision_sampler
        self.assertEqual(sampler.baseline_fps, 1.0)
        sampler.ring_buffer.clear()
        sampler.accepted_frames = 0
        sampler.dropped_frames = 0
        sampler._last_accepted_ts = -1e9
        sampler._boost_until_ts = 0.0

        t0 = 1000.0
        for idx in range(7):
            ts = t0 + idx * (1.0 / 0.65)
            accepted = sampler.submit_frame(
                VisionFrame(timestamp_s=ts, frame_id=f"f_{idx}", width=768, height=432, is_hd=False)
            )
            self.assertTrue(accepted)
        self.assertEqual(sampler.dropped_frames, 0)
        self.assertGreaterEqual(len(sampler.get_recent_keyframes(t0 + 6 * (1.0 / 0.65), limit=10)), 5)

    def test_capture_vad_never_flushes_stale_speech_when_busy_or_speaker_active(self) -> None:
        speech_pcm = struct.pack("<480h", *([450, -450] * 240))
        vad = CaptureAudioVad()
        t = 1.0
        # Buffer 0.6s of speech without ending silence
        for _ in range(20):
            t += 0.03
            self.assertIsNone(vad.feed(speech_pcm, 450.0, 0.0, t))
        self.assertTrue(vad.is_speaking)

        # Now worker turns busy or speaker starts playing: MUST drop stale buffer, never flush it
        t += 0.03
        self.assertIsNone(vad.feed(speech_pcm, 450.0, 0.0, t, busy=True))
        self.assertFalse(vad.is_speaking)

        for _ in range(20):
            t += 0.03
            self.assertIsNone(vad.feed(speech_pcm, 450.0, 0.0, t))
        self.assertTrue(vad.is_speaking)
        t += 0.03
        self.assertIsNone(vad.feed(speech_pcm, 450.0, 500.0, t, speaker_playing=True))
        self.assertFalse(vad.is_speaking)

    def test_capture_vad_outer_2ch_profile_handles_low_floor_and_amplifies(self) -> None:
        quiet_outer = struct.pack("<480h", *([1, -1] * 240))
        speech_outer = struct.pack("<480h", *([35, -35] * 240))
        vad = CaptureAudioVad()
        vad.configure_profile(outer_mic=True)

        t = 2.0
        for _ in range(30):
            t += 0.03
            self.assertIsNone(vad.feed(quiet_outer, 0.6, 0.8, t))
        self.assertLessEqual(vad.noise_floor, 3.0)

        for _ in range(15):  # 0.45s quiet outer wireless mic speech (~35 RMS)
            t += 0.03
            self.assertIsNone(vad.feed(speech_outer, 35.0, 0.8, t))
        self.assertTrue(vad.is_speaking)

        emitted = None
        for _ in range(25):
            t += 0.03
            res = vad.feed(quiet_outer, 0.6, 0.8, t)
            if res is not None:
                emitted = res
        self.assertIsNotNone(emitted)
        assert emitted is not None
        self.assertGreater(_pcm16_rms(emitted), 500.0)

    def test_capture_vad_reset_speech_clears_buffer_without_resetting_noise_floor(self) -> None:
        speech_pcm = struct.pack("<480h", *([400, -400] * 240))
        vad = CaptureAudioVad()
        vad.configure_profile(outer_mic=False)
        t = 1.0
        for _ in range(30):
            t += 0.03
            vad.feed(b"\x00\x00" * 480, 90.0, 0.0, t)
        learned_floor = vad.noise_floor
        self.assertGreater(learned_floor, 70.0)

        for _ in range(10):
            t += 0.03
            vad.feed(speech_pcm, 400.0, 0.0, t)
        self.assertTrue(vad.is_speaking)

        vad.reset_speech()
        self.assertFalse(vad.is_speaking)
        self.assertEqual(len(vad._speech_buf), 0)
        self.assertAlmostEqual(vad.noise_floor, learned_floor, places=3)

    @unittest.skipUnless(
        bool(importlib.util.find_spec("fastapi")),
        "fastapi installed in brain/humble containers",
    )
    def test_meaningful_asr_transcript_filters_punctuation_and_single_latin_noise(self) -> None:
        from brain_server.app import _is_meaningful_asr_transcript  # type: ignore

        for bad in ("", "   ", ".", "。", "...", "M.", "a.", "？"):
            self.assertFalse(_is_meaningful_asr_transcript(bad), f"Expected False for {bad!r}")
        for good in ("你好", "1803", "X2", "嗯", "A2", "你好。"):
            self.assertTrue(_is_meaningful_asr_transcript(good), f"Expected True for {good!r}")

    def test_interact_audio_skips_dialogue_append_on_empty_transcript(self) -> None:
        bridge = TourConsoleBridge()
        before_count = len(bridge.get_dialogue_items()) if hasattr(bridge, "get_dialogue_items") else len(bridge._dialogue_items)
        empty_resp = {
            "turn_id": "turn_empty",
            "transcript": "",
            "reply_text": "",
            "grounded": True,
            "confidence": 1.0,
            "citations": [],
            "tool_calls": [],
            "metadata": {"empty_transcript": True, "raw_transcript": "."},
            "latency_ms": 15.0,
        }
        with mock.patch("web_console.state_bridge._http_post_multipart", return_value=empty_resp):
            out = bridge.interact_audio(b"RIFF\x00\x00\x00\x00WAVEfmt ", attach_recent_frames=False)
        after_count = len(bridge.get_dialogue_items()) if hasattr(bridge, "get_dialogue_items") else len(bridge._dialogue_items)
        self.assertEqual(after_count, before_count)
        self.assertIsNone(out["user_seq"])
        self.assertIsNone(out["assistant_seq"])

    def test_outer_2ch_strict_ch0_mic_and_ch1_ref_separation(self) -> None:
        def _pkt_2ch(ch0_amp: int, ch1_amp: int) -> bytes:
            vals = []
            for s in range(480):
                a0 = ch0_amp if (s % 2 == 0) else -ch0_amp
                a1 = ch1_amp if (s % 2 == 0) else -ch1_amp
                vals.extend((a0, a1))
            return struct.pack("<" + "h" * len(vals), *vals)

        # Case 1: ch0 silent (1), ch1 carries loud speaker reference loopback (3200) ->
        # MUST NOT select ch1 as mic and MUST NOT trigger VAD (prevents speaker self-reply)
        pkt_speaker_only = _pkt_2ch(1, 3200)
        ch0_pcm, r0, _ch1_pcm, r1 = extract_outer_2ch_channels(pkt_speaker_only)
        self.assertAlmostEqual(r0, 1.0, delta=0.5)
        self.assertAlmostEqual(r1, 3200.0, delta=2.0)

        vad = CaptureAudioVad()
        vad.configure_profile(outer_mic=True)
        gate = PlayStateEchoGate(max_playing_sec=25.0)
        t = 10.0

        pkt_quiet = _pkt_2ch(1, 1)
        for _ in range(15):
            t += 0.03
            c0_p, c0_r, _c1_p, c1_r = extract_outer_2ch_channels(pkt_quiet)
            sp_play, _ = gate.is_speaker_playing(t, c1_r, use_ref_auto_heal=True)
            self.assertIsNone(vad.feed(c0_p, c0_r, c1_r, t, speaker_playing=sp_play))

        for _ in range(20):
            t += 0.03
            c0_p, c0_r, _c1_p, c1_r = extract_outer_2ch_channels(pkt_speaker_only)
            sp_play, _ = gate.is_speaker_playing(t, c1_r, use_ref_auto_heal=True)
            self.assertIsNone(vad.feed(c0_p, c0_r, c1_r, t, speaker_playing=sp_play))
        self.assertFalse(vad.is_speaking)

        # Clear ref tail
        t += 1.0
        for _ in range(10):
            t += 0.03
            c0_p, c0_r, _c1_p, c1_r = extract_outer_2ch_channels(pkt_quiet)
            vad.feed(c0_p, c0_r, c1_r, t, speaker_playing=False)

        # Case 2: ch0 carries wireless mic speech (1200), ch1 reference is quiet (1) -> MUST emit utterance
        pkt_ch0_voice = _pkt_2ch(1200, 1)
        emitted = None
        for _ in range(18):
            t += 0.03
            c0_p, c0_r, _c1_p, c1_r = extract_outer_2ch_channels(pkt_ch0_voice)
            self.assertAlmostEqual(c0_r, 1200.0, delta=2.0)
            self.assertLess(c1_r, 5.0)
            self.assertIsNone(vad.feed(c0_p, c0_r, c1_r, t, speaker_playing=False))
        self.assertTrue(vad.is_speaking)
        for _ in range(25):
            t += 0.03
            c0_p, c0_r, _c1_p, c1_r = extract_outer_2ch_channels(pkt_quiet)
            res = vad.feed(c0_p, c0_r, c1_r, t, speaker_playing=False)
            if res is not None:
                emitted = res
        self.assertIsNotNone(emitted)

        # Case 3: PlayStateEchoGate blocks when ch1 ref is active and auto-heals stale PLAYING when ch1 quiet
        gate.on_play_state(1, 50.0)
        sp_during, healed_during = gate.is_speaker_playing(52.0, 1500.0, use_ref_auto_heal=True)
        self.assertTrue(sp_during)
        self.assertFalse(healed_during)
        # ch1 drops quiet at t=53.0 -> stale PLAYING auto-heals after 1.5s
        self.assertTrue(gate.is_speaker_playing(53.0, 0.8, use_ref_auto_heal=True)[0])
        sp_healed, healed_flag = gate.is_speaker_playing(54.6, 0.8, use_ref_auto_heal=True)
        self.assertFalse(sp_healed)
        self.assertTrue(healed_flag)

    def test_vqe_idle_fallback_and_vad_processing_reset(self) -> None:
        import queue
        import threading
        import time
        from tour_guide_fsm.rgbd_locator import RgbdObjectLocator, RgbdSyncCache
        from tour_guide_fsm.x2_multimodal_bridge import X2MultimodalBridge

        node = X2MultimodalBridge.__new__(X2MultimodalBridge)
        node._lock = threading.Lock()
        node.console_url = "http://127.0.0.1:8090"
        node.suppress_vqe_during_playback = True
        node.barge_in_min_bytes = 6400
        node.barge_in_min_rms = 900.0
        node.min_speech_bytes = 3200
        node.max_speech_bytes = 320000
        node.vqe_min_rms = 80.0
        node.capture_vqe_idle_sec = 10.0
        node.capture_vad_confirm_hits = 2
        node.vad_rms_threshold = 300.0
        node._play_state_gate = PlayStateEchoGate(max_playing_sec=25.0)
        node._capture_vad = CaptureAudioVad()
        node._pcm_buf = bytearray()
        node._in_speech = False
        node._barge_in_sent = False
        node._vqe_started_during_playback = True
        node._audio_worker_busy = False
        node._audio_worker_cooldown_until = 0.0
        node._boost_until = 0.0
        node._last_vqe_hb_ts = 0.0
        node._last_vqe_rx_ts = 0.0
        node._last_capture_diag_ts = time.monotonic()
        node._last_diag_pkts = 0
        node._capture_pkts_rx = 0
        node._layout_changed_ts = time.monotonic()
        node._layout_early_diag_logged = 2
        node._last_layout = None
        node._last_capture_layout = None
        node._diag_max_mic_rms = 0.0
        node._diag_max_ref_rms = 0.0
        node._diag_max_ch0_rms = 0.0
        node._diag_max_ch1_rms = 0.0
        node._last_ref_active_ts = 0.0
        node._audio_q = queue.Queue(maxsize=8)
        node.vqe_hb_pub = SimpleNamespace(publish=lambda _msg: None)
        node.get_logger = lambda: SimpleNamespace(info=lambda *_a: None, warn=lambda *_a: None)

        with mock.patch("tour_guide_fsm.x2_multimodal_bridge.String", side_effect=lambda data="": SimpleNamespace(data=data)):
            # 1) When vad_val == 2 (PROCESSING) starts fresh after missed BEGIN, _vqe_started_during_playback resets
            pcm_chunk = struct.pack("<1600h", *([800, -800] * 800))
            node._on_processed_audio(SimpleNamespace(audio_vad_state=SimpleNamespace(value=2), audio_data=pcm_chunk))
            self.assertTrue(node._in_speech)
            self.assertFalse(node._vqe_started_during_playback)
            node._on_processed_audio(SimpleNamespace(audio_vad_state=SimpleNamespace(value=3), audio_data=pcm_chunk))
            self.assertEqual(node._audio_q.qsize(), 1)
            node._audio_q.get_nowait()

            # 2) After VQE goes idle past capture_vqe_idle_sec, capture audio resumes (no sticky lockout)
            mono_now = [100.0]

            def _next_mono() -> float:
                mono_now[0] += 0.03
                return mono_now[0]

            node._last_vqe_rx_ts = 80.0  # 20s idle (> capture_vqe_idle_sec=10.0)
            node._capture_first_rx_ts = 70.
            node._has_active_vqe_publisher = lambda now: True
            node._on_processed_audio(SimpleNamespace(audio_vad_state=SimpleNamespace(value=2), audio_data=b'x'))
            self.assertEqual(node._last_vqe_rx_ts, 80.)
            node._layout_changed_ts = 95.0
            node._last_capture_diag_ts = 99.0
            info = SimpleNamespace(
                channels=6,
                sample_rate=16000,
            )

            def _cap_pkt(amp: int) -> bytes:
                vals = []
                for s in range(480):
                    m = amp if (s % 2 == 0) else -amp
                    vals.extend((m, m // 2, m // 2, m // 3, 0, 0))
                return struct.pack("<" + "h" * len(vals), *vals)

            quiet_msg = SimpleNamespace(
                data=SimpleNamespace(data=_cap_pkt(5)),
                info=info,
                mic_channels=4,
                ref_channels=2,
            )
            speech_msg = SimpleNamespace(
                data=SimpleNamespace(data=_cap_pkt(1500)),
                info=info,
                mic_channels=4,
                ref_channels=2,
            )
            with mock.patch("tour_guide_fsm.x2_multimodal_bridge.time.monotonic", side_effect=_next_mono):
                # 2a) When LocalVQE has already emitted PCM (_vqe_rx_count > 0) and publisher is alive,
                # quiet periods >12s MUST NOT hijack into raw capture_vad.
                node._vqe_rx_count = 2
                node.capture_fallback_only_if_vqe_never_seen = True
                for _ in range(15):
                    node._on_audio_capture(speech_msg)
                self.assertFalse(node._capture_vad.is_speaking)
                self.assertFalse(getattr(node, "_vqe_stale_warned", False))

                # 2b) When LocalVQE has NEVER emitted PCM (_vqe_rx_count == 0), fallback engages after >12s
                node._vqe_rx_count = 0
                for _ in range(30):
                    node._on_audio_capture(quiet_msg)
                self.assertFalse(getattr(node, '_vqe_stale_warned', False))
                for _ in range(15):
                    node._on_audio_capture(speech_msg)
                self.assertTrue(node._capture_vad.is_speaking)
                for _ in range(28):
                    node._on_audio_capture(quiet_msg)
                self.assertTrue(node._vqe_stale_warned)
                node._on_processed_audio(SimpleNamespace(audio_vad_state=SimpleNamespace(value=0), audio_data=bytes(320)))
                self.assertFalse(node._vqe_stale_warned)
            self.assertEqual(node._audio_q.qsize(), 1)

        # 3) Locator HTTP /latest_frame computes wall-clock age_s even if cache holds monotonic ts
        cache = RgbdSyncCache()
        tiny_jpeg = b"\xff\xd8\xff\xe0\x00\x10JFIF\x00\x01\x01\x01\x00H\x00H\x00\x00\xff\xd9"
        cache.push_rgb(42.5, tiny_jpeg)
        node._rgbd_cache = cache
        node._rgbd_locator = RgbdObjectLocator(cache=cache, detector_url="http://127.0.0.1:8120")

        from http.server import ThreadingHTTPServer
        import urllib.request

        servers = []

        def _capture_srv(addr, handler):
            srv = ThreadingHTTPServer(addr, handler)
            servers.append(srv)
            return srv

        with mock.patch("tour_guide_fsm.x2_multimodal_bridge.ThreadingHTTPServer", side_effect=_capture_srv):
            t_srv = threading.Thread(target=lambda: node._start_locator_http_server(0), daemon=True)
            t_srv.start()
            deadline = time.time() + 2.0
            while not servers and time.time() < deadline:
                time.sleep(0.02)
            self.assertTrue(servers)
            srv = servers[0]
            try:
                body = json.loads(
                    urllib.request.urlopen(
                        f"http://127.0.0.1:{srv.server_address[1]}/latest_frame", timeout=2.0
                    ).read().decode("utf-8")
                )
                self.assertTrue(body["available"])
                self.assertGreater(body["timestamp_s"], 1e9)
                self.assertLess(body["age_s"], 5.0)
            finally:
                srv.shutdown()
                srv.server_close()


if __name__ == "__main__":
    unittest.main()
