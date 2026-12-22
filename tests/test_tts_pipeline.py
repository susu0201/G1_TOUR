"""Unit tests for TTS spoken normalization, sentence streaming, and HAL barge-in queue."""

from __future__ import annotations

import importlib.util
import json
import shutil
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
for p in (
    ROOT / "ros2_ws/src/agibot_x2_hal",
    ROOT / "services/brain_server",
):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from agibot_x2_hal.aimdk_x2_hal import AimDKX2HAL
from brain_server.tts_normalizer import (
    StreamingSentenceBuffer,
    get_tts_style_state,
    normalize_text_for_tts,
    split_sentences_for_tts,
    update_tts_style_config,
)


class TestTtsPipeline(unittest.TestCase):
    def test_spoken_normalization_rooms_units_and_markdown(self) -> None:
        raw = (
            "### 欢迎来到 **1801** 到 `1814` 展区\n"
            "- 算力节点搭载 RTX 4090 48GB 显卡 (poi_1806_gpu_rack)，抽帧率 `0.5–1 FPS`！\n"
            "- 巡航速度不超过 0.5 m/s，转向 <= 0.3 rad/s，延迟约 800ms。"
        )
        spoken = normalize_text_for_tts(raw)
        self.assertNotIn("**", spoken)
        self.assertNotIn("`", spoken)
        self.assertNotIn("#", spoken)
        self.assertNotIn("poi_1806_gpu_rack", spoken)
        self.assertIn("幺八零一", spoken)
        self.assertIn("幺八一四", spoken)
        self.assertIn("四零九零", spoken)
        self.assertIn("四十八G", spoken)
        self.assertIn("零点五到一", spoken)
        self.assertIn("帧每秒", spoken)
        self.assertIn("米每秒", spoken)
        self.assertIn("弧度每秒", spoken)
        self.assertIn("八百毫秒", spoken)

    def test_streaming_sentence_buffer_and_split(self) -> None:
        buf = StreamingSentenceBuffer(first_clause_min_chars=6, first_clause_comma_chars=14, max_sentence_chars=28)
        emitted = []
        tokens = [
            "您好！",
            "欢迎来到 **1801** ",
            "科研实验室，",
            "这里搭载 4090 48GB 显卡。",
            "接下来去 1814。",
        ]
        for tok in tokens:
            emitted.extend(buf.push(tok))
        emitted.extend(buf.flush())

        self.assertGreaterEqual(len(emitted), 3)
        self.assertTrue(any("1801" in c for c in emitted))
        self.assertTrue(any("1814" in c for c in emitted))

        clauses = split_sentences_for_tts(
            normalize_text_for_tts("1801 到 1814 展区，搭载 4090 48GB 显卡，抽帧率 0.5–1 FPS，全程平稳讲解。"),
            max_chars=20,
        )
        self.assertGreaterEqual(len(clauses), 2)
        self.assertTrue(all(len(c) <= 22 for c in clauses))

    def test_hal_sequential_queue_and_barge_in_clear(self) -> None:
        hal = AimDKX2HAL()
        # Inject two chunks for turn_a
        self.assertTrue(hal._enqueue_pcm16k(b"\x01\x00" * 1600, turn_id="turn_a", replace=True))
        self.assertTrue(hal._enqueue_pcm16k(b"\x02\x00" * 1600, turn_id="turn_a", replace=False))
        self.assertEqual(hal._audio_queue.qsize(), 2)

        # Barge-in clears queued audio and rejects late stale chunks from turn_a
        hal.stop_speaking()
        self.assertEqual(hal._audio_queue.qsize(), 0)
        self.assertEqual(hal._active_turn_id, "")

        self.assertTrue(hal._enqueue_pcm16k(b"\x03\x00" * 1600, turn_id="turn_b", replace=True))
        self.assertFalse(hal._enqueue_pcm16k(b"\x04\x00" * 1600, turn_id="turn_a", replace=False))
        self.assertEqual(hal._audio_queue.qsize(), 1)

    @unittest.skipUnless(
        bool(importlib.util.find_spec("fastapi")) and bool(importlib.util.find_spec("httpx")),
        "FastAPI/httpx installed inside containers",
    )
    def test_brain_interact_stream_ndjson_route(self) -> None:
        from fastapi.testclient import TestClient  # type: ignore
        import brain_server.app as brain_app  # type: ignore

        fake_wav_b64 = "UklGRiQAAABXQVZFZm10IBAAAAABAAEAESsAACJWAAACABAAZGF0YQAAAAA="

        async def _fake_synth(text: str, stream: bool = True, normalize: bool = True):
            return {
                "tts_audio_b64": fake_wav_b64,
                "tts_ttfa_ms": 12.0,
                "total_tts_ms": 25.0,
                "sample_rate": 24000,
                "normalized_text": text,
            }

        from data.knowledge_base.ingest import ingest_directory

        client = TestClient(brain_app.app)
        rag = brain_app.manager.rag_engine
        orig_chunks_path = rag.chunks_path
        orig_scene_path = rag.scene_graph_path
        with tempfile.TemporaryDirectory() as tmpdir:
            out_dir = Path(tmpdir)
            ingest_directory(raw_dir=ROOT / "tests" / "fixtures", out_dir=out_dir)
            try:
                rag.chunks_path = out_dir / "chunks.jsonl"
                rag.reload_scene_graph(ROOT / "tests" / "fixtures" / "sample_scene_graph.yaml")
                rag.reload(force=True)
                with mock.patch.object(brain_app, "_synthesize_tts", side_effect=_fake_synth):
                    resp = client.post(
                        "/v1/interact/stream",
                        json={
                            "query_text": "1806 的 4090 服务器有多少显存，抽帧速率是多少？",
                            "room_id": "1806",
                            "enable_tts": True,
                        },
                    )
            finally:
                rag.chunks_path = orig_chunks_path
                rag.reload_scene_graph(orig_scene_path)
                rag.reload(force=True)
        self.assertEqual(resp.status_code, 200)
        events = [json.loads(line) for line in resp.text.splitlines() if line.strip()]
        audio_events = [ev for ev in events if ev.get("type") == "audio_chunk"]
        final_events = [ev for ev in events if ev.get("type") == "final"]
        self.assertGreaterEqual(len(audio_events), 1)
        self.assertEqual(len(final_events), 1)
        # Spoken text is normalized while UI reply_text keeps readable 4090/48GB/FPS
        joined_spoken = " ".join(ev["spoken_text"] for ev in audio_events)
        self.assertTrue("四零九零" in joined_spoken or "四十八" in joined_spoken)

    def test_tts_style_config_presets_speed_and_custom_wav(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp_root = Path(tmpdir)
            cfg_dir = tmp_root / "config"
            audio_dir = tmp_root / "data" / "audio_cache"
            cfg_dir.mkdir(parents=True)
            audio_dir.mkdir(parents=True)
            tmp_cfg = cfg_dir / "tts_pronunciation.yaml"
            shutil.copy2(ROOT / "config" / "tts_pronunciation.yaml", tmp_cfg)
            (audio_dir / "host_demo.wav").write_bytes(b"RIFF\x00\x00\x00\x00WAVEfmt ")

            state = get_tts_style_state(config_path=tmp_cfg, project_root=tmp_root)
            preset_ids = [p["id"] for p in state["presets"]]
            self.assertIn(state["preset_id"], preset_ids)
            self.assertGreaterEqual(state["speed"], 0.7)
            self.assertLessEqual(state["speed"], 1.4)
            self.assertIn("voice_alt_warm", preset_ids)
            self.assertIn("custom_wav:host_demo", preset_ids)

            updated = update_tts_style_config(
                preset_id="voice_alt_warm",
                speed=1.25,
                config_path=tmp_cfg,
                project_root=tmp_root,
            )
            self.assertEqual(updated["preset_id"], "voice_alt_warm")
            self.assertEqual(updated["prompt_wav"], "/opt/CosyVoice/asset/cross_lingual_prompt.wav")
            self.assertAlmostEqual(updated["speed"], 1.25, places=2)

            custom = update_tts_style_config(
                preset_id="custom",
                mode="instruct2",
                instruct_text="用温柔沉稳的科普讲解语气说话",
                config_path=tmp_cfg,
                project_root=tmp_root,
            )
            self.assertEqual(custom["preset_id"], "custom")
            self.assertEqual(custom["instruct_text"], "用温柔沉稳的科普讲解语气说话")
            raw_yaml = tmp_cfg.read_text(encoding="utf-8")
            self.assertIn("<|endofprompt|>", raw_yaml)
            self.assertIn("幺八零一", raw_yaml)

            with self.assertRaises(ValueError):
                update_tts_style_config(speed=2.2, config_path=tmp_cfg, project_root=tmp_root)

    @unittest.skipUnless(
        bool(importlib.util.find_spec("fastapi")) and bool(importlib.util.find_spec("httpx")),
        "FastAPI/httpx installed inside containers",
    )
    def test_brain_tts_config_routes(self) -> None:
        from fastapi.testclient import TestClient  # type: ignore
        import brain_server.app as brain_app  # type: ignore
        import brain_server.tts_normalizer as tts_norm  # type: ignore

        with tempfile.TemporaryDirectory() as tmpdir:
            tmp_cfg = Path(tmpdir) / "tts_pronunciation.yaml"
            shutil.copy2(ROOT / "config" / "tts_pronunciation.yaml", tmp_cfg)
            client = TestClient(brain_app.app)
            with mock.patch.object(tts_norm, "_resolve_default_tts_config_path", return_value=tmp_cfg):
                r_get = client.get("/v1/tts/config")
                self.assertEqual(r_get.status_code, 200)
                self.assertGreaterEqual(len(r_get.json()["presets"]), 6)

                r_post = client.post("/v1/tts/config", json={"preset_id": "guide_lively", "speed": 1.15})
                self.assertEqual(r_post.status_code, 200)
                body = r_post.json()
                self.assertEqual(body["preset_id"], "guide_lively")
                self.assertAlmostEqual(body["speed"], 1.15, places=2)

                r_bad = client.post("/v1/tts/config", json={"speed": 2.5})
                self.assertEqual(r_bad.status_code, 400)

    @unittest.skipUnless(
        bool(importlib.util.find_spec("fastapi")) and bool(importlib.util.find_spec("httpx")),
        "FastAPI/httpx installed inside containers",
    )
    def test_speech_service_stream_chunks_and_prompt_alignment(self) -> None:
        from types import SimpleNamespace
        from fastapi.testclient import TestClient  # type: ignore
        import brain_server.speech_service as speech_mod  # type: ignore

        rt = speech_mod.SpeechRuntime()
        rt.tts_ready = True
        rt.prompt_wav_path = Path("/tmp/dummy.wav")
        rt.tts_model = SimpleNamespace(sample_rate=24000, frontend=SimpleNamespace(spk2info={}))

        class _FakeTensor:
            def __init__(self, shape):
                self.shape = tuple(shape)
                self.ndim = len(shape)
                self.dtype = "int32"
                self.device = "cpu"

            def __getitem__(self, item):
                if isinstance(item, tuple) and isinstance(item[1], slice):
                    new_len = item[1].stop
                    return _FakeTensor((self.shape[0], new_len, *self.shape[2:]))
                return self

        if importlib.util.find_spec("torch"):
            import torch  # type: ignore

            rt.tts_model.frontend.spk2info["spk_test"] = {
                "flow_prompt_speech_token": torch.zeros(1, 87, dtype=torch.int32),
                "flow_prompt_speech_token_len": torch.tensor([87], dtype=torch.int32),
                "llm_prompt_speech_token": torch.zeros(1, 87, dtype=torch.int32),
                "llm_prompt_speech_token_len": torch.tensor([87], dtype=torch.int32),
                "prompt_speech_feat": torch.zeros(1, 174, 80, dtype=torch.float32),
                "prompt_speech_feat_len": torch.tensor([174], dtype=torch.int32),
            }
            rt._align_instruct_prompt_tokens("spk_test")
            aligned = rt.tts_model.frontend.spk2info["spk_test"]
            self.assertEqual(int(aligned["flow_prompt_speech_token"].shape[1]), 75)
            self.assertEqual(int(aligned["flow_prompt_speech_token_len"].item()), 75)
            self.assertEqual(int(aligned["prompt_speech_feat"].shape[1]), 150)

        fake_chunks = [(_FakeTensor((1, 20160)), 120.0), (_FakeTensor((1, 24000)), 240.0)]
        client = TestClient(speech_mod.app)
        with (
            mock.patch.object(speech_mod, "runtime", rt),
            mock.patch.object(rt, "_iter_clause_audio_chunks", side_effect=[iter(fake_chunks)]),
            mock.patch.object(speech_mod.SpeechRuntime, "_encode_wav_b64", return_value="UklGRg=="),
        ):
            r = client.post("/tts/stream", json={"text": "欢迎来到 1805 室。"})
        self.assertEqual(r.status_code, 200)
        lines = [json.loads(ln) for ln in r.text.splitlines() if ln.strip()]
        chunks = [ln for ln in lines if ln.get("type") == "audio_chunk"]
        dones = [ln for ln in lines if ln.get("type") == "done"]
        self.assertEqual(len(chunks), 2)
        self.assertEqual(chunks[0]["index"], 0)
        self.assertEqual(chunks[1]["index"], 1)
        self.assertEqual(len(dones), 1)
        self.assertTrue(dones[0]["is_final"])

    def test_tts_normalizer_ranges_dates_parentheticals_and_huge_ints(self) -> None:
        from brain_server.tts_normalizer import integer_to_chinese

        # Tilde numerical ranges, numeric measurements in parens, ISO dates, and arrows
        sample = "日期 2026-12-04 抓取精度 (0.5mm)，距离 5~10米 -> 正常！~~旧文案~~"
        spoken = normalize_text_for_tts(sample)
        self.assertIn("二零二六年", spoken)
        self.assertIn("零点五毫米", spoken)
        self.assertIn("五到十米", spoken)
        self.assertNotIn("~~", spoken)
        self.assertNotIn("->", spoken)

        huge = integer_to_chinese(10**18)
        self.assertIsInstance(huge, str)
        self.assertTrue(len(huge) > 0)


if __name__ == "__main__":
    unittest.main()
