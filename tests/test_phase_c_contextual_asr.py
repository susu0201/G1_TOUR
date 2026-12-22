import importlib.util
import os
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

from brain_server.asr_hotwords import SceneHotwords


class ContextualAsrTests(unittest.TestCase):
    def test_active_scene_words_refresh_and_filter_unsafe_tokens(self):
        with tempfile.TemporaryDirectory() as td:
            cfg = Path(td)
            for sid, name in (("floor_18f", "机械臂"), ("other", "示波器")):
                scene = cfg / "scenes" / sid / "scene.yaml"
                scene.parent.mkdir(parents=True)
                scene.write_text(f'rooms: {{1801: {{name: 会议室}}}}\ndevices: {{d: {{name: {name}, aliases: [激光台]}}}}', encoding="utf-8")
            terms = SceneHotwords(cfg)
            a = terms.get("机械臂 值班室 http://example.org secrets.txt")
            self.assertEqual(a.split().count("机械臂"), 1)
            self.assertIn("会议室", a.split())
            self.assertIn("1801", a.split())
            self.assertIn("激光台", a.split())
            self.assertNotIn("http", a)
            self.assertNotIn("secrets", a)
            (cfg / "active_scene.yaml").write_text("active_scene_id: other")
            self.assertIn("示波器", terms.get())
            self.assertNotIn("机械臂", terms.get())
            (cfg / "scenes/other/scene.yaml").write_text("devices: {d: {name: 示教终端}}", encoding="utf-8")
            self.assertIn("示教终端", terms.get())
            self.assertNotIn("示波器", terms.get())

    @unittest.skipUnless(importlib.util.find_spec("fastapi"), "FastAPI required")
    def test_default_loads_contextual_local_weights_and_falls_back(self):
        from brain_server import speech_service as ss

        with tempfile.TemporaryDirectory() as td, patch.dict(os.environ, {"PARAFORMER_MODEL_DIR": td}, clear=True):
            (Path(td) / "model.pt").touch()
            loader = Mock(return_value=SimpleNamespace(model=SimpleNamespace(generate_hotwords_list=Mock())))
            with patch.dict(sys.modules, {"funasr": SimpleNamespace(AutoModel=loader)}):
                rt = ss.SpeechRuntime()
                rt._load_asr()
                self.assertEqual(rt.asr_engine, "paraformer")
                self.assertTrue(rt.asr_ready)
                self.assertEqual(loader.call_args.kwargs["model"], td)
                self.assertTrue(loader.call_args.kwargs["disable_update"])
                loader.return_value = SimpleNamespace(model=object())
                with patch.object(rt, "_load_sensevoice") as fallback:
                    rt._load_asr()
                fallback.assert_called_once()
                self.assertEqual(rt.asr_engine, "sensevoice")
                self.assertIn("native contextual hotwords", rt.asr_fallback_reason)
