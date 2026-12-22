"""Regression guard tests:
1. Repo-wide Python static AST + symtable undefined-global guard & Mixin MRO method resolution check.
2. Voice pipeline subtraction (VQE RMS=18 default, env override, no idle Silero block, quiet speech Silero boost, AGC 24dB, optional FSMN-VAD).
3. Mapping & pure localization decoupling (enable_terrain_analysis conditional launch, live preview while waiting, /api/slam/localization, unload cleanup).
4. Hidden full-chain regressions (AimDKX2HAL /slam/localized_odom priority, _search_kb_room_for_object raw/ dir scan).
"""

from __future__ import annotations

import ast
import builtins
import importlib.util
import io
import json
import os
import queue
import shutil
import struct
import symtable
import sys
import tempfile
import threading
import time
import unittest
import wave
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

try:
    import numpy as np  # type: ignore
except ImportError:  # pragma: no cover
    np = None  # type: ignore


REPO_ROOT = Path(__file__).resolve().parents[1]
for p in (
    REPO_ROOT,
    REPO_ROOT / "ros2_ws/src/agibot_x2_hal",
    REPO_ROOT / "ros2_ws/src/tour_guide_fsm",
    REPO_ROOT / "ros2_ws/src/tour_guide_bringup",
    REPO_ROOT / "services/brain_server",
    REPO_ROOT / "services/web_console",
):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

HAS_NUMPY = np is not None
HAS_FLASK = importlib.util.find_spec("flask") is not None
SAMPLE_SG_PATH = REPO_ROOT / "tests/fixtures/sample_scene_graph.yaml"

_SKIP_DIR_PARTS = {"build", "install", "log", "__pycache__", "node_modules", ".git", "dist"}
_BUILTIN_NAMES = set(dir(builtins)) | {
    "__name__",
    "__file__",
    "__package__",
    "__spec__",
    "__doc__",
    "__all__",
    "__builtins__",
    "__cached__",
    "__loader__",
    "__path__",
    "WindowsError",
}


def _iter_repo_py_files() -> list[Path]:
    files: list[Path] = []
    for base in (REPO_ROOT / "ros2_ws/src", REPO_ROOT / "services"):
        if not base.is_dir():
            continue
        for f in sorted(base.rglob("*.py")):
            if any(part in _SKIP_DIR_PARTS for part in f.parts):
                continue
            files.append(f)
    return files


def _collect_type_checking_names(tree: ast.AST) -> set[str]:
    names: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.If):
            test = node.test
            is_tc = (isinstance(test, ast.Name) and test.id == "TYPE_CHECKING") or (
                isinstance(test, ast.Attribute) and test.attr == "TYPE_CHECKING"
            )
            if is_tc:
                for sub in node.body:
                    for item in ast.walk(sub):
                        if isinstance(item, ast.alias):
                            names.add(item.asname or item.name.split(".")[0])
                        elif isinstance(item, ast.Name) and isinstance(item.ctx, ast.Store):
                            names.add(item.id)
    return names


def _walk_symtable_undefined_globals(
    table: symtable.SymbolTable,
    mod_defined: set[str],
    tc_names: set[str],
    out: list[tuple[str, str]],
) -> None:
    ttype = table.get_type()
    for sym in table.get_symbols():
        name = sym.get_name()
        if name in _BUILTIN_NAMES or name in tc_names:
            continue
        # Class bodies can evaluate descriptors/bases using enclosing or module symbols,
        # and type annotations / is_global() mark references at module scope.
        if sym.is_global() and not sym.is_local() and not sym.is_imported():
            if name not in mod_defined:
                out.append((table.get_name(), name))
        elif ttype == "module" and sym.is_referenced() and not (sym.is_local() or sym.is_imported() or sym.is_parameter()):
            if name not in mod_defined:
                out.append((table.get_name(), name))
    for child in table.get_children():
        _walk_symtable_undefined_globals(child, mod_defined, tc_names, out)


def _encode_wav_pcm16(samples: list[int], sr: int = 16000) -> bytes:
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes(struct.pack(f"<{len(samples)}h", *samples))
    return buf.getvalue()


class TestRepoStaticAstAndMixinGuard(unittest.TestCase):
    def test_all_python_files_parse_and_have_no_undefined_globals(self) -> None:
        py_files = _iter_repo_py_files()
        self.assertGreater(len(py_files), 40, "Expected to audit full ros2_ws/src and services Python tree")
        failures: list[str] = []

        for py_file in py_files:
            src = py_file.read_text(encoding="utf-8")
            try:
                tree = ast.parse(src, filename=str(py_file))
            except SyntaxError as exc:
                failures.append(f"{py_file.relative_to(REPO_ROOT)}: SyntaxError: {exc}")
                continue

            # Check `from __future__ import ...` ordering (Python rejects it after code statements)
            seen_non_future = False
            for idx, stmt in enumerate(tree.body):
                if idx == 0 and isinstance(stmt, ast.Expr) and isinstance(stmt.value, ast.Constant) and isinstance(stmt.value.value, str):
                    continue
                if isinstance(stmt, ast.ImportFrom) and stmt.module == "__future__":
                    if seen_non_future:
                        failures.append(f"{py_file.relative_to(REPO_ROOT)}: late __future__ import at line {stmt.lineno}")
                else:
                    seen_non_future = True

            # Skip module undefined-global check ONLY if file uses `from x import *`
            has_star_import = any(
                isinstance(n, ast.ImportFrom) and any(a.name == "*" for a in n.names)
                for n in ast.walk(tree)
            )
            if has_star_import:
                continue

            st = symtable.symtable(src, str(py_file), "exec")
            mod_defined = {
                s.get_name()
                for s in st.get_symbols()
                if s.is_local() or s.is_imported() or s.is_assigned()
            }
            tc_names = _collect_type_checking_names(tree)
            undef: list[tuple[str, str]] = []
            _walk_symtable_undefined_globals(st, mod_defined, tc_names, undef)
            for scope_name, g_name in undef:
                failures.append(f"{py_file.relative_to(REPO_ROOT)} [{scope_name}]: undefined global `{g_name}`")

        self.assertEqual(failures, [], "Static AST/symtable failures:\n" + "\n".join(failures))

    def test_mixin_self_method_calls_resolve_on_composed_classes(self) -> None:
        from agibot_x2_hal.aimdk_x2_hal import AimDKX2HAL
        from web_console.state_bridge import TourConsoleBridge

        checks = [
            (
                AimDKX2HAL,
                [
                    REPO_ROOT / "ros2_ws/src/agibot_x2_hal/agibot_x2_hal/hal_audio_mixin.py",
                    REPO_ROOT / "ros2_ws/src/agibot_x2_hal/agibot_x2_hal/hal_gesture_mixin.py",
                    REPO_ROOT / "ros2_ws/src/agibot_x2_hal/agibot_x2_hal/hal_motion_mixin.py",
                ],
            ),
            (
                TourConsoleBridge,
                [
                    REPO_ROOT / "services/web_console/web_console/bridge_scene_kb_mixin.py",
                    REPO_ROOT / "services/web_console/web_console/bridge_slam_mixin.py",
                ],
            ),
        ]
        missing: list[str] = []
        for cls, mixin_files in checks:
            for mf in mixin_files:
                tree = ast.parse(mf.read_text(encoding="utf-8"), filename=str(mf))
                for node in ast.walk(tree):
                    if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute):
                        if isinstance(node.func.value, ast.Name) and node.func.value.id == "self":
                            meth = node.func.attr
                            if not hasattr(cls, meth):
                                missing.append(f"{mf.name}: self.{meth}() missing on {cls.__name__}")
        self.assertEqual(missing, [], "Broken Mixin MRO method calls:\n" + "\n".join(missing))


class TestMinimalAudioSubtraction(unittest.TestCase):
    def test_vqe_defaults_pass_low_rms_speech_and_still_block_playback_echo(self) -> None:
        import tour_guide_fsm.x2_multimodal_bridge as mb
        from tour_guide_fsm.x2_multimodal_bridge import PlayStateEchoGate, X2MultimodalBridge

        fake_qos_enum = SimpleNamespace(BEST_EFFORT=1, VOLATILE=2, KEEP_LAST=3)
        params: dict[str, object] = {}

        class _HarnessBridge(mb.X2MultimodalBridge):
            def __init__(self):
                mb.X2MultimodalBridge.__init__(self)

            def declare_parameter(self, name, default):
                params[name] = default

            def get_parameter(self, name):
                if name in ("enable_vision_bridge", "enable_audio_bridge", "enable_rgbd_locator"):
                    return SimpleNamespace(get_parameter_value=lambda: SimpleNamespace(bool_value=False))
                if name == "status_topic":
                    return SimpleNamespace(get_parameter_value=lambda: SimpleNamespace(string_value=""))
                val = params[name]
                if isinstance(val, bool):
                    pv = SimpleNamespace(bool_value=val, value=val)
                elif isinstance(val, float):
                    pv = SimpleNamespace(double_value=val, value=val)
                elif isinstance(val, int):
                    pv = SimpleNamespace(integer_value=val, value=val)
                else:
                    pv = SimpleNamespace(string_value=str(val), value=val)
                return SimpleNamespace(get_parameter_value=lambda _pv=pv: _pv)

            def create_publisher(self, *args, **kwargs):
                return SimpleNamespace(publish=lambda *_a, **_kw: None)

            def create_subscription(self, *args, **kwargs):
                return SimpleNamespace()

            def create_timer(self, *args, **kwargs):
                return SimpleNamespace()

            def get_logger(self):
                return SimpleNamespace(info=lambda *_a: None, warn=lambda *_a: None, warning=lambda *_a: None)

        env_clean = {k: v for k, v in os.environ.items() if k not in ("X2_VQE_MIN_RMS", "X2_VQE_STITCH_WINDOW_S")}
        with (
            mock.patch.dict(os.environ, env_clean, clear=True),
            mock.patch("builtins.super", return_value=SimpleNamespace(__init__=lambda *_a, **_kw: None)),
            mock.patch.object(mb, "QoSProfile", side_effect=lambda **kw: SimpleNamespace(**kw)),
            mock.patch.object(mb, "ReliabilityPolicy", fake_qos_enum),
            mock.patch.object(mb, "DurabilityPolicy", fake_qos_enum),
            mock.patch.object(mb, "HistoryPolicy", fake_qos_enum),
        ):
            inst = _HarnessBridge()

        self.assertAlmostEqual(inst.vqe_min_rms, .0008 * 32768, places=2)
        self.assertAlmostEqual(inst.vqe_stitch_window_s, 0.0, places=2)

        # Idle 1-2m quiet VQE utterance (rms=45) must pass even if raw Silero would be conservative
        inst._play_state_gate = PlayStateEchoGate()
        inst._silero_vad = SimpleNamespace(available=True, score_pcm16_16k=mock.Mock())
        quiet_speech = struct.pack("<3200h", *([90, -90, 0, 0, 0, 0, 0, 0] * 400))
        with mock.patch.object(mb, "String", side_effect=lambda data="": SimpleNamespace(data=data)):
            inst._on_processed_audio(SimpleNamespace(stream_id=7, audio_vad_state=SimpleNamespace(value=1), audio_data=quiet_speech))
            inst._on_processed_audio(SimpleNamespace(stream_id=7, audio_vad_state=SimpleNamespace(value=3), audio_data=quiet_speech))
        self.assertEqual(inst._audio_q.qsize(), 1)
        inst._silero_vad.score_pcm16_16k.assert_not_called()

        # Playback echo residual must still be dropped
        inst._audio_q.get_nowait()
        inst._play_state_gate.on_play_state(1, time.monotonic())
        echo_chunk = struct.pack("<3200h", *([85, -85] * 1600))
        with mock.patch.object(mb, "String", side_effect=lambda data="": SimpleNamespace(data=data)):
            inst._on_processed_audio(SimpleNamespace(stream_id=8, audio_vad_state=SimpleNamespace(value=1), audio_data=echo_chunk))
            inst._on_processed_audio(SimpleNamespace(stream_id=8, audio_vad_state=SimpleNamespace(value=3), audio_data=echo_chunk))
        self.assertEqual(inst._audio_q.qsize(), 0)

    @unittest.skipIf(not HAS_NUMPY, "numpy required")
    def test_silero_peak_norm_and_speech_service_defaults(self) -> None:
        from tour_guide_fsm.silero_vad_onnx import SileroVadOnnx

        vad = SileroVadOnnx()
        if vad.available:
            # Digital floor (< peak 40) stays un-amplified -> rejected
            floor_rep = vad.score_pcm16_16k(struct.pack("<16000h", *([20, -20] * 8000)))
            self.assertFalse(floor_rep.is_speech)

            # Quiet speech-like band (peak ~ 600 >= 40) is peak-normalized so step_chunk_float sees peak=0.5
            seen_peaks: list[float] = []
            orig_step = vad.step_chunk_float

            def _spy_step(chunk, state):
                seen_peaks.append(float(np.max(np.abs(chunk))))
                return orig_step(chunk, state)

            with mock.patch.object(vad, "step_chunk_float", side_effect=_spy_step):
                vad.score_pcm16_16k(struct.pack("<16000h", *([600, -600] * 8000)))
            self.assertTrue(seen_peaks)
            self.assertAlmostEqual(max(seen_peaks), 0.5, places=3)

        if importlib.util.find_spec("fastapi"):
            from brain_server import speech_service as ss

            # -54 dBFS speech should receive > 14 dB gain under 24 dB max_gain_db ceiling
            quiet_speech = [int(220 * ((i % 16) - 8) / 8.0) for i in range(16000)]
            wav_in = _encode_wav_pcm16(quiet_speech, sr=16000)
            _wav_out, stats = ss.preprocess_asr_audio(wav_in, suffix=".wav")
            self.assertFalse(stats["is_silence"])
            self.assertGreater(float(stats["gain_db"]), 14.0)
            self.assertLessEqual(float(stats["gain_db"]), 24.05)

            # SenseVoice skips FSMN-VAD by default unless SENSEVOICE_ENABLE_FSMN_VAD=1
            fake_funasr = SimpleNamespace(AutoModel=mock.Mock(return_value=object()))
            rt = ss.SpeechRuntime()
            with (
                mock.patch.object(rt, "_find_model_dir", return_value=Path("/tmp/fake_sv")),
                mock.patch.object(rt, "_find_local_vad_dir", return_value=Path("/tmp/fake_vad")),
                mock.patch.dict(sys.modules, {"funasr": fake_funasr}),
                mock.patch.dict(os.environ, {}, clear=False),
            ):
                os.environ.pop("SENSEVOICE_ENABLE_FSMN_VAD", None)
                rt._load_sensevoice()
                self.assertIsNone(fake_funasr.AutoModel.call_args.kwargs["vad_model"])
                fake_funasr.AutoModel.reset_mock()
                os.environ["SENSEVOICE_ENABLE_FSMN_VAD"] = "1"
                rt._load_sensevoice()
                self.assertEqual(fake_funasr.AutoModel.call_args.kwargs["vad_model"], "/tmp/fake_vad")


class TestMinimalSlamDecouplingAndHiddenRegressions(unittest.TestCase):
    def test_slam_engine_terrain_flag_and_live_preview_no_drop(self) -> None:
        from web_console.slam_engines import SlamEngineManager
        from web_console.slam_monitor import SlamMonitor

        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            mgr = SlamEngineManager(root)
            cmds: list[str] = []

            class _AliveProc:
                pid = 111
                returncode = None

                def poll(self):
                    return None

            with (
                mock.patch.object(mgr, "_fast_lio_available", return_value=True),
                mock.patch.object(mgr, "_pgrep_running", return_value=False),
                mock.patch.object(mgr, "_stop_proc_keys"),
                mock.patch.object(
                    SlamEngineManager,
                    "_spawn_bg",
                    autospec=True,
                    side_effect=lambda _s, _k, cmd, _ln: cmds.append(cmd) or _AliveProc(),
                ),
            ):
                res_no_ta = mgr.ensure_started("fast_lio", ros_attached=True, enable_prior_reloc=False)
                self.assertTrue(res_no_ta["success"])
                self.assertIn("enable_terrain_analysis:=false", cmds[-1])

                ta_bin = root / "ros2_ws/install/terrain_analysis/lib/terrain_analysis/terrainAnalysis"
                ta_bin.parent.mkdir(parents=True, exist_ok=True)
                ta_bin.write_text("#!/bin/sh\n", encoding="utf-8")
                mgr._stop_proc_keys(("fast_lio",))
                mgr._active = "none"
                res_with_ta = mgr.ensure_started("fast_lio", ros_attached=True, enable_prior_reloc=False)
                self.assertTrue(res_with_ta["success"])
                self.assertIn("enable_terrain_analysis:=true", cmds[-1])

                # stop_localization cleanly returns to none/idle
                loc_res = mgr.ensure_localization_running("", ros_attached=True)
                self.assertEqual(loc_res["mode"], "localization")
                stop_res = mgr.stop_localization(ros_attached=True)
                self.assertTrue(stop_res["success"])
                self.assertEqual(mgr._active, "none")

            # SlamMonitor._on_pointcloud must NOT drop raw chest LiDAR while waiting for FAST-LIO2
            mon = SlamMonitor(root)
            try:
                mon._mapping_active = True
                mon._accumulate_enabled = True
                mon.engine_manager._selected = "fast_lio"
                with mock.patch.object(mon.clouds, "push_ros_message") as push_mock:
                    mon._on_pointcloud(SimpleNamespace(), is_chest_lidar=True, is_full_lidar=True)
                push_mock.assert_called_once()
                self.assertFalse(push_mock.call_args.kwargs["accumulate"])
            finally:
                mon.shutdown()

    @unittest.skipIf(not HAS_FLASK, "flask required")
    def test_localization_api_and_hidden_regressions(self) -> None:
        from agibot_x2_hal.aimdk_x2_hal import AimDKX2HAL
        from web_console import flask_app as flask_mod
        from web_console.state_bridge import TourConsoleBridge

        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            cfg = root / "config"
            cfg.mkdir(parents=True, exist_ok=True)
            sc_path = cfg / "floor_scene_graph.yaml"
            shutil.copy2(SAMPLE_SG_PATH, sc_path)
            raw_kb = root / "data/knowledge_base/raw"
            raw_kb.mkdir(parents=True, exist_ok=True)
            (raw_kb / "lab18.md").write_text("# Room 1802\n超高速光谱成像仪在这里。\n", encoding="utf-8")

            bridge = TourConsoleBridge(scene_graph_path=sc_path, bridge_mode="standalone")
            orig_bridge = flask_mod.bridge
            try:
                # 1) Pure localization endpoint starts and stops without enabling mapping
                app = flask_mod.create_app(custom_bridge=bridge)
                client = app.test_client()
                r_start = client.post("/api/slam/localization", json={"action": "start"})
                self.assertEqual(r_start.status_code, 200)
                st_start = r_start.get_json()
                self.assertTrue(st_start["success"])
                self.assertFalse(bridge.slam_monitor._mapping_active)
                self.assertEqual(bridge.slam_monitor.engine_manager._active, "fast_lio")

                r_stop = client.post("/api/slam/localization", json={"action": "stop"})
                self.assertEqual(r_stop.status_code, 200)
                self.assertFalse(r_stop.get_json()["active"])

                # 2) _search_kb_room_for_object scans data/knowledge_base/raw/*.md
                hit = bridge._search_kb_room_for_object("光谱成像仪")
                self.assertIsNotNone(hit)
                self.assertEqual(hit["room_id"], "1802")
            finally:
                flask_mod.bridge = orig_bridge
                bridge.shutdown()

        # 3) AimDKX2HAL /slam/localized_odom takes priority over /Odometry and /odom
        hal = AimDKX2HAL()

        def _odom(x: float, y: float) -> object:
            return SimpleNamespace(
                pose=SimpleNamespace(
                    pose=SimpleNamespace(
                        position=SimpleNamespace(x=x, y=y),
                        orientation=SimpleNamespace(x=0.0, y=0.0, z=0.0, w=1.0),
                    )
                )
            )

        hal._on_odom(_odom(4.2, -1.3), source="prior_reloc")
        hal._on_odom(_odom(0.5, 0.5), source="slam")
        hal._on_odom(_odom(9.9, 9.9), source="odom")
        self.assertAlmostEqual(hal._current_pose.x, 4.2, places=2)
        self.assertAlmostEqual(hal._current_pose.y, -1.3, places=2)


if __name__ == "__main__":
    unittest.main()
