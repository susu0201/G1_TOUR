"""Phase 4 regression tests: modularization of HAL/Bridge, unified object lexicon, and FSM dead-branch removal."""

from __future__ import annotations

import ast
import json
import sys
import unittest
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
for p in (
    ROOT,
    ROOT / "ros2_ws/src/agibot_x2_hal",
    ROOT / "ros2_ws/src/tour_guide_fsm",
    ROOT / "services/brain_server",
    ROOT / "services/web_console",
):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from agibot_x2_hal.aimdk_x2_hal import (
    EXPRESSION_EMOJI_MAP,
    GESTURE_FALLBACK_AREAS,
    GESTURE_PRESET_MAP,
    MOTION_WARM_HOLD_S,
    POST_MOTION_GESTURE_SETTLE_S,
    SPEAKING_ACCOMPANIMENT_GESTURES,
    AimDKX2HAL,
    wav_bytes_to_pcm16k,
)
from agibot_x2_hal.base_hal import AgiBotX2HAL
from agibot_x2_hal.hal_audio_mixin import AimDKAudioMixin
from agibot_x2_hal.hal_gesture_mixin import AimDKGestureMixin
from agibot_x2_hal.hal_motion_mixin import AimDKMotionMixin
from brain_server.vision_detector import CN_TO_EN_OBJECT_PROMPTS, expand_object_prompts
from web_console.bridge_scene_kb_mixin import SceneKbBridgeMixin
from web_console.bridge_slam_mixin import SlamBridgeMixin
from web_console.object_discovery import canonicalize_discovery_label
from web_console.state_bridge import _FSM_SPEAKING_TOOLS, TourConsoleBridge, _Ros2ConsoleClient


class TestPhase4ArchitectureRegression(unittest.TestCase):
    def test_state_bridge_and_hal_modular_inheritance_and_exports(self) -> None:
        self.assertTrue(issubclass(TourConsoleBridge, SlamBridgeMixin))
        self.assertTrue(issubclass(TourConsoleBridge, SceneKbBridgeMixin))
        self.assertIsNotNone(_Ros2ConsoleClient)
        self.assertEqual(set(_FSM_SPEAKING_TOOLS), {"explain_device", "return_to_standby"})

        self.assertTrue(issubclass(AimDKX2HAL, AimDKMotionMixin))
        self.assertTrue(issubclass(AimDKX2HAL, AimDKGestureMixin))
        self.assertTrue(issubclass(AimDKX2HAL, AimDKAudioMixin))
        self.assertTrue(issubclass(AimDKX2HAL, AgiBotX2HAL))
        self.assertGreater(MOTION_WARM_HOLD_S, 0.0)
        self.assertGreater(POST_MOTION_GESTURE_SETTLE_S, 0.0)
        self.assertIn("present_right_open", GESTURE_PRESET_MAP)
        self.assertIn("happy", EXPRESSION_EMOJI_MAP)
        self.assertTrue(callable(wav_bytes_to_pcm16k))
        self.assertGreater(len(SPEAKING_ACCOMPANIMENT_GESTURES), 0)
        self.assertGreater(len(GESTURE_FALLBACK_AREAS), 0)

        sb_lines = (ROOT / "services/web_console/web_console/state_bridge.py").read_text(encoding="utf-8").splitlines()
        hal_lines = (ROOT / "ros2_ws/src/agibot_x2_hal/agibot_x2_hal/aimdk_x2_hal.py").read_text(encoding="utf-8").splitlines()
        self.assertLess(len(sb_lines), 2700)
        self.assertLess(len(hal_lines), 1500)

    def test_unified_object_lexicon_consistency(self) -> None:
        lex_path = ROOT / "config" / "object_lexicon.json"
        self.assertTrue(lex_path.is_file())
        lex = json.loads(lex_path.read_text(encoding="utf-8"))
        self.assertIn("cn_to_en_object_prompts", lex)
        self.assertIn("灭火器", CN_TO_EN_OBJECT_PROMPTS)

        prompts, _ = expand_object_prompts("橙色柜子")
        self.assertTrue(any("orange" in p and "cabinet" in p for p in prompts))

        canon, color_en, _ = canonicalize_discovery_label("红色灭火器")
        self.assertEqual(canon, "fire extinguisher")
        self.assertEqual(color_en, "red")

        # Fallback path inside state_bridge when brain_server.vision_detector isn't importable
        with mock.patch.dict(sys.modules, {"brain_server.vision_detector": None}):
            fb = TourConsoleBridge._expand_prompt_en_for_query("绿幕")
            self.assertIn("green", fb.lower())
            fb2 = TourConsoleBridge._expand_prompt_en_for_query("橙色柜子")
            self.assertIn("orange", fb2.lower())
            self.assertIn("cabinet", fb2.lower())

    def test_fsm_node_no_unreachable_duplicate_command_branches(self) -> None:
        fsm_path = ROOT / "ros2_ws/src/tour_guide_fsm/tour_guide_fsm/fsm_node.py"
        src = fsm_path.read_text(encoding="utf-8")
        tree = ast.parse(src)

        node_cls = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == "TourGuideFsmNode")
        handle_cmd = next(f for f in node_cls.body if isinstance(f, ast.FunctionDef) and f.name == "_handle_command")
        handle_locked = next(
            f for f in node_cls.body if isinstance(f, ast.FunctionDef) and f.name == "_handle_command_locked"
        )

        # Removed dead branches must NOT appear as string constants inside _handle_command_locked
        locked_src = ast.get_source_segment(src, handle_locked) or ""
        for dead_cmd in ('"set_volume"', '"builtin_voice_on"', '"builtin_voice_off"', '"approach_object"', '"speak_onboard_tts"'):
            self.assertNotIn(dead_cmd, locked_src, f"Dead branch {dead_cmd} still present in _handle_command_locked")

        # Active _handle_command speak_onboard_tts branch passes suppress_gesture=True cleanly (no stray gesture trigger)
        cmd_src = ast.get_source_segment(src, handle_cmd) or ""
        self.assertIn('"speak_onboard_tts"', cmd_src)
        self.assertIn("suppress_gesture=True", cmd_src)
        self.assertNotIn("trigger_speaking_gesture_once", cmd_src)


if __name__ == "__main__":
    unittest.main()
