"""Single-source gesture & facial expression catalog loaded from config/robot_actions.yaml.

Shared by agibot_x2_hal, brain_server (action_tags, schemas, local_omni), and web_console
so preset areas/IDs, LLM tool enums, [GESTURE:]/[EMOTION:] tags, and Chinese phrase rules never drift.
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import yaml

# Canonical repo root discovered relative to this file (never hardcoded to a developer home dir)
_PACKAGE_ROOT = Path(__file__).resolve()


def _find_robot_actions_yaml() -> Optional[Path]:
    env_p = os.environ.get("ROBOT_ACTIONS_YAML", "").strip()
    if env_p:
        cand = Path(env_p)
        if cand.is_file():
            return cand
    for parent in _PACKAGE_ROOT.parents:
        cand = parent / "config" / "robot_actions.yaml"
        if cand.is_file():
            return cand
    cwd_cand = Path.cwd() / "config" / "robot_actions.yaml"
    if cwd_cand.is_file():
        return cwd_cand
    return None


def _find_verified_actions_yaml() -> Optional[Path]:
    env_p = os.environ.get("ROBOT_ACTIONS_VERIFIED_YAML", "").strip()
    if env_p:
        cand = Path(env_p)
        if cand.is_file():
            return cand
    base = _find_robot_actions_yaml()
    if base is not None:
        sib = base.parent / "robot_actions_verified.yaml"
        if sib.is_file():
            return sib
    for parent in _PACKAGE_ROOT.parents:
        cand = parent / "config" / "robot_actions_verified.yaml"
        if cand.is_file():
            return cand
    cwd_cand = Path.cwd() / "config" / "robot_actions_verified.yaml"
    if cwd_cand.is_file():
        return cwd_cand
    return None


def load_verified_whitelist(path: Optional[Path] = None) -> Optional[Dict[str, Any]]:
    """Load on-robot probed verified motion whitelist if present (config/robot_actions_verified.yaml)."""
    target = Path(path) if path is not None else _find_verified_actions_yaml()
    if target is None or not target.is_file():
        return None
    try:
        data = yaml.safe_load(target.read_text(encoding="utf-8"))
        if isinstance(data, dict):
            return data
    except Exception:
        return None
    return None


def _load_raw_catalog() -> Dict[str, Any]:
    path = _find_robot_actions_yaml()
    if path is not None:
        try:
            data = yaml.safe_load(path.read_text(encoding="utf-8"))
            if isinstance(data, dict):
                return data
        except Exception:
            pass
    return {}


_RAW = _load_raw_catalog()

DEFAULT_EMOJI_PRIORITY: int = int(_RAW.get("default_emoji_priority", 80))

SPEAKING_RANDOM_MOTION_ID: int = 6001
SPEAKING_RANDOM_AREAS: Tuple[int, ...] = tuple(range(21, 49))
# SOC0 2026-12-12: measured non-idle spans, not nominal CSV durations.
LONG_SPEAKING_AREAS = {23: 31.8, 24: 30.999, 32: 32.999, 46: 33.3, 47: 32.398}
AUTO_SPEAKING_AREAS = tuple(a for a in SPEAKING_RANDOM_AREAS if a not in LONG_SPEAKING_AREAS)
# Areas 26 (24.89s) & 38 (22.21s) are also measured >20s; prefer shorter clips for auto speech accompaniment.
EXTENDED_LONG_SPEAKING_AREAS = frozenset({23, 24, 26, 32, 38, 46, 47})
SHORT_SPEAKING_AREAS = tuple(a for a in SPEAKING_RANDOM_AREAS if a not in EXTENDED_LONG_SPEAKING_AREAS)
SPEECH_BOUND_GESTURE_IDS = frozenset(
    {"speak", "talking", "speak_left", "present_right_open", "explain_gesture", "nod", "gentle_yield"}
)

SPEAKING_ACCOMPANIMENT_GESTURES: Tuple[str, ...] = tuple(
    str(x)
    for x in (
        _RAW.get("speaking_accompaniment")
        or ("speak", "speak", "speak", "nod", "gentle_yield")
    )
)

GESTURE_FALLBACK_AREAS: Dict[int, Tuple[int, ...]] = {
    int(k): tuple(int(v) for v in (vals or ()))
    for k, vals in (
        _RAW.get("gesture_fallback_areas")
        or {11: [3, 2, 1, 8], 8: [11, 3, 2], 3: [2, 1, 11], 2: [3, 1, 11], 1: [2, 3, 11]}
    ).items()
}

# Build canonical lookup tables from YAML entries
EXPRESSION_EMOJI_MAP: Dict[str, int] = {}
PRESET_EXPRESSIONS: List[Dict[str, Any]] = []
TOOL_EXPRESSION_ENUM: List[str] = []
PROMPT_EXPRESSION_CUES: List[str] = []
EMOTION_TAG_ALIASES: Dict[str, str] = {}

for _item in _RAW.get("expressions") or []:
    if not isinstance(_item, dict) or not _item.get("id"):
        continue
    _eid = str(_item["id"]).strip().lower()
    _val = int(_item.get("emoji_id", 1))
    EXPRESSION_EMOJI_MAP[_eid] = _val
    EMOTION_TAG_ALIASES[_eid] = _eid
    for _al in _item.get("aliases") or []:
        _al_low = str(_al).strip().lower()
        if not _al_low:
            continue
        EXPRESSION_EMOJI_MAP[_al_low] = _val
        # Keep backwards-compatible canonical names for specific emotion tags
        EMOTION_TAG_ALIASES[_al_low] = _al_low if _al_low in (
            "idle", "smile", "smile_welcome", "polite_smile", "confused", "focused", "close", "open", "charging"
        ) else _eid
    if _item.get("in_preset_ui", True):
        PRESET_EXPRESSIONS.append(
            {
                "id": _eid,
                "label": str(_item.get("label") or _eid),
                "emoji_id": _val,
                "category": str(_item.get("category") or "基础"),
            }
        )
    if _item.get("in_tool_enum", False):
        TOOL_EXPRESSION_ENUM.append(_eid)
    if _item.get("in_prompt_cues", False):
        PROMPT_EXPRESSION_CUES.append(_eid)

# Explicitly ensure close/open/charging emoji IDs match X2 GetEmotionResources
EXPRESSION_EMOJI_MAP.update({"close": 40, "open": 50, "charging": 220})

GESTURE_PRESET_MAP: Dict[str, Tuple[int, int]] = {}
GESTURE_ALIAS_MAP: Dict[str, str] = {}
GESTURE_TAG_ALIASES: Dict[str, str] = {}
PRESET_GESTURES: List[Dict[str, Any]] = []
TOOL_GESTURE_ENUM: List[str] = []
PROMPT_GESTURE_CUES: List[str] = []
_CN_RULES_LIST: List[Tuple[Tuple[str, ...], str]] = []

for _g in _RAW.get("gestures") or []:
    if not isinstance(_g, dict) or not _g.get("id"):
        continue
    _gid = str(_g["id"]).strip().lower()
    _area = int(_g.get("area", 21))
    _motion = int(_g.get("motion", SPEAKING_RANDOM_MOTION_ID))
    GESTURE_PRESET_MAP[_gid] = (_area, _motion)
    GESTURE_TAG_ALIASES[_gid] = _gid
    for _al in _g.get("aliases") or []:
        _al_low = str(_al).strip().lower()
        if not _al_low:
            continue
        # Preserve legacy canonical keys in GESTURE_PRESET_MAP for direct lookups
        if _al_low in ("wave_hand", "bow", "sweetheart", "light_wave", "polite_request_open", "point_head"):
            GESTURE_PRESET_MAP[_al_low] = (_area, _motion)
            GESTURE_TAG_ALIASES[_al_low] = _al_low
        else:
            GESTURE_ALIAS_MAP[_al_low] = _gid
            GESTURE_TAG_ALIASES[_al_low] = _gid
    if _g.get("in_preset_ui", True):
        PRESET_GESTURES.append(
            {
                "id": _gid,
                "label": str(_g.get("label") or _gid),
                "control_area": _area,
                "motion_id": _motion,
                "category": str(_g.get("category") or "互动"),
                "verified": bool(_g.get("verified", True)),
            }
        )
    if _g.get("in_tool_enum", False):
        TOOL_GESTURE_ENUM.append(_gid)
    if _g.get("in_prompt_cues", False):
        PROMPT_GESTURE_CUES.append(_gid)
    _cn = tuple(str(x).strip() for x in (_g.get("cn_phrases") or []) if str(x).strip())
    if _cn:
        _CN_RULES_LIST.append((_cn, _gid))

# Keep legacy [GESTURE:wave] -> wave_hand tag mapping while HAL alias wave -> wave_welcome
GESTURE_ALIAS_MAP.setdefault("wave", "wave_welcome")
GESTURE_TAG_ALIASES["wave"] = "wave_hand"

# Sort CN phrase rules longest-phrase-first so specific multi-char phrases ("三连拍", "低空飞吻", "胸前挥手") win
_CN_RULES_LIST.sort(key=lambda pair: max((len(k) for k in pair[0]), default=0), reverse=True)
_CN_GESTURE_PHRASE_RULES: Tuple[Tuple[Tuple[str, ...], str], ...] = tuple(_CN_RULES_LIST)


def get_preset_gestures(verified_yaml_path: Optional[Path] = None) -> List[Dict[str, Any]]:
    """Return UI preset gestures with dynamic verified status overlaid from robot_actions_verified.yaml."""
    wl = load_verified_whitelist(verified_yaml_path)
    if not wl:
        return [dict(item) for item in PRESET_GESTURES]
    verified_ids = {str(x).strip().lower() for x in (wl.get("verified_gesture_ids") or []) if str(x).strip()}
    verified_motion_ids: set[int] = set()
    for mid in wl.get("verified_motion_ids") or []:
        try:
            verified_motion_ids.add(int(mid))
        except (TypeError, ValueError):
            pass
    has_override = bool(verified_ids or verified_motion_ids)
    out: List[Dict[str, Any]] = []
    for item in PRESET_GESTURES:
        row = dict(item)
        if has_override:
            gid = str(row.get("id", "")).strip().lower()
            try:
                mid_val = int(row.get("motion_id", 0))
            except (TypeError, ValueError):
                mid_val = 0
            row["verified"] = (gid in verified_ids) or (mid_val in verified_motion_ids)
        out.append(row)
    return out


def resolve_gesture_id(raw_gesture: str) -> str:
    """Resolve English/Chinese gesture names & ASR homophones into a canonical GESTURE_PRESET_MAP key."""
    tok = str(raw_gesture or "").strip()
    if not tok:
        return ""
    low = tok.lower().replace("-", "_").replace(" ", "_")
    if low in GESTURE_PRESET_MAP:
        return low
    if low in GESTURE_ALIAS_MAP:
        return GESTURE_ALIAS_MAP[low]
    compact = low.replace("_", "")
    if compact in GESTURE_ALIAS_MAP:
        return GESTURE_ALIAS_MAP[compact]
    for kws, gid in _CN_GESTURE_PHRASE_RULES:
        if any(k in tok or k in low for k in kws):
            return gid
    return low
