"""Single-source loader for config/robot_actions.yaml shared across Brain Server modules."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any, Dict, List, Tuple

import yaml


def resolve_project_root() -> Path:
    env_root = (os.environ.get("AGIBOT_PROJECT_ROOT", "") or os.environ.get("AGIBOT_TOUR_GUIDE_ROOT", "")).strip()
    if env_root:
        return Path(env_root)
    here = Path(__file__).resolve()
    for parent in here.parents:
        if (parent / "config" / "robot_actions.yaml").exists() or (parent / "config" / "floor_scene_graph.yaml").exists():
            return parent
    return Path.cwd()


PROJECT_ROOT = resolve_project_root()
DEFAULT_ROBOT_ACTIONS_PATH = PROJECT_ROOT / "config" / "robot_actions.yaml"


def _load_actions_yaml() -> Dict[str, Any]:
    if not DEFAULT_ROBOT_ACTIONS_PATH.is_file():
        return {}
    try:
        raw = yaml.safe_load(DEFAULT_ROBOT_ACTIONS_PATH.read_text(encoding="utf-8"))
        return raw if isinstance(raw, dict) else {}
    except Exception:
        return {}


_RAW = _load_actions_yaml()
_RAW_EXPR_LIST: List[Dict[str, Any]] = [e for e in (_RAW.get("expressions") or []) if isinstance(e, dict) and e.get("id")]
_RAW_GEST_LIST: List[Dict[str, Any]] = [g for g in (_RAW.get("gestures") or []) if isinstance(g, dict) and g.get("id")]

EMOTION_ALIASES: Dict[str, str] = {}
TOOL_EXPRESSION_IDS: List[str] = []
PROMPT_EXPRESSION_CUES: List[str] = []
for _entry in _RAW_EXPR_LIST:
    _eid = str(_entry["id"]).strip()
    EMOTION_ALIASES[_eid.lower()] = _eid
    for _al in _entry.get("aliases") or []:
        _al_s = str(_al).strip().lower()
        if _al_s:
            EMOTION_ALIASES[_al_s] = _eid
    if _entry.get("in_tool_enum"):
        TOOL_EXPRESSION_IDS.append(_eid)
    if _entry.get("in_prompt_cues"):
        PROMPT_EXPRESSION_CUES.append(_eid)

GESTURE_ALIASES: Dict[str, str] = {}
TOOL_GESTURE_IDS: List[str] = []
PROMPT_GESTURE_CUES: List[str] = []
_raw_cn_rules: List[Tuple[int, Tuple[str, ...], str]] = []
for _entry in _RAW_GEST_LIST:
    _gid = str(_entry["id"]).strip()
    GESTURE_ALIASES[_gid.lower()] = _gid
    for _al in _entry.get("aliases") or []:
        _al_s = str(_al).strip().lower()
        if _al_s:
            GESTURE_ALIASES[_al_s] = _gid
    if _entry.get("in_tool_enum"):
        TOOL_GESTURE_IDS.append(_gid)
    if _entry.get("in_prompt_cues"):
        PROMPT_GESTURE_CUES.append(_gid)
    _phrases = tuple(str(p).strip() for p in (_entry.get("cn_phrases") or []) if str(p).strip())
    if _phrases:
        _max_len = max(len(p) for p in _phrases)
        _raw_cn_rules.append((_max_len, _phrases, _gid))

# Sort longest phrase-group first so specific phrases (e.g. 转身挥手/胸前挥手/轻轻挥手) match before generic 挥手
_raw_cn_rules.sort(key=lambda item: item[0], reverse=True)
GESTURE_IMPERATIVE_RULES: Tuple[Tuple[Tuple[str, ...], str], ...] = tuple(
    (phrases, gid) for _ml, phrases, gid in _raw_cn_rules
)
