"""Spoken-Chinese text normalization & streaming sentence segmentation for CosyVoice2 TTS.

Never mutates text shown in the Web Console UI; only converts text right before TTS synthesis.
"""

from __future__ import annotations

import math
import os
import re
import tempfile
import threading
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import yaml

_CONFIG_LOCK = threading.RLock()

_DIGITS_CN = "零一二三四五六七八九"
_UNITS_SMALL = ("", "十", "百", "千")
_UNITS_BIG = ("", "万", "亿", "兆")

_DEFAULT_ROOM_MAP: Dict[str, str] = {
    "1801": "幺八零一",
    "1802": "幺八零二",
    "1803": "幺八零三",
    "1804": "幺八零四",
    "1805": "幺八零五",
    "1806": "幺八零六",
    "1807": "幺八零七",
    "1808": "幺八零八",
    "1809": "幺八零九",
    "1810": "幺八一零",
    "1811": "幺八一一",
    "1812": "幺八一二",
    "1813": "幺八一三",
    "1814": "幺八一四",
}

_DEFAULT_TERMS: List[Tuple[str, str]] = [
    (r"(?<![A-Za-z0-9])RTX\s*5090(?![A-Za-z0-9])", "五零九零"),
    (r"(?<!\d)5090(?!\d)", "五零九零"),
    (r"(?<![A-Za-z0-9])RTX\s*4090(?![A-Za-z0-9])", "四零九零"),
    (r"(?<!\d)4090(?!\d)", "四零九零"),
    (r"(?<![A-Za-z0-9])18[Ff](?![A-Za-z0-9])", "十八层"),
    (r"(?<![A-Za-z0-9])Unitree\s*G1(?![A-Za-z0-9])", "宇树G一"),
    (r"(?<![A-Za-z0-9])Unitree(?![A-Za-z0-9])", "宇树"),
    (r"(?<![A-Za-z0-9])G1(?![A-Za-z0-9])", "G一"),
    (r"(?<![A-Za-z0-9])5G(?![A-Za-z0-9])", "五G"),
    (r"(?<![A-Za-z0-9])D435i(?![A-Za-z0-9])", "D四三五i"),
    (r"(?<![A-Za-z0-9])MID-?360\s*激光雷达", "三六零激光雷达"),
    (r"(?<![A-Za-z0-9])MID-?360(?![A-Za-z0-9])", "三六零激光雷达"),
    (r"(?<![A-Za-z])FPS(?![A-Za-z0-9])", "帧每秒"),
    (r"(?<![A-Za-z])rad/s(?![A-Za-z0-9])", "弧度每秒"),
    (r"(?<![A-Za-z])m/s(?![A-Za-z0-9])", "米每秒"),
    (r"(?<![A-Za-z])km/h(?![A-Za-z0-9])", "公里每小时"),
    (r"(?<![A-Za-z0-9])Wi-?Fi(?![A-Za-z0-9])", "无线网"),
    (r"(?<![A-Za-z0-9])RGB-?D(?![A-Za-z0-9])", "深度视觉"),
    (r"(?<![A-Za-z0-9])POI(?![A-Za-z0-9])", "点位"),
]

_DEFAULT_UNIT_SUFFIXES: Dict[str, str] = {
    "GB": "G",
    "TB": "T",
    "MB": "兆",
    "KB": "K",
    "ms": "毫秒",
    "MHz": "兆赫兹",
    "kHz": "千赫兹",
    "Hz": "赫兹",
    "cm": "厘米",
    "mm": "毫米",
    "kg": "公斤",
    "°C": "摄氏度",
    "℃": "摄氏度",
    "°": "度",
}

_CONFIG_CACHE: Dict[str, Any] = {"path": None, "mtime": None, "data": None}

_DEFAULT_INSTRUCT_TEXT = "用亲切自然、语速适中、清晰热情的科技展厅导览员语气说话<|endofprompt|>"

_DEFAULT_TTS_PRESETS: List[Dict[str, Any]] = [
    {
        "id": "guide_warm",
        "label": "亲切导览（默认）",
        "badge": "默认",
        "mode": "instruct2",
        "prompt_wav": "",
        "instruct_text": _DEFAULT_INSTRUCT_TEXT,
        "description": "自然热情，适合日常展厅讲解",
    },
    {
        "id": "guide_lively",
        "label": "活力迎宾",
        "badge": "活泼",
        "mode": "instruct2",
        "prompt_wav": "/opt/CosyVoice/asset/zero_shot_prompt.wav",
        "instruct_text": "用热情开朗、清脆活泼、充满微笑感的欢迎语气说话<|endofprompt|>",
        "description": "语调明快上扬，适合迎宾与互动",
    },
    {
        "id": "guide_academic",
        "label": "知性沉稳",
        "badge": "专业",
        "mode": "instruct2",
        "prompt_wav": "/opt/CosyVoice/asset/zero_shot_prompt.wav",
        "instruct_text": "用沉稳清晰、吐字利落、专业知性的学术讲解语气说话<|endofprompt|>",
        "description": "克制清晰，适合专家与领导接待",
    },
    {
        "id": "voice_alt_warm",
        "label": "温润备选音色",
        "badge": "备选声线",
        "mode": "instruct2",
        "prompt_wav": "/opt/CosyVoice/asset/cross_lingual_prompt.wav",
        "instruct_text": "用温和自然、清晰沉稳的科技展厅导览员语气说话<|endofprompt|>",
        "description": "CosyVoice2 第二内置声线，温和自然",
    },
    {
        "id": "voice_alt_lively",
        "label": "生动科普（备选）",
        "badge": "备选声线",
        "mode": "instruct2",
        "prompt_wav": "/opt/CosyVoice/asset/cross_lingual_prompt.wav",
        "instruct_text": "用生动热情、富有感染力的展厅科普讲解语气说话<|endofprompt|>",
        "description": "第二内置声线 + 生动感染力",
    },
    {
        "id": "zero_shot_raw",
        "label": "原声复刻",
        "badge": "Zero-Shot",
        "mode": "zero_shot",
        "prompt_wav": "",
        "instruct_text": "",
        "description": "不做风格指令干预，纯参考音色复刻",
    },
]


def strip_endofprompt(text: str) -> str:
    """Remove CosyVoice2 <|endofprompt|> sentinel for clean UI display."""
    return str(text or "").replace("<|endofprompt|>", "").strip()


def ensure_endofprompt(text: str) -> str:
    """Ensure CosyVoice2 instruct_text ends with <|endofprompt|>."""
    clean = strip_endofprompt(text)
    if not clean:
        clean = strip_endofprompt(_DEFAULT_INSTRUCT_TEXT)
    return f"{clean}<|endofprompt|>"


def _resolve_project_root(config_path: Optional[Path] = None) -> Path:
    if config_path is not None:
        resolved = config_path.resolve()
        if resolved.parent.name == "config" and (resolved.parents[1] / "data").exists():
            return resolved.parents[1]
        if (resolved.parent / "data").exists():
            return resolved.parent
    env_p = (os.environ.get("AGIBOT_PROJECT_ROOT", "") or os.environ.get("AGIBOT_TOUR_GUIDE_ROOT", "")).strip()
    if env_p:
        return Path(env_p)
    here = Path(__file__).resolve()
    for candidate in here.parents:
        if (candidate / "config" / "floor_scene_graph.yaml").exists() or (candidate / "config" / "tts_pronunciation.yaml").exists():
            return candidate
    return Path.cwd()


def discover_custom_wav_presets(project_root: Optional[Path] = None) -> List[Dict[str, Any]]:
    """Scan data/audio_cache/*.wav and expose selectable custom voice presets."""
    root = project_root or _resolve_project_root()
    audio_dir = root / "data" / "audio_cache"
    if not audio_dir.exists() or not audio_dir.is_dir():
        return []
    presets: List[Dict[str, Any]] = []
    for wav in sorted(audio_dir.glob("*.wav")):
        if not wav.is_file():
            continue
        presets.append(
            {
                "id": f"custom_wav:{wav.stem}",
                "label": f"自定义：{wav.stem}",
                "badge": "自定义WAV",
                "mode": "instruct2",
                "prompt_wav": f"data/audio_cache/{wav.name}",
                "instruct_text": strip_endofprompt(_DEFAULT_INSTRUCT_TEXT),
                "description": f"本地参考人声 ({wav.name})",
            }
        )
    return presets


def _resolve_default_tts_config_path() -> Path:
    env_p = os.environ.get("TTS_PRONUNCIATION_CONFIG", "").strip()
    if env_p:
        return Path(env_p)
    return _resolve_project_root() / "config" / "tts_pronunciation.yaml"


def load_tts_config(config_path: Optional[Path] = None, force: bool = False) -> Dict[str, Any]:
    path = config_path or _resolve_default_tts_config_path()
    if not path.exists():
        return {
            "tts_style": {
                "preset_id": "guide_warm",
                "mode": "instruct2",
                "instruct_text": _DEFAULT_INSTRUCT_TEXT,
                "prompt_wav": "",
                "zero_shot_prompt_text": "希望你以后能够做的比我还好呦。",
                "speed": 1.05,
            },
            "tts_presets": [dict(p) for p in _DEFAULT_TTS_PRESETS],
            "room_pronunciations": dict(_DEFAULT_ROOM_MAP),
            "term_replacements": [list(pair) for pair in _DEFAULT_TERMS],
            "unit_suffixes": dict(_DEFAULT_UNIT_SUFFIXES),
            "streaming": {"first_clause_min_chars": 6, "first_clause_comma_chars": 14, "max_sentence_chars": 32},
        }
    with _CONFIG_LOCK:
        mtime = path.stat().st_mtime
        if not force and _CONFIG_CACHE["path"] == path and _CONFIG_CACHE["mtime"] == mtime and _CONFIG_CACHE["data"]:
            return _CONFIG_CACHE["data"]
        with path.open("r", encoding="utf-8") as f:
            data = yaml.safe_load(f) or {}
        _CONFIG_CACHE.update({"path": path, "mtime": mtime, "data": data})
        return data


def _build_preset_catalog(cfg: Dict[str, Any], project_root: Optional[Path] = None) -> List[Dict[str, Any]]:
    raw_presets = cfg.get("tts_presets")
    source_presets = raw_presets if isinstance(raw_presets, list) and raw_presets else _DEFAULT_TTS_PRESETS
    catalog: List[Dict[str, Any]] = []
    seen_ids = set()
    for p in source_presets:
        if not isinstance(p, dict) or not p.get("id"):
            continue
        pid = str(p["id"]).strip()
        if not pid or pid in seen_ids:
            continue
        seen_ids.add(pid)
        catalog.append(
            {
                "id": pid,
                "label": str(p.get("label", pid)),
                "badge": str(p.get("badge", "")),
                "mode": str(p.get("mode", "instruct2")).strip().lower() or "instruct2",
                "prompt_wav": str(p.get("prompt_wav", "") or ""),
                "instruct_text": strip_endofprompt(str(p.get("instruct_text", "") or "")),
                "description": str(p.get("description", "") or ""),
            }
        )
    for custom in discover_custom_wav_presets(project_root=project_root):
        if custom["id"] not in seen_ids:
            catalog.append(custom)
            seen_ids.add(custom["id"])
    return catalog


def get_tts_style_state(
    config_path: Optional[Path] = None,
    project_root: Optional[Path] = None,
) -> Dict[str, Any]:
    """Return active TTS style, speed, bounds, and available presets for UI/API."""
    path = config_path or _resolve_default_tts_config_path()
    cfg = load_tts_config(config_path=path, force=True)
    style = dict(cfg.get("tts_style") or {})
    root = project_root or _resolve_project_root(path)
    presets = _build_preset_catalog(cfg, project_root=root)

    mode = str(style.get("mode", "instruct2")).strip().lower()
    if mode not in ("instruct2", "zero_shot"):
        mode = "instruct2"
    instruct_clean = strip_endofprompt(str(style.get("instruct_text", "") or ""))
    prompt_wav = str(style.get("prompt_wav", "") or "")
    try:
        speed = float(style.get("speed", 1.05))
        if not math.isfinite(speed):
            speed = 1.05
    except (TypeError, ValueError):
        speed = 1.05
    speed = round(max(0.7, min(1.4, speed)), 2)

    preset_id = str(style.get("preset_id", "") or "").strip()
    if not preset_id:
        for p in presets:
            if p["mode"] == mode and p["prompt_wav"] == prompt_wav and p["instruct_text"] == instruct_clean:
                preset_id = p["id"]
                break
        if not preset_id:
            preset_id = "custom"

    return {
        "preset_id": preset_id,
        "mode": mode,
        "instruct_text": instruct_clean,
        "prompt_wav": prompt_wav,
        "speed": speed,
        "speed_min": 0.70,
        "speed_max": 1.40,
        "speed_step": 0.05,
        "presets": presets,
    }


def update_tts_style_config(
    *,
    preset_id: Optional[str] = None,
    speed: Optional[float] = None,
    mode: Optional[str] = None,
    instruct_text: Optional[str] = None,
    prompt_wav: Optional[str] = None,
    config_path: Optional[Path] = None,
    project_root: Optional[Path] = None,
) -> Dict[str, Any]:
    """Validate and atomically persist TTS voice preset / style / speed into YAML."""
    path = config_path or _resolve_default_tts_config_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    with _CONFIG_LOCK:
        cfg = load_tts_config(config_path=path, force=True)
        if not isinstance(cfg, dict):
            cfg = {}

        style = dict(cfg.get("tts_style") or {})
        root = project_root or _resolve_project_root(path)
        presets = _build_preset_catalog(cfg, project_root=root)
        preset_map = {p["id"]: p for p in presets}

        if speed is not None:
            try:
                speed_val = float(speed)
            except (TypeError, ValueError) as exc:
                raise ValueError(f"Invalid speed value: {speed}") from exc
            if not math.isfinite(speed_val) or speed_val < 0.7 or speed_val > 1.4:
                raise ValueError(f"TTS speed must be within [0.7, 1.4], got {speed}")
            style["speed"] = round(speed_val, 2)
        else:
            style.setdefault("speed", 1.05)

        if mode is not None and mode != "":
            mode_norm = str(mode).strip().lower()
            if mode_norm not in ("instruct2", "zero_shot"):
                raise ValueError(f"TTS mode must be 'instruct2' or 'zero_shot', got {mode!r}")
        else:
            mode_norm = ""

        pid = str(preset_id).strip() if preset_id is not None else ""
        if pid and pid in preset_map:
            chosen = preset_map[pid]
            style["preset_id"] = pid
            style["mode"] = chosen["mode"]
            style["prompt_wav"] = chosen["prompt_wav"]
            if chosen["instruct_text"]:
                style["instruct_text"] = ensure_endofprompt(chosen["instruct_text"])
            elif chosen["mode"] == "zero_shot":
                style["instruct_text"] = strip_endofprompt(str(style.get("instruct_text", "") or ""))
        elif pid == "custom":
            style["preset_id"] = "custom"
        elif pid:
            raise ValueError(f"Unknown TTS preset_id: {pid!r}")

        if mode_norm:
            style["mode"] = mode_norm
        else:
            style.setdefault("mode", "instruct2")

        if prompt_wav is not None:
            style["prompt_wav"] = str(prompt_wav).strip()

        if instruct_text is not None:
            clean_inst = strip_endofprompt(instruct_text)
            if style["mode"] == "instruct2":
                style["instruct_text"] = ensure_endofprompt(clean_inst)
            else:
                style["instruct_text"] = clean_inst
        elif style.get("mode") == "instruct2":
            existing_inst = str(style.get("instruct_text", "") or "")
            if existing_inst.strip():
                style["instruct_text"] = ensure_endofprompt(existing_inst)
            else:
                style["instruct_text"] = _DEFAULT_INSTRUCT_TEXT

        cfg["tts_style"] = style
        if "tts_presets" not in cfg:
            cfg["tts_presets"] = [dict(p) for p in _DEFAULT_TTS_PRESETS]

        fd, tmp_name = tempfile.mkstemp(prefix=".tts_cfg_", suffix=".yaml", dir=str(path.parent))
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as f:
                yaml.safe_dump(cfg, f, allow_unicode=True, sort_keys=False, default_flow_style=False)
            os.chmod(tmp_name, 0o644)
            os.replace(tmp_name, path)
        except Exception:
            if os.path.exists(tmp_name):
                os.unlink(tmp_name)
            raise

        _CONFIG_CACHE.update({"path": path, "mtime": path.stat().st_mtime, "data": cfg})
    return get_tts_style_state(config_path=path, project_root=root)


def _int_section_to_cn(section: int) -> str:
    if section == 0:
        return ""
    res: List[str] = []
    zero_flag = False
    for unit_idx in range(4):
        if section == 0:
            break
        digit = section % 10
        if digit == 0:
            if not zero_flag and res:
                res.append("零")
            zero_flag = True
        else:
            zero_flag = False
            res.append(_UNITS_SMALL[unit_idx])
            res.append(_DIGITS_CN[digit])
        section //= 10
    return "".join(reversed(res))


def integer_to_chinese(n: int) -> str:
    if n == 0:
        return "零"
    if n < 0:
        return "负" + integer_to_chinese(-n)
    if n < 10000:
        out = _int_section_to_cn(n)
        if 10 <= n < 20 and out.startswith("一十"):
            return out[1:]
        return out
    if n >= 10 ** (4 * len(_UNITS_BIG)):
        return "".join(_DIGITS_CN[int(ch)] for ch in str(n))
    parts: List[str] = []
    unit_pos = 0
    need_zero = False
    while n > 0:
        sec = n % 10000
        if sec == 0:
            if parts and not need_zero:
                parts.append("零")
            need_zero = True
        else:
            sec_str = _int_section_to_cn(sec)
            if need_zero and parts:
                parts.append("零")
            parts.append(_UNITS_BIG[unit_pos])
            parts.append(sec_str)
            need_zero = sec < 1000
        n //= 10000
        unit_pos += 1
    return "".join(reversed(parts))


def number_to_chinese(num_str: str) -> str:
    s = num_str.strip()
    if not s:
        return ""
    neg = False
    if s.startswith("-"):
        neg = True
        s = s[1:]
    elif s.startswith("+"):
        s = s[1:]
    if "." in s:
        int_part, frac_part = s.split(".", 1)
        int_val = integer_to_chinese(int(int_part or "0"))
        frac_cn = "".join(_DIGITS_CN[int(ch)] for ch in frac_part if ch.isdigit())
        out = f"{int_val}点{frac_cn}" if frac_cn else int_val
    else:
        out = integer_to_chinese(int(s))
    return ("负" + out) if neg else out


def _strip_markdown_and_noise(text: str) -> str:
    out = text.replace("\r\n", "\n").replace("\r", "\n")
    # Convert markdown links [label](url) -> label
    out = re.sub(r"\[([^\]]+)\]\([^)]+\)", r"\1", out)
    # Remove <think>...</think>, <tool_call>...</tool_call>, and [EMOTION:...]/[GESTURE:...] cue tags
    out = re.sub(r"<think>.*?</think>", "", out, flags=re.DOTALL)
    out = re.sub(r"<tool_call>.*?</tool_call>", "", out, flags=re.DOTALL)
    out = re.sub(r"\[\s*(?:EMOTION|GESTURE)\s*[:：]\s*[^\]]*?\]", "", out, flags=re.IGNORECASE)
    # Strip markdown heading markers & bullet / numbered list prefixes per line
    cleaned_lines: List[str] = []
    for raw_line in out.split("\n"):
        line = raw_line.strip()
        if not line:
            continue
        # Remove markdown table separator lines like | --- | --- |
        if re.fullmatch(r"[\|\-\:\s]+", line):
            continue
        line = re.sub(r"^#{1,6}\s*", "", line)
        line = re.sub(r"^(?:[-*•·]+|\d+[.)、])\s+", "", line)
        line = line.replace("|", "，")
        if line and line[-1] not in "。！？!?；;，,：:":
            line += "。"
        cleaned_lines.append(line)
    out = " ".join(cleaned_lines)
    # P1-10: Strip snake_case / coordinate / internal tag parentheticals like (poi_1803_dexterous_hand),
    # (brief), (x=1, y=2) BEFORE stripping markdown '_' underscores, while preserving technical acronyms
    # like (ROS2), (CUDA), (0.5mm).
    out = re.sub(
        r"[（(]\s*(?:[A-Za-z0-9_]*_[A-Za-z0-9_]+|(?:brief|standard|expert|idle|ok|true|false)|[a-z]+\s*=[^）)]+)\s*[）)]",
        "",
        out,
    )
    # Remove emphasis/code formatting characters (preserve single '~' for numeric/room ranges)
    out = re.sub(r"[`*_]+|~~", "", out)
    # Convert remaining natural parentheticals into smooth comma pauses
    out = re.sub(r"[（(]\s*([^）)]+?)\s*[）)]", r"，\1，", out)
    # Strip pictographs / emojis that hurt TTS prosody
    out = re.sub(r"[\U00010000-\U0010ffff\u2600-\u27bf]", "", out)
    return out


def _url_placeholder(idx: int) -> str:
    """Return a digit-free, underscore-free sentinel (e.g. ⟪URLA⟫, ⟪URLB⟫) immune to regex mangling."""
    letters: List[str] = []
    n = idx
    while True:
        letters.append(chr(ord("A") + (n % 26)))
        n = (n // 26) - 1
        if n < 0:
            break
    return "⟪URL" + "".join(reversed(letters)) + "⟫"


_REGEX_CACHE_LOCK = threading.Lock()
_COMPILED_NORM_CACHE: Dict[int, Any] = {}


def _adapt_cjk_word_boundaries(pattern: str) -> str:
    """Replace leading/trailing \\b with ASCII word boundaries so Chinese text adjacent to terms matches."""
    p = str(pattern)
    if p.startswith(r"\b"):
        p = r"(?<![A-Za-z0-9_])" + p[2:]
    if p.endswith(r"\b"):
        p = p[:-2] + r"(?![A-Za-z0-9_])"
    return p


def _get_compiled_rules(
    room_map: Dict[str, str],
    term_list: List[Tuple[str, str]],
    unit_map: Dict[str, str],
) -> Tuple[Optional[re.Pattern[str]], List[Tuple[re.Pattern[str], str]], Optional[re.Pattern[str]], Dict[str, str]]:
    cache_key = hash((tuple(sorted(room_map.items())), tuple(term_list), tuple(sorted(unit_map.items()))))
    with _REGEX_CACHE_LOCK:
        hit = _COMPILED_NORM_CACHE.get(cache_key)
        if hit is not None:
            return hit
    room_re = None
    if room_map:
        room_pat = "|".join(sorted((re.escape(k) for k in room_map.keys()), key=len, reverse=True))
        room_re = re.compile(rf"(?<![A-Za-z0-9_])({room_pat})(?![A-Za-z0-9_])")
    compiled_terms = []
    for pattern, repl in term_list:
        adapted = _adapt_cjk_word_boundaries(pattern)
        flags = re.IGNORECASE if (pattern.startswith(r"\b") or bool(re.search(r"[A-Za-z]", adapted))) else 0
        compiled_terms.append((re.compile(adapted, flags), repl))
    unit_re = None
    unit_lookup: Dict[str, str] = {}
    if unit_map:
        unit_alt = "|".join(sorted((re.escape(k) for k in unit_map.keys()), key=len, reverse=True))
        unit_lookup = {k.lower(): v for k, v in unit_map.items()}
        unit_re = re.compile(rf"(-?\d+(?:\.\d+)?)\s*({unit_alt})(?![A-Za-z])", re.IGNORECASE)
    entry = (room_re, compiled_terms, unit_re, unit_lookup)
    with _REGEX_CACHE_LOCK:
        if len(_COMPILED_NORM_CACHE) > 32:
            _COMPILED_NORM_CACHE.clear()
        _COMPILED_NORM_CACHE[cache_key] = entry
    return entry


def normalize_text_for_tts(text: str, config: Optional[Dict[str, Any]] = None) -> str:
    """Normalize LLM / KB text into crisp spoken Chinese suitable for CosyVoice2."""
    raw = str(text or "").strip()
    if not raw:
        return ""
    cfg = config if config is not None else load_tts_config()
    room_map: Dict[str, str] = {str(k): str(v) for k, v in (cfg.get("room_pronunciations") or _DEFAULT_ROOM_MAP).items()}
    terms = cfg.get("term_replacements")
    term_list = [(str(p), str(r)) for p, r in terms] if terms is not None else list(_DEFAULT_TERMS)
    unit_map: Dict[str, str] = {str(k): str(v) for k, v in (cfg.get("unit_suffixes") or _DEFAULT_UNIT_SUFFIXES).items()}
    room_re, compiled_terms, unit_re, unit_lookup = _get_compiled_rules(room_map, term_list, unit_map)

    # Convert markdown links [label](url) -> label BEFORE stashing bare URLs
    pre = re.sub(r"\[([^\]]+)\]\([^)]+\)", r"\1", raw)
    # Protect bare URLs BEFORE markdown '_' stripping using digit-free/underscore-free sentinels
    url_tokens: List[str] = []

    def _stash_url(match: re.Match[str]) -> str:
        tok = _url_placeholder(len(url_tokens))
        url_tokens.append(match.group(0))
        return f" {tok} "

    pre = re.sub(r"https?://\S+", _stash_url, pre)
    out = _strip_markdown_and_noise(pre)

    # Convert ISO dates YYYY-MM-DD and 4-digit Chinese years (2026年 -> 二零二六年) before integers
    out = re.sub(
        r"\b(20\d{2}|19\d{2})-(\d{1,2})-(\d{1,2})\b",
        lambda m: (
            f"{''.join(_DIGITS_CN[int(d)] for d in m.group(1))}年"
            f"{integer_to_chinese(int(m.group(2)))}月"
            f"{integer_to_chinese(int(m.group(3)))}日"
        ),
        out,
    )
    out = re.sub(
        r"(?<!\d)(19\d{2}|20\d{2})年",
        lambda m: f"{''.join(_DIGITS_CN[int(d)] for d in m.group(1))}年",
        out,
    )

    # 1. Room IDs 1801-1814 -> 幺八零一..幺八一四
    if room_re is not None:
        out = room_re.sub(lambda m: room_map[m.group(1)], out)
        out = re.sub(r"([幺零一二三四五六七八九]{4})\s*[–—\-~～至到→>]+\s*([幺零一二三四五六七八九]{4})", r"\1到\2", out)
        out = re.sub(r"([幺零一二三四五六七八九]{4})\s*->\s*([幺零一二三四五六七八九]{4})", r"\1到\2", out)

    # 2. Spoken terms (4090, 18F, FPS, m/s, rad/s, Wi-Fi, etc.)
    for pat_re, repl in compiled_terms:
        out = pat_re.sub(repl, out)

    # 3. Arrows & numeric comparisons (<= 0.5, >= 70%)
    out = re.sub(r"\s*(?:->|=>|→)\s*", "到", out)
    out = out.replace("<=", "不超过").replace("≤", "不超过").replace(">=", "不少于").replace("≥", "不少于")
    out = out.replace("±", "正负").replace("<", "小于").replace(">", "大于")

    # 4. Numeric ranges: 0.5–1 / 2-4 / 5~10 -> 零点五到一
    out = re.sub(
        r"(?<![A-Za-z_])(-?\d+(?:\.\d+)?)\s*[–—\-~～]\s*(-?\d+(?:\.\d+)?)(?![A-Za-z_])",
        lambda m: f"{number_to_chinese(m.group(1))}到{number_to_chinese(m.group(2))}",
        out,
    )
    out = out.replace("~", "")

    # 5. Percentages: 85% -> 百分之八十五
    out = re.sub(
        r"(-?\d+(?:\.\d+)?)\s*%",
        lambda m: f"百分之{number_to_chinese(m.group(1).lstrip('-'))}" if not m.group(1).startswith("-") else f"负百分之{number_to_chinese(m.group(1)[1:])}",
        out,
    )

    # 6. Number + unit suffixes: 48GB -> 四十八G, 800ms -> 八百毫秒
    if unit_re is not None:
        out = unit_re.sub(
            lambda m: f"{number_to_chinese(m.group(1))}{unit_lookup.get(m.group(2).lower(), m.group(2))}",
            out,
        )

    # 7. Remaining standalone decimal numbers & modest integers
    out = re.sub(
        r"(?<![A-Za-z0-9.])(\d+\.\d+)(?!\d)",
        lambda m: number_to_chinese(m.group(1)),
        out,
    )
    out = re.sub(
        r"(?<![A-Za-z0-9.])(\d{1,4})(?![A-Za-z0-9.])",
        lambda m: number_to_chinese(m.group(1)),
        out,
    )

    # 8. Clean repeated punctuation & CJK spacing
    out = re.sub(r"\s+", " ", out).strip()
    out = re.sub(r"(?<=[\u4e00-\u9fff])\s+(?=[\u4e00-\u9fff])", "", out)
    out = re.sub(r"([，,、；;：:])\s*([，,、；;：:。！？!?])", r"\2", out)
    out = re.sub(r"([。！？!?])\s*([。！？!?]+)", r"\1", out)
    out = re.sub(r"^[，,、；;：:\s]+", "", out)
    out = re.sub(r"\s*([，,。！？!?；;：:])\s*", r"\1", out)
    for idx, url in enumerate(url_tokens):
        out = out.replace(_url_placeholder(idx), url)
    return out.strip()


def split_sentences_for_tts(text: str, max_chars: int = 32) -> List[str]:
    """Split normalized spoken text into natural short clauses for sentence-by-sentence streaming."""
    cleaned = str(text or "").strip()
    if not cleaned:
        return []

    raw_parts = re.split(r"(?<=[。！？!?；;\n])", cleaned)
    sentences: List[str] = []
    for part in raw_parts:
        seg = part.strip()
        if not seg:
            continue
        if len(seg) <= max_chars:
            sentences.append(seg)
            continue
        # Soft-split long sentences at commas/colons
        sub_parts = re.split(r"(?<=[，,、：:])", seg)
        cur = ""
        for sp in sub_parts:
            sp = sp.strip()
            if not sp:
                continue
            if cur and len(cur) + len(sp) > max_chars:
                sentences.append(cur)
                cur = sp
            else:
                cur = f"{cur}{sp}"
        if cur:
            sentences.append(cur)

    # Merge tiny trailing punctuation-only chunks into previous sentence
    merged: List[str] = []
    for s in sentences:
        stripped_punct = re.sub(r"[，,。！？!?；;：:\s]+", "", s)
        if not stripped_punct:
            continue
        if merged and len(stripped_punct) <= 2 and len(merged[-1]) <= max_chars + 4:
            merged[-1] = f"{merged[-1]}{s}"
        else:
            merged.append(s)
    return merged


class StreamingSentenceBuffer:
    """Incremental LLM delta splitter emitting speakable clauses ASAP for low-latency TTS relay."""

    _HARD_END_RE = re.compile(r"[。！？!?；;\n]")
    _SOFT_END_RE = re.compile(r"[，,、：:]")

    def __init__(
        self,
        first_clause_min_chars: int = 6,
        first_clause_comma_chars: int = 14,
        max_sentence_chars: int = 42,
        subsequent_min_chars: int = 8,
    ) -> None:
        self.first_clause_min_chars = first_clause_min_chars
        self.first_clause_comma_chars = first_clause_comma_chars
        self.max_sentence_chars = max_sentence_chars
        self.subsequent_min_chars = max(4, min(int(subsequent_min_chars), max(4, max_sentence_chars // 3)))
        self._buf: str = ""
        self._emitted_count: int = 0

    def push(self, delta: str) -> List[str]:
        if not delta:
            return []
        self._buf += delta
        emitted: List[str] = []
        while True:
            cut_idx = self._find_cut_index()
            if cut_idx is None:
                break
            chunk = self._buf[:cut_idx].strip()
            self._buf = self._buf[cut_idx:].lstrip()
            if chunk and re.search(r"[\w\u4e00-\u9fff]", chunk):
                emitted.append(chunk)
                self._emitted_count += 1
        return emitted

    def _find_cut_index(self) -> Optional[int]:
        buf = self._buf
        if not buf:
            return None

        hard_m = self._HARD_END_RE.search(buf)
        if hard_m:
            end_pos = hard_m.end()
            core_len = len(re.sub(r"[\s`*_#]+", "", buf[:end_pos]))
            min_req = self.first_clause_min_chars if self._emitted_count == 0 else self.subsequent_min_chars
            if core_len >= min_req:
                return end_pos

        soft_limit = self.first_clause_comma_chars if self._emitted_count == 0 else self.max_sentence_chars
        if len(buf) >= soft_limit:
            last_soft = None
            for m in self._SOFT_END_RE.finditer(buf):
                if m.end() >= (self.first_clause_min_chars if self._emitted_count == 0 else 8):
                    last_soft = m.end()
            if last_soft is not None:
                return last_soft

        # Hard cap so unpunctuated run-on output never stalls streaming TTS
        if len(buf) >= self.max_sentence_chars:
            return self.max_sentence_chars

        return None

    def flush(self) -> List[str]:
        rem = self._buf.strip()
        self._buf = ""
        if rem and re.search(r"[\w\u4e00-\u9fff]", rem):
            self._emitted_count += 1
            return [rem]
        return []
