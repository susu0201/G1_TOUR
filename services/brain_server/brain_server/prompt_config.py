"""Atomic, allowlisted system-prompt overrides, owned by the Brain process."""
from __future__ import annotations

import logging
import os
from functools import lru_cache
from pathlib import Path
from tempfile import NamedTemporaryFile
from typing import Any

import yaml

from .action_catalog import PROJECT_ROOT

_FIELDS = ("persona", "tour_rules", "safety", "spoken_style")
_MAX_FILE_BYTES = 100_000
_LOGGER = logging.getLogger(__name__)
_DEFAULT_FILE = PROJECT_ROOT / "config" / "system_prompt_config.yaml"


def _override_path() -> Path:
    local_path = os.environ.get("AGIBOT_SYSTEM_PROMPT_OVERRIDE", "").strip()
    return Path(local_path) if local_path else _DEFAULT_FILE.with_name("system_prompt_config.local.yaml")


def _validate(sections: Any) -> dict[str, str]:
    if not isinstance(sections, dict) or set(sections) != set(_FIELDS):
        raise ValueError("只能提交人设、导览规则、安全边界与口语风格；工具协议不可修改。")
    clean = {}
    for key in _FIELDS:
        text = sections[key]
        if not isinstance(text, str) or not text.strip() or len(text) > 4000 or "\x00" in text:
            raise ValueError(f"{key} 必须是 1–4000 字的文本。")
        clean[key] = text.strip()
    return clean


def _read(path: Path) -> dict[str, str]:
    with path.open("rb") as f:
        payload = f.read(_MAX_FILE_BYTES + 1)
    if len(payload) > _MAX_FILE_BYTES:
        raise ValueError("Prompt 配置文件超限。")
    return _validate(yaml.safe_load(payload))


@lru_cache(maxsize=1)
def _defaults() -> dict[str, str]:
    return _read(_DEFAULT_FILE)


def get_prompt_config() -> dict[str, Any]:
    try:
        sections = _read(_override_path())
    except FileNotFoundError:
        return {"sections": dict(_defaults()), "source": "default"}
    except (ValueError, OSError, yaml.YAMLError) as exc:
        _LOGGER.warning("Ignoring invalid system prompt override: %s", exc)
        return {"sections": dict(_defaults()), "source": "invalid_override"}
    return {"sections": sections, "source": "override"}


def save_prompt_config(sections: Any) -> dict[str, Any]:
    clean = _validate(sections)
    path = _override_path()
    if path.resolve() == _DEFAULT_FILE.resolve():
        raise ValueError("覆盖文件不能指向系统默认提示词。")
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = None
    try:
        with NamedTemporaryFile(mode="w", encoding="utf-8", dir=path.parent, delete=False) as f:
            tmp = Path(f.name)
            yaml.safe_dump(clean, f, allow_unicode=True, sort_keys=False)
        os.replace(tmp, path)
    finally:
        if tmp is not None:
            tmp.unlink(missing_ok=True)
    return {"sections": clean, "source": "override"}


def reset_prompt_config() -> dict[str, Any]:
    path = _override_path()
    if path.resolve() == _DEFAULT_FILE.resolve():
        raise ValueError("不能删除系统默认提示词。")
    path.unlink(missing_ok=True)
    return {"sections": dict(_defaults()), "source": "default"}
