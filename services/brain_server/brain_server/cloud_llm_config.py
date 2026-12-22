"""Runtime configuration and atomic storage for OpenAI-compatible Cloud LLM APIs."""

from __future__ import annotations

import os
from pathlib import Path
from tempfile import NamedTemporaryFile
from typing import Any, Dict, List

import yaml

from .action_catalog import PROJECT_ROOT

CLOUD_LLM_PRESETS: List[Dict[str, Any]] = [
    {
        "id": "deepseek",
        "label": "DeepSeek",
        "base_url": "https://api.deepseek.com/v1",
        "default_model": "deepseek-chat",
        "supports_vision": False,
    },
    {
        "id": "qwen_dashscope",
        "label": "通义千问 DashScope",
        "base_url": "https://dashscope.aliyuncs.com/compatible-mode/v1",
        "default_model": "qwen-plus",
        "supports_vision": True,
    },
    {
        "id": "zhipu_glm",
        "label": "智谱 GLM",
        "base_url": "https://open.bigmodel.cn/api/paas/v4",
        "default_model": "glm-4-plus",
        "supports_vision": True,
    },
    {
        "id": "moonshot_kimi",
        "label": "Moonshot Kimi",
        "base_url": "https://api.moonshot.cn/v1",
        "default_model": "moonshot-v1-8k",
        "supports_vision": False,
    },
    {
        "id": "openai",
        "label": "OpenAI",
        "base_url": "https://api.openai.com/v1",
        "default_model": "gpt-4o-mini",
        "supports_vision": True,
    },
    {
        "id": "custom",
        "label": "自定义 OpenAI 兼容接口",
        "base_url": "",
        "default_model": "",
        "supports_vision": False,
    },
]

_DEFAULT_CFG: Dict[str, Any] = {
    "provider": "deepseek",
    "base_url": "https://api.deepseek.com/v1",
    "api_key": "",
    "model_id": "deepseek-chat",
    "supports_vision": False,
    "temperature": 0.45,
    "max_tokens": 320,
    "timeout_s": 45.0,
    "extra_headers": {},
}


def _config_path() -> Path:
    override = os.environ.get("X2_CLOUD_LLM_CONFIG_PATH", "").strip()
    return Path(override) if override else (PROJECT_ROOT / "config" / "cloud_llm_local.yaml")


def mask_api_key(api_key: str) -> str:
    key = str(api_key or "").strip()
    if not key:
        return ""
    if len(key) <= 6:
        return "***"
    return f"{key[:3]}***{key[-4:]}"


def _read_raw_cfg() -> Dict[str, Any]:
    cfg = dict(_DEFAULT_CFG)
    cfg["extra_headers"] = {}
    path = _config_path()
    if not path.is_file():
        return cfg
    try:
        loaded = yaml.safe_load(path.read_text(encoding="utf-8"))
    except (OSError, yaml.YAMLError):
        return cfg
    if not isinstance(loaded, dict):
        return cfg
    for k in ("provider", "base_url", "api_key", "model_id"):
        if k in loaded and loaded[k] is not None:
            cfg[k] = str(loaded[k]).strip()
    if "supports_vision" in loaded:
        cfg["supports_vision"] = bool(loaded["supports_vision"])
    if "temperature" in loaded and loaded["temperature"] is not None:
        cfg["temperature"] = max(0.0, min(2.0, float(loaded["temperature"])))
    if "max_tokens" in loaded and loaded["max_tokens"] is not None:
        cfg["max_tokens"] = max(64, min(8192, int(loaded["max_tokens"])))
    if "timeout_s" in loaded and loaded["timeout_s"] is not None:
        cfg["timeout_s"] = max(5.0, min(120.0, float(loaded["timeout_s"])))
    if isinstance(loaded.get("extra_headers"), dict):
        cfg["extra_headers"] = {
            str(hk).strip(): str(hv).strip()
            for hk, hv in loaded["extra_headers"].items()
            if str(hk).strip()
        }
    return cfg


def get_cloud_llm_config(*, include_secret: bool = False) -> Dict[str, Any]:
    cfg = _read_raw_cfg()
    raw_key = str(cfg.get("api_key") or "").strip()
    out: Dict[str, Any] = {
        "provider": str(cfg.get("provider") or "custom"),
        "base_url": str(cfg.get("base_url") or "").rstrip("/"),
        "model_id": str(cfg.get("model_id") or ""),
        "supports_vision": bool(cfg.get("supports_vision", False)),
        "temperature": float(cfg.get("temperature", 0.45)),
        "max_tokens": int(cfg.get("max_tokens", 320)),
        "timeout_s": float(cfg.get("timeout_s", 45.0)),
        "extra_headers": dict(cfg.get("extra_headers") or {}),
        "has_api_key": bool(raw_key),
        "api_key_masked": mask_api_key(raw_key),
        "configured": bool(raw_key and cfg.get("base_url") and cfg.get("model_id")),
        "presets": CLOUD_LLM_PRESETS,
    }
    if include_secret:
        out["api_key"] = raw_key
    return out


def update_cloud_llm_config(patch: Dict[str, Any]) -> Dict[str, Any]:
    if not isinstance(patch, dict):
        raise ValueError("配置请求体必须是 JSON 对象")
    cur = _read_raw_cfg()

    if "provider" in patch and patch["provider"] is not None:
        cur["provider"] = str(patch["provider"]).strip() or "custom"
    if "base_url" in patch and patch["base_url"] is not None:
        burl = str(patch["base_url"]).strip().rstrip("/")
        if burl:
            if not (burl.startswith("http://") or burl.startswith("https://")) or any(
                c in burl for c in ("\n", "\r", "\x00", " ")
            ):
                raise ValueError("base_url 必须是以 http:// 或 https:// 开头的合法 URL")
        cur["base_url"] = burl
    if "model_id" in patch and patch["model_id"] is not None:
        mid = str(patch["model_id"]).strip()
        if any(c in mid for c in ("\n", "\r", "\x00")):
            raise ValueError("model_id 包含非法控制字符")
        cur["model_id"] = mid
    if patch.get("clear_api_key"):
        cur["api_key"] = ""
    elif "api_key" in patch and patch["api_key"] is not None:
        new_key = str(patch["api_key"]).strip()
        if new_key and "***" not in new_key:
            if any(c in new_key for c in ("\n", "\r", "\x00")):
                raise ValueError("api_key 包含非法控制字符")
            cur["api_key"] = new_key
    if "supports_vision" in patch:
        cur["supports_vision"] = bool(patch["supports_vision"])
    if "temperature" in patch and patch["temperature"] is not None:
        cur["temperature"] = max(0.0, min(2.0, float(patch["temperature"])))
    if "max_tokens" in patch and patch["max_tokens"] is not None:
        cur["max_tokens"] = max(64, min(8192, int(patch["max_tokens"])))
    if "timeout_s" in patch and patch["timeout_s"] is not None:
        cur["timeout_s"] = max(5.0, min(120.0, float(patch["timeout_s"])))
    if "extra_headers" in patch and isinstance(patch["extra_headers"], dict):
        cur["extra_headers"] = {
            str(hk).strip(): str(hv).strip()
            for hk, hv in patch["extra_headers"].items()
            if str(hk).strip()
        }

    path = _config_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile("w", encoding="utf-8", dir=str(path.parent), delete=False) as tf:
        yaml.safe_dump(cur, tf, allow_unicode=True, sort_keys=False)
        tmp_path = Path(tf.name)
    os.chmod(tmp_path, 0o600)
    os.replace(tmp_path, path)
    os.chmod(path, 0o600)
    return get_cloud_llm_config(include_secret=False)
