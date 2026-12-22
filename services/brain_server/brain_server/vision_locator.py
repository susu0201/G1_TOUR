"""Proxy semantic localization to the onboard authority (never detect on Brain frames)."""

from __future__ import annotations

import os
from typing import Any, Dict, Optional

import httpx


def resolve_locator_url(telemetry: Optional[Dict[str, Any]] = None) -> str:
    return str((telemetry or {}).get("locator_url") or os.getenv("ONBOARD_LOCATOR_URL", "")).strip().rstrip("/")


async def locate_object_via_services(
    object_name: str, *, telemetry: Optional[Dict[str, Any]] = None, prompt_en: str = "",
    conf_thresh: float = 0.25, http_client: Any = None,
) -> Dict[str, Any]:
    query = str(object_name or "").strip()
    if not query:
        return {"found": False, "query": query, "summary_cn": "请告诉我要查找的物体名称。"}
    locator_url = resolve_locator_url(telemetry)
    if locator_url:
        payload = {"object_name": query, "conf_thresh": conf_thresh, "prompt_en": prompt_en}
        try:
            url = f"{locator_url}/locate"
            if http_client is None:
                async with httpx.AsyncClient() as client:
                    response = await client.post(url, json=payload, timeout=9.0)
            else:
                response = await http_client.post(url, json=payload, timeout=9.0)
            response.raise_for_status()
            result = response.json()
            if isinstance(result, dict) and isinstance(result.get("found"), bool):
                return result
        except Exception:
            pass
    return {"found": False, "query": query, "depth_valid": False, "reason": "onboard_locator_unavailable",
            "summary_cn": f"当前机载定位服务不可用，暂时无法定位「{query}」。"}
