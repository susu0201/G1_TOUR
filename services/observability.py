"""Lightweight structured JSON tracing & redaction utilities for cross-service observability."""

from __future__ import annotations

from collections import deque
import json
import logging
import threading
import time
from typing import Any, Deque, Dict, List, Optional
import uuid

_TRACE_LOGGER = logging.getLogger("agibot.trace")
_TRACE_LOCK = threading.Lock()
_TRACE_BUFFER: Deque[Dict[str, Any]] = deque(maxlen=512)

_REDACTED_KEYS = frozenset(
    {
        "image_b64",
        "audio_b64",
        "wav_b64",
        "pcm",
        "audio_bytes",
        "raw_audio",
        "api_key",
        "authorization",
        "token",
        "secret",
        "password",
        "cookie",
        "set-cookie",
        "x-api-key",
    }
)


def new_trace_id(prefix: str = "tr") -> str:
    clean_p = str(prefix or "tr").strip()[:12] or "tr"
    return f"{clean_p}_{uuid.uuid4().hex[:12]}"


def sanitize_log_payload(data: Any, *, max_str_len: int = 240, _depth: int = 0) -> Any:
    """Recursively redact sensitive/binary keys and truncate long text fields."""
    if _depth > 6:
        return "<max_depth>"
    if isinstance(data, dict):
        out: Dict[str, Any] = {}
        for k, v in data.items():
            ks = str(k)
            if ks.lower() in _REDACTED_KEYS:
                out[ks] = "<redacted>"
            else:
                out[ks] = sanitize_log_payload(v, max_str_len=max_str_len, _depth=_depth + 1)
        return out
    if isinstance(data, (list, tuple)):
        return [sanitize_log_payload(item, max_str_len=max_str_len, _depth=_depth + 1) for item in list(data)[:40]]
    if isinstance(data, (bytes, bytearray)):
        return f"<bytes:{len(data)}>"
    if isinstance(data, str):
        return data if len(data) <= max_str_len else (data[:max_str_len] + "...<truncated>")
    if isinstance(data, (int, float, bool)) or data is None:
        return data
    s = str(data)
    return s if len(s) <= max_str_len else (s[:max_str_len] + "...<truncated>")


def emit_trace_event(
    component: str,
    stage: str,
    *,
    trace_id: str,
    request_id: str = "",
    task_id: str = "",
    frame_id: str = "",
    audio_session_id: str = "",
    latency_ms: Optional[float] = None,
    status: str = "ok",
    extra: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Emit a single-line redacted structured JSON trace event and record in ring buffer."""
    ev: Dict[str, Any] = {
        "ts": round(time.time(), 4),
        "component": str(component or ""),
        "stage": str(stage or ""),
        "trace_id": str(trace_id or ""),
        "request_id": str(request_id or ""),
        "task_id": str(task_id or ""),
        "frame_id": str(frame_id or ""),
        "audio_session_id": str(audio_session_id or ""),
        "status": str(status or "ok"),
    }
    if latency_ms is not None:
        ev["latency_ms"] = round(float(latency_ms), 2)
    if extra:
        ev["extra"] = sanitize_log_payload(extra)

    with _TRACE_LOCK:
        _TRACE_BUFFER.append(ev)
    try:
        _TRACE_LOGGER.info(json.dumps(ev, ensure_ascii=False, separators=(",", ":")))
    except Exception:
        pass
    return ev


def get_recent_trace_events(trace_id: str = "", limit: int = 50) -> List[Dict[str, Any]]:
    tid = str(trace_id or "").strip()
    lim = max(1, min(500, int(limit or 50)))
    with _TRACE_LOCK:
        items = list(_TRACE_BUFFER)
    if tid:
        items = [e for e in items if e.get("trace_id") == tid]
    return items[-lim:]


def clear_trace_events() -> None:
    with _TRACE_LOCK:
        _TRACE_BUFFER.clear()
