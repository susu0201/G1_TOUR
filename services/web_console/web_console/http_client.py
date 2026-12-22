"""Shared pooled HTTP client helpers for Web Console -> Brain/Onboard/Vision communication."""

from __future__ import annotations

import json
import threading
from typing import Any, Callable, Dict, Iterator, Optional

_CLIENT_LOCK = threading.Lock()
_HTTPX_CLIENT: Any = None
_REQUESTS_SESSION: Any = None


def _httpx_timeout(read_s: float, connect_s: float = 3.5) -> Any:
    import httpx  # type: ignore

    r_val = max(0.5, float(read_s))
    c_val = min(float(connect_s), r_val)
    return httpx.Timeout(connect=c_val, read=r_val, write=10.0, pool=5.0)


def _requests_timeout(read_s: float, connect_s: float = 3.5) -> tuple[float, float]:
    r_val = max(0.5, float(read_s))
    c_val = min(float(connect_s), r_val)
    return (c_val, r_val)


def _get_httpx_client() -> Any:
    global _HTTPX_CLIENT
    import httpx  # type: ignore

    with _CLIENT_LOCK:
        if _HTTPX_CLIENT is None or getattr(_HTTPX_CLIENT, "is_closed", False):
            _HTTPX_CLIENT = httpx.Client(
                trust_env=False,
                limits=httpx.Limits(max_connections=20, max_keepalive_connections=10),
                follow_redirects=False,
            )
        return _HTTPX_CLIENT


def _get_requests_session() -> Any:
    global _REQUESTS_SESSION
    import requests  # type: ignore

    with _CLIENT_LOCK:
        if _REQUESTS_SESSION is None:
            _REQUESTS_SESSION = requests.Session()
            _REQUESTS_SESSION.trust_env = False
        return _REQUESTS_SESSION


def close_http_clients() -> None:
    global _HTTPX_CLIENT, _REQUESTS_SESSION
    with _CLIENT_LOCK:
        if _HTTPX_CLIENT is not None:
            try:
                _HTTPX_CLIENT.close()
            except Exception:
                pass
            _HTTPX_CLIENT = None
        if _REQUESTS_SESSION is not None:
            try:
                _REQUESTS_SESSION.close()
            except Exception:
                pass
            _REQUESTS_SESSION = None


def _request(
    method: str,
    url: str,
    *,
    timeout_s: float,
    headers: Optional[Dict[str, str]] = None,
    **kwargs: Any,
) -> Any:
    try:
        client = _get_httpx_client()
        return client.request(method, url, timeout=_httpx_timeout(timeout_s), headers=headers, **kwargs)
    except ImportError:
        sess = _get_requests_session()
        kwargs.setdefault("allow_redirects", False)
        return sess.request(method, url, timeout=_requests_timeout(timeout_s), headers=headers, **kwargs)


def _with_trace_header(headers: Optional[Dict[str, str]], trace_id: str) -> Optional[Dict[str, str]]:
    tid = str(trace_id or "").strip()
    if not tid:
        return headers
    merged = dict(headers or {})
    merged.setdefault("X-Trace-Id", tid)
    return merged


def http_get_raw(
    url: str,
    timeout_s: float = 5.0,
    headers: Optional[Dict[str, str]] = None,
    trace_id: str = "",
) -> tuple[int, Dict[str, Any]]:
    r = _request("GET", url, timeout_s=timeout_s, headers=_with_trace_header(headers, trace_id))
    return int(r.status_code), (r.json() if r.status_code == 200 else {})


def http_get_json(
    url: str,
    timeout_s: float = 5.0,
    headers: Optional[Dict[str, str]] = None,
) -> tuple[int, Dict[str, Any]]:
    return http_get_raw(url, timeout_s=timeout_s, headers=headers)


def http_get_bytes(
    url: str,
    timeout_s: float = 6.0,
    headers: Optional[Dict[str, str]] = None,
) -> tuple[int, bytes, str]:
    r = _request("GET", url, timeout_s=timeout_s, headers=headers)
    return int(r.status_code), bytes(r.content), str(r.headers.get("content-type", "application/octet-stream"))


def http_post_raw(
    url: str,
    payload: Optional[Dict[str, Any]] = None,
    timeout_s: float = 3.5,
    headers: Optional[Dict[str, str]] = None,
) -> tuple[int, str]:
    r = _request(
        "POST",
        url,
        timeout_s=timeout_s,
        headers=headers,
        **({"json": payload} if payload is not None else {}),
    )
    return int(r.status_code), str(getattr(r, "text", "") or "")


def http_post_json(
    url: str,
    payload: Optional[Dict[str, Any]] = None,
    timeout_s: float = 10.0,
    headers: Optional[Dict[str, str]] = None,
    trace_id: str = "",
) -> Dict[str, Any]:
    r = _request(
        "POST",
        url,
        timeout_s=timeout_s,
        headers=_with_trace_header(headers, trace_id),
        **({"json": payload} if payload is not None else {}),
    )
    r.raise_for_status()
    return r.json()


def http_post_multipart(
    url: str,
    files: Dict[str, Any],
    data: Dict[str, Any],
    timeout_s: float = 25.0,
    headers: Optional[Dict[str, str]] = None,
) -> Dict[str, Any]:
    r = _request("POST", url, timeout_s=timeout_s, headers=headers, files=files, data=data)
    r.raise_for_status()
    return r.json()


def http_post_ndjson(
    url: str,
    on_item: Callable[[Dict[str, Any]], None],
    payload: Optional[Dict[str, Any]] = None,
    files: Optional[Dict[str, Any]] = None,
    data: Optional[Dict[str, Any]] = None,
    timeout_s: float = 25.0,
    headers: Optional[Dict[str, str]] = None,
    trace_id: str = "",
) -> Optional[Dict[str, Any]]:
    """Consume an NDJSON HTTP stream line-by-line, returning the final response object if present."""
    final_resp: Optional[Dict[str, Any]] = None
    eff_headers = _with_trace_header(headers, trace_id)
    extra = {k: v for k, v in (("json", payload), ("files", files), ("data", data)) if v is not None}
    try:
        client = _get_httpx_client()
        with client.stream("POST", url, timeout=_httpx_timeout(timeout_s), headers=eff_headers, **extra) as r:
            r.raise_for_status()
            for line in r.iter_lines():
                if not line:
                    continue
                obj = json.loads(line)
                if isinstance(obj, dict):
                    on_item(obj)
                    if obj.get("type") == "final":
                        final_resp = obj.get("response")
        return final_resp
    except ImportError:
        sess = _get_requests_session()
        with sess.post(url, stream=True, timeout=_requests_timeout(timeout_s), headers=eff_headers, **extra) as r:
            r.raise_for_status()
            for raw_line in r.iter_lines(decode_unicode=True):
                if not raw_line:
                    continue
                obj = json.loads(raw_line)
                if isinstance(obj, dict):
                    on_item(obj)
                    if obj.get("type") == "final":
                        final_resp = obj.get("response")
        return final_resp


def iter_post_ndjson(
    url: str,
    payload: Optional[Dict[str, Any]] = None,
    timeout_s: float = 25.0,
    headers: Optional[Dict[str, str]] = None,
) -> Iterator[Dict[str, Any]]:
    """Yield parsed JSON objects from an NDJSON HTTP stream as each line arrives."""
    try:
        client = _get_httpx_client()
        with client.stream("POST", url, json=payload, timeout=_httpx_timeout(timeout_s), headers=headers) as r:
            r.raise_for_status()
            for line in r.iter_lines():
                if not line:
                    continue
                obj = json.loads(line)
                if isinstance(obj, dict):
                    yield obj
    except ImportError:
        sess = _get_requests_session()
        with sess.post(url, json=payload, stream=True, timeout=_requests_timeout(timeout_s), headers=headers) as r:
            r.raise_for_status()
            for raw_line in r.iter_lines(decode_unicode=True):
                if not raw_line:
                    continue
                obj = json.loads(raw_line)
                if isinstance(obj, dict):
                    yield obj
