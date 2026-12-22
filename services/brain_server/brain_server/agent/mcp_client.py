"""Dual-transport MCP client supporting in-process RobotMcpRuntime and Streamable HTTP."""

from __future__ import annotations

import inspect
import json
import os
import threading
import uuid
from typing import Any, Dict, List, Optional

try:
    import httpx  # type: ignore
except ImportError:  # Allow host unit tests without httpx installed
    httpx = None  # type: ignore

from .autonomy_policy import AUTONOMY_LEVEL_RANK, VALID_AUTONOMY_LEVELS

_L0_ALLOWED_PREFIXES = (
    "safety.",
    "rag.",
    "telemetry.",
    "status.",
    "perception.",
    "vision.",
    "web.",
    "weather.",
    "body.",
    "audio.",
    "speech.",
)
_L0_ALLOWED_EXACT = frozenset(
    {
        "get_robot_status",
        "locate_object",
        "get_weather",
        "web_search",
        "explain_device",
        "pause_tour",
        "stop_motion",
        "play_gesture",
        "set_expression",
        "set_volume",
        "switch_audience_level",
    }
)
_L2_ONLY_MARKERS = ("explore", "frontier", "patrol", "autonomous")


def _resolve_mcp_endpoint(mcp_url: str) -> str:
    clean = str(mcp_url or "").strip().rstrip("/")
    if not clean:
        return ""
    return clean if clean.endswith("/mcp") else f"{clean}/mcp"


def _lazy_import_runtime_class() -> Any:
    for mod_path in ("services.robot_mcp.server", "robot_mcp.server"):
        try:
            mod = __import__(mod_path, fromlist=["RobotMcpRuntime"])
            cls = getattr(mod, "RobotMcpRuntime", None)
            if cls is not None:
                return cls
        except ImportError:
            continue
    return None


def _is_tool_allowed_for_level(tool: Dict[str, Any], autonomy_level: Optional[str]) -> bool:
    if not autonomy_level or autonomy_level not in VALID_AUTONOMY_LEVELS:
        return True

    allowed_list = tool.get("allowed_autonomy_levels")
    if isinstance(allowed_list, (list, tuple, set)):
        return autonomy_level in allowed_list

    min_level = tool.get("min_autonomy") or tool.get("autonomy_level")
    if isinstance(min_level, str) and min_level in AUTONOMY_LEVEL_RANK:
        return AUTONOMY_LEVEL_RANK[autonomy_level] >= AUTONOMY_LEVEL_RANK[min_level]

    name = str(tool.get("name") or "").strip().lower()
    if name.startswith("safety.") or name in ("stop_motion", "safety.stop_all"):
        return True

    if autonomy_level == "L0_QA_ONLY":
        annotations = tool.get("annotations")
        if isinstance(annotations, dict) and annotations.get("readOnlyHint") is True:
            return True
        if name in _L0_ALLOWED_EXACT or name.startswith(_L0_ALLOWED_PREFIXES):
            return True
        if name.startswith(("nav.", "motion.", "explore.")) or any(
            kw in name for kw in ("navigate", "move_", "turn_", "approach", "explore")
        ):
            return False
        return True

    if autonomy_level == "L1_VISUAL_APPROACH":
        if any(marker in name for marker in _L2_ONLY_MARKERS):
            return False
        return True

    return True


def _normalize_tool_schema(raw: Dict[str, Any]) -> Dict[str, Any]:
    name = str(raw.get("name") or "").strip()
    desc = str(raw.get("description") or "").strip()
    schema = raw.get("inputSchema") or raw.get("parameters") or {"type": "object", "properties": {}}
    if not isinstance(schema, dict):
        schema = {"type": "object", "properties": {}}
    normalized: Dict[str, Any] = {
        "name": name,
        "description": desc,
        "inputSchema": dict(schema),
    }
    for extra in ("annotations", "min_autonomy", "autonomy_level", "allowed_autonomy_levels", "category"):
        if extra in raw:
            normalized[extra] = raw[extra]
    return normalized


def _normalize_tool_result(raw: Any) -> Dict[str, Any]:
    if hasattr(raw, "to_dict") and callable(raw.to_dict):
        raw = raw.to_dict()
    if isinstance(raw, dict):
        if "ok" in raw or "code" in raw:
            out = dict(raw)
            out.setdefault("ok", out.get("code", "OK") == "OK")
            out.setdefault("code", "OK" if out["ok"] else "ERROR")
            out.setdefault("data", {})
            return out

        structured = raw.get("structuredContent")
        if isinstance(structured, dict):
            return _normalize_tool_result(structured)

        content = raw.get("content")
        is_error = bool(raw.get("isError", False))
        if isinstance(content, list):
            texts: List[str] = []
            for item in content:
                if isinstance(item, dict) and item.get("type") == "text":
                    txt = str(item.get("text") or "").strip()
                    if txt:
                        texts.append(txt)
            joined = "\n".join(texts).strip()
            if joined:
                try:
                    parsed = json.loads(joined)
                    if isinstance(parsed, dict):
                        res = _normalize_tool_result(parsed)
                        if is_error and res.get("ok", True):
                            res["ok"] = False
                            if res.get("code") == "OK":
                                res["code"] = "ERROR"
                        return res
                except json.JSONDecodeError:
                    pass
                return {
                    "ok": not is_error,
                    "code": "ERROR" if is_error else "OK",
                    "data": {},
                    "message": joined,
                }

        return {
            "ok": not is_error,
            "code": "ERROR" if is_error else "OK",
            "data": dict(raw),
            "message": str(raw.get("message") or ""),
        }

    return {"ok": True, "code": "OK", "data": {"value": raw}, "message": str(raw)}


def _parse_sse_jsonrpc(body_text: str) -> Dict[str, Any]:
    last_payload: Optional[Dict[str, Any]] = None
    for line in body_text.splitlines():
        stripped = line.strip()
        if not stripped.startswith("data:"):
            continue
        raw = stripped[5:].strip()
        if not raw or raw == "[DONE]":
            continue
        try:
            obj = json.loads(raw)
            if isinstance(obj, dict):
                last_payload = obj
        except json.JSONDecodeError:
            continue
    if last_payload is None:
        raise RuntimeError("Empty or invalid SSE JSON-RPC response from MCP server")
    return last_payload


class EmbodiedMcpClient:
    """MCP client supporting in-process RobotMcpRuntime and Streamable HTTP JSON-RPC 2.0."""

    def __init__(
        self,
        *,
        runtime: Any = None,
        mcp_url: Optional[str] = None,
        timeout_s: float = 30.0,
        http_client: Any = None,
        policy_state: Any = None,
    ) -> None:
        self._runtime = runtime
        env_url = os.environ.get("ROBOT_MCP_URL", "")
        self._mcp_url = _resolve_mcp_endpoint(mcp_url if mcp_url is not None else env_url)
        self._timeout_s = float(timeout_s)
        self._http_client = http_client
        self._owns_http_client = False
        self._policy_state = policy_state
        self._tools_cache: Optional[List[Dict[str, Any]]] = None

    def _ensure_runtime(self) -> Any:
        if self._runtime is not None:
            return self._runtime
        if not self._mcp_url:
            cls = _lazy_import_runtime_class()
            if cls is not None:
                self._runtime = cls()
                return self._runtime
        return None

    def _get_http_client(self) -> Any:
        if self._http_client is not None and not getattr(self._http_client, "is_closed", False):
            return self._http_client
        if httpx is None:
            raise RuntimeError("httpx is required for remote MCP Streamable HTTP transport")
        self._http_client = httpx.AsyncClient(timeout=self._timeout_s, trust_env=False)
        self._owns_http_client = True
        return self._http_client

    async def aclose(self) -> None:
        """Close the internal HTTP client if owned by this instance."""
        if self._owns_http_client and self._http_client is not None:
            try:
                await self._http_client.aclose()
            except Exception:
                pass
            self._http_client = None
            self._owns_http_client = False

    async def _post_jsonrpc(self, method: str, params: Optional[Dict[str, Any]] = None) -> Any:
        if not self._mcp_url:
            raise RuntimeError("No MCP runtime or mcp_url configured")
        client = self._get_http_client()
        payload = {
            "jsonrpc": "2.0",
            "id": uuid.uuid4().hex[:12],
            "method": method,
            "params": params or {},
        }
        resp = await client.post(
            self._mcp_url,
            json=payload,
            headers={
                "Content-Type": "application/json",
                "Accept": "application/json, text/event-stream",
            },
            timeout=self._timeout_s,
        )
        resp.raise_for_status()
        ctype = str(resp.headers.get("content-type", "")).lower()
        data = _parse_sse_jsonrpc(resp.text) if "text/event-stream" in ctype else resp.json()
        if isinstance(data, dict) and data.get("error"):
            err = data["error"]
            msg = err.get("message", str(err)) if isinstance(err, dict) else str(err)
            raise RuntimeError(f"MCP JSON-RPC error ({method}): {msg}")
        return data.get("result") if isinstance(data, dict) and "result" in data else data

    async def list_tools(self, *, force_refresh: bool = False) -> List[Dict[str, Any]]:
        """List available embodied MCP tools from runtime or remote server."""
        if not force_refresh and self._tools_cache is not None:
            return [dict(t) for t in self._tools_cache]

        runtime = self._ensure_runtime()
        if runtime is not None:
            raw_res = runtime.list_tools()
            if inspect.isawaitable(raw_res):
                raw_res = await raw_res
        elif self._mcp_url:
            raw_res = await self._post_jsonrpc("tools/list", {})
        else:
            raise RuntimeError("Neither in-process RobotMcpRuntime nor mcp_url is available")

        raw_tools = raw_res.get("tools", []) if isinstance(raw_res, dict) else list(raw_res or [])
        normalized = [_normalize_tool_schema(t) for t in raw_tools if isinstance(t, dict) and t.get("name")]
        self._tools_cache = normalized
        return [dict(t) for t in normalized]

    async def to_openai_tools(self, autonomy_level: Optional[str] = None) -> List[Dict[str, Any]]:
        """Convert MCP tools into OpenAI function-calling schema filtered by autonomy level."""
        eff_level = autonomy_level
        if eff_level is None and self._policy_state is not None:
            eff_level = self._policy_state.get_state().get("autonomy_level")

        tools = await self.list_tools()
        openai_tools: List[Dict[str, Any]] = []
        for tool in tools:
            if not _is_tool_allowed_for_level(tool, eff_level):
                continue
            openai_tools.append(
                {
                    "type": "function",
                    "function": {
                        "name": tool["name"],
                        "description": tool.get("description", ""),
                        "parameters": tool.get("inputSchema") or {"type": "object", "properties": {}},
                    },
                }
            )
        return openai_tools

    async def call_tool(
        self,
        name: str,
        arguments: Optional[Dict[str, Any]] = None,
        cancel_event: Optional[threading.Event] = None,
        telemetry: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        """Invoke an embodied MCP tool via in-process runtime or remote JSON-RPC."""
        if cancel_event is not None and cancel_event.is_set():
            return {
                "ok": False,
                "code": "CANCELLED",
                "data": {},
                "message": "Task cancelled before tool execution",
            }

        args = dict(arguments or {})
        runtime = self._ensure_runtime()
        if runtime is not None:
            raw = await self._call_runtime_tool(runtime, name, args, cancel_event, telemetry)
            return _normalize_tool_result(raw)

        if self._mcp_url:
            raw = await self._post_jsonrpc("tools/call", {"name": name, "arguments": args})
            return _normalize_tool_result(raw)

        raise RuntimeError("Neither in-process RobotMcpRuntime nor mcp_url is available")

    @staticmethod
    async def _call_runtime_tool(
        runtime: Any,
        name: str,
        args: Dict[str, Any],
        cancel_event: Optional[threading.Event],
        telemetry: Optional[Dict[str, Any]],
    ) -> Any:
        fn = runtime.call_tool
        kwargs: Dict[str, Any] = {}
        try:
            sig = inspect.signature(fn)
            params = sig.parameters
            accepts_var_kw = any(p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values())
            if accepts_var_kw or "cancel_event" in params:
                kwargs["cancel_event"] = cancel_event
            if accepts_var_kw or "telemetry" in params:
                kwargs["telemetry"] = telemetry
        except (TypeError, ValueError):
            pass
        res = fn(name, args, **kwargs)
        if inspect.isawaitable(res):
            res = await res
        return res
