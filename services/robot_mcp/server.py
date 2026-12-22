"""Embodied Skill MCP runtime and FastAPI JSON-RPC 2.0 server."""

from __future__ import annotations

import json
import os
import threading
import time
from typing import TYPE_CHECKING, Any, Dict, List, Optional, Tuple

from .adapters.base import RobotSkillAdapter
from .adapters.mock_adapter import MockRobotAdapter
from .adapters.x2_adapter import AgiBotX2Adapter
from .policy_gate import SafetyPolicyGate
from .schemas import McpToolResult, McpToolSpec, STANDARD_EMBODIED_TOOLS, parse_autonomy_level
from .skills.vla_local_nav import VLA_LOCAL_NAV_TOOL_SPEC, VlaLocalNavPlugin

if TYPE_CHECKING:
    from fastapi import FastAPI

try:
    from fastapi import FastAPI as _FastAPI, Request
    from fastapi.responses import JSONResponse, Response

    _FASTAPI_AVAILABLE = True
except ImportError:  # pragma: no cover
    _FastAPI = None  # type: ignore
    Request = Any  # type: ignore
    JSONResponse = None  # type: ignore
    Response = None  # type: ignore
    _FASTAPI_AVAILABLE = False

MCP_PROTOCOL_VERSION = "2024-11-05"
SERVER_INFO = {"name": "agibot-robot-mcp", "version": "0.1.0"}


def _require_str(args: Dict[str, Any], key: str) -> str:
    val = args.get(key)
    if val is None or not str(val).strip():
        raise ValueError(f"Missing required string argument: '{key}'")
    return str(val).strip()


def _require_float(args: Dict[str, Any], key: str) -> float:
    if key not in args or args[key] is None:
        raise ValueError(f"Missing required numeric argument: '{key}'")
    return float(args[key])


def _jsonrpc_error(req_id: Any, code: int, message: str, data: Any = None) -> Dict[str, Any]:
    err: Dict[str, Any] = {"code": int(code), "message": str(message)}
    if data is not None:
        err["data"] = data
    return {"jsonrpc": "2.0", "id": req_id, "error": err}


class RobotMcpRuntime:
    """In-process MCP execution runtime binding a RobotSkillAdapter and SafetyPolicyGate."""

    def __init__(
        self,
        adapter: RobotSkillAdapter,
        policy_gate: Optional[SafetyPolicyGate] = None,
        vla_plugin: Optional[VlaLocalNavPlugin] = None,
    ) -> None:
        self.adapter: RobotSkillAdapter = adapter
        self.policy_gate: SafetyPolicyGate = policy_gate if policy_gate is not None else SafetyPolicyGate()
        self.vla_plugin: VlaLocalNavPlugin = vla_plugin if vla_plugin is not None else VlaLocalNavPlugin()

    def _active_tool_specs(self) -> Dict[str, McpToolSpec]:
        specs: Dict[str, McpToolSpec] = dict(STANDARD_EMBODIED_TOOLS)
        if self.vla_plugin is not None and self.vla_plugin.enabled:
            specs[VLA_LOCAL_NAV_TOOL_SPEC.name] = VLA_LOCAL_NAV_TOOL_SPEC
        return specs

    def list_tools(self) -> List[Dict[str, Any]]:
        """Return canonical embodied tools (plus enabled plugins) in MCP `tools/list` format."""
        return [spec.to_mcp_dict() for spec in self._active_tool_specs().values()]

    def list_openai_tools(self) -> List[Dict[str, Any]]:
        """Return canonical embodied tools (plus enabled plugins) in OpenAI function-calling format."""
        return [spec.to_openai_tool() for spec in self._active_tool_specs().values()]

    def call_tool(
        self,
        name: str,
        arguments: Optional[Dict[str, Any]] = None,
        cancel_event: Optional[threading.Event] = None,
        telemetry: Optional[Dict[str, Any]] = None,
    ) -> McpToolResult:
        """Validate policy & safety constraints and invoke the named embodied tool."""
        t0 = time.perf_counter()

        def _finish(res: McpToolResult) -> McpToolResult:
            res.latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)
            return res

        spec = self._active_tool_specs().get(str(name or ""))
        if spec is None:
            return _finish(
                McpToolResult(
                    ok=False,
                    code="NOT_FOUND",
                    data={"tool": name},
                    human_summary=f"Unknown MCP tool: '{name}'.",
                )
            )

        if arguments is not None and not isinstance(arguments, dict):
            return _finish(
                McpToolResult(
                    ok=False,
                    code="ERROR",
                    data={"tool": name},
                    human_summary="Tool arguments must be a JSON object.",
                )
            )
        args: Dict[str, Any] = dict(arguments or {})

        try:
            telem = telemetry if telemetry is not None else self.adapter.get_telemetry()
        except Exception as exc:
            telem = {"telemetry_unavailable": True, "error": str(exc)}

        allowed, code, reason = self.policy_gate.check(spec, telem)
        if not allowed:
            if reason == "estop_active":
                self.policy_gate.on_estop()
            return _finish(
                McpToolResult(
                    ok=False,
                    code=code,
                    data={
                        "tool": name,
                        "reason": reason,
                        "autonomy_level": self.policy_gate.autonomy_level.value,
                    },
                    human_summary=f"Tool '{name}' blocked ({code}: {reason}).",
                )
            )

        if cancel_event is not None and cancel_event.is_set() and name != "safety.stop_all":
            return _finish(
                McpToolResult(
                    ok=False,
                    code="CANCELLED",
                    data={"tool": name},
                    human_summary=f"Tool '{name}' cancelled prior to execution.",
                )
            )

        try:
            res = self._dispatch(name, args, cancel_event=cancel_event)
        except (ValueError, TypeError) as exc:
            res = McpToolResult(
                ok=False,
                code="ERROR",
                data={"tool": name, "error": str(exc)},
                human_summary=f"Invalid arguments for '{name}': {exc}",
            )
        except Exception as exc:
            res = McpToolResult(
                ok=False,
                code="ERROR",
                data={"tool": name, "error": str(exc)},
                human_summary=f"Execution error in '{name}': {exc}",
            )
        return _finish(res)

    def _dispatch(
        self,
        name: str,
        args: Dict[str, Any],
        *,
        cancel_event: Optional[threading.Event],
    ) -> McpToolResult:
        if name == "telemetry.get_state":
            return self.adapter.get_state()
        if name == "scene_graph.query":
            return self.adapter.query_scene_graph(
                query=_require_str(args, "query"),
                room_id=str(args["room_id"]) if args.get("room_id") is not None else None,
                node_kind=str(args["node_kind"]) if args.get("node_kind") is not None else None,
                top_k=int(args.get("top_k", 5)),
            )
        if name == "vision.observe_and_locate":
            return self.adapter.observe_and_locate(
                query=_require_str(args, "query"),
                prompt_en=str(args.get("prompt_en") or ""),
                camera=str(args.get("camera") or "head_rgbd"),
                conf_thresh=float(args.get("conf_thresh", 0.25)),
            )
        if name == "skill.active_visual_search":
            return self.adapter.active_visual_search(
                query=_require_str(args, "query"),
                prompt_en=str(args.get("prompt_en") or ""),
                max_sweep_deg=float(args.get("max_sweep_deg", 360.0)),
                step_deg=float(args.get("step_deg", 45.0)),
                cancel_event=cancel_event,
            )
        if name == "motion.turn_and_approach":
            target_xyz = args.get("target_xyz")
            return self.adapter.turn_and_approach(
                query=str(args["query"]) if args.get("query") is not None else None,
                target_xyz=list(target_xyz) if target_xyz is not None else None,
                stop_distance_m=float(args.get("stop_distance_m", 0.85)),
                prompt_en=str(args.get("prompt_en") or ""),
                cancel_event=cancel_event,
            )
        if name == "motion.move_relative":
            return self.adapter.move_relative(
                dx_m=_require_float(args, "dx_m"),
                dy_m=float(args.get("dy_m", 0.0)),
                cancel_event=cancel_event,
            )
        if name == "motion.turn_body":
            return self.adapter.turn_body(
                angle_deg=_require_float(args, "angle_deg"),
                cancel_event=cancel_event,
            )
        if name == "nav.navigate_to_node":
            pose = args.get("pose")
            if pose is not None and not isinstance(pose, dict):
                raise ValueError("'pose' must be an object with x, y, and optional yaw")
            return self.adapter.navigate_to_node(
                node_id=str(args["node_id"]) if args.get("node_id") is not None else None,
                room_id=str(args["room_id"]) if args.get("room_id") is not None else None,
                pose=pose,
                allow_detour=bool(args.get("allow_detour", True)),
                cancel_event=cancel_event,
            )
        if name == "nav.explore_room_for_object":
            return self.adapter.explore_room_for_object(
                room_id=_require_str(args, "room_id"),
                query=_require_str(args, "query"),
                prompt_en=str(args.get("prompt_en") or ""),
                cancel_event=cancel_event,
            )
        if name == "body.play_gesture":
            return self.adapter.play_gesture(
                gesture_id=_require_str(args, "gesture_id"),
                speech_bound=bool(args.get("speech_bound", False)),
            )
        if name == "body.stop_gesture":
            return self.adapter.stop_gesture(reason=str(args.get("reason") or ""))
        if name == "body.set_expression":
            return self.adapter.set_expression(expression_id=_require_str(args, "expression_id"))
        if name == "speech.explain_node":
            return self.adapter.explain_node(
                node_id=_require_str(args, "node_id"),
                audience_level=str(args.get("audience_level") or "standard"),
            )
        if name == "safety.stop_all":
            return self.adapter.stop_all(reason=str(args.get("reason") or "mcp_stop_all"))
        if name == VLA_LOCAL_NAV_TOOL_SPEC.name and self.vla_plugin is not None and self.vla_plugin.enabled:
            return self.vla_plugin.run(
                self.adapter,
                instruction=_require_str(args, "instruction"),
                max_steps=int(args["max_steps"]) if args.get("max_steps") is not None else None,
                cancel_event=cancel_event,
            )

        return McpToolResult(ok=False, code="NOT_FOUND", data={"tool": name}, human_summary=f"Unknown tool: {name}")

    def handle_jsonrpc(self, payload: Any) -> Tuple[int, Optional[Dict[str, Any]]]:
        """Process a single MCP JSON-RPC 2.0 request and return (http_status, response_body)."""
        if not isinstance(payload, dict):
            return 400, _jsonrpc_error(None, -32600, "Invalid Request: expected JSON object")
        if payload.get("jsonrpc") != "2.0" or not isinstance(payload.get("method"), str):
            return 400, _jsonrpc_error(payload.get("id"), -32600, "Invalid Request: missing jsonrpc='2.0' or method")

        req_id = payload.get("id")
        method = str(payload["method"])
        params = payload.get("params") or {}
        if not isinstance(params, dict):
            return 400, _jsonrpc_error(req_id, -32602, "Invalid params: expected object")

        if method == "initialize":
            return 200, {
                "jsonrpc": "2.0",
                "id": req_id,
                "result": {
                    "protocolVersion": MCP_PROTOCOL_VERSION,
                    "capabilities": {"tools": {"listChanged": False}},
                    "serverInfo": dict(SERVER_INFO),
                },
            }

        if method == "notifications/initialized":
            if req_id is None:
                return 204, None
            return 200, {"jsonrpc": "2.0", "id": req_id, "result": {}}

        if method == "ping":
            return 200, {"jsonrpc": "2.0", "id": req_id, "result": {}}

        if method == "tools/list":
            return 200, {
                "jsonrpc": "2.0",
                "id": req_id,
                "result": {"tools": self.list_tools()},
            }

        if method == "tools/call":
            tool_name = params.get("name")
            if not isinstance(tool_name, str) or not tool_name.strip():
                return 400, _jsonrpc_error(req_id, -32602, "Invalid params: 'name' must be a non-empty string")
            arguments = params.get("arguments")
            if arguments is not None and not isinstance(arguments, dict):
                return 400, _jsonrpc_error(req_id, -32602, "Invalid params: 'arguments' must be an object")

            res = self.call_tool(tool_name, arguments or {})
            result_dict = res.to_dict()
            return 200, {
                "jsonrpc": "2.0",
                "id": req_id,
                "result": {
                    "content": [{"type": "text", "text": json.dumps(result_dict, ensure_ascii=False)}],
                    "structuredContent": result_dict,
                    "isError": not res.ok,
                },
            }

        if req_id is None:
            return 204, None
        return 404, _jsonrpc_error(req_id, -32601, f"Method not found: {method}")


def _build_default_runtime() -> RobotMcpRuntime:
    autonomy = parse_autonomy_level(os.getenv("ROBOT_MCP_AUTONOMY", "L1_VISUAL_APPROACH"))
    require_confirm = os.getenv("ROBOT_MCP_REQUIRE_NAV_CONFIRM", "false").strip().lower() in ("1", "true", "yes")
    gate = SafetyPolicyGate(autonomy_level=autonomy, require_confirm_for_nav=require_confirm)

    adapter_kind = os.getenv("ROBOT_MCP_ADAPTER", "x2").strip().lower()
    if adapter_kind == "mock":
        adapter: RobotSkillAdapter = MockRobotAdapter()
    else:
        adapter = AgiBotX2Adapter(policy_gate=gate)
    return RobotMcpRuntime(adapter=adapter, policy_gate=gate)


def create_mcp_app(runtime: Optional[RobotMcpRuntime] = None) -> "FastAPI":
    """Create a FastAPI app exposing MCP JSON-RPC 2.0 and control/inspection endpoints."""
    if not _FASTAPI_AVAILABLE or _FastAPI is None:
        raise ImportError("fastapi is required to create the MCP HTTP app (pip install fastapi uvicorn).")

    rt = runtime if runtime is not None else _build_default_runtime()
    app = _FastAPI(title="AgiBot Embodied Skill MCP Server", version=SERVER_INFO["version"])
    app.state.runtime = rt

    @app.post("/mcp")
    async def mcp_endpoint(request: Request) -> Any:
        try:
            payload = await request.json()
        except Exception as exc:
            return JSONResponse(status_code=400, content=_jsonrpc_error(None, -32700, f"Parse error: {exc}"))
        status_code, body = rt.handle_jsonrpc(payload)
        if body is None:
            return Response(status_code=status_code)
        return JSONResponse(status_code=status_code, content=body)

    @app.get("/health")
    async def health_endpoint() -> Dict[str, Any]:
        return {
            "ok": True,
            "service": "robot_mcp",
            "adapter": type(rt.adapter).__name__,
            "autonomy_level": rt.policy_gate.autonomy_level.value,
            "tools_count": len(rt.list_tools()),
        }

    @app.get("/tools")
    async def tools_endpoint() -> Dict[str, Any]:
        return {
            "tools": rt.list_tools(),
            "openai_tools": rt.list_openai_tools(),
        }

    @app.get("/policy")
    async def get_policy_endpoint() -> Dict[str, Any]:
        return rt.policy_gate.to_dict()

    @app.post("/policy")
    async def update_policy_endpoint(request: Request) -> Dict[str, Any]:
        payload = await request.json()
        if not isinstance(payload, dict):
            return JSONResponse(status_code=400, content={"error": "Expected JSON object"})
        if payload.get("estop") is True:
            rt.policy_gate.on_estop()
        if "autonomy_level" in payload and payload["autonomy_level"] is not None:
            rt.policy_gate.set_autonomy_level(payload["autonomy_level"])
        if "require_confirm_for_nav" in payload and payload["require_confirm_for_nav"] is not None:
            rt.policy_gate.require_confirm_for_nav = bool(payload["require_confirm_for_nav"])
        return rt.policy_gate.to_dict()

    return app


def main() -> None:
    """Run the Embodied Skill MCP server via uvicorn."""
    import uvicorn  # type: ignore

    host = os.getenv("ROBOT_MCP_HOST", "0.0.0.0")
    port = int(os.getenv("ROBOT_MCP_PORT", "8098"))
    uvicorn.run(create_mcp_app(), host=host, port=port)


if __name__ == "__main__":
    main()
