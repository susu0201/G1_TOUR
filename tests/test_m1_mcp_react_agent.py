"""M1 tests: Standardized Embodied MCP Server, SafetyPolicyGate, WorkingMemory, ReActOrchestrator, and Console/Brain routes."""

from __future__ import annotations

import asyncio
import json
from pathlib import Path
from typing import Any, Dict, List

import pytest


def _has_module(name: str) -> bool:
    try:
        __import__(name)
        return True
    except ImportError:
        return False


def test_m1_1_mcp_tools_decoupling_and_policy_gate() -> None:
    from robot_mcp.adapters.mock_adapter import MockRobotAdapter
    from robot_mcp.policy_gate import SafetyPolicyGate
    from robot_mcp.schemas import AutonomyLevel
    from robot_mcp.server import RobotMcpRuntime

    adapter = MockRobotAdapter(
        objects=[
            {"label": "blue robotic arm", "room_id": "1801", "xyz": [2.2, 1.5, 0.9], "visible_yaw_deg": 90.0}
        ],
        enable_locomotion=True,
        enable_gestures=True,
    )
    gate = SafetyPolicyGate(autonomy_level=AutonomyLevel.L0_QA_ONLY)
    rt = RobotMcpRuntime(adapter=adapter, policy_gate=gate)

    # JSON-RPC 2.0 tools/list
    http_status, list_resp = rt.handle_jsonrpc({"jsonrpc": "2.0", "id": 1, "method": "tools/list", "params": {}})
    assert http_status == 200 and list_resp is not None
    tools = list_resp["result"]["tools"]
    names = {t["name"] for t in tools}
    assert {"telemetry.get_state", "skill.active_visual_search", "nav.navigate_to_node", "safety.stop_all"} <= names

    # L0 blocks L1 visual search & L2 navigation
    r_l0 = rt.call_tool("skill.active_visual_search", {"query": "blue robotic arm"})
    assert r_l0.ok is False
    assert r_l0.code == "POLICY_DENIED"

    # L1 allows active_visual_search (sweeps until yaw~90deg and locates arm), still blocks L2 nav
    gate.autonomy_level = AutonomyLevel.L1_VISUAL_APPROACH
    r_l2_denied = rt.call_tool("nav.navigate_to_node", {"room_id": "1801"})
    assert r_l2_denied.ok is False and r_l2_denied.code == "POLICY_DENIED"

    # Chassis locked overrides L1 & L2 with SAFETY_BLOCKED
    adapter.enable_locomotion = False
    r_locked = rt.call_tool("skill.active_visual_search", {"query": "blue robotic arm"})
    assert r_locked.ok is False and r_locked.code == "SAFETY_BLOCKED"
    assert "chassis_locked" in r_locked.human_summary

    # Unlock chassis -> active_visual_search sweeps and finds the arm
    adapter.enable_locomotion = True
    r_search = rt.call_tool("skill.active_visual_search", {"query": "blue robotic arm", "step_deg": 45})
    assert r_search.ok is True
    assert r_search.data["found"] is True

    # E-STOP downgrades autonomy to L0 and blocks motion
    adapter.estop = True
    gate.on_estop()
    assert gate.autonomy_level == AutonomyLevel.L0_QA_ONLY
    r_estop = rt.call_tool("motion.turn_body", {"angle_deg": 30})
    assert r_estop.ok is False and r_estop.code == "SAFETY_BLOCKED"
    # safety.stop_all is always allowed
    assert rt.call_tool("safety.stop_all", {"reason": "test"}).ok is True


def test_m1_2_react_orchestrator_working_memory_and_cancel() -> None:
    from brain_server.agent.autonomy_policy import AutonomyPolicyState
    from brain_server.agent.mcp_client import EmbodiedMcpClient
    from brain_server.agent.react_orchestrator import ReActOrchestrator
    from brain_server.agent.working_memory import WorkingMemoryStore
    from robot_mcp.adapters.mock_adapter import MockRobotAdapter
    from robot_mcp.policy_gate import SafetyPolicyGate
    from robot_mcp.schemas import AutonomyLevel
    from robot_mcp.server import RobotMcpRuntime

    adapter = MockRobotAdapter(
        objects=[{"label": "blue robotic arm", "room_id": "1801", "xyz": [2.2, 1.5, 0.9], "visible_yaw_deg": 90.0}],
        enable_locomotion=True,
        enable_gestures=True,
    )
    gate = SafetyPolicyGate(autonomy_level=AutonomyLevel.L2_AUTONOMOUS_EXPLORE)
    rt = RobotMcpRuntime(adapter=adapter, policy_gate=gate)
    client = EmbodiedMcpClient(runtime=rt)
    memory = WorkingMemoryStore()
    policy = AutonomyPolicyState(autonomy_level="L2_AUTONOMOUS_EXPLORE")

    # Scripted multi-step ReAct LLM:
    # Step 1 -> scene_graph.query (miss) -> Step 2 -> skill.active_visual_search (hit at 90 deg) -> Step 3 -> nav.navigate_to_node -> Step 4 -> final reply
    step_idx = {"n": 0}

    async def scripted_llm(messages: List[Dict[str, Any]], openai_tools: List[Dict[str, Any]]) -> Dict[str, Any]:
        step_idx["n"] += 1
        n = step_idx["n"]
        if n == 1:
            return {"content": "先查场景图", "tool_calls": [{"name": "scene_graph.query", "arguments": {"query": "蓝色机械臂"}}]}
        if n == 2:
            return {"content": "当前未查到，主动环视搜索", "tool_calls": [{"name": "skill.active_visual_search", "arguments": {"query": "blue robotic arm", "step_deg": 45}}]}
        if n == 3:
            return {"content": "已发现目标，规划前往", "tool_calls": [{"name": "nav.navigate_to_node", "arguments": {"room_id": "1801"}}]}
        return {"content": "我已绕过障碍到达蓝色机械臂旁。", "tool_calls": []}

    orch = ReActOrchestrator(client, memory, policy, max_steps=6, llm_step_fn=scripted_llm)
    events: List[Dict[str, Any]] = []

    async def _run() -> Dict[str, Any]:
        async def _on_ev(ev: Dict[str, Any]) -> None:
            events.append(ev)

        return await orch.run_goal(session_id="s_m1", query_text="带我去看看蓝色机械臂", on_event=_on_ev)

    res = asyncio.run(_run())
    assert res["status"] == "completed"
    assert "蓝色机械臂" in res["reply_text"]
    ev_types = [e["type"] for e in events]
    assert "agent_plan" in ev_types
    assert "agent_step" in ev_types
    assert "mcp_tool_call" in ev_types
    assert "vision_hit" in ev_types
    assert "mcp_tool_result" in ev_types

    # Multi-turn working memory retained
    turns = memory.get_recent_turns("s_m1")
    assert len(turns) >= 2

    # Cooperative cancellation mid-loop
    async def cancelling_llm(messages: List[Dict[str, Any]], openai_tools: List[Dict[str, Any]]) -> Dict[str, Any]:
        active = memory.get_active_task()
        if active is not None:
            memory.cancel_task(active.task_id)
        return {"content": "继续", "tool_calls": [{"name": "telemetry.get_state", "arguments": {}}]}

    orch_c = ReActOrchestrator(client, memory, policy, max_steps=6, llm_step_fn=cancelling_llm)
    res_c = asyncio.run(orch_c.run_goal(session_id="s_m1_cancel", query_text="测试取消"))
    assert res_c["status"] == "cancelled"


def test_m1_3_brain_and_console_agent_endpoints(tmp_path: Path) -> None:
    if not (_has_module("fastapi") and _has_module("httpx") and _has_module("flask")):
        pytest.skip("fastapi/httpx/flask required")
    from fastapi.testclient import TestClient
    from brain_server import app as brain_app
    from web_console.flask_app import create_app

    # Brain agent endpoints
    bclient = TestClient(brain_app.app)
    r_pol = bclient.post("/v1/agent/policy", json={"autonomy_level": "L0_QA_ONLY", "reason": "test"})
    assert r_pol.status_code == 200
    assert r_pol.json()["autonomy_level"] == "L0_QA_ONLY"
    assert bclient.get("/v1/agent/tools").status_code == 200
    assert bclient.post("/v1/agent/cancel", json={"reason": "test"}).status_code == 200

    # Console standalone Flask app agent endpoints & estop downgrade
    capp = create_app()
    tc = capp.test_client()
    r_cp = tc.post("/api/agent/policy", json={"autonomy_level": "L2_AUTONOMOUS_EXPLORE", "reason": "test"})
    assert r_cp.status_code == 200
    assert r_cp.get_json()["autonomy_level"] == "L2_AUTONOMOUS_EXPLORE"
    assert tc.get("/api/agent/policy").get_json()["autonomy_level"] == "L2_AUTONOMOUS_EXPLORE"
    # E-STOP downgrades autonomy to L0_QA_ONLY
    r_estop = tc.post("/api/command", json={"command": "estop"})
    assert r_estop.status_code == 200
    assert tc.get("/api/status").get_json()["autonomy_level"] == "L0_QA_ONLY"
    tc.post("/api/command", json={"command": "clear_estop"})
