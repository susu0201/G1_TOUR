"""M3 tests: Pluggable NavigationBackends (DynamicA* & ROS 2 Nav2 slot) and optional VLA local nav plugin."""

from __future__ import annotations

import threading
from typing import Any, Dict, List

import pytest


def test_m3_1_navigation_backends_and_nav2_fallback() -> None:
    from robot_mcp.adapters.nav_backends import DynamicAStarNavBackend, Ros2Nav2Backend
    from robot_mcp.adapters.x2_adapter import AgiBotX2Adapter

    calls: List[Dict[str, Any]] = []

    class _FakeBridge:
        def navigate_to_pose(self, x: float, y: float, yaw: float = 0.0, label: str = "") -> Dict[str, Any]:
            calls.append({"x": x, "y": y, "yaw": yaw, "label": label})
            return {"success": True, "message": f"dispatched {label}"}

    astar = DynamicAStarNavBackend(bridge=_FakeBridge())
    nav2_no_fb = Ros2Nav2Backend(fallback_backend=None)
    assert nav2_no_fb.is_available() in (True, False)

    # Without fallback when Nav2 is absent, degrades cleanly with structured response
    res_unavail = nav2_no_fb.navigate_to_pose(x=2.0, y=1.0, yaw=0.0, label="test")
    assert res_unavail["success"] is False

    # With DynamicAStar fallback, Ros2Nav2Backend falls back safely
    nav2_with_fb = Ros2Nav2Backend(fallback_backend=astar)
    adapter = AgiBotX2Adapter(bridge=_FakeBridge(), nav_backend=nav2_with_fb)
    mcp_res = adapter.navigate_to_node(pose={"x": 3.5, "y": -1.2, "yaw": 0.4}, node_id="arm_standpoint")
    assert mcp_res.ok is True
    assert len(calls) == 1
    assert calls[0]["x"] == pytest.approx(3.5)


def test_m3_2_vla_plugin_disabled_by_default_preserves_14_tools(monkeypatch: Any) -> None:
    from robot_mcp.adapters.mock_adapter import MockRobotAdapter
    from robot_mcp.policy_gate import SafetyPolicyGate
    from robot_mcp.schemas import AutonomyLevel
    from robot_mcp.server import RobotMcpRuntime
    from robot_mcp.skills import VlaLocalNavPlugin

    monkeypatch.delenv("VLA_NAV_URL", raising=False)
    plugin = VlaLocalNavPlugin()
    assert plugin.enabled is False

    adapter = MockRobotAdapter(enable_locomotion=True, enable_gestures=True)
    rt = RobotMcpRuntime(
        adapter=adapter,
        policy_gate=SafetyPolicyGate(autonomy_level=AutonomyLevel.L2_AUTONOMOUS_EXPLORE),
        vla_plugin=plugin,
    )
    tools = rt.list_tools()
    assert len(tools) == 14
    assert all(t["name"] != "skill.vla_local_navigate" for t in tools)

    direct = plugin.run(adapter, "walk to the blue arm")
    assert direct.ok is False and direct.code == "NOT_FOUND"


def test_m3_3_vla_plugin_enabled_steps_and_safety_abort(monkeypatch: Any) -> None:
    from robot_mcp.adapters.mock_adapter import MockRobotAdapter
    from robot_mcp.policy_gate import SafetyPolicyGate
    from robot_mcp.schemas import AutonomyLevel
    from robot_mcp.server import RobotMcpRuntime
    from robot_mcp.skills import VlaLocalNavPlugin

    actions = iter(
        [
            {"action": "turn_left", "angle_deg": 15.0},
            {"action": "forward", "distance_m": 0.3},
            {"action": "stop"},
        ]
    )
    monkeypatch.setattr("robot_mcp.skills.vla_local_nav._post_step_json", lambda *_a, **_kw: next(actions))

    plugin = VlaLocalNavPlugin(endpoint_url="http://127.0.0.1:18999", max_steps=6)
    assert plugin.enabled is True

    adapter = MockRobotAdapter(
        objects=[{"label": "blue robotic arm", "room_id": "1801", "xyz": [1.5, 0.0, 0.8]}],
        enable_locomotion=True,
        enable_gestures=True,
    )
    gate = SafetyPolicyGate(autonomy_level=AutonomyLevel.L1_VISUAL_APPROACH)
    rt = RobotMcpRuntime(adapter=adapter, policy_gate=gate, vla_plugin=plugin)

    assert len(rt.list_tools()) == 15
    res = rt.call_tool("skill.vla_local_navigate", {"instruction": "walk to blue robotic arm"})
    assert res.ok is True
    assert res.data["stopped_by"] == "vla_stop"
    assert len(res.data["steps"]) == 3

    # E-STOP blocks VLA execution before dispatching steps
    adapter.estop = True
    blocked = rt.call_tool("skill.vla_local_navigate", {"instruction": "walk to blue robotic arm"})
    assert blocked.ok is False and blocked.code == "SAFETY_BLOCKED"

    # Cancellation during wait aborts cleanly
    adapter.estop = False
    ev = threading.Event()
    ev.set()
    cancelled = plugin.run(adapter, "walk forward", cancel_event=ev)
    assert cancelled.ok is False and cancelled.code == "CANCELLED"
