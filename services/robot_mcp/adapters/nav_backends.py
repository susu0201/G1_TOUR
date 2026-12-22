"""Pluggable navigation backend abstractions (Dynamic A* default & optional ROS 2 Nav2 slot)."""

from __future__ import annotations

from abc import ABC, abstractmethod
import os
import threading
import uuid
from typing import Any, Callable, Dict, Optional


class NavigationBackend(ABC):
    """Abstract path execution backend invoked by AgiBotX2Adapter.navigate_to_node."""

    backend_name: str = "base"

    @abstractmethod
    def navigate_to_pose(
        self,
        *,
        x: float,
        y: float,
        yaw: float = 0.0,
        label: str = "",
        allow_detour: bool = True,
        cancel_event: Optional[threading.Event] = None,
    ) -> Dict[str, Any]:
        """Dispatch goal pose navigation and return standardized response dict."""

    @abstractmethod
    def cancel(self, reason: str = "operator_cancel") -> Dict[str, Any]:
        """Cancel active navigation goal on this backend."""


class DynamicAStarNavBackend(NavigationBackend):
    """Default backend delegating to X2's Dynamic A* + M0.3 obstacle detour stack."""

    backend_name = "dynamic_astar"

    def __init__(
        self,
        *,
        bridge: Any = None,
        console_url: str = "http://127.0.0.1:8090",
        http_post_fn: Optional[Callable[[str, str, Dict[str, Any], float], Any]] = None,
        http_timeout_s: float = 9.0,
    ) -> None:
        self.bridge = bridge
        self.console_url = str(console_url or "http://127.0.0.1:8090").strip().rstrip("/")
        self._http_post_fn = http_post_fn
        self.http_timeout_s = max(0.5, float(http_timeout_s))

    def navigate_to_pose(
        self,
        *,
        x: float,
        y: float,
        yaw: float = 0.0,
        label: str = "",
        allow_detour: bool = True,
        cancel_event: Optional[threading.Event] = None,
    ) -> Dict[str, Any]:
        if cancel_event is not None and cancel_event.is_set():
            return {"success": False, "reason": "cancelled", "message": "Navigation cancelled."}
        if self.bridge is not None and hasattr(self.bridge, "navigate_to_pose"):
            resp = dict(self.bridge.navigate_to_pose(x=float(x), y=float(y), yaw=float(yaw), label=label))
            resp.setdefault("backend", self.backend_name)
            return resp
        if self._http_post_fn is not None:
            _, resp = self._http_post_fn(
                "POST",
                f"{self.console_url}/api/nav/goal",
                {"x": float(x), "y": float(y), "yaw": float(yaw), "label": label, "allow_detour": bool(allow_detour)},
                self.http_timeout_s,
            )
            out = dict(resp)
            out.setdefault("backend", self.backend_name)
            return out
        return {"success": False, "reason": "unavailable", "message": "DynamicAStarNavBackend has no bridge or HTTP client."}

    def cancel(self, reason: str = "operator_cancel") -> Dict[str, Any]:
        if self.bridge is not None and hasattr(self.bridge, "execute_command"):
            res = self.bridge.execute_command("stop_motion")
            return {"ok": True, "backend": self.backend_name, "reason": reason, "result": res}
        if self._http_post_fn is not None:
            _, resp = self._http_post_fn("POST", f"{self.console_url}/api/nav/cancel", {"reason": reason}, self.http_timeout_s)
            return {"ok": True, "backend": self.backend_name, "reason": reason, "result": resp}
        return {"ok": False, "backend": self.backend_name, "reason": reason}


class Ros2Nav2Backend(NavigationBackend):
    """ROS 2 Nav2 (`nav2_msgs/action/NavigateToPose`) action client backend with safe fallback.

    HAL still enforces chassis lock, standing posture, and E1R/RGB-D safety brake in
    `x2_nav2_cmd_vel_bridge`; this backend never bypasses hardware safety checks and falls
    back cleanly to `fallback_backend` when ROS 2 / Nav2 action server is absent.
    """

    backend_name = "ros2_nav2"

    def __init__(
        self,
        *,
        action_name: str = "/navigate_to_pose",
        fallback_backend: Optional[NavigationBackend] = None,
        bridge: Any = None,
        node: Any = None,
        action_client: Any = None,
    ) -> None:
        self.action_name = str(action_name or "/navigate_to_pose")
        self.fallback_backend = fallback_backend
        self.bridge = bridge
        self.node = node
        self._action_client = action_client
        self._active_goal_handle: Any = None

    def is_available(self) -> bool:
        if self._action_client is not None:
            return True
        try:
            import rclpy  # noqa: F401
            from nav2_msgs.action import NavigateToPose  # noqa: F401

            return True
        except Exception:
            return False

    def _get_action_client(self) -> Any:
        if self._action_client is not None:
            return self._action_client
        if self.node is None:
            return None
        try:
            import rclpy
            from nav2_msgs.action import NavigateToPose
            from rclpy.action import ActionClient

            if not rclpy.ok():
                return None
            client = ActionClient(self.node, NavigateToPose, self.action_name)
            self._action_client = client
            return client
        except Exception:
            return None

    def _fallback_or_unavailable(
        self,
        *,
        x: float,
        y: float,
        yaw: float,
        label: str,
        allow_detour: bool,
        cancel_event: Optional[threading.Event],
        reason: str,
        message: str,
    ) -> Dict[str, Any]:
        if self.fallback_backend is not None:
            res = self.fallback_backend.navigate_to_pose(
                x=x,
                y=y,
                yaw=yaw,
                label=label,
                allow_detour=allow_detour,
                cancel_event=cancel_event,
            )
            res["fallback_from"] = self.backend_name
            return res
        return {
            "success": False,
            "available": False,
            "reason": reason,
            "backend": self.backend_name,
            "message": message,
        }

    def navigate_to_pose(
        self,
        *,
        x: float,
        y: float,
        yaw: float = 0.0,
        label: str = "",
        allow_detour: bool = True,
        cancel_event: Optional[threading.Event] = None,
    ) -> Dict[str, Any]:
        import math

        if cancel_event is not None and cancel_event.is_set():
            return {"success": False, "reason": "cancelled", "message": "Navigation cancelled."}
        if not self.is_available():
            return self._fallback_or_unavailable(
                x=x,
                y=y,
                yaw=yaw,
                label=label,
                allow_detour=allow_detour,
                cancel_event=cancel_event,
                reason="nav2_unavailable",
                message="ROS 2 Nav2 (rclpy / nav2_msgs) is not available in this environment.",
            )

        client = self._get_action_client()
        if client is None or not client.wait_for_server(timeout_sec=0.5):
            return self._fallback_or_unavailable(
                x=x,
                y=y,
                yaw=yaw,
                label=label,
                allow_detour=allow_detour,
                cancel_event=cancel_event,
                reason="nav2_action_server_unconfigured",
                message=f"Nav2 action server {self.action_name} is not active or no ROS node is bound.",
            )

        try:
            from nav2_msgs.action import NavigateToPose

            goal_msg = NavigateToPose.Goal()
            goal_msg.pose.header.frame_id = "map"
            goal_msg.pose.pose.position.x = float(x)
            goal_msg.pose.pose.position.y = float(y)
            goal_msg.pose.pose.orientation.z = math.sin(0.5 * float(yaw))
            goal_msg.pose.pose.orientation.w = math.cos(0.5 * float(yaw))
            send_future = client.send_goal_async(goal_msg)
            self._active_goal_handle = send_future
            return {
                "success": True,
                "accepted": True,
                "dispatched": True,
                "backend": self.backend_name,
                "goal": {"x": float(x), "y": float(y), "yaw": float(yaw), "label": label},
                "message": f"Dispatched Nav2 goal ({float(x):.2f}, {float(y):.2f}).",
            }
        except Exception as exc:
            return self._fallback_or_unavailable(
                x=x,
                y=y,
                yaw=yaw,
                label=label,
                allow_detour=allow_detour,
                cancel_event=cancel_event,
                reason="nav2_dispatch_error",
                message=f"Nav2 goal dispatch error: {exc}",
            )

    def cancel(self, reason: str = "operator_cancel") -> Dict[str, Any]:
        handle = self._active_goal_handle
        if handle is not None:
            try:
                if hasattr(handle, "done") and handle.done() and hasattr(handle, "result"):
                    gh = handle.result()
                    if gh is not None and hasattr(gh, "cancel_goal_async"):
                        gh.cancel_goal_async()
                elif hasattr(handle, "cancel_goal_async"):
                    handle.cancel_goal_async()
            except Exception:
                pass
            self._active_goal_handle = None
            return {"ok": True, "backend": self.backend_name, "reason": reason}
        if self.fallback_backend is not None:
            return self.fallback_backend.cancel(reason=reason)
        return {"ok": False, "backend": self.backend_name, "reason": reason, "message": "Nav2 unavailable."}


class ConsoleProxyNavBackend(NavigationBackend):
    """Unified navigation backend delegating via TourConsoleBridge / Console API with explicit backend & task ID."""

    def __init__(
        self,
        *,
        backend_name: str = "nav2",
        bridge: Any = None,
        console_url: str = "http://127.0.0.1:8090",
        http_post_fn: Optional[Callable[[str, str, Dict[str, Any], float], Any]] = None,
        http_timeout_s: float = 9.0,
    ) -> None:
        self.backend_name = str(backend_name or "nav2").strip().lower() or "nav2"
        self.bridge = bridge
        self.console_url = str(console_url or "http://127.0.0.1:8090").strip().rstrip("/")
        self._http_post_fn = http_post_fn
        self.http_timeout_s = max(0.5, float(http_timeout_s))
        self._active_task_id: str = ""

    def navigate_to_pose(
        self,
        *,
        x: float,
        y: float,
        yaw: float = 0.0,
        label: str = "",
        allow_detour: bool = True,
        cancel_event: Optional[threading.Event] = None,
    ) -> Dict[str, Any]:
        if cancel_event is not None and cancel_event.is_set():
            return {"success": False, "reason": "cancelled", "lifecycle_state": "Cancelled", "message": "Navigation cancelled."}
        task_id = f"mcp_{uuid.uuid4().hex[:10]}"
        self._active_task_id = task_id
        if self.bridge is not None and hasattr(self.bridge, "navigate_to_pose"):
            try:
                resp = dict(self.bridge.navigate_to_pose(
                    x=float(x), y=float(y), yaw=float(yaw), label=label,
                    nav_backend=self.backend_name, nav_task_id=task_id,
                ))
            except TypeError:
                resp = dict(self.bridge.navigate_to_pose(x=float(x), y=float(y), yaw=float(yaw), label=label))
            resp.setdefault("backend", self.backend_name)
            resp.setdefault("nav_task_id", task_id)
            return resp
        if self._http_post_fn is not None:
            _, resp = self._http_post_fn(
                "POST",
                f"{self.console_url}/api/nav/goal",
                {
                    "x": float(x), "y": float(y), "yaw": float(yaw), "label": label,
                    "allow_detour": bool(allow_detour), "nav_backend": self.backend_name, "nav_task_id": task_id,
                },
                self.http_timeout_s,
            )
            out = dict(resp)
            out.setdefault("backend", self.backend_name)
            out.setdefault("nav_task_id", task_id)
            return out
        return {"success": False, "reason": "unavailable", "backend": self.backend_name, "message": "No bridge or HTTP client."}

    def cancel(self, reason: str = "operator_cancel") -> Dict[str, Any]:
        task_id = self._active_task_id
        self._active_task_id = ""
        if self.bridge is not None and hasattr(self.bridge, "execute_command"):
            res = self.bridge.execute_command("cancel_nav" if hasattr(self.bridge, "cancel_navigation") else "stop_motion")
            return {"ok": True, "backend": self.backend_name, "nav_task_id": task_id, "reason": reason, "result": res}
        if self._http_post_fn is not None:
            _, resp = self._http_post_fn(
                "POST", f"{self.console_url}/api/nav/cancel", {"reason": reason, "nav_task_id": task_id}, self.http_timeout_s
            )
            return {"ok": True, "backend": self.backend_name, "nav_task_id": task_id, "reason": reason, "result": resp}
        return {"ok": False, "backend": self.backend_name, "nav_task_id": task_id, "reason": reason}


def create_navigation_backend(
    backend_name: Optional[str] = None,
    *,
    bridge: Any = None,
    console_url: str = "http://127.0.0.1:8090",
    http_post_fn: Optional[Callable[[str, str, Dict[str, Any], float], Any]] = None,
    http_timeout_s: float = 9.0,
) -> NavigationBackend:
    """Factory selecting the single explicit navigation backend from arg or X2_NAV_BACKEND (default 'nav2')."""
    selected = str(backend_name or os.getenv("X2_NAV_BACKEND", "nav2") or "nav2").strip().lower()
    if selected in ("astar", "dynamic_astar"):
        return DynamicAStarNavBackend(
            bridge=bridge, console_url=console_url, http_post_fn=http_post_fn, http_timeout_s=http_timeout_s
        )
    if selected in ("official", "official_pnc", "pnc"):
        return ConsoleProxyNavBackend(
            backend_name="official_pnc", bridge=bridge, console_url=console_url, http_post_fn=http_post_fn, http_timeout_s=http_timeout_s
        )
    return ConsoleProxyNavBackend(
        backend_name="nav2", bridge=bridge, console_url=console_url, http_post_fn=http_post_fn, http_timeout_s=http_timeout_s
    )
