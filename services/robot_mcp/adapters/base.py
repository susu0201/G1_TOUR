"""Hardware-agnostic abstract adapter interface for embodied robot skills."""

from __future__ import annotations

import threading
from abc import ABC, abstractmethod
from typing import Any, Dict, Optional, Sequence

from ..schemas import McpToolResult


class RobotSkillAdapter(ABC):
    """Abstract base class defining the 14 canonical embodied robot skill methods."""

    @abstractmethod
    def get_telemetry(self) -> Dict[str, Any]:
        """Return live telemetry dictionary used by policy checks and `telemetry.get_state`."""

    def get_state(self) -> McpToolResult:
        """Return standardized `telemetry.get_state` result from live telemetry."""
        telemetry = self.get_telemetry()
        return McpToolResult(
            ok=True,
            code="OK",
            data={"telemetry": telemetry},
            human_summary="Telemetry snapshot retrieved.",
        )

    @abstractmethod
    def query_scene_graph(
        self,
        query: str,
        room_id: Optional[str] = None,
        node_kind: Optional[str] = None,
        top_k: int = 5,
    ) -> McpToolResult:
        """Query semantic rooms, POIs, discovered 3D objects, or knowledge nodes."""

    @abstractmethod
    def observe_and_locate(
        self,
        query: str,
        prompt_en: str = "",
        camera: str = "head_rgbd",
        conf_thresh: float = 0.25,
    ) -> McpToolResult:
        """Locate an object in the current camera view and estimate 3D coordinates."""

    @abstractmethod
    def active_visual_search(
        self,
        query: str,
        prompt_en: str = "",
        max_sweep_deg: float = 360.0,
        step_deg: float = 45.0,
        cancel_event: Optional[threading.Event] = None,
    ) -> McpToolResult:
        """Sweep in place in bounded steps while running visual detection."""

    @abstractmethod
    def turn_and_approach(
        self,
        query: Optional[str] = None,
        target_xyz: Optional[Sequence[float]] = None,
        stop_distance_m: float = 0.85,
        prompt_en: str = "",
        cancel_event: Optional[threading.Event] = None,
    ) -> McpToolResult:
        """Turn toward a located object or 3D point and approach to `stop_distance_m`."""

    @abstractmethod
    def move_relative(
        self,
        dx_m: float,
        dy_m: float = 0.0,
        cancel_event: Optional[threading.Event] = None,
    ) -> McpToolResult:
        """Translate in body frame (+dx_m forward, +dy_m left)."""

    @abstractmethod
    def turn_body(
        self,
        angle_deg: float,
        cancel_event: Optional[threading.Event] = None,
    ) -> McpToolResult:
        """Rotate body in place by relative `angle_deg` (+left, -right)."""

    @abstractmethod
    def navigate_to_node(
        self,
        node_id: Optional[str] = None,
        room_id: Optional[str] = None,
        pose: Optional[Dict[str, Any]] = None,
        allow_detour: bool = True,
        cancel_event: Optional[threading.Event] = None,
    ) -> McpToolResult:
        """Navigate autonomously to a semantic node, room, or explicit pose."""

    @abstractmethod
    def explore_room_for_object(
        self,
        room_id: str,
        query: str,
        prompt_en: str = "",
        cancel_event: Optional[threading.Event] = None,
    ) -> McpToolResult:
        """Navigate to `room_id` and run active visual search for `query`."""

    @abstractmethod
    def play_gesture(self, gesture_id: str, speech_bound: bool = False) -> McpToolResult:
        """Trigger a preset upper-body or head gesture."""

    @abstractmethod
    def stop_gesture(self, reason: str = "") -> McpToolResult:
        """Stop any active gesture."""

    @abstractmethod
    def set_expression(self, expression_id: str) -> McpToolResult:
        """Set the robot head display facial expression."""

    @abstractmethod
    def explain_node(self, node_id: str, audience_level: str = "standard") -> McpToolResult:
        """Explain a scene graph node or POI at the requested audience depth."""

    @abstractmethod
    def stop_all(self, reason: str = "mcp_stop_all") -> McpToolResult:
        """Immediately cancel navigation, stop motion, stop speech, and stop gestures."""
