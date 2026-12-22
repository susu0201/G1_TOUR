"""Deterministic in-memory simulator adapter for testing Embodied Skill MCP."""

from __future__ import annotations

import math
import threading
from typing import Any, Dict, List, Optional, Sequence, Tuple

from ..schemas import McpToolResult
from .base import RobotSkillAdapter

_DEFAULT_FOV_HALF_DEG = 35.0


def _wrap_deg(angle_deg: float) -> float:
    return ((float(angle_deg) + 180.0) % 360.0) - 180.0


def _parse_pose(pose: Sequence[float] | Dict[str, Any]) -> Tuple[float, float, float]:
    if isinstance(pose, dict):
        return (
            float(pose.get("x", 0.0)),
            float(pose.get("y", 0.0)),
            _wrap_deg(float(pose.get("yaw", pose.get("yaw_deg", 0.0)))),
        )
    vals = list(pose)
    if len(vals) < 2:
        raise ValueError("pose must have at least x and y")
    yaw = float(vals[2]) if len(vals) >= 3 else 0.0
    return float(vals[0]), float(vals[1]), _wrap_deg(yaw)


class MockRobotAdapter(RobotSkillAdapter):
    """Deterministic simulator for embodied skills, FOV gating, safety locks, and call tracing."""

    def __init__(
        self,
        *,
        pose: Sequence[float] | Dict[str, Any] = (0.0, 0.0, 0.0),
        enable_locomotion: bool = True,
        enable_gestures: bool = True,
        estop: bool = False,
        alert_count: int = 0,
        current_room_id: str = "hall",
        objects: Optional[List[Dict[str, Any]]] = None,
        rooms: Optional[Dict[str, Dict[str, Any]]] = None,
    ) -> None:
        self._lock = threading.RLock()
        px, py, pyaw = _parse_pose(pose)
        self.x: float = px
        self.y: float = py
        self.yaw_deg: float = pyaw
        self.enable_locomotion: bool = bool(enable_locomotion)
        self.enable_gestures: bool = bool(enable_gestures)
        self.estop: bool = bool(estop)
        self.alert_count: int = int(alert_count)
        self.current_room_id: str = str(current_room_id)
        self.active_gesture: str = ""
        self.expression_id: str = "blink"
        self.speaking: bool = False
        self.motion_active: bool = False
        self.last_explained: Optional[Dict[str, Any]] = None
        self.objects: List[Dict[str, Any]] = [dict(o) for o in (objects or [])]
        self.rooms: Dict[str, Dict[str, Any]] = (
            {k: dict(v) for k, v in rooms.items()}
            if rooms is not None
            else {
                "hall": {"room_id": "hall", "name": "大厅", "pose": {"x": 0.0, "y": 0.0, "yaw": 0.0}},
                "1801": {"room_id": "1801", "name": "1801实验室", "pose": {"x": 4.0, "y": 0.0, "yaw": 0.0}},
                "1802": {"room_id": "1802", "name": "1802实验室", "pose": {"x": 8.0, "y": 2.0, "yaw": 90.0}},
            }
        )
        self.call_log: List[Dict[str, Any]] = []

    @property
    def pose(self) -> Tuple[float, float, float]:
        """Return current (x, y, yaw_deg) tuple."""
        return (self.x, self.y, self.yaw_deg)

    @pose.setter
    def pose(self, value: Sequence[float] | Dict[str, Any]) -> None:
        px, py, pyaw = _parse_pose(value)
        self.x, self.y, self.yaw_deg = px, py, pyaw

    def _record(self, method: str, **kwargs: Any) -> None:
        self.call_log.append({"method": method, "args": kwargs})

    def _check_locomotion_safety(self) -> Optional[McpToolResult]:
        if self.estop:
            return McpToolResult(
                ok=False,
                code="SAFETY_BLOCKED",
                data={"reason": "estop_active"},
                human_summary="Blocked by active E-STOP.",
            )
        if not self.enable_locomotion:
            return McpToolResult(
                ok=False,
                code="SAFETY_BLOCKED",
                data={"reason": "chassis_locked"},
                human_summary="Blocked because locomotion is locked.",
            )
        if self.alert_count > 0:
            return McpToolResult(
                ok=False,
                code="SAFETY_BLOCKED",
                data={"reason": "hardware_alerts_active", "alert_count": self.alert_count},
                human_summary="Blocked because hardware alerts are active.",
            )
        return None

    def get_telemetry(self) -> Dict[str, Any]:
        with self._lock:
            return {
                "pose": {"x": round(self.x, 4), "y": round(self.y, 4), "yaw": round(self.yaw_deg, 3)},
                "yaw_deg": round(self.yaw_deg, 3),
                "yaw_rad": round(math.radians(self.yaw_deg), 5),
                "enable_locomotion": self.enable_locomotion,
                "locomotion_enabled": self.enable_locomotion,
                "enable_gestures": self.enable_gestures,
                "estop": self.estop,
                "estop_active": self.estop,
                "alert_count": self.alert_count,
                "current_room_id": self.current_room_id,
                "active_gesture": self.active_gesture,
                "expression_id": self.expression_id,
                "speaking": self.speaking,
                "motion_active": self.motion_active,
                "battery_pct": 92.0,
            }

    def _match_object(self, query: str, prompt_en: str = "") -> List[Dict[str, Any]]:
        terms = [t.strip().lower() for t in (query, prompt_en) if str(t or "").strip()]
        if not terms:
            return []
        matches: List[Dict[str, Any]] = []
        for obj in self.objects:
            candidates = [
                str(obj.get("label", "")).lower(),
                str(obj.get("node_id", "")).lower(),
                *[str(a).lower() for a in (obj.get("aliases") or ())],
            ]
            if any(term in cand or cand in term for term in terms for cand in candidates if cand):
                matches.append(obj)
        return matches

    def query_scene_graph(
        self,
        query: str,
        room_id: Optional[str] = None,
        node_kind: Optional[str] = None,
        top_k: int = 5,
    ) -> McpToolResult:
        with self._lock:
            self._record("query_scene_graph", query=query, room_id=room_id, node_kind=node_kind, top_k=top_k)
            q_low = str(query or "").strip().lower()
            hits: List[Dict[str, Any]] = []

            if node_kind in (None, "", "room"):
                for rid, rinfo in self.rooms.items():
                    if room_id and rid != room_id:
                        continue
                    rname = str(rinfo.get("name", ""))
                    if not q_low or q_low in rid.lower() or q_low in rname.lower():
                        hits.append(
                            {
                                "node_id": rid,
                                "node_kind": "room",
                                "room_id": rid,
                                "label": rname or rid,
                                "pose": dict(rinfo.get("pose") or {}),
                            }
                        )

            if node_kind in (None, "", "object", "device", "poi"):
                for idx, obj in enumerate(self.objects):
                    oroom = str(obj.get("room_id", ""))
                    if room_id and oroom != room_id:
                        continue
                    okind = str(obj.get("node_kind", "object"))
                    if node_kind and okind != node_kind:
                        continue
                    label = str(obj.get("label", ""))
                    nid = str(obj.get("node_id") or f"obj_{idx}")
                    aliases = [str(a) for a in (obj.get("aliases") or ())]
                    hay = " ".join([label, nid, oroom, *aliases]).lower()
                    if not q_low or q_low in hay:
                        hits.append(
                            {
                                "node_id": nid,
                                "node_kind": okind,
                                "room_id": oroom,
                                "label": label,
                                "xyz": list(obj.get("xyz") or [0.0, 0.0, 0.0]),
                                "visible_yaw_deg": float(obj.get("visible_yaw_deg", 0.0)),
                            }
                        )

            hits = hits[: max(1, int(top_k))]
            return McpToolResult(
                ok=True,
                code="OK",
                data={"query": query, "count": len(hits), "hits": hits},
                human_summary=f"Found {len(hits)} scene graph match(es) for '{query}'.",
            )

    def observe_and_locate(
        self,
        query: str,
        prompt_en: str = "",
        camera: str = "head_rgbd",
        conf_thresh: float = 0.25,
    ) -> McpToolResult:
        with self._lock:
            self._record(
                "observe_and_locate",
                query=query,
                prompt_en=prompt_en,
                camera=camera,
                conf_thresh=conf_thresh,
            )
            for obj in self._match_object(query, prompt_en=prompt_en):
                vis_yaw = float(obj.get("visible_yaw_deg", 0.0))
                yaw_diff = abs(_wrap_deg(self.yaw_deg - vis_yaw))
                if yaw_diff <= _DEFAULT_FOV_HALF_DEG:
                    xyz = [float(v) for v in (obj.get("xyz") or [1.5, 0.0, 0.8])]
                    dist = round(math.hypot(xyz[0] - self.x, xyz[1] - self.y), 3)
                    bearing = round(_wrap_deg(vis_yaw - self.yaw_deg), 2)
                    return McpToolResult(
                        ok=True,
                        code="OK",
                        data={
                            "found": True,
                            "query": query,
                            "label": obj.get("label", query),
                            "room_id": obj.get("room_id", self.current_room_id),
                            "xyz": xyz,
                            "target_xyz": xyz,
                            "distance_m": dist,
                            "bearing_deg": bearing,
                            "confidence": max(float(conf_thresh), 0.92),
                            "camera": camera,
                        },
                        human_summary=f"Located '{obj.get('label', query)}' at {xyz} (yaw diff {yaw_diff:.1f}°).",
                    )
            return McpToolResult(
                ok=False,
                code="NOT_FOUND",
                data={"found": False, "query": query, "yaw_deg": round(self.yaw_deg, 2)},
                human_summary=f"Object '{query}' not visible in current camera FOV (yaw={self.yaw_deg:.1f}°).",
            )

    def active_visual_search(
        self,
        query: str,
        prompt_en: str = "",
        max_sweep_deg: float = 360.0,
        step_deg: float = 45.0,
        cancel_event: Optional[threading.Event] = None,
    ) -> McpToolResult:
        self._record(
            "active_visual_search",
            query=query,
            prompt_en=prompt_en,
            max_sweep_deg=max_sweep_deg,
            step_deg=step_deg,
        )
        if cancel_event is not None and cancel_event.is_set():
            return McpToolResult(
                ok=False,
                code="CANCELLED",
                data={"found": False, "query": query, "swept_deg": 0.0, "steps": 0},
                human_summary="Active visual search cancelled before start.",
            )

        initial = self.observe_and_locate(query, prompt_en=prompt_en)
        if initial.ok:
            return McpToolResult(
                ok=True,
                code="OK",
                data={**initial.data, "swept_deg": 0.0, "steps": 0},
                human_summary=initial.human_summary,
            )

        step = float(step_deg) if abs(float(step_deg)) > 1e-3 else 45.0
        budget = max(0.0, float(max_sweep_deg))
        swept = 0.0
        steps = 0

        while swept < budget - 1e-6:
            if cancel_event is not None and cancel_event.is_set():
                return McpToolResult(
                    ok=False,
                    code="CANCELLED",
                    data={"found": False, "query": query, "swept_deg": round(swept, 2), "steps": steps},
                    human_summary="Active visual search cancelled.",
                )
            remaining = budget - swept
            delta = math.copysign(min(abs(step), remaining), step)
            turn_res = self.turn_body(delta, cancel_event=cancel_event)
            if not turn_res.ok:
                return turn_res
            swept += abs(delta)
            steps += 1
            obs = self.observe_and_locate(query, prompt_en=prompt_en)
            if obs.ok:
                return McpToolResult(
                    ok=True,
                    code="OK",
                    data={**obs.data, "swept_deg": round(swept, 2), "steps": steps},
                    human_summary=f"Found '{query}' after sweeping {swept:.1f}° in {steps} step(s).",
                )

        return McpToolResult(
            ok=False,
            code="NOT_FOUND",
            data={"found": False, "query": query, "swept_deg": round(swept, 2), "steps": steps},
            human_summary=f"Object '{query}' not found after sweeping {swept:.1f}°.",
        )

    def turn_and_approach(
        self,
        query: Optional[str] = None,
        target_xyz: Optional[Sequence[float]] = None,
        stop_distance_m: float = 0.85,
        prompt_en: str = "",
        cancel_event: Optional[threading.Event] = None,
    ) -> McpToolResult:
        with self._lock:
            self._record(
                "turn_and_approach",
                query=query,
                target_xyz=list(target_xyz) if target_xyz is not None else None,
                stop_distance_m=stop_distance_m,
                prompt_en=prompt_en,
            )
            if cancel_event is not None and cancel_event.is_set():
                return McpToolResult(ok=False, code="CANCELLED", data={}, human_summary="Approach cancelled.")
            blocked = self._check_locomotion_safety()
            if blocked is not None:
                return blocked

            coords: Optional[List[float]] = [float(v) for v in target_xyz] if target_xyz is not None else None
            if coords is None and query:
                obs = self.observe_and_locate(query, prompt_en=prompt_en)
                if not obs.ok:
                    return obs
                coords = list(obs.data["xyz"])
            if coords is None or len(coords) < 2:
                return McpToolResult(
                    ok=False,
                    code="ERROR",
                    data={},
                    human_summary="Either target_xyz or a visible query object is required.",
                )

            dx = coords[0] - self.x
            dy = coords[1] - self.y
            dist = math.hypot(dx, dy)
            target_yaw = math.degrees(math.atan2(dy, dx)) if dist > 1e-6 else self.yaw_deg
            self.yaw_deg = _wrap_deg(target_yaw)
            travel = max(0.0, dist - max(0.3, float(stop_distance_m)))
            if dist > 1e-6 and travel > 0.0:
                self.x += (dx / dist) * travel
                self.y += (dy / dist) * travel
            return McpToolResult(
                ok=True,
                code="OK",
                data={
                    "pose": {"x": round(self.x, 4), "y": round(self.y, 4), "yaw": round(self.yaw_deg, 3)},
                    "target_xyz": coords,
                    "stop_distance_m": float(stop_distance_m),
                    "traveled_m": round(travel, 3),
                },
                human_summary=f"Approached target to standoff {stop_distance_m:.2f}m.",
            )

    def move_relative(
        self,
        dx_m: float,
        dy_m: float = 0.0,
        cancel_event: Optional[threading.Event] = None,
    ) -> McpToolResult:
        with self._lock:
            self._record("move_relative", dx_m=dx_m, dy_m=dy_m)
            if cancel_event is not None and cancel_event.is_set():
                return McpToolResult(ok=False, code="CANCELLED", data={}, human_summary="move_relative cancelled.")
            blocked = self._check_locomotion_safety()
            if blocked is not None:
                return blocked
            rad = math.radians(self.yaw_deg)
            dx = float(dx_m)
            dy = float(dy_m)
            self.x += dx * math.cos(rad) - dy * math.sin(rad)
            self.y += dx * math.sin(rad) + dy * math.cos(rad)
            return McpToolResult(
                ok=True,
                code="OK",
                data={"pose": {"x": round(self.x, 4), "y": round(self.y, 4), "yaw": round(self.yaw_deg, 3)}},
                human_summary=f"Moved relative dx={dx:.2f}m, dy={dy:.2f}m.",
            )

    def turn_body(
        self,
        angle_deg: float,
        cancel_event: Optional[threading.Event] = None,
    ) -> McpToolResult:
        with self._lock:
            self._record("turn_body", angle_deg=angle_deg)
            if cancel_event is not None and cancel_event.is_set():
                return McpToolResult(ok=False, code="CANCELLED", data={}, human_summary="turn_body cancelled.")
            blocked = self._check_locomotion_safety()
            if blocked is not None:
                return blocked
            self.yaw_deg = _wrap_deg(self.yaw_deg + float(angle_deg))
            return McpToolResult(
                ok=True,
                code="OK",
                data={"pose": {"x": round(self.x, 4), "y": round(self.y, 4), "yaw": round(self.yaw_deg, 3)}},
                human_summary=f"Turned by {float(angle_deg):.1f}° to yaw={self.yaw_deg:.1f}°.",
            )

    def navigate_to_node(
        self,
        node_id: Optional[str] = None,
        room_id: Optional[str] = None,
        pose: Optional[Dict[str, Any]] = None,
        allow_detour: bool = True,
        cancel_event: Optional[threading.Event] = None,
    ) -> McpToolResult:
        with self._lock:
            self._record(
                "navigate_to_node",
                node_id=node_id,
                room_id=room_id,
                pose=pose,
                allow_detour=allow_detour,
            )
            if cancel_event is not None and cancel_event.is_set():
                return McpToolResult(ok=False, code="CANCELLED", data={}, human_summary="Navigation cancelled.")
            blocked = self._check_locomotion_safety()
            if blocked is not None:
                return blocked

            target_pose: Optional[Tuple[float, float, float]] = None
            resolved_room = room_id or self.current_room_id

            if pose is not None:
                target_pose = _parse_pose(pose)
            elif node_id:
                if node_id in self.rooms and self.rooms[node_id].get("pose"):
                    target_pose = _parse_pose(self.rooms[node_id]["pose"])
                    resolved_room = node_id
                else:
                    for obj in self.objects:
                        if str(obj.get("node_id", "")) == node_id or str(obj.get("label", "")) == node_id:
                            xyz = obj.get("xyz") or [0.0, 0.0, 0.0]
                            target_pose = (float(xyz[0]), float(xyz[1]), float(obj.get("visible_yaw_deg", self.yaw_deg)))
                            resolved_room = str(obj.get("room_id") or resolved_room)
                            break
            elif room_id and room_id in self.rooms:
                rpose = self.rooms[room_id].get("pose") or {"x": 0.0, "y": 0.0, "yaw": 0.0}
                target_pose = _parse_pose(rpose)
                resolved_room = room_id

            if target_pose is None:
                return McpToolResult(
                    ok=False,
                    code="NOT_FOUND",
                    data={"node_id": node_id, "room_id": room_id},
                    human_summary=f"Target node/room not found (node_id={node_id}, room_id={room_id}).",
                )

            self.x, self.y, self.yaw_deg = target_pose
            self.current_room_id = resolved_room
            return McpToolResult(
                ok=True,
                code="OK",
                data={
                    "room_id": self.current_room_id,
                    "node_id": node_id or resolved_room,
                    "pose": {"x": round(self.x, 4), "y": round(self.y, 4), "yaw": round(self.yaw_deg, 3)},
                },
                human_summary=f"Arrived at {node_id or resolved_room} ({self.x:.2f}, {self.y:.2f}).",
            )

    def explore_room_for_object(
        self,
        room_id: str,
        query: str,
        prompt_en: str = "",
        cancel_event: Optional[threading.Event] = None,
    ) -> McpToolResult:
        self._record("explore_room_for_object", room_id=room_id, query=query, prompt_en=prompt_en)
        nav_res = self.navigate_to_node(room_id=room_id, cancel_event=cancel_event)
        if not nav_res.ok:
            return nav_res
        search_res = self.active_visual_search(query=query, prompt_en=prompt_en, cancel_event=cancel_event)
        return McpToolResult(
            ok=search_res.ok,
            code=search_res.code,
            data={**search_res.data, "room_id": room_id, "arrived_pose": nav_res.data.get("pose")},
            human_summary=search_res.human_summary,
        )

    def play_gesture(self, gesture_id: str, speech_bound: bool = False) -> McpToolResult:
        with self._lock:
            self._record("play_gesture", gesture_id=gesture_id, speech_bound=speech_bound)
            if self.estop:
                return McpToolResult(ok=False, code="SAFETY_BLOCKED", data={"reason": "estop_active"}, human_summary="E-STOP active.")
            if not self.enable_gestures:
                return McpToolResult(ok=False, code="SAFETY_BLOCKED", data={"reason": "gestures_locked"}, human_summary="Gestures locked.")
            self.active_gesture = str(gesture_id)
            return McpToolResult(
                ok=True,
                code="OK",
                data={"gesture_id": self.active_gesture, "speech_bound": bool(speech_bound)},
                human_summary=f"Playing gesture '{self.active_gesture}'.",
            )

    def stop_gesture(self, reason: str = "") -> McpToolResult:
        with self._lock:
            self._record("stop_gesture", reason=reason)
            if self.estop:
                return McpToolResult(ok=False, code="SAFETY_BLOCKED", data={"reason": "estop_active"}, human_summary="E-STOP active.")
            prev = self.active_gesture
            self.active_gesture = ""
            return McpToolResult(
                ok=True,
                code="OK",
                data={"stopped_gesture": prev, "reason": reason},
                human_summary="Gesture stopped.",
            )

    def set_expression(self, expression_id: str) -> McpToolResult:
        with self._lock:
            self._record("set_expression", expression_id=expression_id)
            if self.estop:
                return McpToolResult(ok=False, code="SAFETY_BLOCKED", data={"reason": "estop_active"}, human_summary="E-STOP active.")
            self.expression_id = str(expression_id)
            return McpToolResult(
                ok=True,
                code="OK",
                data={"expression_id": self.expression_id},
                human_summary=f"Expression set to '{self.expression_id}'.",
            )

    def explain_node(self, node_id: str, audience_level: str = "standard") -> McpToolResult:
        with self._lock:
            self._record("explain_node", node_id=node_id, audience_level=audience_level)
            if self.estop:
                return McpToolResult(ok=False, code="SAFETY_BLOCKED", data={"reason": "estop_active"}, human_summary="E-STOP active.")
            found_label = ""
            desc = ""
            if node_id in self.rooms:
                found_label = str(self.rooms[node_id].get("name", node_id))
                desc = str(self.rooms[node_id].get("description") or f"Room {found_label} overview ({audience_level}).")
            else:
                for obj in self.objects:
                    if str(obj.get("node_id", "")) == node_id or str(obj.get("label", "")) == node_id:
                        found_label = str(obj.get("label", node_id))
                        desc = str(obj.get("description") or f"Explanation for {found_label} ({audience_level}).")
                        break
            if not found_label:
                return McpToolResult(
                    ok=False,
                    code="NOT_FOUND",
                    data={"node_id": node_id},
                    human_summary=f"Node '{node_id}' not found.",
                )
            self.last_explained = {"node_id": node_id, "audience_level": audience_level, "text": desc}
            return McpToolResult(
                ok=True,
                code="OK",
                data=dict(self.last_explained),
                human_summary=desc,
            )

    def stop_all(self, reason: str = "mcp_stop_all") -> McpToolResult:
        with self._lock:
            self._record("stop_all", reason=reason)
            self.active_gesture = ""
            self.speaking = False
            self.motion_active = False
            return McpToolResult(
                ok=True,
                code="OK",
                data={"stopped": True, "reason": reason},
                human_summary=f"All motion, navigation, speech, and gestures stopped ({reason}).",
            )
