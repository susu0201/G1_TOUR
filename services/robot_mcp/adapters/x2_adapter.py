"""AgiBot X2 Embodied Skill adapter supporting in-process TourConsoleBridge or HTTP endpoints."""

from __future__ import annotations

import json
import math
import os
import threading
import time
import urllib.error
import urllib.request
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

from ..policy_gate import SafetyPolicyGate
from ..schemas import McpToolResult, STANDARD_EMBODIED_TOOLS
from .base import RobotSkillAdapter
from .nav_backends import DynamicAStarNavBackend, NavigationBackend, create_navigation_backend

DEFAULT_CONSOLE_URL = "http://127.0.0.1:8090"
DEFAULT_LOCATOR_URL = "http://127.0.0.1:8095"


def _classify_failure_code(message: str, default: str = "ERROR") -> str:
    msg = str(message or "").lower()
    if any(k in msg for k in ("estop", "chassis_locked", "locomotion", "gesture", "safety", "posture", "obstacle", "alert", "rejected")):
        return "SAFETY_BLOCKED"
    if "cancel" in msg:
        return "CANCELLED"
    if "timeout" in msg or "timed out" in msg:
        return "TIMEOUT"
    if "not found" in msg or "unknown room" in msg or "unknown poi" in msg or "unavailable" in msg:
        return "NOT_FOUND"
    return default


def _http_json(
    method: str,
    url: str,
    payload: Optional[Dict[str, Any]] = None,
    timeout_s: float = 9.0,
) -> Tuple[int, Dict[str, Any]]:
    """Perform a proxy-bypassed JSON HTTP request using stdlib urllib."""
    body: Optional[bytes] = None
    headers = {"Accept": "application/json"}
    if payload is not None:
        body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        headers["Content-Type"] = "application/json"
    req = urllib.request.Request(url=url, data=body, headers=headers, method=method.upper())
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    with opener.open(req, timeout=max(0.5, float(timeout_s))) as resp:
        raw = resp.read().decode("utf-8", errors="replace")
        data = json.loads(raw) if raw.strip() else {}
        return int(resp.status), (data if isinstance(data, dict) else {"data": data})


class AgiBotX2Adapter(RobotSkillAdapter):
    """Embodied skill adapter targeting AgiBot X2 via TourConsoleBridge or HTTP APIs."""

    def __init__(
        self,
        *,
        bridge: Any = None,
        console_url: Optional[str] = None,
        locator_url: Optional[str] = None,
        locator_url_resolver: Optional[Callable[[], str]] = None,
        scene_graph_3d: Any = None,
        rag_engine: Any = None,
        policy_gate: Optional[SafetyPolicyGate] = None,
        nav_backend: Optional[NavigationBackend] = None,
        step_settle_s: float = 0.35,
        http_timeout_s: float = 9.0,
    ) -> None:
        self.bridge = bridge
        raw_console = console_url if console_url is not None else os.getenv("ROBOT_CONSOLE_URL", DEFAULT_CONSOLE_URL)
        self.console_url: str = str(raw_console or DEFAULT_CONSOLE_URL).strip().rstrip("/")
        self._explicit_locator_url: bool = locator_url is not None
        raw_locator = locator_url if locator_url is not None else os.getenv("ONBOARD_LOCATOR_URL", DEFAULT_LOCATOR_URL)
        self.locator_url: str = str(raw_locator or "").strip().rstrip("/")
        self.locator_url_resolver = locator_url_resolver
        self.scene_graph_3d = scene_graph_3d
        self.rag_engine = rag_engine
        self.policy_gate = policy_gate
        self.nav_backend: NavigationBackend = (
            nav_backend
            if nav_backend is not None
            else create_navigation_backend(
                bridge=bridge,
                console_url=self.console_url,
                http_post_fn=_http_json,
                http_timeout_s=float(http_timeout_s),
            )
        )
        self.step_settle_s: float = max(0.0, float(step_settle_s))
        self.http_timeout_s: float = max(0.5, float(http_timeout_s))

    def _sleep_cancelable(self, duration_s: float, cancel_event: Optional[threading.Event]) -> bool:
        """Sleep up to `duration_s`; return False if cancelled before completion."""
        if duration_s <= 0.0:
            return not (cancel_event is not None and cancel_event.is_set())
        if cancel_event is not None:
            return not cancel_event.wait(timeout=duration_s)
        time.sleep(duration_s)
        return True

    def _exec_command(
        self,
        command: str,
        *,
        room_id: str = "",
        poi_id: str = "",
        audience_level: str = "",
        interrupt_mode: str = "",
        enabled: Optional[bool] = None,
    ) -> Dict[str, Any]:
        if self.bridge is not None:
            return self.bridge.execute_command(
                command=command,
                room_id=room_id,
                poi_id=poi_id,
                audience_level=audience_level,
                interrupt_mode=interrupt_mode,
                enabled=enabled,
            )
        payload: Dict[str, Any] = {
            "command": command,
            "room_id": room_id,
            "poi_id": poi_id,
            "audience_level": audience_level,
            "interrupt_mode": interrupt_mode,
        }
        if enabled is not None:
            payload["enabled"] = enabled
        _, data = _http_json("POST", f"{self.console_url}/api/command", payload=payload, timeout_s=self.http_timeout_s)
        return data

    def _extract_cmd_result(self, response: Dict[str, Any]) -> Dict[str, Any]:
        if isinstance(response.get("result"), dict):
            return response["result"]
        return response

    def _resolve_scene_graph(self) -> Any:
        if self.bridge is not None and getattr(self.bridge, "scene_graph", None) is not None:
            return self.bridge.scene_graph
        if self.rag_engine is not None and getattr(self.rag_engine, "scene_graph", None) is not None:
            return self.rag_engine.scene_graph
        return None

    def _resolve_object_discovery(self) -> Any:
        if self.scene_graph_3d is not None:
            return self.scene_graph_3d
        if self.bridge is not None:
            mon = getattr(self.bridge, "slam_monitor", None)
            if mon is not None and getattr(mon, "object_discovery", None) is not None:
                return mon.object_discovery
        return None

    def get_telemetry(self) -> Dict[str, Any]:
        if self.bridge is not None:
            if hasattr(self.bridge, "get_robot_telemetry_snapshot"):
                return dict(self.bridge.get_robot_telemetry_snapshot())
            return dict(self.bridge.get_status())
        try:
            _, data = _http_json("GET", f"{self.console_url}/api/status", timeout_s=min(self.http_timeout_s, 4.0))
            return data
        except Exception as exc:
            return {"connected": False, "telemetry_unavailable": True, "error": str(exc)}

    def query_scene_graph(
        self,
        query: str,
        room_id: Optional[str] = None,
        node_kind: Optional[str] = None,
        top_k: int = 5,
    ) -> McpToolResult:
        q = str(query or "").strip()
        q_low = q.lower()
        limit = max(1, int(top_k))
        hits: List[Dict[str, Any]] = []

        # 1) Static SceneGraph rooms & POIs (in-process or via console HTTP)
        sg = self._resolve_scene_graph()
        if sg is not None:
            if node_kind in (None, "", "all", "anchor", "room", "poi"):
                for aid, alabel, aaliases, apose in (
                    ("standby_point", "大厅待机位", ["待机位", "待机点", "待机区", "起点"], getattr(sg, "standby_point", None)),
                    ("welcome_point", "迎宾位", ["迎宾点", "迎宾处"], getattr(sg, "welcome_point", None)),
                ):
                    if apose is None or room_id:
                        continue
                    ahay = " ".join([aid, alabel, *aaliases]).lower()
                    if not q_low or q_low in ahay or any(a.lower() in q_low for a in aaliases if len(a) >= 2):
                        hits.append(
                            {
                                "node_id": aid,
                                "node_kind": "anchor",
                                "room_id": "",
                                "label": alabel,
                                "aliases": aaliases,
                                "pose": {"x": float(apose.x), "y": float(apose.y), "yaw": float(apose.yaw)},
                                "score": 1.0 if q_low and (q_low in ahay) else 0.75,
                            }
                        )
            if node_kind in (None, "", "room"):
                for rid, room in getattr(sg, "rooms", {}).items():
                    if room_id and rid != room_id:
                        continue
                    rname = str(getattr(room, "name", "") or "")
                    rsummary = str(getattr(room, "summary", "") or "")
                    hay = f"{rid} {rname} {rsummary}".lower()
                    if not q_low or q_low in hay:
                        anchor = getattr(room, "entry_anchor", None)
                        hits.append(
                            {
                                "node_id": rid,
                                "node_kind": "room",
                                "room_id": rid,
                                "label": rname or rid,
                                "summary": rsummary,
                                "pose": (
                                    {"x": float(anchor.x), "y": float(anchor.y), "yaw": float(anchor.yaw)}
                                    if anchor is not None
                                    else {}
                                ),
                                "score": 1.0 if q_low and (q_low == rid.lower() or q_low in rname.lower()) else 0.7,
                            }
                        )
            if node_kind in (None, "", "device", "poi"):
                for pid, dev in getattr(sg, "devices", {}).items():
                    droom = str(getattr(dev, "room_id", "") or "")
                    if room_id and droom != room_id:
                        continue
                    dname = str(getattr(dev, "name", "") or "")
                    aliases = [str(a) for a in (getattr(dev, "aliases", ()) or ())]
                    hay = " ".join([pid, dname, droom, *aliases]).lower()
                    if not q_low or q_low in hay:
                        pose = getattr(dev, "pose", None)
                        hits.append(
                            {
                                "node_id": pid,
                                "node_kind": "device",
                                "room_id": droom,
                                "label": dname or pid,
                                "aliases": aliases,
                                "pose": (
                                    {"x": float(pose.x), "y": float(pose.y), "yaw": float(pose.yaw)}
                                    if pose is not None
                                    else {}
                                ),
                                "score": 1.0 if q_low in [pid.lower(), dname.lower(), *(a.lower() for a in aliases)] else 0.75,
                            }
                        )
        elif self.bridge is None:
            try:
                _, rooms_data = _http_json("GET", f"{self.console_url}/api/rooms", timeout_s=self.http_timeout_s)
                for room in rooms_data.get("rooms") or []:
                    rid = str(room.get("room_id", ""))
                    if room_id and rid != room_id:
                        continue
                    rname = str(room.get("name", ""))
                    if node_kind in (None, "", "room") and (not q_low or q_low in f"{rid} {rname} {room.get('summary', '')}".lower()):
                        hits.append(
                            {
                                "node_id": rid,
                                "node_kind": "room",
                                "room_id": rid,
                                "label": rname or rid,
                                "summary": str(room.get("summary", "")),
                                "pose": dict(room.get("entry_anchor") or {}),
                                "score": 0.85,
                            }
                        )
                    if node_kind in (None, "", "device", "poi"):
                        for dev in room.get("devices") or []:
                            pid = str(dev.get("poi_id", ""))
                            dname = str(dev.get("name", ""))
                            aliases = [str(a) for a in (dev.get("aliases") or [])]
                            if not q_low or q_low in " ".join([pid, dname, rid, *aliases]).lower():
                                hits.append(
                                    {
                                        "node_id": pid,
                                        "node_kind": "device",
                                        "room_id": rid,
                                        "label": dname or pid,
                                        "aliases": aliases,
                                        "pose": dict(dev.get("pose") or {}),
                                        "score": 0.85,
                                    }
                                )
            except Exception:
                pass

        # 2) Optional 3D object discovery / scene_graph_3d store
        if node_kind in (None, "", "object", "open_vocab_3d", "verified_poi", "all"):
            if self.bridge is not None and hasattr(self.bridge, "query_scene_graph"):
                try:
                    bres = self.bridge.query_scene_graph(
                        query=q,
                        room_id=str(room_id or ""),
                        node_kind=str(node_kind or "all"),
                        top_k=limit,
                    )
                    for hit in bres.get("hits") or []:
                        node = hit.get("node") if isinstance(hit.get("node"), dict) else hit
                        sp = node.get("safe_standpoint") or {}
                        hits.append(
                            {
                                "node_id": str(node.get("node_id") or ""),
                                "node_kind": str(node.get("node_kind") or "open_vocab_3d"),
                                "room_id": str(node.get("room_id") or ""),
                                "label": str(node.get("display_name") or node.get("label") or ""),
                                "aliases": list(node.get("aliases") or []),
                                "xyz": node.get("center_xyz")
                                or [
                                    float(node.get("world_x", 0.0)),
                                    float(node.get("world_y", 0.0)),
                                    float(node.get("world_z", 0.0)),
                                ],
                                "safe_standpoint": sp,
                                "pose": sp if sp else {},
                                "score": float(hit.get("score", 0.85)),
                            }
                        )
                except Exception:
                    pass
            else:
                sg3d = self._resolve_object_discovery()
                objs: List[Dict[str, Any]] = []
                used_query = False
                if sg3d is not None:
                    if hasattr(sg3d, "query"):
                        used_query = True
                        try:
                            objs = list(
                                sg3d.query(
                                    q,
                                    room_id=str(room_id or ""),
                                    node_kind=str(node_kind or "all"),
                                    top_k=limit,
                                )
                            )
                        except TypeError:
                            objs = list(sg3d.query(q, room_id=room_id, top_k=limit))
                    elif hasattr(sg3d, "list_objects"):
                        try:
                            objs = list(sg3d.list_objects(include_thumbnails=False))
                        except TypeError:
                            objs = list(sg3d.list_objects())
                    elif isinstance(sg3d, dict):
                        objs = list(sg3d.get("objects") or [])
                elif self.bridge is None:
                    try:
                        _, q_data = _http_json(
                            "POST",
                            f"{self.console_url}/api/scene_graph_3d/query",
                            payload={"query": q, "room_id": str(room_id or ""), "top_k": limit},
                            timeout_s=self.http_timeout_s,
                        )
                        used_query = True
                        for hit in q_data.get("hits") or []:
                            objs.append(hit.get("node") if isinstance(hit.get("node"), dict) else hit)
                    except Exception:
                        try:
                            _, disc_data = _http_json(
                                "GET",
                                f"{self.console_url}/api/mapping/discovered_objects",
                                timeout_s=self.http_timeout_s,
                            )
                            objs = list(disc_data.get("objects") or [])
                        except Exception:
                            pass

                for obj in objs:
                    oroom = str(obj.get("room_id", "") or "")
                    if room_id and oroom and oroom != room_id:
                        continue
                    label = str(obj.get("display_name") or obj.get("label") or obj.get("name") or "")
                    oid = str(obj.get("node_id") or obj.get("obj_id") or obj.get("id") or label)
                    color_cn = str(obj.get("color_cn") or "")
                    hay = f"{oid} {label} {color_cn} {oroom} {' '.join(str(a) for a in (obj.get('aliases') or []))}".lower()
                    if used_query or not q_low or q_low in hay:
                        sp = obj.get("safe_standpoint") or {}
                        hits.append(
                            {
                                "node_id": oid,
                                "node_kind": str(obj.get("node_kind") or "object"),
                                "room_id": oroom,
                                "label": f"{color_cn}{label}" if color_cn and color_cn not in label else label,
                                "xyz": obj.get("center_xyz")
                                or obj.get("xyz")
                                or [
                                    float(obj.get("world_x", 0.0)),
                                    float(obj.get("world_y", 0.0)),
                                    float(obj.get("world_z", 0.0)),
                                ],
                                "safe_standpoint": sp,
                                "pose": sp if sp else {},
                                "score": float(obj.get("score", 0.8)),
                            }
                        )

        # 3) Optional RAG knowledge chunks
        if self.rag_engine is not None and node_kind in (None, "", "knowledge") and q:
            try:
                rag_hits = self.rag_engine.retrieve(query=q, room_id=room_id or "", top_k=limit)
                for rh in rag_hits:
                    hits.append(
                        {
                            "node_id": str(getattr(rh, "poi_id", "") or getattr(rh, "chunk_id", "")),
                            "node_kind": "knowledge",
                            "room_id": str(getattr(rh, "room_id", "")),
                            "label": str(getattr(rh, "title", "")),
                            "text": str(getattr(rh, "text", "")),
                            "score": float(getattr(rh, "score", 0.5)),
                        }
                    )
            except Exception:
                pass

        hits.sort(key=lambda item: float(item.get("score", 0.0)), reverse=True)
        trimmed = hits[:limit]
        return McpToolResult(
            ok=True,
            code="OK",
            data={"query": q, "count": len(trimmed), "hits": trimmed},
            human_summary=f"Scene graph returned {len(trimmed)} match(es) for '{q}'.",
        )

    def observe_and_locate(
        self,
        query: str,
        prompt_en: str = "",
        camera: str = "head_rgbd",
        conf_thresh: float = 0.25,
    ) -> McpToolResult:
        q = str(query or "").strip()
        if not q:
            return McpToolResult(ok=False, code="ERROR", data={}, human_summary="query must not be empty.")

        result: Optional[Dict[str, Any]] = None
        if self.bridge is not None and not self._explicit_locator_url and hasattr(self.bridge, "locate_object"):
            result = self.bridge.locate_object(
                object_name=q,
                conf_thresh=float(conf_thresh),
                prompt_en=str(prompt_en or ""),
            )
            if isinstance(result, dict) and result.get("reason") == "onboard_locator_unavailable" and self.locator_url:
                result = None

        if result is None:
            resolved_loc = ""
            if callable(getattr(self, "locator_url_resolver", None)):
                try:
                    resolved_loc = str(self.locator_url_resolver() or "").strip().rstrip("/")
                except Exception:
                    resolved_loc = ""
            eff_locator_url = resolved_loc or self.locator_url
            if not eff_locator_url:
                return McpToolResult(
                    ok=False,
                    code="ERROR",
                    data={"reason": "locator_url_unconfigured"},
                    human_summary="Onboard locator URL is not configured.",
                )
            payload: Dict[str, Any] = {
                "object_name": q,
                "conf_thresh": float(conf_thresh),
                "camera": camera,
            }
            if prompt_en:
                payload["prompt_en"] = prompt_en
            try:
                _, result = _http_json("POST", f"{eff_locator_url}/locate", payload=payload, timeout_s=self.http_timeout_s)
            except urllib.error.URLError as exc:
                return McpToolResult(
                    ok=False,
                    code="ERROR",
                    data={"reason": "onboard_locator_unreachable", "error": str(exc)},
                    human_summary=f"Onboard locator unreachable: {exc}",
                )
            except Exception as exc:
                return McpToolResult(
                    ok=False,
                    code="ERROR",
                    data={"reason": "locator_error", "error": str(exc)},
                    human_summary=f"Onboard locator error: {exc}",
                )

        found = bool(result.get("found", False)) if isinstance(result, dict) else False
        if found:
            return McpToolResult(
                ok=True,
                code="OK",
                data=dict(result),
                human_summary=str(result.get("summary_cn") or f"Located '{q}'."),
            )
        reason = str((result or {}).get("reason") or "")
        code = "ERROR" if reason == "onboard_locator_unavailable" else "NOT_FOUND"
        return McpToolResult(
            ok=False,
            code=code,
            data=dict(result or {"found": False, "query": q}),
            human_summary=str((result or {}).get("summary_cn") or f"Object '{q}' not found in current view."),
        )

    def _check_step_safety(self) -> Optional[McpToolResult]:
        telem = self.get_telemetry()
        if self.policy_gate is not None:
            allowed, code, reason = self.policy_gate.check(STANDARD_EMBODIED_TOOLS["motion.turn_body"], telem)
            if not allowed:
                if reason == "estop_active":
                    self.policy_gate.on_estop()
                return McpToolResult(
                    ok=False,
                    code=code,
                    data={"reason": reason},
                    human_summary=f"Active visual search halted by safety gate: {reason}.",
                )
            return None

        if bool(telem.get("estop")) or bool(telem.get("estop_active")):
            return McpToolResult(ok=False, code="SAFETY_BLOCKED", data={"reason": "estop_active"}, human_summary="E-STOP active.")
        if telem.get("enable_locomotion") is False or telem.get("locomotion_enabled") is False:
            return McpToolResult(ok=False, code="SAFETY_BLOCKED", data={"reason": "chassis_locked"}, human_summary="Chassis locked.")
        if int(telem.get("alert_count") or 0) > 0:
            return McpToolResult(ok=False, code="SAFETY_BLOCKED", data={"reason": "hardware_alerts_active"}, human_summary="Hardware alerts active.")
        return None

    def active_visual_search(
        self,
        query: str,
        prompt_en: str = "",
        max_sweep_deg: float = 360.0,
        step_deg: float = 45.0,
        cancel_event: Optional[threading.Event] = None,
    ) -> McpToolResult:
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
                self._exec_command("stop_motion")
                return McpToolResult(
                    ok=False,
                    code="CANCELLED",
                    data={"found": False, "query": query, "swept_deg": round(swept, 2), "steps": steps},
                    human_summary="Active visual search cancelled.",
                )

            safety_block = self._check_step_safety()
            if safety_block is not None:
                return safety_block

            remaining = budget - swept
            delta = math.copysign(min(abs(step), remaining), step)
            turn_res = self.turn_body(delta, cancel_event=cancel_event)
            if not turn_res.ok:
                return turn_res

            swept += abs(delta)
            steps += 1

            if not self._sleep_cancelable(self.step_settle_s, cancel_event):
                self._exec_command("stop_motion")
                return McpToolResult(
                    ok=False,
                    code="CANCELLED",
                    data={"found": False, "query": query, "swept_deg": round(swept, 2), "steps": steps},
                    human_summary="Active visual search cancelled during settle.",
                )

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
        if cancel_event is not None and cancel_event.is_set():
            return McpToolResult(ok=False, code="CANCELLED", data={}, human_summary="Approach cancelled.")

        if query:
            args = {
                "object_name": str(query),
                "prompt_en": str(prompt_en or ""),
                "stop_distance_m": float(stop_distance_m),
            }
            if self.bridge is not None and hasattr(self.bridge, "_dispatch_single_tool"):
                res = self.bridge._dispatch_single_tool("approach_object", args)
            else:
                resp = self._exec_command("approach_object", poi_id=json.dumps(args, ensure_ascii=False))
                res = self._extract_cmd_result(resp)
            ok = bool(res.get("success", False))
            msg = str(res.get("message") or "")
            return McpToolResult(
                ok=ok,
                code="OK" if ok else _classify_failure_code(msg),
                data=dict(res),
                human_summary=msg or ("Approach completed." if ok else "Approach failed."),
            )

        if target_xyz is not None and len(target_xyz) >= 2:
            tx, ty = float(target_xyz[0]), float(target_xyz[1])
            dist = math.hypot(tx, ty)
            bearing_deg = math.degrees(math.atan2(ty, tx)) if dist > 1e-6 else 0.0
            if abs(bearing_deg) > 3.0:
                turn_res = self.turn_body(bearing_deg, cancel_event=cancel_event)
                if not turn_res.ok:
                    return turn_res
            travel = max(0.0, dist - max(0.3, float(stop_distance_m)))
            if travel > 0.05:
                return self.move_relative(dx_m=travel, dy_m=0.0, cancel_event=cancel_event)
            return McpToolResult(
                ok=True,
                code="OK",
                data={"target_xyz": list(target_xyz), "stop_distance_m": float(stop_distance_m), "traveled_m": 0.0},
                human_summary="Already within target standoff distance.",
            )

        return McpToolResult(
            ok=False,
            code="ERROR",
            data={},
            human_summary="Either query or target_xyz must be provided.",
        )

    def move_relative(
        self,
        dx_m: float,
        dy_m: float = 0.0,
        cancel_event: Optional[threading.Event] = None,
    ) -> McpToolResult:
        if cancel_event is not None and cancel_event.is_set():
            return McpToolResult(ok=False, code="CANCELLED", data={}, human_summary="move_relative cancelled.")
        payload = json.dumps({"dx_m": float(dx_m), "dy_m": float(dy_m)})
        resp = self._exec_command("move_relative", poi_id=payload)
        res = self._extract_cmd_result(resp)
        ok = bool(res.get("success", False))
        msg = str(res.get("message") or "")
        if ok:
            return McpToolResult(
                ok=True,
                code="OK",
                data={**res, "dispatched_async": True},
                human_summary=(
                    f"{msg or f'Moved relative ({dx_m:.2f}, {dy_m:.2f})'} "
                    "(async dispatched; reply briefly to user and finish without polling telemetry.get_state)."
                ),
            )
        return McpToolResult(
            ok=False,
            code=_classify_failure_code(msg),
            data=dict(res),
            human_summary=msg or "move_relative failed.",
        )

    def turn_body(
        self,
        angle_deg: float,
        cancel_event: Optional[threading.Event] = None,
    ) -> McpToolResult:
        if cancel_event is not None and cancel_event.is_set():
            return McpToolResult(ok=False, code="CANCELLED", data={}, human_summary="turn_body cancelled.")
        payload = json.dumps({"angle_deg": float(angle_deg)})
        resp = self._exec_command("turn_body", poi_id=payload)
        res = self._extract_cmd_result(resp)
        ok = bool(res.get("success", False))
        msg = str(res.get("message") or "")
        if ok:
            return McpToolResult(
                ok=True,
                code="OK",
                data={**res, "dispatched_async": True},
                human_summary=(
                    f"{msg or f'Turned body {angle_deg:.1f}°'} "
                    "(async dispatched; reply briefly to user and finish without polling telemetry.get_state)."
                ),
            )
        return McpToolResult(
            ok=False,
            code=_classify_failure_code(msg),
            data=dict(res),
            human_summary=msg or "turn_body failed.",
        )

    def navigate_to_node(
        self,
        node_id: Optional[str] = None,
        room_id: Optional[str] = None,
        pose: Optional[Dict[str, Any]] = None,
        allow_detour: bool = True,
        cancel_event: Optional[threading.Event] = None,
    ) -> McpToolResult:
        if cancel_event is not None and cancel_event.is_set():
            return McpToolResult(ok=False, code="CANCELLED", data={}, human_summary="Navigation cancelled.")

        if pose is not None:
            px = float(pose.get("x", 0.0))
            py = float(pose.get("y", 0.0))
            pyaw = float(pose.get("yaw", 0.0))
            label = str(node_id or room_id or "")
            resp = self.nav_backend.navigate_to_pose(
                x=px,
                y=py,
                yaw=pyaw,
                label=label,
                allow_detour=allow_detour,
                cancel_event=cancel_event,
            )
            res = self._extract_cmd_result(resp)
            ok = bool(res.get("success", res.get("ok", False)))
            msg = str(res.get("message") or "")
            return McpToolResult(
                ok=ok,
                code="OK" if ok else _classify_failure_code(msg),
                data=dict(resp),
                human_summary=msg or ("Navigation to pose dispatched." if ok else "Navigation failed."),
            )

        target_room = str(room_id or "").strip()
        target_node = str(node_id or "").strip()
        if target_node.lower() in ("standby", "standby_point", "大厅待机位", "待机位", "待机点") or target_room.lower() == "standby":
            resp = self._exec_command("return_standby")
            res = self._extract_cmd_result(resp)
            ok = bool(res.get("success", False))
            msg = str(res.get("message") or "")
            return McpToolResult(
                ok=ok,
                code="OK" if ok else _classify_failure_code(msg),
                data=dict(res),
                human_summary=msg or ("Returning to standby point." if ok else "Return to standby failed."),
            )
        sg = self._resolve_scene_graph()
        if target_node.lower() in ("welcome", "welcome_point", "迎宾位", "迎宾点") and sg is not None and getattr(sg, "welcome_point", None) is not None:
            wp = sg.welcome_point
            return self.navigate_to_node(
                node_id="welcome_point",
                pose={"x": float(wp.x), "y": float(wp.y), "yaw": float(wp.yaw)},
                allow_detour=allow_detour,
                cancel_event=cancel_event,
            )
        if not target_room and target_node and sg is not None:
            if target_node in getattr(sg, "rooms", {}):
                target_room = target_node
                target_node = ""
            elif target_node in getattr(sg, "devices", {}):
                target_room = str(getattr(sg.devices[target_node], "room_id", "") or "")
            else:
                # Fuzzy-resolve Chinese room/POI names so natural LLM calls like node_id="机器狗" or "空间智能实验室" work
                tn_low = target_node.lower()
                matched_room = next(
                    (
                        rid
                        for rid, r in getattr(sg, "rooms", {}).items()
                        if rid.lower() == tn_low or (getattr(r, "name", "") and (getattr(r, "name", "").lower() in tn_low or tn_low in getattr(r, "name", "").lower()))
                    ),
                    "",
                )
                if matched_room:
                    target_room = matched_room
                    target_node = ""
                elif hasattr(sg, "fuzzy_match_devices"):
                    fhits = sg.fuzzy_match_devices(target_node, top_k=1)
                    if fhits and float(fhits[0].get("score", 0.0)) >= 0.35:
                        target_node = str(fhits[0]["poi_id"])
                        target_room = str(fhits[0].get("room_id") or "")
        if target_room and sg is not None and target_room not in getattr(sg, "rooms", {}):
            tr_low = target_room.lower()
            for rid, r in getattr(sg, "rooms", {}).items():
                rname = str(getattr(r, "name", "") or "").lower()
                if rid.lower() == tr_low or (rname and (rname in tr_low or tr_low in rname)):
                    target_room = rid
                    break

        if not target_room and not target_node:
            return McpToolResult(
                ok=False,
                code="ERROR",
                data={},
                human_summary="One of node_id, room_id, or pose must be provided.",
            )

        # Resolve open_vocab_3d node when not in static room/device graph
        is_static_target = bool(
            sg is not None
            and (
                (target_room and target_room in getattr(sg, "rooms", {}))
                or (target_node and target_node in getattr(sg, "devices", {}))
            )
        )
        if target_node and not target_room and not is_static_target:
            if self.bridge is not None and hasattr(self.bridge, "navigate_scene_graph_node"):
                nres = self.bridge.navigate_scene_graph_node(target_node, allow_detour=allow_detour)
                ok = bool(nres.get("success", False))
                msg = str(nres.get("message") or "")
                return McpToolResult(
                    ok=ok,
                    code="OK" if ok else _classify_failure_code(msg),
                    data=dict(nres),
                    human_summary=msg or (f"Navigating to 3D node {target_node}." if ok else "3D node navigation failed."),
                )
            sg3d = self._resolve_object_discovery()
            node_obj = getattr(sg3d, "nodes", {}).get(target_node) if sg3d is not None and hasattr(sg3d, "nodes") else None
            if node_obj is not None:
                sp = dict(getattr(node_obj, "safe_standpoint", {}) or {})
                cxyz = list(getattr(node_obj, "center_xyz", [0.0, 0.0, 0.0]))
                target_pose = {
                    "x": float(sp.get("x", cxyz[0])),
                    "y": float(sp.get("y", cxyz[1])),
                    "yaw": float(sp.get("yaw", 0.0)),
                }
                return self.navigate_to_node(node_id=target_node, pose=target_pose, allow_detour=allow_detour, cancel_event=cancel_event)
            if self.bridge is None:
                try:
                    _, nres = _http_json(
                        "POST",
                        f"{self.console_url}/api/scene_graph_3d/nodes/{target_node}/navigate",
                        payload={"allow_detour": allow_detour},
                        timeout_s=self.http_timeout_s,
                    )
                    res = self._extract_cmd_result(nres)
                    ok = bool(res.get("success", False))
                    msg = str(res.get("message") or "")
                    return McpToolResult(
                        ok=ok,
                        code="OK" if ok else _classify_failure_code(msg),
                        data=dict(nres),
                        human_summary=msg or (f"Navigating to 3D node {target_node}." if ok else "3D node navigation failed."),
                    )
                except Exception:
                    pass

        resp = self._exec_command("navigate_to_room", room_id=target_room, poi_id=target_node)
        res = self._extract_cmd_result(resp)
        ok = bool(res.get("success", False))
        msg = str(res.get("message") or "")
        return McpToolResult(
            ok=ok,
            code="OK" if ok else _classify_failure_code(msg),
            data={**res, "dispatched_async": bool(ok)},
            human_summary=(
                f"{msg or f'Navigating to room={target_room} node={target_node}.'} "
                "(async dispatched; robot is moving now — reply concisely to user and finish WITHOUT polling telemetry.get_state)."
                if ok
                else (msg or "Navigation failed.")
            ),
        )

    def explore_room_for_object(
        self,
        room_id: str,
        query: str,
        prompt_en: str = "",
        cancel_event: Optional[threading.Event] = None,
    ) -> McpToolResult:
        state = self.get_telemetry()
        cur_room = str(state.get("current_room_id") or "").strip()
        target_room = str(room_id or "").strip()
        if not target_room or cur_room == target_room:
            search_res = self.active_visual_search(query=query, prompt_en=prompt_en, cancel_event=cancel_event)
            return McpToolResult(
                ok=search_res.ok,
                code=search_res.code,
                data={**search_res.data, "room_id": target_room or cur_room},
                human_summary=search_res.human_summary,
            )
        nav_res = self.navigate_to_node(room_id=target_room, cancel_event=cancel_event)
        if not nav_res.ok:
            return nav_res
        return McpToolResult(
            ok=True,
            code="OK",
            data={**nav_res.data, "room_id": target_room, "pending_visual_search": query},
            human_summary=(
                f"已开始前往 {target_room} 区域（异步导航中，到达后可继续搜寻 {query}；"
                "请先简短告知访客正在前往，不要轮询 telemetry.get_state 或立刻原地旋转打断导航）。"
            ),
        )

    def play_gesture(self, gesture_id: str, speech_bound: bool = False) -> McpToolResult:
        resp = self._exec_command("play_gesture", poi_id=str(gesture_id))
        res = self._extract_cmd_result(resp)
        ok = bool(res.get("success", False))
        msg = str(res.get("message") or "")
        return McpToolResult(
            ok=ok,
            code="OK" if ok else _classify_failure_code(msg),
            data={**res, "gesture_id": gesture_id, "speech_bound": bool(speech_bound)},
            human_summary=msg or (f"Gesture '{gesture_id}' triggered." if ok else "Gesture rejected."),
        )

    def stop_gesture(self, reason: str = "") -> McpToolResult:
        if self.bridge is not None and getattr(self.bridge, "hal", None) is not None and getattr(self.bridge, "_ros", None) is None:
            hal = self.bridge.hal
            if hasattr(hal, "stop_gesture"):
                ok = bool(hal.stop_gesture(reason=reason or "mcp_stop_gesture"))
                return McpToolResult(
                    ok=ok,
                    code="OK" if ok else "ERROR",
                    data={"stopped": ok, "reason": reason},
                    human_summary="Gesture stopped." if ok else "Failed to stop gesture.",
                )
        resp = self._exec_command("stop_gesture", poi_id=reason)
        res = self._extract_cmd_result(resp)
        ok = bool(res.get("success", False))
        msg = str(res.get("message") or "")
        return McpToolResult(
            ok=ok,
            code="OK" if ok else _classify_failure_code(msg),
            data=dict(res),
            human_summary=msg or ("Gesture stopped." if ok else "stop_gesture failed."),
        )

    def set_expression(self, expression_id: str) -> McpToolResult:
        resp = self._exec_command("set_expression", poi_id=str(expression_id))
        res = self._extract_cmd_result(resp)
        ok = bool(res.get("success", False))
        msg = str(res.get("message") or "")
        return McpToolResult(
            ok=ok,
            code="OK" if ok else _classify_failure_code(msg),
            data={**res, "expression_id": expression_id},
            human_summary=msg or (f"Expression '{expression_id}' set." if ok else "Expression rejected."),
        )

    def explain_node(self, node_id: str, audience_level: str = "standard") -> McpToolResult:
        resp = self._exec_command("explain_device", poi_id=str(node_id), audience_level=str(audience_level))
        res = self._extract_cmd_result(resp)
        ok = bool(res.get("success", False))
        msg = str(res.get("message") or "")
        data: Dict[str, Any] = dict(res)
        if self.rag_engine is not None and hasattr(self.rag_engine, "build_grounded_answer"):
            try:
                ans = self.rag_engine.build_grounded_answer(
                    query=node_id,
                    poi_id=node_id,
                    audience_level=audience_level,
                )
                data["grounded_answer"] = ans
            except Exception:
                pass
        return McpToolResult(
            ok=ok,
            code="OK" if ok else _classify_failure_code(msg),
            data=data,
            human_summary=msg or (f"Explaining '{node_id}' ({audience_level})." if ok else "explain_node failed."),
        )

    def stop_all(self, reason: str = "mcp_stop_all") -> McpToolResult:
        actions: Dict[str, Any] = {}

        # 1) cancel_nav
        try:
            if self.bridge is not None and hasattr(self.bridge, "cancel_navigation"):
                actions["cancel_nav"] = self._extract_cmd_result(self.bridge.cancel_navigation())
            elif self.bridge is None:
                _, nav_resp = _http_json("POST", f"{self.console_url}/api/nav/cancel", payload={}, timeout_s=self.http_timeout_s)
                actions["cancel_nav"] = self._extract_cmd_result(nav_resp)
            else:
                actions["cancel_nav"] = self._extract_cmd_result(self._exec_command("cancel_nav"))
        except Exception as exc:
            actions["cancel_nav"] = {"success": False, "error": str(exc)}

        # 2) stop_motion
        try:
            actions["stop_motion"] = self._extract_cmd_result(self._exec_command("stop_motion", poi_id=reason))
        except Exception as exc:
            actions["stop_motion"] = {"success": False, "error": str(exc)}

        # 3) stop_speaking
        try:
            actions["stop_speaking"] = self._extract_cmd_result(self._exec_command("stop_speaking"))
        except Exception as exc:
            actions["stop_speaking"] = {"success": False, "error": str(exc)}

        # 4) stop_gesture
        try:
            gest_res = self.stop_gesture(reason=reason)
            actions["stop_gesture"] = {"success": gest_res.ok, "code": gest_res.code, "data": gest_res.data}
        except Exception as exc:
            actions["stop_gesture"] = {"success": False, "error": str(exc)}

        any_ok = any(bool(v.get("success", False)) for v in actions.values() if isinstance(v, dict))
        return McpToolResult(
            ok=any_ok,
            code="OK" if any_ok else "ERROR",
            data={"reason": reason, "actions": actions},
            human_summary=f"Executed stop_all ({reason}).",
        )
