"""Fast-loop deterministic tour guide state machine."""

from __future__ import annotations

from dataclasses import dataclass, field
import json
import math
from concurrent.futures import Future
from pathlib import Path
import threading
import time
from typing import Any, Callable, Dict, List, Optional, Sequence

from agibot_x2_hal.base_hal import AgiBotX2HAL, NavStatus, Pose2D, SpeechRequest

from .brain_link_monitor import BrainLinkMonitor, BrainLinkState
from .interrupt_gate import InterruptCandidate, InterruptDecision, InterruptGate
from .scene_graph import DEFAULT_PROJECT_ROOT, DevicePOI, FloorSceneGraph

DEFAULT_KB_CHUNKS_PATH = DEFAULT_PROJECT_ROOT / "data" / "knowledge_base" / "parsed" / "chunks.jsonl"
_KB_CACHE_LOCK = threading.Lock()
_KB_CACHE: Dict[str, Any] = {"path": "", "mtime": -1.0, "chunks": []}


def _load_kb_chunks(chunks_path: Path = DEFAULT_KB_CHUNKS_PATH) -> List[Dict[str, Any]]:
    if not chunks_path.exists():
        return []
    key = str(chunks_path.resolve())
    mtime = chunks_path.stat().st_mtime
    with _KB_CACHE_LOCK:
        if _KB_CACHE["path"] == key and mtime == _KB_CACHE["mtime"]:
            return list(_KB_CACHE["chunks"])
    rows: List[Dict[str, Any]] = []
    with chunks_path.open("r", encoding="utf-8") as f:
        for line in f:
            raw = line.strip()
            if raw:
                rows.append(json.loads(raw))
    with _KB_CACHE_LOCK:
        _KB_CACHE["path"] = key
        _KB_CACHE["mtime"] = mtime
        _KB_CACHE["chunks"] = rows
    return list(rows)


def _lookup_device_script(
    poi_id: str,
    room_id: str,
    audience_level: str,
    room_name: str,
    dev_name: str,
    room_summary: str,
    chunks_path: Path = DEFAULT_KB_CHUNKS_PATH,
) -> str:
    """Resolve full grounded device narration from parsed KB chunks with audience-level fallback."""
    chunks = _load_kb_chunks(chunks_path)
    poi_matches = [c for c in chunks if str(c.get("poi_id", "")) == poi_id]
    room_matches = [c for c in chunks if str(c.get("room_id", "")) == room_id]
    chosen: Optional[Dict[str, Any]] = None
    for pool in (poi_matches, room_matches):
        if not pool:
            continue
        for lvl in (audience_level, "standard", "brief", "expert"):
            chosen = next((c for c in pool if str(c.get("audience_level", "")) == lvl), None)
            if chosen is not None:
                break
        if chosen is not None:
            break

    if chosen is not None:
        raw_text = str(chosen.get("text", "")).strip()
        lines = [ln.strip() for ln in raw_text.splitlines() if ln.strip()]
        title = str(chosen.get("title", "")).strip()
        if len(lines) > 1 and (lines[0] == title or lines[0].startswith("#")):
            body = " ".join(lines[1:])
        else:
            body = " ".join(lines)
        intro = f"咱们来到 {room_id} {room_name}啦，给大家介绍一下{dev_name}。"
        if dev_name and dev_name not in body:
            return f"{intro}{body}".strip()
        if room_id and room_id not in body:
            return f"这边是 {room_id} {room_name}。{body}".strip()
        return body.strip()

    if room_summary:
        return f"咱们到了 {room_id} {room_name}的 {dev_name} 这边。{room_summary}".strip()
    return f"咱们到了 {room_id} {room_name}，眼前这台就是 {dev_name}。"


@dataclass
class TourContext:
    state: str = "IDLE"  # IDLE|WELCOMING|NAVIGATING|WAITING_DOOR|YIELDING_CROWD|ALIGNING|EXPLAINING|QA|PAUSED|RETURNING|ESTOP
    current_room_id: str = ""
    current_poi_id: str = ""
    target_room_id: str = ""
    target_poi_id: str = ""
    target_pose_label: str = ""
    audience_level: str = "standard"  # brief | standard | expert
    paused: bool = False
    muted: bool = False
    active_backend: str = "local_omni"
    offline_forced: bool = False
    route_queue: List[str] = field(default_factory=list)
    active_route_id: str = ""
    active_route_name: str = ""
    tour_stops: List[Dict[str, Any]] = field(default_factory=list)
    tour_stop_index: int = -1
    tour_return_to_standby: bool = True
    tour_auto_advance: bool = False
    waypoint_queue: List[Dict[str, Any]] = field(default_factory=list)
    waypoint_total: int = 0
    waypoint_completed: int = 0
    detail_message: str = "待命中，等待迎宾或指令"
    door_prompt_sent: bool = False
    crowd_prompt_sent: bool = False
    can_resume_nav: bool = False
    suspended_nav_label: str = ""


def _parse_move_relative_args(args: Dict[str, Any]) -> tuple[float, float]:
    """Parse dx_m/dy_m with resilient LLM parameter aliases (distance, distance_m, dx, steps)."""
    dx = 0.0
    for k in ("dx_m", "dx", "distance_m", "distance", "forward_m"):
        if args.get(k) is not None:
            try:
                dx = float(args[k])
                break
            except (TypeError, ValueError):
                pass
    else:
        if args.get("steps") is not None:
            try:
                dx = float(args["steps"]) * 0.35
            except (TypeError, ValueError):
                dx = 0.0
    dy = 0.0
    for k in ("dy_m", "dy", "lateral_m"):
        if args.get(k) is not None:
            try:
                dy = float(args[k])
                break
            except (TypeError, ValueError):
                pass
    return dx, dy


class TourGuideStateMachine:
    """Fast-loop deterministic state machine orchestrator for 1801-1814 guided lab tours."""

    def __init__(
        self,
        hal: AgiBotX2HAL,
        scene_graph: FloorSceneGraph,
        interrupt_gate: Optional[InterruptGate] = None,
        link_monitor: Optional[BrainLinkMonitor] = None,
        locate_object_fn: Optional[Callable[..., Dict[str, Any]]] = None,
        device_path_fn: Optional[Callable[[DevicePOI], list]] = None,
        pose_path_fn: Optional[Callable[[Pose2D, str], list]] = None,
        replan_fn: Optional[Callable[[Pose2D, Pose2D, Dict[str, Any]], list]] = None,
    ) -> None:
        self.hal = hal
        self.scene_graph = scene_graph
        self.interrupt_gate = interrupt_gate or InterruptGate()
        self.link_monitor = link_monitor or BrainLinkMonitor()
        self.locate_object_fn = locate_object_fn
        self.device_path_fn = device_path_fn
        self.pose_path_fn = pose_path_fn
        self.replan_fn = replan_fn
        self._alignment = None
        self._nav_arrived = False
        self.ctx = TourContext()
        self._ctx_lock = threading.RLock()
        self._target_room_intro_only: bool = False
        self._explain_elapsed_s: float = 0.0
        self._explain_min_dwell_s: float = 1.5
        self._explain_mock_done_s: float = 4.0
        self._kb_chunks_path: Path = DEFAULT_KB_CHUNKS_PATH
        self._seq_lock = threading.Lock()
        self._seq_epoch: int = 0
        self._seq_cancel = threading.Event()
        self._seq_thread: Optional[threading.Thread] = None
        self._seq_status: Dict[str, Any] = {
            "running": False,
            "total": 0,
            "completed": 0,
            "results": [],
            "reason": "",
        }
        self._active_nav_goal: Optional[Dict[str, Any]] = None
        self._suspended_nav: Optional[Dict[str, Any]] = None
        self._last_crowd_prompt_mono: float = -1e9
        self._crowd_prompt_cooldown_s: float = 18.0

    def _current_hal_pose(self) -> Pose2D:
        """Read current robot Pose2D across MockX2HAL, AimDKX2HAL, or custom test doubles."""
        fn = getattr(self.hal, "get_pose", None)
        if callable(fn):
            p = fn()
            if isinstance(p, Pose2D):
                return p
            if isinstance(p, dict):
                return Pose2D(float(p.get("x", 0.0)), float(p.get("y", 0.0)), float(p.get("yaw", 0.0)))
        if hasattr(self.hal, "get_telemetry"):
            telem = self.hal.get_telemetry() or {}
            pd = telem.get("pose") if isinstance(telem, dict) else None
            if isinstance(pd, dict):
                return Pose2D(float(pd.get("x", 0.0)), float(pd.get("y", 0.0)), float(pd.get("yaw", 0.0)))
        p_attr = getattr(self.hal, "_pose", None)
        if isinstance(p_attr, Pose2D):
            return p_attr
        return Pose2D(0.0, 0.0, 0.0)

    def _call_locate(self, object_name: str, prompt_en: str = "") -> Dict[str, Any]:
        assert self.locate_object_fn is not None
        if prompt_en:
            try:
                return self.locate_object_fn(object_name, prompt_en=prompt_en)
            except TypeError:
                pass
        return self.locate_object_fn(object_name)

    def tick(self, dt_s: float = 0.2) -> TourContext:
        self._dt_s = dt_s
        telemetry = self.hal.get_telemetry()
        if telemetry.get("estop_active"):
            self.cancel_action_sequence("estop_active")
            self.ctx.state = "ESTOP"
            self.ctx.detail_message = "急停激活中，运动与语音已锁定"
            return self.ctx
        if self.ctx.paused:
            self.ctx.state = "PAUSED"
            self.ctx.detail_message = "导览已暂停，等待继续指令"
            return self.ctx
        self._step_internal()
        return self.ctx

    def _step_internal(self) -> None:
        # Sync link state into effective backend
        if self.ctx.offline_forced or self.link_monitor.state == BrainLinkState.OFFLINE_FALLBACK:
            self.ctx.active_backend = "offline_fallback"

        if self.ctx.state in {"NAVIGATING", "WAITING_DOOR", "YIELDING_CROWD", "RETURNING"}:
            nav: NavStatus = self.hal.step_navigation(getattr(self, "_dt_s", 0.2))
            if nav.door_blocked:
                self.ctx.state = "WAITING_DOOR"
                self.ctx.detail_message = "门处于关闭状态，语音礼貌请求开门中"
                if not self.ctx.door_prompt_sent:
                    self.hal.speak(
                        SpeechRequest(
                            text="前方房间门暂时关闭，麻烦各位老师或同学帮忙开一下门，谢谢。",
                            gesture_id="nod",
                            expression_id="confuse",
                            offline_audio_id="door_request_open",
                        )
                    )
                    self.ctx.door_prompt_sent = True
                return
            self.ctx.door_prompt_sent = False

            if nav.crowd_blocked:
                self.ctx.state = "YIELDING_CROWD"
                self.ctx.detail_message = "通道受阻，正在绕行或请求让行"
                now_mono = time.monotonic()
                cooldown_ok = (now_mono - float(getattr(self, "_last_crowd_prompt_mono", -1e9))) >= float(
                    getattr(self, "_crowd_prompt_cooldown_s", 18.0)
                )
                if not self.ctx.crowd_prompt_sent and cooldown_ok:
                    self.hal.speak(
                        SpeechRequest(
                            text="不好意思，麻烦借过一下。",
                            gesture_id="",
                            expression_id="warm_smile",
                            offline_audio_id="crowd_request_yield",
                        )
                    )
                    self.ctx.crowd_prompt_sent = True
                    self._last_crowd_prompt_mono = now_mono
                return
            self.ctx.crowd_prompt_sent = False

            if nav.state in ('FAILED', 'IDLE'):
                self._nav_arrived = False
                if self._active_nav_goal is not None:
                    snap = dict(self._active_nav_goal)
                    snap["reason"] = str(nav.reason or "interrupted")
                    if self.ctx.waypoint_queue:
                        snap["kind"] = "waypoints"
                        snap["remaining_waypoints"] = list(self.ctx.waypoint_queue)
                    self._suspended_nav = snap
                    self.ctx.can_resume_nav = True
                    self.ctx.suspended_nav_label = str(snap.get("label") or "")
                self._active_nav_goal = None
                self.ctx.state = "IDLE"
                self.ctx.target_room_id = ""
                self.ctx.target_poi_id = ""
                self.ctx.target_pose_label = ""
                self.ctx.waypoint_queue.clear()
                if nav.reason == "stuck_need_takeover":
                    self.ctx.detail_message = "连续避障脱困失败，请人工协助接管或移开障碍后点击「恢复导航」"
                    self.hal.speak(
                        SpeechRequest(
                            text="前方通道受阻暂时过不去，麻烦人工协助接管或让开路径。",
                            gesture_id="",
                            expression_id="confuse",
                        )
                    )
                else:
                    self.ctx.detail_message = f"导航未完成（{nav.reason or 'failed'}），可说「恢复导航」继续前往"
                return

            if nav.state == "ARRIVED":
                self._nav_arrived = True
                if self.ctx.state == "RETURNING":
                    self._active_nav_goal = None
                    self._suspended_nav = None
                    self.ctx.can_resume_nav = False
                    self.ctx.suspended_nav_label = ""
                    self.ctx.state = "IDLE"
                    self.ctx.current_room_id = "standby"
                    self.ctx.current_poi_id = ""
                    self.ctx.target_room_id = ""
                    self.ctx.target_poi_id = ""
                    self.ctx.target_pose_label = ""
                    self.ctx.waypoint_queue.clear()
                    self.ctx.detail_message = "已返回大厅待机位"
                    return
                if self.ctx.waypoint_queue:
                    self.ctx.waypoint_completed += 1
                    next_wp = self.ctx.waypoint_queue.pop(0)
                    self._dispatch_waypoint(next_wp)
                    return
                if self.ctx.waypoint_total > 0:
                    self.ctx.waypoint_completed = self.ctx.waypoint_total
                self._active_nav_goal = None
                self._suspended_nav = None
                self.ctx.can_resume_nav = False
                self.ctx.suspended_nav_label = ""
                if not self.ctx.target_room_id:
                    label = self.ctx.target_pose_label or "地图目标点"
                    self.ctx.state = "IDLE"
                    self.ctx.target_pose_label = ""
                    self.ctx.waypoint_total = 0
                    self.ctx.waypoint_completed = 0
                    self.ctx.detail_message = f"已到达{label}"
                    return
                self._on_arrived_at_room()
        elif self.ctx.state == 'ALIGNING':
            self._poll_alignment()
        elif self.ctx.state == "EXPLAINING":
            dt = float(getattr(self, "_dt_s", 0.2))
            self._explain_elapsed_s += max(0.0, dt)
            if self.ctx.tour_auto_advance and 0 <= self.ctx.tour_stop_index < len(self.ctx.tour_stops):
                telem = self.hal.get_telemetry()
                speaking = bool(telem.get("speaking", False))
                backend = self.hal.get_capabilities().backend_name
                mock_finished = (backend != "aimdk_x2_hal") and (self._explain_elapsed_s >= self._explain_mock_done_s)
                real_finished = (not speaking) and (self._explain_elapsed_s >= self._explain_min_dwell_s)
                failsafe_finished = self._explain_elapsed_s >= 60.0
                if real_finished or mock_finished or failsafe_finished:
                    if mock_finished and speaking:
                        self.hal.stop_speaking()
                    elif hasattr(self.hal, "stop_gesture"):
                        self.hal.stop_gesture("explain_finished")
                    self.advance_tour_stop(mark_status="done")
        elif self.ctx.state == "IDLE" and bool(getattr(self.hal, "_teleop_active", False)):
            self.hal.step_navigation(getattr(self, "_dt_s", 0.2))

    def _on_arrived_at_room(self) -> None:
        rid = self.ctx.target_room_id
        self.ctx.current_room_id = rid
        self._explain_elapsed_s = 0.0
        dev: Optional[DevicePOI] = None
        if self.ctx.target_poi_id and self.ctx.target_poi_id in self.scene_graph.devices:
            dev = self.scene_graph.devices[self.ctx.target_poi_id]
        elif not self._target_room_intro_only:
            dev = self.scene_graph.get_primary_device(rid)

        if dev is not None:
            self.ctx.current_poi_id = dev.poi_id
            if dev.movable and (dev.footprint_bounds or dev.visual_align.get('enabled')):
                self._begin_alignment(dev)
                return
            self._speak_device_explanation(dev)
        else:
            self.ctx.current_poi_id = ""
            room = self.scene_graph.get_room(rid)
            room_name = room.name if room else rid
            self.ctx.state = "EXPLAINING"
            self.hal.speak(
                SpeechRequest(
                    text=f"各位老师和嘉宾，我们已经到达 {rid} {room_name}。{room.summary if room else ''}",
                    gesture_id="present_right_open",
                    expression_id="smile_welcome",
                )
            )
            self.ctx.detail_message = f"正在讲解房间 {rid}"

    def _begin_alignment(self, dev: DevicePOI) -> None:
        self.ctx.state = 'ALIGNING'
        self.ctx.detail_message = f'正在确认{dev.name}的位置'
        self._alignment = {'dev': dev, 'deadline': time.monotonic() + 30., 'attempts': 0,
                           'future': None, 'next': 0., 'start': time.time()}

    def _matches_device(self, dev, obs, start):
        try:
            stamp = min(float(obs['rgb_stamp_s']), float(obs['depth_stamp_s']))
            if not (obs.get('found') and obs.get('depth_valid') and obs.get('intrinsics_live')
                    and obs.get('range_source') == 'rgbd_depth' and obs.get('head_yaw_source') in ('joint_state', 'tf')
                    and 0 <= obs['sync_dt_ms'] <= 80 and start <= stamp and 0 <= time.time() - stamp <= 1.
                    and float(obs.get('confidence', 0)) >= .5):
                return False
            nav = self.hal.step_navigation(0.)
            pose = nav.current_pose
            if nav.state != 'ARRIVED' or math.hypot(pose.x-dev.pose.x, pose.y-dev.pose.y) > dev.arrival_tolerance_m:
                return False
            if self.device_path_fn and not self.hal.get_telemetry().get('localization_valid'):
                return False
            bx, by = map(float, obs['position_base_m'])
            c, s = math.cos(pose.yaw), math.sin(pose.yaw)
            x, y = pose.x + c*bx - s*by, pose.y + s*bx + c*by
            x0, y0, x1, y1 = dev.footprint_bounds
            return x0-.5 <= x <= x1+.5 and y0-.5 <= y <= y1+.5
        except (AttributeError, KeyError, ValueError, TypeError):
            return False

    def _poll_alignment(self) -> None:
        job = self._alignment
        if not job:
            self.ctx.state = 'QA'
            return
        dev, future = job['dev'], job['future']
        now = time.monotonic()
        expired = now >= job['deadline'] or self.scene_graph.devices.get(dev.poi_id) is not dev
        if future and not expired:
            if not future.done():
                return
            if self._matches_device(dev, future.result(), job['start']):
                self._alignment = None
                self._speak_device_explanation(dev)
                return
            job.update(future=None, next=now+.5)
        if expired or job['attempts'] >= 3 or not self.locate_object_fn:
            self._nav_arrived = False
            self._alignment = None
            self.ctx.state = 'QA'
            self.ctx.detail_message = f'没能确认{dev.name}，请指一下位置，或者跳过这一站。'
            self.hal.speak(SpeechRequest(text=self.ctx.detail_message))
        elif now >= job['next']:
            job['future'] = future = Future()
            job['attempts'] += 1

            def observe():
                try:
                    future.set_result(self._call_locate(dev.aliases[0] if dev.aliases else dev.name))
                except Exception:
                    future.set_result({})

            threading.Thread(target=observe, daemon=True).start()

    def _speak_device_explanation(self, dev: DevicePOI) -> None:
        self.ctx.state = "EXPLAINING"
        self._explain_elapsed_s = 0.0
        room = self.scene_graph.get_room(dev.room_id)
        room_name = room.name if room else dev.room_id
        room_summary = room.summary if room else ""
        text = _lookup_device_script(
            poi_id=dev.poi_id,
            room_id=dev.room_id,
            audience_level=self.ctx.audience_level,
            room_name=room_name,
            dev_name=dev.name,
            room_summary=room_summary,
            chunks_path=getattr(self, "_kb_chunks_path", DEFAULT_KB_CHUNKS_PATH),
        )
        self.hal.speak(
            SpeechRequest(
                text=text,
                gesture_id=dev.gesture_cue,
                expression_id=dev.expression_cue,
                interruptible=True,
                offline_audio_id=dev.offline_audio_id,
            )
        )
        self.ctx.detail_message = f"正在讲解 {dev.room_id} / {dev.name}"

    # --- Control & Function-Calling Commands ---

    def _dispatch_tour_stop(self, idx: int) -> Dict[str, Any]:
        stops = self.ctx.tour_stops
        if idx < 0 or idx >= len(stops):
            return {"success": False, "state": self.ctx.state, "message": "tour_stop_index_out_of_range"}
        for j, st in enumerate(stops):
            if j == idx:
                st["status"] = "active"
            elif j < idx and st.get("status") in ("pending", "active"):
                st["status"] = "done"
        self.ctx.tour_stop_index = idx
        remaining_rooms: List[str] = []
        for s in stops[idx + 1 :]:
            sr = str(s.get("room_id") or "")
            if sr and (not remaining_rooms or remaining_rooms[-1] != sr):
                remaining_rooms.append(sr)
        self.ctx.route_queue = remaining_rooms
        self._explain_elapsed_s = 0.0
        stop = stops[idx]
        is_room_intro = stop.get("kind") == "room" or not stop.get("poi_id")
        res = self.navigate_to_room(
            str(stop["room_id"]),
            str(stop.get("poi_id") or ""),
            _room_intro_only=is_room_intro,
            _from_tour=True,
        )
        if res.get("success"):
            self.ctx.detail_message = f"自动导览 ({idx + 1}/{len(stops)}) 前往：{stop.get('label') or stop['room_id']}"
        return res

    def advance_tour_stop(self, *, mark_status: str = "done") -> Dict[str, Any]:
        if not self.ctx.tour_stops or self.ctx.tour_stop_index < 0:
            self.ctx.tour_auto_advance = False
            return {"success": False, "state": self.ctx.state, "message": "当前没有进行中的多站点导览路线"}
        cur_idx = self.ctx.tour_stop_index
        if 0 <= cur_idx < len(self.ctx.tour_stops):
            self.ctx.tour_stops[cur_idx]["status"] = mark_status
        next_idx = cur_idx + 1
        if next_idx < len(self.ctx.tour_stops):
            return self._dispatch_tour_stop(next_idx)
        self.ctx.tour_auto_advance = False
        self.ctx.route_queue.clear()
        if self.ctx.tour_return_to_standby:
            return self.return_to_standby()
        self.ctx.state = "IDLE"
        self.ctx.current_poi_id = ""
        self.ctx.detail_message = f"导览路线「{self.ctx.active_route_name or self.ctx.active_route_id}」已全部完成"
        return {"success": True, "state": self.ctx.state, "message": self.ctx.detail_message}

    def skip_tour_stop(self) -> Dict[str, Any]:
        if not self.ctx.tour_stops or self.ctx.tour_stop_index < 0:
            return {"success": False, "state": self.ctx.state, "message": "当前无激活的多站点导览路线"}
        self.hal.cancel_navigation()
        self.hal.stop_speaking()
        self.ctx.tour_auto_advance = True
        self.ctx.paused = False
        return self.advance_tour_stop(mark_status="skipped")

    def start_welcome_tour(self, route_name: str = "") -> Dict[str, Any]:
        self.ctx.paused = False
        rname = str(route_name or "").strip()
        stops = self.scene_graph.expand_route_stops(rname) if rname else []
        self.ctx.route_queue = [s["room_id"] for s in stops] if stops else []
        self.ctx.tour_stops = stops
        self.ctx.tour_stop_index = -1
        self.ctx.active_route_id = rname if stops else ""
        cr = self.scene_graph.find_custom_route(rname) if rname else None
        self.ctx.active_route_name = str((cr or {}).get("name") or rname) if stops else ""
        self.ctx.tour_return_to_standby = self.scene_graph.route_returns_to_standby(rname) if rname else True
        self.ctx.tour_auto_advance = bool(stops)
        self.ctx.state = "WELCOMING"
        self.hal.speak(
            SpeechRequest(
                text="您好，欢迎来到科研实验室！我是导览员智元灵犀 X2，现在开始为您服务。",
                gesture_id="wave_welcome",
                expression_id="smile_welcome",
                offline_audio_id="welcome_greeting",
            )
        )
        if stops:
            return self._dispatch_tour_stop(0)
        self.ctx.detail_message = "迎宾中，等待选择目的地或提问"
        return {"success": True, "state": self.ctx.state, "message": "welcome_started"}

    def _dispatch_waypoint(self, wp: Dict[str, Any]) -> Dict[str, Any]:
        room_id = str(wp.get("room_id", "") or "").strip()
        poi_id = str(wp.get("poi_id", "") or "").strip()
        if room_id:
            return self.navigate_to_room(room_id, poi_id, _keep_waypoints=True)
        wx = float(wp.get("x", 0.0))
        wy = float(wp.get("y", 0.0))
        wyaw = float(wp.get("yaw", 0.0))
        lbl = str(wp.get("label", "") or "")
        path_pts = wp.get("path_points")
        if self.pose_path_fn is not None and (not path_pts or self.ctx.waypoint_completed > 0):
            live_pts = self.pose_path_fn(Pose2D(wx, wy, wyaw), lbl)
            if live_pts:
                path_pts = live_pts
        return self.navigate_to_pose(
            wx,
            wy,
            wyaw,
            lbl,
            path_points=path_pts,
            align_final_yaw=bool(wp.get("align_final_yaw", True)),
            _keep_waypoints=True,
        )

    def navigate_to_room(
        self,
        room_id: str,
        poi_id: str = "",
        *,
        _keep_waypoints: bool = False,
        _room_intro_only: bool = False,
        _from_tour: bool = False,
    ) -> Dict[str, Any]:
        rid = str(room_id)
        if rid not in self.scene_graph.rooms:
            return {"success": False, "state": self.ctx.state, "message": f"Unknown room_id: {rid}"}
        if poi_id and (poi_id not in self.scene_graph.devices or self.scene_graph.devices[poi_id].room_id != rid):
            return {'success': False, 'state': self.ctx.state, 'message': '设备与目标房间不匹配'}
        if not _from_tour:
            self.ctx.tour_auto_advance = False
        self._target_room_intro_only = bool(_room_intro_only)
        if not _keep_waypoints:
            self.ctx.waypoint_queue.clear()
            self.ctx.waypoint_total = 0
            self.ctx.waypoint_completed = 0
        self.ctx.paused = False
        device = None if _room_intro_only else (
            self.scene_graph.devices.get(poi_id) or self.scene_graph.get_primary_device(rid)
        )
        if _room_intro_only:
            anc = self.scene_graph.rooms[rid].entry_anchor
            target_pose = Pose2D(anc.x, anc.y, anc.yaw)
        elif device is not None:
            p = device.pose
            target_pose = Pose2D(p.x, p.y, p.yaw)
        else:
            target_pose = self.scene_graph.get_target_pose_for_room(rid)
        if device is not None and device.footprint_bounds:
            # A calibrated standing position is a navigation goal, never a direct motion target.
            path = None
            if self.device_path_fn:
                path = self.device_path_fn(device)
                if not path:
                    return {'success': False, 'state': self.ctx.state, 'message': '缺少同版本地图、有效定位或安全路径'}
            ok = self.hal.navigate_to_pose(
                target_pose,
                max_speed_mps=0.5,
                **({'path_points': path} if path else {}),
                arrival_tolerance_m=device.arrival_tolerance_m,
                require_planner=True,
                **({'replan_fn': self.replan_fn} if self.replan_fn else {}),
            )
        else:
            path = self.pose_path_fn(target_pose, rid) if self.pose_path_fn else None
            nav_kw: Dict[str, Any] = {}
            if path:
                nav_kw["path_points"] = path
            if self.replan_fn:
                nav_kw["replan_fn"] = self.replan_fn
            ok = self.hal.navigate_to_pose(target_pose, max_speed_mps=0.5, **nav_kw)
        if not ok:
            reason = self.hal.step_navigation(0.0).reason or "Navigation rejected by safety guard"
            st_out = "ESTOP" if ("estop" in reason.lower() or self.ctx.state == "ESTOP") else self.ctx.state
            return {"success": False, "state": st_out, "message": reason}
        self.ctx.target_room_id = rid
        self.ctx.target_poi_id = poi_id
        self.ctx.target_pose_label = rid
        self._active_nav_goal = {
            "kind": "room",
            "room_id": rid,
            "poi_id": poi_id,
            "room_intro_only": bool(_room_intro_only),
            "label": (device.name if device is not None else self.scene_graph.rooms[rid].name) or rid,
        }
        self._suspended_nav = None
        self.ctx.can_resume_nav = False
        self.ctx.suspended_nav_label = ""
        self.ctx.state = "NAVIGATING"
        self.ctx.detail_message = f"正在前往 {rid} 房间"
        return {"success": True, "state": self.ctx.state, "message": f"Navigating to {rid}"}

    def navigate_to_pose(
        self,
        x: float,
        y: float,
        yaw: float = 0.0,
        label: str = "",
        *,
        path_points: Optional[List[Any]] = None,
        align_final_yaw: bool = True,
        nav_task_id: str = "",
        nav_backend: str = "",
        _keep_waypoints: bool = False,
    ) -> Dict[str, Any]:
        if not _keep_waypoints:
            self.ctx.waypoint_queue.clear()
            self.ctx.waypoint_total = 0
            self.ctx.waypoint_completed = 0
        self.ctx.paused = False
        self.ctx.target_room_id = ""
        self.ctx.target_poi_id = ""
        pose_lbl = str(label or f"({float(x):.2f}, {float(y):.2f})")
        self.ctx.target_pose_label = pose_lbl
        extra_kw: Dict[str, Any] = {}
        if self.replan_fn:
            extra_kw["replan_fn"] = self.replan_fn
        if nav_task_id:
            extra_kw["nav_task_id"] = str(nav_task_id)
        if nav_backend:
            extra_kw["nav_backend"] = str(nav_backend)
        try:
            ok = self.hal.navigate_to_pose(
                Pose2D(float(x), float(y), float(yaw)),
                max_speed_mps=0.4,
                path_points=path_points,  # type: ignore[call-arg]
                align_final_yaw=align_final_yaw,  # type: ignore[call-arg]
                **extra_kw,
            )
        except TypeError:
            try:
                ok = self.hal.navigate_to_pose(
                    Pose2D(float(x), float(y), float(yaw)),
                    max_speed_mps=0.4,
                    path_points=path_points,  # type: ignore[call-arg]
                )
            except TypeError:
                ok = self.hal.navigate_to_pose(Pose2D(float(x), float(y), float(yaw)), max_speed_mps=0.4)
        if not ok:
            reason = self.hal.step_navigation(0.0).reason or "Navigation rejected by safety guard"
            st_out = "ESTOP" if ("estop" in reason.lower() or self.ctx.state == "ESTOP") else self.ctx.state
            return {"success": False, "state": st_out, "message": reason}
        self.ctx.state = "NAVIGATING"
        self._active_nav_goal = {
            "kind": "pose",
            "x": float(x),
            "y": float(y),
            "yaw": float(yaw),
            "label": pose_lbl,
            "align_final_yaw": bool(align_final_yaw),
        }
        if not _keep_waypoints:
            self._suspended_nav = None
            self.ctx.can_resume_nav = False
            self.ctx.suspended_nav_label = ""
        self.ctx.detail_message = f"正在导航至目标点 {pose_lbl}"
        return {
            "success": True,
            "state": self.ctx.state,
            "target": {"x": round(float(x), 3), "y": round(float(y), 3), "yaw": round(float(yaw), 3), "label": pose_lbl},
            "message": f"Navigating to pose {pose_lbl}",
        }

    def start_waypoint_mission(self, waypoints: List[Dict[str, Any]]) -> Dict[str, Any]:
        valid: List[Dict[str, Any]] = []
        raw_wps = list(waypoints or [])
        last_idx = len(raw_wps) - 1
        for idx, wp in enumerate(raw_wps):
            if not isinstance(wp, dict):
                continue
            rid = str(wp.get("room_id", "") or "").strip()
            if rid:
                if rid not in self.scene_graph.rooms:
                    return {"success": False, "state": self.ctx.state, "message": f"Unknown room_id in waypoint {idx + 1}: {rid}"}
                valid.append({
                    "room_id": rid,
                    "poi_id": str(wp.get("poi_id", "") or "").strip(),
                    "label": str(wp.get("label") or rid),
                    "align_final_yaw": bool(wp.get("align_final_yaw", idx == last_idx)),
                })
            else:
                x = float(wp.get("x", 0.0))
                y = float(wp.get("y", 0.0))
                yaw = float(wp.get("yaw", 0.0))
                entry: Dict[str, Any] = {
                    "x": x,
                    "y": y,
                    "yaw": yaw,
                    "label": str(wp.get("label") or f"WP{idx + 1}"),
                    "align_final_yaw": bool(wp.get("align_final_yaw", idx == last_idx)),
                }
                if isinstance(wp.get("path_points"), list):
                    entry["path_points"] = wp["path_points"]
                valid.append(entry)
        if not valid:
            return {"success": False, "state": self.ctx.state, "message": "航点列表为空"}
        self.ctx.waypoint_queue = valid[1:]
        self.ctx.waypoint_total = len(valid)
        self.ctx.waypoint_completed = 0
        res = self._dispatch_waypoint(valid[0])
        if res.get("success"):
            res["waypoint_total"] = self.ctx.waypoint_total
            res["waypoint_remaining"] = len(self.ctx.waypoint_queue) + 1
            self.ctx.detail_message = f"多航点巡航中 (1/{self.ctx.waypoint_total})：{valid[0].get('label')}"
        return res

    def cancel_navigation(self) -> Dict[str, Any]:
        self.cancel_action_sequence("navigation_cancelled")
        self._active_nav_goal = None
        self._suspended_nav = None
        self.ctx.can_resume_nav = False
        self.ctx.suspended_nav_label = ""
        return self._clear_navigation()

    def _clear_navigation(self) -> Dict[str, Any]:
        self._alignment = None
        self._nav_arrived = False
        self.ctx.tour_auto_advance = False
        self.ctx.waypoint_queue.clear()
        self.ctx.waypoint_total = 0
        self.ctx.waypoint_completed = 0
        self.ctx.target_room_id = ""
        self.ctx.target_poi_id = ""
        self.ctx.target_pose_label = ""
        self.hal.cancel_navigation()
        if self.ctx.state != "ESTOP":
            self.ctx.state = "IDLE"
            self.ctx.detail_message = "已取消当前导航任务"
        return {"success": True, "state": self.ctx.state, "message": "Navigation cancelled"}

    def teleop_velocity(self, vx: float, vy: float, wz: float, timeout_s: float = 0.4) -> Dict[str, Any]:
        if abs(vx) >= 1e-3 or abs(vy) >= 1e-3 or abs(wz) >= 1e-3:
            self.ctx.waypoint_queue.clear()
            self.ctx.waypoint_total = 0
            self.ctx.waypoint_completed = 0
            if self.ctx.state in {"NAVIGATING", "RETURNING", "WAITING_DOOR", "YIELDING_CROWD", "ALIGNING"}:
                self.cancel_navigation()
        res = self.hal.set_teleop_velocity(float(vx), float(vy), float(wz), timeout_s=float(timeout_s))
        if res.get("success") and res.get("teleop_active"):
            self.ctx.detail_message = f"网页遥控中 (vx={float(vx):+.2f}, wz={float(wz):+.2f})"
        return {"success": bool(res.get("success")), "state": self.ctx.state, "message": str(res.get("message") or "teleop"), **res}

    def stop_teleop(self) -> Dict[str, Any]:
        ok = bool(self.hal.stop_teleop("fsm_stop_teleop"))
        if self.ctx.state != "ESTOP" and self.ctx.detail_message.startswith("网页遥控中"):
            self.ctx.detail_message = "遥控已停止"
        return {"success": ok, "state": self.ctx.state, "message": "teleop_stopped"}

    def explain_device(self, poi_id: str, audience_level: Optional[str] = None) -> Dict[str, Any]:
        if audience_level:
            self.switch_audience_level(audience_level)
        if poi_id not in self.scene_graph.devices:
            return {"success": False, "state": self.ctx.state, "message": f"Unknown poi_id: {poi_id}"}
        dev = self.scene_graph.devices[poi_id]
        self.ctx.current_room_id = dev.room_id
        self.ctx.current_poi_id = dev.poi_id
        self._speak_device_explanation(dev)
        return {"success": True, "state": self.ctx.state, "message": f"Explaining {poi_id}"}

    def _snapshot_suspended_nav(self, reason: str) -> None:
        if self._active_nav_goal is not None and self.ctx.state in {"NAVIGATING", "WAITING_DOOR", "YIELDING_CROWD", "RETURNING", "ALIGNING"}:
            snap = dict(self._active_nav_goal)
            snap["reason"] = str(reason or "interrupted")
            if self.ctx.waypoint_queue:
                snap["kind"] = "waypoints"
                snap["remaining_waypoints"] = list(self.ctx.waypoint_queue)
            self._suspended_nav = snap
            self.ctx.can_resume_nav = True
            self.ctx.suspended_nav_label = str(snap.get("label") or "")

    def pause_tour(self) -> Dict[str, Any]:
        self._snapshot_suspended_nav("tour_paused")
        self.cancel_action_sequence("tour_paused")
        self.ctx.paused = True
        self.hal.cancel_navigation()
        if hasattr(self.hal, "stop_motion"):
            self.hal.stop_motion("tour_paused")
        self.hal.stop_speaking()
        self.ctx.state = "PAUSED"
        self.ctx.detail_message = "导览已暂停"
        return {"success": True, "state": self.ctx.state, "message": "Tour paused"}

    def resume_tour(self) -> Dict[str, Any]:
        self.ctx.paused = False
        if self.ctx.tour_auto_advance and 0 <= self.ctx.tour_stop_index < len(self.ctx.tour_stops):
            stop = self.ctx.tour_stops[self.ctx.tour_stop_index]
            same_room = self.ctx.current_room_id == stop.get("room_id")
            same_poi = (not stop.get("poi_id")) or (self.ctx.current_poi_id == stop.get("poi_id"))
            if not (same_room and same_poi):
                return self._dispatch_tour_stop(self.ctx.tour_stop_index)
            return self.advance_tour_stop(mark_status="done")
        if self._suspended_nav is not None:
            saved = dict(self._suspended_nav)
            self._suspended_nav = None
            self.ctx.can_resume_nav = False
            self.ctx.suspended_nav_label = ""
            kind = str(saved.get("kind") or "")
            if kind == "waypoints" and saved.get("remaining_waypoints"):
                wps = list(saved["remaining_waypoints"])
                if self.pose_path_fn is not None:
                    for wp in wps:
                        if wp.get("x") is not None and wp.get("y") is not None:
                            lp = self.pose_path_fn(Pose2D(float(wp["x"]), float(wp["y"]), float(wp.get("yaw", 0.0))), str(wp.get("label") or ""))
                            if lp:
                                wp["path_points"] = lp
                return self.start_waypoint_mission(wps)
            if kind == "room" and saved.get("room_id"):
                return self.navigate_to_room(
                    str(saved["room_id"]),
                    str(saved.get("poi_id") or ""),
                    _room_intro_only=bool(saved.get("room_intro_only", False)),
                )
            if kind == "pose":
                px = float(saved.get("x", 0.0))
                py = float(saved.get("y", 0.0))
                pyaw = float(saved.get("yaw", 0.0))
                plbl = str(saved.get("label") or "")
                fresh_path = self.pose_path_fn(Pose2D(px, py, pyaw), plbl) if self.pose_path_fn else []
                return self.navigate_to_pose(
                    px,
                    py,
                    pyaw,
                    plbl,
                    path_points=fresh_path or None,
                    align_final_yaw=bool(saved.get("align_final_yaw", True)),
                )
            if kind == "standby":
                return self.return_to_standby()
        if self.ctx.target_room_id and (
            self.ctx.current_room_id != self.ctx.target_room_id
            or (self.ctx.target_poi_id and self.ctx.target_poi_id != self.ctx.current_poi_id)
        ):
            return self.navigate_to_room(self.ctx.target_room_id, self.ctx.target_poi_id)
        self.ctx.state = "IDLE"
        self.ctx.detail_message = "导览已恢复"
        return {"success": True, "state": self.ctx.state, "message": "Tour resumed"}

    def clear_emergency_stop(self) -> Dict[str, Any]:
        self.hal.clear_emergency_stop()
        if self.ctx.state == "ESTOP":
            self.ctx.state = "IDLE"
            self.ctx.paused = False
            self.ctx.detail_message = "急停已解除，待命中"
        return {"success": True, "state": self.ctx.state, "message": "estop_cleared"}

    def return_to_standby(self) -> Dict[str, Any]:
        self.ctx.paused = False
        self.ctx.tour_auto_advance = False
        self.ctx.waypoint_queue.clear()
        self.ctx.waypoint_total = 0
        self.ctx.waypoint_completed = 0
        self.ctx.target_room_id = "standby"
        self.ctx.target_poi_id = ""
        self.ctx.target_pose_label = "standby_point"
        standby_pose = self.scene_graph.standby_point
        self._active_nav_goal = {"kind": "standby", "label": "大厅待机位"}
        planned_path = self.pose_path_fn(standby_pose, "standby_point") if self.pose_path_fn else []
        try:
            ok = self.hal.navigate_to_pose(
                standby_pose,
                max_speed_mps=0.5,
                **({"path_points": planned_path} if planned_path else {}),  # type: ignore[arg-type]
                **({"replan_fn": self.replan_fn} if self.replan_fn else {}),  # type: ignore[arg-type]
            )
        except TypeError:
            ok = self.hal.navigate_to_pose(standby_pose, max_speed_mps=0.5)
        if not ok:
            reason = self.hal.step_navigation(0.0).reason or "E-STOP active"
            st_out = "ESTOP" if ("estop" in reason.lower() or self.ctx.state == "ESTOP") else self.ctx.state
            return {"success": False, "state": st_out, "message": reason}
        self.hal.speak(
            SpeechRequest(
                text="本次导览已结束，我现在返回大厅待机位。",
                gesture_id="bow_farewell",
                expression_id="warm_smile",
                offline_audio_id="return_standby_notice",
            )
        )
        self.ctx.state = "RETURNING"
        self.ctx.detail_message = "正在返回大厅待机位"
        return {"success": True, "state": self.ctx.state, "message": "Returning to standby"}

    def set_muted(self, muted: bool) -> Dict[str, Any]:
        self.ctx.muted = muted
        self.hal.set_muted(muted)
        return {"success": True, "state": self.ctx.state, "message": f"muted={muted}"}

    def set_speaker_volume(self, volume: int) -> Dict[str, Any]:
        clamped = max(0, min(100, int(round(float(volume)))))
        res = self.hal.set_speaker_volume(clamped)
        actual = int(res.get("volume", clamped))
        return {
            "success": bool(res.get("success", True)),
            "state": self.ctx.state,
            "volume": actual,
            "message": str(res.get("message") or f"扬声器音量已设为 {actual}%"),
        }

    def switch_audience_level(self, level: str) -> Dict[str, Any]:
        if level not in {"brief", "standard", "expert"}:
            return {"success": False, "state": self.ctx.state, "message": f"Invalid audience_level: {level}"}
        self.ctx.audience_level = level
        return {"success": True, "state": self.ctx.state, "message": f"audience_level={level}"}

    def switch_interrupt_mode(self, mode: str) -> Dict[str, Any]:
        try:
            self.interrupt_gate.set_mode(mode)
        except ValueError:
            return {"success": False, "state": self.ctx.state, "message": f"Invalid interrupt_mode: {mode}"}
        return {"success": True, "state": self.ctx.state, "message": f"interrupt_mode={mode}"}

    def force_offline_fallback(self, enabled: bool, active_backend: str = "") -> Dict[str, Any]:
        self.ctx.offline_forced = enabled
        if enabled:
            self.ctx.active_backend = "offline_fallback"
        elif self.link_monitor.state != BrainLinkState.OFFLINE_FALLBACK:
            self.ctx.active_backend = active_backend or "local_omni"
        return {"success": True, "state": self.ctx.state, "message": f"offline_fallback={enabled}"}

    def set_locomotion_enabled(self, enabled: bool) -> Dict[str, Any]:
        want = bool(enabled)
        actual = want
        reject_reason = ""
        if want and hasattr(self.hal, "check_standing_posture"):
            ok, reason = self.hal.check_standing_posture()
            if not ok:
                reject_reason = reason
        if hasattr(self.hal, "set_locomotion_enabled"):
            actual = bool(self.hal.set_locomotion_enabled(want))
        if want and not actual:
            msg = reject_reason or str(self.hal.get_telemetry().get("motion_block_reason") or "当前非站立模式，拒绝解锁底盘")
            return {
                "success": False,
                "state": self.ctx.state,
                "enable_locomotion": False,
                "message": msg,
            }
        return {
            "success": True,
            "state": self.ctx.state,
            "enable_locomotion": actual,
            "message": "已解锁自主微动（限速 0.30m/s，前向 0.72m 安全停障 / Nav2 自主避障保护）" if actual else "已恢复底盘安全锁定",
        }

    def set_gestures_enabled(self, enabled: bool) -> Dict[str, Any]:
        ok_val = bool(enabled)
        if hasattr(self.hal, "set_gestures_enabled"):
            ok_val = bool(self.hal.set_gestures_enabled(ok_val))
        return {
            "success": True,
            "state": self.ctx.state,
            "enable_gestures": ok_val,
            "message": "已开启站立态手势动作" if ok_val else "已锁定手势动作",
        }

    def set_unbounded_motion(self, enabled: bool) -> Dict[str, Any]:
        want = bool(enabled)
        actual = want
        if hasattr(self.hal, "set_unbounded_motion"):
            actual = bool(self.hal.set_unbounded_motion(want))
        return {
            "success": True,
            "state": self.ctx.state,
            "unbounded_motion": actual,
            "motion_max_dx_m": 15.0 if actual else 1.0,
            "message": (
                "已解除 1.0m 单次移动限距（支持最大 15m，全程强制开启 0.72m 雷达避障急刹 + 1.35m 减速 + 站立态守卫）"
                if actual
                else "已恢复默认 1.0m 单次安全移动限距"
            ),
        }

    def set_auto_speaking_gestures(self, enabled: bool) -> Dict[str, Any]:
        actual = bool(enabled)
        if hasattr(self.hal, "set_auto_speaking_gestures"):
            actual = bool(self.hal.set_auto_speaking_gestures(actual))
        return {
            "success": True,
            "state": self.ctx.state,
            "auto_speaking_gestures": actual,
            "message": "已开启说话自动伴随动作与表情" if actual else "已关闭说话自动伴随动作",
        }

    def set_tts_engine_mode(self, mode: str) -> Dict[str, Any]:
        req_mode = str(mode or "cosyvoice_stream").strip().lower()
        labels = {
            "cosyvoice_stream": "4090 CosyVoice2 流式（高拟真）",
            "hybrid_fast": "极速混合（短句机载直出 ~150ms + 长文 CosyVoice2）",
            "onboard_tts": "机载 PlayTts 直出（超低延迟 ~150ms）",
        }
        if req_mode not in labels:
            return {
                "success": False,
                "state": self.ctx.state,
                "tts_engine_mode": str(getattr(self.hal, "tts_engine_mode", "cosyvoice_stream")),
                "message": f"Invalid tts_engine_mode: {mode}",
            }
        actual = req_mode
        if hasattr(self.hal, "set_tts_engine_mode"):
            actual = str(self.hal.set_tts_engine_mode(req_mode))
        return {
            "success": True,
            "state": self.ctx.state,
            "tts_engine_mode": actual,
            "message": f"语音合成引擎已切换为：{labels.get(actual, actual)}",
        }

    def turn_body(self, angle_deg: float, *, blocking: bool = False) -> Dict[str, Any]:
        res = self.hal.turn_body(float(angle_deg), blocking=blocking)
        if res.get("success"):
            self.ctx.detail_message = str(res.get("message") or f"转向 {angle_deg:+.1f} 度")
        return {"success": bool(res.get("success")), "state": self.ctx.state, "message": str(res.get("message") or res.get("reason") or "turn_body"), **res}

    def move_relative(self, dx_m: float, dy_m: float = 0.0, *, blocking: bool = False) -> Dict[str, Any]:
        res = self.hal.move_relative(float(dx_m), float(dy_m), blocking=blocking)
        if res.get("success"):
            self.ctx.detail_message = str(res.get("message") or f"微移 dx={dx_m:+.2f}m")
        return {"success": bool(res.get("success")), "state": self.ctx.state, "message": str(res.get("message") or res.get("reason") or "move_relative"), **res}

    def stop_motion(self, reason: str = "operator_stop") -> Dict[str, Any]:
        if reason in ("llm_tool_stop", "web_console_stop", "ros2_console_stop", "voice_interrupt"):
            self._snapshot_suspended_nav(reason)
        else:
            self._active_nav_goal = None
            self._suspended_nav = None
            self.ctx.can_resume_nav = False
            self.ctx.suspended_nav_label = ""
        self.cancel_action_sequence(reason)
        self._clear_navigation()
        ok = bool(self.hal.stop_motion(reason))
        self.ctx.detail_message = "已下发停止运动请求" if ok else "停止运动未确认"
        return {"success": ok, "state": self.ctx.state, "message": self.ctx.detail_message}

    def approach_object(
        self,
        object_name: str = "",
        stop_distance_m: float = 1.0,
        *,
        prompt_en: str = "",
        locate_result: Optional[Dict[str, Any]] = None,
        blocking: bool = False,
    ) -> Dict[str, Any]:
        trusted_cameras = {"rgbd_head_front", "rgb_front"}
        trusted_ranges = {"rgbd_depth", "chest_e1r_sector"}
        is_real_robot = bool(self.device_path_fn or getattr(self.hal, "_aimdk_bound", False))
        if is_real_robot and locate_result is not None:
            cam_ok = locate_result.get("camera_source") in trusted_cameras
            rng_ok = locate_result.get("range_source") in trusted_ranges
            if not (cam_ok or rng_ok):
                return {"success": False, "state": self.ctx.state, "message": "视觉估距不能直接驱动真机，缺少可信传感器来源或已标定站位。"}
        loc = locate_result
        if loc is None:
            obj = str(object_name or "").strip()
            if not obj:
                return {"success": False, "state": self.ctx.state, "message": "请告诉我要靠近的物体名称。"}
            if self.locate_object_fn is not None and callable(self.locate_object_fn):
                loc = self._call_locate(obj, prompt_en=prompt_en)
            else:
                return {"success": False, "state": self.ctx.state, "message": f"RGB-D 定位服务未绑定，暂无法定位「{obj}」。"}
        if not loc or not loc.get("found"):
            return {
                "success": False,
                "state": self.ctx.state,
                "locate_result": loc,
                "message": str((loc or {}).get("summary_cn") or f"视野中暂未检测到「{object_name}」。"),
            }

        bearing_deg = max(-90.0, min(90.0, float(loc.get("bearing_deg") or 0.0)))
        depth_valid = bool(loc.get("depth_valid")) and loc.get("distance_m") is not None
        range_valid = (depth_valid or loc.get("range_source") in trusted_ranges) and loc.get("distance_m") is not None
        safe_stop = max(0.70, float(stop_distance_m or 1.0))
        if bool(getattr(self.hal, "unbounded_motion", False)):
            dx_cap = 15.0
        elif is_real_robot:
            dx_cap = 2.0 if depth_valid else 1.5
        else:
            dx_cap = 1.0
        dx = 0.0
        if range_valid:
            dist_m = float(loc["distance_m"])
            dx = max(0.0, min(dx_cap, dist_m - safe_stop))

        if range_valid and dx >= 0.65 and self.pose_path_fn is not None:
            cur_pose = self._current_hal_pose()
            world_ang = float(cur_pose.yaw) + math.radians(bearing_deg)
            tx = float(cur_pose.x) + dx * math.cos(world_ang)
            ty = float(cur_pose.y) + dx * math.sin(world_ang)
            obj_lbl = str(loc.get("canonical_label") or object_name or "目标物体")
            planned = self.pose_path_fn(Pose2D(tx, ty, world_ang), obj_lbl)
            if isinstance(planned, list) and len(planned) >= 2:
                nav_res = self.navigate_to_pose(tx, ty, world_ang, label=obj_lbl, path_points=planned)
                if nav_res.get("success"):
                    return {
                        **nav_res,
                        "bearing_deg": round(bearing_deg, 1),
                        "dx_m": round(dx, 2),
                        "depth_valid": depth_valid,
                        "range_valid": range_valid,
                        "locate_result": loc,
                        "detour_capable": True,
                        "message": f"看到「{obj_lbl}」在约 {dist_m:.1f} 米处，已规划避障路线带您走过去。",
                    }

        if hasattr(self.hal, "approach_relative"):
            res = self.hal.approach_relative(bearing_deg, dx, blocking=blocking)
        else:
            turn_res = self.hal.turn_body(bearing_deg, blocking=blocking)
            if not turn_res.get("success"):
                return {**turn_res, "state": self.ctx.state, "locate_result": loc}
            res = turn_res
            if range_valid and dx >= 0.08:
                res = self.hal.move_relative(dx, 0.0, blocking=blocking)

        if not res.get("success"):
            return {**res, "state": self.ctx.state, "locate_result": loc}

        if not blocking and self.hal.get_capabilities().backend_name == 'aimdk_x2_hal':
            return {**res, 'state': self.ctx.state, 'locate_result': loc, 'execution_status': 'accepted',
                    'message': '靠近请求已受理，等待运动反馈。'}

        if not range_valid:
            msg = f"已在画面中发现「{loc.get('canonical_label') or object_name}」，已转向 {round(bearing_deg, 1)} 度对准，但当前缺少深度测距，出于安全未向前移动。"
        elif dx < 0.08:
            msg = f"已在安全距离内对准「{loc.get('canonical_label') or object_name}」（当前约 {float(loc['distance_m']):.1f} 米）。"
        else:
            msg = f"已对准「{loc.get('canonical_label') or object_name}」并安全靠近约 {dx:.1f} 米（保持 {safe_stop:.1f} 米安全停距）。"
        self.ctx.detail_message = msg
        return {
            "success": True,
            "state": self.ctx.state,
            "bearing_deg": round(bearing_deg, 1),
            "dx_m": round(dx, 2),
            "depth_valid": depth_valid,
            "range_valid": range_valid,
            "locate_result": loc,
            "message": msg,
        }

    def process_interrupt(self, candidate: InterruptCandidate) -> InterruptDecision:
        robot_speaking = bool(self.hal.get_telemetry().get("speaking", False))
        decision = self.interrupt_gate.evaluate(candidate, robot_speaking=robot_speaking)
        if decision.accepted:
            self._snapshot_suspended_nav(f"interrupt:{decision.reason}")
            if self.ctx.state in {"NAVIGATING", "WAITING_DOOR", "YIELDING_CROWD", "RETURNING", "ALIGNING"}:
                self.hal.cancel_navigation()
            self.cancel_action_sequence(f"interrupt:{decision.reason}")
            self.hal.stop_speaking()
            self.hal.set_head_expression("thinking")
            self.ctx.state = "QA"
            self.ctx.detail_message = f"已响应打断（{decision.reason}），进入问答"
        return decision

    def handle_tool_call(self, tool_name: str, args: Dict[str, Any]) -> Dict[str, Any]:
        """Dispatch slow-loop LLM function calls safely onto the fast-loop FSM."""
        if tool_name == "navigate_to_room":
            return self.navigate_to_room(str(args.get("room_id", "")), str(args.get("poi_id", "")))
        if tool_name == "explain_device":
            return self.explain_device(str(args.get("poi_id", "")), args.get("audience_level"))
        if tool_name == "pause_tour":
            return self.pause_tour()
        if tool_name == "resume_tour":
            return self.resume_tour()
        if tool_name == "return_to_standby":
            return self.return_to_standby()
        if tool_name == "play_gesture":
            gid = str(args.get("gesture_id", "present_right_open")).strip() or "present_right_open"
            ok = self.hal.play_gesture(gid, force_interrupt=True, explicit=True)
            if ok:
                return {"success": True, "state": self.ctx.state, "gesture_id": gid, "message": f"已触发手势 {gid}"}
            reason = str(self.hal.get_telemetry().get("last_gesture_reject_reason") or "gesture_rejected")
            return {"success": False, "state": self.ctx.state, "gesture_id": gid, "message": f"手势被拒绝: {reason}"}
        if tool_name == "set_expression":
            ok = self.hal.set_head_expression(str(args.get("expression_id", "happy")))
            return {"success": ok, "state": self.ctx.state, "message": "expression_triggered" if ok else "expression_rejected"}
        if tool_name == "switch_audience_level":
            return self.switch_audience_level(str(args.get("audience_level", "standard")))
        if tool_name == "get_robot_status":
            return {
                "success": True,
                "state": self.ctx.state,
                "message": "telemetry_snapshot",
                "telemetry": self.hal.get_telemetry(),
            }
        if tool_name == "locate_object":
            obj_name = str(args.get("object_name", "")).strip()
            prompt_en = str(args.get("prompt_en", "")).strip()
            if self.locate_object_fn is not None and callable(self.locate_object_fn):
                res = self._call_locate(obj_name, prompt_en=prompt_en)
                return {
                    "success": bool(res.get("found", False)),
                    "state": self.ctx.state,
                    "message": str(res.get("summary_cn") or "locate_object_executed"),
                    "locate_result": res,
                }
            return {
                "success": False,
                "state": self.ctx.state,
                "message": f"RGB-D 定位服务未绑定，暂无法定位「{obj_name}」",
            }
        if tool_name == "turn_body":
            return self.turn_body(float(args.get("angle_deg", 0.0)))
        if tool_name == "move_relative":
            dx, dy = _parse_move_relative_args(args)
            if abs(dx) < 1e-3 and abs(dy) < 1e-3:
                return {"success": False, "state": self.ctx.state, "reason": "zero_distance", "message": "未指定有效移动距离或步数"}
            return self.move_relative(dx, dy)
        if tool_name == "approach_object":
            return self.approach_object(
                object_name=str(args.get("object_name", "")),
                prompt_en=str(args.get("prompt_en", "")),
                stop_distance_m=float(args.get("stop_distance_m", 1.0)),
            )
        if tool_name == "stop_motion":
            return self.stop_motion("llm_tool_stop")
        if tool_name == "set_volume":
            cur = self.hal.get_speaker_volume()
            if args.get("volume") is not None:
                target = int(round(float(args["volume"])))
            elif args.get("delta") is not None:
                target = int(round(cur + float(args["delta"])))
            else:
                target = cur
            return self.set_speaker_volume(target)
        if tool_name in ("get_weather", "web_search"):
            return {
                "success": True,
                "state": self.ctx.state,
                "message": f"{tool_name}_executed_by_brain",
            }
        return {"success": False, "state": self.ctx.state, "message": f"Unknown tool_call: {tool_name}"}

    def get_sequence_status(self) -> Dict[str, Any]:
        with self._seq_lock:
            st = dict(self._seq_status)
            st["results"] = list(st.get("results") or [])
            return st

    def cancel_action_sequence(self, reason: str = "cancelled") -> None:
        with self._seq_lock:
            self._seq_epoch += 1
            self._seq_cancel.set()
            if self._seq_status.get("running"):
                self._seq_status["running"] = False
                self._seq_status["reason"] = str(reason or "cancelled")

    def wait_for_sequence(self, timeout_s: float = 10.0) -> Dict[str, Any]:
        with self._seq_lock:
            thr = self._seq_thread
        if thr is not None and thr.is_alive():
            thr.join(timeout=max(0.05, float(timeout_s)))
        return self.get_sequence_status()

    def _run_sequence(self, my_epoch: int, steps: List[Dict[str, Any]], cancel_ev: threading.Event) -> None:
        results: List[Dict[str, Any]] = []
        abort_reason = "completed"
        total = len(steps)
        for idx, raw_step in enumerate(steps):
            if cancel_ev.is_set():
                abort_reason = "cancelled"
                break
            telem_now = self.hal.get_telemetry()
            if bool(telem_now.get("estop_active") or telem_now.get("estop")):
                abort_reason = "estop_active"
                break
            if self.ctx.paused:
                abort_reason = "paused"
                break
            with self._seq_lock:
                if self._seq_epoch != my_epoch:
                    abort_reason = "superseded"
                    break

            name = str((raw_step or {}).get("name") or "").strip()
            args = dict((raw_step or {}).get("arguments") or {})
            step_res: Dict[str, Any]
            if name == "turn_body":
                step_res = self.turn_body(float(args.get("angle_deg", 0.0)), blocking=True)
            elif name == "move_relative":
                dx, dy = _parse_move_relative_args(args)
                if abs(dx) < 1e-3 and abs(dy) < 1e-3:
                    step_res = {"success": False, "state": self.ctx.state, "reason": "zero_distance", "message": "未指定有效移动距离"}
                else:
                    step_res = self.move_relative(dx, dy, blocking=True)
            elif name == "approach_object":
                step_res = self.approach_object(
                    object_name=str(args.get("object_name", "")),
                    stop_distance_m=float(args.get("stop_distance_m", 1.0)),
                    prompt_en=str(args.get("prompt_en", "")),
                    locate_result=args.get("locate_result"),
                    blocking=True,
                )
            elif name in ("navigate_pose", "navigate_to_room", "return_to_standby"):
                self._nav_arrived = False
                if name == "navigate_pose":
                    step_res = self.navigate_to_pose(
                        x=float(args.get("x", 0.0)),
                        y=float(args.get("y", 0.0)),
                        yaw=float(args.get("yaw", 0.0)),
                        label=str(args.get("label", "")),
                        path_points=args.get("path_points"),
                    )
                elif name == "navigate_to_room":
                    step_res = self.navigate_to_room(str(args.get("room_id", "")), str(args.get("poi_id", "")))
                else:
                    step_res = self.return_to_standby()
                if step_res.get("success"):
                    nav_deadline = time.monotonic() + 90.0
                    while time.monotonic() < nav_deadline:
                        if cancel_ev.is_set() or self.ctx.paused or self.hal.get_telemetry().get("estop_active"):
                            self.hal.cancel_navigation()
                            abort_reason = "cancelled_during_nav"
                            step_res = {"success": False, "state": self.ctx.state, "message": abort_reason}
                            break
                        with self._seq_lock:
                            if self._seq_epoch != my_epoch:
                                abort_reason = "superseded"
                                break
                        if self.ctx.state not in ("NAVIGATING", "RETURNING", "WAITING_DOOR", "YIELDING_CROWD", "ALIGNING"):
                            if not self._nav_arrived:
                                step_res = {'success': False, 'state': self.ctx.state, 'message': 'navigation_not_confirmed'}
                            break
                        cancel_ev.wait(0.05)
                    else:
                        self._clear_navigation()
                        step_res = {'success': False, 'state': self.ctx.state, 'message': 'navigation_timeout'}
                    if cancel_ev.is_set():
                        break
            elif name == "play_gesture":
                # Wait briefly if HAL micro-motion hasn't finished settling yet
                settle_deadline = time.monotonic() + 0.8
                while getattr(self.hal, "_motion_active", False) and time.monotonic() < settle_deadline:
                    if cancel_ev.is_set():
                        break
                    cancel_ev.wait(0.04)
                if cancel_ev.is_set():
                    abort_reason = "cancelled"
                    break
                step_res = self.handle_tool_call("play_gesture", args)
                if idx + 1 < total and step_res.get("success"):
                    cancel_ev.wait(0.25)
            else:
                step_res = self.handle_tool_call(name, args)

            results.append({"index": idx, "name": name, "arguments": args, "result": step_res})
            with self._seq_lock:
                if self._seq_epoch == my_epoch:
                    self._seq_status["completed"] = len(results)
                    self._seq_status["results"] = list(results)
            if name in (
                "turn_body",
                "move_relative",
                "approach_object",
                "navigate_pose",
                "navigate_to_room",
                "return_to_standby",
            ) and not step_res.get("success", False):
                abort_reason = f"step_failed:{name}"
                break

        with self._seq_lock:
            if self._seq_epoch == my_epoch:
                self._seq_status = {
                    "running": False,
                    "total": total,
                    "completed": len(results),
                    "results": results,
                    "reason": abort_reason,
                }

    def start_action_sequence(self, steps: List[Dict[str, Any]], *, blocking: bool = False) -> Dict[str, Any]:
        """Run a multi-step sequence of motions/navigation/gestures/expressions strictly in order."""
        clean_steps = [dict(s) for s in (steps or []) if isinstance(s, dict) and s.get("name")]
        if not clean_steps:
            return {"success": False, "state": self.ctx.state, "message": "empty_action_sequence"}
        telem_now = self.hal.get_telemetry()
        if bool(telem_now.get("estop_active") or telem_now.get("estop")):
            return {"success": False, "state": "ESTOP", "reason": "estop_active", "message": "estop_active"}

        loco_names = {"turn_body", "move_relative", "approach_object", "navigate_pose", "navigate_to_room", "return_to_standby"}
        if not blocking and any(str(s.get("name", "")) in loco_names for s in clean_steps):
            check_fn = getattr(self.hal, "check_motion_safety", None)
            if callable(check_fn):
                first_move = next((s for s in clean_steps if str(s.get("name", "")) == "move_relative"), None)
                req_fwd = False
                if first_move is not None:
                    fdx, _fdy = _parse_move_relative_args(dict(first_move.get("arguments") or {}))
                    req_fwd = fdx > 0.02
                ok_safe, safe_reason = check_fn(require_forward_clear=req_fwd)
                if not ok_safe:
                    return {
                        "success": False,
                        "state": self.ctx.state,
                        "reason": safe_reason,
                        "message": f"安全守卫拒绝执行序列：{safe_reason}",
                    }

        with self._seq_lock:
            self._seq_epoch += 1
            my_epoch = self._seq_epoch
            self._seq_cancel.set()
            cancel_ev = threading.Event()
            self._seq_cancel = cancel_ev
            self._seq_status = {
                "running": True,
                "task_id": my_epoch,
                "total": len(clean_steps),
                "completed": 0,
                "results": [],
                "reason": "running",
            }

        if blocking:
            self._run_sequence(my_epoch, clean_steps, cancel_ev)
            final_st = self.get_sequence_status()
            res_list = final_st.get("results") or []
            ok_all = bool(res_list) and all(bool((r.get("result") or {}).get("success", False)) for r in res_list) and (
                final_st.get("reason") == "completed"
            )
            return {
                "success": ok_all,
                "status": "completed" if ok_all else "failed", "task_id": my_epoch,
                "state": self.ctx.state,
                "sequence": final_st,
                "message": f"sequence_{final_st.get('reason', 'done')} ({final_st.get('completed', 0)}/{len(clean_steps)})",
            }

        thr = threading.Thread(
            target=self._run_sequence,
            args=(my_epoch, clean_steps, cancel_ev),
            daemon=True,
        )
        with self._seq_lock:
            self._seq_thread = thr
        thr.start()
        return {
            "success": True,
            "state": self.ctx.state,
            "total_steps": len(clean_steps),
            "status": "accepted", "task_id": my_epoch,
            "message": f"sequence_started ({len(clean_steps)} steps)",
        }

    def get_status_dict(self) -> Dict[str, Any]:
        link = self.link_monitor.snapshot()
        return {
            "state": self.ctx.state,
            "current_room_id": self.ctx.current_room_id,
            "current_poi_id": self.ctx.current_poi_id,
            "target_room_id": self.ctx.target_room_id,
            "target_pose_label": self.ctx.target_pose_label,
            "waypoint_remaining": len(self.ctx.waypoint_queue),
            "waypoint_total": self.ctx.waypoint_total,
            "waypoint_completed": self.ctx.waypoint_completed,
            "audience_level": self.ctx.audience_level,
            "interrupt_mode": self.interrupt_gate.mode.value,
            "brain_link_state": link.state.value,
            "brain_rtt_ms": link.last_rtt_ms,
            "active_backend": self.ctx.active_backend,
            "muted": self.ctx.muted,
            "paused": self.ctx.paused,
            "detail_message": self.ctx.detail_message,
            "tour_progress": {
                "active": bool(self.ctx.tour_auto_advance and len(self.ctx.tour_stops) > 0),
                "route_id": self.ctx.active_route_id,
                "route_name": self.ctx.active_route_name,
                "stop_index": int(self.ctx.tour_stop_index),
                "total_stops": len(self.ctx.tour_stops),
                "completed_stops": sum(1 for s in self.ctx.tour_stops if s.get("status") in ("done", "skipped")),
                "stops": [dict(s) for s in self.ctx.tour_stops],
            },
            "action_sequence": self.get_sequence_status(),
            "hal": self.hal.get_telemetry(),
        }
