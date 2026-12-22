"""Bridge between the Web Rescue Console, ROS 2 FSM (or standalone mock), and Brain Server."""

from __future__ import annotations

import json
import math
import os
import re
import sys
import threading
import time
from pathlib import Path
from typing import Any, Callable, Dict, Iterator, List, Optional

from .dialogue_store import DailyDialogueStore
from .http_client import (
    close_http_clients,
    http_get_bytes as _http_get_bytes,
    http_get_raw as _http_get_raw,
    http_post_json as _http_post_json,
    http_post_multipart as _http_post_multipart,
    http_post_ndjson as _http_post_ndjson,
    iter_post_ndjson as _iter_post_ndjson,
)
from .slam_monitor import SlamMonitor
from .bridge_agent_mixin import AgentBridgeMixin
from .bridge_scene_kb_mixin import SceneKbBridgeMixin
from .bridge_slam_mixin import SlamBridgeMixin
from .ros2_console_client import SHARED_HAL_TELEMETRY_KEYS, _Ros2ConsoleClient, _resolve_public_locator_url
from .voice_session import VoiceSession, check_audio_destination


def _resolve_root() -> Path:
    env_root = os.environ.get("AGIBOT_PROJECT_ROOT", "").strip()
    if env_root:
        return Path(env_root)
    here = Path(__file__).resolve()
    for parent in here.parents:
        if (parent / "config" / "floor_scene_graph.yaml").exists():
            return parent
    return Path.cwd()


_ROOT = _resolve_root()
for _p in (
    _ROOT / "ros2_ws" / "src" / "agibot_x2_hal",
    _ROOT / "ros2_ws" / "src" / "tour_guide_fsm",
):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from agibot_x2_hal.agent_voice_ctl import (
    read_builtin_voice_status as _read_builtin_voice_status,
    set_builtin_voice as _set_builtin_voice,
)
from agibot_x2_hal.aimdk_x2_hal import PRESET_EXPRESSIONS, get_preset_gestures
from agibot_x2_hal.mock_hal import MockX2HAL
from tour_guide_fsm.behavior_tree import TourGuideStateMachine
from tour_guide_fsm.scene_graph import DEFAULT_SCENE_GRAPH_PATH, FloorSceneGraph
from tour_guide_fsm.scene_manager import SceneManager

_FSM_SPEAKING_TOOLS = (
    "explain_device",
    "return_to_standby",
)
_LOCOMOTION_TOOL_NAMES = frozenset(
    {
        "move_relative",
        "turn_body",
        "approach_object",
        "navigate_to_room",
        "navigate_pose",
        "return_to_standby",
    }
)



class TourConsoleBridge(SlamBridgeMixin, SceneKbBridgeMixin, AgentBridgeMixin):
    """Mediates teacher rescue actions, multimodal testing, and ROS 2 / Brain Server link."""

    def __init__(
        self,
        scene_graph_path: Path = DEFAULT_SCENE_GRAPH_PATH,
        brain_server_url: str | None = None,
        bridge_mode: str | None = None,
        http_post_json: Any = None,
    ) -> None:
        self._injected_http_post_json = http_post_json
        resolved_root = _resolve_root()
        mgr_root = resolved_root
        if Path(scene_graph_path) != Path(DEFAULT_SCENE_GRAPH_PATH):
            p = Path(scene_graph_path)
            mgr_root = p.parent.parent if p.parent.name == "config" else (p.parent / ".scene_workspace")
        self.scene_manager = SceneManager(mgr_root, legacy_scene_path=Path(scene_graph_path))
        if Path(scene_graph_path) == Path(DEFAULT_SCENE_GRAPH_PATH):
            self.scene_graph_path = self.scene_manager.get_active_scene_path()
            self.scene_graph = self.scene_manager.load_scene_graph()
        else:
            self.scene_graph_path = Path(scene_graph_path)
            self.scene_graph = FloorSceneGraph.from_yaml(self.scene_graph_path)
        self.brain_server_url = (brain_server_url or os.environ.get("BRAIN_SERVER_URL", "http://127.0.0.1:8100")).rstrip("/")
        self.bridge_mode = (bridge_mode or os.environ.get("CONSOLE_BRIDGE_MODE", "standalone")).strip().lower()
        self.last_probe_detail: str = "not_probed"
        self._active_profile: str = "modular_bonsai_27b_nothink"
        self._brain_mode: str = ""

        self._standalone_lock = threading.RLock()
        self.hal = MockX2HAL()
        self.fsm = TourGuideStateMachine(hal=self.hal, scene_graph=self.scene_graph)
        self._dialogue_lock = threading.Lock()
        self.dialogue_store = DailyDialogueStore(mgr_root / "data" / "dialogue_history")
        loaded_items, loaded_seq = self.dialogue_store.load_today(max_items=300)
        self._dialogue_items: List[Dict[str, Any]] = loaded_items
        self._dialogue_seq: int = loaded_seq
        self._standalone_speech_idx: int = 0
        self._turn_seq_lock = threading.Lock()
        self.voice_session = VoiceSession(os.getenv('X2_WAKE_WORD', '灵犀'))
        self._active_turn_seq: int = 0
        self._suppress_fsm_speech_until: Dict[str, float] = {}
        self._sim_builtin_voice_enabled: bool = False
        self._vision_frames_available: bool = False
        self._vision_ring_len: int = 0
        self._vision_detector_ready: bool = False
        self._vision_frame_lock = threading.Lock()
        self._latest_vision_frame: Optional[Dict[str, Any]] = None
        self._web_search_enabled: bool = True
        self._default_weather_city: str = "珠海"
        self._task_mode: str = "tour"  # tour | inspection | general
        self._speaker_volume_cache: int = 70
        self._allow_barge_in: bool = os.environ.get("X2_ALLOW_BARGE_IN", "1").strip().lower() not in (
            "0",
            "false",
            "off",
            "no",
        )
        try:
            self._barge_in_min_rms: float = max(
                120.0,
                min(1200.0, float(os.environ.get("X2_BARGE_IN_MIN_RMS", "340") or "340")),
            )
        except (TypeError, ValueError):
            self._barge_in_min_rms = 340.0
        self._auto_speaking_gestures: bool = True
        self._tts_engine_mode: str = "cosyvoice_stream"
        self._unbounded_motion: bool = False
        onboard_loc = os.environ.get("ONBOARD_LOCATOR_URL", "").strip().rstrip("/") or ("http://127.0.0.1:8095" if self.bridge_mode == "ros2" else "")
        rotate_deg = int(float(os.environ.get("VISION_ROTATE_DEG", "180") or "180"))
        self.slam_monitor = SlamMonitor(
            _resolve_root(),
            onboard_locator_url=onboard_loc,
            vision_rotate_deg=rotate_deg,
        )
        self._ros: Optional[_Ros2ConsoleClient] = None
        if self.bridge_mode == "ros2":
            self._ros = _Ros2ConsoleClient(self.brain_server_url, on_speech=self._on_fsm_speech_event,
                                           on_playback=self.voice_session.playback)
            self.slam_monitor.attach_ros_node(self._ros.node)
        self.fsm.locate_object_fn = lambda q, prompt_en="": self.locate_object(q, prompt_en=prompt_en)  # type: ignore[attr-defined]
        _, parsed_dir = self._kb_dirs()
        self.fsm._kb_chunks_path = parsed_dir / "chunks.jsonl"
        self._init_agent_bridge_state()
        self._auto_load_active_map_on_startup()

    def _auto_load_active_map_on_startup(self) -> None:
        if os.environ.get("X2_AUTO_LOAD_ACTIVE_MAP", "1").strip().lower() in ("0", "false", "off", "no"):
            return
        active_map = str(getattr(self.scene_graph, "active_map_name", "") or "").strip()
        if not active_map:
            return
        try:
            sid = self.scene_manager.get_active_scene_id()
            maps_dir = self.scene_manager.get_scene_maps_dir(sid)
            if not (maps_dir / active_map / "map.png").is_file():
                return
            sp = getattr(self.scene_graph, "standby_point", None)
            standby_pose = (float(sp.x), float(sp.y), float(sp.yaw)) if sp is not None else None
            auto_reloc = os.environ.get("AUTO_START_LOCALIZATION", "true").strip().lower() in (
                "1",
                "true",
                "yes",
                "on",
            )
            sg_store = self.get_scene_graph_3d_store() if hasattr(self, "get_scene_graph_3d_store") else None
            self.slam_monitor.activate_map(
                active_map,
                maps_dir,
                initial_pose=standby_pose,
                auto_start_reloc=auto_reloc,
                scene_graph_3d_store=sg_store,
            )
        except Exception:
            pass
        self.ensure_default_local_odom_async()

    def _start_interaction_turn(self) -> int:
        with self._turn_seq_lock:
            self._active_turn_seq += 1
            return self._active_turn_seq

    def _is_turn_current(self, turn_seq: Optional[int]) -> bool:
        if turn_seq is None:
            return True
        lock = getattr(self, "_turn_seq_lock", None)
        if lock is None:
            return True
        with lock:
            return int(turn_seq) == int(self._active_turn_seq)

    def _append_dialogue_item(self, role: str, text: str, source: str = "chat", **extra: Any) -> Dict[str, Any]:
        with self._dialogue_lock:
            self._dialogue_seq += 1
            item: Dict[str, Any] = {
                "seq": self._dialogue_seq,
                "role": role,
                "text": text,
                "source": source,
                "timestamp_s": round(time.time(), 3),
                "date": self.dialogue_store.today_str(),
            }
            item.update(extra)
            self._dialogue_items.append(item)
            if len(self._dialogue_items) > 300:
                self._dialogue_items = self._dialogue_items[-300:]
            persisted = dict(item)
        try:
            self.dialogue_store.append(persisted, date_str=str(persisted.get("date") or ""))
        except Exception:
            pass
        return dict(item)

    def _mark_explain_suppression(self, tool_calls: List[Dict[str, Any]]) -> None:
        now = time.time()
        with self._dialogue_lock:
            for tc in tool_calls:
                name = str(tc.get("name", ""))
                if name == "explain_device":
                    args = dict(tc.get("arguments") or {})
                    poi_id = str(args.get("poi_id", "")).strip()
                    if poi_id:
                        self._suppress_fsm_speech_until[poi_id] = now + 5.0
                    self._suppress_fsm_speech_until["__explain__"] = now + 5.0
                elif name == "return_to_standby":
                    self._suppress_fsm_speech_until["__return__"] = now + 5.0

    def _on_fsm_speech_event(self, event: Dict[str, Any]) -> None:
        text = str(event.get("text", "")).strip()
        if not text:
            return
        poi_id = str(event.get("poi_id", "")).strip()
        state = str(event.get("state", "")).strip()
        now = time.time()
        with self._dialogue_lock:
            expired = [k for k, ts in self._suppress_fsm_speech_until.items() if ts < now]
            for k in expired:
                self._suppress_fsm_speech_until.pop(k, None)
            if state == "EXPLAINING":
                if poi_id and poi_id in self._suppress_fsm_speech_until:
                    self._suppress_fsm_speech_until.pop(poi_id, None)
                    self._suppress_fsm_speech_until.pop("__explain__", None)
                    return
                if "__explain__" in self._suppress_fsm_speech_until:
                    self._suppress_fsm_speech_until.pop("__explain__", None)
                    return
            elif state == "RETURNING" and "__return__" in self._suppress_fsm_speech_until:
                self._suppress_fsm_speech_until.pop("__return__", None)
                return

        self._append_dialogue_item(
            role="assistant",
            text=text,
            source="fsm",
            room_id=str(event.get("room_id", "")),
            poi_id=poi_id,
            state=state,
            gesture_id=str(event.get("gesture_id", "")),
            expression_id=str(event.get("expression_id", "")),
            audience_level=str(event.get("audience_level", "")),
            detail_message=str(event.get("detail_message", "")),
            grounded=True,
            confidence=1.0,
        )

    def _drain_standalone_speech(self) -> None:
        if self._ros is not None:
            return
        with self._standalone_lock:
            total = len(self.hal.speech_history)
            if total <= self._standalone_speech_idx:
                return
            ctx = self.fsm.ctx
            room_id = str(ctx.current_room_id or ctx.target_room_id or "")
            poi_id = str(ctx.current_poi_id or ctx.target_poi_id or "")
            for idx in range(self._standalone_speech_idx, total):
                req = self.hal.speech_history[idx]
                self._on_fsm_speech_event(
                    {
                        "text": req.text,
                        "gesture_id": req.gesture_id,
                        "expression_id": req.expression_id,
                        "state": str(ctx.state),
                        "room_id": room_id,
                        "poi_id": poi_id,
                        "audience_level": str(ctx.audience_level),
                        "detail_message": str(ctx.detail_message),
                    }
                )
            self._standalone_speech_idx = total

    def get_dialogue(self, since_seq: int = 0, date_str: str = "") -> Dict[str, Any]:
        target_date = str(date_str or "").strip()
        if target_date and target_date != self.dialogue_store.today_str():
            items = self.dialogue_store.load_items(target_date, since_seq=since_seq, limit=500)
            latest = max((int(it.get("seq") or 0) for it in items), default=0)
            return {
                "items": items,
                "latest_seq": latest,
                "date": target_date,
                "is_today": False,
            }
        self._drain_standalone_speech()
        with self._dialogue_lock:
            items = [dict(it) for it in self._dialogue_items if int(it.get("seq") or 0) > since_seq]
            return {
                "items": items,
                "latest_seq": self._dialogue_seq,
                "date": self.dialogue_store.today_str(),
                "is_today": True,
            }

    def list_dialogue_dates(self) -> Dict[str, Any]:
        return {
            "today": self.dialogue_store.today_str(),
            "dates": self.dialogue_store.list_dates(),
        }

    def clear_dialogue(self, date_str: str = "", delete_all: bool = False) -> Dict[str, Any]:
        self._drain_standalone_speech()
        today = self.dialogue_store.today_str()
        if delete_all:
            deleted_files = self.dialogue_store.delete_all()
            with self._dialogue_lock:
                self._dialogue_items.clear()
                self._suppress_fsm_speech_until.clear()
                return {"cleared": True, "deleted_all": True, "deleted_files": deleted_files, "latest_seq": self._dialogue_seq}
        target_date = str(date_str or today).strip() or today
        deleted = self.dialogue_store.delete_date(target_date)
        with self._dialogue_lock:
            if target_date == today:
                self._dialogue_items.clear()
                self._suppress_fsm_speech_until.clear()
            return {"cleared": True, "date": target_date, "deleted_file": deleted, "latest_seq": self._dialogue_seq}

    def probe_brain_health(self, timeout_s: float = 1.5) -> Dict[str, Any]:
        if self._ros is not None:
            return self._ros.probe_and_publish_heartbeat(timeout_s=timeout_s)

        now_ts = time.time()
        try:
            t0 = time.perf_counter()
            status_code, payload = _http_get_raw(f"{self.brain_server_url}/health", timeout_s=timeout_s)
            rtt_ms = round((time.perf_counter() - t0) * 1000.0, 2)
            ok = (status_code == 200) and bool(payload.get("healthy", True))
            if status_code == 200:
                if payload.get("active_profile"):
                    self._active_profile = str(payload["active_profile"])
                self._brain_mode = str(payload.get("mode", "ok"))
                vs = payload.get("vision_sampler") or {}
                ring_len = int(vs.get("ring_buffer_len", 0)) if isinstance(vs, dict) else 0
                self._vision_ring_len = ring_len
                self._vision_frames_available = ring_len > 0
                vd = payload.get("vision_detector") or {}
                self._vision_detector_ready = bool(vd.get("ready", False)) if isinstance(vd, dict) else False
                if "web_search_enabled" in payload:
                    self._web_search_enabled = bool(payload["web_search_enabled"])
                if payload.get("default_weather_city"):
                    self._default_weather_city = str(payload["default_weather_city"])
            else:
                self._brain_mode = "offline"
            degraded_reason = str(payload.get("degraded_reason") or payload.get("mode") or "") if isinstance(payload, dict) else ""
            reason_str = "" if ok else (degraded_reason if status_code == 200 else f"http_{status_code}")
            self.fsm.link_monitor.record_heartbeat(now_ts, ok, rtt_ms=rtt_ms, reason=reason_str)
            self.last_probe_detail = "ok" if ok else reason_str
            return {"reachable": ok, "rtt_ms": rtt_ms, "payload": payload}
        except Exception as exc:
            self._brain_mode = "offline"
            self.fsm.link_monitor.record_heartbeat(now_ts, False, rtt_ms=0.0, reason=type(exc).__name__)
            self.last_probe_detail = str(exc)
            return {"reachable": False, "rtt_ms": 0.0, "error": str(exc)}

    def _get_brain_json(self, path: str, fallback: Dict[str, Any], *, timeout_s: float = 3.0) -> Dict[str, Any]:
        try:
            code, data = _http_get_raw(f"{self.brain_server_url}{path}", timeout_s=timeout_s)
            if code == 200 and isinstance(data, dict):
                return data
        except Exception:
            pass
        return fallback

    def _attach_scene_metadata(self, st: Dict[str, Any]) -> Dict[str, Any]:
        st["active_scene_id"] = str(getattr(self.scene_graph, "scene_id", "") or self.scene_manager.get_active_scene_id())
        st["active_scene_name"] = str(getattr(self.scene_graph, "floor_name", "") or "")
        st["map_source"] = str(getattr(self.scene_graph, "map_source", "svg_18f") or "svg_18f")
        st["active_map_name"] = str(getattr(self.scene_graph, "active_map_name", "") or "")
        st["block_mic_when_paused"] = True
        st["task_mode"] = self._task_mode
        if st.get("speaker_volume") is not None:
            try:
                self._speaker_volume_cache = max(0, min(100, int(st["speaker_volume"])))
            except (TypeError, ValueError):
                pass
        else:
            st["speaker_volume"] = self._speaker_volume_cache
        for key, attr in (("unbounded_motion", "_unbounded_motion"), ("auto_speaking_gestures", "_auto_speaking_gestures")):
            if st.get(key) is not None:
                setattr(self, attr, bool(st[key]))
            else:
                st[key] = getattr(self, attr)
        st["motion_max_dx_m"] = float(st.get("motion_max_dx_m") or (15.0 if st["unbounded_motion"] else 1.0))
        if st.get("tts_engine_mode") in ("cosyvoice_stream", "hybrid_fast", "onboard_tts"):
            self._tts_engine_mode = str(st["tts_engine_mode"])
        else:
            st["tts_engine_mode"] = self._tts_engine_mode
        st["allow_barge_in"] = self._allow_barge_in
        st["barge_in_min_rms"] = self._barge_in_min_rms
        st["voice_session"] = self.voice_session.status()
        nav2_health_path = _resolve_root() / "logs" / "nav2_health.json"
        if nav2_health_path.is_file():
            try:
                nh = json.loads(nav2_health_path.read_text(encoding="utf-8"))
                st["nav2_health"] = nh if isinstance(nh, dict) else {"available": False, "ready": False, "reason": "nav2_health_malformed"}
            except Exception as exc:
                st["nav2_health"] = {"available": False, "ready": False, "reason": f"nav2_health_read_error:{exc}"}
        else:
            st["nav2_health"] = {"available": False, "ready": False, "reason": "nav2_not_started"}
        return st

    def get_status(self) -> Dict[str, Any]:
        if self._ros is not None:
            st = self._ros.get_status()
            # NEVER overwrite live SLAM pose with HAL (0,0,0) zero-pose on real X2!
            pose = st.get("robot_pose")
            if isinstance(pose, dict) and "x" in pose and "y" in pose:
                px = float(pose["x"])
                py = float(pose["y"])
                pyaw = float(pose.get("yaw", 0.0))
                non_zero = abs(px) > 1e-4 or abs(py) > 1e-4 or abs(pyaw) > 1e-4
                if non_zero and not self.slam_monitor._session_engine and not self.slam_monitor.has_active_slam_odom():
                    self.slam_monitor.record_pose(px, py, pyaw)
            with self._dialogue_lock:
                st["latest_dialogue_seq"] = self._dialogue_seq
            return self._attach_scene_metadata(st)
        with self._standalone_lock:
            self._drain_standalone_speech()
            st = self.fsm.get_status_dict()
            hal_info = dict(st.get("hal") or {})
            for k in SHARED_HAL_TELEMETRY_KEYS:
                if k in hal_info and hal_info[k] is not None:
                    st[k] = hal_info[k]
            if st.get("robot_pose") is None and hal_info.get("pose") is not None:
                st["robot_pose"] = hal_info["pose"]
            pose = st.get("robot_pose")
            if isinstance(pose, dict) and "x" in pose and "y" in pose:
                self.slam_monitor.record_pose(float(pose["x"]), float(pose["y"]), float(pose.get("yaw", 0.0)))
            if st.get("head_yaw_rad") is not None:
                self.slam_monitor.record_head_yaw(float(st["head_yaw_rad"]))
            if st.get("state") not in ("NAVIGATING", "RETURNING"):
                st["target_room_id"] = ""
        for k, attr in (
            ("active_profile", "_active_profile"), ("brain_mode", "_brain_mode"),
            ("vision_frames_available", "_vision_frames_available"), ("vision_ring_len", "_vision_ring_len"),
            ("vision_detector_ready", "_vision_detector_ready"), ("web_search_enabled", "_web_search_enabled"),
            ("default_weather_city", "_default_weather_city"),
        ):
            st[k] = getattr(self, attr)
        st.update({
            "bridge_mode": "standalone",
            "brain_server_url": self.brain_server_url,
            "last_probe_detail": self.last_probe_detail,
            "hal_backend": str(hal_info.get("backend") or "mock_x2_hal"),
            "is_real_robot": False,
            "builtin_voice_enabled": self._sim_builtin_voice_enabled,
            "agent_run_mode": "normal" if self._sim_builtin_voice_enabled else "only_voice",
            "agent_effective_run_mode": "normal" if self._sim_builtin_voice_enabled else "only_voice",
        })
        with self._dialogue_lock:
            st["latest_dialogue_seq"] = self._dialogue_seq
        self._ensure_agent_state()
        with self._agent_lock:
            st["autonomy_level"] = self._agent_policy.get("autonomy_level", "L1_VISUAL_APPROACH")
            st["require_confirm_for_nav"] = bool(self._agent_policy.get("require_confirm_for_nav", False))
            st["active_agent_task"] = dict(self._active_agent_task) if self._active_agent_task else None
        return self._attach_scene_metadata(st)

    def get_robot_telemetry_snapshot(self) -> Dict[str, Any]:
        snap: Dict[str, Any] = dict(self.get_status())
        src = self._ros._hal_telemetry if self._ros is not None else self.hal.get_telemetry()
        snap.update({k: v for k, v in src.items() if v is not None})
        pub_loc = _resolve_public_locator_url()
        if pub_loc:
            snap["locator_url"] = pub_loc
        try:
            sg = getattr(self, "scene_graph", None)
            snap["scene_id"] = str(getattr(sg, "scene_id", "") or "")
            snap["scene_devices_count"] = len(getattr(sg, "devices", {}) or {})
            rev = str(getattr(self, "_scene_rev", "") or "")
            if not rev and hasattr(self, "scene_graph_path"):
                from .bridge_scene_kb_mixin import _compute_scene_rev

                rev = self._scene_rev = _compute_scene_rev(self.scene_graph_path)
            snap["scene_rev"] = rev
        except Exception:
            pass
        try:
            objs = self.slam_monitor.object_discovery.list_objects(include_thumbnails=False)
            if objs:
                snap["discovered_objects_summary"] = [
                    {"label": str(o.get("label") or ""), "color_cn": str(o.get("color_cn") or ""),
                     "x": round(float(o.get("world_x", 0.0)), 2), "y": round(float(o.get("world_y", 0.0)), 2)}
                    for o in objs[:25]
                ]
        except Exception:
            pass
        return snap

    def list_rooms_and_pois(self) -> Dict[str, Any]:
        def _pose_d(p: Any) -> Dict[str, Any]:
            return {"x": p.x, "y": p.y, "yaw": p.yaw}

        rooms: List[Dict[str, Any]] = []
        for rid in sorted(self.scene_graph.rooms.keys()):
            room = self.scene_graph.rooms[rid]
            devs = [
                {
                    "poi_id": d.poi_id, "name": d.name, "room_id": d.room_id, "movable": d.movable,
                    "aliases": d.aliases, "visual_desc": getattr(d, "visual_desc", ""),
                    "reference_images": list(getattr(d, "reference_images", []) or []),
                    "standoff_distance_m": d.standoff_distance_m, "gesture_cue": d.gesture_cue,
                    "expression_cue": d.expression_cue, "pose": _pose_d(d.pose),
                    "footprint_bounds": d.footprint_bounds, "footprint_polygon": d.footprint_polygon,
                    "arrival_tolerance_m": d.arrival_tolerance_m,
                }
                for d in self.scene_graph.get_devices_in_room(rid)
            ]
            rooms.append({
                "room_id": rid, "name": room.name, "zone": room.zone, "summary": room.summary,
                "door_check_required": room.door_check_required,
                "door_waypoint": _pose_d(room.door_waypoint), "entry_anchor": _pose_d(room.entry_anchor),
                "polygon": list(getattr(room, "polygon", []) or []), "devices": devs,
            })
        return {
            "scene_id": getattr(self.scene_graph, "scene_id", self.scene_manager.get_active_scene_id()),
            "floor_name": self.scene_graph.floor_name, "description": getattr(self.scene_graph, "description", ""),
            "map_source": getattr(self.scene_graph, "map_source", "svg_18f"),
            "active_map_name": getattr(self.scene_graph, "active_map_name", ""),
            "standby_point": _pose_d(self.scene_graph.standby_point),
            "welcome_point": _pose_d(self.scene_graph.welcome_point),
            "rooms": rooms, "routes": self.scene_graph.routes,
            "custom_routes": list(getattr(self.scene_graph, "custom_routes", []) or []),
            "map_calibration": dict(getattr(self.scene_graph, "world_to_map", {}) or {}),
        }

    def _sync_brain_backend_best_effort(self, *, offline: bool) -> None:
        backend = "offline_fallback" if offline else "local_omni"
        try:
            _http_post_json(
                f"{self.brain_server_url}/v1/backend/switch",
                payload={"backend": backend},
                timeout_s=2.5,
            )
        except Exception:
            pass

    _ROS_NO_SETTLE_SLEEP_CMDS = frozenset(
        {
            "move_relative", "turn_body", "play_gesture", "set_expression",
            "set_volume", "stop_motion", "teleop_vel", "teleop_stop",
            "cancel_nav", "set_unbounded_motion", "set_auto_speaking_gestures",
            "set_tts_engine_mode", "speak_onboard_tts",
        }
    )

    @staticmethod
    def _parse_cmd_json(raw: str, expect_list: bool = False) -> Any:
        data = json.loads(raw) if raw else ([] if expect_list else {})
        if expect_list and not isinstance(data, list):
            raise ValueError("steps must be a JSON array")
        return data

    def _exec_standalone_command(
        self, cmd: str, command: str, room_id: str, poi_id: str, audience_level: str, interrupt_mode: str, enabled: Optional[bool]
    ) -> Dict[str, Any]:
        simple_dispatch = {
            "start_welcome": lambda: self.fsm.start_welcome_tour(route_name=poi_id or ""),
            "pause": self.fsm.pause_tour,
            "resume": self.fsm.resume_tour,
            "skip_stop": self.fsm.skip_tour_stop,
            "next_stop": self.fsm.skip_tour_stop,
            "jump_room": lambda: self.fsm.navigate_to_room(room_id, poi_id),
            "navigate_to_room": lambda: self.fsm.navigate_to_room(room_id, poi_id),
            "explain_poi": lambda: self.fsm.explain_device(poi_id, audience_level or None),
            "explain_device": lambda: self.fsm.explain_device(poi_id, audience_level or None),
            "return_standby": self.fsm.return_to_standby,
            "mute": lambda: self.fsm.set_muted(True if enabled is None else bool(enabled)),
            "unmute": lambda: self.fsm.set_muted(False),
            "audience_level": lambda: self.fsm.switch_audience_level(audience_level),
            "set_audience_level": lambda: self.fsm.switch_audience_level(audience_level),
            "interrupt_mode": lambda: self.fsm.switch_interrupt_mode(interrupt_mode),
            "set_interrupt_mode": lambda: self.fsm.switch_interrupt_mode(interrupt_mode),
            "stop_motion": lambda: self.fsm.stop_motion("web_console_stop"),
            "set_locomotion_enabled": lambda: self.fsm.set_locomotion_enabled(bool(enabled)),
            "set_gestures_enabled": lambda: self.fsm.set_gestures_enabled(bool(enabled)),
            "cancel_nav": self.fsm.cancel_navigation,
            "teleop_stop": self.fsm.stop_teleop,
        }
        handler = simple_dispatch.get(cmd)
        if handler is not None:
            return handler()
        st_cur = self.fsm.ctx.state
        if cmd == "set_volume":
            try:
                vol_val = int(round(float(poi_id or audience_level or self._speaker_volume_cache)))
                res = self.fsm.set_speaker_volume(vol_val)
                self._speaker_volume_cache = int(res.get("volume", vol_val))
                return res
            except (TypeError, ValueError) as exc:
                return {"success": False, "state": st_cur, "message": f"invalid volume: {exc}"}
        if cmd == "offline_fallback":
            offline_flag = True if enabled is None else bool(enabled)
            res = self.fsm.force_offline_fallback(offline_flag)
            self._sync_brain_backend_best_effort(offline=offline_flag)
            return res
        if cmd == "play_gesture":
            ok = self.hal.play_gesture(poi_id or "present_right_open", force_interrupt=True, explicit=True)
            reason = "" if ok else str(self.hal.get_telemetry().get("last_gesture_reject_reason") or "gesture_rejected")
            return {"success": ok, "state": st_cur, "message": "gesture_triggered" if ok else f"gesture_rejected:{reason}"}
        if cmd == "set_expression":
            ok = self.hal.set_head_expression(poi_id or "happy")
            return {"success": ok, "state": st_cur, "message": "expression_triggered" if ok else "expression_rejected"}
        if cmd in ("stop_speaking", "suppress_speak", "step", "estop", "clear_estop"):
            if cmd == "stop_speaking":
                self.hal.stop_speaking()
                return {"success": True, "state": st_cur, "message": "speech_stopped"}
            if cmd == "suppress_speak":
                if hasattr(self.hal, "suppress_next_speak"):
                    self.hal.suppress_next_speak(8.0)
                return {"success": True, "state": st_cur, "message": "speak_suppressed"}
            if cmd == "step":
                self.fsm.tick(dt_s=1.0)
                return {"success": True, "state": self.fsm.ctx.state, "message": "stepped_1s"}
            if cmd == "estop":
                self.hal.emergency_stop("web_console_estop")
                self.fsm.tick(dt_s=0.1)
                return {"success": True, "state": self.fsm.ctx.state, "message": "estop_engaged"}
            res = self.fsm.clear_emergency_stop()
            self.fsm.tick(dt_s=0.1)
            return res
        if cmd in ("set_unbounded_motion", "set_auto_speaking_gestures", "set_tts_engine_mode"):
            if cmd == "set_unbounded_motion":
                res = self.fsm.set_unbounded_motion(bool(enabled))
                if res.get("success"):
                    self._unbounded_motion = bool(enabled)
                return res
            if cmd == "set_auto_speaking_gestures":
                res = self.fsm.set_auto_speaking_gestures(bool(enabled))
                if res.get("success"):
                    self._auto_speaking_gestures = bool(enabled)
                return res
            mode = str(poi_id or audience_level or "cosyvoice_stream").strip().lower()
            res = self.fsm.set_tts_engine_mode(mode)
            if res.get("success"):
                self._tts_engine_mode = str(res.get("tts_engine_mode") or mode)
            return res
        if cmd == "speak_onboard_tts":
            txt = str(poi_id or "").strip()
            if not txt:
                return {"success": False, "state": st_cur, "message": "empty_text"}
            from agibot_x2_hal.base_hal import SpeechRequest  # type: ignore

            self.hal.speak(SpeechRequest(text=txt))
            return {"success": True, "state": st_cur, "message": "onboard_tts_dispatched"}
        if cmd in ("turn_body", "move_relative", "approach_object", "navigate_pose", "execute_sequence", "waypoint_mission", "teleop_vel"):
            try:
                p = self._parse_cmd_json(poi_id, expect_list=(cmd == "execute_sequence"))
                if cmd == "turn_body":
                    return self.fsm.turn_body(float(p.get("angle_deg", 0.0)))
                if cmd == "move_relative":
                    return self.fsm.move_relative(float(p.get("dx_m", 0.0)), float(p.get("dy_m", 0.0)))
                if cmd == "approach_object":
                    return self.fsm.approach_object(
                        object_name=str(p.get("object_name", "")),
                        prompt_en=str(p.get("prompt_en", "")),
                        stop_distance_m=float(p.get("stop_distance_m", 1.0)),
                        locate_result=p.get("locate_result"),
                    )
                if cmd == "navigate_pose":
                    return self.fsm.navigate_to_pose(
                        x=float(p.get("x", 0.0)), y=float(p.get("y", 0.0)), yaw=float(p.get("yaw", 0.0)),
                        label=str(p.get("label", "")), path_points=p.get("path_points"),
                    )
                if cmd == "execute_sequence":
                    return self.fsm.start_action_sequence(p, blocking=False)
                if cmd == "waypoint_mission":
                    return self.fsm.cancel_navigation() if str(p.get("action", "start") or "start").strip().lower() == "stop" else self.fsm.start_waypoint_mission(p.get("waypoints") or [])
                return self.fsm.teleop_velocity(
                    vx=float(p.get("vx", 0.0)), vy=float(p.get("vy", 0.0)), wz=float(p.get("wz", 0.0)), timeout_s=float(p.get("timeout_s", 0.4)),
                )
            except (ValueError, TypeError, json.JSONDecodeError) as exc:
                return {"success": False, "state": st_cur, "message": f"invalid {cmd} args: {exc}"}
        return {"success": False, "state": st_cur, "message": f"Unknown command: {command}"}

    def execute_command(
        self,
        command: str,
        room_id: str = "",
        poi_id: str = "",
        audience_level: str = "",
        interrupt_mode: str = "",
        enabled: Optional[bool] = None,
    ) -> Dict[str, Any]:
        cmd = command.strip().lower()
        if cmd in ("stop_motion", "stop_speaking", "estop", "pause") or (cmd == "mute" and enabled is not False):
            # Invalidate any in-flight Brain->robot streaming/fallback TTS turn atomically
            self._start_interaction_turn()
        if cmd == "estop":
            self._on_estop_agent_guard()
        if self._ros is not None:
            ros_cmd = "unmute" if (cmd == "mute" and enabled is False) else cmd
            backend_override = ""
            if cmd == "offline_fallback":
                backend_override = "offline_fallback" if (True if enabled is None else bool(enabled)) else "local_omni"
            elif cmd in ("set_locomotion_enabled", "set_gestures_enabled", "set_unbounded_motion", "set_auto_speaking_gestures"):
                backend_override = "true" if bool(enabled) else "false"
            elif cmd == "set_tts_engine_mode":
                backend_override = str(poi_id or audience_level or "cosyvoice_stream").strip().lower()
            if cmd in ("move_relative", "turn_body", "approach_object"):
                self._ensure_local_odom_for_relative_motion()
            res = self._ros.call_execute_command(
                command=ros_cmd, room_id=room_id, poi_id=poi_id,
                audience_level=audience_level, interrupt_mode=interrupt_mode, backend_override=backend_override,
            )
            if res.get("success"):
                if cmd == "set_unbounded_motion":
                    self._unbounded_motion = bool(enabled)
                elif cmd == "set_auto_speaking_gestures":
                    self._auto_speaking_gestures = bool(enabled)
                elif cmd == "set_tts_engine_mode" and backend_override in ("cosyvoice_stream", "hybrid_fast", "onboard_tts"):
                    self._tts_engine_mode = backend_override
            if cmd == "offline_fallback":
                self._sync_brain_backend_best_effort(offline=(True if enabled is None else bool(enabled)))
            if cmd not in self._ROS_NO_SETTLE_SLEEP_CMDS:
                time.sleep(0.25)
            return {"result": res, "status": self.get_status()}

        with self._standalone_lock:
            res = self._exec_standalone_command(cmd, command, room_id, poi_id, audience_level, interrupt_mode, enabled)
        return {"result": res, "status": self.get_status()}

    @staticmethod
    def _expand_prompt_en_for_query(query: str, prompt_en: str = "") -> str:
        clean_en = str(prompt_en or "").strip()
        q = str(query or "").strip()
        if not q:
            return clean_en
        try:
            from brain_server.vision_detector import expand_object_prompts  # type: ignore

            prompts_en, _ = expand_object_prompts(q, prompt_en=clean_en)
            if prompts_en:
                return ", ".join(prompts_en[:6])
        except Exception:
            pass
        if clean_en:
            return clean_en
        # Standalone fallback when brain_server isn't on sys.path: reuse shared config/object_lexicon.json
        from .object_discovery import _extract_color_from_text, load_shared_object_lexicon

        c_en, _ = _extract_color_from_text(q)
        cn_prompts = dict(load_shared_object_lexicon().get("cn_to_en_object_prompts") or {})
        q_low = q.lower()
        for cn_key in sorted(cn_prompts.keys(), key=len, reverse=True):
            if cn_key in q_low:
                en_list = [str(x) for x in (cn_prompts.get(cn_key) or []) if str(x).strip()]
                if en_list:
                    head = en_list[0]
                    return f"{c_en} {head}, {', '.join(en_list[:3])}" if (c_en and c_en not in head) else ", ".join(en_list[:3])
        return q

    def resolve_semantic_navigation_target(self, query: str, stop_distance_m: float = 0.9) -> Optional[Dict[str, Any]]:
        """3-tier target resolver (works with open_vocab OFF):
        L1a: calibrated SceneGraph POIs -> L1b: 3D discovered objects -> L2: KB/Room entry anchor (+ visual align).
        """
        q = str(query or "").strip()
        if not q:
            return None
        q_low = q.lower()
        candidates = []

        # L1a) Calibrated formal POIs in SceneGraph (ignore uncalibrated (0,0,0) origins unless unique)
        sg = getattr(self, "scene_graph", None)
        if sg is not None and getattr(sg, "devices", None):
            for dev in sg.devices.values():
                d_name = str(getattr(dev, "name", "") or "").strip()
                d_id = str(getattr(dev, "poi_id", "") or "").strip()
                aliases = [str(a).lower() for a in getattr(dev, 'aliases', ()) if a]
                pose = getattr(dev, "pose", None)
                if pose is None:
                    continue
                px, py, pyaw = float(getattr(pose, "x", 0.0)), float(getattr(pose, "y", 0.0)), float(getattr(pose, "yaw", 0.0))
                if abs(px) < 1e-4 and abs(py) < 1e-4 and len(sg.devices) > 1:
                    continue
                names = [d_id.lower(), d_name.lower(), *aliases]
                exact = q_low in names
                if exact or (len(q_low) >= 2 and any(len(a) >= 2 and (a in q_low or q_low in a) for a in names)):
                    candidates.append({
                        'exact': exact,
                        'calibrated': bool(dev.footprint_bounds),
                        "source": "scene_poi",
                        "x": round(px, 3),
                        "y": round(py, 3),
                        "yaw": round(pyaw, 3),
                        "label": d_name,
                        "poi_id": d_id,
                        "room_id": str(getattr(dev, "room_id", "") or ""),
                    })
        if candidates:
            matches = [c for c in candidates if c["exact"]] or candidates
            return matches[0] if len(matches) == 1 else {
                "source": "ambiguous",
                "message": "您指的是哪一台？" + "、".join(f"{c['room_id']} 的{c['label']}" for c in matches[:4]),
            }
        if self.slam_monitor.object_discovery.match_semantic_target(q) is not None:
            return {"source": "estimate", "message": "只有图像估距，尚未标定可用站位。"}

        # L2) Knowledge base / room anchor fallback -> navigate to room then run on-demand RGB-D alignment
        kb_hit = self._search_kb_room_for_object(q)
        if kb_hit is not None:
            return {
                "source": "kb_room_anchor",
                "x": round(float(kb_hit["x"]), 3), "y": round(float(kb_hit["y"]), 3), "yaw": round(float(kb_hit["yaw"]), 3),
                "label": kb_hit["matched_label"], "room_id": kb_hit["room_id"], "room_name": kb_hit["room_name"],
                "post_arrival_visual_align": True, "target_query": q,
            }
        return None

    def _prepare_approach_step(self, args: Dict[str, Any]) -> Dict[str, Any]:
        """Resolve an approach_object tool call via L1 (semantic A*), L2 (room A* + arrival RGB-D), or L3 (live RGB-D)."""
        obj_name = str(args.get("object_name", "")).strip()
        stop_d = float(args.get("stop_distance_m", 1.0))
        prompt_en = self._expand_prompt_en_for_query(obj_name, str(args.get("prompt_en", "")).strip())
        if not bool(args.get("visual_only", False)):
            sem = self.resolve_semantic_navigation_target(obj_name, stop_distance_m=stop_d)
            if sem is not None:
                if sem['source'] in ('estimate', 'ambiguous'):
                    return {'kind': 'rejected', 'message': sem['message']}
                if self._ros is not None:
                    if not sem.get('calibrated'):
                        return {'kind': 'rejected', 'message': '目标尚无已确认的讲解站位。'}
                    return {'kind': 'approved_poi', 'semantic': sem, 'step': {'name': 'navigate_to_room',
                            'arguments': {'room_id': sem['room_id'], 'poi_id': sem['poi_id']}}}
                plan = self.slam_monitor.plan_global_path(float(sem["x"]), float(sem["y"]))
                nav_args: Dict[str, Any] = {
                    "x": float(sem["x"]),
                    "y": float(sem["y"]),
                    "yaw": float(sem["yaw"]),
                    "label": f"{sem['label']} ({sem['source']})",
                }
                if plan.get("success") and plan.get("path"):
                    nav_args["path_points"] = plan["path"]
                if sem.get("post_arrival_visual_align"):
                    vis_step = {
                        "name": "approach_object",
                        "arguments": {
                            "object_name": obj_name,
                            "prompt_en": prompt_en,
                            "stop_distance_m": stop_d,
                            "visual_only": True,
                        },
                    }
                    return {
                        "kind": "room_then_visual",
                        "step": {"name": "navigate_pose", "arguments": nav_args},
                        "steps": [{"name": "navigate_pose", "arguments": nav_args}, vis_step],
                        "semantic": sem,
                    }
                return {"kind": "semantic_nav", "step": {"name": "navigate_pose", "arguments": nav_args}, "semantic": sem}
        loc_res = self.locate_object(obj_name, prompt_en=prompt_en)
        return {
            "kind": "rgbd_approach",
            "step": {
                "name": "approach_object",
                "arguments": {
                    "object_name": obj_name,
                    "prompt_en": prompt_en,
                    "stop_distance_m": stop_d,
                    "locate_result": loc_res,
                },
            },
            "locate_result": loc_res,
        }

    def _execute_approach_object_dual_path(self, args: Dict[str, Any]) -> Dict[str, Any]:
        prep = self._prepare_approach_step(args)
        if prep['kind'] == 'rejected':
            return {'success': False, 'message': prep['message']}
        if prep['kind'] == 'approved_poi':
            return self.execute_command('navigate_to_room', **prep['step']['arguments'])['result']
        if prep["kind"] == "room_then_visual":
            sem = prep["semantic"]
            steps = prep["steps"]
            if self._ros is not None:
                seq_res = self.execute_command("execute_sequence", poi_id=json.dumps(steps, ensure_ascii=False))["result"]
            else:
                with self._standalone_lock:
                    seq_res = self.fsm.start_action_sequence(steps, blocking=False)
            return {
                "success": bool(seq_res.get("success", False)),
                "state": seq_res.get("state", ""),
                "mode": "kb_room_then_visual",
                "semantic_target": sem,
                "steps_count": len(steps),
                'message': seq_res.get('message') or ('已受理' if seq_res.get('success') else '导航未受理'),
            }
        if prep["kind"] == "semantic_nav":
            sem = prep["semantic"]
            nav_args = prep["step"]["arguments"]
            res = self.navigate_to_pose(
                x=float(nav_args["x"]),
                y=float(nav_args["y"]),
                yaw=float(nav_args["yaw"]),
                label=str(nav_args.get("label", "")),
            )
            inner = res.get("result") if isinstance(res.get("result"), dict) else res
            return {
                "success": bool(inner.get("success", False)),
                "state": inner.get("state", ""),
                "mode": sem["source"],
                "semantic_target": sem,
                "planned_path": res.get("planned_path") if isinstance(res, dict) else [],
                'message': inner.get('message') or ('已受理' if inner.get('success') else '导航未受理'),
            }
        step_args = prep["step"]["arguments"]
        if self._ros is not None:
            return self.execute_command("approach_object", poi_id=json.dumps(step_args, ensure_ascii=False))["result"]
        with self._standalone_lock:
            return self.fsm.approach_object(
                object_name=str(step_args.get("object_name", "")),
                stop_distance_m=float(step_args.get("stop_distance_m", 1.0)),
                prompt_en=str(step_args.get("prompt_en", "")),
                locate_result=step_args.get("locate_result"),
            )

    def _ensure_local_odom_for_relative_motion(self) -> None:
        """Start local FAST-LIO2 odometry if idle on real hardware so relative moves do not fail with stale /odom."""
        mon = getattr(self, "slam_monitor", None)
        if self._ros is None or mon is None or getattr(mon, "_mapping_active", False) or mon.bag_player.is_playing():
            return
        try:
            if bool(self._ros.get_status().get("odom_valid")):
                return
            eng_active = mon.engine_manager.status(ros_attached=True).get("active")
            if eng_active == "official":
                mon.engine_manager.stop_localization(ros_attached=True)
                eng_active = "none"
            if eng_active not in ("none", "fast_lio"):
                return
            if not mon.engine_manager.ensure_started("fast_lio", ros_attached=True, fresh_mapping=False).get("success"):
                return
            with mon._lock:
                if not mon._session_engine:
                    mon._reset_odom("fast_lio")
            deadline = time.monotonic() + 6.0
            while time.monotonic() < deadline and not bool(self._ros.get_status().get("odom_valid")):
                time.sleep(0.2)
        except Exception:
            return

    def _dispatch_tool_calls(self, tool_calls: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        if any(tc.get('name') == 'stop_motion' for tc in tool_calls):
            stop = self.execute_command('stop_motion')['result']
            return [{**tc, 'result': stop if tc.get('name') == 'stop_motion' else {
                'success': False, 'status': 'rejected', 'message': '已取消：停止指令优先',
            }} for tc in tool_calls]
        if self._ros is not None and any(
            str(tc.get("name", "")) in ("turn_body", "move_relative", "approach_object")
            for tc in tool_calls
        ):
            self._ensure_local_odom_for_relative_motion()
        results: List[Dict[str, Any]] = []
        seq_capable = {
            "turn_body",
            "move_relative",
            "approach_object",
            "navigate_to_room",
            "navigate_pose",
            "return_to_standby",
            "play_gesture",
            "set_expression",
            "set_volume",
        }
        motion_trigger_names = {"turn_body", "move_relative", "approach_object", "navigate_to_room", "navigate_pose", "return_to_standby"}
        # Enable ordered sequential execution whenever there are >=2 actions including any motion/nav OR >=2 gestures
        seq_candidates = [tc for tc in tool_calls if str(tc.get("name", "")) in seq_capable]
        has_motion = any(str(tc.get("name", "")) in motion_trigger_names for tc in seq_candidates)
        gesture_cnt = sum(1 for tc in seq_candidates if str(tc.get("name", "")) == "play_gesture")
        use_sequence_queue = len(seq_candidates) >= 2 and (has_motion or gesture_cnt >= 2)

        if use_sequence_queue:
            seq_steps: List[Dict[str, Any]] = []
            seq_indices: List[int] = []
            prepared_approach: Dict[int, Dict[str, Any]] = {}
            for idx, tc in enumerate(tool_calls):
                name = str(tc.get("name", ""))
                args = dict(tc.get("arguments") or {})
                if name in seq_capable:
                    seq_indices.append(idx)
                    if name == "approach_object":
                        prep = self._prepare_approach_step(args)
                        if prep['kind'] == 'rejected':
                            return [{**item, 'result': {'success': False, 'message': prep['message']}} for item in tool_calls]
                        prepared_approach[idx] = prep
                        if prep["kind"] == "room_then_visual":
                            seq_steps.extend(prep["steps"])
                        else:
                            seq_steps.append(prep["step"])
                    elif name == "set_volume":
                        cur = int(self.get_speaker_volume().get("volume", 70))
                        if args.get("volume") is not None:
                            tv = int(round(float(args["volume"])))
                        elif args.get("delta") is not None:
                            tv = int(round(cur + float(args["delta"])))
                        else:
                            tv = cur
                        seq_steps.append({"name": "set_volume", "arguments": {"volume": max(0, min(100, tv))}})
                    else:
                        seq_steps.append({"name": name, "arguments": args})

            if self._ros is not None:
                seq_res = self.execute_command("execute_sequence", poi_id=json.dumps(seq_steps, ensure_ascii=False))["result"]
            else:
                with self._standalone_lock:
                    seq_res = self.fsm.start_action_sequence(seq_steps, blocking=False)

            seq_idx_set = set(seq_indices)
            for idx, tc in enumerate(tool_calls):
                name = str(tc.get("name", ""))
                args = dict(tc.get("arguments") or {})
                if idx in seq_idx_set:
                    item_res = dict(seq_res)
                    if idx in prepared_approach and prepared_approach[idx]["kind"] in ("semantic_nav", "room_then_visual"):
                        item_res["mode"] = prepared_approach[idx]["semantic"]["source"]
                        item_res["semantic_target"] = prepared_approach[idx]["semantic"]
                    results.append({"name": name, "arguments": args, "result": item_res})
                    continue
                single = self._dispatch_single_tool(name, args)
                results.append({"name": name, "arguments": args, "result": single})
            return results

        for tc in tool_calls:
            name = str(tc.get("name", ""))
            args = dict(tc.get("arguments") or {})
            r = self._dispatch_single_tool(name, args)
            results.append({"name": name, "arguments": args, "result": r})
        return results

    def _dispatch_single_tool(self, name: str, args: Dict[str, Any]) -> Dict[str, Any]:
        if name == "approach_object":
            return self._execute_approach_object_dual_path(args)
        if name == "locate_object":
            obj_name = str(args.get("object_name", "")).strip()
            prompt_en = self._expand_prompt_en_for_query(obj_name, str(args.get("prompt_en", "")).strip())
            loc_res = self.locate_object(obj_name, prompt_en=prompt_en)
            return {
                "success": bool(loc_res.get("found", False)),
                "state": self.get_status().get("state", ""),
                "message": str(loc_res.get("summary_cn") or "locate_object_executed"),
                "locate_result": loc_res,
            }
        if self._ros is None:
            with self._standalone_lock:
                return self.fsm.handle_tool_call(name, args)
        simple_cmd_map = {
            "navigate_to_room": lambda: self.execute_command("navigate_to_room", room_id=str(args.get("room_id", "")), poi_id=str(args.get("poi_id", "")))["result"],
            "explain_device": lambda: self.execute_command("explain_device", poi_id=str(args.get("poi_id", "")), audience_level=str(args.get("audience_level", "")))["result"],
            "pause_tour": lambda: self.execute_command("pause")["result"],
            "resume_tour": lambda: self.execute_command("resume")["result"],
            "return_to_standby": lambda: self.execute_command("return_standby")["result"],
            "switch_audience_level": lambda: self.execute_command("set_audience_level", audience_level=str(args.get("audience_level", "standard")))["result"],
            "play_gesture": lambda: self.execute_command("play_gesture", poi_id=str(args.get("gesture_id", "present_right_open")))["result"],
            "set_expression": lambda: self.execute_command("set_expression", poi_id=str(args.get("expression_id", "happy")))["result"],
            "stop_motion": lambda: self.execute_command("stop_motion")["result"],
            "turn_body": lambda: self.execute_command("turn_body", poi_id=json.dumps({"angle_deg": float(args.get("angle_deg", 0.0))}))["result"],
        }
        fn = simple_cmd_map.get(name)
        if fn is not None:
            return fn()
        if name == "move_relative":
            from tour_guide_fsm.behavior_tree import _parse_move_relative_args

            dx_v, dy_v = _parse_move_relative_args(args)
            return self.execute_command("move_relative", poi_id=json.dumps({"dx_m": dx_v, "dy_m": dy_v}))["result"]
        if name == "set_volume":
            cur = int(self.get_speaker_volume().get("volume", 70))
            if args.get("volume") is not None:
                tv = int(round(float(args["volume"])))
            elif args.get("delta") is not None:
                tv = int(round(cur + float(args["delta"])))
            else:
                tv = cur
            return self.set_speaker_volume(tv)
        if name == "get_robot_status":
            return {"success": True, "state": self.get_status().get("state", ""), "message": "telemetry_snapshot", "telemetry": self.get_robot_telemetry_snapshot()}
        if name in ("get_weather", "web_search"):
            return {"success": True, "state": self.get_status().get("state", ""), "message": f"{name}_executed_by_brain"}
        return {"success": False, "message": f"Unknown tool_call: {name}"}

    def _apply_action_cue(self, cue: Dict[str, Any], turn_id: str = "") -> None:
        if not isinstance(cue, dict):
            return
        exp_id = str(cue.get("expression_id", "") or "").strip()
        gest_id = str(cue.get("gesture_id", "") or "").strip()
        if not exp_id and not gest_id:
            return
        if self._ros is not None:
            self._ros.publish_action_cue(expression_id=exp_id, gesture_id=gest_id, turn_id=turn_id)
            return
        with self._standalone_lock:
            if exp_id:
                self.hal.set_head_expression(exp_id)
            if gest_id:
                self.hal.play_gesture(gest_id, force_interrupt=True, explicit=True)

    def locate_object(
        self,
        object_name: str,
        conf_thresh: float = 0.25,
        image_b64: str = "",
        prompt_en: str = "",
    ) -> Dict[str, Any]:
        query = str(object_name or "").strip()
        if not query:
            return {"found": False, "query": query, "summary_cn": "请提供需要定位的物体名称。"}
        locator_url = os.environ.get("ONBOARD_LOCATOR_URL", "").strip().rstrip("/")
        if not locator_url and self._ros is not None:
            locator_url = "http://127.0.0.1:8095"
        if locator_url:
            try:
                loc_body: Dict[str, Any] = {"object_name": query, "conf_thresh": float(conf_thresh)}
                if prompt_en:
                    loc_body["prompt_en"] = prompt_en
                return _http_post_json(
                    f"{locator_url}/locate",
                    payload=loc_body,
                    timeout_s=9.0,
                )
            except Exception:
                pass
        return {"found": False, "query": query, "reason": "onboard_locator_unavailable",
                "summary_cn": f"当前机载定位服务不可用，暂时无法定位「{query}」。"}

    def submit_vision_frame(
        self,
        image_b64: str,
        is_hd: bool = False,
        trigger_boost: bool = False,
        reason: str = "browser_stream",
    ) -> Dict[str, Any]:
        st = self.get_status()
        now_ts = time.time()
        frame_id = f"web_{int(now_ts * 1000)}"
        payload = {
            "frame_id": frame_id,
            "is_hd": is_hd,
            "image_b64": image_b64,
            "room_id": str(st.get("current_room_id") or st.get("target_room_id") or ""),
            "reason": reason,
            "trigger_boost": trigger_boost,
        }
        if image_b64:
            self.slam_monitor.set_fallback_camera_b64(image_b64)
            with self._vision_frame_lock:
                self._latest_vision_frame = {
                    "available": True, "image_b64": image_b64, "frame_id": frame_id,
                    "timestamp_s": now_ts, "is_hd": bool(is_hd), "fps": 1.0,
                    "ring_buffer_len": 1, "source": "console_cache",
                }
        post_fn = getattr(self, "_injected_http_post_json", None) or _http_post_json
        return post_fn(f"{self.brain_server_url}/v1/vision/frame", payload=payload, timeout_s=5.0)

    def get_latest_vision_frame(self, source: str = "rgb_front") -> Dict[str, Any]:
        req_source = str(source or "rgb_front").strip().lower() or "rgb_front"
        cam_snap = self.slam_monitor.get_camera_snapshot(req_source)
        if cam_snap.get("available") and cam_snap.get("image_b64"):
            return cam_snap
        empty = {
            "available": False, "image_b64": "", "frame_id": "", "camera_id": req_source,
            "source": req_source, "timestamp_s": None, "age_s": None, "fps": 0.0, "ring_buffer_len": 0,
        }
        if self._ros is not None:
            locator_url = os.environ.get("ONBOARD_LOCATOR_URL", "").strip().rstrip("/") or "http://127.0.0.1:8095"
            try:
                code, body = _http_get_raw(f"{locator_url}/latest_frame?source={req_source}", timeout_s=0.8)
                if code == 200 and body.get("available") and body.get("image_b64"):
                    for k, v in (("frame_id", f"onboard_{req_source}"), ("camera_id", req_source), ("source", req_source), ("is_hd", True)):
                        body.setdefault(k, v)
                    return body
            except Exception:
                pass
            return empty
        try:
            code, body = _http_get_raw(f"{self.brain_server_url}/v1/vision/latest?source={req_source}", timeout_s=1.2)
            if code == 200 and body.get("available") and body.get("image_b64"):
                return body
        except Exception:
            pass
        with self._vision_frame_lock:
            if self._latest_vision_frame and self._latest_vision_frame.get("image_b64"):
                snap = dict(self._latest_vision_frame)
                snap.setdefault("camera_id", req_source)
                ts_val = snap.get("timestamp_s")
                snap["age_s"] = round(max(0.0, time.time() - float(ts_val)), 2) if ts_val is not None else None
                return snap
        return empty

    def _new_stream_state(self, turn_seq: int, tts_engine_mode: str) -> Dict[str, Any]:
        return {
            "turn_seq": int(turn_seq),
            "streamed_audio_chunks": 0,
            "ever_sent_audio": False,
            "turn_action_cue_applied": False,
            "suppress_speaking_gesture": False,
            "partial_text_parts": [],
            "tts_engine_mode": tts_engine_mode,
            "hybrid_decided_cosy": False,
            "hybrid_buffered_chunks": [],
        }

    def _speak_reply_on_robot_async(
        self,
        reply_text: str,
        *,
        default_expression: str = "happy",
        turn_id: str = "",
        turn_seq: Optional[int] = None,
        suppress_gesture: bool = False,
    ) -> None:
        if self._ros is None or not reply_text.strip():
            return
        eff_turn_id = turn_id or f"txt_{int(time.time() * 1000)}"

        def _worker() -> None:
            def _alive() -> bool:
                if self._ros is None or not self._is_turn_current(turn_seq):
                    return False
                st_now = self.get_status()
                return not bool(st_now.get("muted")) and not bool(st_now.get("paused"))

            def _on_chunk(item: Dict[str, Any]) -> None:
                b64 = str(item.get("wav_b64", "") or "")
                idx = int(item.get("index", 0))
                if b64 and _alive():
                    self._ros.publish_tts_audio(  # type: ignore[union-attr]
                        b64,
                        expression_id=default_expression if idx == 0 else "",
                        turn_id=eff_turn_id,
                        chunk_index=idx,
                        replace=(idx == 0),
                        suppress_gesture=suppress_gesture,
                    )

            try:
                _http_post_ndjson(
                    f"{self.brain_server_url}/v1/tts/stream",
                    on_item=_on_chunk,
                    payload={"text": reply_text, "stream": True},
                    timeout_s=60.0,
                )
            except Exception:
                try:
                    tts = self.synthesize_tts(reply_text, stream=True)
                    b64 = str(tts.get("tts_audio_b64", "") or "")
                    if b64 and _alive():
                        self._ros.publish_tts_audio(  # type: ignore[union-attr]
                            b64,
                            expression_id=default_expression,
                            turn_id=eff_turn_id,
                            chunk_index=0,
                            replace=True,
                            suppress_gesture=suppress_gesture,
                        )
                except Exception:
                    return

        threading.Thread(target=_worker, daemon=True).start()

    def _resolve_attach_frames(
        self,
        st: Dict[str, Any],
        attach_recent_frames: Optional[bool],
        image_b64: str = "",
    ) -> bool:
        if image_b64:
            return True
        if attach_recent_frames is not None:
            return bool(attach_recent_frames)
        return bool(st.get("is_real_robot") or st.get("vision_frames_available"))

    def _prepare_interaction_context(
        self,
        *,
        attach_recent_frames: Optional[bool],
        image_b64: str,
        enable_tts: bool,
        image_reason: str,
        audio_mode: bool = False,
    ) -> Dict[str, Any]:
        if image_b64:
            self.submit_vision_frame(image_b64, is_hd=True, trigger_boost=True, reason=image_reason)
            attach_recent_frames = True
        st = self.get_status()
        eff_attach = self._resolve_attach_frames(st, attach_recent_frames, image_b64=image_b64)
        room_id = str(st.get("current_room_id") or st.get("target_room_id") or "")
        poi_id = str(st.get("current_poi_id") or "")
        audience_level = str(st.get("audience_level") or "standard")
        if audio_mode:
            speak_on_robot = self._ros is not None and not st.get("muted")
        else:
            speak_on_robot = (
                self._ros is not None and not st.get("muted") and os.environ.get("X2_SPEAK_TEXT_REPLIES", "0") == "1"
            )
        tts_engine_mode = str(st.get("tts_engine_mode") or self._tts_engine_mode or "cosyvoice_stream").strip().lower()
        if tts_engine_mode not in ("cosyvoice_stream", "hybrid_fast", "onboard_tts"):
            tts_engine_mode = "cosyvoice_stream"
        # In onboard_tts mode during live voice turns, skip workstation CosyVoice2 so onboard PlayTts speaks in ~150ms.
        if audio_mode and speak_on_robot and tts_engine_mode == "onboard_tts":
            req_enable_tts = False
        elif not audio_mode and speak_on_robot and tts_engine_mode == "onboard_tts":
            req_enable_tts = bool(enable_tts)
        else:
            req_enable_tts = bool(enable_tts or speak_on_robot)
        return {
            "status": st,
            "attach_recent_frames": eff_attach,
            "explicit_attach_frames": True if image_b64 else attach_recent_frames,
            "room_id": room_id,
            "poi_id": poi_id,
            "audience_level": audience_level,
            "speak_on_robot": speak_on_robot,
            "tts_engine_mode": tts_engine_mode,
            "req_enable_tts": req_enable_tts,
            "telemetry": self.get_robot_telemetry_snapshot(),
        }

    def _emit_robot_tts_item(
        self,
        item: Dict[str, Any],
        *,
        stream_state: Dict[str, Any],
        force_replace: bool = False,
    ) -> None:
        b64 = str(item.get("wav_b64", "") or "")
        if not b64 or self._ros is None:
            return
        idx = int(item.get("index", 0))
        tid = str(item.get("turn_id", "") or "")
        force_rep = bool(force_replace or stream_state.pop("force_replace_next", False))
        self._ros.publish_tts_audio(
            b64,
            expression_id="" if stream_state.get("turn_action_cue_applied") else ("happy" if idx == 0 else ""),
            turn_id=tid,
            chunk_index=idx,
            replace=(idx == 0 or force_rep),
            suppress_gesture=bool(stream_state.get("suppress_speaking_gesture", False)),
        )
        stream_state["streamed_audio_chunks"] = int(stream_state.get("streamed_audio_chunks", 0)) + 1
        stream_state["ever_sent_audio"] = True

    def _should_suppress_fsm_speak(self, tcalls: List[Dict[str, Any]], status: Optional[Dict[str, Any]] = None) -> bool:
        if any(str(tc.get("name", "")) in _FSM_SPEAKING_TOOLS for tc in tcalls):
            return True
        if any(str(tc.get("name", "")) == "navigate_to_room" for tc in tcalls):
            st = status if status is not None else self.get_status()
            return not bool(st.get("enable_locomotion"))
        return False

    @staticmethod
    def _truncated_stream_resp(stream_state: Dict[str, Any], stream_error: str, *, with_transcript: bool = False) -> Dict[str, Any]:
        out: Dict[str, Any] = {
            "turn_id": "",
            "reply_text": "".join(stream_state["partial_text_parts"]),
            "grounded": True,
            "confidence": 0.0,
            "citations": [],
            "tool_calls": [],
            "metadata": {"stream_truncated": True, "error": stream_error},
            "latency_ms": 0.0,
        }
        if with_transcript:
            out["transcript"] = ""
        return out

    @staticmethod
    def _can_fallback_from_stream(brain_resp: Optional[Dict[str, Any]], stream_state: Dict[str, Any], is_current: bool) -> bool:
        return (
            brain_resp is None
            and not stream_state.get("ever_sent_audio")
            and stream_state["streamed_audio_chunks"] == 0
            and is_current
        )

    def _handle_stream_robot_item(
        self,
        item: Dict[str, Any],
        *,
        speak_on_robot: bool,
        stream_state: Dict[str, Any],
    ) -> None:
        turn_seq = stream_state.get("turn_seq")
        if turn_seq is not None and not self._is_turn_current(int(turn_seq)):
            return
        ev_type = item.get("type")
        if ev_type == "action_cue":
            self._apply_action_cue(item, turn_id=str(item.get("turn_id", "") or ""))
            stream_state["turn_action_cue_applied"] = True
            return
        if ev_type == "tool_calls":
            raw_tcs = [tc for tc in (item.get("tool_calls") or []) if isinstance(tc, dict)]
            if any(str(tc.get("name", "")) in _LOCOMOTION_TOOL_NAMES for tc in raw_tcs):
                stream_state["suppress_speaking_gesture"] = True
            if speak_on_robot and self._ros is not None and self._should_suppress_fsm_speak(raw_tcs):
                try:
                    self._ros.call_execute_command("suppress_speak", timeout_s=0.8)
                except Exception:
                    pass
            early_set = {
                "move_relative", "turn_body", "approach_object", "stop_motion",
                "play_gesture", "set_expression", "set_volume", "navigate_to_room",
            }
            concurrent_tcs = [tc for tc in raw_tcs if str(tc.get("name", "")) in early_set]
            if concurrent_tcs and not stream_state.get("early_tool_started"):
                stream_state["early_tool_started"] = True
                stream_state["early_tool_dispatched"] = list(concurrent_tcs)
                stream_state["early_tool_results"] = []

                def _run_early() -> None:
                    try:
                        if turn_seq is not None and not self._is_turn_current(int(turn_seq)):
                            return
                        stream_state["early_tool_results"] = self._dispatch_tool_calls(concurrent_tcs)
                    except Exception as exc:
                        stream_state["early_tool_results"] = [
                            {"name": str(tc.get("name", "")), "arguments": dict(tc.get("arguments") or {}), "result": {"success": False, "message": str(exc)}}
                            for tc in concurrent_tcs
                        ]

                t = threading.Thread(target=_run_early, daemon=True)
                stream_state["early_tool_thread"] = t
                t.start()
            return
        if ev_type == "text_delta":
            delta = str(item.get("delta", "") or item.get("text", "") or "")
            if delta:
                stream_state["partial_text_parts"].append(delta)
            return
        if ev_type == "audio_reset":
            stream_state["force_replace_next"] = True
            stream_state["streamed_audio_chunks"] = 0
            buf_list = stream_state.get("hybrid_buffered_chunks")
            if isinstance(buf_list, list):
                buf_list.clear()
            if speak_on_robot:
                try:
                    if self._ros is not None:
                        self._ros.call_execute_command("stop_speaking", timeout_s=1.0)
                    elif self.hal is not None:
                        self.hal.stop_speaking()
                except Exception:
                    pass
            return
        if ev_type != "audio_chunk":
            return
        tts_mode = str(stream_state.get("tts_engine_mode") or self._tts_engine_mode or "cosyvoice_stream")
        if tts_mode == "onboard_tts":
            return
        live_st = self.get_status()
        if not (speak_on_robot and self._ros is not None and not live_st.get("muted") and not live_st.get("paused")):
            return
        if tts_mode == "hybrid_fast" and not stream_state.get("hybrid_decided_cosy"):
            cur_len = len("".join(stream_state.get("partial_text_parts") or []))
            idx = int(item.get("index", 0))
            if cur_len <= 28 and idx == 0:
                stream_state.setdefault("hybrid_buffered_chunks", []).append(item)
                return
            stream_state["hybrid_decided_cosy"] = True
            for buffered in stream_state.pop("hybrid_buffered_chunks", []):
                self._emit_robot_tts_item(buffered, stream_state=stream_state)
        self._emit_robot_tts_item(item, stream_state=stream_state)

    def _finalize_interaction_turn(
        self,
        *,
        brain_resp: Dict[str, Any],
        ctx: Dict[str, Any],
        user_text: str,
        source: str,
        has_image: bool,
        streamed_audio_chunks: int,
        turn_action_cue_applied: bool,
        stream_state: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        seq = (stream_state or {}).get('turn_seq')
        if seq is not None and not self._is_turn_current(seq):
            return {'ignored': True, 'reason': 'superseded', 'tool_executions': [], 'status': self.get_status()}
        meta = dict(brain_resp.get("metadata") or {})
        if not turn_action_cue_applied and isinstance(meta.get("action_cue"), dict):
            self._apply_action_cue(meta["action_cue"], turn_id=str(brain_resp.get("turn_id", "") or ""))
            turn_action_cue_applied = True

        st = ctx["status"]
        room_id = ctx["room_id"]
        poi_id = ctx["poi_id"]
        audience_level = ctx["audience_level"]
        speak_on_robot = bool(ctx["speak_on_robot"])

        user_item = self._append_dialogue_item(
            role="user",
            text=user_text,
            source=source,
            has_image=has_image,
            room_id=room_id,
            poi_id=poi_id,
            audience_level=audience_level,
        )
        tcalls = list(brain_resp.get("tool_calls") or [])
        reply_text = str(brain_resp.get("reply_text", ""))
        self._mark_explain_suppression(tcalls)
        will_speak_robot = speak_on_robot and (
            streamed_audio_chunks > 0 or bool(brain_resp.get("tts_audio_b64")) or bool(reply_text.strip())
        )
        if self._ros is not None and not st.get("muted") and will_speak_robot and self._should_suppress_fsm_speak(tcalls, st):
            self._ros.call_execute_command("suppress_speak")
        early_results: List[Dict[str, Any]] = []
        remaining_tcalls = list(tcalls)
        if stream_state and stream_state.get("early_tool_started"):
            th = stream_state.get("early_tool_thread")
            if th is not None and hasattr(th, "join"):
                th.join(timeout=4.0)
            early_results = list(stream_state.get("early_tool_results") or [])
            dispatched_sigs = [
                (str(tc.get("name", "")), json.dumps(tc.get("arguments") or {}, sort_keys=True, ensure_ascii=False))
                for tc in (stream_state.get("early_tool_dispatched") or [])
            ]
            remaining_tcalls = [
                tc for tc in tcalls
                if (sig := (str(tc.get("name", "")), json.dumps(tc.get("arguments") or {}, sort_keys=True, ensure_ascii=False))) not in dispatched_sigs
                or (dispatched_sigs.remove(sig) and False)
            ]
        if seq is not None and not self._is_turn_current(seq):
            remaining_tcalls = []
        tool_results = early_results + (self._dispatch_tool_calls(remaining_tcalls) if remaining_tcalls else [])
        has_expr_tool = any(str(tc.get("name", "")) == "set_expression" for tc in tcalls)
        has_loco_tool = bool(stream_state and stream_state.get("suppress_speaking_gesture")) or any(
            str(tc.get("name", "")) in _LOCOMOTION_TOOL_NAMES for tc in tcalls
        )
        tts_mode = str(ctx.get("tts_engine_mode") or self._tts_engine_mode or "cosyvoice_stream")
        clean_reply = reply_text.strip()
        turn_seq = stream_state.get("turn_seq") if stream_state else None
        live_st = self.get_status()
        if speak_on_robot and self._ros is not None and streamed_audio_chunks > 0:
            self._ros.publish_tts_end(str(brain_resp.get("turn_id", "") or ""))
        if (
            speak_on_robot and self._ros is not None and not live_st.get("muted") and not live_st.get("paused")
            and self._is_turn_current(turn_seq) and streamed_audio_chunks == 0 and clean_reply
        ):
            fb_expr = "" if (turn_action_cue_applied or has_expr_tool) else "happy"
            use_onboard = tts_mode == "onboard_tts" or (tts_mode == "hybrid_fast" and len(clean_reply) <= 28)
            dispatched_ob = bool(use_onboard and self._ros.call_execute_command("speak_onboard_tts", poi_id=clean_reply, timeout_s=2.0).get("success", False))
            if not dispatched_ob:
                buffered_chunks = list(stream_state.pop("hybrid_buffered_chunks", [])) if stream_state else []
                fb_tid = str(brain_resp.get("turn_id") or f"fb_{turn_seq or int(time.time() * 1000)}")
                if buffered_chunks:
                    for buf_item in buffered_chunks:
                        self._emit_robot_tts_item(buf_item, stream_state=stream_state)
                elif brain_resp.get("tts_audio_b64"):
                    self._ros.publish_tts_audio(
                        str(brain_resp["tts_audio_b64"]), expression_id=fb_expr, turn_id=fb_tid,
                        chunk_index=0, replace=True, suppress_gesture=has_loco_tool,
                    )
                else:
                    self._speak_reply_on_robot_async(
                        clean_reply, default_expression=fb_expr, turn_id=fb_tid,
                        turn_seq=turn_seq, suppress_gesture=has_loco_tool,
                    )

        latency_raw = brain_resp.get("e2e_audio_ms", brain_resp.get("latency_ms", 0.0)) if source == "audio" else brain_resp.get("latency_ms", 0.0)
        assistant_item = self._append_dialogue_item(
            role="assistant", text=reply_text, source=source,
            grounded=bool(brain_resp.get("grounded", True)), confidence=float(brain_resp.get("confidence", 0.0)),
            citations=list(brain_resp.get("citations") or []), latency_ms=float(latency_raw),
            ttft_ms=meta.get("ttft_answer_ms"), tool_calls=tcalls, tool_executions=tool_results,
            has_audio=bool(brain_resp.get("tts_audio_b64") or streamed_audio_chunks > 0),
            mock_inference=bool(meta.get("mock_inference", False)),
            room_id=room_id, poi_id=poi_id, audience_level=audience_level,
        )
        return {"brain": brain_resp, "tool_executions": tool_results, "status": self.get_status(), "user_seq": user_item["seq"], "assistant_seq": assistant_item["seq"]}

    def _run_stream_turn(
        self,
        *,
        ctx: Dict[str, Any],
        stream_path: str,
        speak_on_robot: bool,
        ndjson_kwargs: Dict[str, Any],
        fallback_fn: Callable[[], Dict[str, Any]],
        with_transcript: bool = False,
    ) -> Tuple[Dict[str, Any], Dict[str, Any]]:
        turn_seq = self._start_interaction_turn()
        self._ensure_agent_state()
        stream_state = self._new_stream_state(turn_seq, str(ctx.get("tts_engine_mode", self._tts_engine_mode)))
        stream_error = ""
        brain_resp: Optional[Dict[str, Any]] = None
        if speak_on_robot:
            try:
                brain_resp = _http_post_ndjson(
                    f"{self.brain_server_url}{stream_path}",
                    on_item=lambda item: self._handle_stream_robot_item(
                        item, speak_on_robot=True, stream_state=stream_state
                    ),
                    **ndjson_kwargs,
                )
            except Exception as exc:
                stream_error = str(exc)
        if self._can_fallback_from_stream(brain_resp, stream_state, self._is_turn_current(turn_seq)):
            brain_resp = fallback_fn()
        elif brain_resp is None:
            brain_resp = self._truncated_stream_resp(stream_state, stream_error, with_transcript=with_transcript)
        return brain_resp, stream_state

    def interact_text(
        self,
        query_text: str,
        attach_recent_frames: Optional[bool] = None,
        image_b64: str = "",
        enable_tts: bool = False,
        *,
        onboard: bool = False,
    ) -> Dict[str, Any]:
        ctx = self._prepare_interaction_context(
            attach_recent_frames=attach_recent_frames, image_b64=image_b64,
            enable_tts=enable_tts, image_reason="text_visual_qa", audio_mode=onboard,
        )
        req_payload = {
            "query_text": query_text, "room_id": ctx["room_id"], "poi_id": ctx["poi_id"],
            "audience_level": ctx["audience_level"], "session_id": "voice_onboard" if onboard else "web_chat",
            "attach_recent_frames": ctx["explicit_attach_frames"], "enable_tts": ctx["req_enable_tts"],
            "robot_telemetry": ctx["telemetry"],
        }
        brain_resp, stream_state = self._run_stream_turn(
            ctx=ctx,
            stream_path="/v1/interact/stream",
            speak_on_robot=bool(ctx["speak_on_robot"]),
            ndjson_kwargs={"payload": req_payload, "timeout_s": 60.0},
            fallback_fn=lambda: _http_post_json(f"{self.brain_server_url}/v1/interact", payload=req_payload, timeout_s=60.0),
        )
        return self._finalize_interaction_turn(
            brain_resp=brain_resp, ctx=ctx, user_text=query_text,
            source="audio" if onboard else "chat", has_image=bool(image_b64),
            streamed_audio_chunks=stream_state["streamed_audio_chunks"],
            turn_action_cue_applied=stream_state["turn_action_cue_applied"], stream_state=stream_state,
        )

    def interact_audio(
        self,
        audio_bytes: bytes,
        filename: str = "input.wav",
        content_type: str = "audio/wav",
        attach_recent_frames: Optional[bool] = None,
        image_b64: str = "",
        enable_tts: bool = True,
        audio_source: str = "web_upload",
    ) -> Dict[str, Any]:
        check_audio_destination(self.brain_server_url)
        if str(audio_source or "").strip().lower() == "onboard_mic":
            st = self.get_status()
            if bool(st.get("muted")) or bool(st.get("paused")):
                return {"ignored": True, "reason": "muted" if st.get("muted") else "paused_block_mic", "transcript": "", "reply_text": "", "tool_executions": [], "status": st}
            asr = _http_post_multipart(f"{self.brain_server_url}/v1/audio/transcribe", files={"audio": (filename, audio_bytes, content_type)}, data={}, timeout_s=6.0)
            transcript = str(asr.get("text") or "")
            action, query = self.voice_session.admit(transcript)
            if action == "ignore":
                vs_now = self.voice_session.status()
                return {
                    "ignored": True, "reason": "waiting_for_wake", "transcript": "",
                    "wake_word": vs_now.get("wake_word", "灵犀"),
                    "wake_word_required": bool(vs_now.get("wake_word_required", False)),
                    "last_unwoken_hint": vs_now.get("last_unwoken_hint", ""), "tool_executions": [],
                }
            if action == "stop":
                self._start_interaction_turn()
                stop = self.execute_command("stop_motion")["result"]
                self.execute_command("stop_speaking")
                result: Dict[str, Any] = {"brain": {"reply_text": ""}, "tool_executions": [{"name": "stop_motion", "result": stop}]}
            elif action == "wake":
                if self._ros is not None:
                    self._speak_reply_on_robot_async("我在。", turn_seq=self._start_interaction_turn(), turn_id="wake", suppress_gesture=True)
                result = {"brain": {"reply_text": "我在。"}, "tool_executions": []}
            else:
                result = self.interact_text(query, attach_recent_frames, image_b64, enable_tts, onboard=True)
            result.setdefault("brain", {}).update(transcript=transcript, asr_ms=asr.get("asr_ms"), asr_engine=asr.get("engine"))
            return result
        ctx = self._prepare_interaction_context(
            attach_recent_frames=attach_recent_frames, image_b64=image_b64,
            enable_tts=enable_tts, image_reason="audio_visual_qa", audio_mode=True,
        )
        form_data = {
            "room_id": ctx["room_id"], "poi_id": ctx["poi_id"], "audience_level": ctx["audience_level"],
            "attach_recent_frames": "true" if ctx.get("explicit_attach_frames") is True else ("false" if ctx.get("explicit_attach_frames") is False else "auto"),
            "enable_tts": "true" if ctx["req_enable_tts"] else "false",
            "robot_telemetry_json": json.dumps(ctx["telemetry"], ensure_ascii=False),
        }
        files_arg = {"audio": (filename, audio_bytes, content_type)}
        brain_resp, stream_state = self._run_stream_turn(
            ctx=ctx,
            stream_path="/v1/audio/interact/stream",
            speak_on_robot=bool(ctx["speak_on_robot"]),
            ndjson_kwargs={"files": files_arg, "data": form_data, "timeout_s": 25.0},
            fallback_fn=lambda: _http_post_multipart(f"{self.brain_server_url}/v1/audio/interact", files=files_arg, data=form_data, timeout_s=25.0),
            with_transcript=True,
        )
        meta = dict(brain_resp.get("metadata") or {})
        transcript = str(brain_resp.get("transcript", ""))
        reply_text = str(brain_resp.get("reply_text", ""))
        if meta.get("empty_transcript") and not transcript.strip() and not reply_text.strip():
            return {"brain": brain_resp, "tool_executions": [], "status": self.get_status(), "user_seq": None, "assistant_seq": None}
        return self._finalize_interaction_turn(
            brain_resp=brain_resp, ctx=ctx, user_text=transcript or "（语音输入）",
            source="audio", has_image=bool(image_b64),
            streamed_audio_chunks=stream_state["streamed_audio_chunks"],
            turn_action_cue_applied=stream_state["turn_action_cue_applied"], stream_state=stream_state,
        )

    def synthesize_tts(self, text: str, stream: bool = True, **overrides: Any) -> Dict[str, Any]:
        payload: Dict[str, Any] = {"text": text, "stream": stream}
        for key in ("speed", "mode", "instruct_text", "prompt_wav"):
            val = overrides.get(key)
            if val is not None and val != "":
                payload[key] = val
        return _http_post_json(
            f"{self.brain_server_url}/v1/tts",
            payload=payload,
            timeout_s=60.0,
        )

    def stream_tts_ndjson(
        self,
        text: str,
        stream: bool = True,
        speak_on_robot: Optional[bool] = None,
        **overrides: Any,
    ) -> Iterator[bytes]:
        payload: Dict[str, Any] = {"text": text, "stream": stream}
        for key in ("speed", "mode", "instruct_text", "prompt_wav"):
            val = overrides.get(key)
            if val is not None and val != "":
                payload[key] = val
        st = self.get_status()
        default_robot_speak = os.environ.get("X2_SPEAK_TEXT_REPLIES", "0") == "1"
        should_speak_robot = (
            (default_robot_speak if speak_on_robot is None else bool(speak_on_robot))
            and self._ros is not None
            and not st.get("muted")
        )
        turn_id = f"tts_{int(time.time() * 1000)}"
        try:
            for item in _iter_post_ndjson(f"{self.brain_server_url}/v1/tts/stream", payload=payload, timeout_s=90.0):
                if should_speak_robot and item.get("type") == "audio_chunk":
                    b64 = str(item.get("wav_b64", "") or "")
                    idx = int(item.get("index", 0))
                    if b64 and self._ros is not None and not self.get_status().get("muted"):
                        self._ros.publish_tts_audio(
                            b64,
                            expression_id="happy" if idx == 0 else "",
                            turn_id=turn_id,
                            chunk_index=idx,
                            replace=(idx == 0),
                        )
                yield (json.dumps(item, ensure_ascii=False) + "\n").encode("utf-8")
        except Exception as exc:
            yield (json.dumps({"type": "error", "detail": str(exc)}, ensure_ascii=False) + "\n").encode("utf-8")

    def stream_interact_text_ndjson(
        self,
        query_text: str,
        attach_recent_frames: Optional[bool] = None,
        image_b64: str = "",
        enable_tts: bool = True,
        session_id: str = "default",
        enable_agent_loop: bool = False,
    ) -> Iterator[bytes]:
        ctx = self._prepare_interaction_context(
            attach_recent_frames=attach_recent_frames,
            image_b64=image_b64,
            enable_tts=enable_tts,
            image_reason="text_visual_qa",
            audio_mode=False,
        )
        speak_on_robot = bool(ctx["speak_on_robot"])
        req_payload = {
            "query_text": query_text,
            "room_id": ctx["room_id"],
            "poi_id": ctx["poi_id"],
            "audience_level": ctx["audience_level"],
            "session_id": session_id,
            "enable_agent_loop": bool(enable_agent_loop),
            "attach_recent_frames": ctx["explicit_attach_frames"],
            "enable_tts": ctx["req_enable_tts"],
            "robot_telemetry": ctx["telemetry"],
        }
        turn_seq = self._start_interaction_turn()
        self._ensure_agent_state()
        stream_state = self._new_stream_state(turn_seq, str(ctx.get("tts_engine_mode", self._tts_engine_mode)))
        stream_error = ""
        brain_resp: Optional[Dict[str, Any]] = None

        try:
            for item in _iter_post_ndjson(f"{self.brain_server_url}/v1/interact/stream", payload=req_payload, timeout_s=90.0):
                ev_type = item.get("type")
                self._handle_stream_robot_item(item, speak_on_robot=speak_on_robot, stream_state=stream_state)
                if ev_type in (
                    "action_cue", "tool_calls", "text_delta", "audio_chunk", "audio_reset",
                    "agent_plan", "agent_step", "mcp_tool_call", "vision_hit", "mcp_tool_result", "policy_gate",
                ):
                    if ev_type == "agent_plan":
                        with self._agent_lock:
                            self._active_agent_task = {"task_id": item.get("task_id"), "goal": item.get("goal"), "status": "running"}
                    elif ev_type == "agent_step":
                        with self._agent_lock:
                            if isinstance(self._active_agent_task, dict):
                                self._active_agent_task["current_step"] = item.get("step")
                                self._active_agent_task["thought_summary"] = item.get("thought_summary", "")
                    yield (json.dumps(item, ensure_ascii=False) + "\n").encode("utf-8")
                elif ev_type == "final":
                    with self._agent_lock:
                        self._active_agent_task = None
                    brain_resp = dict(item.get("response") or {})
        except Exception as exc:
            stream_error = str(exc)
            brain_resp = None

        if self._can_fallback_from_stream(brain_resp, stream_state, self._is_turn_current(turn_seq)):
            try:
                brain_resp = _http_post_json(f"{self.brain_server_url}/v1/interact", payload=req_payload, timeout_s=60.0)
            except Exception as exc:
                yield (json.dumps({"type": "error", "detail": str(exc)}, ensure_ascii=False) + "\n").encode("utf-8")
                return
        elif brain_resp is None:
            brain_resp = self._truncated_stream_resp(stream_state, stream_error)

        final_turn = self._finalize_interaction_turn(
            brain_resp=brain_resp,
            ctx=ctx,
            user_text=query_text,
            source="chat",
            has_image=bool(image_b64),
            streamed_audio_chunks=stream_state["streamed_audio_chunks"],
            turn_action_cue_applied=stream_state["turn_action_cue_applied"],
            stream_state=stream_state,
        )
        final_out = {"type": "final", **final_turn}
        yield (json.dumps(final_out, ensure_ascii=False) + "\n").encode("utf-8")

    def _local_tts_config_fallback(self) -> Dict[str, Any]:
        try:
            from brain_server.tts_normalizer import get_tts_style_state  # type: ignore

            return {**get_tts_style_state(), "source": "local_fallback"}
        except Exception:
            pass
        import yaml

        cfg_path = _ROOT / "config" / "tts_pronunciation.yaml"
        cfg: Dict[str, Any] = (yaml.safe_load(cfg_path.read_text(encoding="utf-8")) or {}) if cfg_path.exists() else {}
        style = dict(cfg.get("tts_style") or {})
        presets = [
            {
                "id": str(p["id"]).strip(),
                "label": str(p.get("label", p["id"])),
                "badge": str(p.get("badge", "")),
                "mode": str(p.get("mode", "instruct2")).strip().lower() or "instruct2",
                "prompt_wav": str(p.get("prompt_wav", "") or ""),
                "instruct_text": str(p.get("instruct_text", "") or "").replace("<|endofprompt|>", "").strip(),
                "description": str(p.get("description", "") or ""),
            }
            for p in (cfg.get("tts_presets") or [])
            if isinstance(p, dict) and p.get("id")
        ]
        try:
            speed = round(max(0.7, min(1.4, float(style.get("speed", 1.05)))), 2)
        except (TypeError, ValueError):
            speed = 1.05
        mode = str(style.get("mode", "instruct2")).strip().lower()
        return {
            "preset_id": str(style.get("preset_id", "") or "guide_warm"),
            "mode": mode if mode in ("instruct2", "zero_shot") else "instruct2",
            "instruct_text": str(style.get("instruct_text", "") or "").replace("<|endofprompt|>", "").strip(),
            "prompt_wav": str(style.get("prompt_wav", "") or ""),
            "speed": speed,
            "speed_min": 0.75, "speed_max": 1.35, "speed_step": 0.05,
            "presets": presets, "source": "local_fallback",
        }

    def get_tts_config(self) -> Dict[str, Any]:
        try:
            code, data = _http_get_raw(f"{self.brain_server_url}/v1/tts/config", timeout_s=5.0)
            if code == 200 and isinstance(data, dict) and "presets" in data:
                return data
        except Exception:
            pass
        return self._local_tts_config_fallback()

    def update_tts_config(self, payload: Dict[str, Any]) -> Dict[str, Any]:
        clean_payload: Dict[str, Any] = {}
        if payload.get("speed") is not None:
            try:
                spd = float(payload["speed"])
            except (TypeError, ValueError) as exc:
                raise ValueError(f"Invalid TTS speed: {payload.get('speed')}") from exc
            if not math.isfinite(spd) or spd < 0.7 or spd > 1.4:
                raise ValueError(f"TTS speed must be within [0.7, 1.4], got {payload.get('speed')}")
            clean_payload["speed"] = round(spd, 2)
        if payload.get("mode") is not None and payload.get("mode") != "":
            mode = str(payload["mode"]).strip().lower()
            if mode not in ("instruct2", "zero_shot"):
                raise ValueError(f"TTS mode must be 'instruct2' or 'zero_shot', got {mode!r}")
            clean_payload["mode"] = mode
        for key in ("preset_id", "instruct_text", "prompt_wav"):
            if payload.get(key) is not None:
                clean_payload[key] = str(payload[key])
        try:
            return _http_post_json(
                f"{self.brain_server_url}/v1/tts/config",
                payload=clean_payload,
                timeout_s=8.0,
            )
        except Exception as exc:
            resp = getattr(exc, "response", None)
            if resp is not None and getattr(resp, "status_code", None) == 400:
                detail = str(exc)
                try:
                    body = resp.json()
                    detail = str(body.get("detail") or detail)
                except Exception:
                    pass
                raise ValueError(detail) from exc
            raise

    def switch_brain_profile(self, backend: str = "local_omni", profile: str = "") -> Dict[str, Any]:
        out = _http_post_json(
            f"{self.brain_server_url}/v1/backend/switch",
            payload={"backend": backend},
            timeout_s=5.0,
        )
        eff_backend = str(out.get("active_backend") or backend).strip().lower()
        if profile and eff_backend == "local_omni":
            prof_out = _http_post_json(
                f"{self.brain_server_url}/v1/profile/switch",
                payload={"profile": profile},
                timeout_s=5.0,
            )
            out.update(prof_out)
        if out.get("active_profile"):
            self._active_profile = str(out["active_profile"])
            if self._ros is not None:
                with self._ros._lock:
                    self._ros._active_profile = self._active_profile
                    self._ros._latest_status["active_profile"] = self._active_profile
        offline_flag = eff_backend == "offline_fallback"
        if self._ros is not None:
            with self._ros._lock:
                self._ros._latest_status["active_backend"] = eff_backend
            try:
                self._ros.call_execute_command(
                    "offline_fallback",
                    backend_override=eff_backend if eff_backend in ("offline_fallback", "cloud_api", "local_omni") else "local_omni",
                )
            except Exception:
                pass
        else:
            with self._standalone_lock:
                self.fsm.force_offline_fallback(offline_flag, active_backend=eff_backend)
        out["status"] = self.get_status()
        return out

    def reload_rag(self) -> Dict[str, Any]:
        data = _http_post_json(f"{self.brain_server_url}/v1/rag/reload", payload=None, timeout_s=8.0)
        count = int(data.get("chunk_count", 0))
        return {
            "success": True,
            "chunk_count": count,
            "message": f"知识库已热重载（共 {count} 条片段）",
        }

    def get_web_search_config(self) -> Dict[str, Any]:
        data = self._get_brain_json(
            "/v1/web_search/config",
            {
                "enabled": self._web_search_enabled,
                "default_city": self._default_weather_city,
                "weather_timeout_s": 2.5,
                "search_timeout_s": 3.0,
                "source": "local_fallback",
            },
            timeout_s=3.0,
        )
        if data.get("source") != "local_fallback":
            self._web_search_enabled = bool(data.get("enabled", True))
            self._default_weather_city = str(data.get("default_city") or self._default_weather_city)
        return {**data, "status": self.get_status()}

    def update_web_search_config(
        self,
        *,
        enabled: Optional[bool] = None,
        default_city: Optional[str] = None,
    ) -> Dict[str, Any]:
        payload: Dict[str, Any] = {}
        if enabled is not None:
            payload["enabled"] = bool(enabled)
        if default_city is not None and str(default_city).strip():
            payload["default_city"] = str(default_city).strip()
        data = _http_post_json(f"{self.brain_server_url}/v1/web_search/config", payload=payload, timeout_s=5.0)
        self._web_search_enabled = bool(data.get("enabled", self._web_search_enabled))
        if data.get("default_city"):
            self._default_weather_city = str(data["default_city"])
        if self._ros is not None:
            with self._ros._lock:
                self._ros._web_search_enabled = self._web_search_enabled
                self._ros._default_weather_city = self._default_weather_city
                self._ros._latest_status["web_search_enabled"] = self._web_search_enabled
                self._ros._latest_status["default_weather_city"] = self._default_weather_city
        return {**data, "status": self.get_status()}

    def get_builtin_voice_status(self) -> Dict[str, Any]:
        st = self.get_status()
        if self._ros is not None:
            hw = _read_builtin_voice_status()
            if st.get("is_real_robot") or hw.get("supported"):
                return {**hw, "simulated": False, "status": st}
        sim_mode = "normal" if self._sim_builtin_voice_enabled else "only_voice"
        return {
            "supported": True,
            "simulated": True,
            "enabled": self._sim_builtin_voice_enabled,
            "configured_mode": sim_mode,
            "effective_mode": sim_mode,
            "omnis_run_mode": 1 if self._sim_builtin_voice_enabled else 2,
            "in_sync": True,
            "agent_reachable": False,
            "agent_pid": None,
            "agent_status": "Simulated",
            "status": st,
        }

    def set_builtin_voice(self, enabled: bool, force: bool = False) -> Dict[str, Any]:
        st = self.get_status()
        target_bool = bool(enabled)
        target_mode = "normal" if target_bool else "only_voice"
        if self._ros is not None:
            hw = _read_builtin_voice_status()
            if st.get("is_real_robot") or hw.get("supported"):
                ros_res = self._ros.call_execute_command(
                    "builtin_voice_on" if target_bool else "builtin_voice_off",
                    backend_override="force" if force else "",
                    timeout_s=4.0,
                )
                hw_after = _read_builtin_voice_status()
                if (ros_res.get("success") or hw_after.get("supported")) and (hw_after.get("supported") and not (not ros_res.get("success") and force)):
                    res = dict(hw_after)
                else:
                    res = _set_builtin_voice(enabled=target_bool, force_reload=bool(force))
                res.setdefault("success", bool(ros_res.get("success", False)) or bool(res.get("enabled") == target_bool))
                if ros_res.get("message") and not res.get("message"):
                    res["message"] = ros_res["message"]
                with self._ros._lock:
                    cfg_m = res.get("configured_mode") or target_mode
                    eff_m = res.get("effective_mode") or target_mode
                    b_en = bool(res.get("enabled", target_bool))
                    self._ros._hal_telemetry.update({"agent_run_mode": cfg_m, "agent_effective_run_mode": eff_m, "builtin_voice_enabled": b_en})
                    self._ros._latest_status.update({"agent_run_mode": cfg_m, "agent_effective_run_mode": eff_m, "builtin_voice_enabled": b_en})
                    if res.get("agent_pid") is not None:
                        self._ros._hal_telemetry["agent_pid"] = res.get("agent_pid")
                return {**res, "simulated": False, "status": self.get_status()}

        self._sim_builtin_voice_enabled = target_bool
        return {
            "success": True, "supported": True, "simulated": True, "reloaded": True, "enabled": target_bool,
            "configured_mode": target_mode, "effective_mode": target_mode, "omnis_run_mode": 1 if target_bool else 2,
            "in_sync": True, "agent_reachable": False, "agent_pid": None, "agent_status": "Simulated",
            "message": "仿真环境：已开启机器人自带语音交互（normal · 原厂助手）" if target_bool else "仿真环境：已关闭机器人自带语音交互（only_voice · 导览独占）",
            "status": self.get_status(),
        }


    def list_action_presets(self) -> Dict[str, Any]:
        st = self.get_status()
        return {
            "expressions": list(PRESET_EXPRESSIONS),
            "gestures": get_preset_gestures(),
            "enable_gestures": bool(st.get("enable_gestures", True)),
            "enable_locomotion": bool(st.get("enable_locomotion", True)),
            "motion_posture_ready": bool(st.get("motion_posture_ready", True)),
            "motion_block_reason": str(st.get("motion_block_reason") or ""),
        }

    def get_vision_config(self) -> Dict[str, Any]:
        return self._get_brain_json(
            "/v1/vision/config",
            {"multiview_mode": "all_3", "supported_modes": ["all_3", "front_only"], "offline": True},
            timeout_s=2.0,
        )

    def update_vision_config(self, multiview_mode: str) -> Dict[str, Any]:
        mode = str(multiview_mode or "").strip().lower()
        if mode not in ("all_3", "front_only"):
            raise ValueError("multiview_mode must be 'all_3' or 'front_only'")
        return _http_post_json(
            f"{self.brain_server_url}/v1/vision/config",
            payload={"multiview_mode": mode},
            timeout_s=3.0,
        )


    def get_speaker_volume(self) -> Dict[str, Any]:
        st = self.get_status()
        vol = int(st.get("speaker_volume", self._speaker_volume_cache))
        return {"volume": max(0, min(100, vol)), "muted": bool(st.get("muted", False))}

    def set_speaker_volume(self, volume: int) -> Dict[str, Any]:
        clamped = max(0, min(100, int(round(float(volume)))))
        self._speaker_volume_cache = clamped
        if self._ros is not None:
            out = self.execute_command("set_volume", poi_id=str(clamped))
            res = dict(out.get("result") or {})
            st = out.get("status")
        else:
            with self._standalone_lock:
                res = self.fsm.set_speaker_volume(clamped)
            st = self.get_status()
        return {
            "success": bool(res.get("success", True)),
            "volume": int(res.get("volume", clamped)),
            "muted": bool((st or {}).get("muted", False)),
            "message": str(res.get("message") or f"扬声器音量已调整至 {clamped}%"),
            "status": st,
        }

    def set_task_mode(self, mode: str) -> Dict[str, Any]:
        norm = str(mode or "tour").strip().lower()
        labels = {"tour": "导览讲解", "inspection": "自主巡检", "general": "通用作业"}
        if norm not in labels:
            raise ValueError("task_mode must be 'tour', 'inspection', or 'general'")
        self._task_mode = norm
        return {"success": True, "task_mode": norm, "message": f"已切换作业模式为「{labels[norm]}」", "status": self.get_status()}

    def set_unbounded_motion(self, unbounded: bool) -> Dict[str, Any]:
        flag = bool(unbounded)
        out = self.execute_command("set_unbounded_motion", enabled=flag)
        res = dict(out.get("result") or {})
        st = dict(out.get("status") or self.get_status())
        eff = bool(st.get("unbounded_motion", flag))
        self._unbounded_motion = eff
        default_msg = "已解除单次 1.0m 移动限距（支持 ≤15m，三向激光雷达避障与急停持续生效）" if eff else "已恢复默认 1.0m 安全限距模式"
        return {"success": bool(res.get("success", True)), "unbounded_motion": eff,
                "motion_max_dx_m": 15.0 if eff else 1.0, "message": str(res.get("message") or default_msg), "status": st}

    def get_audio_fluency_config(self) -> Dict[str, Any]:
        st, vs = self.get_status(), self.voice_session.status()
        return {
            "allow_barge_in": bool(st.get("allow_barge_in", self._allow_barge_in)),
            "barge_in_min_rms": float(st.get("barge_in_min_rms", self._barge_in_min_rms)),
            "auto_speaking_gestures": bool(st.get("auto_speaking_gestures", self._auto_speaking_gestures)),
            "tts_engine_mode": str(st.get("tts_engine_mode") or self._tts_engine_mode),
            "unbounded_motion": bool(st.get("unbounded_motion", self._unbounded_motion)),
            "motion_max_dx_m": float(st.get("motion_max_dx_m") or (15.0 if self._unbounded_motion else 1.0)),
            "wake_word_required": bool(vs.get("wake_word_required", False)),
            "wake_word": str(vs.get("wake_word") or "灵犀"),
            "supported_tts_modes": ["cosyvoice_stream", "hybrid_fast", "onboard_tts"],
            "status": st,
        }

    def configure_voice_wake(
        self,
        *,
        wake_word_required: Optional[bool] = None,
        wake_word: Optional[str] = None,
    ) -> Dict[str, Any]:
        vs = self.voice_session.configure(wake_word_required=wake_word_required, wake_word=wake_word)
        mode_label = f"需先说「{vs['wake_word']}」唤醒" if vs["wake_word_required"] else "免唤醒直通对话"
        return {
            "success": True, "voice_session": vs, "wake_word_required": bool(vs["wake_word_required"]),
            "wake_word": str(vs["wake_word"]), "message": f"机载语音已切换为：{mode_label}", "status": self.get_status(),
        }

    def update_audio_fluency_config(
        self,
        *,
        allow_barge_in: Optional[bool] = None,
        barge_in_min_rms: Optional[float] = None,
        auto_speaking_gestures: Optional[bool] = None,
        tts_engine_mode: Optional[str] = None,
        unbounded_motion: Optional[bool] = None,
        wake_word_required: Optional[bool] = None,
        wake_word: Optional[str] = None,
    ) -> Dict[str, Any]:
        notes: List[str] = []
        if wake_word_required is not None or wake_word is not None:
            vs = self.voice_session.configure(wake_word_required=wake_word_required, wake_word=wake_word)
            notes.append(f"唤醒模式={'需唤醒词(' + vs['wake_word'] + ')' if vs['wake_word_required'] else '免唤醒直通'}")
        if tts_engine_mode is not None:
            mode = str(tts_engine_mode).strip().lower()
            label_map = {
                "cosyvoice_stream": "CosyVoice2 流式",
                "hybrid_fast": "混合极速（短句机载+长文CosyVoice2）",
                "onboard_tts": "机载 PlayTts 直出",
            }
            if mode not in label_map:
                raise ValueError("tts_engine_mode must be 'cosyvoice_stream', 'hybrid_fast', or 'onboard_tts'")
            res = self.execute_command("set_tts_engine_mode", poi_id=mode)["result"]
            if not res.get("success", True):
                raise ValueError(str(res.get("message") or "failed to set tts_engine_mode"))
            self._tts_engine_mode = mode
            notes.append(f"TTS引擎={label_map[mode]}")
        for val, cmd_name, attr_name, msg_true, msg_false in (
            (auto_speaking_gestures, "set_auto_speaking_gestures", "_auto_speaking_gestures", "说话伴随动作=开", "说话伴随动作=关"),
            (unbounded_motion, "set_unbounded_motion", "_unbounded_motion", "单次移动=解除限距(≤15m·避障保护)", "单次移动=默认1.0m限距"),
        ):
            if val is not None:
                flag = bool(val)
                self.execute_command(cmd_name, enabled=flag)
                setattr(self, attr_name, flag)
                notes.append(msg_true if flag else msg_false)
        barge_changed = False
        if allow_barge_in is not None:
            self._allow_barge_in = bool(allow_barge_in)
            barge_changed = True
            notes.append(f"随时插话打断={'开' if self._allow_barge_in else '关'}")
        if barge_in_min_rms is not None:
            rms_val = float(barge_in_min_rms)
            if not math.isfinite(rms_val) or rms_val < 120.0 or rms_val > 1200.0:
                raise ValueError("barge_in_min_rms must be within [120, 1200]")
            self._barge_in_min_rms = round(rms_val, 1)
            barge_changed = True
            notes.append(f"打断门槛RMS={self._barge_in_min_rms:.0f}")
        if barge_changed and self._ros is not None:
            self._ros.publish_barge_in_config(self._allow_barge_in, self._barge_in_min_rms)
        cfg = self.get_audio_fluency_config()
        cfg["success"] = True
        cfg["message"] = "已更新交互策略：" + ("，".join(notes) if notes else "保持当前配置")
        return cfg

    def get_asr_debug_recent(self, limit: int = 30) -> Dict[str, Any]:
        lim = max(1, min(100, int(limit or 30)))
        try:
            code, body = _http_get_raw(f"{self.brain_server_url}/v1/asr/debug/recent?limit={lim}", timeout_s=3.5)
            if code == 200 and isinstance(body, dict):
                return body
        except Exception as exc:
            return {"enabled": False, "dir": "", "engine": "unknown", "clips": [], "error": str(exc)}
        return {"enabled": False, "dir": "", "engine": "unknown", "clips": []}

    def get_asr_debug_file(self, filename: str) -> tuple[int, bytes, str]:
        clean = Path(str(filename or "").strip()).name
        if not clean or not (clean.endswith(".wav") or clean.endswith(".json")):
            raise ValueError("invalid filename")
        return _http_get_bytes(f"{self.brain_server_url}/v1/asr/debug/file/{clean}", timeout_s=6.0)

    def shutdown(self) -> None:
        for fn in (self.slam_monitor.shutdown, getattr(self._ros, "shutdown", None)):
            if callable(fn):
                try:
                    fn()
                except Exception:
                    pass
        close_http_clients()
