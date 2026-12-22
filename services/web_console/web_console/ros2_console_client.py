"""ROS 2 rclpy background client isolated from TourConsoleBridge business logic."""

from __future__ import annotations

import json
import os
import sys
import threading
import time
from typing import Any, Callable, Dict, Optional

from .http_client import http_get_raw as _default_http_get_raw, http_post_json as _default_http_post_json


def _http_get_raw(url: str, timeout_s: float = 2.0):
    mod = sys.modules.get("web_console.state_bridge")
    fn = getattr(mod, "_http_get_raw", None) if mod is not None else None
    return (fn or _default_http_get_raw)(url, timeout_s=timeout_s)


def _http_post_json(url: str, payload: Dict[str, Any], timeout_s: float = 2.0):
    mod = sys.modules.get("web_console.state_bridge")
    fn = getattr(mod, "_http_post_json", None) if mod is not None else None
    return (fn or _default_http_post_json)(url, payload=payload, timeout_s=timeout_s)


def _resolve_public_locator_url() -> str:
    pub_loc = os.environ.get("ONBOARD_PUBLIC_LOCATOR_URL", "").strip().rstrip("/")
    if pub_loc:
        return pub_loc
    raw_loc = os.environ.get("ONBOARD_LOCATOR_URL", "").strip().rstrip("/")
    return raw_loc if (raw_loc and "127.0.0.1" not in raw_loc and "localhost" not in raw_loc) else ""


SHARED_HAL_TELEMETRY_KEYS = (
    "battery_pct", "battery_voltage", "chassis_temp_c", "robot_pose", "target_pose",
    "distance_remaining_m", "teleop_active", "mc_action", "mc_action_value", "mc_fsm_state",
    "alert_count", "official_nav_active", "auto_gesture", "gesture_finish",
    "localization_valid", "odom_valid", "odom_source", "planner_online", "mc_ready",
    "locomotion_enabled", "motion_task_id", "pnc_task_id", "enable_locomotion", "enable_gestures",
    "door_closed", "crowd_blocked", "speaking", "speaker_volume", "front_obstacle_m",
    "front_obstacle_source", "safety_sensors", "last_safety_rejection", "safety_ready",
    "left_obstacle_m", "right_obstacle_m", "motion_active", "last_motion_status",
    "motion_posture_ready", "motion_block_reason", "unbounded_motion", "motion_max_dx_m",
    "auto_speaking_gestures", "tts_engine_mode", "motion_input_warm", "head_yaw_rad",
    "head_yaw_deg", "last_gesture_reject_reason", "estop", "estop_active",
)


class _Ros2ConsoleClient:
    """Dedicated background rclpy thread bridging FastAPI requests to ROS 2 Humble nodes."""

    def __init__(
        self,
        brain_server_url: str,
        on_speech: Optional[Callable[[Dict[str, Any]], None]] = None,
        on_playback: Optional[Callable[[bool], None]] = None,
    ) -> None:
        import rclpy  # type: ignore
        from rclpy.executors import SingleThreadedExecutor  # type: ignore
        from rclpy.node import Node  # type: ignore
        from std_msgs.msg import String  # type: ignore

        from agibot_x2_interfaces.msg import BrainHeartbeat, InterruptEvent, TourStatus  # type: ignore
        from agibot_x2_interfaces.srv import ExecuteTourCommand  # type: ignore

        self._rclpy = rclpy
        self._ExecuteTourCommand = ExecuteTourCommand
        self._BrainHeartbeat = BrainHeartbeat
        self._InterruptEvent = InterruptEvent
        self._on_speech = on_speech
        self._on_playback = on_playback

        if not rclpy.ok():
            rclpy.init(args=None)

        self.node = Node("web_console_ros_bridge")
        self._lock = threading.Lock()
        self._active_profile = "modular_bonsai_27b_nothink"
        self._brain_mode = ""
        self._latest_status: Dict[str, Any] = {
            "state": "CONNECTING",
            "current_room_id": "",
            "current_poi_id": "",
            "target_room_id": "",
            "audience_level": "standard",
            "interrupt_mode": "group_anti_false_trigger",
            "brain_link_state": "ONLINE",
            "brain_rtt_ms": 0.0,
            "active_backend": "local_omni",
            "active_profile": self._active_profile,
            "brain_mode": self._brain_mode,
            "muted": False,
            "paused": False,
            "detail_message": "正在连接 ROS 2 状态机...",
            "bridge_mode": "ros2",
        }
        self._brain_server_url = brain_server_url
        self._last_probe_detail = "init"
        self._hal_telemetry: Dict[str, Any] = {}
        self._vision_frames_available: bool = False
        self._vision_ring_len: int = 0
        self._vision_detector_ready: bool = False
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
        self._last_telemetry_push_ts: float = 0.0

        self.node.create_subscription(TourStatus, "/tour_guide/status", self._on_status, 10)
        self.node.create_subscription(String, "/tour_guide/speech_out", self._on_speech_out, 20)
        self.node.create_subscription(String, "/x2_hal/telemetry", self._on_hal_telemetry, 10)
        self.hb_pub = self.node.create_publisher(BrainHeartbeat, "/tour_guide/brain_heartbeat", 10)
        self.int_pub = self.node.create_publisher(InterruptEvent, "/tour_guide/interrupt_event", 10)
        self.tts_pub = self.node.create_publisher(String, "/tour_guide/tts_audio_b64", 100)
        self.action_cue_pub = self.node.create_publisher(String, "/tour_guide/action_cue", 10)
        self.barge_in_pub = self.node.create_publisher(String, "/tour_guide/barge_in_config", 10)
        self.cmd_client = self.node.create_client(ExecuteTourCommand, "/tour_guide/execute_command")

        self._executor = SingleThreadedExecutor()
        self._executor.add_node(self.node)
        self._stop_event = threading.Event()
        self._spin_thread = threading.Thread(target=self._spin_loop, daemon=True)
        self._hb_thread = threading.Thread(target=self._heartbeat_loop, daemon=True)
        self._spin_thread.start()
        self._hb_thread.start()

    def _spin_loop(self) -> None:
        while not self._stop_event.is_set() and self._rclpy.ok():
            try:
                self._executor.spin_once(timeout_sec=0.1)
            except Exception:
                if self._stop_event.is_set() or not self._rclpy.ok():
                    break
                time.sleep(0.05)

    def _heartbeat_loop(self) -> None:
        while not self._stop_event.is_set() and self._rclpy.ok():
            self.probe_and_publish_heartbeat(timeout_s=1.2)
            self._stop_event.wait(1.0)

    def _on_status(self, msg: Any) -> None:
        with self._lock:
            is_nav = msg.state in ("NAVIGATING", "RETURNING")
            raw_target = str(getattr(msg, "target_room_id", "") or "").strip()
            target_room_id = raw_target or (msg.current_room_id if is_nav else "")
            st: Dict[str, Any] = {
                "state": msg.state,
                "current_room_id": msg.current_room_id,
                "current_poi_id": msg.current_poi_id,
                "target_room_id": target_room_id if is_nav else raw_target,
                "audience_level": msg.audience_level,
                "interrupt_mode": msg.interrupt_mode,
                "brain_link_state": msg.brain_link_state,
                "brain_rtt_ms": round(float(msg.brain_rtt_ms), 2),
                "active_backend": msg.active_backend,
                "active_profile": self._active_profile,
                "brain_mode": self._brain_mode,
                "muted": bool(msg.muted),
                "paused": msg.state == "PAUSED",
                "detail_message": msg.detail_message,
                "bridge_mode": "ros2",
                "brain_server_url": self._brain_server_url,
                "last_probe_detail": self._last_probe_detail,
            }
            for k in (
                *SHARED_HAL_TELEMETRY_KEYS,
                "last_gesture_rpc_status", "local_vqe_active", "audio_frontend_source",
                "audio_vqe_stream_id", "audio_vqe_rx_count", "audio_capture_layout",
                "audio_noise_floor", "agent_run_mode", "agent_effective_run_mode",
                "builtin_voice_enabled", "agent_pid", "tour_progress",
            ):
                if k in self._hal_telemetry and self._hal_telemetry[k] is not None:
                    st[k] = self._hal_telemetry[k]
            if st.get("robot_pose") is None and self._hal_telemetry.get("pose") is not None:
                st["robot_pose"] = self._hal_telemetry["pose"]
            if self._hal_telemetry.get("backend") is not None:
                st["hal_backend"] = self._hal_telemetry["backend"]
            st["is_real_robot"] = bool(
                self._hal_telemetry.get("backend") == "aimdk_x2_hal"
                or "agent_run_mode" in self._hal_telemetry
            )
            st["vision_frames_available"] = self._vision_frames_available
            st["vision_ring_len"] = self._vision_ring_len
            st["vision_detector_ready"] = self._vision_detector_ready
            st["web_search_enabled"] = self._web_search_enabled
            st["default_weather_city"] = self._default_weather_city
            self._latest_status = st

    def _on_hal_telemetry(self, msg: Any) -> None:
        try:
            data = json.loads(str(msg.data))
            if isinstance(data, dict):
                with self._lock:
                    self._hal_telemetry = data
                # Only a fresh telemetry sample can extend the playback hold.
                if getattr(self, '_on_playback', None) and isinstance(data.get('speaking'), bool):
                    self._on_playback(data['speaking'])
        except Exception:
            return

    def publish_tts_audio(
        self,
        wav_b64: str,
        expression_id: str = "",
        turn_id: str = "",
        chunk_index: int = 0,
        replace: bool = True,
        suppress_gesture: bool = False,
    ) -> None:
        if not wav_b64 or self._stop_event.is_set():
            return
        try:
            if not self._rclpy.ok():
                return
            from std_msgs.msg import String  # type: ignore

            payload = {
                "wav_b64": wav_b64,
                "expression_id": expression_id,
                "turn_id": turn_id,
                "chunk_index": int(chunk_index),
                "replace": bool(replace),
                "suppress_gesture": bool(suppress_gesture),
            }
            self.tts_pub.publish(String(data=json.dumps(payload, ensure_ascii=False)))
        except Exception:
            return

    def publish_tts_end(self, turn_id: str = "") -> None:
        if self._stop_event.is_set():
            return
        try:
            if not self._rclpy.ok():
                return
            from std_msgs.msg import String  # type: ignore

            self.tts_pub.publish(String(data=json.dumps({"type": "tts_end", "turn_id": turn_id}, ensure_ascii=False)))
        except Exception:
            return

    def publish_action_cue(
        self,
        expression_id: str = "",
        gesture_id: str = "",
        turn_id: str = "",
    ) -> None:
        if (not expression_id and not gesture_id) or self._stop_event.is_set():
            return
        try:
            if not self._rclpy.ok():
                return
            from std_msgs.msg import String  # type: ignore

            payload = {
                "expression_id": expression_id,
                "gesture_id": gesture_id,
                "turn_id": turn_id,
            }
            self.action_cue_pub.publish(String(data=json.dumps(payload, ensure_ascii=False)))
        except Exception:
            return

    def publish_barge_in_config(self, allow_barge_in: bool, min_rms: float = 340.0) -> None:
        if self._stop_event.is_set() or not self._rclpy.ok():
            return
        try:
            from std_msgs.msg import String  # type: ignore

            payload = {
                "allow_barge_in": bool(allow_barge_in),
                "barge_in_min_rms": round(float(min_rms), 1),
                "min_rms": round(float(min_rms), 1),
            }
            self.barge_in_pub.publish(String(data=json.dumps(payload, ensure_ascii=False)))
        except Exception:
            return

    def _on_speech_out(self, msg: Any) -> None:
        if self._on_speech is None:
            return
        try:
            data = json.loads(str(msg.data))
            if isinstance(data, dict):
                self._on_speech(data)
        except Exception:
            return

    def get_status(self) -> Dict[str, Any]:
        with self._lock:
            return dict(self._latest_status)

    def get_latest_telemetry(self) -> Dict[str, Any]:
        """Compatibility alias returning the latest fused ROS/HAL telemetry snapshot."""
        return self.get_status()

    def probe_and_publish_heartbeat(self, timeout_s: float = 1.2) -> Dict[str, Any]:
        ok = False
        rtt_ms = 0.0
        backend_name = "local_omni"
        reason = ""
        payload: Dict[str, Any] = {}
        try:
            t0 = time.perf_counter()
            status_code, payload = _http_get_raw(f"{self._brain_server_url.rstrip('/')}/health", timeout_s=timeout_s)
            rtt_ms = round((time.perf_counter() - t0) * 1000.0, 2)
            if status_code == 200:
                ok = bool(payload.get("healthy", True))
                backend_name = str(payload.get("backend_name", "local_omni"))
                mode_val = str(payload.get("mode", "ok"))
                vs = payload.get("vision_sampler") or {}
                ring_len = int(vs.get("ring_buffer_len", 0)) if isinstance(vs, dict) else 0
                vd = payload.get("vision_detector") or {}
                vd_ready = bool(vd.get("ready", False)) if isinstance(vd, dict) else False
                ws_enabled = bool(payload.get("web_search_enabled", self._web_search_enabled))
                ws_city = str(payload.get("default_weather_city") or self._default_weather_city)
                self._last_probe_detail = mode_val
                with self._lock:
                    if payload.get("active_profile"):
                        self._active_profile = str(payload["active_profile"])
                    self._brain_mode = mode_val
                    self._vision_ring_len = ring_len
                    self._vision_frames_available = ring_len > 0
                    self._vision_detector_ready = vd_ready
                    self._web_search_enabled = ws_enabled
                    self._default_weather_city = ws_city
                    self._latest_status["active_profile"] = self._active_profile
                    self._latest_status["brain_mode"] = self._brain_mode
                    self._latest_status["vision_ring_len"] = self._vision_ring_len
                    self._latest_status["vision_frames_available"] = self._vision_frames_available
                    self._latest_status["vision_detector_ready"] = self._vision_detector_ready
                    self._latest_status["web_search_enabled"] = self._web_search_enabled
                    self._latest_status["default_weather_city"] = self._default_weather_city
            else:
                reason = f"http_{status_code}"
                self._last_probe_detail = reason
                with self._lock:
                    self._brain_mode = "offline"
                    self._latest_status["brain_mode"] = self._brain_mode
        except Exception as exc:
            reason = type(exc).__name__
            self._last_probe_detail = str(exc)
            with self._lock:
                self._brain_mode = "offline"
                self._latest_status["brain_mode"] = self._brain_mode

        if not self._stop_event.is_set() and self._rclpy.ok():
            try:
                msg = self._BrainHeartbeat()
                msg.stamp = self.node.get_clock().now().to_msg()
                msg.backend_name = backend_name
                msg.healthy = ok
                msg.rtt_ms = float(rtt_ms)
                msg.degraded_reason = reason
                self.hb_pub.publish(msg)
            except Exception:
                pass

        now_mono = time.monotonic()
        if ok and (now_mono - self._last_telemetry_push_ts) >= 3.0:
            self._last_telemetry_push_ts = now_mono
            try:
                snap = dict(self.get_status())
                with self._lock:
                    snap.update({k: v for k, v in self._hal_telemetry.items() if v is not None})
                pub_loc = _resolve_public_locator_url()
                if pub_loc:
                    snap["locator_url"] = pub_loc
                _http_post_json(
                    f"{self._brain_server_url.rstrip('/')}/v1/telemetry",
                    payload=snap,
                    timeout_s=1.0,
                )
            except Exception:
                pass
        return {"reachable": ok, "rtt_ms": rtt_ms, "payload": payload, "reason": reason}

    def publish_interrupt(self, transcript: str, source: str = "mic", wake_word: bool = False) -> None:
        if self._stop_event.is_set():
            return
        try:
            if not self._rclpy.ok():
                return
            msg = self._InterruptEvent()
            msg.stamp = self.node.get_clock().now().to_msg()
            msg.source = source
            msg.doa_deg = 0.0
            msg.distance_m = 1.0
            msg.snr_db = 18.0
            msg.wake_word_detected = wake_word
            msg.transcript = transcript
            msg.accepted = True
            msg.reason = "console_voice_input"
            self.int_pub.publish(msg)
        except Exception:
            return

    def call_execute_command(
        self,
        command: str,
        room_id: str = "",
        poi_id: str = "",
        audience_level: str = "",
        interrupt_mode: str = "",
        backend_override: str = "",
        timeout_s: float = 3.0,
    ) -> Dict[str, Any]:
        if self._stop_event.is_set():
            return {"success": False, "state": self.get_status().get("state", ""), "message": "ROS 2 bridge shutting down"}
        try:
            if not self._rclpy.ok():
                return {"success": False, "state": self.get_status().get("state", ""), "message": "ROS 2 context inactive"}
            if not self.cmd_client.wait_for_service(timeout_sec=1.5):
                return {"success": False, "state": self.get_status().get("state", ""), "message": "ROS 2 service /tour_guide/execute_command unavailable"}
            req = self._ExecuteTourCommand.Request()
            req.command = command
            req.target_room_id = room_id
            req.target_poi_id = poi_id
            req.audience_level = audience_level
            req.interrupt_mode = interrupt_mode
            req.backend_override = backend_override

            future = self.cmd_client.call_async(req)
            deadline = time.monotonic() + timeout_s
            while not future.done() and time.monotonic() < deadline:
                time.sleep(0.02)
            if not future.done():
                return {"success": False, "state": self.get_status().get("state", ""), "message": "ROS 2 service timeout"}
            resp = future.result()
            result = {"success": bool(resp.success), "state": str(resp.new_state), "message": str(resp.message)}
            for key in ('status', 'reason', 'task_id'):
                value = getattr(resp, key, None)
                if value:
                    result[key] = value
            return result
        except Exception as exc:
            return {"success": False, "state": self.get_status().get("state", ""), "message": f"ROS 2 command error: {exc}"}


    def shutdown(self) -> None:
        self._stop_event.set()
        for thr in (self._spin_thread, self._hb_thread):
            if thr is not None and thr.is_alive():
                thr.join(timeout=1.5)
        try:
            self._executor.shutdown()
        except Exception:
            pass
        try:
            self.node.destroy_node()
        except Exception:
            pass
