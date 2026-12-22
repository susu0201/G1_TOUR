"""ROS 2 Humble node running the TourGuideStateMachine fast loop."""

from __future__ import annotations

import base64
import json
import os
import signal
import threading
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any, Dict

import rclpy
from rclpy.callback_groups import MutuallyExclusiveCallbackGroup, ReentrantCallbackGroup
from rclpy.executors import MultiThreadedExecutor
from rclpy.node import Node
try:
    from rclpy.signals import SignalHandlerOptions
except ImportError:  # pragma: no cover - older rclpy fallback
    SignalHandlerOptions = None  # type: ignore
from std_msgs.msg import String

from agibot_x2_hal.aimdk_x2_hal import AimDKX2HAL
from agibot_x2_hal.base_hal import AgiBotX2HAL
from agibot_x2_hal.mock_hal import MockX2HAL
from agibot_x2_interfaces.msg import BrainHeartbeat, InterruptEvent, TourStatus
from agibot_x2_interfaces.srv import ExecuteTourCommand

from .behavior_tree import TourGuideStateMachine
from .interrupt_gate import InterruptCandidate
from .scene_graph import DEFAULT_SCENE_GRAPH_PATH, FloorSceneGraph


def _command_receipt(resp: ExecuteTourCommand.Response, result: Dict[str, Any]) -> ExecuteTourCommand.Response:
    resp.success = bool(result.get('success', False))
    resp.message = str(result.get('message') or '')
    resp.new_state = str(result.get('state') or '')
    resp.status = str(result.get('status') or ('accepted' if resp.success else 'rejected'))
    resp.task_id = int(result.get('task_id') or 0)
    resp.reason = str(result.get('reason') or '')
    return resp


class TourGuideFsmNode(Node):
    def __init__(self) -> None:
        super().__init__("tour_guide_fsm_node")
        self.declare_parameter("scene_graph_path", str(DEFAULT_SCENE_GRAPH_PATH))
        self.declare_parameter("hal_mode", "mock")
        self.declare_parameter("enable_locomotion", False)
        self.declare_parameter("enable_gestures", False)
        self.declare_parameter("disable_builtin_cloud", True)
        self.declare_parameter("prefer_official_nav", True)
        self.declare_parameter("brain_server_url", "")
        default_console = os.environ.get(
            "CONSOLE_URL",
            f"http://127.0.0.1:{os.environ.get('CONSOLE_PORT', '8090')}",
        ).strip().rstrip("/")
        self.declare_parameter("console_url", default_console)
        self._console_url = self.get_parameter("console_url").get_parameter_value().string_value.strip().rstrip("/") or default_console

        sg_path = Path(self.get_parameter("scene_graph_path").get_parameter_value().string_value)
        hal_mode = self.get_parameter("hal_mode").get_parameter_value().string_value.strip().lower()

        # Create ReentrantCallbackGroup BEFORE instantiating AimDKX2HAL so all
        # AimDK RPC clients share it instead of deadlocking on the default group.
        # Put periodic tick & heartbeat in dedicated MutuallyExclusiveCallbackGroups so
        # timer/heartbeat bursts cannot pile up and starve executor threads (P1-4).
        self._cb_group = ReentrantCallbackGroup()
        self._tick_cb_group = MutuallyExclusiveCallbackGroup()
        self._hb_cb_group = MutuallyExclusiveCallbackGroup()
        self._fsm_lock = threading.RLock()

        self.hal: AgiBotX2HAL
        if hal_mode == "aimdk":
            self.hal = AimDKX2HAL(
                node=self,
                prefer_official_nav=self.get_parameter("prefer_official_nav").get_parameter_value().bool_value,
                disable_builtin_cloud=self.get_parameter("disable_builtin_cloud").get_parameter_value().bool_value,
                enable_locomotion=self.get_parameter("enable_locomotion").get_parameter_value().bool_value,
                enable_gestures=self.get_parameter("enable_gestures").get_parameter_value().bool_value,
                brain_server_url=self.get_parameter("brain_server_url").get_parameter_value().string_value,
            )
        else:
            self.hal = MockX2HAL()

        self._scene_graph_path = sg_path
        self._scene_graph_mtime = sg_path.stat().st_mtime_ns
        self.scene_graph = FloorSceneGraph.from_yaml(sg_path)
        self.fsm = TourGuideStateMachine(
            hal=self.hal,
            scene_graph=self.scene_graph,
            locate_object_fn=self._locate_object_http,
            device_path_fn=self._device_path if hal_mode == 'aimdk' else None,
            pose_path_fn=self._pose_path if hal_mode == 'aimdk' else None,
            replan_fn=self._replan_path if hal_mode == 'aimdk' else None,
        )

        self.status_pub = self.create_publisher(TourStatus, "/tour_guide/status", 10)
        self.speech_pub = self.create_publisher(String, "/tour_guide/speech_out", 20)
        self.telemetry_pub = self.create_publisher(String, "/x2_hal/telemetry", 10)
        self._published_speech_count: int = 0
        self._tick_counter: int = 0
        self.cmd_srv = self.create_service(
            ExecuteTourCommand,
            "/tour_guide/execute_command",
            self._handle_command,
            callback_group=self._cb_group,
        )
        self.hb_sub = self.create_subscription(
            BrainHeartbeat, "/tour_guide/brain_heartbeat", self._on_heartbeat, 10, callback_group=self._hb_cb_group
        )
        self.int_sub = self.create_subscription(
            InterruptEvent, "/tour_guide/interrupt_event", self._on_interrupt, 10, callback_group=self._cb_group
        )
        self.tts_sub = self.create_subscription(
            String, "/tour_guide/tts_audio_b64", self._on_tts_audio, 100, callback_group=self._cb_group
        )
        self.cue_sub = self.create_subscription(
            String, "/tour_guide/action_cue", self._on_action_cue, 10, callback_group=self._cb_group
        )
        self.vqe_sub = self.create_subscription(
            String, "/tour_guide/local_vqe_heartbeat", self._on_vqe_heartbeat, 10, callback_group=self._cb_group
        )
        self.timer = self.create_timer(0.2, self._on_tick, callback_group=self._tick_cb_group)
        self.get_logger().info(
            f"TourGuideFsmNode initialized ({hal_mode} HAL) with {len(self.scene_graph.rooms)} rooms."
        )

    @staticmethod
    def _no_proxy_opener() -> urllib.request.OpenerDirector:
        return urllib.request.build_opener(urllib.request.ProxyHandler({}))

    @classmethod
    def _resolve_console_url(cls) -> str:
        return (
            os.environ.get("CONSOLE_URL", "").strip().rstrip("/")
            or f"http://127.0.0.1:{os.environ.get('CONSOLE_PORT', '8090')}"
        )

    def _device_path(self, dev: Any) -> list:
        from urllib.parse import urlencode
        query = urlencode({'poi_id': dev.poi_id, 'map_version': dev.map_version})
        base = getattr(self, "_console_url", "") or self._resolve_console_url()
        try:
            with self._no_proxy_opener().open(f'{base}/api/navigation/device_path?{query}', timeout=.6) as resp:
                result = json.load(resp)
            if (result.get('success') and result.get('reason') == 'ok' and result.get('room_id') == dev.room_id
                    and result.get('goal') == [dev.pose.x, dev.pose.y, dev.pose.yaw]):
                return result['path']
        except (OSError, ValueError, KeyError, AttributeError):
            pass
        return []

    def _pose_path(self, pose: Pose2D, label: str = "") -> list:
        from urllib.parse import urlencode
        query = urlencode({"poi_id": label or "__pose__", "x": float(pose.x), "y": float(pose.y)})
        base = getattr(self, "_console_url", "") or self._resolve_console_url()
        try:
            with self._no_proxy_opener().open(f"{base}/api/navigation/device_path?{query}", timeout=0.6) as resp:
                result = json.load(resp)
            if result.get("success") and isinstance(result.get("path"), list):
                return result["path"]
        except (OSError, ValueError, KeyError, AttributeError):
            pass
        return []

    def _replan_path(self, cur_pose: Pose2D, target_pose: Pose2D, ctx: Optional[Dict[str, Any]] = None) -> list:
        payload: Dict[str, Any] = {
            "start_x": float(cur_pose.x),
            "start_y": float(cur_pose.y),
            "goal_x": float(target_pose.x),
            "goal_y": float(target_pose.y),
        }
        if isinstance(ctx, dict) and isinstance(ctx.get("obstacle_points_xy"), list):
            payload["obstacle_points_xy"] = ctx["obstacle_points_xy"]
        base = getattr(self, "_console_url", "") or self._resolve_console_url()
        req = urllib.request.Request(
            f"{base}/api/navigation/replan",
            data=json.dumps(payload).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        try:
            with self._no_proxy_opener().open(req, timeout=0.8) as resp:
                result = json.load(resp)
            if result.get("success") and isinstance(result.get("path"), list):
                return result["path"]
        except (OSError, ValueError, KeyError, AttributeError):
            pass
        return []

    def _locate_object_http(self, object_name: str, prompt_en: str = "") -> Dict[str, Any]:
        locator_url = os.environ.get("ONBOARD_LOCATOR_URL", "").strip().rstrip("/") or "http://127.0.0.1:8095"
        payload: Dict[str, Any] = {"object_name": object_name}
        if prompt_en:
            payload["prompt_en"] = prompt_en
        req = urllib.request.Request(
            f"{locator_url}/locate",
            data=json.dumps(payload).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        try:
            with self._no_proxy_opener().open(req, timeout=9.0) as resp:
                data = json.loads(resp.read().decode("utf-8", errors="replace"))
                return data if isinstance(data, dict) else {"found": False, "summary_cn": "定位返回格式异常"}
        except Exception as exc:
            return {"found": False, "object_name": object_name, "summary_cn": f"机载 RGB-D 定位不可用：{exc}"}

    def _on_action_cue(self, msg: String) -> None:
        raw = str(msg.data or "").strip()
        if not raw:
            return
        try:
            payload = json.loads(raw)
        except Exception:
            return
        if not isinstance(payload, dict):
            return
        exp_id = str(payload.get("expression_id", "") or "").strip()
        gest_id = str(payload.get("gesture_id", "") or "").strip()
        if exp_id:
            self.hal.set_head_expression(exp_id)
        if gest_id:
            from agibot_x2_hal.gesture_catalog import SPEAKING_RANDOM_MOTION_ID, GESTURE_PRESET_MAP, SPEECH_BOUND_GESTURE_IDS, resolve_gesture_id

            canon = resolve_gesture_id(gest_id)
            is_sb = canon in SPEECH_BOUND_GESTURE_IDS
            # Streaming action_cue arrives before reply duration is known; avoid locking WaistOnlyController
            # into a 15-25s 6001 clip before audio even queues (allow brief nod for speech-bound cues).
            eff_gest = "nod" if (is_sb and GESTURE_PRESET_MAP.get(canon, (0, 0))[1] == SPEAKING_RANDOM_MOTION_ID) else gest_id
            try:
                self.hal.play_gesture(eff_gest, force_interrupt=True, explicit=not is_sb, speech_bound=is_sb)
            except TypeError:
                self.hal.play_gesture(eff_gest, force_interrupt=True, explicit=not is_sb)

    def _on_tts_audio(self, msg: String) -> None:
        if not (hasattr(self.hal, "enqueue_wav_bytes") or hasattr(self.hal, "play_wav_bytes")):
            return
        raw = str(msg.data or "").strip()
        if not raw:
            return
        b64 = raw
        expression_id = ""
        gesture_id = ""
        turn_id = ""
        replace = True
        if raw.startswith("{"):
            try:
                payload = json.loads(raw)
                if payload.get("type") == "tts_end":
                    if hasattr(self.hal, "finish_speech_stream"):
                        self.hal.finish_speech_stream(str(payload.get("turn_id", "") or ""))
                    return
                b64 = str(payload.get("wav_b64", "") or "")
                expression_id = str(payload.get("expression_id", "") or "")
                gesture_id = str(payload.get("gesture_id", "") or "")
                turn_id = str(payload.get("turn_id", "") or "")
                if "replace" in payload:
                    replace = bool(payload["replace"])
                elif "chunk_index" in payload:
                    replace = int(payload["chunk_index"]) == 0
            except Exception:
                return
        if expression_id:
            self.hal.set_head_expression(expression_id)
        if b64:
            try:
                wav_bytes = base64.b64decode(b64)
                if hasattr(self.hal, "enqueue_wav_bytes"):
                    try:
                        self.hal.enqueue_wav_bytes(
                            wav_bytes,
                            turn_id=turn_id,
                            replace=replace,
                            suppress_gesture=bool(payload.get("suppress_gesture", False)) if raw.startswith("{") else False,
                        )
                    except TypeError:
                        self.hal.enqueue_wav_bytes(wav_bytes, turn_id=turn_id, replace=replace)
                else:
                    self.hal.play_wav_bytes(wav_bytes)
            except Exception as exc:
                self.get_logger().warn(f"Failed playing /tour_guide/tts_audio_b64: {exc}")
        if gesture_id:
            from agibot_x2_hal.gesture_catalog import SPEECH_BOUND_GESTURE_IDS, resolve_gesture_id

            canon = resolve_gesture_id(gesture_id)
            is_sb = canon in SPEECH_BOUND_GESTURE_IDS
            try:
                self.hal.play_gesture(gesture_id, force_interrupt=True, explicit=not is_sb, speech_bound=is_sb)
            except TypeError:
                self.hal.play_gesture(gesture_id, force_interrupt=True, explicit=not is_sb)

    def _on_vqe_heartbeat(self, msg: String) -> None:
        if not hasattr(self.hal, "mark_local_vqe_active"):
            return
        raw = str(getattr(msg, "data", "") or "").strip()
        if raw.startswith("{"):
            try:
                info = json.loads(raw)
                if isinstance(info, dict):
                    src = str(info.get("source") or "vqe_primary").strip()
                    is_vqe = src == "vqe_primary"
                    try:
                        self.hal.mark_local_vqe_active(
                            is_vqe,
                            source=src,
                            stream_id=int(info.get("stream_id") or 0),
                            vqe_rx_count=int(info.get("vqe_rx_count") or 0),
                            capture_layout=str(info.get("capture_layout") or ""),
                            noise_floor=float(info.get("noise_floor") or 0.0),
                        )
                    except TypeError:
                        self.hal.mark_local_vqe_active(is_vqe)
                    return
            except Exception:
                pass
        is_capture = raw == "capture_active"
        try:
            self.hal.mark_local_vqe_active(not is_capture, source="capture_vad" if is_capture else "vqe_primary")
        except TypeError:
            self.hal.mark_local_vqe_active(not is_capture)

    def _on_tick(self) -> None:
        if not self._fsm_lock.acquire(blocking=False):
            return
        try:
            now_s = self.get_clock().now().nanoseconds / 1e9
            self.fsm.link_monitor.check_timeout(now_s)
            self.fsm.tick(dt_s=0.2)
            st = self.fsm.get_status_dict()
            target_poi_id = str(self.fsm.ctx.target_poi_id)
            tour_prog = st.get("tour_progress")
            self._tick_counter += 1
            should_pub_telemetry = (self._tick_counter % 3 == 0)
        finally:
            self._fsm_lock.release()
        msg = TourStatus()
        msg.state = str(st["state"])
        msg.current_room_id = str(st.get("current_room_id") or "")
        msg.target_room_id = str(st.get("target_room_id") or "")
        if st["state"] in {"NAVIGATING", "WAITING_DOOR", "YIELDING_CROWD", "RETURNING"}:
            msg.current_poi_id = str(target_poi_id or st["current_poi_id"])
        else:
            msg.current_poi_id = str(st["current_poi_id"] or target_poi_id)
        msg.audience_level = str(st["audience_level"])
        msg.interrupt_mode = str(st["interrupt_mode"])
        msg.brain_link_state = str(st["brain_link_state"])
        msg.brain_rtt_ms = float(st["brain_rtt_ms"])
        msg.active_backend = str(st["active_backend"])
        msg.muted = bool(st["muted"])
        msg.detail_message = str(st["detail_message"])
        self.status_pub.publish(msg)
        self._flush_speech_history()
        if should_pub_telemetry:
            self._publish_hal_telemetry_now(tour_prog)

    def _publish_hal_telemetry_now(self, tour_prog: Any = None) -> None:
        try:
            tmsg = String()
            telem_payload = dict(self.hal.get_telemetry())
            if tour_prog is not None:
                telem_payload["tour_progress"] = tour_prog
            tmsg.data = json.dumps(telem_payload, ensure_ascii=False)
            self.telemetry_pub.publish(tmsg)
        except Exception:
            pass

    def _flush_speech_history(self) -> None:
        with self._fsm_lock:
            history = list(self.hal.speech_history)
            total = len(history)
            if total < self._published_speech_count:
                self._published_speech_count = total
                return
            if total <= self._published_speech_count:
                return
            ctx = self.fsm.ctx
            room_id = str(ctx.current_room_id or ctx.target_room_id or "")
            poi_id = str(ctx.current_poi_id or ctx.target_poi_id or "")
            state_str = str(ctx.state)
            audience_str = str(ctx.audience_level)
            detail_str = str(ctx.detail_message)
            start_idx = self._published_speech_count
            self._published_speech_count = total
        for idx in range(start_idx, total):
            req = history[idx]
            payload = {
                "seq": idx + 1,
                "timestamp_s": round(time.time(), 3),
                "text": req.text,
                "gesture_id": req.gesture_id,
                "expression_id": req.expression_id,
                "offline_audio_id": req.offline_audio_id,
                "state": state_str,
                "room_id": room_id,
                "poi_id": poi_id,
                "audience_level": audience_str,
                "detail_message": detail_str,
            }
            out = String()
            out.data = json.dumps(payload, ensure_ascii=False)
            self.speech_pub.publish(out)

    def _on_heartbeat(self, msg: BrainHeartbeat) -> None:
        now_s = self.get_clock().now().nanoseconds / 1e9
        with self._fsm_lock:
            self.fsm.link_monitor.record_heartbeat(now_s, msg.healthy, msg.rtt_ms, msg.degraded_reason)
            if msg.healthy and not self.fsm.ctx.offline_forced:
                self.fsm.ctx.active_backend = msg.backend_name or self.fsm.ctx.active_backend

    def _on_interrupt(self, msg: InterruptEvent) -> None:
        with self._fsm_lock:
            self.fsm.process_interrupt(
                InterruptCandidate(
                    source=msg.source,
                    doa_deg=msg.doa_deg,
                    distance_m=msg.distance_m,
                    snr_db=msg.snr_db,
                    wake_word_detected=msg.wake_word_detected,
                    transcript=msg.transcript,
                )
            )

    def _handle_command(
        self, req: ExecuteTourCommand.Request, resp: ExecuteTourCommand.Response
    ) -> ExecuteTourCommand.Response:
        cmd = req.command.strip().lower()

        # P1-4: Execute urgent & blocking-I/O commands OUTSIDE _fsm_lock so slow RPC/HTTP/SSH
        # calls never stall _on_tick, estop, or AimDK service responses on the executor pool.
        if cmd == "estop":
            # Engage hardware emergency stop & abort any running action sequence immediately
            self.fsm.cancel_action_sequence("estop")
            self.hal.emergency_stop("ros2_console_estop")
            if self._fsm_lock.acquire(timeout=0.35):
                try:
                    self.fsm.tick(dt_s=0.1)
                    st_str = str(self.fsm.ctx.state)
                finally:
                    self._fsm_lock.release()
            else:
                st_str = "ESTOP"
            self._publish_hal_telemetry_now()
            resp.success = True
            resp.message = "estop_engaged"
            resp.new_state = st_str
            return resp

        if cmd == "stop_motion":
            self.fsm.cancel_action_sequence("stop_motion")
            with self._fsm_lock:
                res = self.fsm.stop_motion("ros2_console_stop")
            return _command_receipt(resp, res)

        if cmd == "execute_sequence":
            try:
                steps = json.loads(req.target_poi_id) if req.target_poi_id else []
                if not isinstance(steps, list):
                    raise ValueError("steps must be a JSON array")
                res = self.fsm.start_action_sequence(steps, blocking=False)
            except (TypeError, ValueError, json.JSONDecodeError) as exc:
                res = {"success": False, "state": str(self.fsm.ctx.state), "message": f"invalid execute_sequence args: {exc}"}
            return _command_receipt(resp, res)

        if cmd == "set_volume":
            raw_vol = (req.target_poi_id or req.audience_level or "").strip()
            try:
                vol_val = int(round(float(raw_vol)))
                clamped = max(0, min(100, vol_val))
                hal_res = self.hal.set_speaker_volume(clamped)
                actual = int(hal_res.get("volume", clamped))
                tmsg = String()
                tmsg.data = json.dumps(self.hal.get_telemetry(), ensure_ascii=False)
                self.telemetry_pub.publish(tmsg)
                with self._fsm_lock:
                    cur_state = str(self.fsm.ctx.state)
                resp.success = bool(hal_res.get("success", True))
                resp.message = str(hal_res.get("message") or f"扬声器音量已设为 {actual}%")
                resp.new_state = cur_state
            except (TypeError, ValueError) as exc:
                with self._fsm_lock:
                    cur_state = str(self.fsm.ctx.state)
                resp.success = False
                resp.message = f"invalid volume: {exc}"
                resp.new_state = cur_state
            return resp

        if cmd in {"builtin_voice_on", "builtin_voice_off"}:
            enabled = cmd == "builtin_voice_on"
            st = self.hal.set_builtin_cloud_interaction(enabled)
            target_mode = "normal" if enabled else "only_voice"
            eff_ok = not bool(st.builtin_cloud_disabled) if enabled else bool(st.builtin_cloud_disabled)
            tmsg = String()
            tmsg.data = json.dumps(self.hal.get_telemetry(), ensure_ascii=False)
            self.telemetry_pub.publish(tmsg)
            with self._fsm_lock:
                cur_state = str(self.fsm.ctx.state)
            resp.success = eff_ok
            resp.message = f"builtin_voice={target_mode} ({st.notes})"
            resp.new_state = cur_state
            return resp

        if cmd == "approach_object":
            try:
                payload = json.loads(req.target_poi_id) if req.target_poi_id else {}
                obj_name = str(payload.get("object_name", "") or "").strip()
                prompt_en = str(payload.get("prompt_en", "") or "")
                stop_distance_m = float(payload.get("stop_distance_m", 1.0))
                loc_res = payload.get("locate_result")
            except (TypeError, ValueError) as exc:
                with self._fsm_lock:
                    cur_state = str(self.fsm.ctx.state)
                resp.success = False
                resp.message = f"invalid approach_object args: {exc}"
                resp.new_state = cur_state
                return resp
            # Perform blocking HTTP RGB-D localization BEFORE acquiring _fsm_lock
            if loc_res is None and obj_name and self.fsm.locate_object_fn is not None and callable(self.fsm.locate_object_fn):
                loc_res = self.fsm._call_locate(obj_name, prompt_en=prompt_en)
            with self._fsm_lock:
                res = self.fsm.approach_object(
                    object_name=obj_name,
                    prompt_en=prompt_en,
                    stop_distance_m=stop_distance_m,
                    locate_result=loc_res,
                )
            self._flush_speech_history()
            return _command_receipt(resp, res)

        if cmd == "speak_onboard_tts":
            txt = (req.target_poi_id or "").strip()
            ok = False
            if txt:
                try:
                    ok = bool(self.hal.play_onboard_tts(txt, suppress_gesture=True))
                except TypeError:
                    ok = bool(self.hal.play_onboard_tts(txt))
            with self._fsm_lock:
                cur_state = str(self.fsm.ctx.state)
            resp.success = ok
            resp.message = "onboard_tts_dispatched" if ok else "onboard_tts_unavailable"
            resp.new_state = cur_state
            return resp

        with self._fsm_lock:
            return self._handle_command_locked(req, resp)

    def _reload_scene_if_updated(self) -> bool:
        # Scene writes use atomic replacement; never dispatch a goal with stale calibration.
        if not hasattr(self, "_scene_graph_path"):
            return True
        try:
            mtime = self._scene_graph_path.stat().st_mtime_ns
            if mtime != self._scene_graph_mtime:
                updated = FloorSceneGraph.from_yaml(self._scene_graph_path)
                self.scene_graph = self.fsm.scene_graph = updated
                self._scene_graph_mtime = mtime
            return True
        except Exception as exc:
            self.get_logger().warning(f"Scene calibration could not be reloaded: {exc}")
            return False

    def _handle_command_locked(
        self, req: ExecuteTourCommand.Request, resp: ExecuteTourCommand.Response
    ) -> ExecuteTourCommand.Response:
        cmd = req.command.strip().lower()
        res = {"success": False, "state": self.fsm.ctx.state, "message": f"Unknown command: {cmd}"}
        if cmd in {"start_welcome", "navigate_to_room", "jump_room", "waypoint_mission",
                   "explain_poi", "explain_device", "resume", "next_stop", "skip_stop"} and not self._reload_scene_if_updated():
            resp.success = False
            resp.message = "场景标定读取失败，未下发导航。"
            resp.new_state = self.fsm.ctx.state
            return resp
        if cmd == "start_welcome":
            res = self.fsm.start_welcome_tour(route_name=req.target_poi_id or "")
        elif cmd in {"navigate_to_room", "jump_room"}:
            res = self.fsm.navigate_to_room(req.target_room_id, req.target_poi_id)
        elif cmd in {"explain_device", "explain_poi"}:
            res = self.fsm.explain_device(req.target_poi_id, req.audience_level or None)
        elif cmd == "pause":
            res = self.fsm.pause_tour()
        elif cmd == "resume":
            res = self.fsm.resume_tour()
        elif cmd in {"skip_stop", "next_stop"}:
            res = self.fsm.skip_tour_stop()
        elif cmd == "return_standby":
            res = self.fsm.return_to_standby()
        elif cmd == "mute":
            res = self.fsm.set_muted(True)
        elif cmd == "unmute":
            res = self.fsm.set_muted(False)
        elif cmd in {"set_audience_level", "audience_level"}:
            res = self.fsm.switch_audience_level(req.audience_level)
        elif cmd in {"set_interrupt_mode", "interrupt_mode"}:
            res = self.fsm.switch_interrupt_mode(req.interrupt_mode)
        elif cmd == "offline_fallback":
            res = self.fsm.force_offline_fallback(
                req.backend_override == "offline_fallback",
                active_backend=req.backend_override if req.backend_override in ("local_omni", "cloud_api") else "",
            )
        elif cmd == "play_gesture":
            gid = req.target_poi_id or "present_right_open"
            ok = self.hal.play_gesture(gid, force_interrupt=True, explicit=True)
            reason = "" if ok else str(self.hal.get_telemetry().get("last_gesture_reject_reason") or "gesture_rejected")
            res = {"success": ok, "state": self.fsm.ctx.state, "message": "gesture_triggered" if ok else f"gesture_rejected:{reason}"}
        elif cmd == "stop_gesture":
            ok = bool(self.hal.stop_gesture(req.target_poi_id or "mcp_stop")) if hasattr(self.hal, "stop_gesture") else False
            res = {"success": ok, "state": self.fsm.ctx.state, "message": "gesture_stopped" if ok else "gesture_stop_failed"}
        elif cmd == "set_expression":
            ok = self.hal.set_head_expression(req.target_poi_id or "happy")
            res = {"success": ok, "state": self.fsm.ctx.state, "message": "expression_triggered" if ok else "expression_rejected"}
        elif cmd == "step":
            self.fsm.tick(dt_s=1.0)
            res = {"success": True, "state": self.fsm.ctx.state, "message": "stepped_1s"}
        elif cmd == "clear_estop":
            res = self.fsm.clear_emergency_stop()
            self.fsm.tick(dt_s=0.1)
            self._publish_hal_telemetry_now()
        elif cmd == "suppress_speak":
            if hasattr(self.hal, "suppress_next_speak"):
                self.hal.suppress_next_speak(8.0)
            res = {"success": True, "state": self.fsm.ctx.state, "message": "speak_suppressed"}
        elif cmd == "stop_speaking":
            self.hal.stop_speaking()
            res = {"success": True, "state": self.fsm.ctx.state, "message": "speech_stopped"}
        elif cmd == "sim_door_closed":
            if hasattr(self.hal, "inject_door_closed"):
                self.hal.inject_door_closed(True)
            self.fsm.tick(dt_s=0.2)
            res = {"success": True, "state": self.fsm.ctx.state, "message": "door_closed_injected"}
        elif cmd == "sim_door_open":
            if hasattr(self.hal, "inject_door_closed"):
                self.hal.inject_door_closed(False)
            self.fsm.tick(dt_s=0.2)
            res = {"success": True, "state": self.fsm.ctx.state, "message": "door_open_restored"}
        elif cmd == "sim_crowd_blocked":
            if hasattr(self.hal, "inject_crowd_blocked"):
                self.hal.inject_crowd_blocked(True)
            self.fsm.tick(dt_s=0.2)
            res = {"success": True, "state": self.fsm.ctx.state, "message": "crowd_blocked_injected"}
        elif cmd == "sim_crowd_clear":
            if hasattr(self.hal, "inject_crowd_blocked"):
                self.hal.inject_crowd_blocked(False)
            self.fsm.tick(dt_s=0.2)
            res = {"success": True, "state": self.fsm.ctx.state, "message": "crowd_cleared"}
        elif cmd == "turn_body":
            try:
                payload = json.loads(req.target_poi_id) if req.target_poi_id else {}
                angle_deg = float(payload.get("angle_deg", 0.0))
                res = self.fsm.turn_body(angle_deg)
            except (TypeError, ValueError) as exc:
                res = {"success": False, "state": self.fsm.ctx.state, "message": f"invalid turn_body args: {exc}"}
        elif cmd == "move_relative":
            try:
                payload = json.loads(req.target_poi_id) if req.target_poi_id else {}
                dx_m = float(payload.get("dx_m", 0.0))
                dy_m = float(payload.get("dy_m", 0.0))
                res = self.fsm.move_relative(dx_m, dy_m)
            except (TypeError, ValueError) as exc:
                res = {"success": False, "state": self.fsm.ctx.state, "message": f"invalid move_relative args: {exc}"}
        elif cmd == "set_locomotion_enabled":
            en = req.backend_override.strip().lower() in ("1", "true", "on", "yes")
            res = self.fsm.set_locomotion_enabled(en)
        elif cmd == "set_gestures_enabled":
            en = req.backend_override.strip().lower() in ("1", "true", "on", "yes")
            res = self.fsm.set_gestures_enabled(en)
        elif cmd == "set_unbounded_motion":
            en = req.backend_override.strip().lower() in ("1", "true", "on", "yes")
            res = self.fsm.set_unbounded_motion(en)
        elif cmd == "set_auto_speaking_gestures":
            en = req.backend_override.strip().lower() in ("1", "true", "on", "yes")
            res = self.fsm.set_auto_speaking_gestures(en)
        elif cmd == "set_tts_engine_mode":
            mode = (req.backend_override or req.target_poi_id or "cosyvoice_stream").strip().lower()
            res = self.fsm.set_tts_engine_mode(mode)
        elif cmd == "navigate_pose":
            try:
                payload = json.loads(req.target_poi_id) if req.target_poi_id else {}
                res = self.fsm.navigate_to_pose(
                    x=float(payload.get("x", 0.0)),
                    y=float(payload.get("y", 0.0)),
                    yaw=float(payload.get("yaw", 0.0)),
                    label=str(payload.get("label", "")),
                    path_points=payload.get("path_points"),
                    align_final_yaw=bool(payload.get("align_final_yaw", True)),
                    nav_task_id=str(payload.get("nav_task_id", "")),
                    nav_backend=str(payload.get("nav_backend", "")),
                )
            except (TypeError, ValueError) as exc:
                res = {"success": False, "state": self.fsm.ctx.state, "message": f"invalid navigate_pose args: {exc}"}
        elif cmd == "waypoint_mission":
            try:
                payload = json.loads(req.target_poi_id) if req.target_poi_id else {}
                action = str(payload.get("action", "start") or "start").strip().lower()
                if action == "stop":
                    res = self.fsm.cancel_navigation()
                else:
                    wps = payload.get("waypoints") or []
                    res = self.fsm.start_waypoint_mission(wps)
            except (TypeError, ValueError) as exc:
                res = {"success": False, "state": self.fsm.ctx.state, "message": f"invalid waypoint_mission args: {exc}"}
        elif cmd == "cancel_nav":
            res = self.fsm.cancel_navigation()
        elif cmd == "teleop_vel":
            try:
                payload = json.loads(req.target_poi_id) if req.target_poi_id else {}
                res = self.fsm.teleop_velocity(
                    vx=float(payload.get("vx", 0.0)),
                    vy=float(payload.get("vy", 0.0)),
                    wz=float(payload.get("wz", 0.0)),
                    timeout_s=float(payload.get("timeout_s", 0.4)),
                )
            except (TypeError, ValueError) as exc:
                res = {"success": False, "state": self.fsm.ctx.state, "message": f"invalid teleop_vel args: {exc}"}
        elif cmd == "teleop_stop":
            res = self.fsm.stop_teleop()

        self._flush_speech_history()
        return _command_receipt(resp, res)


def main(args: list[str] | None = None) -> None:
    if SignalHandlerOptions is not None:
        rclpy.init(args=args, signal_handler_options=SignalHandlerOptions.NO)
    else:
        rclpy.init(args=args)
    node = TourGuideFsmNode()

    def _on_stop_signal(signum: int, frame: object) -> None:
        raise KeyboardInterrupt()

    signal.signal(signal.SIGINT, _on_stop_signal)
    signal.signal(signal.SIGTERM, _on_stop_signal)
    executor = MultiThreadedExecutor(num_threads=4)
    executor.add_node(node)
    try:
        executor.spin()
    except KeyboardInterrupt:
        pass
    finally:
        executor.shutdown()
        if hasattr(node.hal, "shutdown"):
            node.hal.shutdown()
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    main()
