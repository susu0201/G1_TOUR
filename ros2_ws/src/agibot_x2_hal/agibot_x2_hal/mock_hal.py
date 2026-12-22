"""Deterministic Mock HAL for Stage 1-2 hardware-free full-loop MVP."""

from __future__ import annotations

from dataclasses import asdict
import math
import os
import threading
import time
from typing import Any, Dict, List, Optional, Tuple

from .base_hal import (
    AgiBotX2HAL,
    AudioFrontEndStatus,
    HalCapabilities,
    NavStatus,
    Pose2D,
    SpeechRequest,
)


def _env_flag(name: str, default: bool = True) -> bool:
    raw = os.environ.get(name, "").strip().lower()
    if raw in ("0", "false", "no", "off"):
        return False
    if raw in ("1", "true", "yes", "on"):
        return True
    return default


class MockX2HAL(AgiBotX2HAL):
    """Simulates Lingxi X2 locomotion, doors/crowd blocking, gestures, expressions, and audio."""

    def __init__(
        self,
        initial_pose: Optional[Pose2D] = None,
        *,
        enable_locomotion: Optional[bool] = None,
        enable_gestures: Optional[bool] = None,
    ) -> None:
        self._pose = initial_pose or Pose2D(0.0, 0.0, 0.0)
        self._target: Optional[Pose2D] = None
        self._target_tolerance_m: Optional[float] = None
        self._max_speed_mps: float = 0.5
        self._nav_state: str = "IDLE"
        self._estop_active: bool = False
        self._door_closed: bool = False
        self._crowd_blocked: bool = False
        self._muted: bool = False
        self._speaker_volume: int = 70
        self._speaking: bool = False
        self._builtin_cloud_disabled: bool = True
        self._local_vqe_active: bool = True
        self.enable_locomotion: bool = (
            _env_flag("ENABLE_LOCOMOTION", True) if enable_locomotion is None else bool(enable_locomotion)
        )
        self.enable_gestures: bool = (
            _env_flag("ENABLE_GESTURES", True) if enable_gestures is None else bool(enable_gestures)
        )
        self.unbounded_motion: bool = False
        self.auto_speaking_gestures: bool = True
        self.tts_engine_mode: str = "cosyvoice_stream"
        self._front_obstacle_m: Optional[float] = None
        self._left_obstacle_m: Optional[float] = None
        self._right_obstacle_m: Optional[float] = None
        self._mc_action_desc: str = "STAND_DEFAULT"
        self._mc_action_value: int = 200
        self._last_motion_status: str = "idle"
        self._lock = threading.Lock()
        self._teleop_active: bool = False
        self._teleop_vel: Tuple[float, float, float] = (0.0, 0.0, 0.0)
        self._teleop_deadline_mono: float = 0.0
        self._last_teleop_step_mono: float = 0.0

        self.gesture_history: List[str] = []
        self.expression_history: List[str] = []
        self.speech_history: List[SpeechRequest] = []
        self.motion_history: List[Dict[str, Any]] = []
        self.last_estop_reason: str = ""

    def get_capabilities(self) -> HalCapabilities:
        return HalCapabilities(
            backend_name="mock_x2_hal",
            supports_official_slam=False,
            supports_linkcraft_gestures=True,
            supports_head_expression_screen=True,
            supports_local_vqe=True,
        )

    def inject_door_closed(self, closed: bool) -> None:
        self._door_closed = closed

    def inject_crowd_blocked(self, blocked: bool) -> None:
        self._crowd_blocked = blocked

    def inject_front_obstacle(self, distance_m: Optional[float]) -> None:
        self._front_obstacle_m = None if distance_m is None else float(distance_m)

    def inject_obstacles(
        self,
        *,
        front_m: Optional[float] = None,
        left_m: Optional[float] = None,
        right_m: Optional[float] = None,
    ) -> None:
        self._front_obstacle_m = None if front_m is None else float(front_m)
        self._left_obstacle_m = None if left_m is None else float(left_m)
        self._right_obstacle_m = None if right_m is None else float(right_m)

    def inject_mc_action(self, action_desc: str, action_value: int = 0) -> None:
        with self._lock:
            self._mc_action_desc = str(action_desc or "UNKNOWN").strip().upper()
            self._mc_action_value = int(action_value)
            if not self.check_standing_posture()[0]:
                self.enable_locomotion = False
                self._teleop_active = False
                self._teleop_vel = (0.0, 0.0, 0.0)

    def check_standing_posture(self) -> Tuple[bool, str]:
        if self._estop_active:
            return False, "急停激活中，禁止运动"
        desc = (self._mc_action_desc or "STAND_DEFAULT").strip().upper()
        allowed = {"STAND_DEFAULT", "STAND_BODY_CONTROL", "LOCOMOTION_DEFAULT", "LOCOMOTION_STEP"}
        if desc not in allowed:
            cn_map = {
                "DAMPING_DEFAULT": "阻尼模式",
                "ZERO_TORQUE_DEFAULT": "零力矩模式",
                "PASSIVE_DEFAULT": "被动失能/未站立",
                "SIT_DOWN_DEFAULT": "坐姿模式",
                "CROUCH_DOWN_DEFAULT": "下蹲模式",
                "LIE_DOWN_DEFAULT": "卧姿模式",
                "SOFT_EMERGENCY_STOP": "软急停",
            }
            cn = cn_map.get(desc, desc)
            return False, f"当前处于{cn}({desc})，请先切换至站立模式(STAND_DEFAULT)后再运动"
        return True, "ok"

    def set_locomotion_enabled(self, enabled: bool) -> bool:
        if bool(enabled):
            ok, reason = self.check_standing_posture()
            if not ok:
                self.enable_locomotion = False
                self._last_motion_status = f"rejected:{reason}"
                return False
        self.enable_locomotion = bool(enabled)
        if not self.enable_locomotion:
            self.stop_teleop("locomotion_locked")
            self.stop_motion("locomotion_locked")
        return self.enable_locomotion

    def set_gestures_enabled(self, enabled: bool) -> bool:
        self.enable_gestures = bool(enabled)
        return self.enable_gestures

    def set_unbounded_motion(self, enabled: bool) -> bool:
        self.unbounded_motion = bool(enabled)
        return self.unbounded_motion

    def set_auto_speaking_gestures(self, enabled: bool) -> bool:
        self.auto_speaking_gestures = bool(enabled)
        return self.auto_speaking_gestures

    def set_tts_engine_mode(self, mode: str) -> str:
        norm = str(mode or "cosyvoice_stream").strip().lower()
        if norm in ("cosyvoice_stream", "hybrid_fast", "onboard_tts"):
            self.tts_engine_mode = norm
        return self.tts_engine_mode

    def stop_motion(self, reason: str = "operator_stop") -> bool:
        self.stop_teleop(reason=reason)
        self._last_motion_status = f"stopped:{reason}"
        return True

    def _integrate_teleop_step_locked(self, now_mono: float) -> None:
        if not self._teleop_active:
            return
        if self._estop_active or not self.enable_locomotion:
            self._teleop_active = False
            self._teleop_vel = (0.0, 0.0, 0.0)
            return
        if now_mono > self._teleop_deadline_mono:
            self._teleop_active = False
            self._teleop_vel = (0.0, 0.0, 0.0)
            self._last_motion_status = "teleop_watchdog_expired"
            return
        vx, vy, wz = self._teleop_vel
        if vx > 0.02 and self._front_obstacle_m is not None and self._front_obstacle_m < 0.45:
            self._teleop_active = False
            self._teleop_vel = (0.0, 0.0, 0.0)
            self._last_motion_status = f"blocked:front_obstacle({self._front_obstacle_m:.2f}m)"
            return
        dt = max(0.0, min(0.35, now_mono - self._last_teleop_step_mono))
        self._last_teleop_step_mono = now_mono
        if dt <= 0.0:
            return
        c, s = math.cos(self._pose.yaw), math.sin(self._pose.yaw)
        nx = round(self._pose.x + (c * vx - s * vy) * dt, 4)
        ny = round(self._pose.y + (s * vx + c * vy) * dt, 4)
        nyaw = round(math.atan2(math.sin(self._pose.yaw + wz * dt), math.cos(self._pose.yaw + wz * dt)), 4)
        self._pose = Pose2D(nx, ny, nyaw)

    def set_teleop_velocity(
        self,
        vx_mps: float,
        vy_mps: float,
        wz_rps: float,
        timeout_s: float = 0.4,
    ) -> Dict[str, Any]:
        vx = max(-0.20, min(0.35, float(vx_mps)))
        vy = max(-0.15, min(0.15, float(vy_mps)))
        wz = max(-0.30, min(0.30, float(wz_rps)))
        tout = max(0.15, min(0.50, float(timeout_s)))

        if abs(vx) < 1e-3 and abs(vy) < 1e-3 and abs(wz) < 1e-3:
            self.stop_teleop("zero_vel")
            return {
                "success": True,
                "vx_mps": 0.0,
                "vy_mps": 0.0,
                "wz_rps": 0.0,
                "teleop_active": False,
                "pose": asdict(self._pose),
                "message": "遥控速度已归零",
            }

        with self._lock:
            if self._estop_active:
                self._teleop_active = False
                self._teleop_vel = (0.0, 0.0, 0.0)
                self._last_motion_status = "rejected:estop_active"
                return {"success": False, "reason": "estop_active", "teleop_active": False, "message": "急停激活中，无法遥控。"}
            if not self.enable_locomotion:
                self._teleop_active = False
                self._teleop_vel = (0.0, 0.0, 0.0)
                self._last_motion_status = "rejected:locomotion_locked_safe_mode"
                return {
                    "success": False,
                    "reason": "locomotion_locked_safe_mode",
                    "teleop_active": False,
                    "message": "当前底盘处于安全锁定状态，请先解锁底盘后再试。",
                }
            posture_ok, posture_reason = self.check_standing_posture()
            if not posture_ok:
                self._teleop_active = False
                self._teleop_vel = (0.0, 0.0, 0.0)
                self._last_motion_status = f"rejected:{posture_reason}"
                return {
                    "success": False,
                    "reason": posture_reason,
                    "teleop_active": False,
                    "message": posture_reason,
                }
            if vx > 0.02 and self._front_obstacle_m is not None and self._front_obstacle_m < 0.45:
                self._teleop_active = False
                self._teleop_vel = (0.0, 0.0, 0.0)
                self._last_motion_status = f"blocked:front_obstacle({self._front_obstacle_m:.2f}m)"
                return {
                    "success": False,
                    "reason": "forward_obstacle_detected",
                    "front_obstacle_m": self._front_obstacle_m,
                    "teleop_active": False,
                    "message": f"前方 {self._front_obstacle_m:.2f} 米处检测到障碍物，触发 0.45 米避障急刹。",
                }
            now_mono = time.monotonic()
            was_active = self._teleop_active
            self._target = None
            if not self._estop_active:
                self._nav_state = "IDLE"
            self._teleop_vel = (round(vx, 3), round(vy, 3), round(wz, 3))
            self._teleop_deadline_mono = now_mono + tout
            if not was_active or self._last_teleop_step_mono <= 0.0:
                self._last_teleop_step_mono = now_mono - 0.05
            self._teleop_active = True
            self._integrate_teleop_step_locked(now_mono)
            self._last_motion_status = f"teleop(vx={vx:+.2f},vy={vy:+.2f},wz={wz:+.2f})"
            return {
                "success": True,
                "vx_mps": round(vx, 3),
                "vy_mps": round(vy, 3),
                "wz_rps": round(wz, 3),
                "timeout_s": round(tout, 2),
                "teleop_active": True,
                "pose": asdict(self._pose),
                "message": "已执行受限遥控速度",
            }

    def stop_teleop(self, reason: str = "teleop_stop") -> bool:
        with self._lock:
            self._teleop_active = False
            self._teleop_vel = (0.0, 0.0, 0.0)
            self._teleop_deadline_mono = 0.0
            self._last_motion_status = f"stopped:{reason}"
        return True

    def turn_body(self, angle_deg: float, blocking: bool = False) -> Dict[str, Any]:
        if self._estop_active:
            self._last_motion_status = "rejected:estop_active"
            return {"success": False, "reason": "estop_active", "message": "急停激活中，无法转向。"}
        posture_ok, posture_reason = self.check_standing_posture()
        if not posture_ok:
            self._last_motion_status = f"rejected:{posture_reason}"
            return {"success": False, "reason": posture_reason, "message": posture_reason}
        if not self.enable_locomotion:
            self._last_motion_status = "rejected:locomotion_locked_safe_mode"
            return {"success": False, "reason": "locomotion_locked_safe_mode", "message": "当前底盘处于安全锁定状态，无法转向。"}
        max_deg = 360.0 if self.unbounded_motion else 90.0
        clamped = max(-max_deg, min(max_deg, float(angle_deg)))
        pose = self.align_heading(delta_yaw_rad=math.radians(clamped))
        self._last_motion_status = f"completed:turn_body({clamped:+.1f}deg)"
        rec = {"type": "turn_body", "angle_deg": round(clamped, 1), "pose": asdict(pose)}
        self.motion_history.append(rec)
        return {"success": True, "angle_deg": round(clamped, 1), "pose": asdict(pose), "message": f"已原地转向 {round(clamped, 1)} 度。"}

    def move_relative(self, dx_m: float, dy_m: float = 0.0, blocking: bool = False) -> Dict[str, Any]:
        if self._estop_active:
            self._last_motion_status = "rejected:estop_active"
            return {"success": False, "reason": "estop_active", "message": "急停激活中，无法移动。"}
        posture_ok, posture_reason = self.check_standing_posture()
        if not posture_ok:
            self._last_motion_status = f"rejected:{posture_reason}"
            return {"success": False, "reason": posture_reason, "message": posture_reason}
        if not self.enable_locomotion:
            self._last_motion_status = "rejected:locomotion_locked_safe_mode"
            return {"success": False, "reason": "locomotion_locked_safe_mode", "message": "当前底盘处于安全锁定状态，无法移动。"}
        min_dx = -5.0 if self.unbounded_motion else -0.6
        max_dx = 15.0 if self.unbounded_motion else 1.0
        max_dy = 5.0 if self.unbounded_motion else 0.4
        dx = max(min_dx, min(max_dx, float(dx_m)))
        dy = max(-max_dy, min(max_dy, float(dy_m)))
        if dx > 0.02 and self._front_obstacle_m is not None and self._front_obstacle_m < 0.45:
            self._last_motion_status = f"blocked:front_obstacle({self._front_obstacle_m:.2f}m)"
            return {
                "success": False,
                "reason": "forward_obstacle_detected",
                "front_obstacle_m": self._front_obstacle_m,
                "message": f"前方 {self._front_obstacle_m:.2f} 米处检测到障碍物，触发 0.45 米避障急刹。",
            }
        if dy > 0.02 and self._left_obstacle_m is not None and self._left_obstacle_m < 0.38:
            self._last_motion_status = f"blocked:left_obstacle({self._left_obstacle_m:.2f}m)"
            return {
                "success": False,
                "reason": "left_obstacle_detected",
                "left_obstacle_m": self._left_obstacle_m,
                "message": f"左侧 {self._left_obstacle_m:.2f} 米处检测到障碍物，触发 0.38 米侧向避障制动。",
            }
        if dy < -0.02 and self._right_obstacle_m is not None and self._right_obstacle_m < 0.38:
            self._last_motion_status = f"blocked:right_obstacle({self._right_obstacle_m:.2f}m)"
            return {
                "success": False,
                "reason": "right_obstacle_detected",
                "right_obstacle_m": self._right_obstacle_m,
                "message": f"右侧 {self._right_obstacle_m:.2f} 米处检测到障碍物，触发 0.38 米侧向避障制动。",
            }
        # Transform body-frame (dx, dy) into world Pose2D
        c, s = math.cos(self._pose.yaw), math.sin(self._pose.yaw)
        wx = round(self._pose.x + c * dx - s * dy, 4)
        wy = round(self._pose.y + s * dx + c * dy, 4)
        self._pose = Pose2D(wx, wy, self._pose.yaw)
        self._last_motion_status = f"completed:move_relative(dx={dx:+.2f},dy={dy:+.2f})"
        rec = {"type": "move_relative", "dx_m": round(dx, 2), "dy_m": round(dy, 2), "pose": asdict(self._pose)}
        self.motion_history.append(rec)
        return {
            "success": True,
            "dx_m": round(dx, 2),
            "dy_m": round(dy, 2),
            "unbounded_motion": self.unbounded_motion,
            "pose": asdict(self._pose),
            "message": "已完成安全避障移动。" if self.unbounded_motion else "已完成短距微调移动。",
        }

    def navigate_to_pose(self, target: Pose2D, max_speed_mps: float = 0.5, *,
                         arrival_tolerance_m: Optional[float] = None, require_planner: bool = False,
                         align_final_yaw: bool = True, nav_task_id: str = "", nav_backend: str = "") -> bool:
        if self._estop_active:
            self._nav_state = "ESTOP"
            return False
        posture_ok, posture_reason = self.check_standing_posture()
        if not posture_ok:
            self._nav_state = "IDLE"
            self._last_motion_status = f"rejected:{posture_reason}"
            return False
        with self._lock:
            self._teleop_active = False
            self._teleop_vel = (0.0, 0.0, 0.0)
            self._target = Pose2D(target.x, target.y, target.yaw)
            self._target_tolerance_m = arrival_tolerance_m
            self._max_speed_mps = max(0.1, min(0.8, max_speed_mps))
            self._nav_state = "NAVIGATING"
            self._nav_task_id = str(nav_task_id or f"mock_{int(time.time() * 1000) % 100000}")
            self._nav_backend = str(nav_backend or "mock")
        return True

    def step_navigation(self, dt_s: float = 0.2) -> NavStatus:
        with self._lock:
            if self._estop_active:
                self._teleop_active = False
                self._teleop_vel = (0.0, 0.0, 0.0)
                self._nav_state = "ESTOP"
                return NavStatus(
                    state="ESTOP",
                    current_pose=Pose2D(self._pose.x, self._pose.y, self._pose.yaw),
                    target_pose=self._target,
                    reason=self.last_estop_reason or "emergency_stop",
                )

            if self._teleop_active:
                self._integrate_teleop_step_locked(time.monotonic())
                return NavStatus(
                    state="IDLE",
                    current_pose=Pose2D(self._pose.x, self._pose.y, self._pose.yaw),
                    reason=self._last_motion_status,
                )

            if self._target is None:
                self._nav_state = "IDLE"
                return NavStatus(
                    state="IDLE",
                    current_pose=Pose2D(self._pose.x, self._pose.y, self._pose.yaw),
                )

        dx = self._target.x - self._pose.x
        dy = self._target.y - self._pose.y
        dist = math.hypot(dx, dy)

        if self._door_closed:
            self._nav_state = "BLOCKED_DOOR"
            return NavStatus(
                state="BLOCKED_DOOR",
                current_pose=Pose2D(self._pose.x, self._pose.y, self._pose.yaw),
                target_pose=self._target,
                distance_remaining_m=round(dist, 3),
                door_blocked=True,
                reason="door_closed",
            )

        if self._crowd_blocked:
            self._nav_state = "BLOCKED_CROWD"
            return NavStatus(
                state="BLOCKED_CROWD",
                current_pose=Pose2D(self._pose.x, self._pose.y, self._pose.yaw),
                target_pose=self._target,
                distance_remaining_m=round(dist, 3),
                crowd_blocked=True,
                reason="crowd_blocked",
            )

        step_dist = self._max_speed_mps * max(0.05, dt_s)
        if self._target_tolerance_m is not None and dist <= self._target_tolerance_m:
            self._pose = Pose2D(self._pose.x, self._pose.y, self._target.yaw)
            self._nav_state = "ARRIVED"
            return NavStatus(state="ARRIVED", current_pose=self._pose, target_pose=self._target,
                             distance_remaining_m=round(dist, 3), reason="arrived")
        if dist <= step_dist or dist < 0.05:
            self._pose = Pose2D(self._target.x, self._target.y, self._target.yaw)
            self._nav_state = "ARRIVED"
            return NavStatus(
                state="ARRIVED",
                current_pose=Pose2D(self._pose.x, self._pose.y, self._pose.yaw),
                target_pose=self._target,
                distance_remaining_m=0.0,
                reason="arrived",
            )

        ratio = step_dist / dist
        self._pose = Pose2D(
            round(self._pose.x + dx * ratio, 4),
            round(self._pose.y + dy * ratio, 4),
            round(math.atan2(dy, dx), 4),
        )
        self._nav_state = "NAVIGATING"
        return NavStatus(
            state="NAVIGATING",
            current_pose=Pose2D(self._pose.x, self._pose.y, self._pose.yaw),
            target_pose=self._target,
            distance_remaining_m=round(dist - step_dist, 3),
        )

    def cancel_navigation(self) -> bool:
        self._target = None
        if not self._estop_active:
            self._nav_state = "IDLE"
        return True

    def align_heading(self, delta_yaw_rad: float, delta_x_m: float = 0.0, delta_y_m: float = 0.0) -> Pose2D:
        if self._estop_active:
            return Pose2D(self._pose.x, self._pose.y, self._pose.yaw)
        new_yaw = math.atan2(math.sin(self._pose.yaw + delta_yaw_rad), math.cos(self._pose.yaw + delta_yaw_rad))
        self._pose = Pose2D(
            round(self._pose.x + delta_x_m, 4),
            round(self._pose.y + delta_y_m, 4),
            round(new_yaw, 4),
        )
        return Pose2D(self._pose.x, self._pose.y, self._pose.yaw)

    def emergency_stop(self, reason: str = "operator_estop") -> None:
        with self._lock:
            self._estop_active = True
            self.last_estop_reason = reason
            self._nav_state = "ESTOP"
            self._speaking = False
            self._teleop_active = False
            self._teleop_vel = (0.0, 0.0, 0.0)
            self._teleop_deadline_mono = 0.0

    def clear_emergency_stop(self) -> None:
        self._estop_active = False
        self.last_estop_reason = ""
        if self._nav_state == "ESTOP":
            self._nav_state = "IDLE"

    def play_gesture(
        self,
        gesture_id: str,
        *,
        force_interrupt: bool = False,
        explicit: bool = False,
        speech_bound: bool = False,
    ) -> bool:
        if self._estop_active or not gesture_id or not self.enable_gestures:
            return False
        from .gesture_catalog import resolve_gesture_id

        canonical = resolve_gesture_id(gesture_id) or gesture_id
        self.gesture_history.append(canonical)
        return True

    def stop_gesture(self, reason: str = "manual") -> bool:
        return True

    def set_head_expression(self, expression_id: str) -> bool:
        if not expression_id:
            return False
        self.expression_history.append(expression_id)
        return True

    def speak(self, req: SpeechRequest) -> bool:
        if self._estop_active or self._muted:
            self._speaking = False
            return False
        if req.gesture_id:
            self.play_gesture(req.gesture_id, force_interrupt=True)
        elif self.auto_speaking_gestures and self.enable_gestures:
            self.play_gesture("speak", force_interrupt=False)
        if req.expression_id:
            self.set_head_expression(req.expression_id)
        elif self.auto_speaking_gestures:
            self.set_head_expression("warm_smile")
        self._speaking = True
        self.speech_history.append(req)
        return True

    def stop_speaking(self) -> None:
        self._speaking = False

    def set_muted(self, muted: bool) -> None:
        self._muted = muted
        if muted:
            self._speaking = False

    def get_speaker_volume(self) -> int:
        with self._lock:
            return int(self._speaker_volume)

    def set_speaker_volume(self, volume: int) -> Dict[str, Any]:
        clamped = max(0, min(100, int(round(float(volume)))))
        with self._lock:
            self._speaker_volume = clamped
        return {"success": True, "volume": clamped, "message": f"扬声器音量已设为 {clamped}%"}

    def get_audio_frontend_status(self) -> AudioFrontEndStatus:
        return AudioFrontEndStatus(
            builtin_cloud_disabled=self._builtin_cloud_disabled,
            local_vqe_active=self._local_vqe_active,
            aec_enabled=self._local_vqe_active,
            noise_suppression_enabled=self._local_vqe_active,
            notes="Mock LocalVQE active with built-in cloud disabled",
        )

    def set_builtin_cloud_interaction(self, enabled: bool) -> AudioFrontEndStatus:
        self._builtin_cloud_disabled = not enabled
        return self.get_audio_frontend_status()

    def get_telemetry(self) -> Dict[str, object]:
        with self._lock:
            self._integrate_teleop_step_locked(time.monotonic())
            dist_rem = 0.0
            target_dict = None
            if self._target is not None:
                dist_rem = round(math.hypot(self._target.x - self._pose.x, self._target.y - self._pose.y), 3)
                target_dict = {"x": self._target.x, "y": self._target.y, "yaw": self._target.yaw}
            return {
                "backend": "mock_x2_hal",
                "pose": {"x": self._pose.x, "y": self._pose.y, "yaw": self._pose.yaw},
                "nav_state": self._nav_state,
                "target_pose": target_dict,
                "distance_remaining_m": dist_rem,
                "estop_active": self._estop_active,
                "door_closed": self._door_closed,
                "crowd_blocked": self._crowd_blocked,
                "muted": self._muted,
                "speaker_volume": self._speaker_volume,
                "speaking": self._speaking,
                "enable_locomotion": self.enable_locomotion,
                "enable_gestures": self.enable_gestures,
                "unbounded_motion": self.unbounded_motion,
                "motion_max_dx_m": 15.0 if self.unbounded_motion else 1.0,
                "auto_speaking_gestures": self.auto_speaking_gestures,
                "tts_engine_mode": self.tts_engine_mode,
                "teleop_active": self._teleop_active,
                "front_obstacle_m": self._front_obstacle_m,
                "left_obstacle_m": self._left_obstacle_m,
                "right_obstacle_m": self._right_obstacle_m,
                "mc_action": self._mc_action_desc,
                "mc_action_value": self._mc_action_value,
                "motion_posture_ready": self.check_standing_posture()[0],
                "motion_block_reason": "" if self.check_standing_posture()[0] else self.check_standing_posture()[1],
                "last_motion_status": self._last_motion_status,
                "last_gesture": self.gesture_history[-1] if self.gesture_history else "",
                "last_expression": self.expression_history[-1] if self.expression_history else "",
                "last_speech": self.speech_history[-1].text if self.speech_history else "",
            }
