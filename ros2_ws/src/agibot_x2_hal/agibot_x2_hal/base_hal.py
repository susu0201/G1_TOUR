"""Abstract Hardware Abstraction Layer for AgiBot Lingxi X2."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
import math
from typing import Any, Dict, Optional, Tuple


@dataclass
class Pose2D:
    x: float = 0.0
    y: float = 0.0
    yaw: float = 0.0


@dataclass
class NavStatus:
    state: str = "IDLE"  # IDLE | NAVIGATING | ARRIVED | BLOCKED_DOOR | BLOCKED_CROWD | ESTOP | FAILED
    current_pose: Pose2D = field(default_factory=Pose2D)
    target_pose: Optional[Pose2D] = None
    distance_remaining_m: float = 0.0
    door_blocked: bool = False
    crowd_blocked: bool = False
    reason: str = ""
    detour_count: int = 0
    last_replan_reason: str = ""
    nav_task_id: str = ""
    nav_backend: str = ""
    lifecycle_state: str = "IDLE"  # IDLE | Pending | Accepted | Running | Cancelled | Failed | Succeeded


@dataclass
class SpeechRequest:
    text: str
    gesture_id: str = ""
    expression_id: str = ""
    interruptible: bool = True
    offline_audio_id: str = ""


@dataclass
class HalCapabilities:
    backend_name: str
    supports_official_slam: bool
    supports_linkcraft_gestures: bool
    supports_head_expression_screen: bool
    supports_local_vqe: bool


@dataclass
class AudioFrontEndStatus:
    builtin_cloud_disabled: bool
    local_vqe_active: bool
    aec_enabled: bool
    noise_suppression_enabled: bool
    notes: str = ""


class AgiBotX2HAL(ABC):
    """Unified HAL contract shared by MockX2HAL (Stage 1-2) and AimDKX2HAL (Stage 3)."""

    @abstractmethod
    def get_capabilities(self) -> HalCapabilities:
        """Return capability flags for the active HAL implementation."""

    @abstractmethod
    def navigate_to_pose(self, target: Pose2D, max_speed_mps: float = 0.5, *,
                         arrival_tolerance_m: Optional[float] = None, require_planner: bool = False,
                         align_final_yaw: bool = True) -> bool:
        """Start navigating toward target Pose2D with bipedal speed guardrail."""

    @abstractmethod
    def step_navigation(self, dt_s: float = 0.2) -> NavStatus:
        """Advance/poll navigation progress and return latest NavStatus."""

    @abstractmethod
    def cancel_navigation(self) -> bool:
        """Cancel any active navigation goal cleanly."""

    @abstractmethod
    def align_heading(self, delta_yaw_rad: float, delta_x_m: float = 0.0, delta_y_m: float = 0.0) -> Pose2D:
        """Perform final-approach micro-alignment toward a slightly moved device."""

    @abstractmethod
    def emergency_stop(self, reason: str = "operator_estop") -> None:
        """Immediately halt locomotion and speech output (Orin safety layer)."""

    @abstractmethod
    def clear_emergency_stop(self) -> None:
        """Clear software e-stop after safety check."""

    @abstractmethod
    def play_gesture(
        self,
        gesture_id: str,
        *,
        force_interrupt: bool = False,
        explicit: bool = False,
    ) -> bool:
        """Trigger a preset or LinkCraft upper-body gesture."""

    @abstractmethod
    def set_head_expression(self, expression_id: str) -> bool:
        """Update the head display facial expression."""

    @abstractmethod
    def speak(self, req: SpeechRequest) -> bool:
        """Play synthesized speech or pre-cached offline audio."""

    @abstractmethod
    def stop_speaking(self) -> None:
        """Interrupt active speech immediately (barge-in)."""

    @abstractmethod
    def set_muted(self, muted: bool) -> None:
        """Force mute or unmute audio output."""

    @abstractmethod
    def get_audio_frontend_status(self) -> AudioFrontEndStatus:
        """Report built-in cloud interaction disable state and LocalVQE status."""

    @abstractmethod
    def set_builtin_cloud_interaction(self, enabled: bool) -> AudioFrontEndStatus:
        """Enable or disable X2 built-in cloud dialogue service without killing LocalVQE."""

    @abstractmethod
    def get_telemetry(self) -> Dict[str, object]:
        """Return snapshot telemetry for FSM and Web Console."""

    def turn_body(self, angle_deg: float, blocking: bool = False) -> Dict[str, Any]:
        """Execute bounded in-place yaw rotation (+left / -right degrees)."""
        pose = self.align_heading(delta_yaw_rad=math.radians(float(angle_deg)))
        return {"success": True, "angle_deg": float(angle_deg), "pose": {"x": pose.x, "y": pose.y, "yaw": pose.yaw}}

    def move_relative(self, dx_m: float, dy_m: float = 0.0, blocking: bool = False) -> Dict[str, Any]:
        """Execute bounded relative body-frame translation (+forward, +left meters)."""
        pose = self.align_heading(delta_yaw_rad=0.0, delta_x_m=float(dx_m), delta_y_m=float(dy_m))
        return {"success": True, "dx_m": float(dx_m), "dy_m": float(dy_m), "pose": {"x": pose.x, "y": pose.y, "yaw": pose.yaw}}

    def stop_motion(self, reason: str = "operator_stop") -> bool:
        """Immediately halt any active relative motion or rotation."""
        return self.cancel_navigation()

    def set_teleop_velocity(
        self,
        vx_mps: float,
        vy_mps: float,
        wz_rps: float,
        timeout_s: float = 0.4,
    ) -> Dict[str, Any]:
        """Apply bounded continuous teleop velocity with mandatory deadman watchdog timeout."""
        return {"success": False, "reason": "teleop_not_supported", "message": "当前 HAL 不支持连续遥控"}

    def stop_teleop(self, reason: str = "teleop_stop") -> bool:
        """Immediately zero continuous teleop velocity and release input source if held."""
        return self.stop_motion(reason=reason)

    def set_locomotion_enabled(self, enabled: bool) -> bool:
        """Runtime toggle for safe-mode locomotion lock."""
        return bool(enabled)

    def set_gestures_enabled(self, enabled: bool) -> bool:
        """Runtime toggle for upper-body preset gestures."""
        return bool(enabled)

    def set_unbounded_motion(self, enabled: bool) -> bool:
        """Runtime toggle for removing the default 1.0m per-command range limit (continuous obstacle avoidance stays enforced)."""
        return bool(enabled)

    def set_auto_speaking_gestures(self, enabled: bool) -> bool:
        """Runtime toggle for automatic upper-body gestures while speaking."""
        return bool(enabled)

    def set_tts_engine_mode(self, mode: str) -> str:
        """Select playback TTS engine mode: cosyvoice_stream | hybrid_fast | onboard_tts."""
        norm = str(mode or "cosyvoice_stream").strip().lower()
        return norm if norm in ("cosyvoice_stream", "hybrid_fast", "onboard_tts") else "cosyvoice_stream"

    def check_standing_posture(self) -> Tuple[bool, str]:
        """Verify robot is in a valid standing/locomotion posture before motion commands."""
        return True, "ok"

    def get_speaker_volume(self) -> int:
        """Return current speaker playback volume percentage (0..100)."""
        return 70

    def set_speaker_volume(self, volume: int) -> Dict[str, Any]:
        """Set onboard speaker playback volume percentage (0..100)."""
        clamped = max(0, min(100, int(round(float(volume)))))
        return {"success": True, "volume": clamped, "message": f"扬声器音量已设为 {clamped}%"}

    def play_onboard_tts(self, text: str) -> bool:
        """Speak short text directly through the onboard TTS engine (fallback to speak())."""
        return self.speak(SpeechRequest(text=text))

    def trigger_speaking_gesture_once(self) -> bool:
        """Trigger one natural accompaniment gesture if enabled."""
        return False

    def stop_gesture(self, reason: str = "manual") -> bool:
        """Stop any active speech-bound or upper-body preset gesture and settle to neutral."""
        return False
