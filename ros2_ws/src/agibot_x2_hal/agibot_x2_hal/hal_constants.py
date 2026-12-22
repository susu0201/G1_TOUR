"""Shared AimDK X2 HAL constants, bounds, and angle/sleep utilities."""

from __future__ import annotations

import math
import sys
import time
from typing import Dict


def _hal_sleep(seconds: float) -> None:
    """Sleep helper forwarding through agibot_x2_hal.aimdk_x2_hal.time.sleep for test patching."""
    mod = sys.modules.get("agibot_x2_hal.aimdk_x2_hal")
    sleep_fn = getattr(getattr(mod, "time", None), "sleep", None) if mod is not None else None
    (sleep_fn or time.sleep)(seconds)


# Input sources that indicate exclusive human/cluster takeover even without recent velocity pulses;
# 'rc' and 'app_proxy' stay active as idle default sources on X2 Ultra after standing up and are checked
# dynamically via /aima/mc/locomotion/velocity active pulses instead.
EXCLUSIVE_BLOCKED_INPUT_SOURCES = frozenset({"vr", "linkswarm", "manual"})

# Verified against aimdk_msgs/McAction.idl & McFsmState.idl on X2 Ultra SN X220026BCZ0866
# Note: Stationary LOCOMOTION_DEFAULT (300) is also safe for upper-body gestures (arms/head) when vel=0.
GESTURE_ALLOWED_MC_ACTIONS = frozenset({"STAND_DEFAULT", "STAND_BODY_CONTROL", "JOINT_DEFAULT"})
GESTURE_ALLOWED_MC_ACTION_VALUES = frozenset({100, 200, 201})
GESTURE_STATIONARY_LOCO_ACTIONS = frozenset({"LOCOMOTION_DEFAULT"})
GESTURE_STATIONARY_LOCO_VALUES = frozenset({300})
GESTURE_BLOCKED_MC_ACTIONS = frozenset(
    {
        "UNKNOWN",
        "PASSIVE",
        "PASSIVE_DEFAULT",
        "EMERGENCY_STOP",
        "SOFT_EMERGENCY_STOP",
        "DAMPING",
        "DAMPING_DEFAULT",
        "ZERO_TORQUE",
        "ZERO_TORQUE_DEFAULT",
        "JOINT_FREEZE",
        "RUN_DEFAULT",
        "LOCOMOTION_STEP",
        "VR_REMOTE_CONTROLLER",
        "SIT_DOWN",
        "SIT_DOWN_DEFAULT",
        "CROUCH_DOWN",
        "CROUCH_DOWN_DEFAULT",
        "LIE_DOWN",
        "LIE_DOWN_DEFAULT",
        "STAND_UP_DEFAULT",
        "ASCEND_STAIRS",
        "DESCEND_STAIRS",
    }
)
_DANGEROUS_MC_ACTION_TOKENS = (
    "DAMPING",
    "PASSIVE",
    "SIT_DOWN",
    "ZERO_TORQUE",
    "EMERGENCY_STOP",
    "CROUCH",
    "LIE_DOWN",
    "FREEZE",
)
GESTURE_BLOCKED_MC_ACTION_VALUES = frozenset(
    {1, 2, 3, 4, 101, 301, 302, 400, 2000, 2002, 2004, 2005, 2006, 2008}
)
GESTURE_COOLDOWN_S = 1.0

# Safe bounded LLM micro-motion constants (Phase 4C)
MC_INPUT_SOURCE_NAME = "interaction"
MC_INPUT_SOURCE_PRIORITY = 50
MC_INPUT_SOURCE_TIMEOUT_MS = 1000
MOTION_ALLOWED_MC_ACTIONS = frozenset(
    {"STAND_DEFAULT", "STAND_BODY_CONTROL", "LOCOMOTION_DEFAULT", "LOCOMOTION_STEP"}
)
MOTION_ALLOWED_MC_ACTION_VALUES = frozenset({200, 201, 300, 302})

MC_ACTION_CN_LABELS: Dict[str, str] = {
    "STAND_DEFAULT": "站立模式",
    "STAND_BODY_CONTROL": "站立全身控制",
    "LOCOMOTION_DEFAULT": "行走模式",
    "LOCOMOTION_STEP": "踏步模式",
    "DAMPING_DEFAULT": "阻尼模式",
    "ZERO_TORQUE_DEFAULT": "零力矩模式",
    "PASSIVE_DEFAULT": "被动失能/未站立",
    "SOFT_EMERGENCY_STOP": "软急停",
    "SIT_DOWN_DEFAULT": "坐姿模式",
    "CROUCH_DOWN_DEFAULT": "下蹲模式",
    "LIE_DOWN_DEFAULT": "卧姿模式",
    "JOINT_FREEZE": "关节冻结",
    "STAND_UP_DEFAULT": "起身过渡中",
    "UNKNOWN": "未知运控态/未站立",
}

MAX_TURN_DEG = 90.0
MAX_ANGULAR_RAD_S = 0.35
MAX_TURN_DURATION_S = 5.5
MIN_DX_M = -0.6
MAX_DX_M = 1.0
MAX_DY_M = 0.4
MAX_LINEAR_MPS = 0.25
MAX_MOVE_DURATION_S = 6.0
UNBOUNDED_MIN_DX_M = -5.0
UNBOUNDED_MAX_DX_M = 15.0
UNBOUNDED_MAX_DY_M = 5.0
UNBOUNDED_MAX_TURN_DEG = 360.0
FORWARD_OBSTACLE_BRAKE_M = 0.72
FORWARD_OBSTACLE_SLOWDOWN_M = 1.35
LATERAL_OBSTACLE_BRAKE_M = 0.45
POST_MOTION_GESTURE_SETTLE_S = 2.2
PRE_MOTION_WAIST_IDLE_TIMEOUT_S = 4.5
# Must remain strictly < MC_INPUT_SOURCE_TIMEOUT_MS / 1000.0 (1.0s) so MC never drops interaction lease
MOTION_WARM_HOLD_S = 0.70
HYBRID_FAST_MAX_CHARS = 28
VALID_TTS_ENGINE_MODES = ("cosyvoice_stream", "hybrid_fast", "onboard_tts")
MAX_AUDIT_HISTORY = 200


def _wrap_angle_rad(rad: float) -> float:
    return math.atan2(math.sin(float(rad)), math.cos(float(rad)))


def _yaw_from_quat(qx: float, qy: float, qz: float, qw: float) -> float:
    siny_cosp = 2.0 * (qw * qz + qx * qy)
    cosy_cosp = 1.0 - 2.0 * (qy * qy + qz * qz)
    return math.atan2(siny_cosp, cosy_cosp)
