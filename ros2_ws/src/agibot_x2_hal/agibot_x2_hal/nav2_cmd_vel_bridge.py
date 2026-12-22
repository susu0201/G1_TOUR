"""Safety-gated Nav2 /cmd_vel -> AimDK McLocomotionVelocity & base_link obstacle cloud bridge."""
from __future__ import annotations

import json
import math
import time
from typing import Any, Dict, Optional, Tuple

from agibot_x2_hal.lidar_safety import fuse_front_obstacle_m, parse_camera_info_intrinsics
from agibot_x2_hal.sensor_geometry import NAV2_HARD_BRAKE_FRONT_M, NAV2_HARD_BRAKE_LATERAL_M

_ALLOWED_MC_DESCS = {"STAND_DEFAULT", "LOCOMOTION_DEFAULT"}
_ALLOWED_MC_VALUES = {200, 300}
_MANUAL_INPUT_SOURCES = {"vr", "linkswarm", "manual", "remote", "rc", "joystick"}
_LEASE_RPC_TIMEOUT_S: float = 1.0
_AIMDK_OK_STATES = {0, 1}  # CommonState.UNKNOWN=0 (only when code==0) / SUCCESS=1
WATCHDOG_TIMEOUT_S: float = 0.35
SAFETY_STATE_TIMEOUT_S: float = 3.0
MC_STATE_TIMEOUT_S: float = 2.0
SENSOR_TIMEOUT_S: float = 2.0
RC_OVERRIDE_COOLDOWN_S: float = 3.0
MAX_VX_MPS: float = 0.45
MIN_VX_MPS: float = -0.25
MAX_VY_MPS: float = 0.20
MAX_WZ_RAD_S: float = 0.65
SINGLE_SENSOR_MAX_WZ_RAD_S: float = 0.25
NO_RGBD_MAX_REVERSE_MPS: float = 0.15
NO_RGBD_MAX_LATERAL_MPS: float = 0.12

_SAFETY_BLOCK_STOP_REASONS = frozenset(
    {
        "non_finite_twist",
        "estop_active",
        "locomotion_locked",
        "rc_override_cooldown",
        "safety_state_stale",
        "mc_state_stale",
        "no_active_nav2_task",
        "safety_sensors_stale",
    }
)


def parse_aimdk_lease_response(resp: Any) -> Tuple[bool, str]:
    """Validate SetMcInputSource CommonTaskResponse strictly; None/missing/failure never succeeds."""
    if resp is None:
        return False, "none_response"
    inner = getattr(resp, "response", resp)
    if inner is None:
        return False, "none_inner_response"
    hdr = getattr(inner, "header", None)
    if hdr is None:
        return False, "missing_header"
    code = getattr(hdr, "code", None)
    if type(code) is not int or code != 0:
        return False, f"bad_code:{code!r}"
    state_obj = getattr(inner, "state", None)
    if state_obj is not None:
        st_val = getattr(state_obj, "value", state_obj)
        if type(st_val) is not int or st_val not in _AIMDK_OK_STATES:
            return False, f"bad_state:{st_val!r}"
    return True, "ok"


class Nav2SafetyGate:
    """Fail-closed velocity safety filter with single authoritative lease & nav-task state machine."""

    def __init__(
        self,
        *,
        hard_brake_front_m: float = NAV2_HARD_BRAKE_FRONT_M,
        hard_brake_lateral_m: float = NAV2_HARD_BRAKE_LATERAL_M,
        require_depth_info: bool = False,
        require_lease: bool = False,
        require_active_nav_task: bool = False,
    ) -> None:
        self.hard_brake_front_m = float(hard_brake_front_m)
        self.hard_brake_lateral_m = float(hard_brake_lateral_m)
        self.require_depth_info = bool(require_depth_info)
        self.require_lease = bool(require_lease)
        self.require_active_nav_task = bool(require_active_nav_task)

        self.estop: bool = False
        self.enable_locomotion: bool = False
        self.last_safety_state_mono: float = -1e9
        self._last_safety_pub_id: str = ""
        self._last_safety_seq: int = -1

        # Active navigation task ownership & task-level speed cap
        self.nav_active: bool = False
        self.nav_task_id: str = ""
        self.nav_backend: str = ""
        self.task_max_speed_mps: Optional[float] = None

        self.mc_action_desc: str = "UNKNOWN"
        self.mc_action_value: int = 0
        self.last_mc_state_mono: float = -1e9

        self.rc_override_until_mono: float = 0.0
        self.last_cmd_mono: float = -1e9

        # Independent sensor freshness & obstacle state (never conflate missing/stale with clear)
        self.lidar_valid: bool = False
        self.lidar_front_m: Optional[float] = None
        self.lidar_left_m: Optional[float] = None
        self.lidar_right_m: Optional[float] = None
        self.last_lidar_mono: float = -1e9
        self.lidar_error: str = "no_data"

        self.rgbd_valid: bool = False
        self.rgbd_front_m: Optional[float] = None
        self.last_rgbd_mono: float = -1e9
        self.rgbd_error: str = "no_data"
        self.depth_info_valid: bool = not self.require_depth_info
        self.depth_info_reason: str = "no_camera_info" if self.require_depth_info else "default_calibrated"

        self.front_obstacle_m: Optional[float] = None

        # Single authoritative lease state machine: IDLE | ACQUIRING | ACTIVE | RELEASING
        self.lease_state: str = "IDLE" if self.require_lease else "ACTIVE"
        self.lease_epoch: int = 0
        self.lease_req_mono: float = -1e9
        self.lease_rpc_timeout_s: float = _LEASE_RPC_TIMEOUT_S
        self.lease_last_error: str = ""

        self.last_block_reason: str = "init"

    @property
    def lease_confirmed(self) -> bool:
        return self.lease_state == "ACTIVE"

    @lease_confirmed.setter
    def lease_confirmed(self, value: bool) -> None:
        self.lease_state = "ACTIVE" if bool(value) else "IDLE"

    def begin_lease_acquire(self, now_mono: float) -> Optional[int]:
        now = float(now_mono)
        if self.lease_state == "ACTIVE":
            return None
        if self.lease_state in ("ACQUIRING", "RELEASING") and (now - self.lease_req_mono) < self.lease_rpc_timeout_s:
            return None
        self.lease_epoch += 1
        self.lease_state = "ACQUIRING"
        self.lease_req_mono = now
        self.lease_last_error = ""
        return self.lease_epoch

    def begin_lease_release(self, now_mono: float) -> Optional[int]:
        now = float(now_mono)
        if self.lease_state == "IDLE":
            return None
        if self.lease_state == "RELEASING" and (now - self.lease_req_mono) < self.lease_rpc_timeout_s:
            return None
        self.lease_epoch += 1
        self.lease_state = "RELEASING"
        self.lease_req_mono = now
        return self.lease_epoch

    def invalidate_lease(self, reason: str = "") -> None:
        self.lease_epoch += 1
        self.lease_state = "IDLE"
        self.lease_req_mono = -1e9
        if reason:
            self.lease_last_error = str(reason)

    def complete_lease_response(self, epoch: int, action_val: int, resp: Any, now_mono: Optional[float] = None) -> bool:
        del now_mono
        if int(epoch) != int(self.lease_epoch):
            return False  # Stale response from superseded acquire/release/invalidate
        ok, reason = parse_aimdk_lease_response(resp)
        if int(action_val) == 2001:
            if ok and self.lease_state == "ACQUIRING":
                self.lease_state = "ACTIVE"
                self.lease_last_error = ""
                return True
            self.lease_state = "IDLE"
            self.lease_last_error = reason
            return False
        if int(action_val) == 2002:
            self.lease_state = "IDLE"
            self.lease_last_error = "" if ok else reason
            return ok
        return False

    def update_safety_state(
        self,
        *,
        estop: Optional[bool] = None,
        enable_locomotion: Optional[bool] = None,
        now_mono: Optional[float] = None,
    ) -> bool:
        # Fail-safe latch: an explicit E-STOP=True is always honored immediately without renewing unlock freshness.
        if estop is True and enable_locomotion is None:
            self.estop = True
            return True
        if type(estop) is not bool or type(enable_locomotion) is not bool:
            return False
        self.estop = estop
        self.enable_locomotion = enable_locomotion
        self.last_safety_state_mono = time.monotonic() if now_mono is None else float(now_mono)
        return True

    def apply_safety_gate_payload(
        self,
        data: Any,
        *,
        now_mono: Optional[float] = None,
        now_wall: Optional[float] = None,
    ) -> Tuple[bool, str]:
        if not isinstance(data, dict):
            return False, "not_dict"
        estop = data.get("estop")
        enable_loco = data.get("enable_locomotion")
        # Latch immediate E-STOP even if the remainder of payload is incomplete.
        if estop is True and type(enable_loco) is not bool:
            self.estop = True
            self.nav_active = False
            self.nav_task_id = ""
            self.task_max_speed_mps = None
            return False, "estop_latched_incomplete_payload"
        if type(estop) is not bool or type(enable_loco) is not bool:
            return False, "missing_or_non_bool_fields"
        raw_ts = data.get("ts")
        if isinstance(raw_ts, bool) or not isinstance(raw_ts, (int, float)) or not math.isfinite(float(raw_ts)):
            return False, "missing_or_invalid_ts"
        wall_now = time.time() if now_wall is None else float(now_wall)
        if abs(wall_now - float(raw_ts)) > SAFETY_STATE_TIMEOUT_S:
            return False, "stale_payload_ts"
        pub_id = str(data.get("publisher_id") or "").strip()
        raw_seq = data.get("seq")
        if pub_id and raw_seq is not None:
            if isinstance(raw_seq, bool) or not isinstance(raw_seq, int):
                return False, "invalid_seq"
            if pub_id == self._last_safety_pub_id and raw_seq <= self._last_safety_seq:
                return False, "non_monotonic_seq"
            self._last_safety_pub_id = pub_id
            self._last_safety_seq = raw_seq

        now = time.monotonic() if now_mono is None else float(now_mono)
        self.estop = estop
        self.enable_locomotion = enable_loco
        self.last_safety_state_mono = now

        # Synchronize navigation task ownership & task-level speed cap
        prev_task = self.nav_task_id
        prev_active = self.nav_active
        raw_nav_active = data.get("nav_active")
        raw_task_id = data.get("nav_task_id")
        raw_backend = data.get("nav_backend")
        raw_speed = data.get("max_speed_mps")
        if type(raw_nav_active) is bool:
            self.nav_active = raw_nav_active
        else:
            self.nav_active = False
        self.nav_task_id = str(raw_task_id or "").strip() if self.nav_active else ""
        self.nav_backend = str(raw_backend or "").strip().lower() if self.nav_active else ""
        if (
            self.nav_active
            and not isinstance(raw_speed, bool)
            and isinstance(raw_speed, (int, float))
            and math.isfinite(float(raw_speed))
            and float(raw_speed) > 0.0
        ):
            self.task_max_speed_mps = min(MAX_VX_MPS, float(raw_speed))
        else:
            self.task_max_speed_mps = None

        if (prev_active and not self.nav_active) or (prev_task and self.nav_task_id != prev_task):
            self.last_cmd_mono = -1e9
        return True, "ok"

    def update_mc_state(
        self,
        action_desc: str,
        action_value: int,
        *,
        input_source: str = "",
        now_mono: Optional[float] = None,
    ) -> None:
        now = time.monotonic() if now_mono is None else float(now_mono)
        self.mc_action_desc = str(action_desc or "UNKNOWN").strip().upper()
        self.mc_action_value = int(action_value)
        self.last_mc_state_mono = now
        src_l = str(input_source or "").strip().lower()
        if src_l in _MANUAL_INPUT_SOURCES:
            self.trigger_rc_override(now)

    def update_lidar_observation(
        self,
        front_obstacle_m: Optional[float],
        *,
        valid: bool = True,
        left_m: Optional[float] = None,
        right_m: Optional[float] = None,
        now_mono: Optional[float] = None,
        error: str = "",
    ) -> None:
        now = time.monotonic() if now_mono is None else float(now_mono)
        self.lidar_valid = bool(valid) and not error
        self.lidar_error = str(error or ("" if self.lidar_valid else "invalid"))
        if self.lidar_valid:
            self.lidar_front_m = front_obstacle_m
            self.lidar_left_m = left_m
            self.lidar_right_m = right_m
            self.last_lidar_mono = now
        else:
            self.lidar_front_m = None
            self.lidar_left_m = None
            self.lidar_right_m = None
        self._refresh_front_summary(now)

    def update_rgbd_observation(
        self,
        front_obstacle_m: Optional[float],
        *,
        valid: bool = True,
        now_mono: Optional[float] = None,
        error: str = "",
    ) -> None:
        now = time.monotonic() if now_mono is None else float(now_mono)
        self.rgbd_valid = bool(valid) and not error
        self.rgbd_error = str(error or ("" if self.rgbd_valid else "invalid"))
        if self.rgbd_valid:
            self.rgbd_front_m = front_obstacle_m
            self.last_rgbd_mono = now
        else:
            self.rgbd_front_m = None
        self._refresh_front_summary(now)

    def set_depth_info_status(self, valid: bool, reason: str = "") -> None:
        self.depth_info_valid = bool(valid)
        self.depth_info_reason = str(reason or ("ok" if valid else "invalid_camera_info"))
        if not self.depth_info_valid:
            self.rgbd_valid = False
            self.rgbd_front_m = None
            self.rgbd_error = self.depth_info_reason

    def sensor_health(self, now_mono: float) -> Dict[str, Any]:
        now = float(now_mono)
        lidar_fresh = self.lidar_valid and (0.0 <= (now - self.last_lidar_mono) <= SENSOR_TIMEOUT_S)
        rgbd_fresh = self.rgbd_valid and self.depth_info_valid and (0.0 <= (now - self.last_rgbd_mono) <= SENSOR_TIMEOUT_S)
        return {
            "lidar_fresh": lidar_fresh,
            "lidar_error": self.lidar_error if not lidar_fresh else "",
            "rgbd_fresh": rgbd_fresh,
            "rgbd_error": self.rgbd_error if self.depth_info_valid else self.depth_info_reason,
            "depth_info_valid": self.depth_info_valid,
            "depth_info_reason": self.depth_info_reason,
            "safety_state_fresh": 0.0 <= (now - self.last_safety_state_mono) <= SAFETY_STATE_TIMEOUT_S,
            "mc_state_fresh": 0.0 <= (now - self.last_mc_state_mono) <= MC_STATE_TIMEOUT_S,
            "nav_active": self.nav_active,
            "nav_task_id": self.nav_task_id,
            "nav_backend": self.nav_backend,
            "task_max_speed_mps": self.task_max_speed_mps,
            "lease_state": self.lease_state,
            "lease_active": self.lease_confirmed,
            "lease_last_error": self.lease_last_error,
        }

    def _refresh_front_summary(self, now_mono: float) -> None:
        h = self.sensor_health(now_mono)
        l_val = self.lidar_front_m if h["lidar_fresh"] else None
        r_val = self.rgbd_front_m if h["rgbd_fresh"] else None
        self.front_obstacle_m = fuse_front_obstacle_m(l_val, r_val)

    def trigger_rc_override(self, now_mono: float) -> None:
        self.rc_override_until_mono = max(self.rc_override_until_mono, float(now_mono) + RC_OVERRIDE_COOLDOWN_S)

    def note_cmd_received(self, now_mono: float) -> None:
        self.last_cmd_mono = float(now_mono)

    def evaluate_twist(
        self,
        vx: float,
        vy: float,
        wz: float,
        now_mono: float,
    ) -> Tuple[float, float, float, str, bool]:
        """Return (vx, vy, wz, reason, wants_motion) where wants_motion=True permits lease acquisition."""
        now = float(now_mono)
        if not all(map(math.isfinite, (vx, vy, wz))):
            self.last_block_reason = "non_finite_twist"
            return (0.0, 0.0, 0.0, "non_finite_twist", False)
        if self.estop:
            self.last_block_reason = "estop_active"
            return (0.0, 0.0, 0.0, "estop_active", False)
        if not self.enable_locomotion:
            self.last_block_reason = "locomotion_locked"
            return (0.0, 0.0, 0.0, "locomotion_locked", False)
        if (now - self.last_safety_state_mono) > SAFETY_STATE_TIMEOUT_S:
            self.last_block_reason = "safety_state_stale"
            return (0.0, 0.0, 0.0, "safety_state_stale", False)
        if (now - self.last_mc_state_mono) > MC_STATE_TIMEOUT_S:
            self.last_block_reason = "mc_state_stale"
            return (0.0, 0.0, 0.0, "mc_state_stale", False)
        if self.mc_action_desc not in _ALLOWED_MC_DESCS or self.mc_action_value not in _ALLOWED_MC_VALUES:
            reason = f"mc_posture_blocked:{self.mc_action_desc}"
            self.last_block_reason = reason
            return (0.0, 0.0, 0.0, reason, False)
        if now < self.rc_override_until_mono:
            self.last_block_reason = "rc_override_cooldown"
            return (0.0, 0.0, 0.0, "rc_override_cooldown", False)
        if (now - self.last_cmd_mono) > WATCHDOG_TIMEOUT_S:
            self.last_block_reason = "watchdog_timeout"
            return (0.0, 0.0, 0.0, "watchdog_timeout", False)
        if self.require_active_nav_task and (
            not self.nav_active or not self.nav_task_id or self.nav_backend != "nav2"
        ):
            self.last_block_reason = "no_active_nav2_task"
            return (0.0, 0.0, 0.0, "no_active_nav2_task", False)

        eff_vx_max = MAX_VX_MPS
        if self.task_max_speed_mps is not None and self.task_max_speed_mps > 0.0:
            eff_vx_max = min(MAX_VX_MPS, float(self.task_max_speed_mps))
        eff_vx_min = max(MIN_VX_MPS, -eff_vx_max)
        eff_vy_max = min(MAX_VY_MPS, eff_vx_max)

        reason = "ok"
        f_vx = max(eff_vx_min, min(eff_vx_max, float(vx)))
        f_vy = max(-eff_vy_max, min(eff_vy_max, float(vy)))
        f_wz = max(-MAX_WZ_RAD_S, min(MAX_WZ_RAD_S, float(wz)))

        if self.task_max_speed_mps is not None and self.task_max_speed_mps > 0.0:
            planar = math.hypot(f_vx, f_vy)
            if planar > eff_vx_max > 0.0:
                scale = eff_vx_max / planar
                f_vx *= scale
                f_vy *= scale

        health = self.sensor_health(now)
        lidar_fresh = bool(health["lidar_fresh"])
        rgbd_fresh = bool(health["rgbd_fresh"])

        # Dual-sensor failure: fail-closed completely (zero vx, vy, wz including reverse & rotation).
        if not lidar_fresh and not rgbd_fresh:
            self.last_block_reason = "safety_sensors_stale"
            return (0.0, 0.0, 0.0, "safety_sensors_stale", False)

        # Single-sensor failure: conservative envelope.
        if not lidar_fresh:
            if abs(f_vx) > 0.0 or abs(f_vy) > 0.0:
                f_vx = 0.0
                f_vy = 0.0
                reason = "lidar_stale"
            f_wz = max(-SINGLE_SENSOR_MAX_WZ_RAD_S, min(SINGLE_SENSOR_MAX_WZ_RAD_S, f_wz))
        elif not rgbd_fresh:
            if f_vx > 0.0:
                f_vx = 0.0
                reason = "rgbd_stale" if self.depth_info_valid else f"depth_info_invalid:{self.depth_info_reason}"
            f_vx = max(-NO_RGBD_MAX_REVERSE_MPS, f_vx)
            f_vy = max(-NO_RGBD_MAX_LATERAL_MPS, min(NO_RGBD_MAX_LATERAL_MPS, f_vy))

        if f_vx > 0.0 and self.front_obstacle_m is not None and self.front_obstacle_m < self.hard_brake_front_m:
            f_vx = 0.0
            reason = "hard_brake_forward"

        if lidar_fresh and (
            (f_vy > 0.0 and self.lidar_left_m is not None and self.lidar_left_m < self.hard_brake_lateral_m)
            or (f_vy < 0.0 and self.lidar_right_m is not None and self.lidar_right_m < self.hard_brake_lateral_m)
        ):
            f_vy = 0.0
            reason = "hard_brake_lateral"

        wants_motion = abs(f_vx) > 1e-3 or abs(f_vy) > 1e-3 or abs(f_wz) > 1e-3
        if wants_motion and not self.lease_confirmed:
            self.last_block_reason = "lease_unconfirmed"
            return (0.0, 0.0, 0.0, "lease_unconfirmed", True)

        self.last_block_reason = reason
        return (f_vx, f_vy, f_wz, reason, wants_motion)

    def filter_twist(
        self,
        vx: float,
        vy: float,
        wz: float,
        now_mono: float,
    ) -> Tuple[float, float, float, str]:
        f_vx, f_vy, f_wz, reason, _ = self.evaluate_twist(vx, vy, wz, now_mono)
        return (f_vx, f_vy, f_wz, reason)


def main(args: Optional[list[str]] = None) -> None:
    import numpy as np
    import rclpy
    from geometry_msgs.msg import Twist
    from rclpy.node import Node
    from rclpy.qos import DurabilityPolicy, HistoryPolicy, QoSProfile, ReliabilityPolicy
    from sensor_msgs.msg import CameraInfo, Image, PointCloud2, PointField
    from std_msgs.msg import String

    from aimdk_msgs.msg import (
        CommonRequest,
        McAction,
        McActionCommand,
        McCommonState,
        McInputAction,
        McInputSource,
        McLocomotionVelocity,
        RequestHeader,
    )
    from aimdk_msgs.srv import SetMcAction, SetMcInputSource
    from agibot_x2_hal.lidar_safety import (
        HEAD_DEPTH_INTRINSICS,
        evaluate_head_depth_safety,
        evaluate_lidar_safety,
        filter_robot_body_points,
    )

    _PC2_FIELDS = [
        PointField(name="x", offset=0, datatype=PointField.FLOAT32, count=1),
        PointField(name="y", offset=4, datatype=PointField.FLOAT32, count=1),
        PointField(name="z", offset=8, datatype=PointField.FLOAT32, count=1),
    ]

    class X2Nav2CmdVelBridgeNode(Node):
        def __init__(self) -> None:
            super().__init__("x2_nav2_cmd_vel_bridge")
            self.gate = Nav2SafetyGate(
                require_depth_info=True,
                require_lease=True,
                require_active_nav_task=True,
            )
            self._cmd_vel: Tuple[float, float, float] = (0.0, 0.0, 0.0)
            self._seq: int = 0
            self._last_nonzero_mono: float = -1e9
            self._last_mc_mode_req_mono: float = -1e9
            self._last_status_pub_mono: float = -1e9
            self._last_published_reason: str = ""
            self._last_warn_mono: Dict[str, float] = {}

            self._lidar_obs_pts: Any = np.empty((0, 3), dtype=np.float32)
            self._rgbd_obs_pts: Any = np.empty((0, 3), dtype=np.float32)
            self._depth_intrinsics = HEAD_DEPTH_INTRINSICS
            self._last_depth_proc_mono: float = -1e9
            self._last_cloud_pub_mono: float = -1e9

            be_qos = QoSProfile(
                depth=5,
                history=HistoryPolicy.KEEP_LAST,
                reliability=ReliabilityPolicy.BEST_EFFORT,
                durability=DurabilityPolicy.VOLATILE,
            )
            volatile_rel_qos = QoSProfile(
                depth=5,
                history=HistoryPolicy.KEEP_LAST,
                reliability=ReliabilityPolicy.RELIABLE,
                durability=DurabilityPolicy.VOLATILE,
            )
            transient_rel_qos = QoSProfile(
                depth=5,
                history=HistoryPolicy.KEEP_LAST,
                reliability=ReliabilityPolicy.RELIABLE,
                durability=DurabilityPolicy.TRANSIENT_LOCAL,
            )
            self.create_subscription(Twist, "/cmd_vel_nav", self._on_cmd_vel, 10)
            self.create_subscription(McCommonState, "/aima/mc/common/state", self._on_mc_state, be_qos)
            self.create_subscription(
                PointCloud2, "/aima/hal/sensor/lidar_chest_front/lidar_pointcloud", self._on_lidar, be_qos
            )
            self.create_subscription(
                Image, "/aima/hal/sensor/rgbd_head_front/depth_image", self._on_depth_image, be_qos
            )
            self.create_subscription(
                CameraInfo, "/aima/hal/sensor/rgbd_head_front/depth_camera_info", self._on_depth_info, be_qos
            )
            # VOLATILE durability prevents replaying stale enable_locomotion=True across process restarts.
            self.create_subscription(String, "/x2/safety_gate_state", self._on_safety_gate, volatile_rel_qos)
            self.create_subscription(McLocomotionVelocity, "/aima/mc/locomotion/velocity", self._on_ext_vel, be_qos)

            self._vel_pub = self.create_publisher(McLocomotionVelocity, "/aima/mc/locomotion/velocity", be_qos)
            self._obs_cloud_pub = self.create_publisher(PointCloud2, "/x2/safety_obstacles_cloud", be_qos)
            self._status_pub = self.create_publisher(String, "/x2/nav2_safety_bridge_status", transient_rel_qos)
            self._input_srv = self.create_client(SetMcInputSource, "/aimdk_5Fmsgs/srv/SetMcInputSource")
            self._action_srv = self.create_client(SetMcAction, "/aimdk_5Fmsgs/srv/SetMcAction")
            self.create_timer(0.05, self._tick_20hz)
            self.get_logger().info(
                f"x2_nav2_cmd_vel_bridge ready (fail-closed E1R+RGB-D+MC+estop+lease+task gate, hard_brake={self.gate.hard_brake_front_m:.2f}m)"
            )

        def _warn_throttled(self, key: str, msg: str, period_s: float = 4.0) -> None:
            now = time.monotonic()
            if (now - self._last_warn_mono.get(key, -1e9)) >= period_s:
                self._last_warn_mono[key] = now
                self.get_logger().warn(msg)

        def _make_common_request(self) -> Any:
            return CommonRequest(header=RequestHeader(stamp=self.get_clock().now().to_msg()))

        def _maybe_publish_obstacle_cloud(self, now: float) -> None:
            if (now - self._last_cloud_pub_mono) < 0.16:
                return
            self._last_cloud_pub_mono = now
            parts = []
            h = self.gate.sensor_health(now)
            if h["lidar_fresh"] and len(self._lidar_obs_pts) > 0:
                parts.append(self._lidar_obs_pts)
            if h["rgbd_fresh"] and len(self._rgbd_obs_pts) > 0:
                parts.append(self._rgbd_obs_pts)
            pts = np.vstack(parts) if len(parts) > 1 else (parts[0] if parts else np.empty((0, 3), dtype=np.float32))
            if len(pts) > 2800:
                step = max(1, len(pts) // 2800)
                pts = pts[::step][:2800]
            msg = PointCloud2()
            msg.header.stamp = self.get_clock().now().to_msg()
            msg.header.frame_id = "base_link"
            msg.height = 1
            msg.width = int(len(pts))
            msg.fields = _PC2_FIELDS
            msg.is_bigendian = False
            msg.point_step = 12
            msg.row_step = 12 * int(len(pts))
            msg.is_dense = True
            msg.data = np.asarray(pts, dtype="<f4").tobytes() if len(pts) else b""
            self._obs_cloud_pub.publish(msg)

        def _maybe_publish_bridge_status(self, now: float, reason: str) -> None:
            if reason == self._last_published_reason and (now - self._last_status_pub_mono) < 1.0:
                return
            if reason != self._last_published_reason:
                self.get_logger().info(f"Nav2 safety gate state -> {reason}")
            self._last_published_reason = reason
            self._last_status_pub_mono = now
            h = self.gate.sensor_health(now)
            payload = {
                "reason": reason,
                "estop": self.gate.estop,
                "enable_locomotion": self.gate.enable_locomotion,
                "mc_action_desc": self.gate.mc_action_desc,
                "mc_action_value": self.gate.mc_action_value,
                "front_obstacle_m": self.gate.front_obstacle_m,
                **h,
                "ts": round(time.time(), 3),
            }
            self._status_pub.publish(String(data=json.dumps(payload, ensure_ascii=False)))

        def _on_cmd_vel(self, msg: Twist) -> None:
            now = time.monotonic()
            self._cmd_vel = (float(msg.linear.x), float(msg.linear.y), float(msg.angular.z))
            self.gate.note_cmd_received(now)

        def _on_mc_state(self, msg: McCommonState) -> None:
            action_info = getattr(msg, "action_info", None)
            if action_info is not None:
                desc = getattr(action_info, "action_desc", "")
                cur_act = getattr(action_info, "current_action", None)
                val = getattr(cur_act, "value", cur_act) if cur_act is not None else 0
            else:
                desc = getattr(msg, "action_desc", "")
                val = getattr(msg, "action", 0)
            inp = getattr(msg, "input_source", None)
            inp_name = getattr(inp, "name", "") if inp is not None else ""
            self.gate.update_mc_state(str(desc or "UNKNOWN"), int(val or 0), input_source=str(inp_name or ""), now_mono=time.monotonic())

        def _on_depth_info(self, msg: CameraInfo) -> None:
            intr, reason = parse_camera_info_intrinsics(msg)
            if intr is not None:
                self._depth_intrinsics = intr
                self.gate.set_depth_info_status(True, "ok")
            else:
                self._rgbd_obs_pts = np.empty((0, 3), dtype=np.float32)
                self.gate.set_depth_info_status(False, reason)
                self._warn_throttled("depth_info", f"Invalid depth CameraInfo rejected: {reason}")

        def _on_lidar(self, msg: PointCloud2) -> None:
            now = time.monotonic()
            try:
                res = evaluate_lidar_safety(msg)
            except Exception as exc:
                self._lidar_obs_pts = np.empty((0, 3), dtype=np.float32)
                self.gate.update_lidar_observation(None, valid=False, now_mono=now, error=f"decode:{exc}")
                self._warn_throttled("lidar_decode", f"Chest LiDAR decode failed: {exc}")
                return
            pts_base = res.get("points_base")
            if not isinstance(pts_base, np.ndarray) or pts_base.ndim != 2 or len(pts_base) == 0:
                self._lidar_obs_pts = np.empty((0, 3), dtype=np.float32)
                self.gate.update_lidar_observation(None, valid=False, now_mono=now, error="empty_cloud")
                return
            cleaned = filter_robot_body_points(pts_base)
            finite_mask = np.isfinite(cleaned[:, 0]) & np.isfinite(cleaned[:, 1]) & np.isfinite(cleaned[:, 2])
            if not np.any(finite_mask):
                self._lidar_obs_pts = np.empty((0, 3), dtype=np.float32)
                self.gate.update_lidar_observation(None, valid=False, now_mono=now, error="non_finite_cloud")
                return
            mask = (
                finite_mask
                & (cleaned[:, 2] >= 0.10)
                & (cleaned[:, 2] <= 1.65)
                & ((cleaned[:, 0] ** 2 + cleaned[:, 1] ** 2) <= 5.0 ** 2)
            )
            sub = np.asarray(cleaned[mask], dtype=np.float32)
            if len(sub) > 1500:
                sub = sub[:: max(1, len(sub) // 1500)][:1500]
            self._lidar_obs_pts = sub
            self.gate.update_lidar_observation(
                res.get("front_obstacle_m"),
                valid=True,
                left_m=res.get("left_obstacle_m"),
                right_m=res.get("right_obstacle_m"),
                now_mono=now,
            )
            self._maybe_publish_obstacle_cloud(now)

        def _on_depth_image(self, msg: Image) -> None:
            now = time.monotonic()
            if (now - self._last_depth_proc_mono) < 0.10:
                return
            if not self.gate.depth_info_valid:
                self._rgbd_obs_pts = np.empty((0, 3), dtype=np.float32)
                self.gate.update_rgbd_observation(None, valid=False, now_mono=now, error=self.gate.depth_info_reason)
                return
            stamp = getattr(getattr(msg, "header", None), "stamp", None)
            if stamp is not None:
                st_s = float(getattr(stamp, "sec", 0) or 0) + float(getattr(stamp, "nanosec", 0) or 0) * 1e-9
                if st_s > 1_000_000_000.0 and abs(time.time() - st_s) > SENSOR_TIMEOUT_S:
                    self._rgbd_obs_pts = np.empty((0, 3), dtype=np.float32)
                    self.gate.update_rgbd_observation(None, valid=False, now_mono=now, error="stale_depth_stamp")
                    return
            w = int(getattr(msg, "width", 0) or 0)
            h = int(getattr(msg, "height", 0) or 0)
            if w < 16 or h < 16:
                self._rgbd_obs_pts = np.empty((0, 3), dtype=np.float32)
                self.gate.update_rgbd_observation(None, valid=False, now_mono=now, error="invalid_dimensions")
                return
            enc = str(getattr(msg, "encoding", "") or "").lower()
            step = int(getattr(msg, "step", 0) or 0)
            big = bool(getattr(msg, "is_bigendian", 0))
            try:
                raw = memoryview(getattr(msg, "data", b""))
                if "32fc1" in enc:
                    row_elems = max(w, step // 4) if step else w
                    f_arr = np.frombuffer(raw, dtype=">f4" if big else "<f4", count=h * row_elems).reshape(h, row_elems)[:, :w]
                    mm = np.where(np.isfinite(f_arr) & (f_arr > 0.0), f_arr * 1000.0, 0.0)
                    arr = np.clip(np.rint(mm), 0, 65535).astype(np.uint16)
                elif "16uc1" in enc or "mono16" in enc:
                    row_elems = max(w, step // 2) if step else w
                    arr = np.frombuffer(raw, dtype=">u2" if big else "<u2", count=h * row_elems).reshape(h, row_elems)[:, :w]
                else:
                    self._rgbd_obs_pts = np.empty((0, 3), dtype=np.float32)
                    self.gate.update_rgbd_observation(None, valid=False, now_mono=now, error=f"unsupported_enc:{enc}")
                    return
                fx, fy, cx, cy, iw, ih = self._depth_intrinsics
                evidence: Dict[str, Any] = {}
                front_m, obs_pts = evaluate_head_depth_safety(
                    arr, fx=fx, fy=fy, cx=cx, cy=cy, intrinsics_size=(iw, ih), rotate_deg=180, evidence=evidence
                )
                if not evidence.get("valid_depth", False):
                    self._rgbd_obs_pts = np.empty((0, 3), dtype=np.float32)
                    self.gate.update_rgbd_observation(
                        None,
                        valid=False,
                        now_mono=now,
                        error=str(evidence.get("error") or "invalid_depth_frame"),
                    )
                    self._warn_throttled("depth_invalid", f"Invalid head depth frame rejected: {evidence.get('error')}")
                    return
                self._rgbd_obs_pts = obs_pts if obs_pts is not None else np.empty((0, 3), dtype=np.float32)
                self._last_depth_proc_mono = now
                self.gate.update_rgbd_observation(front_m, valid=True, now_mono=now)
            except Exception as exc:
                self._rgbd_obs_pts = np.empty((0, 3), dtype=np.float32)
                self.gate.update_rgbd_observation(None, valid=False, now_mono=now, error=f"decode:{exc}")
                self._warn_throttled("depth_decode", f"Head depth decode failed: {exc}")
                return
            self._maybe_publish_obstacle_cloud(now)

        def _on_safety_gate(self, msg: String) -> None:
            try:
                data = json.loads(str(msg.data or ""))
            except Exception as exc:
                self._warn_throttled("safety_gate_json", f"Malformed safety_gate_state JSON: {exc}")
                return
            prev_task = self.gate.nav_task_id
            prev_active = self.gate.nav_active
            ok, reason = self.gate.apply_safety_gate_payload(data, now_mono=time.monotonic(), now_wall=time.time())
            if not ok:
                self._warn_throttled("safety_gate_reject", f"Rejected safety_gate_state payload: {reason}")
                return
            if (prev_active and not self.gate.nav_active) or (prev_task and self.gate.nav_task_id != prev_task):
                self._cmd_vel = (0.0, 0.0, 0.0)

        def _on_ext_vel(self, msg: McLocomotionVelocity) -> None:
            src = str(getattr(msg, "source", "") or "").strip()
            if src and src != "interaction":
                vx = abs(float(getattr(msg, "forward_velocity", 0.0) or 0.0))
                vy = abs(float(getattr(msg, "lateral_velocity", 0.0) or 0.0))
                wz = abs(float(getattr(msg, "angular_velocity", 0.0) or 0.0))
                if vx > 0.02 or vy > 0.02 or wz > 0.02:
                    self.gate.trigger_rc_override(time.monotonic())

        def _send_input_source_action(self, action_val: int, epoch: int) -> None:
            try:
                req = SetMcInputSource.Request(
                    request=self._make_common_request(),
                    action=McInputAction(value=int(action_val)),
                    input_source=McInputSource(name="interaction", priority=50, timeout=1000),
                )
            except TypeError:
                req = SetMcInputSource.Request(
                    header=RequestHeader(stamp=self.get_clock().now().to_msg()),
                    action=McInputAction(value=int(action_val)),
                    input_source=McInputSource(name="interaction", priority=50, timeout=1000),
                )
            try:
                fut = self._input_srv.call_async(req)
            except Exception as exc:
                self.gate.invalidate_lease(f"rpc_call_error:{exc}")
                return

            def _done(f: Any) -> None:
                try:
                    resp = f.result()
                except Exception:
                    resp = None
                self.gate.complete_lease_response(epoch, action_val, resp, time.monotonic())

            fut.add_done_callback(_done)

        def _request_lease_acquire(self, now: float) -> None:
            if not self._input_srv.service_is_ready():
                return
            epoch = self.gate.begin_lease_acquire(now)
            if epoch is not None:
                self._send_input_source_action(2001, epoch)

        def _request_locomotion_mode(self, now: float) -> None:
            if not self.gate.lease_confirmed:
                return
            if (
                self.gate.mc_action_value == 200
                and (now - self._last_mc_mode_req_mono) > 0.8
                and self._action_srv.service_is_ready()
            ):
                self._last_mc_mode_req_mono = now
                try:
                    req = SetMcAction.Request(
                        request=self._make_common_request(),
                        command=McActionCommand(
                            action=McAction(value=300),
                            action_desc="LOCOMOTION_DEFAULT",
                        ),
                    )
                except TypeError:
                    req = SetMcAction.Request(
                        header=RequestHeader(stamp=self.get_clock().now().to_msg()),
                        source="interaction",
                        command=McActionCommand(
                            action=McAction(value=300),
                            action_desc="LOCOMOTION_DEFAULT",
                        ),
                    )
                self._action_srv.call_async(req)

        def _release_lease(self, now: float) -> None:
            if self._input_srv.service_is_ready():
                epoch = self.gate.begin_lease_release(now)
                if epoch is not None:
                    self._send_input_source_action(2002, epoch)
            else:
                self.gate.invalidate_lease("input_srv_unavailable")

        def _publish_vel(self, vx: float, vy: float, wz: float) -> None:
            self._seq += 1
            out = McLocomotionVelocity()
            out.header.stamp = self.get_clock().now().to_msg()
            out.header.frame_id = "base_link"
            out.header.sequence = self._seq
            out.source = "interaction"
            out.forward_velocity = float(vx)
            out.lateral_velocity = float(vy)
            out.angular_velocity = float(wz)
            self._vel_pub.publish(out)

        def _tick_20hz(self) -> None:
            now = time.monotonic()
            self.gate._refresh_front_summary(now)
            vx, vy, wz, reason, wants_motion = self.gate.evaluate_twist(*self._cmd_vel, now_mono=now)
            self._maybe_publish_bridge_status(now, reason)
            if reason in _SAFETY_BLOCK_STOP_REASONS:
                if self.gate.lease_state in ("ACTIVE", "ACQUIRING"):
                    if self.gate.lease_confirmed:
                        self._publish_vel(0.0, 0.0, 0.0)
                    self._release_lease(now)
                return
            if wants_motion:
                self._last_nonzero_mono = now
                if not self.gate.lease_confirmed:
                    # Only request lease; never switch MC mode or publish non-zero vel until confirmed.
                    self._request_lease_acquire(now)
                    return
                self._request_locomotion_mode(now)
                self._publish_vel(vx, vy, wz)
                return
            if self.gate.lease_confirmed or reason in ("hard_brake_forward", "hard_brake_lateral"):
                self._publish_vel(0.0, 0.0, 0.0)
            if self.gate.lease_confirmed and (now - self._last_nonzero_mono) > 0.6:
                self._release_lease(now)

    rclpy.init(args=args)
    node = X2Nav2CmdVelBridgeNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    main()
