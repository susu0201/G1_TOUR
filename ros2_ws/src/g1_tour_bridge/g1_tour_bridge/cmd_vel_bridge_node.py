"""Lean, transparent Nav2 /cmd_vel -> Unitree G1 PC2 UDP velocity safety gate.

Passes Nav2 velocity commands 1:1 without distorting turning radius or lifting speeds,
enforcing ONLY 4 clear, non-trapping safety rules:
  1. Physical RC override & tilt/lowstate watchdog (highest priority, enforced on PC2)
  2. Console E-stop & enable_locomotion switch (defaults to False at boot)
  3. Watchdog timeout (0.8s) & localization-lost lockout
  4. Human-safe forward proximity shield:
     - Progressive slowdown for vx > 0 when front obstacle is in [0.72m .. 1.25m]
     - Hard brake (vx = 0, still allowing in-place wz turn to detour) at < 0.72m (with 1.2s blind-zone latch)
"""
from __future__ import annotations

import json
import math
import os
import socket
import threading
import time
from typing import Any, Dict, IO, List, Optional, Tuple

import rclpy
from geometry_msgs.msg import Twist
from nav_msgs.msg import Odometry
from rclpy.node import Node
from std_msgs.msg import Float32, String


class G1CmdVelBridgeNode(Node):
    def __init__(self) -> None:
        super().__init__("g1_cmd_vel_bridge")

        self.declare_parameter("mode", "sim")
        self.declare_parameter("pc2_host", "192.168.1.50")
        self.declare_parameter("pc2_vel_port", 19520)
        self.declare_parameter("max_vx", 0.35)
        self.declare_parameter("min_vx", -0.12)
        self.declare_parameter("max_vy", 0.12)
        self.declare_parameter("max_wz", 0.50)
        self.declare_parameter("noise_deadband_vx", 0.05)
        self.declare_parameter("noise_deadband_wz", 0.025)
        # Pure in-place spin deadband floor ONLY when vx == 0 (avoids G1 biped <0.12 rad/s spin stall without distorting forward arcs)
        self.declare_parameter("spin_min_gait_rps", 0.18)
        # Optional lateral vy trim ratio during forward Nav2 walking (e.g. -0.18 cancels ~10deg leftward gait crabbing;
        # set to 0.0 via param or G1_FORWARD_VY_TRIM_RATIO=0.0 once hardware joint calibration is performed)
        _env_vy_trim = os.environ.get("G1_FORWARD_VY_TRIM_RATIO")
        _default_mode = str(self.get_parameter("mode").value or "sim").strip().lower()
        _default_vy_trim = float(_env_vy_trim) if (_env_vy_trim is not None and _env_vy_trim.strip() != "") else (-0.18 if _default_mode == "live" else 0.0)
        self.declare_parameter("forward_vy_trim_ratio", _default_vy_trim)
        self.declare_parameter("watchdog_timeout_s", 0.80)
        self.declare_parameter("hard_brake_enabled", True)
        # Human-safe forward & backward proximity shield (measured from pelvis center; ~0.40m chest/foot clearance at 0.72m)
        self.declare_parameter("slowdown_front_m", 1.25)
        self.declare_parameter("hard_brake_front_m", 0.72)
        self.declare_parameter("hard_brake_release_m", 0.85)
        self.declare_parameter("hard_brake_rear_m", 0.60)
        self.declare_parameter("hard_brake_rear_release_m", 0.72)
        self.declare_parameter("hard_brake_latch_s", 1.20)
        self.declare_parameter("hard_brake_frames", 2)
        # Minimum Nav2 detour wz intent required to lift wz above biped deadband during a hard-brake detour
        self.declare_parameter("detour_spin_intent_rps", 0.06)
        default_bb = os.path.join(
            (
                os.environ.get("AGIBOT_PROJECT_ROOT")
                or os.environ.get("AGIBOT_TOUR_GUIDE_ROOT")
                or "/home/swf/ROBOT/g1_tour_guide"
            ).rstrip("/"),
            "logs",
            "nav_blackbox.csv",
        )
        self.declare_parameter("blackbox_csv_path", default_bb)
        self.declare_parameter("blackbox_max_bytes", 5 * 1024 * 1024)

        self.mode = str(self.get_parameter("mode").value or "sim").strip().lower()
        self.pc2_host = str(self.get_parameter("pc2_host").value or "192.168.1.50").strip()
        self.pc2_vel_port = int(self.get_parameter("pc2_vel_port").value)
        self.max_vx = float(self.get_parameter("max_vx").value)
        self.min_vx = float(self.get_parameter("min_vx").value)
        self.max_vy = float(self.get_parameter("max_vy").value)
        self.max_wz = float(self.get_parameter("max_wz").value)
        self.noise_deadband_vx = float(self.get_parameter("noise_deadband_vx").value)
        self.noise_deadband_wz = float(self.get_parameter("noise_deadband_wz").value)
        self.spin_min_gait_rps = max(0.0, float(self.get_parameter("spin_min_gait_rps").value))
        self.forward_vy_trim_ratio = max(-0.30, min(0.30, float(self.get_parameter("forward_vy_trim_ratio").value)))
        self.watchdog_timeout_s = float(self.get_parameter("watchdog_timeout_s").value)
        self.hard_brake_enabled = bool(self.get_parameter("hard_brake_enabled").value)
        self.hard_brake_front_m = float(self.get_parameter("hard_brake_front_m").value)
        self.slowdown_front_m = max(self.hard_brake_front_m + 0.15, float(self.get_parameter("slowdown_front_m").value))
        self.hard_brake_release_m = max(self.hard_brake_front_m + 0.08, float(self.get_parameter("hard_brake_release_m").value))
        self.hard_brake_rear_m = float(self.get_parameter("hard_brake_rear_m").value)
        self.hard_brake_rear_release_m = max(
            self.hard_brake_rear_m + 0.08, float(self.get_parameter("hard_brake_rear_release_m").value)
        )
        self.hard_brake_latch_s = max(0.0, float(self.get_parameter("hard_brake_latch_s").value))
        self.hard_brake_frames = max(1, int(self.get_parameter("hard_brake_frames").value))
        self.detour_spin_intent_rps = max(0.03, float(self.get_parameter("detour_spin_intent_rps").value))
        self.blackbox_csv_path = str(self.get_parameter("blackbox_csv_path").value or "").strip()
        self.blackbox_max_bytes = max(256 * 1024, int(self.get_parameter("blackbox_max_bytes").value))

        self._lock = threading.Lock()
        self._raw_cmd: Tuple[float, float, float] = (0.0, 0.0, 0.0)
        self._last_applied_cmd: Tuple[float, float, float] = (0.0, 0.0, 0.0)
        self._last_cmd_mono: float = -1e9
        self._last_zeroed_warn_mono: float = -1e9
        self._enable_locomotion: bool = False
        self._enable_gestures: bool = False
        self._estop: bool = False
        self._localization_valid: bool = self.mode == "sim"
        self._loc_valid_last_mono: float = time.monotonic() if self.mode == "sim" else -1e9
        self._teleop_active: bool = False
        self._gesture_id: int = -1
        self._gesture_name: str = ""
        self._gesture_seq: int = 0
        self._pc2_gesture_seq: int = 0
        self._pc2_gesture_ret: int = 0
        self._front_obstacle_m: Optional[float] = None
        self._front_close_streak: int = 0
        self._hard_brake_latched_until: float = 0.0
        self._rear_obstacle_m: Optional[float] = None
        self._rear_close_streak: int = 0
        self._rear_brake_latched_until: float = 0.0
        self._last_reason: str = "locomotion_locked"
        self._seq: int = 0

        # Live odom cache & 10Hz CSV flight recorder
        self._odom_x: float = 0.0
        self._odom_y: float = 0.0
        self._odom_yaw: float = 0.0
        self._odom_vx: float = 0.0
        self._odom_wz: float = 0.0
        self._bb_file: Optional[IO[str]] = None
        self._bb_rows_since_flush: int = 0
        self._open_blackbox_file()

        # PC2 UDP link state (live mode)
        self._pc2_connected: bool = self.mode == "sim"
        self._pc2_rc_override: bool = False
        self._pc2_lowstate_ok: bool = True
        self._pc2_block_reason: str = "ok"
        self._pc2_applied_vx: float = 0.0
        self._pc2_applied_wz: float = 0.0
        self._pc2_rc_cancel_seq: int = 0
        self._pc2_rc_lock_seq: int = 0
        self._pc2_tilt_deg: float = 0.0
        self._pc2_battery_pct: float = 95.0 if self.mode == "sim" else -1.0
        self._pc2_battery_voltage: float = 51.2 if self.mode == "sim" else -1.0
        self._pc2_chassis_temp_c: float = 35.0 if self.mode == "sim" else -1.0
        self._pc2_last_rx_mono: float = -1e9
        self._sock: Optional[socket.socket] = None
        if self.mode == "live":
            self._sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
            self._sock.setblocking(False)

        self.create_subscription(Twist, "/cmd_vel", self._on_cmd_vel, 10)
        self.create_subscription(Odometry, "/slam/localized_odom", self._on_odom, 10)
        self.create_subscription(String, "/g1/safety_state", self._on_safety_state, 10)
        self.create_subscription(Float32, "/g1/front_obstacle_m", self._on_front_obstacle, 10)
        self.create_subscription(Float32, "/g1/rear_obstacle_m", self._on_rear_obstacle, 10)
        self.create_subscription(String, "/g1/gesture_cmd", self._on_gesture_cmd, 10)

        self._applied_pub = self.create_publisher(Twist, "/g1/cmd_vel_applied", 10)
        self._status_pub = self.create_publisher(String, "/g1/cmd_vel_bridge_status", 10)

        self.create_timer(0.05, self._tick_20hz)
        self.create_timer(0.20, self._tick_status_5hz)

        self.get_logger().info(
            f"g1_cmd_vel_bridge ready (mode={self.mode}, vx=[{self.min_vx},{self.max_vx}], "
            f"wz={self.max_wz}, spin_floor={self.spin_min_gait_rps}, vy_trim={self.forward_vy_trim_ratio:+.3f}, "
            f"watchdog={self.watchdog_timeout_s}s, hard_brake={self.hard_brake_enabled}@{self.hard_brake_front_m}m, "
            f"blackbox={self.blackbox_csv_path or 'off'})"
        )

    def _open_blackbox_file(self) -> None:
        if not self.blackbox_csv_path:
            return
        try:
            parent = os.path.dirname(self.blackbox_csv_path)
            if parent:
                os.makedirs(parent, exist_ok=True)
            need_header = (not os.path.exists(self.blackbox_csv_path)) or (os.path.getsize(self.blackbox_csv_path) == 0)
            self._bb_file = open(self.blackbox_csv_path, "a", encoding="utf-8", buffering=1)
            if need_header:
                self._bb_file.write(
                    "ts,x,y,yaw,odom_vx,odom_wz,raw_vx,raw_wz,applied_vx,applied_vy,applied_wz,pc2_vx,pc2_wz,front_m,rear_m,reason\n"
                )
        except Exception as exc:
            self._bb_file = None
            self.get_logger().warn(f"Failed to open blackbox CSV {self.blackbox_csv_path}: {exc}")

    def _write_blackbox_row(
        self,
        ts_wall: float,
        ox: float,
        oy: float,
        oyaw: float,
        ovx: float,
        owz: float,
        raw_vx: float,
        raw_wz: float,
        app_vx: float,
        app_vy: float,
        app_wz: float,
        pc2_vx: float,
        pc2_wz: float,
        front_m: Optional[float],
        rear_m: Optional[float],
        reason: str,
        force_flush: bool = False,
    ) -> None:
        if self._bb_file is None:
            return
        try:
            if self._bb_file.tell() >= self.blackbox_max_bytes:
                self._bb_file.close()
                prev_path = f"{self.blackbox_csv_path}.prev"
                try:
                    os.replace(self.blackbox_csv_path, prev_path)
                except OSError:
                    pass
                self._open_blackbox_file()
                if self._bb_file is None:
                    return
            fm = -1.0 if front_m is None else float(front_m)
            rm = -1.0 if rear_m is None else float(rear_m)
            self._bb_file.write(
                f"{ts_wall:.3f},{ox:.3f},{oy:.3f},{oyaw:.4f},{ovx:.3f},{owz:.3f},"
                f"{raw_vx:.3f},{raw_wz:.3f},{app_vx:.3f},{app_vy:.3f},{app_wz:.3f},"
                f"{pc2_vx:.3f},{pc2_wz:.3f},{fm:.3f},{rm:.3f},{reason}\n"
            )
            self._bb_rows_since_flush += 1
            if force_flush or self._bb_rows_since_flush >= 10:
                self._bb_file.flush()
                self._bb_rows_since_flush = 0
        except Exception:
            pass

    def _on_odom(self, msg: Odometry) -> None:
        p = msg.pose.pose.position
        q = msg.pose.pose.orientation
        yaw = math.atan2(2.0 * (q.w * q.z + q.x * q.y), 1.0 - 2.0 * (q.y * q.y + q.z * q.z))
        with self._lock:
            self._odom_x = float(p.x)
            self._odom_y = float(p.y)
            self._odom_yaw = float(yaw)
            self._odom_vx = float(msg.twist.twist.linear.x)
            self._odom_wz = float(msg.twist.twist.angular.z)

    def _on_cmd_vel(self, msg: Twist) -> None:
        vx, vy, wz = float(msg.linear.x), float(msg.linear.y), float(msg.angular.z)
        if not all(math.isfinite(v) for v in (vx, vy, wz)):
            vx, vy, wz = 0.0, 0.0, 0.0
        with self._lock:
            self._raw_cmd = (vx, vy, wz)
            self._last_cmd_mono = time.monotonic()

    def _on_safety_state(self, msg: String) -> None:
        try:
            data = json.loads(str(msg.data or "{}"))
            if not isinstance(data, dict):
                return
            with self._lock:
                if "estop" in data:
                    self._estop = bool(data["estop"])
                if "enable_locomotion" in data:
                    self._enable_locomotion = bool(data["enable_locomotion"])
                if "enable_gestures" in data:
                    self._enable_gestures = bool(data["enable_gestures"])
                if "hard_brake_enabled" in data:
                    self.hard_brake_enabled = bool(data["hard_brake_enabled"])
                if "teleop_active" in data:
                    self._teleop_active = bool(data["teleop_active"])
                if "localization_valid" in data:
                    lv = bool(data["localization_valid"])
                    self._localization_valid = lv
                    if lv:
                        self._loc_valid_last_mono = time.monotonic()
        except Exception:
            return

    def _on_gesture_cmd(self, msg: String) -> None:
        try:
            data = json.loads(str(msg.data or "{}"))
            if not isinstance(data, dict) or ("gesture_id" not in data and not data.get("gesture_name")):
                return
            gid = int(data.get("gesture_id", -1))
            gname = str(data.get("gesture_name") or "").strip()
            gseq = int(data.get("seq") or 0)
            with self._lock:
                if self._estop or not self._enable_gestures:
                    return
                if gseq <= self._gesture_seq:
                    gseq = self._gesture_seq + 1
                self._gesture_id = gid
                self._gesture_name = gname
                self._gesture_seq = gseq
            self.get_logger().info(f"Queued G1 arm gesture id={gid} name={gname or data.get('name', '')} (seq={gseq})")
        except Exception:
            return

    def _on_front_obstacle(self, msg: Float32) -> None:
        val = float(msg.data)
        now = time.monotonic()
        with self._lock:
            if math.isfinite(val) and val > 0.0:
                self._front_obstacle_m = val
                if val < self.hard_brake_front_m:
                    self._front_close_streak += 1
                    if self._front_close_streak >= self.hard_brake_frames:
                        self._hard_brake_latched_until = max(
                            self._hard_brake_latched_until, now + self.hard_brake_latch_s
                        )
                elif val >= self.hard_brake_release_m:
                    self._front_close_streak = 0
                    self._hard_brake_latched_until = 0.0
            else:
                # Target may have entered <0.38m blind zone; preserve existing latch until timeout
                self._front_obstacle_m = None
                self._front_close_streak = 0

    def _on_rear_obstacle(self, msg: Float32) -> None:
        val = float(msg.data)
        now = time.monotonic()
        with self._lock:
            if math.isfinite(val) and val > 0.0:
                self._rear_obstacle_m = val
                if val < self.hard_brake_rear_m:
                    self._rear_close_streak += 1
                    if self._rear_close_streak >= self.hard_brake_frames:
                        self._rear_brake_latched_until = max(
                            self._rear_brake_latched_until, now + self.hard_brake_latch_s
                        )
                elif val >= self.hard_brake_rear_release_m:
                    self._rear_close_streak = 0
                    self._rear_brake_latched_until = 0.0
            else:
                self._rear_obstacle_m = None
                self._rear_close_streak = 0

    def _poll_pc2_replies(self, now: float) -> None:
        if self._sock is None:
            return
        while True:
            try:
                raw, _ = self._sock.recvfrom(2048)
            except BlockingIOError:
                break
            except Exception:
                break
            try:
                rep = json.loads(raw.decode("utf-8", errors="ignore"))
                if isinstance(rep, dict):
                    self._pc2_last_rx_mono = now
                    self._pc2_connected = True
                    self._pc2_rc_override = bool(rep.get("rc_override", False))
                    if "lowstate_ok" in rep:
                        self._pc2_lowstate_ok = bool(rep["lowstate_ok"])
                    if "block_reason" in rep and isinstance(rep["block_reason"], str):
                        self._pc2_block_reason = rep["block_reason"]
                    if "applied_vx" in rep:
                        self._pc2_applied_vx = float(rep["applied_vx"])
                    if "applied_wz" in rep:
                        self._pc2_applied_wz = float(rep["applied_wz"])
                    if "rc_cancel_seq" in rep:
                        self._pc2_rc_cancel_seq = int(rep["rc_cancel_seq"])
                    if "rc_lock_seq" in rep:
                        self._pc2_rc_lock_seq = int(rep["rc_lock_seq"])
                    if "tilt_deg" in rep:
                        self._pc2_tilt_deg = float(rep["tilt_deg"])
                    if "battery_pct" in rep and float(rep["battery_pct"]) >= 0.0:
                        self._pc2_battery_pct = float(rep["battery_pct"])
                    if "battery_voltage" in rep and float(rep["battery_voltage"]) > 0.0:
                        self._pc2_battery_voltage = float(rep["battery_voltage"])
                    if "chassis_temp_c" in rep and float(rep["chassis_temp_c"]) > -20.0:
                        self._pc2_chassis_temp_c = float(rep["chassis_temp_c"])
                    if "gesture_seq" in rep:
                        self._pc2_gesture_seq = int(rep["gesture_seq"])
                    if "gesture_ret" in rep:
                        self._pc2_gesture_ret = int(rep["gesture_ret"])
            except Exception:
                pass
        if (now - self._pc2_last_rx_mono) > 1.5:
            self._pc2_connected = False

    def _filter_velocity(self, now: float) -> Tuple[float, float, float, str]:
        if self._estop:
            return 0.0, 0.0, 0.0, "estop_active"
        if not self._enable_locomotion:
            return 0.0, 0.0, 0.0, "locomotion_locked"
        if self.mode == "live" and self._pc2_rc_override:
            return 0.0, 0.0, 0.0, "rc_override"
        if self.mode == "live" and self._pc2_connected and not self._pc2_lowstate_ok:
            return 0.0, 0.0, 0.0, "pc2_lowstate_stale"
        if self.mode == "live" and self._pc2_connected and self._pc2_block_reason == "tilt_exceeded":
            return 0.0, 0.0, 0.0, "tilt_exceeded"
        if (
            self.mode == "live"
            and not self._teleop_active
            and not self._localization_valid
            and (now - self._loc_valid_last_mono) > 1.2
        ):
            return 0.0, 0.0, 0.0, "localization_lost"
        if (now - self._last_cmd_mono) > self.watchdog_timeout_s:
            return 0.0, 0.0, 0.0, "idle"

        # 1:1 transparent passthrough with clamping and minimal noise floor (no vx lifting or wz distortion)
        raw_vx, raw_vy, raw_wz = self._raw_cmd
        vx = max(self.min_vx, min(self.max_vx, raw_vx))
        vy = max(-self.max_vy, min(self.max_vy, raw_vy)) if (self._teleop_active and self.max_vy > 0.0) else 0.0
        wz = max(-self.max_wz, min(self.max_wz, raw_wz))
        if abs(vx) < self.noise_deadband_vx:
            vx = 0.0
        if abs(wz) < self.noise_deadband_wz:
            wz = 0.0
        nav_pure_spin = (abs(vx) < 1e-4 and abs(vy) < 1e-4)

        reason = "ok"
        fwd_brake_active = (
            self._front_close_streak >= self.hard_brake_frames
            or now < self._hard_brake_latched_until
        )
        rear_brake_active = (
            self._rear_close_streak >= self.hard_brake_frames
            or now < self._rear_brake_latched_until
        )
        if self.hard_brake_enabled and vx > 0.0:
            if fwd_brake_active:
                vx = 0.0
                reason = "hard_brake_forward"
            elif (
                self._front_obstacle_m is not None
                and self._front_obstacle_m < min(self.slowdown_front_m, 1.05)
                and (self._front_obstacle_m < 0.88 or abs(wz) < 0.18)
            ):
                # Only taper vx when heading nearly straight into a close obstacle (<1.05m) or very close (<0.88m);
                # when RPP is actively steering around an obstacle (|wz|>=0.18 at 0.88..1.25m), let RPP own detour speed.
                eff_slow = min(self.slowdown_front_m, 1.05)
                span = max(0.10, eff_slow - self.hard_brake_front_m)
                ratio = max(0.0, min(1.0, (self._front_obstacle_m - self.hard_brake_front_m) / span))
                scale = 0.45 + 0.55 * ratio
                vx = vx * scale
                reason = "slowdown_forward"
        elif self.hard_brake_enabled and vx < 0.0 and rear_brake_active:
            vx = 0.0
            reason = "hard_brake_backward"

        # Optional gait-crab lateral trim ONLY during nearly-straight forward autonomous walking (never during turns/teleop)
        if (
            not self._teleop_active
            and vx > 0.0
            and abs(wz) < 0.10
            and abs(self.forward_vy_trim_ratio) > 1e-4
        ):
            vy_cap = min(self.max_vy, 0.08)
            vy = max(-vy_cap, min(vy_cap, vx * self.forward_vy_trim_ratio))

        # Lift wz above G1's ~0.12 rad/s spin deadband in two strictly safe cases:
        #   1. Nav2 explicitly commanded a pure in-place spin (vx == 0 before brake)
        #   2. Forward/backward hard brake stopped vx while Nav2/controller expresses clear detour turn intent (|wz| >= 0.06)
        detour_spin = (
            reason in ("hard_brake_forward", "hard_brake_backward")
            and not self._teleop_active
            and abs(wz) >= self.detour_spin_intent_rps
        )
        if (
            self.spin_min_gait_rps > 0.0
            and (nav_pure_spin or detour_spin)
            and abs(wz) >= self.noise_deadband_wz
            and abs(wz) < self.spin_min_gait_rps
        ):
            wz = math.copysign(min(self.max_wz, self.spin_min_gait_rps), wz)

        return vx, vy, wz, reason

    def _tick_20hz(self) -> None:
        now = time.monotonic()
        with self._lock:
            self._poll_pc2_replies(now)
            raw_vx, raw_vy, raw_wz = self._raw_cmd
            vx, vy, wz, reason = self._filter_velocity(now)
            self._last_applied_cmd = (vx, vy, wz)
            reason_changed = reason != self._last_reason
            if reason_changed:
                self.get_logger().info(
                    f"G1 cmd_vel gate -> {reason} (raw=({raw_vx:.3f},{raw_wz:.3f}) applied=({vx:.3f},{wz:.3f}))"
                )
                self._last_reason = reason
            elif (
                reason == "ok"
                and (abs(raw_vx) >= 0.02 or abs(raw_wz) >= 0.02)
                and abs(vx) < 1e-4
                and abs(vy) < 1e-4
                and abs(wz) < 1e-4
                and (now - self._last_zeroed_warn_mono) >= 1.0
            ):
                self._last_zeroed_warn_mono = now
                self.get_logger().warn(
                    f"G1 cmd_vel deadband zeroed: raw=({raw_vx:.3f},{raw_wz:.3f}) -> applied=(0.000,0.000)"
                )
            self._seq += 1
            seq = self._seq
            enable = self._enable_locomotion and not self._estop
            estop = self._estop
            allow_g = self._enable_gestures and not self._estop
            gid = self._gesture_id if allow_g else -1
            gname = self._gesture_name if allow_g else ""
            gseq = self._gesture_seq if (gid >= 0 or gname) else 0
            ox, oy, oyaw = self._odom_x, self._odom_y, self._odom_yaw
            ovx, owz = self._odom_vx, self._odom_wz
            pc2_vx = self._pc2_applied_vx if self.mode == "live" else vx
            pc2_wz = self._pc2_applied_wz if self.mode == "live" else wz
            front_m = self._front_obstacle_m
            rear_m = self._rear_obstacle_m

        # 10Hz flight recorder (every 2nd tick or on any reason change) while active/moving
        active_for_bb = (
            reason_changed
            or reason not in ("idle", "locomotion_locked")
            or abs(raw_vx) > 1e-4
            or abs(raw_wz) > 1e-4
            or abs(ovx) > 0.02
            or abs(owz) > 0.02
        )
        if active_for_bb and (reason_changed or (seq % 2 == 0)):
            self._write_blackbox_row(
                time.time(),
                ox,
                oy,
                oyaw,
                ovx,
                owz,
                raw_vx,
                raw_wz,
                vx,
                vy,
                wz,
                pc2_vx,
                pc2_wz,
                front_m,
                rear_m,
                reason,
                force_flush=reason_changed,
            )

        out = Twist()
        out.linear.x = vx
        out.linear.y = vy
        out.angular.z = wz
        self._applied_pub.publish(out)

        if self._sock is not None:
            pkt_dict: Dict[str, Any] = {
                "seq": seq,
                "vx": round(vx, 4),
                "vy": round(vy, 4),
                "wz": round(wz, 4),
                "enable": bool(enable),
                "estop": bool(estop),
                "ts": round(time.time(), 3),
            }
            if gseq > 0 and (gid >= 0 or gname):
                if gid >= 0:
                    pkt_dict["gesture_id"] = gid
                if gname:
                    pkt_dict["gesture_name"] = gname
                pkt_dict["gesture_seq"] = gseq
            pkt = json.dumps(pkt_dict, separators=(",", ":")).encode("utf-8")
            try:
                self._sock.sendto(pkt, (self.pc2_host, self.pc2_vel_port))
            except Exception:
                pass

    def _tick_status_5hz(self) -> None:
        with self._lock:
            payload: Dict[str, Any] = {
                "mode": self.mode,
                "reason": self._last_reason,
                "enable_locomotion": self._enable_locomotion,
                "estop": self._estop,
                "hard_brake_enabled": self.hard_brake_enabled,
                "front_obstacle_m": self._front_obstacle_m,
                "rear_obstacle_m": self._rear_obstacle_m,
                "pc2_connected": self._pc2_connected,
                "pc2_lowstate_ok": self._pc2_lowstate_ok,
                "pc2_block_reason": self._pc2_block_reason,
                "raw_vx": round(self._raw_cmd[0], 4),
                "raw_wz": round(self._raw_cmd[2], 4),
                "applied_vx": round(self._last_applied_cmd[0], 4),
                "applied_vy": round(self._last_applied_cmd[1], 4),
                "applied_wz": round(self._last_applied_cmd[2], 4),
                "forward_vy_trim_ratio": round(self.forward_vy_trim_ratio, 4),
                "pc2_applied_vx": round(self._pc2_applied_vx, 4),
                "pc2_applied_wz": round(self._pc2_applied_wz, 4),
                "hard_brake_latched": time.monotonic() < self._hard_brake_latched_until,
                "rear_hard_brake_latched": time.monotonic() < self._rear_brake_latched_until,
                "rc_override": self._pc2_rc_override,
                "rc_cancel_seq": self._pc2_rc_cancel_seq,
                "rc_lock_seq": self._pc2_rc_lock_seq,
                "tilt_deg": round(self._pc2_tilt_deg, 2),
                "battery_pct": round(self._pc2_battery_pct, 1),
                "battery_voltage": round(self._pc2_battery_voltage, 2) if self._pc2_battery_voltage > 0.0 else None,
                "chassis_temp_c": round(self._pc2_chassis_temp_c, 1) if self._pc2_chassis_temp_c > -20.0 else None,
                "gesture_seq": self._pc2_gesture_seq,
                "gesture_ret": self._pc2_gesture_ret,
                "ts": round(time.time(), 3),
            }
        self._status_pub.publish(String(data=json.dumps(payload, ensure_ascii=False)))

    def destroy_node(self) -> bool:
        if self._bb_file is not None:
            try:
                self._bb_file.flush()
                self._bb_file.close()
            except Exception:
                pass
            self._bb_file = None
        if self._sock is not None:
            try:
                stop_pkt = json.dumps({"seq": self._seq + 1, "vx": 0.0, "vy": 0.0, "wz": 0.0, "enable": False, "estop": True}).encode("utf-8")
                self._sock.sendto(stop_pkt, (self.pc2_host, self.pc2_vel_port))
                self._sock.close()
            except Exception:
                pass
        return super().destroy_node()


def main(args: Optional[List[str]] = None) -> None:
    rclpy.init(args=args)
    node = G1CmdVelBridgeNode()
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
