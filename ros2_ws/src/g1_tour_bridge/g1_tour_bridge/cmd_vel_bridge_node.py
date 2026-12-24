"""Lean, transparent Nav2 /cmd_vel -> Unitree G1 PC2 UDP velocity bridge.

Only enforces 4 clear, non-trapping safety rules:
  1. Physical RC override (highest priority, enforced at 50Hz on PC2)
  2. Console E-stop & enable_locomotion switch (defaults to False at boot)
  3. Generous watchdog timeout (0.8s — never trips on normal Wi-Fi jitter)
  4. Optional toggleable forward-only ultra-close hard brake (<0.35m for 3 consecutive frames;
     blocks ONLY vx > 0 while still permitting in-place yaw turning).
"""
from __future__ import annotations

import json
import math
import socket
import threading
import time
from typing import Any, Dict, List, Optional, Tuple

import rclpy
from geometry_msgs.msg import Twist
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
        self.declare_parameter("linear_deadband_cut", 0.035)
        self.declare_parameter("linear_deadband_lift", 0.12)
        self.declare_parameter("spin_deadband_lift", 0.16)
        self.declare_parameter("watchdog_timeout_s", 0.80)
        self.declare_parameter("hard_brake_enabled", True)
        self.declare_parameter("hard_brake_front_m", 0.35)
        self.declare_parameter("hard_brake_frames", 3)

        self.mode = str(self.get_parameter("mode").value or "sim").strip().lower()
        self.pc2_host = str(self.get_parameter("pc2_host").value or "192.168.1.50").strip()
        self.pc2_vel_port = int(self.get_parameter("pc2_vel_port").value)
        self.max_vx = float(self.get_parameter("max_vx").value)
        self.min_vx = float(self.get_parameter("min_vx").value)
        self.max_vy = float(self.get_parameter("max_vy").value)
        self.max_wz = float(self.get_parameter("max_wz").value)
        self.linear_deadband_cut = float(self.get_parameter("linear_deadband_cut").value)
        self.linear_deadband_lift = float(self.get_parameter("linear_deadband_lift").value)
        self.spin_deadband_lift = float(self.get_parameter("spin_deadband_lift").value)
        self.watchdog_timeout_s = float(self.get_parameter("watchdog_timeout_s").value)
        self.hard_brake_enabled = bool(self.get_parameter("hard_brake_enabled").value)
        self.hard_brake_front_m = float(self.get_parameter("hard_brake_front_m").value)
        self.hard_brake_frames = max(1, int(self.get_parameter("hard_brake_frames").value))

        self._lock = threading.Lock()
        self._raw_cmd: Tuple[float, float, float] = (0.0, 0.0, 0.0)
        self._last_cmd_mono: float = -1e9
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
        self._last_reason: str = "locomotion_locked"
        self._seq: int = 0

        # PC2 UDP link state (live mode)
        self._pc2_connected: bool = self.mode == "sim"
        self._pc2_rc_override: bool = False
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
        self.create_subscription(String, "/g1/safety_state", self._on_safety_state, 10)
        self.create_subscription(Float32, "/g1/front_obstacle_m", self._on_front_obstacle, 10)
        self.create_subscription(String, "/g1/gesture_cmd", self._on_gesture_cmd, 10)

        self._applied_pub = self.create_publisher(Twist, "/g1/cmd_vel_applied", 10)
        self._status_pub = self.create_publisher(String, "/g1/cmd_vel_bridge_status", 10)

        self.create_timer(0.05, self._tick_20hz)
        self.create_timer(0.20, self._tick_status_5hz)

        self.get_logger().info(
            f"g1_cmd_vel_bridge ready (mode={self.mode}, vx=[{self.min_vx},{self.max_vx}], "
            f"wz={self.max_wz}, watchdog={self.watchdog_timeout_s}s, hard_brake={self.hard_brake_enabled}@{self.hard_brake_front_m}m)"
        )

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
        with self._lock:
            if math.isfinite(val) and val > 0.0:
                self._front_obstacle_m = val
                if val < self.hard_brake_front_m:
                    self._front_close_streak += 1
                else:
                    self._front_close_streak = 0
            else:
                self._front_obstacle_m = None
                self._front_close_streak = 0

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
        if (
            self.mode == "live"
            and not self._teleop_active
            and not self._localization_valid
            and (now - self._loc_valid_last_mono) > 0.8
        ):
            return 0.0, 0.0, 0.0, "localization_lost"
        if (now - self._last_cmd_mono) > self.watchdog_timeout_s:
            return 0.0, 0.0, 0.0, "idle"

        vx, vy, wz = self._raw_cmd
        vx = max(self.min_vx, min(self.max_vx, vx))
        vy = max(-self.max_vy, min(self.max_vy, vy)) if self.max_vy > 0.0 else 0.0
        wz = max(-self.max_wz, min(self.max_wz, wz))

        # Suppress tiny non-moving linear drift and lift valid slow commands above G1 biped gait deadband
        if not self._teleop_active:
            if abs(vx) < self.linear_deadband_cut:
                vx = 0.0
            elif 0.0 < abs(vx) < self.linear_deadband_lift:
                vx = math.copysign(self.linear_deadband_lift, vx)

        # Lift tiny pure-spin commands above G1 biped angular stepping deadband
        if abs(vx) < 0.02 and abs(vy) < 0.02 and 0.04 < abs(wz) < self.spin_deadband_lift:
            wz = math.copysign(self.spin_deadband_lift, wz)

        reason = "ok"
        if (
            self.hard_brake_enabled
            and vx > 0.0
            and self._front_close_streak >= self.hard_brake_frames
        ):
            vx = 0.0
            reason = "hard_brake_forward"

        return vx, vy, wz, reason

    def _tick_20hz(self) -> None:
        now = time.monotonic()
        with self._lock:
            self._poll_pc2_replies(now)
            vx, vy, wz, reason = self._filter_velocity(now)
            if reason != self._last_reason:
                self.get_logger().info(f"G1 cmd_vel gate -> {reason}")
                self._last_reason = reason
            self._seq += 1
            seq = self._seq
            enable = self._enable_locomotion and not self._estop
            estop = self._estop
            allow_g = self._enable_gestures and not self._estop
            gid = self._gesture_id if allow_g else -1
            gname = self._gesture_name if allow_g else ""
            gseq = self._gesture_seq if (gid >= 0 or gname) else 0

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
                "pc2_connected": self._pc2_connected,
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
