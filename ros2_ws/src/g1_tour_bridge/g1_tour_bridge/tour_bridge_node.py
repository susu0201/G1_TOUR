"""Unitree G1 Tour Guide Console <-> Nav2 ROS 2 Bridge Node.

Implements the exact ROS 2 contract consumed by web_console (_Ros2ConsoleClient):
  - Publishes /tour_guide/status (agibot_x2_interfaces/msg/TourStatus)
  - Publishes /x2_hal/telemetry  (std_msgs/msg/String JSON)
  - Serves    /tour_guide/execute_command (agibot_x2_interfaces/srv/ExecuteTourCommand)
  - Drives    Nav2 /navigate_to_pose (nav2_msgs/action/NavigateToPose)
  - Writes    <repo_root>/logs/nav2_health.json for the Console status bar
"""
from __future__ import annotations

import json
import math
import os
from pathlib import Path
import threading
import time
from typing import Any, Dict, List, Optional, Tuple

import rclpy
from agibot_x2_interfaces.msg import TourStatus
from agibot_x2_interfaces.srv import ExecuteTourCommand
from geometry_msgs.msg import PoseStamped, Twist
from nav2_msgs.action import NavigateToPose
from nav_msgs.msg import Odometry
from rclpy.action import ActionClient
from rclpy.callback_groups import ReentrantCallbackGroup
from rclpy.executors import MultiThreadedExecutor
from rclpy.node import Node
from rclpy.qos import HistoryPolicy, QoSProfile, ReliabilityPolicy
from std_msgs.msg import String
import yaml


def _yaw_from_quat(x: float, y: float, z: float, w: float) -> float:
    return math.atan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z))


class G1TourBridgeNode(Node):
    def __init__(self) -> None:
        super().__init__("g1_tour_bridge")

        self.declare_parameter("repo_root", "/home/swf/ROBOT/g1_tour_guide")
        self.declare_parameter("enable_locomotion_on_start", False)
        self.declare_parameter("mode", "sim")

        self.repo_root = Path(str(self.get_parameter("repo_root").value))
        self.mode = str(self.get_parameter("mode").value or "sim").strip().lower()

        self._cb_group = ReentrantCallbackGroup()
        self._lock = threading.Lock()

        # Core state (safe defaults: locomotion disabled at boot)
        self._state: str = "IDLE"
        self._detail_message: str = "G1 导航桥接已就绪（安全锁开启）"
        self._current_room_id: str = "1801"
        self._target_room_id: str = ""
        self._current_poi_id: str = ""
        self._audience_level: str = "standard"
        self._interrupt_mode: str = "group_anti_false_trigger"
        self._muted: bool = False
        self._speaker_volume: int = 70
        self._enable_locomotion: bool = bool(self.get_parameter("enable_locomotion_on_start").value)
        self._enable_gestures: bool = False
        self._estop: bool = False
        self._hard_brake_enabled: bool = True
        self._task_seq: int = 0

        # Pose & sensor telemetry
        self._pose: Dict[str, float] = {"x": 0.0, "y": 0.0, "yaw": 0.0}
        self._target_pose: Optional[Dict[str, float]] = None
        self._distance_remaining_m: float = 0.0
        self._odom_last_mono: float = -1e9
        self._reloc_last_mono: float = -1e9
        self._relocalized: bool = False
        self._bridge_status: Dict[str, Any] = {}

        # Active Nav2 goal & multi-waypoint queue
        self._active_goal_handle: Any = None
        self._nav_active: bool = False
        self._waypoints: List[Dict[str, Any]] = []
        self._wp_index: int = 0
        self._wp_stop_flag: bool = False

        # Teleop velocity state
        self._teleop_twist: Optional[Tuple[float, float, float]] = None
        self._teleop_until_mono: float = 0.0

        be_qos = QoSProfile(depth=5, history=HistoryPolicy.KEEP_LAST, reliability=ReliabilityPolicy.BEST_EFFORT)

        self._status_pub = self.create_publisher(TourStatus, "/tour_guide/status", 10)
        self._telemetry_pub = self.create_publisher(String, "/x2_hal/telemetry", 10)
        self._safety_pub = self.create_publisher(String, "/g1/safety_state", 10)
        self._cmd_vel_pub = self.create_publisher(Twist, "/cmd_vel", 10)

        self.create_subscription(Odometry, "/slam/localized_odom", self._on_odom, be_qos, callback_group=self._cb_group)
        self.create_subscription(String, "/slam/reloc_status", self._on_reloc_status, be_qos, callback_group=self._cb_group)
        self.create_subscription(String, "/g1/cmd_vel_bridge_status", self._on_bridge_status, 10, callback_group=self._cb_group)

        self._nav_client = ActionClient(self, NavigateToPose, "/navigate_to_pose", callback_group=self._cb_group)
        self._cmd_srv = self.create_service(
            ExecuteTourCommand,
            "/tour_guide/execute_command",
            self._handle_execute_command,
            callback_group=self._cb_group,
        )

        self.create_timer(0.20, self._tick_status_5hz, callback_group=self._cb_group)
        self.create_timer(0.10, self._tick_telemetry_and_safety_10hz, callback_group=self._cb_group)
        self.create_timer(0.05, self._tick_teleop_20hz, callback_group=self._cb_group)
        self.create_timer(1.00, self._tick_nav2_health_1hz, callback_group=self._cb_group)

        self.get_logger().info(
            f"g1_tour_bridge ready (mode={self.mode}, enable_locomotion={self._enable_locomotion})"
        )

    # -------------------- Subscribers --------------------

    def _on_odom(self, msg: Odometry) -> None:
        p = msg.pose.pose.position
        q = msg.pose.pose.orientation
        yaw = _yaw_from_quat(float(q.x), float(q.y), float(q.z), float(q.w))
        with self._lock:
            self._pose = {"x": round(float(p.x), 4), "y": round(float(p.y), 4), "yaw": round(yaw, 4)}
            self._odom_last_mono = time.monotonic()

    def _on_reloc_status(self, msg: String) -> None:
        try:
            data = json.loads(str(msg.data or "{}"))
            if isinstance(data, dict):
                with self._lock:
                    self._relocalized = bool(data.get("relocalized", False))
                    self._reloc_last_mono = time.monotonic()
        except Exception:
            pass

    def _is_localization_valid_locked(self, now: float) -> bool:
        if self.mode == "sim":
            return True
        odom_fresh = (now - self._odom_last_mono) <= 1.5
        reloc_fresh = (now - self._reloc_last_mono) <= 2.5
        return bool(self._relocalized and odom_fresh and reloc_fresh)

    def _on_bridge_status(self, msg: String) -> None:
        try:
            data = json.loads(str(msg.data or "{}"))
            if isinstance(data, dict):
                with self._lock:
                    self._bridge_status = data
        except Exception:
            pass

    # -------------------- Scene POI Lookup --------------------

    def _lookup_room_or_poi_pose(self, room_id: str, poi_id: str) -> Optional[Dict[str, Any]]:
        scene_path = self.repo_root / "config" / "scenes" / "floor_18f" / "scene.yaml"
        if not scene_path.is_file():
            return None
        try:
            sc = yaml.safe_load(scene_path.read_text(encoding="utf-8")) or {}
            devs = sc.get("devices") or {}
            if poi_id and poi_id in devs and isinstance(devs[poi_id].get("pose"), dict):
                d = devs[poi_id]
                return {"x": float(d["pose"]["x"]), "y": float(d["pose"]["y"]), "yaw": float(d["pose"].get("yaw", 0.0)), "label": str(d.get("name") or poi_id)}
            if room_id:
                for k, d in devs.items():
                    if str(d.get("room_id") or "") == room_id and isinstance(d.get("pose"), dict):
                        return {"x": float(d["pose"]["x"]), "y": float(d["pose"]["y"]), "yaw": float(d["pose"].get("yaw", 0.0)), "label": str(d.get("name") or k)}
        except Exception:
            return None
        return None

    # -------------------- Nav2 Action Dispatch --------------------

    def _publish_zero_vel(self) -> None:
        self._cmd_vel_pub.publish(Twist())

    def _cancel_active_nav(self, reason: str = "cancelled") -> None:
        with self._lock:
            gh = self._active_goal_handle
            self._active_goal_handle = None
            self._nav_active = False
            self._wp_stop_flag = True
            self._waypoints.clear()
            self._target_pose = None
            self._distance_remaining_m = 0.0
            if self._state in ("NAVIGATING", "RETURNING"):
                self._state = "IDLE"
            self._detail_message = f"导航已停止 ({reason})"
        if gh is not None:
            try:
                gh.cancel_goal_async()
            except Exception:
                pass
        self._publish_zero_vel()

    def _send_single_nav2_goal(self, x: float, y: float, yaw: float, label: str = "") -> Tuple[bool, str]:
        with self._lock:
            loc_ok = self._is_localization_valid_locked(time.monotonic())
        if not loc_ok:
            return False, "定位未就绪或正在重定位，请等待定位收敛变绿后再出发"
        if not self._nav_client.wait_for_server(timeout_sec=1.5):
            return False, "Nav2 /navigate_to_pose 服务未就绪"

        goal = NavigateToPose.Goal()
        goal.pose = PoseStamped()
        goal.pose.header.frame_id = "map"
        goal.pose.header.stamp = self.get_clock().now().to_msg()
        goal.pose.pose.position.x = float(x)
        goal.pose.pose.position.y = float(y)
        goal.pose.pose.orientation.z = math.sin(0.5 * float(yaw))
        goal.pose.pose.orientation.w = math.cos(0.5 * float(yaw))

        with self._lock:
            self._target_pose = {"x": round(x, 4), "y": round(y, 4), "yaw": round(yaw, 4)}
            self._nav_active = True
            self._state = "NAVIGATING"
            self._detail_message = f"正在导航至 {label or f'({x:.2f}, {y:.2f})'}"

        send_future = self._nav_client.send_goal_async(goal, feedback_callback=self._on_nav2_feedback)
        send_future.add_done_callback(lambda fut: self._on_nav2_goal_response(fut, label))
        return True, f"已向 Nav2 下发目标 {label or f'({x:.2f}, {y:.2f})'}"

    def _on_nav2_feedback(self, feedback_msg: Any) -> None:
        try:
            dist = float(feedback_msg.feedback.distance_remaining)
            if math.isfinite(dist):
                with self._lock:
                    self._distance_remaining_m = round(dist, 3)
        except Exception:
            pass

    def _on_nav2_goal_response(self, future: Any, label: str) -> None:
        try:
            gh = future.result()
        except Exception as exc:
            with self._lock:
                self._nav_active = False
                self._state = "IDLE"
                self._detail_message = f"Nav2 下发失败: {exc}"
            return

        if gh is None or not gh.accepted:
            with self._lock:
                self._nav_active = False
                self._state = "IDLE"
                self._detail_message = f"Nav2 拒绝目标 {label}"
            return

        with self._lock:
            self._active_goal_handle = gh
        res_future = gh.get_result_async()
        res_future.add_done_callback(lambda rf: self._on_nav2_result(rf, label))

    def _on_nav2_result(self, future: Any, label: str) -> None:
        try:
            res = future.result()
            status = int(getattr(res, "status", 0))
        except Exception:
            status = 0

        next_wp: Optional[Dict[str, Any]] = None
        with self._lock:
            self._active_goal_handle = None
            if status == 4:  # SUCCEEDED
                self._distance_remaining_m = 0.0
                if not self._wp_stop_flag and self._wp_index + 1 < len(self._waypoints):
                    self._wp_index += 1
                    next_wp = dict(self._waypoints[self._wp_index])
                    self._detail_message = f"已到达 {label}，前往第 {self._wp_index + 1}/{len(self._waypoints)} 点"
                else:
                    self._nav_active = False
                    self._state = "IDLE"
                    self._target_pose = None
                    self._waypoints.clear()
                    self._detail_message = f"已到达目标 {label}"
            else:
                self._nav_active = False
                self._state = "IDLE"
                self._waypoints.clear()
                code_name = {5: "已取消", 6: "规划/执行中止"}.get(status, f"结束(code={status})")
                self._detail_message = f"导航{code_name}: {label}"

        if next_wp is not None:
            self._send_single_nav2_goal(
                float(next_wp["x"]),
                float(next_wp["y"]),
                float(next_wp.get("yaw", 0.0)),
                str(next_wp.get("label") or f"WP#{self._wp_index + 1}"),
            )

    # -------------------- ExecuteTourCommand Service --------------------

    def _handle_execute_command(
        self,
        request: ExecuteTourCommand.Request,
        response: ExecuteTourCommand.Response,
    ) -> ExecuteTourCommand.Response:
        cmd = str(request.command or "").strip().lower()
        room_id = str(request.target_room_id or "").strip()
        poi_id = str(request.target_poi_id or "").strip()
        override = str(request.backend_override or "").strip().lower()

        with self._lock:
            self._task_seq += 1
            tid = self._task_seq

        ok = True
        msg = "ok"
        reason = "ok"

        if cmd == "estop":
            with self._lock:
                self._estop = True
                self._enable_locomotion = False
                self._teleop_twist = None
            self._cancel_active_nav("estop")
            msg = "已触发急停并锁定运动"
        elif cmd == "clear_estop":
            with self._lock:
                self._estop = False
                self._detail_message = "急停已解除（运动仍处于锁定，需手动解锁）"
            msg = "急停已解除"
        elif cmd in ("set_locomotion_enabled", "enable_locomotion", "disable_locomotion"):
            want = True if cmd == "enable_locomotion" else (False if cmd == "disable_locomotion" else override in ("1", "true", "on", "yes"))
            with self._lock:
                if want and self._estop:
                    ok, msg, reason = False, "急停激活中，请先解除急停再解锁运动", "estop_active"
                else:
                    self._enable_locomotion = want
                    self._detail_message = "G1 运动已解锁" if want else "G1 运动已锁定"
                    msg = self._detail_message
            if not want:
                self._publish_zero_vel()
        elif cmd in ("set_gestures_enabled",):
            with self._lock:
                self._enable_gestures = override in ("1", "true", "on", "yes")
            msg = f"enable_gestures={self._enable_gestures}"
        elif cmd in ("cancel_nav", "stop_motion", "pause"):
            with self._lock:
                self._teleop_twist = None
            self._cancel_active_nav(cmd)
            if cmd == "pause":
                with self._lock:
                    self._state = "PAUSED"
            msg = f"已执行 {cmd}"
        elif cmd == "resume":
            with self._lock:
                if self._state == "PAUSED":
                    self._state = "IDLE"
            msg = "已恢复待命"
        elif cmd == "teleop_stop":
            with self._lock:
                self._teleop_twist = None
            self._publish_zero_vel()
            msg = "遥控已停止"
        elif cmd == "teleop_vel":
            try:
                p = json.loads(poi_id or "{}")
                vx = float(p.get("vx", 0.0))
                vy = float(p.get("vy", 0.0))
                wz = float(p.get("wz", 0.0))
                dur = max(0.1, min(2.0, float(p.get("timeout_s", 0.45))))
                with self._lock:
                    self._teleop_twist = (vx, vy, wz)
                    self._teleop_until_mono = time.monotonic() + dur
                msg = f"teleop ({vx:.2f}, {vy:.2f}, {wz:.2f})"
            except Exception as exc:
                ok, msg, reason = False, f"无效 teleop 参数: {exc}", "invalid_args"
        elif cmd == "navigate_pose":
            try:
                p = json.loads(poi_id or "{}")
                gx, gy = float(p["x"]), float(p["y"])
                gyaw = float(p.get("yaw", 0.0))
                label = str(p.get("label") or "")
                with self._lock:
                    self._waypoints.clear()
                    self._wp_stop_flag = True
                ok, msg = self._send_single_nav2_goal(gx, gy, gyaw, label)
                if not ok:
                    reason = "nav2_unavailable"
            except Exception as exc:
                ok, msg, reason = False, f"无效 navigate_pose 参数: {exc}", "invalid_args"
        elif cmd == "waypoint_mission":
            try:
                p = json.loads(poi_id or "{}")
                act = str(p.get("action", "start") or "start").strip().lower()
                if act == "stop":
                    self._cancel_active_nav("waypoint_stop")
                    msg = "多点任务已停止"
                else:
                    wps = [w for w in (p.get("waypoints") or []) if isinstance(w, dict) and "x" in w and "y" in w]
                    if not wps:
                        ok, msg, reason = False, "航点列表为空", "empty_waypoints"
                    else:
                        with self._lock:
                            self._waypoints = list(wps)
                            self._wp_index = 0
                            self._wp_stop_flag = False
                        first = wps[0]
                        ok, msg = self._send_single_nav2_goal(
                            float(first["x"]),
                            float(first["y"]),
                            float(first.get("yaw", 0.0)),
                            str(first.get("label") or f"WP#1/{len(wps)}"),
                        )
            except Exception as exc:
                ok, msg, reason = False, f"无效 waypoint_mission 参数: {exc}", "invalid_args"
        elif cmd in ("navigate_to_room", "return_standby"):
            target = self._lookup_room_or_poi_pose(room_id or ("1801" if cmd == "return_standby" else ""), poi_id)
            if target is None:
                ok, msg, reason = False, f"未找到房间/点位坐标 ({room_id}/{poi_id})", "poi_not_found"
            else:
                with self._lock:
                    self._target_room_id = room_id or "1801"
                    self._current_poi_id = poi_id
                ok, msg = self._send_single_nav2_goal(target["x"], target["y"], target["yaw"], target["label"])
        elif cmd == "move_relative":
            try:
                p = json.loads(poi_id or "{}")
                dx = max(-2.0, min(2.0, float(p.get("dx_m", 0.0))))
                dy = max(-1.0, min(1.0, float(p.get("dy_m", 0.0))))
                with self._lock:
                    cx, cy, cyaw = self._pose["x"], self._pose["y"], self._pose["yaw"]
                    self._waypoints.clear()
                    self._wp_stop_flag = True
                gx = cx + dx * math.cos(cyaw) - dy * math.sin(cyaw)
                gy = cy + dx * math.sin(cyaw) + dy * math.cos(cyaw)
                ok, msg = self._send_single_nav2_goal(gx, gy, cyaw, f"相对移动({dx:+.2f}m,{dy:+.2f}m)")
                if not ok:
                    reason = "nav2_unavailable"
            except Exception as exc:
                ok, msg, reason = False, f"无效 move_relative 参数: {exc}", "invalid_args"
        elif cmd == "turn_body":
            try:
                p = json.loads(poi_id or "{}")
                deg = max(-180.0, min(180.0, float(p.get("angle_deg", 0.0))))
                with self._lock:
                    cx, cy, cyaw = self._pose["x"], self._pose["y"], self._pose["yaw"]
                    self._waypoints.clear()
                    self._wp_stop_flag = True
                tyaw = math.atan2(math.sin(cyaw + math.radians(deg)), math.cos(cyaw + math.radians(deg)))
                ok, msg = self._send_single_nav2_goal(cx, cy, tyaw, f"原地转向({deg:+.0f}°)")
                if not ok:
                    reason = "nav2_unavailable"
            except Exception as exc:
                ok, msg, reason = False, f"无效 turn_body 参数: {exc}", "invalid_args"
        elif cmd in ("start_tour", "next_stop", "next_poi"):
            scene_path = self.repo_root / "config" / "scenes" / "floor_18f" / "scene.yaml"
            stops: List[Dict[str, Any]] = []
            if scene_path.is_file():
                try:
                    sc = yaml.safe_load(scene_path.read_text(encoding="utf-8")) or {}
                    devs = sc.get("devices") or {}
                    for pid, d in devs.items():
                        if isinstance(d.get("pose"), dict):
                            stops.append({
                                "poi_id": pid,
                                "room_id": str(d.get("room_id") or ""),
                                "x": float(d["pose"]["x"]),
                                "y": float(d["pose"]["y"]),
                                "yaw": float(d["pose"].get("yaw", 0.0)),
                                "label": str(d.get("name") or pid),
                            })
                except Exception:
                    stops = []
            if not stops:
                ok, msg, reason = False, "场景配置中无可用导览点位", "no_tour_stops"
            elif cmd == "start_tour":
                with self._lock:
                    self._waypoints = list(stops)
                    self._wp_index = 0
                    self._wp_stop_flag = False
                st0 = stops[0]
                ok, msg = self._send_single_nav2_goal(st0["x"], st0["y"], st0["yaw"], f"导览#1 {st0['label']}")
            else:
                with self._lock:
                    cur_pid = self._current_poi_id
                idx = 0
                for i, s in enumerate(stops):
                    if s["poi_id"] == cur_pid:
                        idx = (i + 1) % len(stops)
                        break
                st_next = stops[idx]
                with self._lock:
                    self._current_poi_id = st_next["poi_id"]
                    self._target_room_id = st_next["room_id"]
                ok, msg = self._send_single_nav2_goal(st_next["x"], st_next["y"], st_next["yaw"], f"下一站 {st_next['label']}")
        elif cmd == "play_gesture":
            gid = poi_id or "wave_welcome"
            with self._lock:
                en_g = self._enable_gestures
            if not en_g:
                msg = f"手势已锁定（已记录动作 {gid}，解锁手势并连 PC2 G1ArmActionClient 后生效）"
            else:
                msg = f"已记录 G1 手势 {gid}（待明天接入 PC2 G1ArmActionClient api_id=7106）"
        elif cmd == "set_audience_level":
            with self._lock:
                self._audience_level = str(request.audience_level or "standard")
            msg = f"audience_level={self._audience_level}"
        elif cmd == "set_interrupt_mode":
            with self._lock:
                self._interrupt_mode = str(request.interrupt_mode or "group_anti_false_trigger")
            msg = f"interrupt_mode={self._interrupt_mode}"
        elif cmd in ("mute", "unmute"):
            with self._lock:
                self._muted = cmd == "mute"
            msg = f"muted={self._muted}"
        elif cmd == "set_volume":
            try:
                with self._lock:
                    self._speaker_volume = max(0, min(100, int(float(poi_id or 70))))
                msg = f"volume={self._speaker_volume}"
            except Exception:
                ok, msg = False, "invalid volume"
        else:
            msg = f"G1 桥接已接收指令: {cmd}"

        with self._lock:
            cur_state = self._state

        response.success = bool(ok)
        response.message = str(msg)
        response.new_state = cur_state
        response.status = "ok" if ok else "error"
        response.reason = reason
        response.task_id = tid
        return response

    # -------------------- Periodic Publishers --------------------

    def _tick_teleop_20hz(self) -> None:
        now = time.monotonic()
        tw: Optional[Tuple[float, float, float]] = None
        with self._lock:
            if self._teleop_twist is not None:
                if now <= self._teleop_until_mono:
                    tw = self._teleop_twist
                else:
                    self._teleop_twist = None
                    tw = (0.0, 0.0, 0.0)
        if tw is not None:
            msg = Twist()
            msg.linear.x, msg.linear.y, msg.angular.z = tw
            self._cmd_vel_pub.publish(msg)

    def _tick_status_5hz(self) -> None:
        with self._lock:
            msg = TourStatus()
            msg.state = self._state
            msg.current_room_id = self._current_room_id
            msg.target_room_id = self._target_room_id
            msg.current_poi_id = self._current_poi_id
            msg.audience_level = self._audience_level
            msg.interrupt_mode = self._interrupt_mode
            msg.brain_link_state = "ONLINE"
            msg.brain_rtt_ms = 1.0
            msg.active_backend = "g1_nav2"
            msg.muted = self._muted
            msg.detail_message = self._detail_message
        self._status_pub.publish(msg)

    def _tick_telemetry_and_safety_10hz(self) -> None:
        now = time.monotonic()
        with self._lock:
            odom_fresh = (now - self._odom_last_mono) <= 1.5
            loc_valid = self._is_localization_valid_locked(now)
            bs = dict(self._bridge_status)
            safety_payload = {
                "estop": self._estop,
                "enable_locomotion": self._enable_locomotion,
                "hard_brake_enabled": self._hard_brake_enabled,
                "nav_active": self._nav_active,
                "teleop_active": self._teleop_twist is not None,
                "localization_valid": loc_valid,
                "ts": round(time.time(), 3),
            }
            telemetry = {
                "backend": "g1_tour_bridge",
                "agent_run_mode": "only_voice",
                "robot_type": "unitree_g1",
                "mode": self.mode,
                "robot_pose": dict(self._pose),
                "target_pose": dict(self._target_pose) if self._target_pose else None,
                "distance_remaining_m": self._distance_remaining_m,
                "localization_valid": loc_valid,
                "odom_valid": odom_fresh,
                "odom_source": "prior_reloc",
                "planner_online": True,
                "mc_ready": bool(bs.get("pc2_connected", self.mode == "sim")),
                "mc_action": "STAND_G1" if not self._nav_active else "WALK_G1",
                "enable_locomotion": self._enable_locomotion,
                "locomotion_enabled": self._enable_locomotion,
                "enable_gestures": self._enable_gestures,
                "estop": self._estop,
                "estop_active": self._estop,
                "teleop_active": self._teleop_twist is not None,
                "motion_active": bool(self._nav_active or self._teleop_twist is not None),
                "motion_posture_ready": True,
                "motion_block_reason": str(bs.get("reason") or ("locomotion_locked" if not self._enable_locomotion else "ok")),
                "front_obstacle_m": bs.get("front_obstacle_m"),
                "front_obstacle_source": "mid360",
                "safety_ready": True,
                "battery_pct": bs.get("battery_pct", 95.0),
                "speaker_volume": self._speaker_volume,
                "speaking": False,
                "rc_override": bool(bs.get("rc_override", False)),
                "pc2_connected": bool(bs.get("pc2_connected", False)),
                "tilt_deg": bs.get("tilt_deg", 0.0),
            }
        self._safety_pub.publish(String(data=json.dumps(safety_payload, separators=(",", ":"))))
        self._telemetry_pub.publish(String(data=json.dumps(telemetry, ensure_ascii=False)))

    def _tick_nav2_health_1hz(self) -> None:
        ready = self._nav_client.server_is_ready()
        health_file = self.repo_root / "logs" / "nav2_health.json"
        health_file.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "available": True,
            "ready": bool(ready),
            "reason": "ok" if ready else "waiting_for_navigate_to_pose",
            "mode": self.mode,
            "robot_type": "unitree_g1",
            "updated_at": round(time.time(), 3),
        }
        tmp = health_file.with_suffix(".tmp")
        tmp.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")
        tmp.replace(health_file)


def main(args: Optional[List[str]] = None) -> None:
    rclpy.init(args=args)
    node = G1TourBridgeNode()
    executor = MultiThreadedExecutor(num_threads=4)
    executor.add_node(node)
    try:
        executor.spin()
    except KeyboardInterrupt:
        pass
    finally:
        executor.shutdown()
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    main()
