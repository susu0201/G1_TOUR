"""Unitree G1 Tour Guide Console <-> Nav2 ROS 2 Bridge Node.

Implements the exact ROS 2 contract consumed by web_console (_Ros2ConsoleClient):
  - Publishes /tour_guide/status (agibot_x2_interfaces/msg/TourStatus)
  - Publishes /x2_hal/telemetry  (std_msgs/msg/String JSON)
  - Serves    /tour_guide/execute_command (agibot_x2_interfaces/srv/ExecuteTourCommand)
  - Drives    Nav2 /navigate_to_pose (nav2_msgs/action/NavigateToPose)
  - Writes    <repo_root>/logs/nav2_health.json for the Console status bar
"""
from __future__ import annotations

from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import math
import os
from pathlib import Path
import queue
import threading
import time
from typing import Any, Dict, List, Optional, Tuple
import urllib.request

import rclpy
from agibot_x2_interfaces.msg import TourStatus
from agibot_x2_interfaces.srv import ExecuteTourCommand
from geometry_msgs.msg import PoseStamped, Twist
from nav2_msgs.action import ComputePathToPose, NavigateToPose
from nav_msgs.msg import Odometry, Path as NavPath
from rclpy.action import ActionClient
from rclpy.callback_groups import ReentrantCallbackGroup
from rclpy.executors import MultiThreadedExecutor
from rclpy.node import Node
from rclpy.qos import HistoryPolicy, QoSProfile, ReliabilityPolicy
from std_msgs.msg import Float32, String
import yaml

from g1_tour_bridge.motion_arbiter import MotionArbiter, MotionToken


def _yaw_from_quat(x: float, y: float, z: float, w: float) -> float:
    return math.atan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z))


def evaluate_corridor_uturn_guard(
    plan_xy: List[Tuple[float, float]],
    *,
    robot_x: float,
    robot_y: float,
    robot_yaw: float,
    prev_plan_len_m: float,
    front_obstacle_m: Optional[float],
    nav_follow_elapsed_s: float,
    dist_to_goal_m: float,
) -> Tuple[bool, float, float]:
    """Detect mid-corridor backward U-turn detours triggered by temporary obstacles.

    Returns (should_yield, plan_len_m, heading_delta_deg).
    Triggers ONLY when the robot is already mid-walk (past Stage-0 startup), away from goal,
    faces a real front obstacle (<= 2.2m), and Nav2 suddenly flips the path > 105 deg backward
    with a >= 3.5m length jump (attempting a whole-floor alternate loop instead of waiting).
    """
    if len(plan_xy) < 2:
        return False, 0.0, 0.0
    plan_len = 0.0
    target_pt = plan_xy[-1]
    found_lookahead = False
    for i in range(1, len(plan_xy)):
        x0, y0 = plan_xy[i - 1]
        x1, y1 = plan_xy[i]
        plan_len += math.hypot(x1 - x0, y1 - y0)
        if not found_lookahead and math.hypot(x1 - robot_x, y1 - robot_y) >= 0.60:
            target_pt = (x1, y1)
            found_lookahead = True
    if math.hypot(target_pt[0] - robot_x, target_pt[1] - robot_y) < 0.25:
        return False, plan_len, 0.0
    plan_yaw = math.atan2(target_pt[1] - robot_y, target_pt[0] - robot_x)
    heading_delta_deg = abs(math.degrees(math.remainder(plan_yaw - robot_yaw, math.tau)))
    should_yield = (
        nav_follow_elapsed_s >= 2.5
        and dist_to_goal_m >= 1.2
        and front_obstacle_m is not None
        and 0.1 < float(front_obstacle_m) <= 2.2
        and heading_delta_deg >= 105.0
        and prev_plan_len_m > 0.5
        and (plan_len - prev_plan_len_m) >= 3.5
    )
    return should_yield, plan_len, heading_delta_deg


# Verified Unitree G1 EDU built-in firmware arm gesture IDs (GetActionList api_id=7107)
G1_GESTURE_ID_MAP: Dict[str, int] = {
    "turn_back_wave": 1,
    "turn_wave": 1,
    "blow_kiss_both": 11,
    "blow_kiss_with_both_hands": 11,
    "flying_kiss": 11,
    "blow_kiss": 11,
    "kiss": 11,
    "blow_kiss_left": 12,
    "blow_kiss_with_left_hand": 12,
    "blow_kiss_right": 13,
    "blow_kiss_with_right_hand": 13,
    "both_hands_up": 15,
    "hands_up": 15,
    "raise_both_hands": 15,
    "clamp": 17,
    "fist_salute": 17,
    "salute": 17,
    "baoquan": 17,
    "high_five": 18,
    "highfive": 18,
    "clap": 18,
    "applause": 18,
    "hug": 19,
    "embrace": 19,
    "heart": 20,
    "make_heart": 20,
    "make_heart_with_both_hands": 20,
    "love": 20,
    "heart_right": 21,
    "heart_single": 21,
    "make_heart_with_right_hand": 21,
    "refuse": 22,
    "reject": 22,
    "no": 22,
    "right_hand_up": 23,
    "raise_hand": 23,
    "hand_up": 23,
    "ultraman_ray": 24,
    "ultraman": 24,
    "beam": 24,
    "wave_welcome": 25,
    "wave": 25,
    "wave_hand": 25,
    "wave_under_head": 25,
    "hello": 25,
    "greet": 25,
    "welcome": 25,
    "wave_high": 26,
    "wave_above_head": 26,
    "goodbye": 26,
    "bye": 26,
    "farewell": 26,
    "shake_hand": 27,
    "handshake": 27,
    "shake_hands": 27,
    "box_left_win": 28,
    "box_left_hand_win": 28,
    "box_right_win": 29,
    "box_right_hand_win": 29,
    "box_both_win": 30,
    "box_both_hand_win": 30,
    "victory": 30,
    "cheer": 30,
    "right_hand_on_heart": 33,
    "thanks": 33,
    "sincere": 33,
    "bow_farewell": 33,
    "bow": 33,
    "present_right_open": 34,
    "both_hands_up_deviate_right": 34,
    "present": 34,
    "introduce": 34,
    "explain": 34,
    "speak": 34,
    "guide": 34,
    "point_right": 34,
    "forward_push": 36,
    "push": 36,
    "release_arm": 99,
    "release": 99,
    "reset": 99,
    "neutral": 99,
    "stop_gesture": 99,
}

# Verified Unitree G1 EDU built-in named performances (ExecuteAction(name), duration_s)
G1_CUSTOM_ACTION_MAP: Dict[str, Tuple[str, float]] = {
    "waist_drum_dance": ("Waist_Drum_Dance", 10.5),
    "dance": ("Waist_Drum_Dance", 10.5),
    "dance_1": ("Waist_Drum_Dance", 10.5),
    "scratch_head": ("Scratch_head", 9.0),
    "spin_discs": ("Spin_discs", 8.0),
    "dj": ("Spin_discs", 8.0),
    "throw_money": ("Throw_money", 9.0),
}


def _resolve_g1_gesture(name_or_id: str) -> Tuple[Optional[int], str, float]:
    """Return (numeric_id_or_None, custom_action_name, auto_release_delay_s)."""
    raw = str(name_or_id or "").strip()
    low = raw.lower()
    if not low:
        return None, "", 0.0
    if low in G1_CUSTOM_ACTION_MAP:
        cname, dur = G1_CUSTOM_ACTION_MAP[low]
        return None, cname, dur
    if low in G1_GESTURE_ID_MAP:
        gid = G1_GESTURE_ID_MAP[low]
        return gid, "", (0.0 if gid == 99 else 4.5)
    if low.isdigit():
        gid = int(low)
        return gid, "", (0.0 if gid == 99 else 4.5)
    for k, (cname, dur) in G1_CUSTOM_ACTION_MAP.items():
        if k in low:
            return None, cname, dur
    for k, v in G1_GESTURE_ID_MAP.items():
        if k in low:
            return v, "", (0.0 if v == 99 else 4.5)
    return None, "", 0.0


def _http_json(url: str, payload: Optional[Dict[str, Any]] = None, timeout_s: float = 4.0) -> Optional[Dict[str, Any]]:
    try:
        if payload is not None:
            data = json.dumps(payload, ensure_ascii=False).encode("utf-8")
            req = urllib.request.Request(url, data=data, method="POST", headers={"Content-Type": "application/json"})
        else:
            req = urllib.request.Request(url, method="GET")
        with urllib.request.urlopen(req, timeout=timeout_s) as resp:
            raw = resp.read().decode("utf-8", errors="ignore")
            return json.loads(raw) if raw else {}
    except Exception:
        return None


class G1TourBridgeNode(Node):
    def __init__(self) -> None:
        super().__init__("g1_tour_bridge")

        default_repo = (
            os.environ.get("AGIBOT_PROJECT_ROOT")
            or os.environ.get("AGIBOT_TOUR_GUIDE_ROOT")
            or "/home/swf/ROBOT/g1_tour_guide"
        ).rstrip("/")
        self.declare_parameter("repo_root", default_repo)
        self.declare_parameter("enable_locomotion_on_start", False)
        self.declare_parameter("mode", "sim")
        self.declare_parameter("pc2_media_url", os.environ.get("PC2_MEDIA_URL", "http://192.168.1.50:19522"))
        self.declare_parameter("console_url", os.environ.get("CONSOLE_URL", "http://127.0.0.1:8090"))
        self.declare_parameter("brain_server_url", os.environ.get("BRAIN_SERVER_URL", "http://127.0.0.1:8100"))

        self.repo_root = Path(str(self.get_parameter("repo_root").value))
        self.mode = str(self.get_parameter("mode").value or "sim").strip().lower()
        self.pc2_media_url = str(self.get_parameter("pc2_media_url").value or "http://192.168.1.50:19522").rstrip("/")
        self.console_url = str(self.get_parameter("console_url").value or "http://127.0.0.1:8090").rstrip("/")
        self.brain_server_url = str(self.get_parameter("brain_server_url").value or "http://127.0.0.1:8100").rstrip("/")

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
        self._unbounded_motion: bool = False
        self._auto_speaking_gestures: bool = True
        self._tts_engine_mode: str = "cosyvoice_stream"
        self._task_seq: int = 0

        # Pose & sensor telemetry
        self._pose: Dict[str, float] = {"x": 0.0, "y": 0.0, "yaw": 0.0}
        self._target_pose: Optional[Dict[str, float]] = None
        self._distance_remaining_m: float = 0.0
        self._odom_last_mono: float = -1e9
        self._reloc_last_mono: float = -1e9
        self._relocalized: bool = False
        self._bridge_status: Dict[str, Any] = {}
        self._rc_cancel_seq_seen: Optional[int] = None
        self._rc_lock_seq_seen: Optional[int] = None

        # Single-owner motion arbiter + active Nav2 goal & multi-waypoint queue
        self._motion = MotionArbiter()
        self._teleop_token: Optional[MotionToken] = None
        self._active_goal_handle: Any = None
        self._active_nav_token: Optional[MotionToken] = None
        self._active_nav_goal: Optional[NavigateToPose.Goal] = None
        self._active_nav_label: str = ""
        self._nav_follow_start_mono: float = 0.0
        self._last_plan_len_m: float = 0.0
        self._yield_bypassed_for_goal: bool = False
        self._last_yield_speech_mono: float = -1e9
        self._front_obstacle_m: Optional[float] = None
        self._nav_goal_gen: int = 0
        self._nav_active: bool = False
        self._nav_align_yaw: Optional[float] = None
        self._waypoints: List[Dict[str, Any]] = []
        self._wp_index: int = 0
        self._wp_stop_flag: bool = False

        # Auto-tour narration & action sequence FSM state
        self._tour_active: bool = False
        self._tour_paused: bool = False
        self._tour_gen: int = 0
        self._suppress_next_explain: bool = False
        self._welcome_on_arrival: bool = False
        self._explain_on_arrival: Optional[Dict[str, str]] = None
        self._seq_gen: int = 0
        self._nav_done_event = threading.Event()
        self._nav_last_status: int = 0

        # Curated speaking accompaniment gesture scheduler (strictly balance-safe gestures only)
        self._speaking_gesture_pool: List[str] = self._load_speaking_gesture_pool()
        self._speaking_gesture_idx: int = 0
        self._speech_gesture_active: bool = False
        self._speech_last_chunk_mono: float = 0.0
        self._speech_gesture_last_mono: float = 0.0
        self._micro_motion_active: bool = False
        self._micro_motion_gen: int = 0

        # Media (PC2 speaker/mic) & gesture state
        self._speaking: bool = False
        self._media_health: Dict[str, Any] = {}
        self._tts_q: "queue.Queue[Dict[str, Any]]" = queue.Queue(maxsize=128)
        self._gesture_seq: int = 0
        self._last_gesture_name: str = ""
        self._last_gesture_id: int = -1
        self._last_gesture_status: str = "idle"
        self._last_gesture_mono: float = 0.0
        self._last_gesture_wall_ts: float = 0.0
        self._release_timer: Optional[threading.Timer] = None
        self._stop_threads = threading.Event()

        # Teleop velocity state
        self._teleop_twist: Optional[Tuple[float, float, float]] = None
        self._teleop_until_mono: float = 0.0

        be_qos = QoSProfile(depth=5, history=HistoryPolicy.KEEP_LAST, reliability=ReliabilityPolicy.BEST_EFFORT)

        self._status_pub = self.create_publisher(TourStatus, "/tour_guide/status", 10)
        self._telemetry_pub = self.create_publisher(String, "/x2_hal/telemetry", 10)
        self._safety_pub = self.create_publisher(String, "/g1/safety_state", 10)
        self._gesture_pub = self.create_publisher(String, "/g1/gesture_cmd", 10)
        self._cmd_vel_pub = self.create_publisher(Twist, "/cmd_vel", 10)

        self.create_subscription(Odometry, "/slam/localized_odom", self._on_odom, be_qos, callback_group=self._cb_group)
        self.create_subscription(String, "/slam/reloc_status", self._on_reloc_status, be_qos, callback_group=self._cb_group)
        self.create_subscription(String, "/g1/cmd_vel_bridge_status", self._on_bridge_status, 10, callback_group=self._cb_group)
        self.create_subscription(Float32, "/g1/front_obstacle_m", self._on_front_obstacle, 10, callback_group=self._cb_group)
        self.create_subscription(NavPath, "/plan", self._on_nav_plan, 5, callback_group=self._cb_group)
        self.create_subscription(String, "/tour_guide/tts_audio_b64", self._on_tts_audio_b64, 50, callback_group=self._cb_group)
        self.create_subscription(String, "/tour_guide/action_cue", self._on_action_cue, 10, callback_group=self._cb_group)

        self._nav_client = ActionClient(self, NavigateToPose, "/navigate_to_pose", callback_group=self._cb_group)
        self._plan_client = ActionClient(self, ComputePathToPose, "/compute_path_to_pose", callback_group=self._cb_group)
        self._cmd_srv = self.create_service(
            ExecuteTourCommand,
            "/tour_guide/execute_command",
            self._handle_execute_command,
            callback_group=self._cb_group,
        )

        self.create_timer(0.20, self._tick_status_5hz, callback_group=self._cb_group)
        self.create_timer(0.10, self._tick_telemetry_and_safety_10hz, callback_group=self._cb_group)
        self.create_timer(0.05, self._tick_teleop_20hz, callback_group=self._cb_group)
        self.create_timer(0.50, self._tick_speaking_gestures_2hz, callback_group=self._cb_group)
        self.create_timer(1.00, self._tick_nav2_health_1hz, callback_group=self._cb_group)

        self._tts_worker = threading.Thread(target=self._tts_dispatch_loop, daemon=True)
        self._tts_worker.start()
        if self.mode == "live":
            self._media_poll_worker = threading.Thread(target=self._media_health_loop, daemon=True)
            self._media_poll_worker.start()
            self._vision_proxy_worker = threading.Thread(target=self._vision_latest_proxy_loop, daemon=True)
            self._vision_proxy_worker.start()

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

    def _on_front_obstacle(self, msg: Float32) -> None:
        val = float(msg.data)
        with self._lock:
            self._front_obstacle_m = val if (math.isfinite(val) and val > 0.0) else None

    def _on_nav_plan(self, msg: NavPath) -> None:
        poses = msg.poses or []
        if len(poses) < 2:
            return
        plan_xy = [(float(ps.pose.position.x), float(ps.pose.position.y)) for ps in poses]
        now = time.monotonic()
        trigger_yield: Optional[Tuple[NavigateToPose.Goal, str, MotionToken, Any, float, float]] = None
        with self._lock:
            if (
                not self._nav_active
                or self._active_nav_token is None
                or self._active_nav_goal is None
                or self._motion.current_kind() != "NAV_FOLLOW"
                or self._yield_bypassed_for_goal
            ):
                return
            rx, ry, ryaw = float(self._pose["x"]), float(self._pose["y"]), float(self._pose["yaw"])
            gx = float(self._active_nav_goal.pose.pose.position.x)
            gy = float(self._active_nav_goal.pose.pose.position.y)
            dist_goal = math.hypot(gx - rx, gy - ry)
            should_yield, plan_len, delta_deg = evaluate_corridor_uturn_guard(
                plan_xy,
                robot_x=rx,
                robot_y=ry,
                robot_yaw=ryaw,
                prev_plan_len_m=self._last_plan_len_m,
                front_obstacle_m=self._front_obstacle_m,
                nav_follow_elapsed_s=max(0.0, now - self._nav_follow_start_mono),
                dist_to_goal_m=dist_goal,
            )
            if not should_yield:
                # Track baseline forward path length smoothly (ignore spurious U-turn spikes)
                if plan_len > 0.3 and delta_deg < 90.0:
                    self._last_plan_len_m = plan_len
                return
            tok = self._active_nav_token
            if not self._motion.transition(tok, "CORRIDOR_YIELD"):
                return
            gh = self._active_goal_handle
            self._active_goal_handle = None
            goal_copy = self._active_nav_goal
            label_copy = self._active_nav_label
            self._detail_message = f"前方通道较窄，正在礼貌等待让行（目标：{label_copy}）"
            trigger_yield = (goal_copy, label_copy, tok, gh, plan_len, delta_deg)

        if trigger_yield is not None:
            goal_copy, label_copy, tok, gh, plan_len, delta_deg = trigger_yield
            self.get_logger().warn(
                f"Corridor U-turn guard triggered (plan_delta={delta_deg:.0f}deg, len={plan_len:.1f}m); "
                "stopping cleanly to yield instead of spinning backward"
            )
            if gh is not None:
                try:
                    gh.cancel_goal_async()
                except Exception:
                    pass
            self._publish_zero_vel()
            threading.Thread(
                target=self._run_corridor_yield_wait,
                args=(goal_copy, label_copy, tok),
                daemon=True,
            ).start()

    def _run_corridor_yield_wait(
        self,
        goal: NavigateToPose.Goal,
        label: str,
        token: MotionToken,
    ) -> None:
        """Hold zero velocity facing forward in a narrow corridor, politely ask to pass, then resume."""
        t0 = time.monotonic()
        spoke_yield = False
        max_wait_s = 15.0
        while not self._stop_threads.is_set() and self._motion.is_active(token):
            self._publish_zero_vel()
            elapsed = time.monotonic() - t0
            with self._lock:
                fm = self._front_obstacle_m
                can_speak = (self.mode == "live" and not self._muted and (time.monotonic() - self._last_yield_speech_mono) >= 18.0)
            if not spoke_yield and elapsed >= 2.5 and (fm is not None and fm <= 1.6):
                spoke_yield = True
                if can_speak:
                    with self._lock:
                        self._last_yield_speech_mono = time.monotonic()
                    threading.Thread(
                        target=lambda: _http_json(
                            f"{self.console_url}/api/interact",
                            {
                                "query_text": "前方窄走廊有人挡路，请用简短礼貌的一句话请对方稍微让一下路，不要调用任何工具。",
                                "enable_tts": True,
                                "attach_recent_frames": False,
                            },
                            timeout_s=12.0,
                        ),
                        daemon=True,
                    ).start()

            # Check if forward path opened up (or wait budget expired -> allow alternate corridor)
            clear_ahead = (fm is None or fm >= 1.25)
            if (elapsed >= 1.2 and clear_ahead) or elapsed >= max_wait_s:
                allow_alt = elapsed >= max_wait_s
                if not self._motion.transition(token, "NAV_FOLLOW"):
                    return
                with self._lock:
                    self._nav_follow_start_mono = time.monotonic()
                    self._last_plan_len_m = 0.0
                    self._yield_bypassed_for_goal = allow_alt
                    self._detail_message = (
                        f"前方仍受阻，正在重新规划绕行至 {label}"
                        if allow_alt
                        else f"前方通道已让开，继续前往 {label}"
                    )
                self.get_logger().info(
                    f"Corridor yield ended after {elapsed:.1f}s (allow_alternate={allow_alt}); resuming Nav2 to {label}"
                )
                send_future = self._nav_client.send_goal_async(goal, feedback_callback=self._on_nav2_feedback)
                send_future.add_done_callback(lambda fut, t=token: self._on_nav2_goal_response(fut, label, t))
                return
            time.sleep(0.4)

    def _on_bridge_status(self, msg: String) -> None:
        try:
            data = json.loads(str(msg.data or "{}"))
            if not isinstance(data, dict):
                return
            trigger_cancel = False
            trigger_lock = False
            with self._lock:
                self._bridge_status = data
                if "rc_cancel_seq" in data:
                    cseq = int(data["rc_cancel_seq"])
                    if self._rc_cancel_seq_seen is None:
                        self._rc_cancel_seq_seen = cseq
                    elif cseq != self._rc_cancel_seq_seen:
                        self._rc_cancel_seq_seen = cseq
                        if cseq > 0:
                            trigger_cancel = True
                if "rc_lock_seq" in data:
                    lseq = int(data["rc_lock_seq"])
                    if self._rc_lock_seq_seen is None:
                        self._rc_lock_seq_seen = lseq
                    elif lseq != self._rc_lock_seq_seen:
                        self._rc_lock_seq_seen = lseq
                        if lseq > 0:
                            trigger_lock = True
                            trigger_cancel = True
            if trigger_lock:
                with self._lock:
                    self._enable_locomotion = False
                    self._teleop_twist = None
                self._cancel_active_nav("rc_F1_lock")
                if self.mode == "live":
                    threading.Thread(target=_http_json, args=(f"{self.pc2_media_url}/stop", {}, 1.5), daemon=True).start()
                with self._lock:
                    self._detail_message = "实体遥控 F1 已中止导航/导览并锁定底盘"
                self.get_logger().warn("RC shortcut F1 triggered: cancelled active nav/tour & locked locomotion")
            elif trigger_cancel:
                with self._lock:
                    self._teleop_twist = None
                self._cancel_active_nav("rc_Select_cancel")
                if self.mode == "live":
                    threading.Thread(target=_http_json, args=(f"{self.pc2_media_url}/stop", {}, 1.5), daemon=True).start()
                with self._lock:
                    self._detail_message = "实体遥控 Select 已中止导航/导览（已停止，不再继续）"
                self.get_logger().warn("RC shortcut Select triggered: cancelled active nav/tour")
        except Exception:
            pass

    def _load_speaking_gesture_pool(self) -> List[str]:
        """Load curated balance-safe speaking gestures from robot_actions.yaml (excludes torso-leaning id=33)."""
        default_pool = ["present_right_open", "right_hand_up"]
        allowed = {"present_right_open", "right_hand_up"}
        cfg_path = self.repo_root / "config" / "robot_actions.yaml"
        if cfg_path.is_file():
            try:
                data = yaml.safe_load(cfg_path.read_text(encoding="utf-8")) or {}
                raw = data.get("speaking_accompaniment") or []
                clean = [str(g).strip() for g in raw if str(g).strip() in allowed]
                if clean:
                    return clean
            except Exception:
                pass
        return default_pool

    def _next_speaking_gesture_locked(self) -> str:
        pool = self._speaking_gesture_pool or ["present_right_open"]
        g = pool[self._speaking_gesture_idx % len(pool)]
        self._speaking_gesture_idx = (self._speaking_gesture_idx + 1) % len(pool)
        return g

    def _tick_speaking_gestures_2hz(self) -> None:
        """Cadence balance-safe gestures during continuous speech with generous spacing to avoid 7401 collisions."""
        now = time.monotonic()
        next_g: Optional[str] = None
        do_release = False
        with self._lock:
            if not self._speech_gesture_active:
                return
            still_speaking = self._speaking or ((now - self._speech_last_chunk_mono) <= 2.2)
            can_g = self._enable_gestures and self._auto_speaking_gestures and not self._nav_active and not self._micro_motion_active and not self._estop
            if not can_g or not still_speaking:
                self._speech_gesture_active = False
                if self._enable_gestures and not self._estop and not self._nav_active:
                    do_release = True
            elif (now - self._speech_gesture_last_mono) >= 8.5:
                next_g = self._next_speaking_gesture_locked()
                self._speech_gesture_last_mono = now
        if do_release:
            self._dispatch_gesture("release_arm", auto_release_s=0.0)
        elif next_g is not None:
            self._dispatch_gesture(next_g, auto_release_s=0.0)

    def _on_tts_audio_b64(self, msg: String) -> None:
        try:
            data = json.loads(str(msg.data or "{}"))
            if not isinstance(data, dict):
                return
            wav_b64 = str(data.get("wav_b64") or "")
            if not wav_b64:
                return
            now = time.monotonic()
            first_gesture: Optional[str] = None
            with self._lock:
                if self._muted:
                    return
                auto_g = self._enable_gestures and self._auto_speaking_gestures and not self._nav_active and not self._estop
                suppress_g = bool(data.get("suppress_gesture", False))
                chunk_idx = int(data.get("chunk_index", 0))
                if auto_g and not suppress_g:
                    self._speech_last_chunk_mono = now
                    if chunk_idx == 0 or not self._speech_gesture_active:
                        self._speech_gesture_active = True
                        if (now - self._last_gesture_mono) >= 3.0:
                            first_gesture = self._next_speaking_gesture_locked()
                            self._speech_gesture_last_mono = now
            if first_gesture is not None:
                self._dispatch_gesture(first_gesture, auto_release_s=0.0)
            if self._tts_q.full():
                try:
                    self._tts_q.get_nowait()
                except queue.Empty:
                    pass
            self._tts_q.put_nowait(data)
        except Exception:
            pass

    def _on_action_cue(self, msg: String) -> None:
        try:
            data = json.loads(str(msg.data or "{}"))
            if not isinstance(data, dict):
                return
            cue = str(data.get("gesture_id") or data.get("gesture") or data.get("action") or "").strip()
            if not cue:
                return
            with self._lock:
                can = self._enable_gestures and not self._nav_active and not self._estop
            if can and (time.monotonic() - self._last_gesture_mono) >= 3.0:
                self._dispatch_gesture(cue)
        except Exception:
            pass

    def _tts_dispatch_loop(self) -> None:
        while not self._stop_threads.is_set():
            try:
                item = self._tts_q.get(timeout=0.4)
            except queue.Empty:
                continue
            if self.mode != "live":
                continue
            with self._lock:
                if self._muted:
                    continue
                self._speaking = True
            _http_json(
                f"{self.pc2_media_url}/speak",
                {
                    "wav_b64": str(item.get("wav_b64") or ""),
                    "turn_id": str(item.get("turn_id") or ""),
                    "chunk_index": int(item.get("chunk_index", 0)),
                    "replace": bool(item.get("replace", False)),
                },
                timeout_s=12.0,
            )

    def _media_health_loop(self) -> None:
        while not self._stop_threads.is_set():
            res = _http_json(f"{self.pc2_media_url}/health", timeout_s=1.5)
            if isinstance(res, dict) and res.get("ok"):
                with self._lock:
                    self._media_health = res
                    self._speaking = bool(res.get("speaking", False))
                    if isinstance(res.get("volume"), (int, float)):
                        self._speaker_volume = int(res["volume"])
            self._stop_threads.wait(0.5)

    def _vision_latest_proxy_loop(self) -> None:
        """Serve /latest_frame on 127.0.0.1:8095 for web_console 01 作业主控 live D435i preview."""
        brain_url = self.brain_server_url
        class _VisionHandler(BaseHTTPRequestHandler):
            def log_message(self, fmt: str, *args: Any) -> None:
                return

            def do_GET(self) -> None:
                if self.path.startswith("/latest_frame"):
                    data = _http_json(f"{brain_url}/v1/vision/latest?source=rgb_front", timeout_s=1.2)
                    if not isinstance(data, dict):
                        data = {"available": False, "image_b64": ""}
                    raw = json.dumps(data, ensure_ascii=False).encode("utf-8")
                    self.send_response(200)
                    self.send_header("Content-Type", "application/json")
                    self.send_header("Content-Length", str(len(raw)))
                    self.end_headers()
                    self.wfile.write(raw)
                else:
                    self.send_response(404)
                    self.end_headers()

        try:
            ThreadingHTTPServer.allow_reuse_address = True
            srv = ThreadingHTTPServer(("127.0.0.1", 8095), _VisionHandler)
            self.get_logger().info("Started local vision preview proxy on http://127.0.0.1:8095/latest_frame")
            srv.serve_forever()
        except Exception as exc:
            self.get_logger().warn(f"Vision preview proxy (:8095) not started: {exc}")

    def _dispatch_gesture(self, name_or_id: str, auto_release_s: Optional[float] = None) -> Tuple[bool, str]:
        gid, custom_name, default_release_s = _resolve_g1_gesture(name_or_id)
        if gid is None and not custom_name:
            return False, f"宇树 G1 不支持该手势: {name_or_id}"
        eff_release = default_release_s if auto_release_s is None else float(auto_release_s)
        with self._lock:
            if self._estop:
                return False, "急停激活中，禁止执行手势"
            if not self._enable_gestures:
                target_desc = custom_name or f"id={gid}"
                return False, f"手势已锁定（请先在控制台解锁手势，目标动作 {name_or_id} -> {target_desc}）"
            self._gesture_seq += 1
            seq = self._gesture_seq
            self._last_gesture_name = str(name_or_id)
            self._last_gesture_id = gid if gid is not None else -1
            self._last_gesture_mono = time.monotonic()
            self._last_gesture_wall_ts = time.time()
            target_desc = custom_name or f"id={gid}"
            self._last_gesture_status = f"sent:{name_or_id}({target_desc},seq={seq})"
            if self._release_timer is not None:
                self._release_timer.cancel()
                self._release_timer = None
        payload: Dict[str, Any] = {"seq": seq, "name": str(name_or_id)}
        if custom_name:
            payload["gesture_name"] = custom_name
        elif gid is not None:
            payload["gesture_id"] = gid
        self._gesture_pub.publish(String(data=json.dumps(payload, ensure_ascii=False)))
        if gid != 99 and eff_release > 0.0:
            def _release() -> None:
                with self._lock:
                    if not self._enable_gestures or self._estop or self._gesture_seq != seq:
                        return
                    self._gesture_seq += 1
                    rseq = self._gesture_seq
                    self._last_gesture_status = f"auto_release(id=99,seq={rseq})"
                self._gesture_pub.publish(String(data=json.dumps({"gesture_id": 99, "seq": rseq, "name": "release"})))
            t = threading.Timer(eff_release, _release)
            t.daemon = True
            with self._lock:
                self._release_timer = t
            t.start()
        return True, f"已下发 G1 动作 {name_or_id} ({target_desc})"

    def _run_tour_stop_narration(self, stop_info: Dict[str, Any], tour_gen: int) -> None:
        """Upon arriving at a tour stop, narrate via brain_server -> G1 speaker, then advance."""
        label = str(stop_info.get("label") or stop_info.get("poi_id") or "当前展位")
        room_id = str(stop_info.get("room_id") or "")
        poi_id = str(stop_info.get("poi_id") or "")
        with self._lock:
            if not self._tour_active or self._tour_gen != tour_gen:
                return
            self._state = "EXPLAINING"
            self._current_room_id = room_id or self._current_room_id
            self._current_poi_id = poi_id
            self._detail_message = f"正在讲解：{label}"
            can_g = self._enable_gestures and not self._estop
            suppressed = self._suppress_next_explain
            self._suppress_next_explain = False

        if can_g and self._auto_speaking_gestures:
            self._dispatch_gesture("present")

        if not suppressed:
            prompt = f"我们现在到达了{room_id}房间的「{label}」展位，请用自然亲切的导览员口吻，用2到3句话简明介绍这个展位或设备，不要调用移动工具。"
            nar_ok = False
            for attempt in range(2):
                resp_body = _http_json(
                    f"{self.console_url}/api/interact",
                    {"query_text": prompt, "enable_tts": True, "attach_recent_frames": False},
                    timeout_s=28.0,
                )
                if isinstance(resp_body, dict) and not resp_body.get("error"):
                    nar_ok = True
                    break
                self.get_logger().warn(f"Tour stop narration attempt {attempt + 1} failed for {label}: {resp_body}")
                if attempt == 0:
                    time.sleep(1.5)
            if not nar_ok:
                self.get_logger().warn(f"Tour stop narration gave up after 2 attempts for {label}")

        time.sleep(1.5)
        deadline = time.monotonic() + 45.0
        while time.monotonic() < deadline and not self._stop_threads.is_set():
            with self._lock:
                if not self._tour_active or self._tour_gen != tour_gen:
                    return
                if self._tour_paused:
                    time.sleep(0.3)
                    continue
                speaking = self._speaking
            if not speaking:
                break
            time.sleep(0.3)

        for _ in range(10):
            with self._lock:
                if not self._tour_active or self._tour_gen != tour_gen:
                    return
                if self._tour_paused:
                    return
            time.sleep(0.25)

        next_wp: Optional[Dict[str, Any]] = None
        with self._lock:
            if not self._tour_active or self._tour_gen != tour_gen or self._tour_paused:
                return
            if self._wp_index + 1 < len(self._waypoints):
                self._wp_index += 1
                next_wp = dict(self._waypoints[self._wp_index])
                self._target_room_id = str(next_wp.get("room_id") or "")
                self._current_poi_id = str(next_wp.get("poi_id") or "")
                self._detail_message = f"讲解完成，前往第 {self._wp_index + 1}/{len(self._waypoints)} 站：{next_wp.get('label', '')}"
            else:
                total_done = len(self._waypoints) or (self._wp_index + 1)
                self._tour_active = False
                self._nav_active = False
                self._state = "IDLE"
                self._target_pose = None
                self._waypoints.clear()
                self._detail_message = f"全部 {total_done} 站导览已完成"
        if next_wp is not None:
            nyaw = float(next_wp.get("yaw", 0.0))
            self._send_single_nav2_goal(
                float(next_wp["x"]),
                float(next_wp["y"]),
                nyaw,
                str(next_wp.get("label") or f"导览#{self._wp_index + 1}"),
                align_final_yaw=bool(next_wp.get("align_yaw", True)),
            )

    def _run_single_explain(self, poi_id: str, label: str, room_id: str, audience_level: str, seq_gen: int) -> None:
        """Explain a single device/POI on demand without advancing a tour route."""
        with self._lock:
            if self._estop or self._seq_gen != seq_gen:
                return
            self._state = "EXPLAINING"
            if room_id:
                self._current_room_id = room_id
            if poi_id:
                self._current_poi_id = poi_id
            self._detail_message = f"正在讲解：{label}"
            can_g = self._enable_gestures and not self._estop and self._auto_speaking_gestures
            suppressed = self._suppress_next_explain
            self._suppress_next_explain = False

        if can_g:
            self._dispatch_gesture("present")

        try:
            if not suppressed:
                level_hint = {
                    "brief": "用1到2句精炼口语点出核心亮点",
                    "expert": "结合技术原理与关键细节深入讲解（3到4句自然口语）",
                }.get(audience_level, "用2到3句自然亲切的展厅导览员口吻简明介绍")
                if poi_id:
                    room_prefix = f"{room_id}房间的" if room_id else ""
                    prompt = f"请介绍{room_prefix}「{label}」（点位 {poi_id}），{level_hint}，不要调用移动工具。"
                else:
                    prompt = f"我们现在到达了「{label}」（房间 {room_id}），请用自然亲切的导览员口吻，用2到3句话简明介绍这个区域和里面的主要看点，不要调用移动工具。"
                nar_ok = False
                for attempt in range(2):
                    resp_body = _http_json(
                        f"{self.console_url}/api/interact",
                        {"query_text": prompt, "enable_tts": True, "attach_recent_frames": False},
                        timeout_s=28.0,
                    )
                    if isinstance(resp_body, dict) and not resp_body.get("error"):
                        nar_ok = True
                        break
                    self.get_logger().warn(f"Arrival narration attempt {attempt + 1} failed for {label}: {resp_body}")
                    if attempt == 0:
                        time.sleep(1.5)
                if not nar_ok:
                    self.get_logger().warn(f"Arrival narration gave up after 2 attempts for {label}")

            time.sleep(1.2)
            deadline = time.monotonic() + 45.0
            while time.monotonic() < deadline and not self._stop_threads.is_set():
                with self._lock:
                    if self._estop or self._seq_gen != seq_gen:
                        return
                    speaking = self._speaking
                if not speaking:
                    break
                time.sleep(0.3)
        finally:
            with self._lock:
                if self._state == "EXPLAINING" and not self._tour_active and not self._nav_active:
                    self._state = "IDLE"
                    self._detail_message = f"讲解完成：{label}"

    def _run_welcome_greeting(self, seq_gen: int) -> None:
        """Play welcome wave gesture and greeting speech upon reaching welcome_point."""
        with self._lock:
            if self._estop or self._seq_gen != seq_gen:
                return
            self._state = "EXPLAINING"
            self._detail_message = "迎宾就位，正在致欢迎辞"
            can_g = self._enable_gestures and not self._estop
            suppressed = self._suppress_next_explain
            self._suppress_next_explain = False

        if can_g:
            self._dispatch_gesture("wave_welcome")

        if not suppressed:
            prompt = "你现在位于十八层科研展厅迎宾位，请作为宇树G1导览伙伴小宇，用1到2句热情自然的口语向到访嘉宾致欢迎辞，不要调用移动工具。"
            _http_json(
                f"{self.console_url}/api/interact",
                {"query_text": prompt, "enable_tts": True, "attach_recent_frames": False},
                timeout_s=35.0,
            )

        time.sleep(1.2)
        deadline = time.monotonic() + 30.0
        while time.monotonic() < deadline and not self._stop_threads.is_set():
            with self._lock:
                if self._estop or self._seq_gen != seq_gen:
                    return
                speaking = self._speaking
            if not speaking:
                break
            time.sleep(0.3)

        with self._lock:
            if self._state == "EXPLAINING" and not self._tour_active and not self._nav_active:
                self._state = "IDLE"
                self._detail_message = "迎宾完成，随时可以开始导览"

    def _run_action_sequence(self, steps: List[Dict[str, Any]], seq_gen: int) -> None:
        """Execute a multi-step action sequence (from Brain/MCP) serially with clean cancellation."""
        total = len(steps)
        for idx, step in enumerate(steps):
            with self._lock:
                if self._estop or self._seq_gen != seq_gen or self._stop_threads.is_set():
                    return
                self._detail_message = f"正在执行复合动作 ({idx + 1}/{total}): {step.get('name', '')}"

            name = str(step.get("name") or "").strip().lower()
            args = dict(step.get("arguments") or {})

            if name in ("turn_body", "move_relative", "navigate_pose", "navigate_to_room", "return_to_standby"):
                with self._lock:
                    if not self._enable_locomotion:
                        self._detail_message = f"动作序列中止：底盘运动已锁定（步骤 {idx + 1}/{total} {name}）"
                        return
                    cx, cy, cyaw = self._pose["x"], self._pose["y"], self._pose["yaw"]

                ok_nav = False
                if name == "turn_body":
                    deg = max(-360.0, min(360.0, float(args.get("angle_deg", 0.0))))
                    tok = self._motion.claim("MICRO_TURN", f"序列#{idx + 1} 转向")
                    ok_nav = self._run_closed_loop_turn_sync(deg, token=tok, seq_gen=seq_gen)
                    if not ok_nav:
                        return
                    continue
                elif name == "move_relative":
                    lim = 3.0 if self._unbounded_motion else 2.0
                    dx = max(-lim, min(lim, float(args.get("dx_m", 0.0))))
                    dy = max(-1.0, min(1.0, float(args.get("dy_m", 0.0))))
                    if abs(dy) < 0.05 and abs(dx) <= 2.0:
                        tok = self._motion.claim("MICRO_MOVE", f"序列#{idx + 1} 移动")
                        ok_nav = self._run_closed_loop_move_sync(dx, token=tok, seq_gen=seq_gen)
                        if not ok_nav:
                            return
                        continue
                    gx = cx + dx * math.cos(cyaw) - dy * math.sin(cyaw)
                    gy = cy + dx * math.sin(cyaw) + dy * math.cos(cyaw)
                    ok_nav, _ = self._send_single_nav2_goal(gx, gy, cyaw, f"序列#{idx + 1} 移动({dx:+.2f}m,{dy:+.2f}m)")
                elif name == "navigate_pose":
                    gx, gy = float(args.get("x", cx)), float(args.get("y", cy))
                    gyaw, has_explicit_yaw = self._resolve_pose_yaw(args, (cx, cy), (gx, gy))
                    ok_nav, _ = self._send_single_nav2_goal(
                        gx, gy, gyaw, str(args.get("label") or f"序列#{idx + 1}"), align_final_yaw=has_explicit_yaw
                    )
                else:
                    rid = str(args.get("room_id") or ("standby_point" if name == "return_to_standby" else ""))
                    pid = str(args.get("poi_id") or "")
                    target = self._lookup_room_or_poi_pose(rid, pid)
                    if target is not None:
                        ok_nav, _ = self._send_single_nav2_goal(
                            target["x"],
                            target["y"],
                            target["yaw"],
                            target["label"],
                            align_final_yaw=bool(target.get("align_yaw", True)),
                        )

                if not ok_nav:
                    with self._lock:
                        self._detail_message = f"动作序列中止：{name} 导航下发失败"
                    return

                # Wait for this Nav2 goal to complete (up to 90s)
                deadline = time.monotonic() + 90.0
                while time.monotonic() < deadline and not self._stop_threads.is_set():
                    if self._nav_done_event.wait(timeout=0.25):
                        break
                    with self._lock:
                        if self._estop or self._seq_gen != seq_gen:
                            return
                with self._lock:
                    if self._estop or self._seq_gen != seq_gen:
                        return
                    if self._nav_last_status != 4:
                        self._detail_message = f"动作序列中止：{name} 未到达 (status={self._nav_last_status})"
                        return
            elif name == "play_gesture":
                gid = str(args.get("gesture_id") or args.get("name") or "present_right_open")
                ok_g, msg_g = self._dispatch_gesture(gid)
                if ok_g:
                    wait_s = 2.0 if idx + 1 < total else 0.5
                    end_t = time.monotonic() + wait_s
                    while time.monotonic() < end_t and not self._stop_threads.is_set():
                        with self._lock:
                            if self._estop or self._seq_gen != seq_gen:
                                return
                        time.sleep(0.15)
                else:
                    self.get_logger().warn(f"Sequence gesture step skipped: {msg_g}")
            elif name == "set_volume":
                vol = max(0, min(100, int(round(float(args.get("volume", 70))))))
                with self._lock:
                    self._speaker_volume = vol
                if self.mode == "live":
                    _http_json(f"{self.pc2_media_url}/volume", {"volume": vol}, 1.5)
            elif name == "explain_device":
                pid = str(args.get("poi_id") or "")
                lvl = str(args.get("audience_level") or self._audience_level)
                info = self._lookup_room_or_poi_pose("", pid) or {"label": pid or "当前设备", "room_id": self._current_room_id}
                self._run_single_explain(pid, str(info.get("label") or pid), str(info.get("room_id") or ""), lvl, seq_gen)
            elif name == "set_expression":
                self.get_logger().info("Sequence step set_expression skipped (Unitree G1 has no facial screen)")

        with self._lock:
            if self._seq_gen == seq_gen and not self._nav_active and not self._tour_active:
                self._state = "IDLE"
                self._detail_message = f"复合动作序列已完成（共 {total} 步）"

    # -------------------- Scene POI Lookup --------------------

    @staticmethod
    def _resolve_pose_yaw(
        payload: Dict[str, Any],
        cur_xy: Tuple[float, float],
        goal_xy: Tuple[float, float],
    ) -> Tuple[float, bool]:
        """Resolve (target_yaw, align_final_yaw) honoring explicit align_yaw even when yaw == 0.0."""
        raw_yaw = payload.get("yaw", None)
        explicit_flag = payload.get("align_yaw", payload.get("align_final_yaw", None))
        if explicit_flag is not None:
            want_align = bool(explicit_flag)
            if raw_yaw is not None:
                return float(raw_yaw), want_align
            if math.hypot(goal_xy[0] - cur_xy[0], goal_xy[1] - cur_xy[1]) > 0.25:
                return math.atan2(goal_xy[1] - cur_xy[1], goal_xy[0] - cur_xy[0]), want_align
            return 0.0, want_align
        # Backward-compatible default when caller omits align_yaw (map click sends yaw=0.0)
        has_nonzero_yaw = raw_yaw is not None and abs(float(raw_yaw)) > 1e-4
        if has_nonzero_yaw:
            return float(raw_yaw), True
        if math.hypot(goal_xy[0] - cur_xy[0], goal_xy[1] - cur_xy[1]) > 0.25:
            return math.atan2(goal_xy[1] - cur_xy[1], goal_xy[0] - cur_xy[0]), False
        return float(raw_yaw or 0.0), False

    def _lookup_room_or_poi_pose(self, room_id: str, poi_id: str) -> Optional[Dict[str, Any]]:
        scene_path = self.repo_root / "config" / "scenes" / "floor_18f" / "scene.yaml"
        if not scene_path.is_file():
            return None
        try:
            sc = yaml.safe_load(scene_path.read_text(encoding="utf-8")) or {}
            for special_key, fallback_label in (("welcome_point", "迎宾位"), ("standby_point", "大厅待机位")):
                if room_id == special_key or poi_id == special_key:
                    sp = sc.get(special_key)
                    if isinstance(sp, dict) and "x" in sp and "y" in sp:
                        return {
                            "x": float(sp["x"]),
                            "y": float(sp["y"]),
                            "yaw": float(sp.get("yaw", 0.0)),
                            "align_yaw": bool(sp.get("align_yaw", "yaw" in sp)),
                            "label": str(sp.get("name") or fallback_label),
                            "room_id": special_key,
                        }
            devs = sc.get("devices") or {}
            if poi_id:
                if poi_id in devs and isinstance(devs[poi_id].get("pose"), dict):
                    d = devs[poi_id]
                    return {
                        "x": float(d["pose"]["x"]),
                        "y": float(d["pose"]["y"]),
                        "yaw": float(d["pose"].get("yaw", 0.0)),
                        "align_yaw": bool(d.get("align_yaw", "yaw" in d["pose"])),
                        "label": str(d.get("name") or poi_id),
                        "room_id": str(d.get("room_id") or ""),
                    }
                for k, d in devs.items():
                    if str(d.get("name") or "").strip() == poi_id and isinstance(d.get("pose"), dict):
                        return {
                            "x": float(d["pose"]["x"]),
                            "y": float(d["pose"]["y"]),
                            "yaw": float(d["pose"].get("yaw", 0.0)),
                            "align_yaw": bool(d.get("align_yaw", "yaw" in d["pose"])),
                            "label": str(d.get("name") or k),
                            "room_id": str(d.get("room_id") or ""),
                        }
            if room_id:
                for k, d in devs.items():
                    if str(d.get("room_id") or "") == room_id and isinstance(d.get("pose"), dict):
                        return {
                            "x": float(d["pose"]["x"]),
                            "y": float(d["pose"]["y"]),
                            "yaw": float(d["pose"].get("yaw", 0.0)),
                            "align_yaw": bool(d.get("align_yaw", "yaw" in d["pose"])),
                            "label": str(d.get("name") or k),
                            "room_id": room_id,
                        }
                rooms = sc.get("rooms") or {}
                rm = rooms.get(room_id)
                if isinstance(rm, dict):
                    anchor = rm.get("entry_anchor") or rm.get("door_waypoint")
                    if isinstance(anchor, dict) and "x" in anchor and "y" in anchor:
                        ayaw = float(anchor.get("yaw", 0.0))
                        return {
                            "x": float(anchor["x"]),
                            "y": float(anchor["y"]),
                            "yaw": ayaw,
                            "align_yaw": bool(anchor.get("align_yaw", abs(ayaw) > 1e-4)),
                            "label": str(rm.get("name") or room_id),
                            "room_id": room_id,
                        }
        except Exception:
            return None
        return None

    # -------------------- Direct Closed-Loop Micro-Motion (Accurate Turn & Short Move) --------------------

    def _run_closed_loop_turn_sync(
        self,
        angle_deg: float,
        *,
        token: MotionToken,
        seq_gen: Optional[int] = None,
        stop_tol_rad: float = 0.07,
        release_on_done: bool = True,
    ) -> bool:
        """Execute accurate in-place rotation (-360..+360 deg) closed-loop on AS2 yaw under exclusive MotionToken."""
        target_rad = math.radians(float(angle_deg))
        if abs(target_rad) < max(0.05, float(stop_tol_rad)):
            if release_on_done:
                self._motion.release(token)
            return True
        with self._lock:
            if (
                not self._motion.is_active(token)
                or self._estop
                or not self._enable_locomotion
                or not self._is_localization_valid_locked(time.monotonic())
            ):
                if release_on_done:
                    self._motion.release(token)
                return False
            self._micro_motion_active = True
            self._state = "NAVIGATING"
            self._detail_message = f"正在精确原地转向 ({angle_deg:+.0f}°)"
            prev_yaw = float(self._pose["yaw"])
        turned = 0.0
        timeout_s = max(6.0, abs(target_rad) / 0.22 + 5.0)
        t0 = time.monotonic()
        ok = False
        try:
            while (time.monotonic() - t0) < timeout_s and not self._stop_threads.is_set():
                if not self._motion.is_active(token):
                    break
                with self._lock:
                    if self._estop or not self._enable_locomotion:
                        break
                    if seq_gen is not None and self._seq_gen != seq_gen:
                        break
                    if bool(self._bridge_status.get("rc_override", False)):
                        break
                    if not self._is_localization_valid_locked(time.monotonic()):
                        break
                    cur_yaw = float(self._pose["yaw"])
                dyaw = math.remainder(cur_yaw - prev_yaw, math.tau)
                prev_yaw = cur_yaw
                turned += dyaw
                rem = target_rad - turned
                if abs(rem) <= float(stop_tol_rad):
                    ok = True
                    break
                # Proportional speed with biped deadband floor (0.22..0.42 rad/s) for clean settle without coast overshoot
                wz = max(-0.42, min(0.42, 1.15 * rem))
                if abs(wz) < 0.22:
                    wz = math.copysign(0.22, rem)
                if not self._motion.is_active(token):
                    break
                tw = Twist()
                tw.angular.z = float(wz)
                self._cmd_vel_pub.publish(tw)
                time.sleep(0.05)
        finally:
            # Only the active owner may stop the chassis or touch shared IDLE state (prevents retarget races!)
            owned = self._motion.release(token) if release_on_done else self._motion.is_active(token)
            if owned:
                self._publish_zero_vel()
                with self._lock:
                    self._micro_motion_active = False
                    if release_on_done and not self._nav_active and not self._estop and self._state == "NAVIGATING":
                        self._state = "IDLE"
                        self._detail_message = (
                            f"已完成转向 ({math.degrees(turned):+.0f}°/{angle_deg:+.0f}°)"
                            if ok
                            else f"转向提前结束 ({math.degrees(turned):+.0f}°/{angle_deg:+.0f}°)"
                        )
        return ok

    def _run_closed_loop_move_sync(
        self,
        dx_m: float,
        *,
        token: MotionToken,
        seq_gen: Optional[int] = None,
    ) -> bool:
        """Execute accurate straight forward/backward motion closed-loop on AS2 pose (+/-5 cm) with hard-brake sync."""
        if abs(dx_m) < 0.04:
            self._motion.release(token)
            return True
        with self._lock:
            if (
                not self._motion.is_active(token)
                or self._estop
                or not self._enable_locomotion
                or not self._is_localization_valid_locked(time.monotonic())
            ):
                self._motion.release(token)
                return False
            self._micro_motion_active = True
            self._state = "NAVIGATING"
            self._detail_message = f"正在精确{'前进' if dx_m >= 0 else '后退'} ({abs(dx_m):.2f}m)"
            x0, y0, yaw0 = float(self._pose["x"]), float(self._pose["y"]), float(self._pose["yaw"])
        c0, s0 = math.cos(yaw0), math.sin(yaw0)
        timeout_s = max(6.0, abs(dx_m) / 0.14 + 6.0)
        t0 = time.monotonic()
        ok = False
        blocked_reason = ""
        brake_streak = 0
        prog = 0.0
        try:
            while (time.monotonic() - t0) < timeout_s and not self._stop_threads.is_set():
                if not self._motion.is_active(token):
                    break
                with self._lock:
                    if self._estop or not self._enable_locomotion:
                        break
                    if seq_gen is not None and self._seq_gen != seq_gen:
                        break
                    if bool(self._bridge_status.get("rc_override", False)):
                        break
                    if not self._is_localization_valid_locked(time.monotonic()):
                        break
                    cx, cy, cyaw = float(self._pose["x"]), float(self._pose["y"]), float(self._pose["yaw"])
                    front_m = self._bridge_status.get("front_obstacle_m")
                    rear_m = self._bridge_status.get("rear_obstacle_m")
                    bridge_reason = str(self._bridge_status.get("reason") or "")
                # Synchronized with cmd_vel_bridge hard-brake shield (forward 0.72m, backward 0.60m)
                fwd_blocked = dx_m > 0.0 and (
                    bridge_reason == "hard_brake_forward"
                    or (front_m is not None and float(front_m) < 0.72)
                )
                bwd_blocked = dx_m < 0.0 and (
                    bridge_reason == "hard_brake_backward"
                    or (rear_m is not None and float(rear_m) < 0.60)
                )
                if fwd_blocked or bwd_blocked:
                    brake_streak += 1
                    if brake_streak >= 10:  # ~0.5s continuous safety hard-brake -> exit cleanly
                        if fwd_blocked:
                            dist_txt = f" ({float(front_m):.2f}m)" if front_m is not None else ""
                            blocked_reason = f"前方障碍触发安全硬刹{dist_txt}，已安全停步"
                        else:
                            dist_txt = f" ({float(rear_m):.2f}m)" if rear_m is not None else ""
                            blocked_reason = f"后方障碍触发安全硬刹{dist_txt}，已安全停步"
                        break
                else:
                    brake_streak = 0
                prog = (cx - x0) * c0 + (cy - y0) * s0
                rem = dx_m - prog
                if abs(rem) <= 0.05 or (dx_m > 0 and rem <= 0.05) or (dx_m < 0 and rem >= -0.05):
                    ok = True
                    break
                if rem > 0:
                    vx = max(0.15, min(0.28, 0.85 * rem))
                else:
                    vx = min(-0.12, max(-0.14, 0.85 * rem))
                # Active heading hold prevents walking drift
                yaw_err = math.remainder(yaw0 - cyaw, math.tau)
                wz = max(-0.25, min(0.25, 0.95 * yaw_err)) if abs(yaw_err) > 0.04 else 0.0
                if not self._motion.is_active(token):
                    break
                tw = Twist()
                tw.linear.x = float(vx)
                tw.angular.z = float(wz)
                self._cmd_vel_pub.publish(tw)
                time.sleep(0.05)
        finally:
            if self._motion.release(token):
                self._publish_zero_vel()
                with self._lock:
                    self._micro_motion_active = False
                    if not self._nav_active and not self._estop and self._state == "NAVIGATING":
                        self._state = "IDLE"
                        if blocked_reason:
                            self._detail_message = blocked_reason
                        elif ok:
                            self._detail_message = f"已完成移动 ({prog:+.2f}m / 目标 {dx_m:+.2f}m)"
                        else:
                            self._detail_message = f"移动提前结束 ({prog:+.2f}m / 目标 {dx_m:+.2f}m)"
        return ok

    # -------------------- Nav2 Action Dispatch --------------------

    def _publish_zero_vel(self) -> None:
        self._cmd_vel_pub.publish(Twist())

    def _cancel_active_nav(self, reason: str = "cancelled") -> None:
        self._motion.cancel_current(reason)
        with self._lock:
            gh = self._active_goal_handle
            self._active_goal_handle = None
            self._teleop_twist = None
            self._teleop_token = None
            self._nav_goal_gen += 1
            self._nav_active = False
            self._nav_align_yaw = None
            self._micro_motion_active = False
            self._micro_motion_gen += 1
            self._wp_stop_flag = True
            self._tour_active = False
            self._tour_paused = False
            self._tour_gen += 1
            self._seq_gen += 1
            self._welcome_on_arrival = False
            self._explain_on_arrival = None
            self._nav_last_status = 5
            self._nav_done_event.set()
            self._waypoints.clear()
            self._target_pose = None
            self._distance_remaining_m = 0.0
            if self._state in ("NAVIGATING", "RETURNING", "EXPLAINING"):
                self._state = "IDLE"
            self._detail_message = f"导航已停止 ({reason})"
        if gh is not None:
            try:
                gh.cancel_goal_async()
            except Exception:
                pass
        self._publish_zero_vel()

    def _abort_nav_motion(self, token: MotionToken, *, status: int, label: str, detail: str) -> None:
        """Unified failure/cancel cleanup for any navigation stage (Stage-0, dispatch, or Nav2 result)."""
        if not self._motion.release(token):
            return
        self._publish_zero_vel()
        with self._lock:
            self._active_goal_handle = None
            self._nav_align_yaw = None
            self._nav_last_status = int(status)
            self._nav_done_event.set()
            self._nav_active = False
            self._micro_motion_active = False
            self._tour_active = False
            self._welcome_on_arrival = False
            self._explain_on_arrival = None
            self._waypoints.clear()
            self._target_pose = None
            self._distance_remaining_m = 0.0
            if not self._estop and self._state != "PAUSED":
                self._state = "IDLE"
                self._detail_message = detail

    def _send_single_nav2_goal(
        self,
        x: float,
        y: float,
        yaw: float,
        label: str = "",
        *,
        align_final_yaw: bool = False,
    ) -> Tuple[bool, str]:
        with self._lock:
            estop = self._estop
            loco_ok = self._enable_locomotion
            loc_ok = self._is_localization_valid_locked(time.monotonic())
        if estop:
            return False, "急停激活中，禁止下发导航目标，请先解除急停"
        if not loco_ok:
            return False, "底盘运动已锁定，请先在控制台解锁底盘后再出发"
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

        token = self._motion.claim("NAV_PREALIGN", label or f"({x:.2f}, {y:.2f})")
        with self._lock:
            prev_gh = self._active_goal_handle
            self._active_goal_handle = None
            self._active_nav_token = token
            self._active_nav_goal = goal
            self._active_nav_label = label or f"({x:.2f}, {y:.2f})"
            self._nav_follow_start_mono = 0.0
            self._last_plan_len_m = 0.0
            self._yield_bypassed_for_goal = False
            self._teleop_twist = None
            self._teleop_token = None
            self._nav_goal_gen = token.motion_id
            self._nav_align_yaw = float(yaw) if align_final_yaw else None
            self._target_pose = {"x": round(x, 4), "y": round(y, 4), "yaw": round(yaw, 4)}
            self._nav_active = True
            self._nav_last_status = 0
            self._nav_done_event.clear()
            self._state = "NAVIGATING"
            self._detail_message = f"正在导航至 {label or f'({x:.2f}, {y:.2f})'}"

        if prev_gh is not None:
            try:
                prev_gh.cancel_goal_async()
            except Exception:
                pass

        threading.Thread(
            target=self._dispatch_nav2_goal_with_prealign,
            args=(goal, label, token),
            daemon=True,
        ).start()
        return True, f"已向 Nav2 下发目标 {label or f'({x:.2f}, {y:.2f})'}"

    def _query_initial_path_yaw(self, goal_pose: PoseStamped) -> Optional[float]:
        """Ask Nav2 planner for the obstacle-free initial path tangent (~0.9m ahead) in <20ms."""
        if not self._plan_client.wait_for_server(timeout_sec=0.4):
            return None
        with self._lock:
            sx, sy, syaw = float(self._pose["x"]), float(self._pose["y"]), float(self._pose["yaw"])
        req = ComputePathToPose.Goal()
        req.use_start = True
        req.planner_id = "GridBased"
        req.start = PoseStamped()
        req.start.header.frame_id = "map"
        req.start.header.stamp = self.get_clock().now().to_msg()
        req.start.pose.position.x = sx
        req.start.pose.position.y = sy
        req.start.pose.orientation.z = math.sin(0.5 * syaw)
        req.start.pose.orientation.w = math.cos(0.5 * syaw)
        req.goal = goal_pose
        ev = threading.Event()
        holder: Dict[str, Any] = {"poses": None}

        def _on_res(rfut: Any) -> None:
            try:
                res = rfut.result()
                if res is not None and res.result is not None:
                    holder["poses"] = list(res.result.path.poses)
            except Exception:
                pass
            ev.set()

        def _on_gh(sfut: Any) -> None:
            try:
                gh = sfut.result()
                if gh is not None and gh.accepted:
                    gh.get_result_async().add_done_callback(_on_res)
                    return
            except Exception:
                pass
            ev.set()

        try:
            self._plan_client.send_goal_async(req).add_done_callback(_on_gh)
            ev.wait(timeout=1.0)
        except Exception:
            return None

        poses = holder.get("poses") or []
        if len(poses) < 2:
            return None
        target_pt = poses[-1].pose.position
        for ps in poses:
            p = ps.pose.position
            # Match RPP startup carrot distance (min_lookahead_dist ~0.56m) so handoff has zero sign reversal
            if math.hypot(p.x - sx, p.y - sy) >= 0.60:
                target_pt = p
                break
        if math.hypot(target_pt.x - sx, target_pt.y - sy) < 0.25:
            return None
        return math.atan2(target_pt.y - sy, target_pt.x - sx)

    def _dispatch_nav2_goal_with_prealign(self, goal: NavigateToPose.Goal, label: str, token: MotionToken) -> None:
        """Stage-0 obstacle-aware startup pre-alignment (>55 deg) under exclusive MotionToken."""
        try:
            path_yaw = self._query_initial_path_yaw(goal.pose)
            if not self._motion.is_active(token):
                return
            if path_yaw is not None:
                with self._lock:
                    cur_yaw = float(self._pose["yaw"])
                delta_deg = math.degrees(math.remainder(path_yaw - cur_yaw, math.tau))
                if abs(delta_deg) >= 55.0:
                    self.get_logger().info(
                        f"Stage-0 startup pre-align toward path tangent ({delta_deg:+.1f}deg) before Nav2 walk"
                    )
                    ok_turn = self._run_closed_loop_turn_sync(
                        delta_deg,
                        token=token,
                        stop_tol_rad=0.14,  # ~8 deg: lands cleanly on RPP tangent without coasting past
                        release_on_done=False,
                    )
                    if not ok_turn:
                        self._abort_nav_motion(
                            token,
                            status=5,
                            label=label,
                            detail=f"起步转向中止，已停止前往 {label or '目标'}",
                        )
                        return
            if not self._motion.transition(token, "NAV_FOLLOW"):
                return
            with self._lock:
                self._nav_follow_start_mono = time.monotonic()
                self._state = "NAVIGATING"
                self._detail_message = (
                    f"正在导航至 {label or f'({goal.pose.pose.position.x:.2f}, {goal.pose.pose.position.y:.2f})'}"
                )
            send_future = self._nav_client.send_goal_async(goal, feedback_callback=self._on_nav2_feedback)
            send_future.add_done_callback(lambda fut, t=token: self._on_nav2_goal_response(fut, label, t))
        except Exception as exc:
            self.get_logger().error(f"Nav2 goal dispatch error: {exc}")
            self._abort_nav_motion(token, status=6, label=label, detail=f"Nav2 下发失败: {exc}")

    def _on_nav2_feedback(self, feedback_msg: Any) -> None:
        try:
            dist = float(feedback_msg.feedback.distance_remaining)
            if math.isfinite(dist):
                with self._lock:
                    self._distance_remaining_m = round(dist, 3)
        except Exception:
            pass

    def _on_nav2_goal_response(self, future: Any, label: str, token: MotionToken) -> None:
        try:
            gh = future.result()
        except Exception as exc:
            self._abort_nav_motion(token, status=6, label=label, detail=f"Nav2 下发失败: {exc}")
            return

        if gh is None or not gh.accepted:
            self._abort_nav_motion(token, status=6, label=label, detail=f"Nav2 拒绝目标 {label}")
            return

        if not self._motion.is_active(token):
            try:
                gh.cancel_goal_async()
            except Exception:
                pass
            return
        with self._lock:
            self._active_goal_handle = gh
        res_future = gh.get_result_async()
        res_future.add_done_callback(lambda rf, t=token: self._on_nav2_result(rf, label, t))

    def _finalize_arrival_with_yaw_align(
        self,
        *,
        token: MotionToken,
        target_yaw: float,
        label: str,
        welcome_gen: Optional[int],
        explain_poi: Optional[Tuple[Dict[str, str], int, str]],
        narrate_stop: Optional[Tuple[Dict[str, Any], int]],
    ) -> None:
        with self._lock:
            cur_yaw = float(self._pose["yaw"])
        err_deg = math.degrees(math.remainder(target_yaw - cur_yaw, math.tau))
        ok_turn = True
        if abs(err_deg) > 12.0:
            ok_turn = self._run_closed_loop_turn_sync(err_deg, token=token, release_on_done=False)
        if not self._motion.release(token):
            return
        with self._lock:
            if self._estop:
                return
            self._nav_active = False
            self._micro_motion_active = False
            self._nav_last_status = 4
            self._nav_done_event.set()
            if welcome_gen is None and explain_poi is None and narrate_stop is None:
                self._state = "IDLE"
                self._target_pose = None
                self._waypoints.clear()
                suffix = "（朝向已对齐）" if ok_turn else "（朝向微调提前结束）"
                self._detail_message = f"已到达目标 {label}{suffix}"
        if welcome_gen is not None:
            self._run_welcome_greeting(welcome_gen)
        elif explain_poi is not None:
            ep, sgen, lvl = explain_poi
            self._run_single_explain(ep["poi_id"], ep["label"], ep["room_id"], lvl, sgen)
        elif narrate_stop is not None:
            self._run_tour_stop_narration(narrate_stop[0], narrate_stop[1])

    def _on_nav2_result(self, future: Any, label: str, token: MotionToken) -> None:
        try:
            res = future.result()
            status = int(getattr(res, "status", 0))
        except Exception:
            status = 0

        if not self._motion.is_active(token) or self._motion.current_kind() != "NAV_FOLLOW":
            return

        if status != 4:
            code_name = {5: "已取消", 6: "规划/执行中止"}.get(status, f"结束(code={status})")
            self._abort_nav_motion(token, status=status, label=label, detail=f"导航{code_name}: {label}")
            return

        next_wp: Optional[Dict[str, Any]] = None
        narrate_stop: Optional[Tuple[Dict[str, Any], int]] = None
        welcome_gen: Optional[int] = None
        explain_poi: Optional[Tuple[Dict[str, str], int, str]] = None
        deferred_align_yaw: Optional[float] = None
        with self._lock:
            self._active_goal_handle = None
            align_yaw = self._nav_align_yaw
            self._nav_align_yaw = None
            self._distance_remaining_m = 0.0
            if self._welcome_on_arrival:
                self._welcome_on_arrival = False
                self._explain_on_arrival = None
                self._target_pose = None
                welcome_gen = self._seq_gen
            elif self._explain_on_arrival is not None:
                ep = dict(self._explain_on_arrival)
                self._explain_on_arrival = None
                self._target_pose = None
                explain_poi = (ep, self._seq_gen, self._audience_level)
            elif self._tour_active and not self._wp_stop_flag and self._wp_index < len(self._waypoints):
                cur_stop = dict(self._waypoints[self._wp_index])
                narrate_stop = (cur_stop, self._tour_gen)
            elif not self._wp_stop_flag and self._wp_index + 1 < len(self._waypoints):
                self._wp_index += 1
                next_wp = dict(self._waypoints[self._wp_index])
                self._detail_message = f"已到达 {label}，前往第 {self._wp_index + 1}/{len(self._waypoints)} 点"

            cur_yaw = float(self._pose["yaw"])
            need_yaw_align = (
                next_wp is None
                and align_yaw is not None
                and abs(math.remainder(align_yaw - cur_yaw, math.tau)) > math.radians(12.0)
            )
            if need_yaw_align and align_yaw is not None and self._motion.transition(token, "NAV_FINAL_ALIGN"):
                deferred_align_yaw = float(align_yaw)
                self._state = "NAVIGATING"
                self._detail_message = f"已到达 {label}，正在原地对齐朝向"
            else:
                self._nav_last_status = status
                self._nav_done_event.set()
                if next_wp is None:
                    self._motion.release(token)
                    self._nav_active = False
                    if welcome_gen is None and explain_poi is None and narrate_stop is None:
                        self._state = "IDLE"
                        self._target_pose = None
                        self._waypoints.clear()
                        self._detail_message = f"已到达目标 {label}"

        if deferred_align_yaw is not None:
            threading.Thread(
                target=self._finalize_arrival_with_yaw_align,
                kwargs={
                    "token": token,
                    "target_yaw": deferred_align_yaw,
                    "label": label,
                    "welcome_gen": welcome_gen,
                    "explain_poi": explain_poi,
                    "narrate_stop": narrate_stop,
                },
                daemon=True,
            ).start()
        elif welcome_gen is not None:
            threading.Thread(
                target=self._run_welcome_greeting,
                args=(welcome_gen,),
                daemon=True,
            ).start()
        elif explain_poi is not None:
            ep, sgen, lvl = explain_poi
            threading.Thread(
                target=self._run_single_explain,
                args=(ep["poi_id"], ep["label"], ep["room_id"], lvl, sgen),
                daemon=True,
            ).start()
        elif narrate_stop is not None:
            threading.Thread(
                target=self._run_tour_stop_narration,
                args=(narrate_stop[0], narrate_stop[1]),
                daemon=True,
            ).start()
        elif next_wp is not None:
            is_last_wp = (self._wp_index + 1 >= len(self._waypoints))
            self._send_single_nav2_goal(
                float(next_wp["x"]),
                float(next_wp["y"]),
                float(next_wp.get("yaw", 0.0)),
                str(next_wp.get("label") or f"WP#{self._wp_index + 1}"),
                align_final_yaw=bool(is_last_wp and next_wp.get("explicit_yaw", False)),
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
                self._enable_gestures = False
                self._teleop_twist = None
            self._cancel_active_nav("estop")
            with self._lock:
                self._state = "ESTOP"
                self._detail_message = "急停已激活（运动与手势已锁定，请点击「解除急停」恢复）"
            if self.mode == "live":
                threading.Thread(target=_http_json, args=(f"{self.pc2_media_url}/stop", {}, 1.5), daemon=True).start()
            msg = "已触发急停并锁定运动"
        elif cmd == "clear_estop":
            with self._lock:
                self._estop = False
                if self._state == "ESTOP":
                    self._state = "IDLE"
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
        elif cmd == "set_unbounded_motion":
            with self._lock:
                self._unbounded_motion = override in ("1", "true", "on", "yes")
            msg = f"unbounded_motion={self._unbounded_motion}"
        elif cmd == "set_auto_speaking_gestures":
            with self._lock:
                self._auto_speaking_gestures = override in ("1", "true", "on", "yes")
            msg = f"auto_speaking_gestures={self._auto_speaking_gestures}"
        elif cmd == "set_tts_engine_mode":
            with self._lock:
                self._tts_engine_mode = override or poi_id or "cosyvoice_stream"
            msg = f"tts_engine_mode={self._tts_engine_mode}"
        elif cmd in ("cancel_nav", "stop_motion", "pause"):
            if cmd == "pause":
                # Atomically preempt Stage-0 / Nav2 / Stage-2 / micro-motion while keeping tour route resumable
                self._motion.cancel_current("pause")
                with self._lock:
                    gh = self._active_goal_handle
                    self._active_goal_handle = None
                    self._teleop_twist = None
                    self._teleop_token = None
                    self._nav_active = False
                    self._micro_motion_active = False
                    self._nav_align_yaw = None
                    self._tour_paused = True
                    self._state = "PAUSED"
                    self._detail_message = "导览已暂停"
                if gh is not None:
                    try:
                        gh.cancel_goal_async()
                    except Exception:
                        pass
                self._publish_zero_vel()
            else:
                self._cancel_active_nav(cmd)
            msg = f"已执行 {cmd}"
        elif cmd == "resume":
            resume_wp: Optional[Dict[str, Any]] = None
            with self._lock:
                self._tour_paused = False
                if self._state == "PAUSED":
                    self._state = "IDLE"
                if self._tour_active and self._wp_index < len(self._waypoints):
                    resume_wp = dict(self._waypoints[self._wp_index])
            if resume_wp is not None:
                ryaw = float(resume_wp.get("yaw", 0.0))
                self._send_single_nav2_goal(
                    float(resume_wp["x"]),
                    float(resume_wp["y"]),
                    ryaw,
                    str(resume_wp.get("label") or f"导览#{self._wp_index + 1}"),
                    align_final_yaw=bool(resume_wp.get("align_yaw", True)),
                )
            msg = "已恢复"
        elif cmd == "stop_speaking":
            while not self._tts_q.empty():
                try:
                    self._tts_q.get_nowait()
                except queue.Empty:
                    break
            with self._lock:
                self._speaking = False
                self._speech_gesture_active = False
            if self.mode == "live":
                threading.Thread(target=_http_json, args=(f"{self.pc2_media_url}/stop", {}, 1.5), daemon=True).start()
            msg = "已停止播报"
        elif cmd == "suppress_speak":
            with self._lock:
                self._suppress_next_explain = True
            msg = "已抑制自动讲解播报"
        elif cmd == "teleop_stop":
            with self._lock:
                tok = self._teleop_token
                self._teleop_twist = None
                self._teleop_token = None
            if tok is not None:
                self._motion.release(tok)
            self._publish_zero_vel()
            msg = "遥控已停止"
        elif cmd == "teleop_vel":
            try:
                p = json.loads(poi_id or "{}")
                vx = float(p.get("vx", 0.0))
                vy = float(p.get("vy", 0.0))
                wz = float(p.get("wz", 0.0))
                dur = max(0.1, min(2.0, float(p.get("timeout_s", 0.45))))
                if self._motion.is_nav_active() or self._motion.is_micro_active():
                    self._cancel_active_nav("teleop_override")
                with self._lock:
                    if self._teleop_token is None or not self._motion.is_active(self._teleop_token):
                        self._teleop_token = self._motion.claim("TELEOP", "teleop")
                    self._teleop_twist = (vx, vy, wz)
                    self._teleop_until_mono = time.monotonic() + dur
                msg = f"teleop ({vx:.2f}, {vy:.2f}, {wz:.2f})"
            except Exception as exc:
                ok, msg, reason = False, f"无效 teleop 参数: {exc}", "invalid_args"
        elif cmd == "navigate_pose":
            try:
                p = json.loads(poi_id or "{}")
                gx, gy = float(p["x"]), float(p["y"])
                label = str(p.get("label") or "")
                with self._lock:
                    px, py = self._pose["x"], self._pose["y"]
                    self._waypoints.clear()
                    self._wp_stop_flag = True
                gyaw, has_explicit_yaw = self._resolve_pose_yaw(p, (px, py), (gx, gy))
                ok, msg = self._send_single_nav2_goal(gx, gy, gyaw, label, align_final_yaw=has_explicit_yaw)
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
                        norm_wps: List[Dict[str, Any]] = []
                        with self._lock:
                            px, py = self._pose["x"], self._pose["y"]
                        for w in wps:
                            item = dict(w)
                            wx, wy = float(item["x"]), float(item["y"])
                            wyaw, has_explicit_yaw = self._resolve_pose_yaw(item, (px, py), (wx, wy))
                            item["explicit_yaw"] = has_explicit_yaw
                            item["yaw"] = wyaw
                            norm_wps.append(item)
                            px, py = wx, wy
                        with self._lock:
                            self._tour_active = False
                            self._waypoints = norm_wps
                            self._wp_index = 0
                            self._wp_stop_flag = False
                        first = norm_wps[0]
                        ok, msg = self._send_single_nav2_goal(
                            float(first["x"]),
                            float(first["y"]),
                            float(first["yaw"]),
                            str(first.get("label") or f"WP#1/{len(norm_wps)}"),
                            align_final_yaw=bool(len(norm_wps) == 1 and first.get("explicit_yaw", False)),
                        )
            except Exception as exc:
                ok, msg, reason = False, f"无效 waypoint_mission 参数: {exc}", "invalid_args"
        elif cmd in ("navigate_to_room", "jump_room", "return_standby"):
            lookup_room = "standby_point" if cmd == "return_standby" else room_id
            target = self._lookup_room_or_poi_pose(lookup_room, poi_id)
            if target is None and cmd == "return_standby":
                target = self._lookup_room_or_poi_pose("1801", "")
            if target is None:
                ok, msg, reason = False, f"未找到房间/点位坐标 ({room_id}/{poi_id})", "poi_not_found"
            else:
                eff_room = room_id or str(target.get("room_id") or "1801")
                should_explain = (
                    cmd != "return_standby"
                    and (bool(poi_id) or (bool(eff_room) and eff_room.lower() not in ("wc", "standby_point", "welcome_point")))
                )
                with self._lock:
                    self._seq_gen += 1
                    self._welcome_on_arrival = False
                    self._explain_on_arrival = (
                        {"poi_id": poi_id, "label": str(target["label"]), "room_id": eff_room}
                        if should_explain
                        else None
                    )
                    self._target_room_id = eff_room
                    self._current_poi_id = poi_id
                ok, msg = self._send_single_nav2_goal(
                    target["x"],
                    target["y"],
                    target["yaw"],
                    target["label"],
                    align_final_yaw=bool(target.get("align_yaw", True)),
                )
                if not ok:
                    with self._lock:
                        self._explain_on_arrival = None
        elif cmd == "start_welcome":
            target = self._lookup_room_or_poi_pose("welcome_point", "") or self._lookup_room_or_poi_pose("standby_point", "")
            with self._lock:
                self._seq_gen += 1
                sgen = self._seq_gen
                self._tour_active = False
                self._waypoints.clear()
                self._wp_stop_flag = True
                cx, cy = self._pose["x"], self._pose["y"]
                loco_on = self._enable_locomotion
            if target is not None and loco_on and math.hypot(target["x"] - cx, target["y"] - cy) > 0.45:
                with self._lock:
                    self._welcome_on_arrival = True
                    self._target_room_id = "welcome_point"
                ok, msg = self._send_single_nav2_goal(
                    target["x"],
                    target["y"],
                    target["yaw"],
                    target["label"],
                    align_final_yaw=bool(target.get("align_yaw", True)),
                )
                if not ok:
                    with self._lock:
                        self._welcome_on_arrival = False
            else:
                threading.Thread(target=self._run_welcome_greeting, args=(sgen,), daemon=True).start()
                msg = "已在当前位置启动迎宾播报与挥手"
        elif cmd in ("explain_device", "explain_poi"):
            target_info = self._lookup_room_or_poi_pose(room_id, poi_id)
            label = str((target_info or {}).get("label") or poi_id or room_id or "当前展品")
            eff_room = str((target_info or {}).get("room_id") or room_id or self._current_room_id)
            eff_level = str(request.audience_level or self._audience_level or "standard")
            with self._lock:
                self._seq_gen += 1
                sgen = self._seq_gen
            threading.Thread(
                target=self._run_single_explain,
                args=(poi_id, label, eff_room, eff_level, sgen),
                daemon=True,
            ).start()
            msg = f"已开始讲解：{label}"
        elif cmd == "execute_sequence":
            try:
                steps = json.loads(poi_id or "[]")
                if not isinstance(steps, list) or not steps:
                    raise ValueError("steps must be a non-empty JSON array")
                with self._lock:
                    self._tour_active = False
                    self._welcome_on_arrival = False
                    self._waypoints.clear()
                    self._wp_stop_flag = True
                    self._seq_gen += 1
                    sgen = self._seq_gen
                threading.Thread(
                    target=self._run_action_sequence,
                    args=(steps, sgen),
                    daemon=True,
                ).start()
                msg = f"已受理复合动作序列（共 {len(steps)} 步）"
            except Exception as exc:
                ok, msg, reason = False, f"无效 execute_sequence 参数: {exc}", "invalid_args"
        elif cmd == "move_relative":
            try:
                p = json.loads(poi_id or "{}")
                lim = 3.0 if self._unbounded_motion else 2.0
                dx = max(-lim, min(lim, float(p.get("dx_m", 0.0))))
                dy = max(-1.0, min(1.0, float(p.get("dy_m", 0.0))))
                with self._lock:
                    if self._estop:
                        ok, msg, reason = False, "急停激活中，禁止移动", "estop_active"
                    elif not self._enable_locomotion:
                        ok, msg, reason = False, "底盘运动已锁定，请先解锁底盘", "locomotion_locked"
                    elif not self._is_localization_valid_locked(time.monotonic()):
                        ok, msg, reason = False, "定位未就绪，请等待定位收敛变绿", "unlocalized"
                    else:
                        cx, cy, cyaw = self._pose["x"], self._pose["y"], self._pose["yaw"]
                        self._waypoints.clear()
                        self._wp_stop_flag = True
                        self._explain_on_arrival = None
                        self._welcome_on_arrival = False
                        self._micro_motion_gen += 1
                        mgen = self._micro_motion_gen
                if ok:
                    if abs(dy) < 0.05 and abs(dx) <= 2.0:
                        self._cancel_active_nav("micro_move")
                        tok = self._motion.claim("MICRO_MOVE", f"移动({dx:+.2f}m)")
                        threading.Thread(
                            target=self._run_closed_loop_move_sync,
                            args=(dx,),
                            kwargs={"token": tok},
                            daemon=True,
                        ).start()
                        msg = f"已启动精确闭环移动 ({dx:+.2f}m)"
                    else:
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
                deg = max(-360.0, min(360.0, float(p.get("angle_deg", 0.0))))
                with self._lock:
                    if self._estop:
                        ok, msg, reason = False, "急停激活中，禁止转向", "estop_active"
                    elif not self._enable_locomotion:
                        ok, msg, reason = False, "底盘运动已锁定，请先解锁底盘", "locomotion_locked"
                    elif not self._is_localization_valid_locked(time.monotonic()):
                        ok, msg, reason = False, "定位未就绪，请等待定位收敛变绿", "unlocalized"
                if ok:
                    self._cancel_active_nav("micro_turn")
                    tok = self._motion.claim("MICRO_TURN", f"转向({deg:+.0f}°)")
                    threading.Thread(
                        target=self._run_closed_loop_turn_sync,
                        args=(deg,),
                        kwargs={"token": tok},
                        daemon=True,
                    ).start()
                    msg = f"已启动精确闭环原地转向 ({deg:+.0f}°)"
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
                                "align_yaw": bool(d.get("align_yaw", "yaw" in d["pose"])),
                                "label": str(d.get("name") or pid),
                            })
                except Exception:
                    stops = []
            if not stops:
                ok, msg, reason = False, "场景配置中无可用导览点位", "no_tour_stops"
            elif cmd == "start_tour":
                with self._lock:
                    self._tour_active = True
                    self._tour_paused = False
                    self._tour_gen += 1
                    self._waypoints = list(stops)
                    self._wp_index = 0
                    self._wp_stop_flag = False
                    self._target_room_id = stops[0]["room_id"]
                    self._current_poi_id = stops[0]["poi_id"]
                st0 = stops[0]
                ok, msg = self._send_single_nav2_goal(
                    st0["x"],
                    st0["y"],
                    st0["yaw"],
                    f"导览#1 {st0['label']}",
                    align_final_yaw=bool(st0.get("align_yaw", True)),
                )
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
                    self._tour_active = True
                    self._tour_paused = False
                    self._tour_gen += 1
                    self._waypoints = list(stops)
                    self._wp_index = idx
                    self._wp_stop_flag = False
                    self._current_poi_id = st_next["poi_id"]
                    self._target_room_id = st_next["room_id"]
                ok, msg = self._send_single_nav2_goal(
                    st_next["x"],
                    st_next["y"],
                    st_next["yaw"],
                    f"下一站 {st_next['label']}",
                    align_final_yaw=bool(st_next.get("align_yaw", True)),
                )
        elif cmd == "play_gesture":
            gid = poi_id or room_id or "wave_welcome"
            ok, msg = self._dispatch_gesture(gid)
            if not ok:
                reason = "gesture_blocked"
        elif cmd == "stop_gesture":
            with self._lock:
                if self._release_timer is not None:
                    self._release_timer.cancel()
                    self._release_timer = None
            ok, msg = self._dispatch_gesture("release_arm", auto_release_s=0.0)
            if not ok:
                reason = "gesture_blocked"
            else:
                msg = "已中止当前手势并复位手臂"
        elif cmd == "set_audience_level":
            with self._lock:
                self._audience_level = str(request.audience_level or "standard")
            msg = f"audience_level={self._audience_level}"
        elif cmd == "set_interrupt_mode":
            with self._lock:
                self._interrupt_mode = str(request.interrupt_mode or "group_anti_false_trigger")
            msg = f"interrupt_mode={self._interrupt_mode}"
        elif cmd in ("mute", "unmute"):
            want_mute = cmd == "mute"
            with self._lock:
                self._muted = want_mute
            if want_mute and self.mode == "live":
                threading.Thread(target=_http_json, args=(f"{self.pc2_media_url}/stop", {}, 1.5), daemon=True).start()
            msg = f"muted={self._muted}"
        elif cmd == "set_volume":
            try:
                vol = max(0, min(100, int(float(poi_id or 70))))
                with self._lock:
                    self._speaker_volume = vol
                if self.mode == "live":
                    threading.Thread(target=_http_json, args=(f"{self.pc2_media_url}/volume", {"volume": vol}, 1.5), daemon=True).start()
                msg = f"volume={vol}"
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
        expired_tok: Optional[MotionToken] = None
        with self._lock:
            tok = self._teleop_token
            if self._teleop_twist is not None:
                if tok is not None and not self._motion.is_active(tok):
                    self._teleop_twist = None
                    self._teleop_token = None
                elif now <= self._teleop_until_mono:
                    tw = self._teleop_twist
                else:
                    self._teleop_twist = None
                    self._teleop_token = None
                    expired_tok = tok
                    tw = (0.0, 0.0, 0.0)
        if expired_tok is not None and not self._motion.release(expired_tok):
            tw = None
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
                "enable_gestures": self._enable_gestures,
                "hard_brake_enabled": self._hard_brake_enabled,
                "nav_active": self._nav_active,
                "teleop_active": self._teleop_twist is not None,
                "localization_valid": loc_valid,
                "ts": round(time.time(), 3),
            }
            tour_stops_ui = [
                {
                    "poi_id": str(w.get("poi_id") or f"wp_{i + 1}"),
                    "name": str(w.get("label") or f"站点#{i + 1}"),
                    "room_id": str(w.get("room_id") or ""),
                    "status": "done" if i < self._wp_index else ("active" if i == self._wp_index else "pending"),
                    "x": float(w["x"]),
                    "y": float(w["y"]),
                    "yaw": float(w.get("yaw", 0.0)),
                }
                for i, w in enumerate(self._waypoints)
            ] if self._tour_active else []
            tour_progress = {
                "active": self._tour_active,
                "route_id": "",
                "route_name": "G1 18F 导览",
                "stop_index": self._wp_index if self._tour_active else 0,
                "total_stops": len(tour_stops_ui),
                "completed_stops": self._wp_index if self._tour_active else 0,
                "stops": tour_stops_ui,
            }
            last_gesture_rpc = (
                {
                    "gesture_id": self._last_gesture_name,
                    "area": 1,
                    "motion": self._last_gesture_id,
                    "ok": int(bs.get("gesture_ret", 0)) == 0,
                    "code": int(bs.get("gesture_ret", 0)),
                    "detail": self._last_gesture_status,
                    "ts": round(self._last_gesture_wall_ts, 3),
                }
                if self._last_gesture_name
                else None
            )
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
                "motion_active": bool(self._motion.is_any_active() or self._nav_active or self._micro_motion_active or self._teleop_twist is not None),
                "motion_kind": self._motion.current_kind(),
                "motion_posture_ready": True,
                "motion_block_reason": str(bs.get("reason") or ("locomotion_locked" if not self._enable_locomotion else "ok")),
                "front_obstacle_m": bs.get("front_obstacle_m"),
                "rear_obstacle_m": bs.get("rear_obstacle_m"),
                "front_obstacle_source": "mid360",
                "safety_ready": True,
                "battery_pct": bs.get("battery_pct", 95.0 if self.mode == "sim" else -1.0),
                "battery_voltage": bs.get("battery_voltage"),
                "chassis_temp_c": bs.get("chassis_temp_c"),
                "speaker_volume": self._speaker_volume,
                "speaking": self._speaking,
                "auto_speaking_gestures": self._auto_speaking_gestures,
                "unbounded_motion": self._unbounded_motion,
                "tts_engine_mode": self._tts_engine_mode,
                "last_gesture_rpc_status": last_gesture_rpc,
                "tour_progress": tour_progress,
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
