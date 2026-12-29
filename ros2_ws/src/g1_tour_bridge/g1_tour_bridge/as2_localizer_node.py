"""Unitree G1 AS2 Localization & MID-360 Obstacle Cloud ROS 2 Node.

Supports two clean operational modes:
  - mode='sim'  : Offline kinematic simulator on 18F_edit driven by /g1/cmd_vel_applied,
                  with /initialpose teleport and /g1/sim_obstacle virtual dynamic obstacle injection.
  - mode='live' : Direct TCP stream from PC2 (g1_pc2_sensor_stream.py) -> AS2 tracker + planes
                  -> upright base_link TF, /slam/localized_odom, /g1/obstacles_cloud, /cloud_registered.
"""
from __future__ import annotations

import json
import math
import os
from pathlib import Path
import queue
import socket
import struct
import subprocess
import sys
import tempfile
import threading
import time
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import rclpy
from geometry_msgs.msg import PoseWithCovarianceStamped, TransformStamped, Twist
from nav2_msgs.srv import ClearEntireCostmap
from nav_msgs.msg import Odometry
from rclpy.node import Node
from rclpy.qos import DurabilityPolicy, HistoryPolicy, QoSProfile, ReliabilityPolicy
from scipy.spatial.transform import Rotation
from sensor_msgs.msg import LaserScan, PointCloud2, PointField
from std_msgs.msg import Float32, String
from tf2_ros import TransformBroadcaster

from g1_tour_bridge.g1_kinematics import (
    AS2_GROUND_PLANE,
    compute_front_obstacle_m,
    compute_rear_obstacle_m,
    d435_points_to_base_obstacles_and_clear,
    livox_points_to_base_obstacles,
    map_livox_from_2d_pose,
    map_pelvis_from_map_livox,
    obstacles_to_laserscan_ranges,
    quat_from_rpy,
)

PACK_STRUCT = struct.Struct("<dddii")
META_STRUCT = struct.Struct("<ddddddd")
DEPTH_UDP_MAGIC = b"G1D4"
DEPTH_UDP_HDR = struct.Struct("<4sdI")


def _unpack_depth_udp(packet: bytes) -> Optional[Tuple[float, np.ndarray]]:
    if not packet or len(packet) < DEPTH_UDP_HDR.size:
        return None
    magic, stamp_s, n_pts = DEPTH_UDP_HDR.unpack_from(packet, 0)
    if magic != DEPTH_UDP_MAGIC or n_pts > 10000:
        return None
    if len(packet) < DEPTH_UDP_HDR.size + int(n_pts) * 6:
        return None
    if n_pts == 0:
        return float(stamp_s), np.empty((0, 3), dtype=np.float32)
    pts_mm = np.frombuffer(packet, dtype="<i2", count=int(n_pts) * 3, offset=DEPTH_UDP_HDR.size).reshape(-1, 3)
    return float(stamp_s), (pts_mm.astype(np.float32) * 0.001)

_PC2_XYZ_FIELDS = [
    PointField(name="x", offset=0, datatype=PointField.FLOAT32, count=1),
    PointField(name="y", offset=4, datatype=PointField.FLOAT32, count=1),
    PointField(name="z", offset=8, datatype=PointField.FLOAT32, count=1),
]


def _make_pointcloud2(stamp: Any, frame_id: str, pts: np.ndarray) -> PointCloud2:
    arr = np.ascontiguousarray(pts, dtype="<f4") if len(pts) > 0 else np.empty((0, 3), dtype="<f4")
    msg = PointCloud2()
    msg.header.stamp = stamp
    msg.header.frame_id = frame_id
    msg.height = 1
    msg.width = int(len(arr))
    msg.fields = _PC2_XYZ_FIELDS
    msg.is_bigendian = False
    msg.point_step = 12
    msg.row_step = 12 * int(len(arr))
    msg.is_dense = True
    msg.data = arr.tobytes() if len(arr) else b""
    return msg


def _make_laserscan(stamp: Any, frame_id: str, ranges: np.ndarray, *, min_range: float = 0.38, max_range: float = 10.0) -> LaserScan:
    n = int(len(ranges))
    msg = LaserScan()
    msg.header.stamp = stamp
    msg.header.frame_id = frame_id
    msg.angle_min = -math.pi
    msg.angle_max = math.pi - (math.tau / float(n))
    msg.angle_increment = math.tau / float(n)
    msg.time_increment = 0.0
    msg.scan_time = 0.1
    msg.range_min = float(min_range)
    msg.range_max = float(max_range)
    msg.ranges = [float(v) for v in ranges]
    return msg


def _compute_map_to_odom_2d(
    mx: float, my: float, myaw: float, ox: float, oy: float, oyaw: float
) -> Tuple[float, float, float]:
    """Compute planar SE(2) map->odom transform so T_map_odom @ T_odom_base == T_map_base."""
    dyaw = math.remainder(myaw - oyaw, math.tau)
    c, s = math.cos(dyaw), math.sin(dyaw)
    tx = mx - (c * ox - s * oy)
    ty = my - (s * ox + c * oy)
    return tx, ty, dyaw


def _read_ground_plane_from_dirs(dirs: List[Path]) -> Tuple[float, float, float]:
    """Load ground_plane [a, b, c] from as2_meta.json or meta.json in candidate map dirs."""
    for d in dirs:
        for fname in ("as2_meta.json", "meta.json"):
            p = d / fname
            if not p.is_file():
                continue
            try:
                data = json.loads(p.read_text(encoding="utf-8"))
                gp = data.get("ground_plane") if isinstance(data, dict) else None
                if isinstance(gp, (list, tuple)) and len(gp) >= 3:
                    vals = (float(gp[0]), float(gp[1]), float(gp[2]))
                    if all(math.isfinite(v) for v in vals):
                        return vals
            except Exception:
                continue
    return AS2_GROUND_PLANE


def _recv_exact(sock: socket.socket, n: int) -> bytes:
    buf = bytearray(n)
    view = memoryview(buf)
    got = 0
    while got < n:
        chunk = sock.recv(n - got)
        if not chunk:
            raise ConnectionError("pc2_stream_eof")
        view[got : got + len(chunk)] = chunk
        got += len(chunk)
    return bytes(buf)


class G1As2LocalizerNode(Node):
    def __init__(self) -> None:
        super().__init__("g1_as2_localizer")

        repo_root = (
            os.environ.get("AGIBOT_PROJECT_ROOT")
            or os.environ.get("AGIBOT_TOUR_GUIDE_ROOT")
            or "/home/swf/ROBOT/g1_tour_guide"
        ).rstrip("/")
        default_tracker = os.environ.get(
            "AS2_TRACKER_BIN",
            os.path.join(repo_root, "pc2_g1", "as2", "tracker")
            if os.path.isfile(os.path.join(repo_root, "pc2_g1", "as2", "tracker"))
            else "/home/swf/ROBOT/from_4090/g1-nav2-20261218/tracker",
        )
        default_planes = os.environ.get(
            "AS2_PLANES_FILE",
            os.path.join(repo_root, "data", "as2", "planes")
            if os.path.isfile(os.path.join(repo_root, "data", "as2", "planes"))
            else "/home/swf/ROBOT/from_4090/g1-nav2-20261218/planes",
        )
        default_map_pcd = os.environ.get(
            "AS2_MAP_PCD",
            os.path.join(repo_root, "data", "as2", "explore_1201_0551", "map.pcd")
            if os.path.isfile(os.path.join(repo_root, "data", "as2", "explore_1201_0551", "map.pcd"))
            else "/home/swf/ROBOT/from_4090/robot_console_data/maps/explore_1201_0551/map.pcd",
        )
        default_reg_dir = os.environ.get(
            "AS2_REG_DIR",
            os.path.join(repo_root, "pc2_g1", "as2")
            if os.path.isfile(os.path.join(repo_root, "pc2_g1", "as2", "registration.py"))
            else "/home/swf/ROBOT/g1_nav/workstation",
        )
        default_prior_map = os.path.join(repo_root, "config", "scenes", "floor_18f", "maps", "18F_edit", "cloud.npy")

        self.declare_parameter("mode", "sim")
        self.declare_parameter("pc2_host", os.environ.get("PC2_HOST", "192.168.1.50"))
        self.declare_parameter("pc2_sensor_port", 19521)
        self.declare_parameter("pc2_depth_port", int(os.environ.get("G1_D435_UDP_PORT", "19523")))
        self.declare_parameter("mid360_blind_half_deg", 48.0)
        self.declare_parameter("d435_pitch_offset_deg", float(os.environ.get("G1_D435_PITCH_OFFSET_DEG", "0.0")))
        self.declare_parameter("as2_tracker_bin", default_tracker)
        self.declare_parameter("as2_planes_file", default_planes)
        self.declare_parameter("as2_map_pcd", default_map_pcd)
        self.declare_parameter("as2_reg_dir", default_reg_dir)
        self.declare_parameter("prior_map_path", default_prior_map)
        # Default verified free-space start inside Room 1801 on 18F_edit
        self.declare_parameter("init_x", 0.467)
        self.declare_parameter("init_y", -0.727)
        self.declare_parameter("init_yaw", 0.0)
        # Realistic G1 biped dynamics (active ONLY in mode='sim', zero impact on mode='live')
        self.declare_parameter("sim_biped_lag_s", 0.25)
        self.declare_parameter("sim_biped_yaw_lag_s", 0.40)
        self.declare_parameter("sim_step_sway_deg", 3.5)
        self.declare_parameter("sim_deadband_vx", 0.08)
        self.declare_parameter("sim_deadband_wz", 0.12)

        self.mode = str(self.get_parameter("mode").value or "sim").strip().lower()
        self.pc2_host = str(self.get_parameter("pc2_host").value or "192.168.1.50").strip()
        self.pc2_sensor_port = int(self.get_parameter("pc2_sensor_port").value)
        self.pc2_depth_port = int(self.get_parameter("pc2_depth_port").value)
        self._mid360_blind_half_deg = max(0.0, float(self.get_parameter("mid360_blind_half_deg").value))
        self._d435_pitch_offset_rad = math.radians(float(self.get_parameter("d435_pitch_offset_deg").value))
        self.as2_tracker_bin = str(self.get_parameter("as2_tracker_bin").value)
        self.as2_planes_file = str(self.get_parameter("as2_planes_file").value)
        self.as2_map_pcd = str(self.get_parameter("as2_map_pcd").value)
        self.as2_reg_dir = str(self.get_parameter("as2_reg_dir").value)
        self._prior_map_path = str(self.get_parameter("prior_map_path").value)
        self.sim_biped_lag_s = max(0.0, float(self.get_parameter("sim_biped_lag_s").value))
        self.sim_biped_yaw_lag_s = max(0.0, float(self.get_parameter("sim_biped_yaw_lag_s").value))
        self.sim_step_sway_rad = math.radians(max(0.0, float(self.get_parameter("sim_step_sway_deg").value)))
        self.sim_deadband_vx = max(0.0, float(self.get_parameter("sim_deadband_vx").value))
        self.sim_deadband_wz = max(0.0, float(self.get_parameter("sim_deadband_wz").value))
        self._sim_sway_phase = 0.0

        self._lock = threading.Lock()
        self._pose_x = float(self.get_parameter("init_x").value)
        self._pose_y = float(self.get_parameter("init_y").value)
        self._pose_z = 0.0
        self._pose_roll = 0.0
        self._pose_pitch = 0.0
        self._pose_yaw = float(self.get_parameter("init_yaw").value)
        # Continuous local odometry pose in odom frame (decoupled from global map->odom snaps)
        self._odom_x = self._pose_x
        self._odom_y = self._pose_y
        self._odom_yaw = self._pose_yaw
        self._filtered_yaw = self._pose_yaw
        self._vx = 0.0
        self._vy = 0.0
        self._wz = 0.0
        self._ground_plane: Tuple[float, float, float] = self._resolve_active_ground_plane()

        self._relocalized = self.mode == "sim"
        self._last_tracker_mono = time.monotonic() if self.mode == "sim" else -1e9
        self._inlier_ratio = 0.95 if self.mode == "sim" else 0.0
        self._rmse_m = 0.015 if self.mode == "sim" else 99.0
        self._matched = 500 if self.mode == "sim" else 0
        self._status_msg = "sim_ready" if self.mode == "sim" else "connecting_pc2"

        self._cmd_vx = 0.0
        self._cmd_vy = 0.0
        self._cmd_wz = 0.0
        self._last_cmd_mono = 0.0
        self._last_sim_mono = time.monotonic()

        # Virtual obstacles in map frame for offline Nav2 detour testing: list of (x, y, radius)
        self._sim_obstacles: List[Tuple[float, float, float]] = []

        # Live mode state
        self._depth_lock = threading.Lock()
        self._d435_pts: Optional[np.ndarray] = None
        self._d435_recv_mono: float = -1e9
        self._d435_online_logged: bool = False
        self._reseed_event = threading.Event()
        self._global_reloc_event = threading.Event()
        self._map_reload_event = threading.Event()
        self._mapping_paused = threading.Event()
        self._pending_seed_matrix: Optional[np.ndarray] = None
        self._stop_event = threading.Event()
        self._last_cloud_pub_mono = 0.0
        self._last_costmap_clear_mono = -1e9
        self._lost_since_mono: Optional[float] = 0.0 if self.mode != "sim" else None
        self._active_map_name = Path(self._prior_map_path).parent.name if self._prior_map_path else ""

        be_qos = QoSProfile(
            depth=5,
            history=HistoryPolicy.KEEP_LAST,
            reliability=ReliabilityPolicy.BEST_EFFORT,
            durability=DurabilityPolicy.VOLATILE,
        )

        self._tf_broadcaster = TransformBroadcaster(self)
        # Publish odom RELIABLE so both Nav2 (RELIABLE) and slam_monitor (BEST_EFFORT) receive it cleanly
        self._odom_pub = self.create_publisher(Odometry, "/slam/localized_odom", 10)
        self._reloc_pub = self.create_publisher(String, "/slam/reloc_status", be_qos)
        self._obs_cloud_pub = self.create_publisher(PointCloud2, "/g1/obstacles_cloud", be_qos)
        # Publish 360-deg denoised LaserScan RELIABLE (compatible with both RELIABLE & BEST_EFFORT Nav2 costmaps)
        self._obs_scan_pub = self.create_publisher(LaserScan, "/g1/obstacles_scan", 10)
        self._world_cloud_pub = self.create_publisher(PointCloud2, "/cloud_registered", be_qos)
        self._front_obs_pub = self.create_publisher(Float32, "/g1/front_obstacle_m", 10)
        self._rear_obs_pub = self.create_publisher(Float32, "/g1/rear_obstacle_m", 10)
        self._clear_local_cli = self.create_client(ClearEntireCostmap, "/local_costmap/clear_entirely_local_costmap")
        self._clear_global_cli = self.create_client(ClearEntireCostmap, "/global_costmap/clear_entirely_global_costmap")

        self.create_subscription(PoseWithCovarianceStamped, "/initialpose", self._on_initialpose, 5)
        self.create_subscription(String, "/slam/load_prior_map", self._on_load_prior_map, 5)
        self.create_subscription(String, "/slam/trigger_global_reloc", self._on_trigger_global_reloc, 5)
        self.create_subscription(String, "/slam/mapping_mode", self._on_mapping_mode, 5)
        self.create_subscription(Twist, "/g1/cmd_vel_applied", self._on_sim_cmd_vel, 10)
        self.create_subscription(String, "/g1/sim_obstacle", self._on_sim_obstacle, 10)

        self.create_timer(0.05, self._tick_pose_20hz)
        self.create_timer(0.50, self._tick_reloc_status_2hz)
        if self.mode == "sim":
            self.create_timer(0.10, self._tick_sim_obstacles_10hz)
        else:
            self._depth_thread = threading.Thread(target=self._depth_udp_loop, daemon=True)
            self._depth_thread.start()
            self._live_thread = threading.Thread(target=self._live_loop, daemon=True)
            self._live_thread.start()

        self.get_logger().info(
            f"g1_as2_localizer started (mode={self.mode}, init=({self._pose_x:.3f}, {self._pose_y:.3f}, {self._pose_yaw:.3f}))"
        )

    def _resolve_active_ground_plane(self) -> Tuple[float, float, float]:
        dirs: List[Path] = []
        for raw in (self._prior_map_path, self.as2_planes_file, self.as2_map_pcd):
            if raw:
                p = Path(raw)
                d = p if p.is_dir() else p.parent
                if d not in dirs:
                    dirs.append(d)
        return _read_ground_plane_from_dirs(dirs)

    def _on_mapping_mode(self, msg: String) -> None:
        mode = str(msg.data or "").strip().lower()
        if mode in ("mapping", "pause", "paused", "1", "true"):
            if not self._mapping_paused.is_set():
                self._mapping_paused.set()
                self._reseed_event.set()
                with self._lock:
                    if self.mode == "live":
                        self._relocalized = False
                        self._status_msg = "paused_for_mapping"
                self.get_logger().info("AS2 localizer paused for online FAST-LIO2 mapping (/slam/mapping_mode=mapping)")
        else:
            if self._mapping_paused.is_set():
                self._mapping_paused.clear()
                with self._lock:
                    if self.mode == "live":
                        self._status_msg = "resuming_from_mapping"
                self.get_logger().info("AS2 localizer resumed (/slam/mapping_mode=localization)")

    def _on_load_prior_map(self, msg: String) -> None:
        raw = str(msg.data or "").strip()
        if not raw:
            return
        data: Dict[str, Any] = {}
        try:
            parsed = json.loads(raw)
            if isinstance(parsed, dict):
                data = parsed
        except Exception:
            data = {}
        mp = str(data.get("map_path") or data.get("path") or ("" if data else raw)).strip()
        map_dir_str = str(data.get("map_dir") or "").strip()
        map_dir = Path(map_dir_str) if map_dir_str else (Path(mp).parent if mp else None)
        map_name = str(data.get("map_name") or (map_dir.name if map_dir else "")).strip()
        cand_planes = str(data.get("planes") or (str(map_dir / "planes") if map_dir else "")).strip()
        cand_pcd = str(data.get("map_pcd") or (str(map_dir / "map.pcd") if map_dir else "")).strip()

        planes_changed = False
        with self._lock:
            if mp:
                self._prior_map_path = mp
            if map_name:
                self._active_map_name = map_name
            if cand_planes and Path(cand_planes).is_file():
                if cand_planes != self.as2_planes_file:
                    planes_changed = True
                self.as2_planes_file = cand_planes
            if cand_pcd and Path(cand_pcd).is_file():
                if cand_pcd != self.as2_map_pcd:
                    planes_changed = True
                self.as2_map_pcd = cand_pcd
            self._ground_plane = self._resolve_active_ground_plane()
            if self.mode == "sim":
                self._status_msg = f"sim_map:{self._active_map_name or 'active'}"
            elif planes_changed:
                self._relocalized = False
                self._status_msg = f"reloading_map:{self._active_map_name}"
        self._request_costmap_clear()
        if self.mode == "live" and planes_changed:
            self._map_reload_event.set()
            self._global_reloc_event.set()
            self._reseed_event.set()
        self.get_logger().info(
            f"Synced active map -> name={self._active_map_name} prior={self._prior_map_path} "
            f"planes={self.as2_planes_file} pcd={self.as2_map_pcd} (reload={planes_changed})"
        )

    def _on_trigger_global_reloc(self, _msg: String) -> None:
        self.get_logger().info("Received /slam/trigger_global_reloc")
        if self.mode == "live":
            self._global_reloc_event.set()
            self._reseed_event.set()

    def _on_initialpose(self, msg: PoseWithCovarianceStamped) -> None:
        p = msg.pose.pose.position
        q = msg.pose.pose.orientation
        yaw = math.atan2(2.0 * (q.w * q.z + q.x * q.y), 1.0 - 2.0 * (q.y * q.y + q.z * q.z))
        x, y = float(p.x), float(p.y)
        with self._lock:
            self._pose_x = x
            self._pose_y = y
            self._pose_yaw = yaw
            self._odom_x = x
            self._odom_y = y
            self._odom_yaw = yaw
            self._filtered_yaw = yaw
            if self.mode == "sim":
                self._vx = 0.0
                self._vy = 0.0
                self._wz = 0.0
                self._cmd_vx = 0.0
                self._cmd_vy = 0.0
                self._cmd_wz = 0.0
                self._relocalized = True
                self._status_msg = "sim_initialpose"
            else:
                self._pending_seed_matrix = map_livox_from_2d_pose(x, y, yaw, ground_plane=self._ground_plane)
                self._status_msg = "reseeding_from_initialpose"
                self._reseed_event.set()
        self.get_logger().info(f"Applied /initialpose -> x={x:.3f}, y={y:.3f}, yaw={math.degrees(yaw):.1f}deg")

    def _on_sim_cmd_vel(self, msg: Twist) -> None:
        with self._lock:
            self._cmd_vx = float(msg.linear.x)
            self._cmd_vy = float(msg.linear.y)
            self._cmd_wz = float(msg.angular.z)
            self._last_cmd_mono = time.monotonic()

    def _on_sim_obstacle(self, msg: String) -> None:
        raw = str(msg.data or "").strip()
        if not raw or raw.lower() in ("clear", "none", "[]", "{}"):
            with self._lock:
                self._sim_obstacles.clear()
            self.get_logger().info("Cleared simulated dynamic obstacles")
            return
        try:
            data = json.loads(raw)
            items = data if isinstance(data, list) else [data]
            obs: List[Tuple[float, float, float]] = []
            for it in items:
                obs.append((float(it["x"]), float(it["y"]), float(it.get("radius", 0.30))))
            with self._lock:
                self._sim_obstacles = obs
            self.get_logger().info(f"Updated {len(obs)} simulated dynamic obstacle(s): {obs}")
        except Exception as exc:
            self.get_logger().warn(f"Invalid /g1/sim_obstacle payload: {exc}")

    def _tick_pose_20hz(self) -> None:
        now_mono = time.monotonic()
        with self._lock:
            if self.mode == "sim":
                dt = max(0.0, min(0.2, now_mono - self._last_sim_mono))
                self._last_sim_mono = now_mono
                if (now_mono - self._last_cmd_mono) <= 0.8:
                    t_vx, t_vy, t_wz = self._cmd_vx, self._cmd_vy, self._cmd_wz
                else:
                    t_vx, t_vy, t_wz = 0.0, 0.0, 0.0
                # Realistic Unitree G1 biped deadband & stepping inertia:
                # - Linear speed below deadband produces no step
                # - Pure in-place spin below deadband produces no rotation (while walking, small wz still curves)
                if abs(t_vx) < self.sim_deadband_vx:
                    t_vx = 0.0
                if abs(t_vy) < self.sim_deadband_vx:
                    t_vy = 0.0
                if abs(t_vx) < 1e-4 and abs(t_vy) < 1e-4 and abs(t_wz) < self.sim_deadband_wz:
                    t_wz = 0.0
                if self.sim_biped_lag_s > 1e-3:
                    alpha = dt / (self.sim_biped_lag_s + dt)
                    vx = self._vx + alpha * (t_vx - self._vx)
                    vy = self._vy + alpha * (t_vy - self._vy)
                else:
                    vx, vy = t_vx, t_vy
                if self.sim_biped_yaw_lag_s > 1e-3:
                    alpha_w = dt / (self.sim_biped_yaw_lag_s + dt)
                    wz = self._wz + alpha_w * (t_wz - self._wz)
                else:
                    wz = t_wz
                c, s = math.cos(self._pose_yaw), math.sin(self._pose_yaw)
                self._pose_x += (vx * c - vy * s) * dt
                self._pose_y += (vx * s + vy * c) * dt
                self._pose_yaw = math.atan2(math.sin(self._pose_yaw + wz * dt), math.cos(self._pose_yaw + wz * dt))
                self._odom_x = self._pose_x
                self._odom_y = self._pose_y
                self._odom_yaw = self._pose_yaw
                self._vx, self._vy, self._wz = vx, vy, wz
                # Model realistic G1 1.5Hz stepping torso yaw sway with smooth velocity ramp (no step jump at stop)
                sway_offset = 0.0
                sway_scale = min(1.0, max(0.0, (abs(vx) - 0.04) / 0.10))
                if self.sim_step_sway_rad > 1e-4 and sway_scale > 0.0:
                    self._sim_sway_phase = (self._sim_sway_phase + dt * 1.5 * math.tau) % math.tau
                    sway_offset = sway_scale * self.sim_step_sway_rad * math.sin(self._sim_sway_phase)

            x, y, z = self._pose_x, self._pose_y, self._pose_z
            ox, oy, oyaw_raw = self._odom_x, self._odom_y, self._odom_yaw
            raw_yaw = (
                math.atan2(math.sin(self._pose_yaw + sway_offset), math.cos(self._pose_yaw + sway_offset))
                if self.mode == "sim"
                else self._pose_yaw
            )
            vx, vy, wz = self._vx, self._vy, self._wz
            # Gentle walking yaw-sway smoothing for Nav2 while keeping crisp zero-lag response during in-place turns
            if abs(vx) > 0.08 and abs(wz) < 0.25:
                yaw_alpha = 0.28  # ~0.14s LPF at 20Hz: cuts 1.5Hz torso sway >55% without turn lag
            else:
                yaw_alpha = 0.85
            dy_f = math.remainder(raw_yaw - self._filtered_yaw, math.tau)
            self._filtered_yaw = math.atan2(
                math.sin(self._filtered_yaw + yaw_alpha * dy_f),
                math.cos(self._filtered_yaw + yaw_alpha * dy_f),
            )
            yaw = self._filtered_yaw
            oyaw = math.atan2(
                math.sin(oyaw_raw + math.remainder(yaw - raw_yaw, math.tau)),
                math.cos(oyaw_raw + math.remainder(yaw - raw_yaw, math.tau)),
            )
            reloc = self._relocalized if self.mode == "sim" else (
                self._relocalized and (now_mono - self._last_tracker_mono) <= 1.5
            )

        stamp = self.get_clock().now().to_msg()
        mo_x, mo_y, mo_yaw = _compute_map_to_odom_2d(x, y, yaw, ox, oy, oyaw)
        mqx, mqy, mqz, mqw = quat_from_rpy(0.0, 0.0, mo_yaw)
        oqx, oqy, oqz, oqw = quat_from_rpy(0.0, 0.0, oyaw)
        gqx, gqy, gqz, gqw = quat_from_rpy(0.0, 0.0, yaw)

        # Standard two-layer TF:
        #   map  -> odom       : global AS2 drift correction (absorbs reloc/atlas snaps cleanly)
        #   odom -> base_link  : continuous local odometry (keeps local_costmap ghost-free)
        t_mo = TransformStamped()
        t_mo.header.stamp = stamp
        t_mo.header.frame_id = "map"
        t_mo.child_frame_id = "odom"
        t_mo.transform.translation.x = mo_x
        t_mo.transform.translation.y = mo_y
        t_mo.transform.translation.z = 0.0
        t_mo.transform.rotation.x = mqx
        t_mo.transform.rotation.y = mqy
        t_mo.transform.rotation.z = mqz
        t_mo.transform.rotation.w = mqw

        t_ob = TransformStamped()
        t_ob.header.stamp = stamp
        t_ob.header.frame_id = "odom"
        t_ob.child_frame_id = "base_link"
        t_ob.transform.translation.x = ox
        t_ob.transform.translation.y = oy
        t_ob.transform.translation.z = 0.0
        t_ob.transform.rotation.x = oqx
        t_ob.transform.rotation.y = oqy
        t_ob.transform.rotation.z = oqz
        t_ob.transform.rotation.w = oqw
        self._tf_broadcaster.sendTransform([t_mo, t_ob])

        if reloc or self.mode == "sim":
            odom = Odometry()
            odom.header.stamp = stamp
            odom.header.frame_id = "map"
            odom.child_frame_id = "base_link"
            odom.pose.pose.position.x = x
            odom.pose.pose.position.y = y
            odom.pose.pose.position.z = z
            odom.pose.pose.orientation.x = gqx
            odom.pose.pose.orientation.y = gqy
            odom.pose.pose.orientation.z = gqz
            odom.pose.pose.orientation.w = gqw
            odom.twist.twist.linear.x = vx
            odom.twist.twist.linear.y = vy
            odom.twist.twist.angular.z = wz
            self._odom_pub.publish(odom)

    def _tick_reloc_status_2hz(self) -> None:
        now_mono = time.monotonic()
        with self._depth_lock:
            d435_fresh = (now_mono - self._d435_recv_mono) <= 0.65
            d435_pts_n = int(len(self._d435_pts)) if (d435_fresh and self._d435_pts is not None) else 0
        with self._lock:
            loc_ok = bool(self._relocalized) if self.mode == "sim" else bool(
                self._relocalized and (now_mono - self._last_tracker_mono) <= 1.5
            )
            payload = {
                "relocalized": loc_ok,
                "inlier_ratio": round(float(self._inlier_ratio), 3),
                "rmse_m": round(float(self._rmse_m), 4),
                "matched": int(self._matched),
                "map_path": self._prior_map_path,
                "map_name": self._active_map_name,
                "planes_file": self.as2_planes_file,
                "mapping_paused": bool(self._mapping_paused.is_set()),
                "d435_depth_ok": bool(d435_fresh),
                "d435_pts": d435_pts_n,
                "mode": "prior_reloc",
                "state": "paused_for_mapping" if self._mapping_paused.is_set() else ("localized" if loc_ok else "relocalizing"),
                "detail": self._status_msg,
            }
        self._reloc_pub.publish(String(data=json.dumps(payload, ensure_ascii=False)))

    def _tick_sim_obstacles_10hz(self) -> None:
        with self._lock:
            rx, ry, ryaw = self._pose_x, self._pose_y, self._pose_yaw
            obs_list = list(self._sim_obstacles)

        stamp = self.get_clock().now().to_msg()
        if not obs_list:
            empty = np.empty((0, 3), dtype=np.float32)
            self._obs_cloud_pub.publish(_make_pointcloud2(stamp, "base_link", empty))
            self._obs_scan_pub.publish(_make_laserscan(stamp, "base_link", obstacles_to_laserscan_ranges(empty)))
            self._front_obs_pub.publish(Float32(data=-1.0))
            self._rear_obs_pub.publish(Float32(data=-1.0))
            return

        c, s = math.cos(-ryaw), math.sin(-ryaw)
        pts_base: List[Tuple[float, float, float]] = []
        pts_world: List[Tuple[float, float, float]] = []
        for ox, oy, rad in obs_list:
            for ang_deg in range(0, 360, 15):
                a = math.radians(ang_deg)
                wx = ox + rad * math.cos(a)
                wy = oy + rad * math.sin(a)
                dx, dy = wx - rx, wy - ry
                bx = dx * c - dy * s
                by = dx * s + dy * c
                if bx * bx + by * by <= 5.0 * 5.0:
                    for hz in (0.35, 0.75, 1.15):
                        pts_base.append((bx, by, hz))
                        pts_world.append((wx, wy, hz))

        arr_base = np.asarray(pts_base, dtype=np.float32) if pts_base else np.empty((0, 3), dtype=np.float32)
        self._obs_cloud_pub.publish(_make_pointcloud2(stamp, "base_link", arr_base))
        self._obs_scan_pub.publish(
            _make_laserscan(stamp, "base_link", obstacles_to_laserscan_ranges(arr_base, min_support_pts=1))
        )
        if pts_world:
            self._world_cloud_pub.publish(_make_pointcloud2(stamp, "map", np.asarray(pts_world, dtype=np.float32)))

        front_m = -1.0
        if len(arr_base) > 0:
            fwd = (arr_base[:, 0] >= 0.38) & (arr_base[:, 0] <= 2.50) & (np.abs(arr_base[:, 1]) <= 0.38)
            if np.any(fwd):
                front_m = float(np.percentile(arr_base[fwd, 0], 10))
        rear_m = compute_rear_obstacle_m(arr_base)
        self._front_obs_pub.publish(Float32(data=front_m))
        self._rear_obs_pub.publish(Float32(data=float(rear_m) if rear_m is not None else -1.0))

    # -------------------- LIVE AS2 TRACKING ENGINE --------------------

    @staticmethod
    def _shift_raw_frame(raw_frame: bytes, t0: float) -> bytes:
        """Shift recv/stamp/end and IMU timestamps by -t0 so tracker always sees a clean t>=0 warmup."""
        recv_t, stamp_t, end_t, m_imu, n_pts = PACK_STRUCT.unpack_from(raw_frame, 0)
        new_head = PACK_STRUCT.pack(recv_t - t0, stamp_t - t0, end_t - t0, m_imu, n_pts)
        imu_end = PACK_STRUCT.size + m_imu * 32
        if m_imu > 0:
            imu = np.frombuffer(raw_frame, dtype="<f8", count=m_imu * 4, offset=PACK_STRUCT.size).reshape(-1, 4).copy()
            imu[:, 0] -= t0
            imu_bytes = imu.tobytes()
        else:
            imu_bytes = b""
        return new_head + imu_bytes + raw_frame[imu_end:]

    @staticmethod
    def _count_warmup_imu(frames: List[Any], t0: float, imu_end_sec: float = 9.0) -> int:
        cnt = 0
        for item in frames:
            imu = item[3]
            if len(imu) > 0:
                t_rel = imu[:, 0] - t0
                cnt += int(np.count_nonzero((t_rel >= 0.5) & (t_rel < imu_end_sec)))
        return cnt

    def _run_global_registration(self, frames: List[Tuple[bytes, float, float, np.ndarray, np.ndarray, Tuple[float, ...]]]) -> Optional[np.ndarray]:
        if self.as2_reg_dir not in sys.path:
            sys.path.insert(0, self.as2_reg_dir)
        try:
            import registration as reg  # type: ignore
        except Exception as exc:
            self.get_logger().error(f"Cannot import AS2 registration module from {self.as2_reg_dir}: {exc}")
            return None

        map_pcd = Path(self.as2_map_pcd)
        if not map_pcd.is_file():
            self.get_logger().error(f"AS2 map.pcd not found: {map_pcd}")
            return None

        try:
            reg.root = map_pcd.parent
            with self._lock:
                gp = self._ground_plane
            try:
                reg.prepare(map_pcd.read_bytes(), ground_plane=gp)
            except TypeError:
                reg.prepare(map_pcd.read_bytes())
            ts = np.array([f[2] for f in frames], dtype=np.float64)
            ts = ts - ts[0]  # Normalize window to start at t=0.0 so retries match [0.4..6.8] windows
            # Registration voxelizes at 0.08m internally; cap per-frame input to ~6000 pts for fast ARM64 convergence
            pts_list = [f[4][:: max(1, len(f[4]) // 6000), :3] for f in frames]
            gravity = np.asarray([f[5][4:7] for f in frames], dtype=np.float64)
            ds = {
                "t": (ts * 1e9).astype("int64"),
                "imu": np.column_stack([ts * 1e9, gravity]),
                "p": np.vstack(pts_list),
                "idx": np.cumsum([0] + [len(p) for p in pts_list]),
            }
            wins, _, _, _, _, ratio, gap, spread, turn = reg.register(ds)
            m = np.array(wins[-1]["matrix"], dtype=np.float64)
            if np.isfinite(m).all() and ratio >= 0.55:
                self.get_logger().info(
                    f"AS2 global registration converged: ratio={ratio:.3f}, gap={gap:.3f}, spread={spread:.3f}, turn={turn:.2f}"
                )
                return m
            self.get_logger().warn(f"AS2 global registration weak (ratio={ratio:.3f}, gap={gap:.3f}); waiting for /initialpose or retry")
        except BaseException as exc:
            self.get_logger().warn(f"AS2 global registration exception: {exc}")
        return None

    def _spawn_tracker(self, workdir: Path, seed_matrix: np.ndarray, warmup_sec: float = 7.0) -> subprocess.Popen:
        # Backward-compat symlink if legacy tracker binary hardcodes /home/swf/g1-nav2-20261218/planes
        try:
            expected_planes = Path("/home/swf/g1-nav2-20261218/planes")
            if not expected_planes.exists():
                expected_planes.parent.mkdir(parents=True, exist_ok=True)
                expected_planes.symlink_to(self.as2_planes_file)
        except Exception:
            pass
        seed_file = workdir / "seed.txt"
        np.savetxt(seed_file, seed_matrix, fmt="%.12f")
        env = dict(os.environ)
        env["AS2_PLANES_FILE"] = self.as2_planes_file
        with self._lock:
            gp = self._ground_plane
        env["AS2_GROUND_PLANE"] = f"{gp[0]:.6f},{gp[1]:.6f},{gp[2]:.6f}"
        return subprocess.Popen(
            [self.as2_tracker_bin, str(seed_file), self.as2_planes_file, f"{warmup_sec:.2f}"],
            cwd=str(workdir),
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            env=env,
            bufsize=0,
        )

    def _live_loop(self) -> None:
        if not Path(self.as2_tracker_bin).is_file() or not Path(self.as2_planes_file).is_file():
            self.get_logger().error(
                f"AS2 tracker/planes missing: bin={self.as2_tracker_bin}, planes={self.as2_planes_file}"
            )
            return

        with tempfile.TemporaryDirectory(prefix="g1_as2_") as td:
            workdir = Path(td)

            while not self._stop_event.is_set() and rclpy.ok():
                if self._mapping_paused.is_set():
                    self._stop_event.wait(0.3)
                    continue
                self._map_reload_event.clear()
                planes_link = workdir / "planes"
                try:
                    if planes_link.exists() or planes_link.is_symlink():
                        planes_link.unlink()
                    planes_link.symlink_to(self.as2_planes_file)
                except Exception:
                    pass
                sock: Optional[socket.socket] = None
                proc: Optional[subprocess.Popen] = None
                try:
                    with self._lock:
                        self._status_msg = f"connecting {self.pc2_host}:{self.pc2_sensor_port}"
                    sock = socket.create_connection((self.pc2_host, self.pc2_sensor_port), timeout=8.0)
                    sock.setsockopt(socket.SOL_SOCKET, socket.SO_KEEPALIVE, 1)
                    sock.settimeout(8.0)
                    self.get_logger().info(f"Connected to PC2 sensor stream {self.pc2_host}:{self.pc2_sensor_port}")

                    # Drain TCP packets in a dedicated thread so registration never backs up socket
                    pkt_q: "queue.Queue[Any]" = queue.Queue(maxsize=240)
                    stop_reader = threading.Event()

                    def _reader() -> None:
                        try:
                            while not stop_reader.is_set() and not self._stop_event.is_set():
                                head = _recv_exact(sock, PACK_STRUCT.size)
                                recv_t, stamp_t, end_t, m_imu, n_pts = PACK_STRUCT.unpack(head)
                                if not (0 <= m_imu <= 2000 and 10 <= n_pts <= 40000):
                                    raise ValueError(f"bad_packet_dims m={m_imu} n={n_pts}")
                                body = _recv_exact(sock, m_imu * 32 + n_pts * 16)
                                meta_raw = _recv_exact(sock, META_STRUCT.size)
                                imu = np.frombuffer(body, "<f8", count=m_imu * 4).reshape(-1, 4)
                                pts = np.frombuffer(body, "<f4", offset=m_imu * 32).reshape(-1, 4)
                                odom_meta = META_STRUCT.unpack(meta_raw)
                                item = (head + body, recv_t, stamp_t, imu, pts, odom_meta)
                                if pkt_q.full():
                                    try:
                                        pkt_q.get_nowait()
                                    except queue.Empty:
                                        pass
                                pkt_q.put(item)
                        except Exception as exc:
                            pkt_q.put(exc)

                    r_thr = threading.Thread(target=_reader, daemon=True)
                    r_thr.start()

                    with self._lock:
                        self._relocalized = False
                        self._status_msg = "warming_up_for_reloc"

                    # Collect warmup buffer:
                    # - Manual /initialpose seed: >=3.6s (>=420 IMU samples in [0.5, 3.3)) -> fast restart
                    # - Automatic global registration: >=7.2s (>=920 IMU samples in [0.5, 6.9)) -> matches [0.4..6.8] windows
                    warmup_buf: List[Any] = []
                    seed_matrix: Optional[np.ndarray] = None
                    tracker_warmup_sec: float = 7.0
                    with self._lock:
                        if self._pending_seed_matrix is not None:
                            seed_matrix = self._pending_seed_matrix.copy()
                            self._pending_seed_matrix = None

                    while not self._stop_event.is_set() and not self._mapping_paused.is_set() and not self._map_reload_event.is_set():
                        item = pkt_q.get(timeout=8.0)
                        if isinstance(item, Exception):
                            raise item
                        warmup_buf.append(item)
                        if len(warmup_buf) > 120:
                            warmup_buf = warmup_buf[-110:]
                        # Do NOT publish /g1/obstacles_cloud during unlocalized warmup (prevents ghost walls in costmap)

                        with self._lock:
                            if self._pending_seed_matrix is not None:
                                seed_matrix = self._pending_seed_matrix.copy()
                                self._pending_seed_matrix = None

                        t0_cand = warmup_buf[0][2] - 0.05
                        span = warmup_buf[-1][1] - t0_cand
                        fast_ok = (len(warmup_buf) >= 36 and span >= 3.6 and self._count_warmup_imu(warmup_buf, t0_cand, 3.3) >= 420)
                        global_ok = (len(warmup_buf) >= 72 and span >= 7.2 and self._count_warmup_imu(warmup_buf, t0_cand, 6.9) >= 920)
                        if seed_matrix is not None and fast_ok:
                            tracker_warmup_sec = min(7.0, max(3.4, span - 0.15))
                            break
                        if seed_matrix is None and global_ok:
                            with self._lock:
                                self._status_msg = "running_global_registration"
                            seed_matrix = self._run_global_registration(warmup_buf)
                            if seed_matrix is not None:
                                tracker_warmup_sec = min(7.0, max(3.4, span - 0.15))
                                break
                            # Keep recent ~2s tail; span will cleanly rebuild to >=7.2s before next retry
                            warmup_buf = warmup_buf[-20:]

                    if seed_matrix is None:
                        stop_reader.set()
                        continue

                    tracker_t0 = warmup_buf[0][2] - 0.05
                    proc = self._spawn_tracker(workdir, seed_matrix, warmup_sec=tracker_warmup_sec)
                    self._reseed_event.clear()
                    self._global_reloc_event.clear()
                    assert proc.stdin is not None
                    for pkt in warmup_buf[:-1]:
                        proc.stdin.write(self._shift_raw_frame(pkt[0], tracker_t0))
                    proc.stdin.flush()
                    # Maintain a rolling ~10.5s buffer so mid-session /initialpose can reseed tracker cleanly
                    ring_buf: List[Any] = list(warmup_buf[-110:])
                    # Put the final warmup packet at the front of the live processing loop
                    first_pending: Optional[Any] = warmup_buf[-1]

                    prev_pose: Optional[Tuple[float, float, float, float]] = None
                    tilted_since: Optional[float] = None
                    weak_since: Optional[float] = None
                    last_auto_reloc_mono: float = time.monotonic()
                    while not self._stop_event.is_set() and rclpy.ok():
                        if self._mapping_paused.is_set() or self._map_reload_event.is_set():
                            self._reseed_event.clear()
                            with self._lock:
                                self._relocalized = False
                            break
                        if self._reseed_event.is_set():
                            self._reseed_event.clear()
                            with self._lock:
                                new_seed = self._pending_seed_matrix
                                self._pending_seed_matrix = None
                            if self._global_reloc_event.is_set() or new_seed is None:
                                self._global_reloc_event.clear()
                                with self._lock:
                                    self._relocalized = False
                                break  # Break inner loop to run fresh global registration
                            cand_t0 = ring_buf[0][2] - 0.05 if ring_buf else 0.0
                            cand_span = (ring_buf[-1][1] - cand_t0) if ring_buf else 0.0
                            if len(ring_buf) >= 36 and cand_span >= 3.6 and self._count_warmup_imu(ring_buf, cand_t0, 3.3) >= 420:
                                if proc is not None:
                                    proc.kill()
                                    proc.wait(timeout=2)
                                tracker_t0 = cand_t0
                                reseed_warmup = min(7.0, max(3.4, cand_span - 0.15))
                                proc = self._spawn_tracker(workdir, new_seed, warmup_sec=reseed_warmup)
                                assert proc.stdin is not None
                                for pkt in ring_buf[:-1]:
                                    proc.stdin.write(self._shift_raw_frame(pkt[0], tracker_t0))
                                proc.stdin.flush()
                                first_pending = ring_buf[-1]
                                prev_pose = None
                                self.get_logger().info("Restarted AS2 tracker with new /initialpose seed (clean rolling warmup)")
                            else:
                                with self._lock:
                                    self._pending_seed_matrix = new_seed
                                    self._relocalized = False
                                break

                        if first_pending is not None:
                            item = first_pending
                            first_pending = None
                        else:
                            item = pkt_q.get(timeout=8.0)
                            if not isinstance(item, Exception):
                                ring_buf.append(item)
                                if len(ring_buf) > 120:
                                    ring_buf = ring_buf[-110:]
                        if isinstance(item, Exception):
                            raise item
                        raw_frame, _recv_t, stamp_t, _imu, pts, _odom_meta = item
                        assert proc.stdin is not None and proc.stdout is not None
                        proc.stdin.write(self._shift_raw_frame(raw_frame, tracker_t0))
                        proc.stdin.flush()
                        line = proc.stdout.readline()
                        if not line:
                            raise RuntimeError("as2_tracker_exited")
                        vals = [float(v) for v in line.split()]
                        if len(vals) < 20 or not np.isfinite(vals[:20]).all():
                            continue

                        x_l, y_l, z_l = vals[5], vals[6], vals[7]
                        qx_l, qy_l, qz_l, qw_l = vals[8], vals[9], vals[10], vals[11]
                        state_code = int(vals[12])
                        hit_ratio = float(vals[13])
                        atlas_fix = float(vals[17]) if len(vals) > 17 else 0.0
                        matched_cnt = int(vals[19])

                        m_livox = np.eye(4, dtype=np.float64)
                        m_livox[:3, 3] = (x_l, y_l, z_l)
                        m_livox[:3, :3] = Rotation.from_quat([qx_l, qy_l, qz_l, qw_l]).as_matrix()
                        bx, by, bz, broll, bpitch, byaw = map_pelvis_from_map_livox(m_livox)

                        # Parse continuous local odometry (t, R) from tracker.cpp cols [20..22] & [27..30]
                        if len(vals) >= 31 and np.isfinite(vals[20:23]).all() and np.isfinite(vals[27:31]).all():
                            m_odom_livox = np.eye(4, dtype=np.float64)
                            m_odom_livox[:3, 3] = (vals[20], vals[21], vals[22])
                            m_odom_livox[:3, :3] = Rotation.from_quat(vals[27:31]).as_matrix()
                            ox, oy, _oz, _or, _op, oyaw = map_pelvis_from_map_livox(m_odom_livox)
                        else:
                            ox, oy, oyaw = bx, by, byaw

                        upright_ok = (abs(broll) <= 0.25 and abs(bpitch) <= 0.25)
                        # Physical confidence criterion:
                        # - Normal tracking: state 1/2 with hit>=0.45
                        # - Sparse corridor: hit>=0.45 with >=260 matched wall points
                        # - Crowded tour group surrounding G1: visitors occlude 60-75% of static walls,
                        #   so hit_ratio can drop to 0.25-0.40 while 900-2500 wall points remain locked!
                        good = upright_ok and (
                            (state_code in (1, 2) and hit_ratio >= 0.45 and matched_cnt >= 45)
                            or (hit_ratio >= 0.45 and matched_cnt >= 260)
                            or (hit_ratio >= 0.24 and matched_cnt >= 900)
                            or (hit_ratio >= 0.65 and matched_cnt >= 100)
                        )
                        now_mono_chk = time.monotonic()
                        if not upright_ok:
                            if tilted_since is None:
                                tilted_since = now_mono_chk
                            elif (now_mono_chk - tilted_since) >= 3.0 and (now_mono_chk - last_auto_reloc_mono) >= 20.0:
                                self.get_logger().warn(
                                    f"AS2 pose tilted (roll={math.degrees(broll):.1f}deg, pitch={math.degrees(bpitch):.1f}deg) "
                                    "for >=3s; triggering automatic global relocalization"
                                )
                                last_auto_reloc_mono = now_mono_chk
                                self._global_reloc_event.set()
                                self._reseed_event.set()
                                tilted_since = None
                                weak_since = None
                        else:
                            tilted_since = None

                        if not good and upright_ok:
                            if weak_since is None:
                                weak_since = now_mono_chk
                            elif (now_mono_chk - weak_since) >= 12.0 and (now_mono_chk - last_auto_reloc_mono) >= 35.0:
                                self.get_logger().warn(
                                    f"AS2 tracking weak (state={state_code}, hit={hit_ratio:.2f}, matched={matched_cnt}) "
                                    "for >=12s; triggering automatic global relocalization"
                                )
                                last_auto_reloc_mono = now_mono_chk
                                self._global_reloc_event.set()
                                self._reseed_event.set()
                                weak_since = None
                        else:
                            weak_since = None
                        vx_est, wz_est = 0.0, 0.0
                        if prev_pose is not None:
                            dt = stamp_t - prev_pose[0]
                            if 0.01 < dt < 0.5:
                                dx, dy = bx - prev_pose[1], by - prev_pose[2]
                                vx_est = max(-0.8, min(0.8, (dx * math.cos(byaw) + dy * math.sin(byaw)) / dt))
                                wz_est = max(-1.5, min(1.5, math.remainder(byaw - prev_pose[3], math.tau) / dt))
                        if good:
                            prev_pose = (stamp_t, bx, by, byaw)

                        now_mono = time.monotonic()
                        should_clear_costmap = False
                        clear_global_only = False
                        with self._lock:
                            was_reloc = self._relocalized
                            self._relocalized = good
                            if good:
                                # Only publish/update TF pose from verified good tracker frames (never inject drifted pose into TF)
                                self._pose_x = bx
                                self._pose_y = by
                                self._pose_z = bz
                                self._pose_roll = broll
                                self._pose_pitch = bpitch
                                self._pose_yaw = byaw
                                self._odom_x = ox
                                self._odom_y = oy
                                self._odom_yaw = oyaw
                                # Lighter smoothing (0.75/0.25) cuts velocity lag
                                self._vx = 0.75 * vx_est + 0.25 * self._vx
                                self._vy = 0.0
                                self._wz = 0.75 * wz_est + 0.25 * self._wz
                                self._last_tracker_mono = now_mono
                                lost_dur = (now_mono - self._lost_since_mono) if self._lost_since_mono is not None else 0.0
                                self._lost_since_mono = None
                                if (
                                    not was_reloc
                                    and lost_dur >= 1.5
                                    and (now_mono - self._last_costmap_clear_mono) >= 5.0
                                ):
                                    self._last_costmap_clear_mono = now_mono
                                    should_clear_costmap = True
                                elif (
                                    atlas_fix >= 0.35
                                    and (now_mono - self._last_costmap_clear_mono) >= 4.0
                                ):
                                    # Large global atlas snap absorbed by map->odom; refresh global costmap only
                                    self._last_costmap_clear_mono = now_mono
                                    should_clear_costmap = True
                                    clear_global_only = True
                            else:
                                # Freeze last good TF pose and zero twist while tracker is weak/drifted
                                self._vx = 0.0
                                self._vy = 0.0
                                self._wz = 0.0
                                if self._lost_since_mono is None:
                                    self._lost_since_mono = now_mono
                            self._inlier_ratio = hit_ratio
                            self._rmse_m = max(0.01, (1.0 - hit_ratio) * 0.12)
                            self._matched = matched_cnt
                            self._status_msg = (
                                "tracking"
                                if good
                                else (
                                    f"tilted(r={math.degrees(broll):.0f},p={math.degrees(bpitch):.0f})"
                                    if not upright_ok
                                    else f"weak(state={state_code},hit={hit_ratio:.2f})"
                                )
                            )

                        if should_clear_costmap:
                            self._request_costmap_clear(global_only=clear_global_only)
                        if good:
                            self._publish_obstacles_from_livox(pts, m_livox)

                    stop_reader.set()
                except Exception as exc:
                    err_desc = f"{type(exc).__name__}: {exc}" if str(exc) else type(exc).__name__
                    self.get_logger().warn(f"AS2 live stream reconnect in 2s ({err_desc})")
                    with self._lock:
                        self._relocalized = False
                        self._status_msg = f"disconnected:{err_desc}"
                finally:
                    if proc is not None:
                        try:
                            proc.kill()
                            proc.wait(timeout=2)
                        except Exception:
                            pass
                    if sock is not None:
                        try:
                            sock.close()
                        except Exception:
                            pass
                self._stop_event.wait(2.0)

    def _request_costmap_clear(self, *, global_only: bool = False) -> None:
        req = ClearEntireCostmap.Request()
        targets = (("global", self._clear_global_cli),) if global_only else (
            ("local", self._clear_local_cli),
            ("global", self._clear_global_cli),
        )
        for name, cli in targets:
            try:
                if cli.service_is_ready():
                    cli.call_async(req)
            except Exception as exc:
                self.get_logger().warn(f"Clear {name} costmap call failed: {exc}")
        scope = "global" if global_only else "local+global"
        self.get_logger().info(f"Requested Nav2 {scope} costmap clear after AS2 pose update")

    def _depth_udp_loop(self) -> None:
        sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        try:
            sock.bind(("0.0.0.0", int(self.pc2_depth_port)))
            sock.settimeout(0.5)
            self.get_logger().info(f"Listening for D435i depth obstacle stream on UDP :{self.pc2_depth_port}")
        except Exception as exc:
            self.get_logger().warn(f"D435i UDP bind on :{self.pc2_depth_port} failed ({exc}); front blind-cone stays NaN-masked")
            sock.close()
            return
        try:
            while not self._stop_event.is_set() and rclpy.ok():
                try:
                    pkt, _addr = sock.recvfrom(65535)
                except socket.timeout:
                    continue
                except Exception:
                    continue
                parsed = _unpack_depth_udp(pkt)
                if parsed is None:
                    continue
                _stamp_s, pts = parsed
                now_m = time.monotonic()
                log_online = False
                with self._depth_lock:
                    self._d435_pts = pts
                    self._d435_recv_mono = now_m
                    if not self._d435_online_logged:
                        self._d435_online_logged = True
                        log_online = True
                if log_online:
                    self.get_logger().info(
                        f"D435i front depth stream active ({len(pts)} pts/frame) — fusing into MID-360 +/-{self._mid360_blind_half_deg:.0f}deg blind cone"
                    )
        finally:
            try:
                sock.close()
            except Exception:
                pass

    def _publish_obstacles_from_livox(self, pts_livox: np.ndarray, m_livox: Optional[np.ndarray]) -> None:
        stamp = self.get_clock().now().to_msg()
        now_mono = time.monotonic()
        # Keep full filtered MID-360 obstacle cloud for lossless 360-deg scan projection
        obs_livox, _ = livox_points_to_base_obstacles(pts_livox, map_livox=m_livox, max_points=20000)

        # Fuse fresh D435i front depth points (projected via live 6-DoF gravity-leveled m_livox @ T_livox_d435)
        d435_pts: Optional[np.ndarray] = None
        with self._depth_lock:
            if self._d435_pts is not None and (now_mono - self._d435_recv_mono) <= 0.65:
                d435_pts = self._d435_pts

        clear_ranges: Optional[np.ndarray] = None
        obs_d435 = np.empty((0, 3), dtype=np.float32)
        if d435_pts is not None:
            obs_d435, clear_ranges = d435_points_to_base_obstacles_and_clear(
                d435_pts,
                map_livox=m_livox,
                pitch_offset_rad=self._d435_pitch_offset_rad,
                min_height_m=0.22,
                max_height_m=1.65,
                min_range_m=0.35,
                max_range_m=3.50,
                num_beams=720,
            )

        if len(obs_livox) > 0 and len(obs_d435) > 0:
            obs_full = np.vstack([obs_livox, obs_d435])
        elif len(obs_d435) > 0:
            obs_full = obs_d435
        else:
            obs_full = obs_livox

        front_m = compute_front_obstacle_m(obs_full)
        rear_m = compute_rear_obstacle_m(obs_full)
        scan_ranges = obstacles_to_laserscan_ranges(
            obs_full,
            num_beams=720,
            min_range_m=0.38,
            max_range_m=10.0,
            min_support_pts=3,
            blind_front_half_angle_deg=self._mid360_blind_half_deg,
            clear_ranges_override=clear_ranges,
        )
        self._obs_scan_pub.publish(_make_laserscan(stamp, "base_link", scan_ranges, min_range=0.38, max_range=10.0))
        obs_pub = obs_full[:: max(1, len(obs_full) // 3200)][:3200] if len(obs_full) > 3200 else obs_full
        self._obs_cloud_pub.publish(_make_pointcloud2(stamp, "base_link", obs_pub))
        self._front_obs_pub.publish(Float32(data=float(front_m) if front_m is not None else -1.0))
        self._rear_obs_pub.publish(Float32(data=float(rear_m) if rear_m is not None else -1.0))

        if m_livox is not None and (now_mono - self._last_cloud_pub_mono) >= 0.20 and len(pts_livox) > 0:
            self._last_cloud_pub_mono = now_mono
            sub = np.asarray(pts_livox[:: max(1, len(pts_livox) // 900), :3], dtype=np.float32)
            r_ml = m_livox[:3, :3].astype(np.float32)
            t_ml = m_livox[:3, 3].astype(np.float32)
            world_pts = sub @ r_ml.T + t_ml
            self._world_cloud_pub.publish(_make_pointcloud2(stamp, "map", world_pts))

    def destroy_node(self) -> bool:
        self._stop_event.set()
        return super().destroy_node()


def main(args: Optional[List[str]] = None) -> None:
    rclpy.init(args=args)
    node = G1As2LocalizerNode()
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
