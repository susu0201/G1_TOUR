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
from sensor_msgs.msg import PointCloud2, PointField
from std_msgs.msg import Float32, String
from tf2_ros import TransformBroadcaster

from g1_tour_bridge.g1_kinematics import (
    livox_points_to_base_obstacles,
    map_livox_from_2d_pose,
    map_pelvis_from_map_livox,
    quat_from_rpy,
)

PACK_STRUCT = struct.Struct("<dddii")
META_STRUCT = struct.Struct("<ddddddd")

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

        self.declare_parameter("mode", "sim")
        self.declare_parameter("pc2_host", "192.168.1.50")
        self.declare_parameter("pc2_sensor_port", 19521)
        self.declare_parameter("as2_tracker_bin", "/home/swf/ROBOT/from_4090/g1-nav2-20261218/tracker")
        self.declare_parameter("as2_planes_file", "/home/swf/ROBOT/from_4090/g1-nav2-20261218/planes")
        self.declare_parameter("as2_map_pcd", "/home/swf/ROBOT/from_4090/robot_console_data/maps/explore_1201_0551/map.pcd")
        self.declare_parameter("as2_reg_dir", "/home/swf/ROBOT/g1_nav/workstation")
        self.declare_parameter("prior_map_path", "/home/swf/ROBOT/g1_tour_guide/config/scenes/floor_18f/maps/18F_edit/cloud.npy")
        # Default verified free-space start inside Room 1801 on 18F_edit
        self.declare_parameter("init_x", 0.467)
        self.declare_parameter("init_y", -0.727)
        self.declare_parameter("init_yaw", 0.0)

        self.mode = str(self.get_parameter("mode").value or "sim").strip().lower()
        self.pc2_host = str(self.get_parameter("pc2_host").value or "192.168.1.50").strip()
        self.pc2_sensor_port = int(self.get_parameter("pc2_sensor_port").value)
        self.as2_tracker_bin = str(self.get_parameter("as2_tracker_bin").value)
        self.as2_planes_file = str(self.get_parameter("as2_planes_file").value)
        self.as2_map_pcd = str(self.get_parameter("as2_map_pcd").value)
        self.as2_reg_dir = str(self.get_parameter("as2_reg_dir").value)
        self._prior_map_path = str(self.get_parameter("prior_map_path").value)

        self._lock = threading.Lock()
        self._pose_x = float(self.get_parameter("init_x").value)
        self._pose_y = float(self.get_parameter("init_y").value)
        self._pose_z = 0.0
        self._pose_roll = 0.0
        self._pose_pitch = 0.0
        self._pose_yaw = float(self.get_parameter("init_yaw").value)
        self._vx = 0.0
        self._vy = 0.0
        self._wz = 0.0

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
        self._reseed_event = threading.Event()
        self._global_reloc_event = threading.Event()
        self._pending_seed_matrix: Optional[np.ndarray] = None
        self._stop_event = threading.Event()
        self._last_cloud_pub_mono = 0.0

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
        self._world_cloud_pub = self.create_publisher(PointCloud2, "/cloud_registered", be_qos)
        self._front_obs_pub = self.create_publisher(Float32, "/g1/front_obstacle_m", 10)
        self._clear_local_cli = self.create_client(ClearEntireCostmap, "/local_costmap/clear_entirely_local_costmap")
        self._clear_global_cli = self.create_client(ClearEntireCostmap, "/global_costmap/clear_entirely_global_costmap")

        self.create_subscription(PoseWithCovarianceStamped, "/initialpose", self._on_initialpose, 5)
        self.create_subscription(String, "/slam/load_prior_map", self._on_load_prior_map, 5)
        self.create_subscription(String, "/slam/trigger_global_reloc", self._on_trigger_global_reloc, 5)
        self.create_subscription(Twist, "/g1/cmd_vel_applied", self._on_sim_cmd_vel, 10)
        self.create_subscription(String, "/g1/sim_obstacle", self._on_sim_obstacle, 10)

        self.create_timer(0.05, self._tick_pose_20hz)
        self.create_timer(0.50, self._tick_reloc_status_2hz)
        if self.mode == "sim":
            self.create_timer(0.10, self._tick_sim_obstacles_10hz)
        else:
            self._live_thread = threading.Thread(target=self._live_loop, daemon=True)
            self._live_thread.start()

        self.get_logger().info(
            f"g1_as2_localizer started (mode={self.mode}, init=({self._pose_x:.3f}, {self._pose_y:.3f}, {self._pose_yaw:.3f}))"
        )

    def _on_load_prior_map(self, msg: String) -> None:
        raw = str(msg.data or "").strip()
        if not raw:
            return
        try:
            data = json.loads(raw)
            mp = str(data.get("map_path") or data.get("path") or raw).strip()
        except Exception:
            mp = raw
        if mp:
            with self._lock:
                self._prior_map_path = mp
            self.get_logger().info(f"Synced active prior_map_path -> {mp}")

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
            if self.mode == "sim":
                self._relocalized = True
                self._status_msg = "sim_initialpose"
            else:
                self._pending_seed_matrix = map_livox_from_2d_pose(x, y, yaw)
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
                    vx, vy, wz = self._cmd_vx, self._cmd_vy, self._cmd_wz
                else:
                    vx, vy, wz = 0.0, 0.0, 0.0
                c, s = math.cos(self._pose_yaw), math.sin(self._pose_yaw)
                self._pose_x += (vx * c - vy * s) * dt
                self._pose_y += (vx * s + vy * c) * dt
                self._pose_yaw = math.atan2(math.sin(self._pose_yaw + wz * dt), math.cos(self._pose_yaw + wz * dt))
                self._vx, self._vy, self._wz = vx, vy, wz

            x, y, z = self._pose_x, self._pose_y, self._pose_z
            roll, pitch, yaw = self._pose_roll, self._pose_pitch, self._pose_yaw
            vx, vy, wz = self._vx, self._vy, self._wz
            reloc = self._relocalized if self.mode == "sim" else (
                self._relocalized and (now_mono - self._last_tracker_mono) <= 1.5
            )

        stamp = self.get_clock().now().to_msg()
        qx, qy, qz, qw = quat_from_rpy(0.0, 0.0, yaw)

        # Broadcast map -> odom (identity) and odom -> base_link (2D planar upright pose for Nav2)
        t_mo = TransformStamped()
        t_mo.header.stamp = stamp
        t_mo.header.frame_id = "map"
        t_mo.child_frame_id = "odom"
        t_mo.transform.rotation.w = 1.0

        t_ob = TransformStamped()
        t_ob.header.stamp = stamp
        t_ob.header.frame_id = "odom"
        t_ob.child_frame_id = "base_link"
        t_ob.transform.translation.x = x
        t_ob.transform.translation.y = y
        t_ob.transform.translation.z = 0.0
        t_ob.transform.rotation.x = qx
        t_ob.transform.rotation.y = qy
        t_ob.transform.rotation.z = qz
        t_ob.transform.rotation.w = qw
        self._tf_broadcaster.sendTransform([t_mo, t_ob])

        if reloc or self.mode == "sim":
            odom = Odometry()
            odom.header.stamp = stamp
            odom.header.frame_id = "map"
            odom.child_frame_id = "base_link"
            odom.pose.pose.position.x = x
            odom.pose.pose.position.y = y
            odom.pose.pose.position.z = z
            odom.pose.pose.orientation.x = qx
            odom.pose.pose.orientation.y = qy
            odom.pose.pose.orientation.z = qz
            odom.pose.pose.orientation.w = qw
            odom.twist.twist.linear.x = vx
            odom.twist.twist.linear.y = vy
            odom.twist.twist.angular.z = wz
            self._odom_pub.publish(odom)

    def _tick_reloc_status_2hz(self) -> None:
        now_mono = time.monotonic()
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
                "mode": "prior_reloc",
                "state": "localized" if loc_ok else "relocalizing",
                "detail": self._status_msg,
            }
        self._reloc_pub.publish(String(data=json.dumps(payload, ensure_ascii=False)))

    def _tick_sim_obstacles_10hz(self) -> None:
        with self._lock:
            rx, ry, ryaw = self._pose_x, self._pose_y, self._pose_yaw
            obs_list = list(self._sim_obstacles)

        stamp = self.get_clock().now().to_msg()
        if not obs_list:
            self._obs_cloud_pub.publish(_make_pointcloud2(stamp, "base_link", np.empty((0, 3), dtype=np.float32)))
            self._front_obs_pub.publish(Float32(data=-1.0))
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
        if pts_world:
            self._world_cloud_pub.publish(_make_pointcloud2(stamp, "map", np.asarray(pts_world, dtype=np.float32)))

        front_m = -1.0
        if len(arr_base) > 0:
            fwd = (arr_base[:, 0] >= 0.30) & (arr_base[:, 0] <= 2.20) & (np.abs(arr_base[:, 1]) <= 0.34)
            if np.any(fwd):
                front_m = float(np.percentile(arr_base[fwd, 0], 10))
        self._front_obs_pub.publish(Float32(data=front_m))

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
    def _count_warmup_imu(frames: List[Any], t0: float) -> int:
        cnt = 0
        for item in frames:
            imu = item[3]
            if len(imu) > 0:
                t_rel = imu[:, 0] - t0
                cnt += int(np.count_nonzero((t_rel >= 0.5) & (t_rel < 9.0)))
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
            reg.prepare(map_pcd.read_bytes())
            ts = np.array([f[2] for f in frames], dtype=np.float64)
            ts = ts - ts[0]  # Normalize window to start at t=0.0 so retries match [0.4..6.8] windows
            pts_list = [f[4][:, :3] for f in frames]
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

    def _spawn_tracker(self, workdir: Path, seed_matrix: np.ndarray) -> subprocess.Popen:
        # The compiled AS2 tracker binary opens /home/swf/g1-nav2-20261218/planes directly
        expected_planes = Path("/home/swf/g1-nav2-20261218/planes")
        if not expected_planes.exists():
            expected_planes.parent.mkdir(parents=True, exist_ok=True)
            expected_planes.symlink_to(self.as2_planes_file)
        seed_file = workdir / "seed.txt"
        np.savetxt(seed_file, seed_matrix, fmt="%.12f")
        return subprocess.Popen(
            [self.as2_tracker_bin, str(seed_file)],
            cwd=str(workdir),
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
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
            (workdir / "planes").symlink_to(self.as2_planes_file)

            while not self._stop_event.is_set() and rclpy.ok():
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
                                if not (0 <= m_imu <= 2000 and 10 <= n_pts <= 15000):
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

                    # Collect a clean >=9.3s warmup buffer (>=1250 IMU samples in [0.5, 9.0))
                    # so both registration.register() and C++ tracker gyro-bias init always succeed.
                    warmup_buf: List[Any] = []
                    seed_matrix: Optional[np.ndarray] = None
                    with self._lock:
                        if self._pending_seed_matrix is not None:
                            seed_matrix = self._pending_seed_matrix.copy()
                            self._pending_seed_matrix = None

                    while not self._stop_event.is_set():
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
                        imu_ok = (len(warmup_buf) >= 92 and span >= 9.3 and self._count_warmup_imu(warmup_buf, t0_cand) >= 1250)
                        if seed_matrix is not None and imu_ok:
                            break
                        if seed_matrix is None and imu_ok:
                            with self._lock:
                                self._status_msg = "running_global_registration"
                            seed_matrix = self._run_global_registration(warmup_buf)
                            if seed_matrix is not None:
                                break
                            # Keep recent ~3s tail; span will cleanly rebuild to >=9.3s before next retry
                            warmup_buf = warmup_buf[-30:]

                    if seed_matrix is None:
                        stop_reader.set()
                        continue

                    tracker_t0 = warmup_buf[0][2] - 0.05
                    proc = self._spawn_tracker(workdir, seed_matrix)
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
                    while not self._stop_event.is_set() and rclpy.ok():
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
                            if len(ring_buf) >= 92 and (ring_buf[-1][1] - cand_t0) >= 9.3 and self._count_warmup_imu(ring_buf, cand_t0) >= 1250:
                                if proc is not None:
                                    proc.kill()
                                    proc.wait(timeout=2)
                                tracker_t0 = cand_t0
                                proc = self._spawn_tracker(workdir, new_seed)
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
                        matched_cnt = int(vals[19])

                        m_livox = np.eye(4, dtype=np.float64)
                        m_livox[:3, 3] = (x_l, y_l, z_l)
                        m_livox[:3, :3] = Rotation.from_quat([qx_l, qy_l, qz_l, qw_l]).as_matrix()
                        bx, by, bz, broll, bpitch, byaw = map_pelvis_from_map_livox(m_livox)

                        vx_est, wz_est = 0.0, 0.0
                        if prev_pose is not None:
                            dt = stamp_t - prev_pose[0]
                            if 0.01 < dt < 0.5:
                                dx, dy = bx - prev_pose[1], by - prev_pose[2]
                                vx_est = (dx * math.cos(byaw) + dy * math.sin(byaw)) / dt
                                wz_est = math.remainder(byaw - prev_pose[3], math.tau) / dt
                        prev_pose = (stamp_t, bx, by, byaw)

                        good = (
                            (state_code in (1, 2) and hit_ratio >= 0.50 and matched_cnt >= 45)
                            or (hit_ratio >= 0.70 and matched_cnt >= 120)
                        )
                        now_mono = time.monotonic()
                        became_localized = False
                        with self._lock:
                            was_reloc = self._relocalized
                            self._pose_x = bx
                            self._pose_y = by
                            self._pose_z = bz
                            self._pose_roll = broll
                            self._pose_pitch = bpitch
                            self._pose_yaw = byaw
                            self._vx = 0.45 * vx_est + 0.55 * self._vx
                            self._vy = 0.0
                            self._wz = 0.45 * wz_est + 0.55 * self._wz
                            self._relocalized = good
                            if good:
                                self._last_tracker_mono = now_mono
                                if not was_reloc:
                                    became_localized = True
                            self._inlier_ratio = hit_ratio
                            self._rmse_m = max(0.01, (1.0 - hit_ratio) * 0.12)
                            self._matched = matched_cnt
                            self._status_msg = "tracking" if good else f"weak(state={state_code},hit={hit_ratio:.2f})"

                        if became_localized:
                            self._request_costmap_clear()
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

    def _request_costmap_clear(self) -> None:
        req = ClearEntireCostmap.Request()
        for name, cli in (("local", self._clear_local_cli), ("global", self._clear_global_cli)):
            try:
                if cli.service_is_ready():
                    cli.call_async(req)
            except Exception as exc:
                self.get_logger().warn(f"Clear {name} costmap call failed: {exc}")
        self.get_logger().info("Requested Nav2 local+global costmap clear after AS2 relocalization")

    def _publish_obstacles_from_livox(self, pts_livox: np.ndarray, m_livox: Optional[np.ndarray]) -> None:
        stamp = self.get_clock().now().to_msg()
        obs_base, front_m = livox_points_to_base_obstacles(pts_livox, map_livox=m_livox)
        self._obs_cloud_pub.publish(_make_pointcloud2(stamp, "base_link", obs_base))
        self._front_obs_pub.publish(Float32(data=float(front_m) if front_m is not None else -1.0))

        now_mono = time.monotonic()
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
