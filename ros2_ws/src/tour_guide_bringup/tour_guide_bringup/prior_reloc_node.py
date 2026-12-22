"""Self-contained ROS 2 Humble prior_reloc node publishing map -> odom TF & /slam/localized_odom.

Ported cleanly from openloong_final/src/openloong_bringup/openloong_bringup/prior_reloc_node.py
with zero external common-library dependencies and native support for X2 FAST-LIO2 topics.
"""

from __future__ import annotations

from collections import deque
import json
import math
from pathlib import Path
import threading
import time
from typing import Optional

from geometry_msgs.msg import PoseWithCovarianceStamped, TransformStamped
from nav_msgs.msg import Odometry
import numpy as np
import rclpy
from rclpy.callback_groups import MutuallyExclusiveCallbackGroup, ReentrantCallbackGroup
from rclpy.executors import ExternalShutdownException, MultiThreadedExecutor
from rclpy.node import Node
from rclpy.qos import DurabilityPolicy, HistoryPolicy, QoSProfile, ReliabilityPolicy
from scipy.spatial import cKDTree
from sensor_msgs.msg import PointCloud2
from std_msgs.msg import String
from tf2_ros import TransformBroadcaster

from tour_guide_bringup.prior_reloc import (
    GlobalRelocIndex,
    load_prior_map,
    make_se3_xy_yaw,
    relocalize_coarse_to_fine,
    relocalize_global_2d_3d,
    se3_to_xyzyaw,
    trimmed_icp_se3,
    voxel_downsample,
)


def _quat_to_yaw_rad(x: float, y: float, z: float, w: float) -> float:
    return math.atan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z))


def _wrap_angle_rad(angle: float) -> float:
    return (float(angle) + math.pi) % (2.0 * math.pi) - math.pi


def _pose_delta_xy_yaw(T_a: np.ndarray, T_b: np.ndarray) -> tuple[float, float]:
    ax, ay, _az, ayaw = se3_to_xyzyaw(T_a)
    bx, by, _bz, byaw = se3_to_xyzyaw(T_b)
    return (math.hypot(bx - ax, by - ay), abs(_wrap_angle_rad(byaw - ayaw)))


def _blend_se3(T_old: np.ndarray, T_new: np.ndarray, alpha: float = 0.35) -> np.ndarray:
    """Smooth XY/Z/yaw SE(3) update while snapping directly when alpha >= 1.0."""
    a = max(0.0, min(1.0, float(alpha)))
    if a >= 1.0:
        return np.array(T_new, dtype=np.float64, copy=True)
    ox, oy, oz, oyaw = se3_to_xyzyaw(T_old)
    nx, ny, nz, nyaw = se3_to_xyzyaw(T_new)
    dyaw = _wrap_angle_rad(nyaw - oyaw)
    return make_se3_xy_yaw(
        ox + a * (nx - ox),
        oy + a * (ny - oy),
        oz + a * (nz - oz),
        _wrap_angle_rad(oyaw + a * dyaw),
    )


def _pc2_xyz(msg: PointCloud2) -> np.ndarray:
    n_pts = int(getattr(msg, "width", 0)) * int(getattr(msg, "height", 1))
    step = int(getattr(msg, "point_step", 0))
    if n_pts <= 0 or step < 12 or not msg.data:
        return np.zeros((0, 3), dtype=np.float64)
    offsets = {}
    for f in msg.fields:
        if f.name in ("x", "y", "z") and int(getattr(f, "datatype", 0)) == 7:
            offsets[f.name] = int(f.offset)
    if len(offsets) != 3:
        return np.zeros((0, 3), dtype=np.float64)
    endian = ">" if bool(getattr(msg, "is_bigendian", False)) else "<"
    dtype = np.dtype(
        {
            "names": ["x", "y", "z"],
            "formats": [f"{endian}f4", f"{endian}f4", f"{endian}f4"],
            "offsets": [offsets["x"], offsets["y"], offsets["z"]],
            "itemsize": step,
        }
    )
    raw = memoryview(msg.data)
    usable = min(n_pts, len(raw) // step)
    if usable <= 0:
        return np.zeros((0, 3), dtype=np.float64)
    structured = np.frombuffer(raw[: usable * step], dtype=dtype, count=usable)
    xyz = np.column_stack((structured["x"], structured["y"], structured["z"])).astype(np.float64)
    return xyz[np.isfinite(xyz).all(axis=1)]


class PriorRelocNode(Node):
    def __init__(self) -> None:
        super().__init__("prior_reloc_node")
        self.declare_parameter("prior_map_path", "")
        self.declare_parameter("scan_topic", "/cloud_registered")
        self.declare_parameter("odom_topic", "/Odometry")
        self.declare_parameter("min_inlier_ratio", 0.55)
        self.declare_parameter("max_rmse_m", 0.18)
        self.declare_parameter("reloc_period_s", 2.0)

        raw_map_path = str(self.get_parameter("prior_map_path").value or "").strip()
        scan_topic = str(self.get_parameter("scan_topic").value or "/cloud_registered").strip()
        odom_topic = str(self.get_parameter("odom_topic").value or "/Odometry").strip()
        self.min_inlier_ratio = float(self.get_parameter("min_inlier_ratio").value)
        self.max_rmse_m = float(self.get_parameter("max_rmse_m").value)
        self.reloc_period_s = float(self.get_parameter("reloc_period_s").value)

        self.T_map_from_odom = np.eye(4, dtype=np.float64)
        self.latest_scan: Optional[np.ndarray] = None
        self._scan_ts = -1e9
        self._scan_window: deque[np.ndarray] = deque(maxlen=6)
        self.latest_odom_xyz_yaw = (0.0, 0.0, 0.0, 0.0)
        self._last_icp_t = 0.0
        self._last_warn_t = 0.0
        self._force_coarse = True
        self._reloc_mode: str = "global"
        self._consecutive_track_failures: int = 0
        self._max_track_failures: int = 5
        self._pending_jump_T: Optional[np.ndarray] = None
        self._map_path_str = raw_map_path
        self._icp_lock = threading.Lock()
        self._state_lock = threading.RLock()
        self._map_generation: int = 0
        self._initpose_generation: int = 0
        self._last_status = {
            "relocalized": False,
            "mode": "global",
            "inlier_ratio": 0.0,
            "rmse_m": 99.0,
            "matched": 0,
            "map_path": raw_map_path,
        }

        self.map_pts: Optional[np.ndarray] = None
        self.map_tree: Optional[cKDTree] = None
        self.global_index: Optional[GlobalRelocIndex] = None
        if raw_map_path:
            map_path = Path(raw_map_path)
            if map_path.is_file():
                try:
                    pts_loaded = load_prior_map(map_path)
                    if len(pts_loaded) > 120_000:
                        pts_loaded = voxel_downsample(pts_loaded, voxel_size=0.10)
                    self.map_pts = pts_loaded
                    if len(self.map_pts) >= 20:
                        self.map_tree = cKDTree(self.map_pts)
                        self.global_index = GlobalRelocIndex(self.map_pts)
                except Exception as exc:
                    self.get_logger().error(f"prior_reloc_node failed loading {map_path}: {exc}")
            else:
                self._last_status["reason"] = "missing_map"
                self.get_logger().warn(f"prior_reloc_node map file missing: {map_path}; keeping identity map->odom")

        sensor_qos = QoSProfile(
            depth=5,
            history=HistoryPolicy.KEEP_LAST,
            reliability=ReliabilityPolicy.BEST_EFFORT,
            durability=DurabilityPolicy.VOLATILE,
        )
        self._fast_cb_group = MutuallyExclusiveCallbackGroup()
        self._icp_cb_group = ReentrantCallbackGroup()

        self.create_subscription(PointCloud2, scan_topic, self._scan_cb, sensor_qos, callback_group=self._fast_cb_group)
        self.create_subscription(Odometry, odom_topic, self._odom_cb, sensor_qos, callback_group=self._fast_cb_group)
        self.create_subscription(PoseWithCovarianceStamped, "/initialpose", self._initpose_cb, 5, callback_group=self._fast_cb_group)
        self.create_subscription(String, "/slam/load_prior_map", self._load_map_cb, 5, callback_group=self._fast_cb_group)
        self.create_subscription(String, "/slam/trigger_global_reloc", self._trigger_global_reloc_cb, 5, callback_group=self._fast_cb_group)

        self.tf_broadcaster = TransformBroadcaster(self)
        self.map_to_odom_pub = self.create_publisher(TransformStamped, "/slam/map_to_odom", 10)
        self.localized_odom_pub = self.create_publisher(Odometry, "/slam/localized_odom", 10)
        self.status_pub = self.create_publisher(String, "/slam/reloc_status", 5)

        self.create_timer(0.10, self._tf_timer_cb, callback_group=self._fast_cb_group)
        self.create_timer(0.50, self._icp_timer_cb, callback_group=self._icp_cb_group)
        n_pts = len(self.map_pts) if self.map_pts is not None else 0
        self.get_logger().info(
            f"prior_reloc_node ready (map={raw_map_path or 'none'}, pts={n_pts}, scan={scan_topic}, odom={odom_topic})"
        )

    def _localized(self) -> bool:
        now = time.monotonic()
        max_stale_s = (self._max_track_failures + 1) * self.reloc_period_s + 1.0
        return bool(self._last_status['relocalized'] and not self._force_coarse
                    and now - self._scan_ts < max_stale_s
                    and now - self._last_icp_t < max_stale_s)

    def _odom_cb(self, msg: Odometry) -> None:
        p = msg.pose.pose.position
        q = msg.pose.pose.orientation
        yaw = _quat_to_yaw_rad(q.x, q.y, q.z, q.w)
        self.latest_odom_xyz_yaw = (float(p.x), float(p.y), float(p.z), yaw)
        if not self._localized():
            return

        T_odom_from_base = make_se3_xy_yaw(float(p.x), float(p.y), float(p.z), yaw)
        T_map_from_base = self.T_map_from_odom @ T_odom_from_base
        mx, my, mz, myaw = se3_to_xyzyaw(T_map_from_base)

        loc_msg = Odometry()
        loc_msg.header.stamp = msg.header.stamp
        loc_msg.header.frame_id = "map"
        loc_msg.child_frame_id = msg.child_frame_id or "base_link"
        loc_msg.pose.pose.position.x = mx
        loc_msg.pose.pose.position.y = my
        loc_msg.pose.pose.position.z = mz
        loc_msg.pose.pose.orientation.x = 0.0
        loc_msg.pose.pose.orientation.y = 0.0
        loc_msg.pose.pose.orientation.z = math.sin(0.5 * myaw)
        loc_msg.pose.pose.orientation.w = math.cos(0.5 * myaw)
        loc_msg.twist = msg.twist
        self.localized_odom_pub.publish(loc_msg)

    def _scan_cb(self, msg: PointCloud2) -> None:
        pts = _pc2_xyz(msg)
        if len(pts) >= 20:
            with self._state_lock:
                self.latest_scan = pts
                self._scan_ts = time.monotonic()
                self._scan_window.append(pts)

    def _trigger_global_reloc_cb(self, _msg: String) -> None:
        with self._state_lock:
            self._initpose_generation += 1
            self._reloc_mode = "global"
            self._force_coarse = True
            self._last_icp_t = 0.0
        self.get_logger().info("/slam/trigger_global_reloc received -> scheduling 360 global relocalization")

    def _initpose_cb(self, msg: PoseWithCovarianceStamped) -> None:
        p = msg.pose.pose.position
        q = msg.pose.pose.orientation
        yaw_map = _quat_to_yaw_rad(q.x, q.y, q.z, q.w)
        with self._state_lock:
            pz = float(p.z)
            if abs(pz) < 1e-4 and self.global_index is not None and hasattr(self.global_index, "ground_z_at"):
                local_gz = float(self.global_index.ground_z_at(p.x, p.y))
                scan_floor_z = float(np.percentile(self.latest_scan[:, 2], 5)) if (self.latest_scan is not None and len(self.latest_scan) >= 20) else 0.0
                pz = float(self.latest_odom_xyz_yaw[2]) + local_gz - scan_floor_z
            T_map_from_base = make_se3_xy_yaw(p.x, p.y, pz, yaw_map)
            T_odom_from_base = make_se3_xy_yaw(*self.latest_odom_xyz_yaw)
            self.T_map_from_odom = T_map_from_base @ np.linalg.inv(T_odom_from_base)
            self._initpose_generation += 1
            self._reloc_mode = "local_init"
            self._force_coarse = True
            self._last_icp_t = 0.0
        self.get_logger().info(
            f"/initialpose -> reset local_init map->odom guess ({p.x:.2f}, {p.y:.2f}, {math.degrees(yaw_map):.1f}deg)"
        )

    def _load_map_cb(self, msg: String) -> None:
        path = Path(str(msg.data or "").strip())
        if not path.is_file():
            self.get_logger().warn(f"/slam/load_prior_map: file not found: {path}")
            return
        try:
            pts = load_prior_map(path)
            if len(pts) > 120_000:
                pts = voxel_downsample(pts, voxel_size=0.10)
            tree = cKDTree(pts) if len(pts) >= 20 else None
            g_idx = GlobalRelocIndex(pts) if len(pts) >= 20 else None
            with self._state_lock:
                self.map_pts = pts
                self.map_tree = tree
                self.global_index = g_idx
                self._map_path_str = str(path)
                self._map_generation += 1
                self._reloc_mode = "global"
                self._force_coarse = True
                self._last_icp_t = 0.0
                self._last_status["relocalized"] = False
            self.get_logger().info(f"/slam/load_prior_map loaded {path} ({len(pts)} pts, gen={self._map_generation}), triggering 360 global reloc")
        except Exception as exc:
            self.get_logger().error(f"/slam/load_prior_map failed ({path}): {exc}")

    def _tf_timer_cb(self) -> None:
        if not self._localized():
            return
        tx, ty, tz, tyaw = se3_to_xyzyaw(self.T_map_from_odom)
        tf = TransformStamped()
        tf.header.stamp = self.get_clock().now().to_msg()
        tf.header.frame_id = "map"
        tf.child_frame_id = "odom"
        tf.transform.translation.x = tx
        tf.transform.translation.y = ty
        tf.transform.translation.z = tz
        tf.transform.rotation.z = math.sin(0.5 * tyaw)
        tf.transform.rotation.w = math.cos(0.5 * tyaw)
        self.tf_broadcaster.sendTransform(tf)
        self.map_to_odom_pub.publish(tf)

    def _icp_timer_cb(self) -> None:
        if not self._icp_lock.acquire(blocking=False):
            return
        try:
            with self._state_lock:
                map_pts = self.map_pts
                map_tree = self.map_tree
                global_index = self.global_index
                map_gen = self._map_generation
                pose_gen = self._initpose_generation
                latest_scan = self.latest_scan
                scan_ts = self._scan_ts
                scan_win = list(self._scan_window)
                odom_xyzyaw = self.latest_odom_xyz_yaw
                T_cur = np.array(self.T_map_from_odom, dtype=np.float64, copy=True)
                mode_used = self._reloc_mode or ("global" if self._force_coarse else "track")
                map_path_str = self._map_path_str
                last_icp_t = self._last_icp_t

            if map_pts is None or map_tree is None:
                msg = String()
                msg.data = json.dumps({**self._last_status, "ts": round(time.time(), 3)})
                self.status_pub.publish(msg)
                return
            now = time.monotonic()
            if latest_scan is None or now - scan_ts >= 1.0:
                self._last_status["relocalized"] = False
                return
            if (now - last_icp_t) < self.reloc_period_s:
                return

            t0 = time.monotonic()
            if mode_used in ("local_init", "global"):
                guess = se3_to_xyzyaw(T_cur)
                stacked = (
                    voxel_downsample(np.vstack(scan_win), voxel_size=0.08)
                    if len(scan_win) >= 2
                    else latest_scan
                )
                if mode_used == "local_init":
                    res = relocalize_global_2d_3d(
                        stacked,
                        map_pts,
                        guess,
                        map_tree=map_tree,
                        global_index=global_index,
                        pivot_odom_xyz=odom_xyzyaw[:3],
                        odom_yaw_rad=odom_xyzyaw[3],
                        local_xy_radius_m=2.5,
                        local_xy_step_m=0.35,
                        yaw_step_deg=8.0,
                        full_map_fallback=False,
                        min_coarse_score=0.45,
                    )
                else:
                    res = relocalize_global_2d_3d(
                        stacked,
                        map_pts,
                        guess,
                        map_tree=map_tree,
                        global_index=global_index,
                        pivot_odom_xyz=odom_xyzyaw[:3],
                        odom_yaw_rad=odom_xyzyaw[3],
                        full_map_fallback=True,
                    )
            else:
                scan_for_track = latest_scan
                if global_index is not None and getattr(global_index, "ground_plane_reliable", False):
                    plane = getattr(global_index, "ground_plane", (0.0, 0.0, 0.0))
                    if math.hypot(plane[0], plane[1]) > 0.008:
                        from .prior_reloc import _rot_z, _tilt_rotation_from_plane

                        _, _, _, t_yaw = se3_to_xyzyaw(T_cur)
                        Rz = _rot_z(t_yaw)
                        R_odom_tilt = Rz.T @ _tilt_rotation_from_plane(plane) @ Rz
                        piv = np.array(odom_xyzyaw[:3], dtype=np.float64)
                        scan_for_track = ((np.asarray(latest_scan, dtype=np.float64)[:, :3] - piv) @ R_odom_tilt.T) + piv
                res = trimmed_icp_se3(scan_for_track, map_pts, T_cur, map_tree=map_tree)

            elapsed_ms = round((time.monotonic() - t0) * 1000.0, 1)
            with self._state_lock:
                self._last_icp_t = time.monotonic()
                if map_gen != self._map_generation or pose_gen != self._initpose_generation:
                    self.get_logger().info(
                        f"Discarding stale {mode_used} reloc result (map_gen={map_gen}/{self._map_generation}, pose_gen={pose_gen}/{self._initpose_generation})"
                    )
                    return

                if mode_used == "local_init":
                    min_inliers = max(self.min_inlier_ratio, 0.62)
                    max_rmse = min(self.max_rmse_m, 0.13)
                elif mode_used == "global":
                    min_inliers = max(self.min_inlier_ratio, 0.72)
                    max_rmse = min(self.max_rmse_m, 0.095)
                else:
                    min_inliers = self.min_inlier_ratio
                    max_rmse = self.max_rmse_m
                accepted = res.converged and res.inlier_ratio >= min_inliers and res.rmse_m <= max_rmse
                status_relocalized = bool(accepted)
                if accepted:
                    if mode_used in ("local_init", "global"):
                        self.T_map_from_odom = res.T_map_from_odom
                        self._reloc_mode = ""
                        self._force_coarse = False
                        self._consecutive_track_failures = 0
                        self._pending_jump_T = None
                        tx, ty, _tz, tyaw = se3_to_xyzyaw(self.T_map_from_odom)
                        self.get_logger().info(
                            f"prior_reloc {mode_used} converged in {elapsed_ms}ms: map->odom=({tx:.2f}, {ty:.2f}, {math.degrees(tyaw):+.1f}deg), "
                            f"inlier={res.inlier_ratio:.3f}, rmse={res.rmse_m:.3f}m"
                        )
                    else:
                        d_xy, d_yaw = _pose_delta_xy_yaw(self.T_map_from_odom, res.T_map_from_odom)
                        if d_xy > 0.55 or d_yaw > math.radians(15.0):
                            if (
                                self._pending_jump_T is not None
                                and _pose_delta_xy_yaw(self._pending_jump_T, res.T_map_from_odom) <= (0.30, math.radians(8.0))
                            ):
                                self.T_map_from_odom = res.T_map_from_odom
                                self._pending_jump_T = None
                                self._consecutive_track_failures = 0
                            else:
                                self._pending_jump_T = res.T_map_from_odom
                                status_relocalized = bool(self._last_status.get("relocalized", False))
                        else:
                            self._pending_jump_T = None
                            self._consecutive_track_failures = 0
                            self.T_map_from_odom = _blend_se3(self.T_map_from_odom, res.T_map_from_odom, alpha=0.35)
                elif mode_used in ("local_init", "global"):
                    if (now - self._last_warn_t) >= 5.0:
                        self._last_warn_t = now
                        self.get_logger().warn(
                            f"prior_reloc {mode_used} searching ({elapsed_ms}ms): inlier={res.inlier_ratio:.3f}, rmse={res.rmse_m:.3f}m"
                        )
                else:
                    self._consecutive_track_failures += 1
                    self._pending_jump_T = None
                    status_relocalized = bool(
                        self._last_status.get("relocalized", False)
                        and self._consecutive_track_failures < self._max_track_failures
                    )

                self._last_status = {
                    "relocalized": status_relocalized,
                    "mode": mode_used,
                    "consecutive_failures": int(self._consecutive_track_failures),
                    "inlier_ratio": round(float(res.inlier_ratio), 3),
                    "rmse_m": round(float(res.rmse_m), 4),
                    "matched": int(res.matched_count),
                    "elapsed_ms": elapsed_ms,
                    "map_generation": int(map_gen),
                    "map_path": map_path_str,
                    "ts": round(time.time(), 3),
                }
                msg = String()
                msg.data = json.dumps(self._last_status)
                self.status_pub.publish(msg)
        finally:
            self._icp_lock.release()


def main(args: Optional[list[str]] = None) -> None:
    rclpy.init(args=args)
    node = PriorRelocNode()
    executor = MultiThreadedExecutor(num_threads=2)
    executor.add_node(node)
    try:
        executor.spin()
    except (KeyboardInterrupt, ExternalShutdownException):
        pass
    except Exception:
        if rclpy.ok():
            raise
    finally:
        try:
            executor.remove_node(node)
            node.destroy_node()
        except (Exception, KeyboardInterrupt):
            pass
        try:
            if rclpy.ok():
                rclpy.shutdown()
        except (Exception, KeyboardInterrupt):
            pass


if __name__ == "__main__":
    main()
