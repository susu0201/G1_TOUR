"""Incremental 3D voxel point cloud manager, chest E1R transform, lightweight odometry & 18F synthetic env."""

from __future__ import annotations

from collections import deque
import json
import math
import struct
import threading
import time
from typing import Any, Callable, Deque, Dict, List, Optional, Tuple

try:
    import numpy as np  # type: ignore
except ImportError:  # pragma: no cover - fallback when host Python lacks numpy
    np = None  # type: ignore

from .grid_costmap import encode_grayscale_png, project_points_to_grid_with_array

KEY_OFF = 1 << 20
KEY_MAX = 1 << 21

# Unified X2 Ultra chest E1R extrinsic constants (imported from authoritative sensor_geometry)
try:
    from agibot_x2_hal.sensor_geometry import CHEST_LIDAR_GROUND_Z_M, CHEST_LIDAR_X_OFFSET_M
except ImportError:  # pragma: no cover
    CHEST_LIDAR_X_OFFSET_M = 0.102633
    CHEST_LIDAR_GROUND_Z_M = 0.98


def rpy_from_quaternion(qx: float, qy: float, qz: float, qw: float) -> Tuple[float, float, float]:
    """Convert unit quaternion (x, y, z, w) to intrinsic ZYX Euler angles (roll, pitch, yaw) in rad."""
    sinr_cosp = 2.0 * (qw * qx + qy * qz)
    cosr_cosp = 1.0 - 2.0 * (qx * qx + qy * qy)
    roll = math.atan2(sinr_cosp, cosr_cosp)

    sinp = 2.0 * (qw * qy - qz * qx)
    if abs(sinp) >= 1.0:
        pitch = math.copysign(math.pi / 2.0, sinp)
    else:
        pitch = math.asin(sinp)

    siny_cosp = 2.0 * (qw * qz + qx * qy)
    cosy_cosp = 1.0 - 2.0 * (qy * qy + qz * qz)
    yaw = math.atan2(siny_cosp, cosy_cosp)
    return roll, pitch, yaw


def transform_points_6dof(
    pts: Any,
    pose_6dof: Tuple[float, float, float, float, float, float],
    *,
    roll_pitch_ref: Tuple[float, float] = (0.0, 0.0),
    level_z: bool = True,
) -> Any:
    """Apply full 6-DoF rigid transform to base-frame points (levelling Z if single-floor mode is active)."""
    if np is None or pts is None or len(pts) == 0:
        return pts
    px, py, pz, roll, pitch, yaw = pose_6dof
    r = float(roll) - float(roll_pitch_ref[0])
    p = float(pitch) - float(roll_pitch_ref[1])
    y = float(yaw)
    cr, sr = math.cos(r), math.sin(r)
    cp, sp = math.cos(p), math.sin(p)
    cy, sy = math.cos(y), math.sin(y)
    # R = Rz(yaw) @ Ry(pitch) @ Rx(roll)
    rot = np.array(
        [
            [cy * cp, cy * sp * sr - sy * cr, cy * sp * cr + sy * sr],
            [sy * cp, sy * sp * sr + cy * cr, sy * sp * cr - cy * sr],
            [-sp, cp * sr, cp * cr],
        ],
        dtype=np.float32,
    )
    out = pts @ rot.T
    out[:, 0] += float(px)
    out[:, 1] += float(py)
    if not level_z:
        out[:, 2] += float(pz)
    return out


class PointBuffer:
    """Grow-on-demand (N, 3) float32 point buffer."""

    def __init__(self, capacity: int = 4096) -> None:
        self.data = np.empty((max(16, int(capacity)), 3), np.float32) if np is not None else []
        self.n = 0

    def append(self, pts: Any) -> None:
        if len(pts) == 0:
            return
        if np is None:
            self.data.extend(pts)  # type: ignore[union-attr]
            self.n = len(self.data)
            return
        need = self.n + len(pts)
        if need > len(self.data):
            grown = np.empty((max(need, 2 * len(self.data)), 3), np.float32)
            grown[: self.n] = self.data[: self.n]
            self.data = grown
        self.data[self.n : need] = pts
        self.n = need


def cloud_xyz(msg: Any) -> Optional[Any]:
    """Decode ROS 2 PointCloud2 message into finite (N, 3) float32 array without copying raw buffer."""
    off = {f.name: int(f.offset) for f in getattr(msg, "fields", ()) if int(getattr(f, "datatype", 0)) == 7}
    if not all(k in off for k in ("x", "y", "z")):
        return None
    w = int(getattr(msg, "width", 0))
    h = int(getattr(msg, "height", 0))
    n = w * h
    if n <= 0:
        return np.empty((0, 3), np.float32)
    point_step = int(getattr(msg, "point_step", 0))
    row_step = int(getattr(msg, "row_step", 0))
    if point_step <= 0 or row_step < w * point_step:
        raise ValueError("Invalid PointCloud2 point_step/row_step")
    fmt = ">f4" if bool(getattr(msg, "is_bigendian", False)) else "<f4"
    dt = np.dtype(
        {
            "names": ["x", "y", "z"],
            "formats": [fmt, fmt, fmt],
            "offsets": [off["x"], off["y"], off["z"]],
            "itemsize": point_step,
        }
    )
    arr = np.ndarray((h, w), dtype=dt, buffer=msg.data, strides=(row_step, point_step))
    xyz = np.empty((n, 3), np.float32)
    xyz[:, 0], xyz[:, 1], xyz[:, 2] = arr["x"].ravel(), arr["y"].ravel(), arr["z"].ravel()
    return xyz[np.isfinite(xyz).all(axis=1)]


def cloud_xyzi(msg: Any) -> Optional[Any]:
    """Decode ROS 2 PointCloud2 message into finite (N, 4) float32 (x, y, z, intensity) array."""
    if np is None:
        return None
    off = {f.name: int(f.offset) for f in getattr(msg, "fields", ()) if int(getattr(f, "datatype", 0)) == 7}
    if not all(k in off for k in ("x", "y", "z", "intensity")):
        return None
    w = int(getattr(msg, "width", 0))
    h = int(getattr(msg, "height", 0))
    n = w * h
    if n <= 0:
        return np.empty((0, 4), np.float32)
    point_step = int(getattr(msg, "point_step", 0))
    row_step = int(getattr(msg, "row_step", 0))
    if point_step <= 0 or row_step < w * point_step:
        raise ValueError("Invalid PointCloud2 point_step/row_step")
    fmt = ">f4" if bool(getattr(msg, "is_bigendian", False)) else "<f4"
    dt = np.dtype(
        {
            "names": ["x", "y", "z", "intensity"],
            "formats": [fmt, fmt, fmt, fmt],
            "offsets": [off["x"], off["y"], off["z"], off["intensity"]],
            "itemsize": point_step,
        }
    )
    arr = np.ndarray((h, w), dtype=dt, buffer=msg.data, strides=(row_step, point_step))
    xyzi = np.empty((n, 4), np.float32)
    xyzi[:, 0], xyzi[:, 1], xyzi[:, 2], xyzi[:, 3] = (
        arr["x"].ravel(),
        arr["y"].ravel(),
        arr["z"].ravel(),
        arr["intensity"].ravel(),
    )
    return xyzi[np.isfinite(xyzi).all(axis=1)]


def transform_chest_lidar_to_base(pts: Any) -> Any:
    """Transform chest E1R LiDAR points into upright Z-up ground-referenced base coordinates.

    Matches /agibot/software/nav/share/urdf/x2_31dof_hand.urdf (`lidar_chest_front` joint:
    xyz="0.102633 0 0.181587", rpy="-pi/2 0 0") and calibrated floor offset (+0.98m):
      x_base = x_lidar + 0.102633
      y_base = z_lidar
      z_base = -y_lidar + 0.98
    """
    if np is None or pts is None or len(pts) == 0:
        return pts
    arr = np.asarray(pts, dtype=np.float32)
    out = np.empty((len(arr), 3), dtype=np.float32)
    out[:, 0] = arr[:, 0] + CHEST_LIDAR_X_OFFSET_M
    out[:, 1] = arr[:, 2]
    out[:, 2] = -arr[:, 1] + CHEST_LIDAR_GROUND_Z_M
    return out


def voxel_keys(xyz: Any, size: float) -> Tuple[Any, Any]:
    """Bit-packed int64 voxel keys + integer grid indices (out-of-bounds marked -1)."""
    idx = np.floor(xyz / max(1e-3, float(size))).astype(np.int64)
    shifted = idx + KEY_OFF
    keys = (shifted[:, 0] << 42) | (shifted[:, 1] << 21) | shifted[:, 2]
    bad = ((shifted < 0) | (shifted >= KEY_MAX)).any(axis=1)
    keys[bad] = -1
    return keys, idx


def encode_cloud_frame(head: Dict[str, Any], pts: Any) -> bytes:
    """Binary frame: [4B LE head_len][4B-aligned UTF-8 JSON head][float32 x y z ...]."""
    h = json.dumps(head, separators=(",", ":"), ensure_ascii=False).encode("utf-8")
    h += b" " * (-(4 + len(h)) % 4)
    arr = np.ascontiguousarray(pts, dtype="<f4")
    if arr.ndim == 1:
        arr = arr.reshape((-1, 3))
    return struct.pack("<I", len(h)) + h + arr.tobytes()


class LightweightLidarOdometry:
    """Pure-NumPy planar (x, y, yaw) odometry using gravity-projected IMU yaw + 2D wall scan matching.

    Quarantined strictly to explicit `lightweight` engine or bag-replay mode. When a scan match
    fails (`last_match_ok == False`), callers MUST NOT smear that frame into the global voxel map.
    """

    def __init__(self, cell_size: float = 0.14) -> None:
        self.cell_size = max(0.06, float(cell_size))
        self._lock = threading.Lock()
        self._pose: Tuple[float, float, float] = (0.0, 0.0, 0.0)
        self._initialized = False
        self._use_external = False
        self._enabled: bool = True
        self._last_match_ok: bool = True
        self._odom_source: str = "none"

        self._accel_samples: List[Tuple[float, float, float]] = []
        self._gyro_samples: List[Tuple[float, float, float]] = []
        self._g_hat: Optional[Tuple[float, float, float]] = None
        self._yaw_bias: float = 0.0
        self._imu_last_ts: Optional[float] = None
        self._imu_yaw_accum: float = 0.0
        self._imu_active_ts: float = 0.0

        self._map_cells: set[int] = set()
        self._dilated_cells: set[int] = set()
        self._max_cells: int = 80_000

    def reset(self) -> None:
        with self._lock:
            self._pose = (0.0, 0.0, 0.0)
            self._initialized = False
            self._last_match_ok = True
            self._imu_last_ts = None
            self._imu_yaw_accum = 0.0
            self._map_cells.clear()
            self._dilated_cells.clear()
            if not self._use_external:
                self._odom_source = "none"

    def set_enabled(self, enabled: bool) -> None:
        with self._lock:
            self._enabled = bool(enabled)
            if not self._enabled and not self._use_external:
                self._odom_source = "none"

    def set_external_slam_pose(self, x: float, y: float, yaw: float) -> None:
        with self._lock:
            self._use_external = True
            self._pose = (float(x), float(y), float(yaw))
            self._imu_yaw_accum = 0.0
            self._last_match_ok = True
            self._odom_source = "slam"

    def set_external_active(self, active: bool) -> None:
        with self._lock:
            self._use_external = bool(active)
            if active:
                self._odom_source = "slam"

    @property
    def pose(self) -> Tuple[float, float, float]:
        with self._lock:
            return self._pose

    @property
    def odom_source(self) -> str:
        with self._lock:
            return self._odom_source

    @property
    def last_match_ok(self) -> bool:
        with self._lock:
            return self._last_match_ok

    def on_imu(
        self,
        ax: float,
        ay: float,
        az: float,
        gx: float,
        gy: float,
        gz: float,
        stamp_s: float,
    ) -> None:
        if not all(math.isfinite(v) for v in (ax, ay, az, gx, gy, gz, stamp_s)):
            return
        with self._lock:
            self._imu_active_ts = time.monotonic()
            if self._g_hat is None:
                norm_a = math.sqrt(ax * ax + ay * ay + az * az)
                if 0.4 <= norm_a <= 25.0:
                    self._accel_samples.append((ax, ay, az))
                    self._gyro_samples.append((gx, gy, gz))
                if len(self._accel_samples) >= 20:
                    n = float(len(self._accel_samples))
                    mx = sum(v[0] for v in self._accel_samples) / n
                    my = sum(v[1] for v in self._accel_samples) / n
                    mz = sum(v[2] for v in self._accel_samples) / n
                    gn = math.sqrt(mx * mx + my * my + mz * mz)
                    if gn > 1e-4:
                        gh = (mx / gn, my / gn, mz / gn)
                        self._g_hat = gh
                        gbx = sum(v[0] for v in self._gyro_samples) / n
                        gby = sum(v[1] for v in self._gyro_samples) / n
                        gbz = sum(v[2] for v in self._gyro_samples) / n
                        g_dot = gbx * gh[0] + gby * gh[1] + gbz * gh[2]
                        self._yaw_bias = g_dot if abs(g_dot) < 0.08 else 0.0
                self._imu_last_ts = stamp_s
                return

            if self._imu_last_ts is None:
                self._imu_last_ts = stamp_s
                return
            dt = stamp_s - self._imu_last_ts
            self._imu_last_ts = stamp_s
            if dt <= 0.0 or dt > 0.5:
                return
            gh = self._g_hat
            wz = (gx * gh[0] + gy * gh[1] + gz * gh[2]) - self._yaw_bias
            if abs(wz) >= 0.008:
                self._imu_yaw_accum += wz * dt

    @staticmethod
    def _pack_2d(ix: Any, iy: Any) -> Any:
        return ((ix.astype(np.int64) + 32768) << 18) | (iy.astype(np.int64) + 32768)

    def _insert_world_slice(self, wx: Any, wy: Any) -> None:
        if np is None or len(wx) == 0 or len(self._map_cells) >= self._max_cells:
            return
        cs = self.cell_size
        ix = np.floor(wx / cs).astype(np.int64)
        iy = np.floor(wy / cs).astype(np.int64)
        keys = np.unique(self._pack_2d(ix, iy))
        for k in keys.tolist():
            if k not in self._map_cells:
                self._map_cells.add(k)
                cx = (k >> 18) - 32768
                cy = (k & ((1 << 18) - 1)) - 32768
                for dx in (-1, 0, 1):
                    for dy in (-1, 0, 1):
                        self._dilated_cells.add(((cx + dx + 32768) << 18) | (cy + dy + 32768))

    def update_from_base_cloud(
        self,
        pts_base: Any,
        *,
        external_pose: Tuple[float, float, float] = (0.0, 0.0, 0.0),
    ) -> Tuple[float, float, float]:
        if np is None or pts_base is None or len(pts_base) < 20:
            with self._lock:
                self._last_match_ok = bool(self._use_external)
                return external_pose if self._use_external else self._pose
        with self._lock:
            if self._use_external:
                self._pose = external_pose
                self._imu_yaw_accum = 0.0
                self._last_match_ok = True
                return external_pose
            if not self._enabled:
                self._last_match_ok = False
                return external_pose

            mask = (pts_base[:, 2] >= 0.35) & (pts_base[:, 2] <= 2.10)
            sl = pts_base[mask, :2]
            if len(sl) < 25:
                self._last_match_ok = False
                return self._pose
            if len(sl) > 320:
                stride = max(1, len(sl) // 320)
                sl = sl[::stride][:320]
            sx = sl[:, 0]
            sy = sl[:, 1]

            if not self._initialized:
                self._pose = (0.0, 0.0, 0.0)
                self._imu_yaw_accum = 0.0
                self._insert_world_slice(sx, sy)
                self._initialized = True
                self._last_match_ok = True
                self._odom_source = "imu_icp"
                return self._pose

            px, py, pyaw = self._pose
            dyaw_imu = self._imu_yaw_accum
            self._imu_yaw_accum = 0.0
            yaw_prior = math.atan2(math.sin(pyaw + dyaw_imu), math.cos(pyaw + dyaw_imu))
            imu_fresh = (time.monotonic() - self._imu_active_ts) <= 2.0

            cs = self.cell_size
            yaw_offsets = (
                (-0.06, -0.03, 0.0, 0.03, 0.06)
                if imu_fresh
                else (-0.16, -0.08, -0.04, 0.0, 0.04, 0.08, 0.16)
            )
            trans_steps = (-0.28, -0.14, 0.0, 0.14, 0.28)
            best_score = -1
            best_pose = (px, py, yaw_prior)
            ref_dilated = self._dilated_cells
            ref_exact = self._map_cells

            for da in yaw_offsets:
                ang = yaw_prior + da
                ca, sa = math.cos(ang), math.sin(ang)
                rx_rot = sx * ca - sy * sa
                ry_rot = sx * sa + sy * ca
                for tx in trans_steps:
                    gx = np.floor((rx_rot + px + tx) / cs).astype(np.int64)
                    for ty in trans_steps:
                        gy = np.floor((ry_rot + py + ty) / cs).astype(np.int64)
                        keys = self._pack_2d(gx, gy).tolist()
                        score = 0
                        for k in keys:
                            if k in ref_exact:
                                score += 2
                            elif k in ref_dilated:
                                score += 1
                        if score > best_score:
                            best_score = score
                            best_pose = (px + tx, py + ty, ang)

            bx, by, bang = best_pose
            for da in (-0.02, 0.0, 0.02):
                ang = bang + da
                ca, sa = math.cos(ang), math.sin(ang)
                rx_rot = sx * ca - sy * sa
                ry_rot = sx * sa + sy * ca
                for tx in (-0.07, 0.0, 0.07):
                    gx = np.floor((rx_rot + bx + tx) / cs).astype(np.int64)
                    for ty in (-0.07, 0.0, 0.07):
                        gy = np.floor((ry_rot + by + ty) / cs).astype(np.int64)
                        keys = self._pack_2d(gx, gy).tolist()
                        score = 0
                        for k in keys:
                            if k in ref_exact:
                                score += 2
                            elif k in ref_dilated:
                                score += 1
                        if score > best_score:
                            best_score = score
                            best_pose = (bx + tx, by + ty, ang)

            fx, fy, fang = best_pose
            fang = math.atan2(math.sin(fang), math.cos(fang))
            min_hits = max(15, int(len(sx) * 0.25))
            if best_score >= min_hits:
                self._pose = (float(fx), float(fy), float(fang))
                ca, sa = math.cos(fang), math.sin(fang)
                self._insert_world_slice(sx * ca - sy * sa + fx, sx * sa + sy * ca + fy)
                self._last_match_ok = True
            else:
                # Match failed: retain yaw prior for live scan display, but flag
                # last_match_ok=False so VoxelPointCloudManager does NOT smear _map!
                self._pose = (px, py, yaw_prior)
                self._last_match_ok = False
            self._odom_source = "imu_icp"
            return self._pose


class VoxelPointCloudManager:
    """Lazy-decoding incremental voxel pointcloud accumulator with adaptive coarsening & delta pull."""

    _VOXEL_LADDER: Tuple[float, ...] = (0.08, 0.11, 0.14, 0.18, 0.24, 0.32)

    def __init__(
        self,
        map_voxel: float = 0.08,
        scan_voxel: float = 0.05,
        max_map_points: int = 600_000,
        live_max_range_m: float = 12.0,
        worker_interval_s: float = 0.12,
        dynamic_filter: bool = True,
        min_static_hits: int = 3,
        live_z_ceiling_above_sensor: float = 1.45,
        adaptive_coarsening: bool = False,
        level_single_floor_z: bool = True,
    ) -> None:
        self._adaptive_coarsening = bool(adaptive_coarsening)
        self.level_single_floor_z = bool(level_single_floor_z)
        self._base_map_voxel = max(0.04, float(map_voxel))
        self.map_voxel = self._base_map_voxel
        self.scan_voxel = max(0.02, float(scan_voxel))
        self.max_map_points = max(1000, int(max_map_points))
        self.live_max_range_m = max(4.0, float(live_max_range_m))
        self._worker_interval_s = max(0.02, float(worker_interval_s))
        self.dynamic_filter = bool(dynamic_filter)
        self.min_static_hits = max(1, int(min_static_hits))
        self.live_z_ceiling_above_sensor = max(0.6, float(live_z_ceiling_above_sensor))
        self._fastlio_frame_seen = False
        self._pose_history_6dof: Deque[Tuple[int, float, float, float, float, float, float]] = deque(maxlen=300)
        self._latest_pose_6dof: Optional[Tuple[float, float, float, float, float, float]] = None
        self._baseline_rp: Optional[Tuple[float, float]] = None
        self._lock = threading.Lock()
        self._ingest_cond = threading.Condition(self._lock)
        self._epoch = 1
        self._clear_gen = 0
        self._map = PointBuffer(16384)
        self._keys: set[int] = set()
        self._voxel_hits: Dict[int, int] = {}
        self._cand_voxels: Dict[int, Tuple[float, float, float]] = {}
        self._live_frame_count: int = 0
        self._scan_pts: Any = np.empty((0, 3), dtype=np.float32) if np is not None else []
        self._lo: Optional[Any] = None
        self._hi: Optional[Any] = None
        self._pending_msg: Any = None
        self._pending_frame_id: str = ""
        self._pending_is_chest: bool = False
        self._pending_accumulate: bool = False
        self._pending_seq: int = 0
        self._processed_seq: int = 0
        # P0-3: Bounded async queue + background worker thread (5-10 Hz) decoupled from HTTP polling
        self._ingest_q: Deque[Tuple[Any, str, bool, bool, Tuple[float, float, float], float, int]] = deque(maxlen=16)
        self._worker_stop = False
        self._worker_busy = False
        self._worker_thread: Optional[threading.Thread] = None
        self._rng = np.random.default_rng(0) if np is not None else None
        self._last_live_ts: float = 0.0
        self._pose_estimator: Optional[LightweightLidarOdometry] = None
        self._frame_callback: Any = None

    def set_pose_estimator(self, estimator: Optional[LightweightLidarOdometry]) -> None:
        with self._lock:
            self._pose_estimator = estimator

    def set_frame_callback(self, callback: Any) -> None:
        with self._lock:
            self._frame_callback = callback

    def record_pose_6dof(
        self,
        stamp_ns: int,
        x: float,
        y: float,
        z: float,
        roll: float,
        pitch: float,
        yaw: float,
    ) -> None:
        with self._lock:
            p6 = (float(x), float(y), float(z), float(roll), float(pitch), float(yaw))
            self._latest_pose_6dof = p6
            self._pose_history_6dof.append((int(stamp_ns), *p6))
            if self._baseline_rp is None and math.hypot(x, y) < 0.25:
                self._baseline_rp = (float(roll), float(pitch))

    def lookup_pose_6dof(self, stamp_ns: Optional[int] = None) -> Tuple[Optional[Tuple[float, float, float, float, float, float]], Tuple[float, float]]:
        with self._lock:
            rp_ref = self._baseline_rp or (0.0, 0.0)
            if not self._pose_history_6dof:
                return self._latest_pose_6dof, rp_ref
            if not stamp_ns:
                return self._pose_history_6dof[-1][1:], rp_ref
            best = min(self._pose_history_6dof, key=lambda item: abs(item[0] - int(stamp_ns)))
            if abs(best[0] - int(stamp_ns)) <= 1_500_000_000:
                return best[1:], rp_ref
            return self._latest_pose_6dof, rp_ref

    def get_cloud_config(self) -> Dict[str, Any]:
        with self._lock:
            return {
                "dynamic_filter": bool(self.dynamic_filter),
                "min_static_hits": int(self.min_static_hits),
                "level_single_floor_z": bool(self.level_single_floor_z),
                "map_voxel": float(self.map_voxel),
                "scan_voxel": float(self.scan_voxel),
            }

    def set_cloud_config(
        self,
        *,
        dynamic_filter: Optional[bool] = None,
        min_static_hits: Optional[int] = None,
        level_single_floor_z: Optional[bool] = None,
    ) -> Dict[str, Any]:
        with self._lock:
            if dynamic_filter is not None:
                self.dynamic_filter = bool(dynamic_filter)
            if min_static_hits is not None:
                self.min_static_hits = max(1, min(10, int(min_static_hits)))
            elif self.dynamic_filter and self.min_static_hits < 2:
                self.min_static_hits = 3
            if level_single_floor_z is not None:
                self.level_single_floor_z = bool(level_single_floor_z)
            return {
                "dynamic_filter": bool(self.dynamic_filter),
                "min_static_hits": int(self.min_static_hits),
                "level_single_floor_z": bool(self.level_single_floor_z),
                "map_voxel": float(self.map_voxel),
                "scan_voxel": float(self.scan_voxel),
            }

    def _ensure_worker_locked(self) -> None:
        if self._worker_stop:
            return
        if self._worker_thread is not None and self._worker_thread.is_alive():
            return
        t = threading.Thread(target=self._ingest_worker_loop, name="cloud_store_ingest", daemon=True)
        self._worker_thread = t
        t.start()

    def stop_worker(self) -> None:
        with self._ingest_cond:
            self._worker_stop = True
            self._ingest_q.clear()
            self._ingest_cond.notify_all()
            t = self._worker_thread
        if t is not None and t.is_alive() and t is not threading.current_thread():
            t.join(timeout=1.5)

    def _ingest_worker_loop(self) -> None:
        while True:
            t_start = time.monotonic()
            with self._ingest_cond:
                while not self._worker_stop and not self._ingest_q:
                    self._ingest_cond.wait(timeout=0.5)
                if self._worker_stop:
                    return
                item = self._ingest_q.popleft()
                q_rem = len(self._ingest_q)
                self._worker_busy = True
            try:
                msg, fid, is_chest, acc, pose, pose_z, item_gen = item
                xyz = cloud_xyz(msg)
                if xyz is not None:
                    hdr_stamp = getattr(getattr(msg, "header", None), "stamp", None)
                    msg_ns = (
                        int(hdr_stamp.sec) * 1_000_000_000 + int(hdr_stamp.nanosec)
                        if hdr_stamp is not None
                        else None
                    )
                    pose6, rp_ref = self.lookup_pose_6dof(msg_ns)
                    self.ingest_xyz(
                        xyz,
                        frame_id=fid,
                        pose=pose,
                        pose_z=pose_z,
                        pose_6dof=pose6,
                        roll_pitch_ref=rp_ref,
                        is_chest_lidar=is_chest,
                        accumulate_map=acc,
                        from_live_stream=True,
                        expected_clear_gen=item_gen,
                    )
            except Exception:
                pass
            finally:
                with self._ingest_cond:
                    self._worker_busy = False
                    self._processed_seq = max(self._processed_seq, self._pending_seq - len(self._ingest_q))
                    self._ingest_cond.notify_all()
            # Rate-limit steady stream to ~8 Hz when queue is shallow; drain rapidly if backlog grows
            if q_rem <= 2:
                elapsed = time.monotonic() - t_start
                sleep_s = self._worker_interval_s - elapsed
                if sleep_s > 0.005:
                    with self._ingest_cond:
                        if not self._worker_stop and len(self._ingest_q) <= 2:
                            self._ingest_cond.wait(timeout=sleep_s)

    def push_ros_message(
        self,
        msg: Any,
        *,
        is_chest_lidar: bool = False,
        slam_odom_active: bool = True,
        allow_fallback_accumulate: bool = False,
        pose: Tuple[float, float, float] = (0.0, 0.0, 0.0),
        pose_z: float = 0.0,
        accumulate: Optional[bool] = None,
    ) -> None:
        """Enqueue raw ROS PointCloud2 for background decoding (decoupled from HTTP polling)."""
        fid = str(getattr(getattr(msg, "header", None), "frame_id", "") or "").strip().lstrip("/")
        if accumulate is None:
            eff_acc = bool((not is_chest_lidar) or slam_odom_active or allow_fallback_accumulate)
        else:
            eff_acc = bool(accumulate)
        pose_t = (float(pose[0]), float(pose[1]), float(pose[2]))
        pz_f = float(pose_z)
        with self._ingest_cond:
            self._pending_msg = msg
            self._pending_frame_id = fid
            self._pending_is_chest = bool(is_chest_lidar)
            self._pending_accumulate = eff_acc
            self._pending_seq += 1
            self._last_live_ts = time.monotonic()
            gen = self._clear_gen
            if eff_acc:
                self._ingest_q.append((msg, fid, bool(is_chest_lidar), True, pose_t, pz_f, gen))
            else:
                # Non-accumulating preview frame: replace trailing preview frame so queue never stalls
                if self._ingest_q and not self._ingest_q[-1][3]:
                    self._ingest_q.pop()
                self._ingest_q.append((msg, fid, bool(is_chest_lidar), False, pose_t, pz_f, gen))
            self._ensure_worker_locked()
            self._ingest_cond.notify()

    def clear(self) -> int:
        with self._ingest_cond:
            self._epoch += 1
            self._clear_gen += 1
            self.map_voxel = self._base_map_voxel
            self._map = PointBuffer(16384)
            self._keys.clear()
            self._voxel_hits.clear()
            self._cand_voxels.clear()
            self._live_frame_count = 0
            self._fastlio_frame_seen = False
            self._pose_history_6dof.clear()
            self._latest_pose_6dof = None
            self._baseline_rp = None
            self._scan_pts = np.empty((0, 3), dtype=np.float32) if np is not None else []
            self._lo = None
            self._hi = None
            self._pending_msg = None
            self._ingest_q.clear()
            self._processed_seq = self._pending_seq
            self._ingest_cond.notify_all()
            return self._epoch

    def _recompact_coarser_locked(self) -> bool:
        """Bump map_voxel up one notch and re-voxelize existing map points so large floors never freeze."""
        if np is None or not self._adaptive_coarsening:
            return False
        next_voxel = None
        for cand in self._VOXEL_LADDER:
            if cand > self.map_voxel + 1e-4:
                next_voxel = cand
                break
        if next_voxel is None:
            next_voxel = round(self.map_voxel * 1.35, 3)
        if next_voxel > 0.80:
            return False
        if self._map.n == 0:
            self.map_voxel = float(next_voxel)
            self._epoch += 1
            return True
        existing = self._map.data[: self._map.n].copy()
        k_new, idx_new = voxel_keys(existing, next_voxel)
        uniq, first = np.unique(k_new, return_index=True)
        if len(uniq) and uniq[0] == -1:
            uniq, first = uniq[1:], first[1:]
        centers = np.ascontiguousarray(existing[first], dtype=np.float32)
        self.map_voxel = float(next_voxel)
        self._epoch += 1
        self._map = PointBuffer(max(16384, len(centers) + 4096))
        self._keys = set(uniq.tolist())
        self._voxel_hits = {int(k): self.min_static_hits for k in self._keys}
        self._cand_voxels.clear()
        if len(centers) > 0:
            self._map.append(centers)
            self._lo = centers.min(axis=0)
            self._hi = centers.max(axis=0)
        else:
            self._lo = None
            self._hi = None
        return True

    def has_recent_live(self, max_age_s: float = 3.0) -> bool:
        with self._lock:
            return self._last_live_ts > 0.0 and (time.monotonic() - self._last_live_ts) <= max_age_s

    def _carve_dynamic_candidates_locked(
        self,
        *,
        sensor_origin: Optional[Tuple[float, float, float]] = None,
        sensor_xy: Optional[Tuple[float, float]] = None,
        pts_world: Any,
        floor_z_cut: float,
        max_carve_range_m: float = 9.0,
        carve_margin_m: float = 0.38,
    ) -> int:
        """OpenLoong-style true 3D spherical (180x50) depth-buffer ray-carving with hits -= 2."""
        if np is None or not self._cand_voxels or len(pts_world) < 20:
            return 0
        if sensor_origin is not None:
            ox, oy, oz = float(sensor_origin[0]), float(sensor_origin[1]), float(sensor_origin[2])
        elif sensor_xy is not None:
            ox, oy, oz = float(sensor_xy[0]), float(sensor_xy[1]), 0.0
        else:
            ox, oy, oz = 0.0, 0.0, 0.0

        sdx = pts_world[:, 0] - ox
        sdy = pts_world[:, 1] - oy
        sdz = pts_world[:, 2] - oz
        sr_xy = np.hypot(sdx, sdy)
        sr = np.hypot(sr_xy, sdz)
        el_min = math.radians(-45.0)
        el_max = math.radians(55.0)
        s_el_rad = np.arctan2(sdz, sr_xy)
        valid_s = (sr >= 0.30) & (sr <= float(max_carve_range_m) + 2.0) & (s_el_rad >= el_min) & (s_el_rad < el_max)
        if not np.any(valid_s):
            return 0

        az_bins = 180
        el_bins = 50
        az_scale = float(az_bins) / (2.0 * math.pi)
        el_scale = float(el_bins) / (el_max - el_min)
        s_az = np.clip(np.floor((np.arctan2(sdy[valid_s], sdx[valid_s]) + math.pi) * az_scale).astype(np.int32), 0, az_bins - 1)
        s_el = np.clip(np.floor((s_el_rad[valid_s] - el_min) * el_scale).astype(np.int32), 0, el_bins - 1)

        depth_grid = np.full((az_bins, el_bins), np.inf, dtype=np.float32)
        np.minimum.at(depth_grid, (s_az, s_el), sr[valid_s].astype(np.float32))
        # Pad +-1 elevation bin (2 deg beam width) so foreground objects never block themselves while inline walls carve passersby
        depth_pad = depth_grid.copy()
        depth_pad[:, 1:] = np.minimum(depth_pad[:, 1:], depth_grid[:, :-1])
        depth_pad[:, :-1] = np.minimum(depth_pad[:, :-1], depth_grid[:, 1:])

        cand_keys = list(self._cand_voxels.keys())
        cand_arr = np.asarray([self._cand_voxels[k] for k in cand_keys], dtype=np.float32)
        cdx = cand_arr[:, 0] - ox
        cdy = cand_arr[:, 1] - oy
        cdz = cand_arr[:, 2] - oz
        cr_xy = np.hypot(cdx, cdy)
        cr = np.hypot(cr_xy, cdz)
        cel_rad = np.arctan2(cdz, cr_xy)
        in_cone = (
            (cand_arr[:, 2] > float(floor_z_cut))
            & (cr >= 0.35)
            & (cr <= float(max_carve_range_m))
            & (cel_rad >= el_min)
            & (cel_rad < el_max)
        )
        if not np.any(in_cone):
            return 0

        sub_idx = np.nonzero(in_cone)[0]
        c_az = np.clip(np.floor((np.arctan2(cdy[in_cone], cdx[in_cone]) + math.pi) * az_scale).astype(np.int32), 0, az_bins - 1)
        c_el = np.clip(np.floor((cel_rad[in_cone] - el_min) * el_scale).astype(np.int32), 0, el_bins - 1)
        ray_r = depth_pad[c_az, c_el]
        carved = np.isfinite(ray_r) & (cr[in_cone] < (ray_r - float(carve_margin_m)))
        if not np.any(carved):
            return 0

        removed = 0
        for local_i in np.flatnonzero(carved).tolist():
            k = cand_keys[int(sub_idx[local_i])]
            hits_left = self._voxel_hits.get(k, 1) - 2
            if hits_left <= 0:
                self._cand_voxels.pop(k, None)
                self._voxel_hits.pop(k, None)
                removed += 1
            else:
                self._voxel_hits[k] = hits_left
        return removed

    def ingest_xyz(
        self,
        xyz: Any,
        *,
        frame_id: str = "map",
        pose: Tuple[float, float, float] = (0.0, 0.0, 0.0),
        pose_z: float = 0.0,
        pose_6dof: Optional[Tuple[float, float, float, float, float, float]] = None,
        roll_pitch_ref: Tuple[float, float] = (0.0, 0.0),
        scan_max_points: int = 100_000,
        is_chest_lidar: bool = False,
        accumulate_map: bool = True,
        from_live_stream: bool = False,
        expected_clear_gen: Optional[int] = None,
    ) -> None:
        if xyz is None or len(xyz) == 0:
            return
        pts = np.asarray(xyz, dtype=np.float32)
        if pts.ndim != 2 or pts.shape[1] != 3:
            return
        pts = pts[np.isfinite(pts).all(axis=1)]
        if len(pts) == 0:
            return

        fid_low = frame_id.lower()
        is_world = fid_low in ("map", "odom", "camera_init", "world")
        skip_map_insert = False
        if is_chest_lidar and not is_world:
            pts = transform_chest_lidar_to_base(pts)
            r_sq = pts[:, 0] * pts[:, 0] + pts[:, 1] * pts[:, 1]
            max_r2 = (self.live_max_range_m * self.live_max_range_m) if from_live_stream else 1225.0
            z_hi_cap = 2.35 if from_live_stream else 3.50
            pts = pts[(r_sq >= 0.04) & (r_sq <= max_r2) & (pts[:, 2] >= -0.30) & (pts[:, 2] <= z_hi_cap)]
            if len(pts) == 0:
                return
            est = self._pose_estimator
            if est is not None and accumulate_map:
                pose = est.update_from_base_cloud(pts, external_pose=pose)
                if not est.last_match_ok:
                    # Failed scan-match: update live scan preview only; NEVER smear _map!
                    skip_map_insert = True

        floor_z_cut = 0.16
        eff_pose_z = float(pose_z)
        if not is_world and (fid_low != "" or is_chest_lidar):
            if pose_6dof is not None and not skip_map_insert:
                pts = transform_points_6dof(
                    pts,
                    pose_6dof,
                    roll_pitch_ref=roll_pitch_ref,
                    level_z=bool(self.level_single_floor_z),
                )
                eff_pose_z = 0.0 if self.level_single_floor_z else float(pose_6dof[2])
            else:
                rx, ry, ryaw = pose
                c, s = math.cos(ryaw), math.sin(ryaw)
                wx = pts[:, 0] * c - pts[:, 1] * s + rx
                wy = pts[:, 0] * s + pts[:, 1] * c + ry
                wz = pts[:, 2]
                pts = np.column_stack((wx, wy, wz)).astype(np.float32)
        elif from_live_stream and accumulate_map:
            # OpenLoong-style indoor mapping radius clamp (12m) + explicit FAST-LIO2 frame elevation handling
            dx = pts[:, 0] - float(pose[0])
            dy = pts[:, 1] - float(pose[1])
            in_range = (dx * dx + dy * dy) <= (self.live_max_range_m * self.live_max_range_m)
            if np.any(in_range):
                pts = pts[in_range]
            if self._fastlio_frame_seen or (fid_low in ("map", "odom", "camera_init", "") and bool(np.any(pts[:, 2] < -0.35))):
                self._fastlio_frame_seen = True
                if self.level_single_floor_z and abs(float(pose_z)) > 1e-4:
                    pts = pts.copy()
                    pts[:, 2] = pts[:, 2] - float(pose_z)
                    eff_pose_z = 0.0
                z_lo_lim = eff_pose_z - 1.35
                z_hi_lim = eff_pose_z + self.live_z_ceiling_above_sensor
                floor_z_cut = eff_pose_z - 0.94 + 0.16
            else:
                z_lo_lim = -0.35
                z_hi_lim = 2.35
                floor_z_cut = 0.16
            z_keep = (pts[:, 2] >= z_lo_lim) & (pts[:, 2] <= z_hi_lim)
            if np.any(z_keep):
                pts = pts[z_keep]

        k_scan, _ = voxel_keys(pts, self.scan_voxel)
        _, first_s = np.unique(k_scan, return_index=True)
        scan = pts[first_s]
        if len(scan) > scan_max_points:
            scan = scan[self._rng.choice(len(scan), scan_max_points, replace=False)]

        frame_cb = None
        with self._lock:
            if expected_clear_gen is not None and expected_clear_gen != self._clear_gen:
                return
            self._scan_pts = np.ascontiguousarray(scan, dtype=np.float32)
            # P0-1: accumulate_map=False updates _scan_pts preview ONLY and NEVER clears _map/_keys!
            # Map clearing is performed exclusively by explicit clear().
            if skip_map_insert or not accumulate_map:
                return

            if from_live_stream:
                self._live_frame_count += 1
                frame_cb = self._frame_callback

            k_map, _idx = voxel_keys(pts, self.map_voxel)
            uniq, first_m = np.unique(k_map, return_index=True)
            if len(uniq) and uniq[0] == -1:
                uniq, first_m = uniq[1:], first_m[1:]

            if len(uniq) == 0:
                return

            ul = uniq.tolist()
            # Store actual representative sub-voxel float coords (not quantized voxel centers)
            pts_rep_all = np.ascontiguousarray(pts[first_m], dtype=np.float32)
            # Engage 3-frame static hit filter on dense real LiDAR scans (>=32 pts); sparse toy/test frames pass through
            use_dyn = bool(from_live_stream and self.dynamic_filter and self.min_static_hits > 1 and len(pts) >= 32)
            if use_dyn:
                promoted_keys: List[int] = []
                promoted_rows: List[int] = []
                for row_i, u in enumerate(ul):
                    if u in self._keys:
                        prev_h = self._voxel_hits.get(u, self.min_static_hits)
                        if prev_h < 12:
                            self._voxel_hits[u] = prev_h + 1
                        continue
                    cz = float(pts_rep_all[row_i, 2])
                    if cz <= floor_z_cut:
                        self._voxel_hits[u] = self.min_static_hits
                        self._cand_voxels.pop(u, None)
                        promoted_keys.append(u)
                        promoted_rows.append(row_i)
                    else:
                        h_new = self._voxel_hits.get(u, 0) + 1
                        self._voxel_hits[u] = min(12, h_new)
                        if h_new >= self.min_static_hits:
                            self._cand_voxels.pop(u, None)
                            promoted_keys.append(u)
                            promoted_rows.append(row_i)
                        else:
                            self._cand_voxels[u] = (
                                float(pts_rep_all[row_i, 0]),
                                float(pts_rep_all[row_i, 1]),
                                cz,
                            )
                # Periodic 3D spherical ray-carving (~2 Hz) evicts unconfirmed dynamic passerby candidates
                if (self._live_frame_count % 4 == 0) and self._cand_voxels:
                    self._carve_dynamic_candidates_locked(
                        sensor_origin=(float(pose[0]), float(pose[1]), float(eff_pose_z)),
                        pts_world=pts,
                        floor_z_cut=floor_z_cut,
                        max_carve_range_m=min(self.live_max_range_m, 9.0),
                    )
                if promoted_keys:
                    n_new = len(promoted_keys)
                    if (self._map.n + n_new) > self.max_map_points:
                        if self._recompact_coarser_locked():
                            self._cand_voxels.clear()
                            # Promoted keys were generated at the old resolution. Re-key against
                            # the new grid before adding any points to the compacted map.
                            promoted_keys, _ = voxel_keys(pts_rep_all[promoted_rows], self.map_voxel)
                            candidates = [(int(k), row) for k, row in zip(promoted_keys, promoted_rows) if k >= 0]
                            new = {}
                            for key, row in candidates:
                                if key not in self._keys:
                                    new.setdefault(key, row)
                            promoted_keys, promoted_rows = list(new), list(new.values())
                    room_left = max(0, self.max_map_points - self._map.n)
                    if room_left > 0:
                        sel_keys = promoted_keys[:room_left]
                        sel_pts = pts_rep_all[promoted_rows[:room_left]]
                        self._keys.update(sel_keys)
                        self._map.append(sel_pts)
                        lo, hi = sel_pts.min(axis=0), sel_pts.max(axis=0)
                        self._lo = lo if self._lo is None else np.minimum(self._lo, lo)
                        self._hi = hi if self._hi is None else np.maximum(self._hi, hi)
            else:
                new_mask = np.fromiter((u not in self._keys for u in ul), dtype=bool, count=len(ul))
                n_new = int(new_mask.sum())
                if n_new > 0:
                    if (self._map.n + n_new) > self.max_map_points:
                        if self._recompact_coarser_locked():
                            k_map, _idx = voxel_keys(pts, self.map_voxel)
                            uniq, first_m = np.unique(k_map, return_index=True)
                            if len(uniq) and uniq[0] == -1:
                                uniq, first_m = uniq[1:], first_m[1:]
                            ul = uniq.tolist()
                            pts_rep_all = np.ascontiguousarray(pts[first_m], dtype=np.float32)
                            new_mask = np.fromiter((u not in self._keys for u in ul), dtype=bool, count=len(ul))

                    room_left = max(0, self.max_map_points - self._map.n)
                    if room_left > 0 and np.any(new_mask):
                        new_pts = pts_rep_all[new_mask][:room_left]
                        new_keys = [u for u, keep in zip(ul, new_mask) if keep][:room_left]
                        self._keys.update(new_keys)
                        self._map.append(new_pts)
                        lo, hi = new_pts.min(axis=0), new_pts.max(axis=0)
                        self._lo = lo if self._lo is None else np.minimum(self._lo, lo)
                        self._hi = hi if self._hi is None else np.maximum(self._hi, hi)

        if frame_cb is not None:
            try:
                frame_cb(pts, pose, float(eff_pose_z))
            except Exception:
                pass

    def drain_pending(self, pose: Optional[Tuple[float, float, float]] = None, timeout_s: float = 1.5) -> int:
        """Synchronously drain all queued PointCloud2 frames and wait for any active worker frame."""
        drained = 0
        while True:
            with self._ingest_cond:
                if not self._ingest_q:
                    break
                item = self._ingest_q.popleft()
            msg, fid, is_chest, acc, item_pose, item_pz, item_gen = item
            eff_pose = (
                pose
                if (pose is not None and item_pose == (0.0, 0.0, 0.0) and pose != (0.0, 0.0, 0.0))
                else item_pose
            )
            try:
                xyz = cloud_xyz(msg)
                if xyz is not None:
                    hdr_stamp = getattr(getattr(msg, "header", None), "stamp", None)
                    msg_ns = (
                        int(hdr_stamp.sec) * 1_000_000_000 + int(hdr_stamp.nanosec)
                        if hdr_stamp is not None
                        else None
                    )
                    pose6, rp_ref = self.lookup_pose_6dof(msg_ns)
                    self.ingest_xyz(
                        xyz,
                        frame_id=fid,
                        pose=eff_pose,
                        pose_z=item_pz,
                        pose_6dof=pose6,
                        roll_pitch_ref=rp_ref,
                        is_chest_lidar=is_chest,
                        accumulate_map=acc,
                        from_live_stream=True,
                        expected_clear_gen=item_gen,
                    )
                    drained += 1
            except Exception:
                pass
        deadline = time.monotonic() + max(0.05, float(timeout_s))
        with self._ingest_cond:
            while self._worker_busy and time.monotonic() < deadline:
                rem = deadline - time.monotonic()
                if rem <= 0:
                    break
                self._ingest_cond.wait(timeout=min(0.05, rem))
            self._processed_seq = self._pending_seq
        return drained

    def _drain_pending(self, pose: Tuple[float, float, float]) -> None:
        self.drain_pending(pose=pose)

    def map_points_copy(self) -> Any:
        with self._lock:
            if self._map.n > 0:
                return self._map.data[: self._map.n].copy()
            if self._cand_voxels and np is not None:
                return np.asarray(list(self._cand_voxels.values()), dtype=np.float32)
            return self._map.data[: self._map.n].copy()

    @staticmethod
    def _robust_extent(pts: Any, lo: Optional[Any], hi: Optional[Any]) -> Optional[List[float]]:
        if pts is not None and len(pts) >= 10:
            x0, y0 = pts[:, 0].min(), pts[:, 1].min()
            x1, y1 = pts[:, 0].max(), pts[:, 1].max()
            z_lo = float(np.percentile(pts[:, 2], 2))
            z_hi = float(min(float(np.percentile(pts[:, 2], 98)), z_lo + 3.2))
            if z_hi <= z_lo + 0.15:
                z_hi = z_lo + 2.0
            return [round(float(v), 2) for v in (x0, y0, z_lo, x1, y1, z_hi)]
        if lo is not None and hi is not None:
            return [round(float(v), 2) for v in (*lo, *hi)]
        return None

    def pull_binary(
        self,
        *,
        mode: str = "map",
        client_epoch: int = -1,
        offset: int = 0,
        max_points: int = 50_000,
        pose: Tuple[float, float, float] = (0.0, 0.0, 0.0),
        synthetic: bool = False,
        transform_live_fn: Optional[Callable[[Any], Any]] = None,
    ) -> bytes:
        self._drain_pending(pose)
        norm_mode = "live" if str(mode).strip().lower() == "live" else "map"
        limit = max(100, min(200_000, int(max_points)))
        pose_dict = {"x": round(pose[0], 3), "y": round(pose[1], 3), "z": 0.0, "yaw": round(pose[2], 4)}
        if norm_mode == "live":
            with self._lock:
                pts = self._scan_pts[:limit].copy() if (np is not None and len(self._scan_pts) > 0) else self._scan_pts[:0]
                epoch = self._epoch
                total_n = int(self._map.n)
                voxel_sz = self.map_voxel
                lo_ref, hi_ref = self._lo, self._hi
            if transform_live_fn is not None and len(pts) > 0:
                try:
                    pts = transform_live_fn(pts)
                except Exception:
                    pass
            extent = self._robust_extent(pts, lo_ref, hi_ref)
            head = {
                "type": "scan",
                "epoch": epoch,
                "count": int(len(pts)),
                "total": total_n,
                "voxel": voxel_sz,
                "pose": pose_dict,
                "extent": extent,
                "synthetic": synthetic,
            }
            return encode_cloud_frame(head, pts)

        with self._lock:
            reset = client_epoch != self._epoch or offset < 0 or offset > self._map.n
            send_off = 0 if reset else int(offset)
            end = min(self._map.n, send_off + limit)
            pts = self._map.data[send_off:end] if end > send_off else np.empty((0, 3), dtype=np.float32)
            active_all = self._map.data[: self._map.n] if self._map.n > 0 else self._scan_pts
            extent = self._robust_extent(active_all, self._lo, self._hi)
            head = {
                "type": "map",
                "epoch": self._epoch,
                "offset": send_off,
                "count": int(len(pts)),
                "total": int(self._map.n),
                "reset": reset,
                "voxel": self.map_voxel,
                "pose": pose_dict,
                "extent": extent,
                "synthetic": synthetic,
            }
            return encode_cloud_frame(head, pts)


def clean_outliers_for_save(
    pts: Any,
    *,
    cell_size: float = 0.30,
    min_points_per_cell: int = 2,
) -> Any:
    """cKDTree Statistical Outlier Removal (SOR) + radius filter with O(N) voxel fallback & retention guard."""
    if np is None or pts is None or len(pts) < 500:
        return pts
    arr = np.asarray(pts, dtype=np.float32)
    if arr.ndim != 2 or arr.shape[1] != 3:
        return pts
    try:
        from scipy.spatial import cKDTree  # type: ignore

        k = min(9, len(arr))
        if k >= 4:
            tree = cKDTree(arr)
            dists, _ = tree.query(arr, k=k, workers=-1)
            d_mean = dists[:, 1:].mean(axis=1)
            mu = float(d_mean.mean())
            sigma = float(d_mean.std())
            keep_sor = (d_mean <= (mu + 2.2 * sigma)) & (dists[:, 2] <= max(0.15, float(cell_size)))
            if int(keep_sor.sum()) >= int(len(arr) * 0.60):
                return np.ascontiguousarray(arr[keep_sor], dtype=np.float32)
    except Exception:
        pass
    keys, _ = voxel_keys(arr, max(0.10, float(cell_size)))
    _uniq, inv, counts = np.unique(keys, return_inverse=True, return_counts=True)
    keep = (keys != -1) & (counts[inv] >= max(1, int(min_points_per_cell)))
    kept_n = int(keep.sum())
    if kept_n < int(len(arr) * 0.60):
        return arr
    return np.ascontiguousarray(arr[keep], dtype=np.float32)


def normalize_fastlio_floor_z(pts: Any) -> Any:
    """Shift FAST-LIO2 sensor-origin clouds (`floor ~ -0.94..-1.10 m`) to `floor ~ 0.0 m` on save."""
    if np is None or pts is None or len(pts) < 20:
        return pts
    arr = np.asarray(pts, dtype=np.float32)
    if arr.ndim != 2 or arr.shape[1] < 3:
        return pts
    if float(np.percentile(arr[:, 2], 15)) >= -0.35:
        return arr
    low_z = arr[:, 2][(arr[:, 2] >= -1.35) & (arr[:, 2] <= -0.70)]
    if len(low_z) >= 20:
        bins = np.arange(-1.35, -0.66, 0.04, dtype=np.float32)
        if len(bins) >= 2:
            hist, edges = np.histogram(low_z, bins=bins)
            pk = int(np.argmax(hist))
            est_fz = 0.5 * float(edges[pk] + edges[pk + 1])
        else:
            est_fz = float(np.median(low_z))
        floor_shift = max(-1.25, min(-0.75, est_fz))
    else:
        floor_shift = -0.94
    out = arr.copy()
    out[:, 2] = out[:, 2] - float(floor_shift)
    return np.ascontiguousarray(out, dtype=np.float32)


def prune_ghost_points_against_2d_grid(
    pts: Any,
    gray_top_down: Any,
    *,
    resolution: float,
    origin_x: float,
    origin_y: float,
    floor_z: float = 0.0,
    obs_z_min: float = 0.25,
    obs_z_max: float = 1.85,
    wall_margin_cells: int = 2,
) -> Any:
    """Prune drifted 3D obstacle-band points that fall strictly inside confirmed 2D free space.

    2D Bayesian ray-carving erases stale walls when revisiting loops while append-only 3D
    voxels keep them. Using the top-down grayscale grid (`row 0 = +Y top`), any obstacle-band
    3D point on a definitely-free cell (`>= 240`) outside the `wall_margin_cells` halo of
    occupied cells (`< 100`) is stripped while floor, ceiling, unknown, and boundary cells stay.
    """
    if np is None or pts is None or gray_top_down is None:
        return pts
    arr = np.asarray(pts, dtype=np.float32)
    grid = np.asarray(gray_top_down, dtype=np.uint8)
    if arr.ndim != 2 or arr.shape[1] != 3 or len(arr) < 100 or grid.ndim != 2:
        return arr
    gh, gw = grid.shape
    if gh < 4 or gw < 4 or float(resolution) <= 0.0:
        return arr

    bottom_up = np.flipud(grid)
    occ = bottom_up < 100
    free = bottom_up >= 240
    if not np.any(occ) or not np.any(free):
        return arr

    # Pure-NumPy binary dilation of occupied cells by `wall_margin_cells` (Chebyshev ball)
    margin = max(0, int(wall_margin_cells))
    near_occ = occ.copy()
    if margin > 0:
        padded = np.pad(occ, margin, mode="constant", constant_values=False)
        for dy in range(-margin, margin + 1):
            y0 = margin + dy
            for dx in range(-margin, margin + 1):
                x0 = margin + dx
                near_occ |= padded[y0 : y0 + gh, x0 : x0 + gw]

    definitely_free = free & (~near_occ)
    z = arr[:, 2]
    in_obs_band = (z >= float(floor_z) + float(obs_z_min)) & (z <= float(floor_z) + float(obs_z_max))
    if not np.any(in_obs_band):
        return arr

    res = float(resolution)
    ix = np.floor((arr[:, 0] - float(origin_x)) / res).astype(np.int32)
    iy = np.floor((arr[:, 1] - float(origin_y)) / res).astype(np.int32)
    in_bounds = (ix >= 0) & (ix < gw) & (iy >= 0) & (iy < gh)

    drop = np.zeros(len(arr), dtype=bool)
    check = in_obs_band & in_bounds
    drop[check] = definitely_free[iy[check], ix[check]]
    kept_n = int((~drop).sum())
    if kept_n < 100:
        return arr
    return np.ascontiguousarray(arr[~drop], dtype=np.float32)


class Synthetic18FEnvironment:
    """Lightweight 18F annular lab layout generator for 4090 mock simulation & unit testing."""

    def __init__(self) -> None:
        if np is None:
            self._cloud: Any = []
            self._grid_meta = {
                "available": False,
                "source": "synthetic_18f",
                "resolution": 0.22,
                "width": 32,
                "height": 32,
                "origin": [-3.5, -3.5, 0.0],
            }
            self._grid_png = encode_grayscale_png(32, 32, b"\xc4" * (32 * 32))
            self._grid_gray: Any = None
            return
        self._cloud = self._build_18f_cloud()
        self._grid_meta, self._grid_png, self._grid_gray = project_points_to_grid_with_array(
            self._cloud, res=0.22, obs_min=0.15, obs_max=2.1
        )
        self._grid_meta["source"] = "synthetic_18f"

    @staticmethod
    def _segment_wall(x0: float, y0: float, x1: float, y1: float, step: float = 0.25) -> Any:
        dist = max(step, math.hypot(x1 - x0, y1 - y0))
        ns = max(2, int(dist / step))
        xs = np.linspace(x0, x1, ns)
        ys = np.linspace(y0, y1, ns)
        zs = np.array([0.0, 0.35, 0.85, 1.4, 1.9], dtype=np.float32)
        gx = np.repeat(xs, len(zs))
        gy = np.repeat(ys, len(zs))
        gz = np.tile(zs, len(xs))
        return np.column_stack((gx, gy, gz)).astype(np.float32)

    def _build_18f_cloud(self) -> Any:
        parts: List[Any] = []
        for seg in (
            (-16.0, -10.0, 16.0, -10.0),
            (16.0, -10.0, 16.0, 10.0),
            (16.0, 10.0, -16.0, 10.0),
            (-16.0, 10.0, -16.0, -10.0),
            (-5.0, -3.5, 4.0, -3.5),
            (4.0, -3.5, 4.0, 3.5),
            (4.0, 3.5, -5.0, 3.5),
            (-5.0, 3.5, -5.0, -3.5),
            (-8.0, -10.0, -8.0, -7.2),
            (-2.0, -10.0, -2.0, -7.2),
            (4.0, -10.0, 4.0, -7.2),
            (10.0, -10.0, 10.0, -7.2),
            (0.0, 7.0, 0.0, 10.0),
        ):
            parts.append(self._segment_wall(*seg))
        fx, fy = np.meshgrid(np.linspace(-15.5, 15.5, 28), np.linspace(-9.5, 9.5, 20))
        fx_flat = fx.ravel()
        fy_flat = fy.ravel()
        keep = ~((fx_flat > -4.8) & (fx_flat < 3.8) & (fy_flat > -3.3) & (fy_flat < 3.3))
        parts.append(np.column_stack((fx_flat[keep], fy_flat[keep], np.zeros(int(keep.sum()), dtype=np.float32))))
        return np.vstack(parts).astype(np.float32)

    def scan_around(self, x: float, y: float, radius_m: float = 10.5) -> Any:
        dx = self._cloud[:, 0] - float(x)
        dy = self._cloud[:, 1] - float(y)
        mask = (dx * dx + dy * dy) <= (radius_m * radius_m)
        pts = self._cloud[mask]
        if len(pts) == 0:
            return self._cloud[:400]
        return pts

    def get_grid(self) -> Tuple[Dict[str, Any], bytes]:
        return dict(self._grid_meta), self._grid_png

    def get_grid_with_array(self) -> Tuple[Dict[str, Any], bytes, Any]:
        return dict(self._grid_meta), self._grid_png, self._grid_gray
