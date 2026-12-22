"""Zero-copy PointCloud2 decoding & unified chest E1R LiDAR obstacle safety geometry.

Single authoritative E1R chest-LiDAR -> upright base-frame transform shared by HAL obstacle braking
and Web Console live scan display (eliminating 4 conflicting Z-height constants across files).
"""

from __future__ import annotations

import math
import struct
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence, Tuple

try:
    import numpy as np  # type: ignore
except ImportError:
    np = None  # type: ignore

from .sensor_geometry import (
    BODY_BOX_ABS_Y_M,
    BODY_BOX_X_MAX_M,
    BODY_BOX_X_MIN_M,
    BODY_BOX_Z_MAX_M,
    BODY_BOX_Z_MIN_M,
    CHEST_LIDAR_GROUND_Z_M,
    CHEST_LIDAR_X_OFFSET_M,
    HEAD_CAMERA_DEFAULT_PITCH_RAD,
    HEAD_CAMERA_GROUND_Z_M,
    HEAD_CAMERA_X_OFFSET_M,
    HEAD_DEPTH_INTRINSICS,
)


@dataclass
class SafetyObservation:
    source: str
    received: float = 0.0
    stamp: float = 0.0
    valid_at: float = 0.0
    valid_mono: float = -1e9
    error: str = "no_data"
    distance: Optional[float] = None
    left: Optional[float] = None
    right: Optional[float] = None
    evidence: Dict[str, Any] = field(default_factory=dict)

    def fresh(self, now: float) -> bool:
        return not self.error and 0 <= now - self.valid_mono <= 2.0

    def snapshot(self, now: float) -> Dict[str, Any]:
        valid = self.fresh(now)
        return dict(source=self.source, frame="base_ground", received_ts=self.received,
                    frame_ts=self.stamp, last_valid_ts=self.valid_at, valid=valid,
                    age_ms=round((now - self.valid_mono) * 1000) if self.valid_at else None,
                    error=self.error or ("" if valid else "stale"),
                    distance_m=self.distance if valid else None, **self.evidence)


def _forward_distance(points: Any, percentile: int, minimum: int, evidence: Optional[dict]) -> Optional[float]:
    xs = points[:, 0]
    if evidence is not None:
        evidence.update(hits=len(xs), min_m=float(xs.min()) if len(xs) else None, xyz=[])
    if len(xs) < minimum:
        return None
    distance = float(np.percentile(xs, percentile))
    if evidence is not None:
        # The percentile may interpolate. Preserve actual supporting samples, not synthetic XYZ.
        nearest = np.argsort(np.abs(xs - distance))[:3]
        evidence.update(xyz=points[nearest, :3].astype(float).round(4).tolist(), percentile=percentile)
    return round(distance, 3)


def _body_return(x: Any, y: Any, z: Any) -> Any:
    """Unified exclusion envelope around the robot body in ground-referenced base frame."""
    return (
        (x >= BODY_BOX_X_MIN_M)
        & (x <= BODY_BOX_X_MAX_M)
        & (abs(y) <= BODY_BOX_ABS_Y_M)
        & (z >= BODY_BOX_Z_MIN_M)
        & (z <= BODY_BOX_Z_MAX_M)
    )


def parse_camera_info_intrinsics(
    msg: Any,
) -> Tuple[Optional[Tuple[float, float, float, float, int, int]], str]:
    """Safely parse ROS 2 CameraInfo (handling numpy.ndarray k) without fake fallback intrinsics."""
    if msg is None:
        return None, "missing_msg"
    k = getattr(msg, "k", None)
    if k is None:
        return None, "missing_k"
    try:
        k_vals = [float(v) for v in k]
    except TypeError:
        return None, "non_iterable_k"
    except (ValueError, OverflowError):
        return None, "non_numeric_k"
    if len(k_vals) != 9:
        return None, f"invalid_k_len:{len(k_vals)}"
    try:
        width = int(getattr(msg, "width", 0) or 0)
        height = int(getattr(msg, "height", 0) or 0)
    except (TypeError, ValueError):
        return None, "invalid_dimensions"
    if width < 16 or height < 16:
        return None, f"invalid_dimensions:{width}x{height}"
    fx, cx, fy, cy = k_vals[0], k_vals[2], k_vals[4], k_vals[5]
    if not all(math.isfinite(v) for v in (fx, fy, cx, cy)):
        return None, "non_finite_intrinsics"
    if fx <= 1.0 or fy <= 1.0:
        return None, f"invalid_focal_length:fx={fx:.2f},fy={fy:.2f}"
    if cx < 0.0 or cx > float(width) or cy < 0.0 or cy > float(height):
        return None, f"principal_point_out_of_bounds:cx={cx:.1f},cy={cy:.1f}"
    return (fx, fy, cx, cy, width, height), "ok"


def filter_robot_body_points(points_xyz: Any) -> Any:
    if np is not None and isinstance(points_xyz, np.ndarray):
        if points_xyz.ndim != 2 or points_xyz.shape[1] < 3:
            return points_xyz
        return points_xyz[~_body_return(points_xyz[:, 0], points_xyz[:, 1], points_xyz[:, 2])]
    return [p for p in points_xyz if len(p) >= 3 and not _body_return(*p[:3])]


def transform_chest_lidar_to_base(
    points_xyz: Sequence[Tuple[float, float, float]] | Any,
) -> Any:
    """Transform chest E1R LiDAR points into upright Z-up ground-referenced base frame.

    URDF `lidar_chest_front` joint (rpy="-pi/2 0 0", x=+0.102633m, standing sensor z≈0.94m):
      x_base = x_lidar + 0.102633
      y_base = z_lidar
      z_base = -y_lidar + 0.94
    """
    if np is not None and isinstance(points_xyz, np.ndarray):
        if points_xyz.ndim != 2 or points_xyz.shape[0] == 0 or points_xyz.shape[1] < 3:
            return points_xyz
        out = np.empty((points_xyz.shape[0], 3), dtype=np.float32)
        out[:, 0] = points_xyz[:, 0] + CHEST_LIDAR_X_OFFSET_M
        out[:, 1] = points_xyz[:, 2]
        out[:, 2] = -points_xyz[:, 1] + CHEST_LIDAR_GROUND_Z_M
        return out
    return [
        (float(p[0]) + CHEST_LIDAR_X_OFFSET_M, float(p[2]), -float(p[1]) + CHEST_LIDAR_GROUND_Z_M)
        for p in points_xyz
        if len(p) >= 3
    ]


def compute_front_obstacle_from_xyz(
    points_xyz: Sequence[Tuple[float, float, float]] | Any,
    *,
    min_x_m: float = 0.28,
    max_x_m: float = 1.60,
    max_abs_y_m: float = 0.34,
    min_z_m: float = 0.10,
    max_z_m: float = 1.45,
    min_points: int = 6,
    evidence: Optional[dict] = None,
) -> Optional[float]:
    """Compute robust forward obstacle distance (m) from base-frame XYZ points inside corridor box.

    Note: min_x_m=0.28m keeps the robot's own arms during gestures out of the forward corridor box
    while preserving full sensitivity ahead of the swinging toe.
    """
    points_xyz = filter_robot_body_points(points_xyz)
    if np is not None and isinstance(points_xyz, np.ndarray):
        if points_xyz.ndim != 2 or points_xyz.shape[0] < min_points or points_xyz.shape[1] < 3:
            return None
        pts = points_xyz
        mask = (
            np.isfinite(pts[:, 0])
            & np.isfinite(pts[:, 1])
            & np.isfinite(pts[:, 2])
            & (pts[:, 0] >= min_x_m)
            & (pts[:, 0] <= max_x_m)
            & (np.abs(pts[:, 1]) <= max_abs_y_m)
            & (pts[:, 2] >= min_z_m)
            & (pts[:, 2] <= max_z_m)
        )
        return _forward_distance(pts[mask], 10, min_points, evidence)

    xs_list: List[float] = []
    for pt in points_xyz:
        if len(pt) < 3:
            continue
        x, y, z = float(pt[0]), float(pt[1]), float(pt[2])
        if (
            math.isfinite(x)
            and math.isfinite(y)
            and math.isfinite(z)
            and min_x_m <= x <= max_x_m
            and abs(y) <= max_abs_y_m
            and min_z_m <= z <= max_z_m
        ):
            xs_list.append(x)
    if len(xs_list) < min_points:
        return None
    xs_list.sort()
    idx = max(0, int(0.10 * (len(xs_list) - 1)))
    return round(xs_list[idx], 3)


def compute_directional_obstacles_from_xyz(
    points_xyz: Sequence[Tuple[float, float, float]] | Any,
    *, evidence: Optional[dict] = None,
) -> Tuple[Optional[float], Optional[float], Optional[float]]:
    """Compute (front_m, left_m, right_m) obstacle clearances in robot base frame."""
    front = compute_front_obstacle_from_xyz(points_xyz, evidence=evidence)
    left: Optional[float] = None
    right: Optional[float] = None
    if np is not None and isinstance(points_xyz, np.ndarray):
        if points_xyz.ndim == 2 and points_xyz.shape[0] >= 6 and points_xyz.shape[1] >= 3:
            pts = filter_robot_body_points(points_xyz)
            band = (
                np.isfinite(pts[:, 0])
                & np.isfinite(pts[:, 1])
                & np.isfinite(pts[:, 2])
                & (pts[:, 0] >= -0.15)
                & (pts[:, 0] <= 0.80)
                & (pts[:, 2] >= 0.12)
                & (pts[:, 2] <= 1.45)
            )
            ly = pts[band & (pts[:, 1] >= 0.24) & (pts[:, 1] <= 0.90), 1]
            if int(ly.size) >= 6:
                left = round(float(np.percentile(ly, 10)), 3)
            ry = -pts[band & (pts[:, 1] <= -0.24) & (pts[:, 1] >= -0.90), 1]
            if int(ry.size) >= 6:
                right = round(float(np.percentile(ry, 10)), 3)
    return front, left, right


def _backproject_head_depth_to_base(
    depth_u16: Any,
    *,
    fx: float = HEAD_DEPTH_INTRINSICS[0],
    fy: float = HEAD_DEPTH_INTRINSICS[1],
    cx: float = HEAD_DEPTH_INTRINSICS[2],
    cy: float = HEAD_DEPTH_INTRINSICS[3],
    intrinsics_size: Optional[Tuple[int, int]] = None,
    rotate_deg: int = 180,
    head_height_m: float = HEAD_CAMERA_GROUND_Z_M,
    head_pitch_rad: float = HEAD_CAMERA_DEFAULT_PITCH_RAD,
    head_yaw_rad: float = 0.0,
    head_x_offset_m: float = HEAD_CAMERA_X_OFFSET_M,
    stride: int = 4,
) -> Optional[Tuple[Any, Any, Any, int]]:
    if np is None or depth_u16 is None:
        return None
    arr = np.asarray(depth_u16)
    if arr.ndim != 2 or arr.shape[0] < 8 or arr.shape[1] < 8 or fx <= 1.0 or fy <= 1.0:
        return None
    h, w = arr.shape
    if intrinsics_size is not None:
        sx, sy = w / intrinsics_size[0], h / intrinsics_size[1]
        fx, fy, cx, cy = fx * sx, fy * sy, cx * sx, cy * sy
    st = max(1, int(stride))
    if int(rotate_deg) % 360 == 180:
        arr = arr[::-1, ::-1]
        eff_cx = float(w - 1) - float(cx)
        eff_cy = float(h - 1) - float(cy)
    else:
        eff_cx = float(cx)
        eff_cy = float(cy)

    vs_idx = np.arange(0, h, st, dtype=np.float32)
    us_idx = np.arange(0, w, st, dtype=np.float32)
    uu, vv = np.meshgrid(us_idx, vs_idx)
    d_m = arr[::st, ::st].astype(np.float32) * 0.001
    total_sampled = int(d_m.size)
    if total_sampled <= 0:
        return None
    valid = (d_m >= 0.15) & (d_m <= 3.5)
    valid_cnt = int(np.count_nonzero(valid))
    if valid_cnt < 12:
        return None

    z_opt = d_m[valid]
    x_opt = (uu[valid] - eff_cx) * z_opt / float(fx)
    y_opt = (vv[valid] - eff_cy) * z_opt / float(fy)

    cp, sp = math.cos(float(head_pitch_rad)), math.sin(float(head_pitch_rad))
    x_head = cp * z_opt - sp * y_opt
    y_head = -x_opt
    z_head = -sp * z_opt - cp * y_opt

    cyw, syw = math.cos(float(head_yaw_rad)), math.sin(float(head_yaw_rad))
    x_base = float(head_x_offset_m) + cyw * x_head - syw * y_head
    y_base = syw * x_head + cyw * y_head
    z_base = float(head_height_m) + z_head
    return x_base, y_base, z_base, valid_cnt


def _fit_depth_floor_plane(
    x_base: Any,
    y_base: Any,
    z_base: Any,
) -> Tuple[Optional[Tuple[float, float, float]], float]:
    """2-step IRLS plane fit z = a*x + b*y + c over walkable floor in front of robot."""
    if np is None:
        return None, 9.9
    fmask = (x_base >= 0.35) & (x_base <= 2.20) & (np.abs(y_base) <= 0.48) & (z_base >= -0.22) & (z_base <= 0.25)
    n_cand = int(np.count_nonzero(fmask))
    if n_cand < 140:
        return None, 9.9
    fx, fy, fz = x_base[fmask], y_base[fmask], z_base[fmask]
    # Anchor around low quantile band so a large 20cm cart doesn't pull the floor fit upward.
    z_q15 = float(np.percentile(fz, 15))
    seed_mask = np.abs(fz - z_q15) <= 0.08
    if int(np.count_nonzero(seed_mask)) >= 80:
        fx, fy, fz = fx[seed_mask], fy[seed_mask], fz[seed_mask]
    A = np.column_stack((fx, fy, np.ones_like(fx)))
    try:
        coef, _, _, _ = np.linalg.lstsq(A, fz, rcond=None)
        res = fz - A @ coef
        inl = np.abs(res) <= 0.025
        if int(np.count_nonzero(inl)) < 60:
            return None, 9.9
        coef, _, _, _ = np.linalg.lstsq(A[inl], fz[inl], rcond=None)
        res_inl = fz[inl] - A[inl] @ coef
        resid_std = float(np.std(res_inl))
        a, b, c = float(coef[0]), float(coef[1]), float(coef[2])
        if abs(a) > 0.28 or abs(b) > 0.22 or resid_std > 0.035:
            return None, 9.9
        return (a, b, c), resid_std
    except Exception:
        return None, 9.9


def compute_head_depth_front_obstacle_m(
    depth_u16: Any,
    *,
    fx: float = HEAD_DEPTH_INTRINSICS[0],
    fy: float = HEAD_DEPTH_INTRINSICS[1],
    cx: float = HEAD_DEPTH_INTRINSICS[2],
    cy: float = HEAD_DEPTH_INTRINSICS[3],
    intrinsics_size: Optional[Tuple[int, int]] = None,
    rotate_deg: int = 180,
    head_height_m: float = HEAD_CAMERA_GROUND_Z_M,
    head_pitch_rad: float = HEAD_CAMERA_DEFAULT_PITCH_RAD,
    head_yaw_rad: float = 0.0,
    head_x_offset_m: float = HEAD_CAMERA_X_OFFSET_M,
    stride: int = 4,
    min_x_m: float = 0.30,
    max_x_m: float = 1.60,
    max_abs_y_m: float = 0.34,
    min_z_m: float = 0.065,
    max_z_m: float = 1.45,
    min_points: int = 18,
    evidence: Optional[dict] = None,
) -> Optional[float]:
    """Back-project downward head RGB-D depth to base frame & subtract fitted floor plane to catch 6.5cm+ obstacles."""
    bp = _backproject_head_depth_to_base(
        depth_u16,
        fx=fx,
        fy=fy,
        cx=cx,
        cy=cy,
        intrinsics_size=intrinsics_size,
        rotate_deg=rotate_deg,
        head_height_m=head_height_m,
        head_pitch_rad=head_pitch_rad,
        head_yaw_rad=head_yaw_rad,
        head_x_offset_m=head_x_offset_m,
        stride=stride,
    )
    if bp is None:
        if evidence is not None:
            evidence["valid_depth"] = False
            evidence["valid_points"] = 0
            evidence["valid_ratio"] = 0.0
            evidence["error"] = "no_valid_depth"
        return None
    x_base, y_base, z_base, valid_cnt = bp
    st = max(1, int(stride))
    arr_s = np.asarray(depth_u16)[::st, ::st] if np is not None else None
    total_sampled = int(arr_s.size) if arr_s is not None else valid_cnt
    valid_ratio = float(valid_cnt) / float(max(1, total_sampled))
    min_ratio = 0.002
    if valid_cnt < min_points or valid_ratio < min_ratio:
        if evidence is not None:
            evidence["valid_depth"] = False
            evidence["valid_points"] = valid_cnt
            evidence["valid_ratio"] = round(valid_ratio, 5)
            evidence["error"] = "no_valid_depth" if valid_cnt == 0 else "insufficient_depth_coverage"
        return None

    plane, resid_std = _fit_depth_floor_plane(x_base, y_base, z_base)
    if plane is not None:
        a, b, c = plane
        h_above = z_base - (a * x_base + b * y_base + c)
        eff_min_z = float(min_z_m)
    else:
        h_above = z_base
        eff_min_z = max(float(min_z_m), 0.22)

    corridor = (
        (x_base >= float(min_x_m))
        & (x_base <= float(max_x_m))
        & (np.abs(y_base) <= float(max_abs_y_m))
        & (h_above >= eff_min_z)
        & (h_above <= float(max_z_m))
        & ~_body_return(x_base, y_base, z_base)
    )
    if evidence is not None:
        evidence["valid_depth"] = True
        evidence["valid_points"] = valid_cnt
        evidence["valid_ratio"] = round(valid_ratio, 5)
        evidence["error"] = ""
        evidence["floor_plane_fitted"] = bool(plane is not None)
        if plane is not None:
            evidence["floor_std_cm"] = round(resid_std * 100.0, 2)

    dist = _forward_distance(np.column_stack((x_base, y_base, h_above))[corridor], 5, min_points, evidence)
    if dist is not None:
        return dist

    # Near-foot low-protrusion guard (3.2cm ~ min_z_m within close step zone [0.30, 1.15m])
    if plane is not None and resid_std <= 0.015:
        low_mask = (
            (x_base >= max(0.30, float(min_x_m)))
            & (x_base <= min(1.15, float(max_x_m)))
            & (np.abs(y_base) <= float(max_abs_y_m))
            & (h_above >= 0.032)
            & (h_above < eff_min_z)
            & ~_body_return(x_base, y_base, z_base)
        )
        low_pts = np.column_stack((x_base, y_base, h_above))[low_mask]
        min_low = max(12, int(round(min_points * (4.0 / max(1, stride)) ** 1.0)))
        if len(low_pts) >= max(22, min_low):
            span_x = float(np.percentile(low_pts[:, 0], 90) - np.percentile(low_pts[:, 0], 10))
            if span_x <= 0.48:
                if evidence is not None:
                    evidence["low_protrusion_hits"] = int(len(low_pts))
                return _forward_distance(low_pts, 5, 1, evidence)
    return None


def extract_head_depth_obstacle_points_base(
    depth_u16: Any,
    *,
    fx: float = HEAD_DEPTH_INTRINSICS[0],
    fy: float = HEAD_DEPTH_INTRINSICS[1],
    cx: float = HEAD_DEPTH_INTRINSICS[2],
    cy: float = HEAD_DEPTH_INTRINSICS[3],
    intrinsics_size: Optional[Tuple[int, int]] = None,
    rotate_deg: int = 180,
    stride: int = 6,
    min_height_m: float = 0.045,
    max_height_m: float = 1.65,
    max_points: int = 1500,
) -> Any:
    """Extract floor-subtracted base_link obstacle points from head RGB-D depth for Nav2 costmap."""
    if np is None:
        return None
    bp = _backproject_head_depth_to_base(
        depth_u16,
        fx=fx,
        fy=fy,
        cx=cx,
        cy=cy,
        intrinsics_size=intrinsics_size,
        rotate_deg=rotate_deg,
        stride=stride,
    )
    if bp is None:
        return np.empty((0, 3), dtype=np.float32)
    x_base, y_base, z_base, _ = bp
    plane, resid_std = _fit_depth_floor_plane(x_base, y_base, z_base)
    if plane is not None and resid_std <= 0.025:
        a, b, c = plane
        h_above = z_base - (a * x_base + b * y_base + c)
        eff_min = float(min_height_m)
    else:
        h_above = z_base
        eff_min = max(float(min_height_m), 0.22)

    mask = (
        (x_base >= 0.28)
        & (x_base <= 3.00)
        & (np.abs(y_base) <= 1.50)
        & (h_above >= eff_min)
        & (h_above <= float(max_height_m))
        & ~_body_return(x_base, y_base, z_base)
    )
    obs = np.column_stack((x_base[mask], y_base[mask], np.maximum(0.05, h_above[mask]))).astype(np.float32)
    if len(obs) > max_points:
        step = max(1, len(obs) // max_points)
        obs = obs[::step][:max_points]
    return obs


def evaluate_head_depth_safety(
    depth_u16: Any,
    *,
    fx: float = HEAD_DEPTH_INTRINSICS[0],
    fy: float = HEAD_DEPTH_INTRINSICS[1],
    cx: float = HEAD_DEPTH_INTRINSICS[2],
    cy: float = HEAD_DEPTH_INTRINSICS[3],
    intrinsics_size: Optional[Tuple[int, int]] = None,
    rotate_deg: int = 180,
    head_pitch_rad: float = HEAD_CAMERA_DEFAULT_PITCH_RAD,
    head_yaw_rad: float = 0.0,
    head_x_offset_m: float = HEAD_CAMERA_X_OFFSET_M,
    stride: int = 4,
    min_x_m: float = 0.28,
    max_x_m: float = 2.60,
    max_abs_y_m: float = 0.36,
    min_z_m: float = 0.045,
    max_z_m: float = 1.65,
    min_points: int = 24,
    cloud_max_points: int = 1500,
    evidence: Optional[dict] = None,
) -> Tuple[Optional[float], Any]:
    """Single-pass head RGB-D front obstacle distance & floor-subtracted base_link obstacle cloud."""
    if np is None:
        if evidence is not None:
            evidence["valid_depth"] = False
            evidence["valid_points"] = 0
            evidence["valid_ratio"] = 0.0
            evidence["error"] = "numpy_unavailable"
        return None, None
    bp = _backproject_head_depth_to_base(
        depth_u16,
        fx=fx,
        fy=fy,
        cx=cx,
        cy=cy,
        intrinsics_size=intrinsics_size,
        rotate_deg=rotate_deg,
        head_pitch_rad=head_pitch_rad,
        head_yaw_rad=head_yaw_rad,
        head_x_offset_m=head_x_offset_m,
        stride=stride,
    )
    if bp is None:
        if evidence is not None:
            evidence["valid_depth"] = False
            evidence["valid_points"] = 0
            evidence["valid_ratio"] = 0.0
            evidence["error"] = "no_valid_depth"
        return None, np.empty((0, 3), dtype=np.float32)
    x_base, y_base, z_base, valid_cnt = bp
    st = max(1, int(stride))
    arr_s = np.asarray(depth_u16)[::st, ::st]
    total_sampled = int(arr_s.size)
    valid_ratio = float(valid_cnt) / float(max(1, total_sampled))
    min_ratio = 0.002
    if valid_cnt < min_points or valid_ratio < min_ratio:
        if evidence is not None:
            evidence["valid_depth"] = False
            evidence["valid_points"] = valid_cnt
            evidence["valid_ratio"] = round(valid_ratio, 5)
            evidence["error"] = "no_valid_depth" if valid_cnt == 0 else "insufficient_depth_coverage"
        return None, np.empty((0, 3), dtype=np.float32)
    plane, resid_std = _fit_depth_floor_plane(x_base, y_base, z_base)
    if evidence is not None:
        evidence["valid_depth"] = True
        evidence["valid_points"] = valid_cnt
        evidence["valid_ratio"] = round(valid_ratio, 5)
        evidence["error"] = ""
        evidence["floor_plane_fitted"] = bool(plane is not None)
        if plane is not None:
            evidence["floor_std_cm"] = round(resid_std * 100.0, 2)
    if plane is not None:
        a, b, c = plane
        h_above = z_base - (a * x_base + b * y_base + c)
        eff_min_z = float(min_z_m)
    else:
        h_above = z_base
        eff_min_z = max(float(min_z_m), 0.22)

    front_m: Optional[float] = None
    if valid_cnt >= min_points:
        corridor = (
            (x_base >= float(min_x_m))
            & (x_base <= float(max_x_m))
            & (np.abs(y_base) <= float(max_abs_y_m))
            & (h_above >= eff_min_z)
            & (h_above <= float(max_z_m))
            & ~_body_return(x_base, y_base, z_base)
        )
        front_m = _forward_distance(np.column_stack((x_base, y_base, h_above))[corridor], 5, min_points, None)
        if front_m is None and plane is not None and resid_std <= 0.015:
            low_mask = (
                (x_base >= max(0.30, float(min_x_m)))
                & (x_base <= min(1.15, float(max_x_m)))
                & (np.abs(y_base) <= float(max_abs_y_m))
                & (h_above >= 0.032)
                & (h_above < eff_min_z)
                & ~_body_return(x_base, y_base, z_base)
            )
            low_pts = np.column_stack((x_base, y_base, h_above))[low_mask]
            min_low = max(12, int(round(min_points * (4.0 / max(1, stride)))))
            if len(low_pts) >= max(22, min_low):
                span_x = float(np.percentile(low_pts[:, 0], 90) - np.percentile(low_pts[:, 0], 10))
                if span_x <= 0.48:
                    front_m = _forward_distance(low_pts, 5, 1, None)

    eff_cloud_min = float(min_z_m) if (plane is not None and resid_std <= 0.025) else max(float(min_z_m), 0.22)
    cloud_mask = (
        (x_base >= 0.28)
        & (x_base <= 3.00)
        & (np.abs(y_base) <= 1.50)
        & (h_above >= eff_cloud_min)
        & (h_above <= float(max_z_m))
        & ~_body_return(x_base, y_base, z_base)
    )
    obs = np.column_stack((x_base[cloud_mask], y_base[cloud_mask], np.maximum(0.05, h_above[cloud_mask]))).astype(np.float32)
    if len(obs) > cloud_max_points:
        step = max(1, len(obs) // cloud_max_points)
        obs = obs[::step][:cloud_max_points]
    return front_m, obs


def evaluate_lidar_safety(msg: Any) -> Dict[str, Any]:
    """Evaluate chest E1R PointCloud2 directional clearances & base_link obstacle points."""
    pts_raw = extract_pointcloud2_xyz(msg)
    pts_base = transform_chest_lidar_to_base(pts_raw)
    front_m, left_m, right_m = compute_directional_obstacles_from_xyz(pts_base)
    return {
        "front_obstacle_m": front_m,
        "left_obstacle_m": left_m,
        "right_obstacle_m": right_m,
        "points_base": pts_base,
    }


def fuse_front_obstacle_m(lidar_m: Optional[float], depth_m: Optional[float]) -> Optional[float]:
    """Return conservative minimum forward obstacle distance across chest LiDAR and head depth."""
    cands = [float(v) for v in (lidar_m, depth_m) if v is not None and math.isfinite(float(v))]
    if not cands:
        return None
    return round(min(cands), 3)


def extract_pointcloud2_xyz(msg: Any) -> Any:
    """Decode ROS 2 sensor_msgs/PointCloud2 x/y/z float32 fields with zero-copy memoryview when possible."""
    fields = getattr(msg, "fields", None) or []
    offsets: Dict[str, Tuple[int, int]] = {}
    for f in fields:
        fname = str(getattr(f, "name", "") or "")
        if fname in ("x", "y", "z"):
            offsets[fname] = (int(getattr(f, "offset", 0)), int(getattr(f, "datatype", 7)))
    if not all(k in offsets for k in ("x", "y", "z")):
        return []
    point_step = int(getattr(msg, "point_step", 0) or 0)
    raw_data = getattr(msg, "data", b"")
    try:
        mv = memoryview(raw_data)
    except TypeError:
        mv = memoryview(bytes(raw_data))
    total_bytes = mv.nbytes
    if point_step < 12 or total_bytes < point_step:
        return []
    n_pts = min(
        total_bytes // point_step,
        int(getattr(msg, "width", 1) or 1) * int(getattr(msg, "height", 1) or 1),
    )
    if n_pts <= 0:
        return []
    ox, tx = offsets["x"]
    oy, ty = offsets["y"]
    oz, tz = offsets["z"]
    if (tx, ty, tz) != (7, 7, 7) or min(ox, oy, oz) < 0 or max(ox, oy, oz) + 4 > point_step:
        raise ValueError("unsupported_xyz_layout")
    if total_bytes < int(msg.width) * int(msg.height) * point_step:
        raise ValueError("truncated_cloud")
    if np is not None and tx == 7 and ty == 7 and tz == 7 and not getattr(msg, "is_bigendian", False):
        buf = np.frombuffer(mv, dtype=np.uint8, count=n_pts * point_step).reshape(n_pts, point_step)
        x = buf[:, ox : ox + 4].view("<f4").reshape(-1)
        y = buf[:, oy : oy + 4].view("<f4").reshape(-1)
        z = buf[:, oz : oz + 4].view("<f4").reshape(-1)
        return np.column_stack((x, y, z))
    raw = bytes(mv)
    endian = ">" if getattr(msg, "is_bigendian", False) else "<"
    out: List[Tuple[float, float, float]] = []
    stride = 1 if n_pts <= 4096 else max(1, n_pts // 2048)
    for idx in range(0, n_pts, stride):
        base = idx * point_step
        x = struct.unpack_from(f"{endian}f", raw, base + ox)[0]
        y = struct.unpack_from(f"{endian}f", raw, base + oy)[0]
        z = struct.unpack_from(f"{endian}f", raw, base + oz)[0]
        out.append((x, y, z))
    return out
