"""Unitree G1 29-DOF nominal kinematics & MID-360 obstacle cloud filtering."""
from __future__ import annotations

import math
from typing import Optional, Sequence, Tuple

import numpy as np
from scipy.spatial.transform import Rotation

# Unitree G1 standing nominal pelvis height above floor (m)
PELVIS_GROUND_Z_M = 0.78

# Explore_1201_0551 fitted floor plane in AS2 map frame: z_ground = a*x + b*y + c
AS2_GROUND_PLANE = (0.03181, -0.0028126, -0.56926)


def _se3(xyz: Tuple[float, float, float] = (0.0, 0.0, 0.0), rpy: Tuple[float, float, float] = (0.0, 0.0, 0.0)) -> np.ndarray:
    t = np.eye(4, dtype=np.float64)
    t[:3, :3] = Rotation.from_euler("xyz", rpy).as_matrix()
    t[:3, 3] = xyz
    return t


def pelvis_from_livox(waist_q: Sequence[float] = (0.0, 0.0, 0.0)) -> np.ndarray:
    """Rigid transform T_pelvis_livox from Unitree G1 29-DOF URDF.

    Matches verified g1_nav/workstation/body_frame.py:
      - Waist joints: (yaw, roll, pitch)
      - MID-360 mounted upside-down on torso head mount (rpy=(pi, 0, 0), pitch=+0.04014 rad, z=+0.460m).
    """
    yaw, roll, pitch = float(waist_q[0]), float(waist_q[1]), float(waist_q[2])
    tip = (
        _se3(rpy=(0.0, 0.0, yaw))
        @ _se3((-0.0039635, 0.0, 0.035), (roll, 0.0, 0.0))
        @ _se3((0.0, 0.0, 0.019), (0.0, pitch, 0.0))
    )
    mid = tip @ _se3((0.0002835, 0.00003, 0.40618), (0.0, 0.04014257279586953, 0.0))
    return mid @ _se3(rpy=(math.pi, 0.0, 0.0))


# Precomputed nominal T_pelvis_livox and its inverse for zero-waist standing posture
T_PELVIS_LIVOX_NOMINAL = pelvis_from_livox((0.0, 0.0, 0.0))
T_LIVOX_PELVIS_NOMINAL = np.linalg.inv(T_PELVIS_LIVOX_NOMINAL)


def map_pelvis_from_map_livox(
    map_livox: np.ndarray,
    waist_q: Sequence[float] = (0.0, 0.0, 0.0),
) -> Tuple[float, float, float, float, float, float]:
    """Convert 4x4 T_map_livox to upright pelvis (x, y, z, roll, pitch, yaw) in map frame."""
    t_pl = T_PELVIS_LIVOX_NOMINAL if tuple(waist_q) == (0.0, 0.0, 0.0) else pelvis_from_livox(waist_q)
    body = np.asarray(map_livox, dtype=np.float64) @ np.linalg.inv(t_pl)
    x, y, z = float(body[0, 3]), float(body[1, 3]), float(body[2, 3])
    roll, pitch, yaw = Rotation.from_matrix(body[:3, :3]).as_euler("xyz")
    return x, y, z, float(roll), float(pitch), float(yaw)


def map_livox_from_2d_pose(x: float, y: float, yaw: float) -> np.ndarray:
    """Build an initial 4x4 T_map_livox seed from a 2D map pose (x, y, yaw) on explore_1201_0551."""
    a, b, c = AS2_GROUND_PLANE
    z_floor = a * float(x) + b * float(y) + c
    t_map_pelvis = _se3((float(x), float(y), z_floor + PELVIS_GROUND_Z_M), (0.0, 0.0, float(yaw)))
    return t_map_pelvis @ T_PELVIS_LIVOX_NOMINAL


def quat_from_rpy(roll: float, pitch: float, yaw: float) -> Tuple[float, float, float, float]:
    q = Rotation.from_euler("xyz", (float(roll), float(pitch), float(yaw))).as_quat()
    return float(q[0]), float(q[1]), float(q[2]), float(q[3])


def livox_points_to_base_obstacles(
    pts_livox: np.ndarray,
    *,
    waist_q: Sequence[float] = (0.0, 0.0, 0.0),
    min_height_m: float = 0.14,
    max_height_m: float = 1.70,
    min_range_m: float = 0.36,
    max_range_m: float = 5.0,
    max_points: int = 1800,
) -> Tuple[np.ndarray, Optional[float]]:
    """Transform MID-360 points into upright ground-referenced base_link frame & compute front clearance.

    Returns:
      obs_pts: (N, 3) float32 array in base_link (z=0 at floor) for Nav2 VoxelLayer/ObstacleLayer
      front_m: 10th-percentile forward obstacle distance in corridor (or None if clear)
    """
    if pts_livox is None or len(pts_livox) == 0:
        return np.empty((0, 3), dtype=np.float32), None
    pts = np.asarray(pts_livox[:, :3], dtype=np.float32)
    finite = np.isfinite(pts[:, 0]) & np.isfinite(pts[:, 1]) & np.isfinite(pts[:, 2])
    pts = pts[finite]
    if len(pts) == 0:
        return np.empty((0, 3), dtype=np.float32), None

    t_pl = T_PELVIS_LIVOX_NOMINAL if tuple(waist_q) == (0.0, 0.0, 0.0) else pelvis_from_livox(waist_q)
    r_pl = t_pl[:3, :3].astype(np.float32)
    p_pl = t_pl[:3, 3].astype(np.float32)

    # Transform to pelvis frame, then shift Z by +PELVIS_GROUND_Z_M so z=0 is the floor
    base = pts @ r_pl.T + p_pl
    base[:, 2] += PELVIS_GROUND_Z_M

    # Exclude G1 torso/head/arms/feet self-return box & blind near sphere
    r2_xy = base[:, 0] ** 2 + base[:, 1] ** 2
    in_body = (
        (base[:, 0] >= -0.34)
        & (base[:, 0] <= 0.34)
        & (np.abs(base[:, 1]) <= 0.34)
        & (base[:, 2] <= 1.55)
    )
    keep = (
        (~in_body)
        & (r2_xy >= min_range_m ** 2)
        & (r2_xy <= max_range_m ** 2)
        & (base[:, 2] >= min_height_m)
        & (base[:, 2] <= max_height_m)
    )
    obs = base[keep]

    # Forward corridor clearance for telemetry & optional ultra-close brake
    front_m: Optional[float] = None
    if len(obs) >= 8:
        fwd = (
            (obs[:, 0] >= 0.32)
            & (obs[:, 0] <= 2.20)
            & (np.abs(obs[:, 1]) <= 0.32)
            & (obs[:, 2] >= 0.16)
            & (obs[:, 2] <= 1.55)
        )
        xs = obs[fwd, 0]
        if len(xs) >= 8:
            front_m = round(float(np.percentile(xs, 10)), 3)

    if len(obs) > max_points:
        step = max(1, len(obs) // max_points)
        obs = obs[::step][:max_points]
    return np.ascontiguousarray(obs, dtype=np.float32), front_m
