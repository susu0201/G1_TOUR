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


def pelvis_from_d435(
    waist_q: Sequence[float] = (0.0, 0.0, 0.0),
    *,
    pitch_offset_rad: float = 0.0,
) -> np.ndarray:
    """Rigid transform T_pelvis_d435 from Unitree G1 29-DOF URDF (g1_29dof.urdf).

    d435_joint (fixed, parent=torso_link):
      xyz = (0.0576235, 0.01753, 0.41987)
      rpy = (0.0, 0.8307767239493009, 0.0)  # +47.60 deg downward pitch in ROS REP-103 (+x fwd, +y left, +z up)
    """
    yaw, roll, pitch = float(waist_q[0]), float(waist_q[1]), float(waist_q[2])
    tip = (
        _se3(rpy=(0.0, 0.0, yaw))
        @ _se3((-0.0039635, 0.0, 0.035), (roll, 0.0, 0.0))
        @ _se3((0.0, 0.0, 0.019), (0.0, pitch, 0.0))
    )
    return tip @ _se3((0.0576235, 0.01753, 0.41987), (0.0, 0.8307767239493009 + float(pitch_offset_rad), 0.0))


# Precomputed nominal T_pelvis_livox, T_pelvis_d435 and rigid torso inter-sensor transform
T_PELVIS_LIVOX_NOMINAL = pelvis_from_livox((0.0, 0.0, 0.0))
T_LIVOX_PELVIS_NOMINAL = np.linalg.inv(T_PELVIS_LIVOX_NOMINAL)
T_PELVIS_D435_NOMINAL = pelvis_from_d435((0.0, 0.0, 0.0))
T_LIVOX_D435_NOMINAL = T_LIVOX_PELVIS_NOMINAL @ T_PELVIS_D435_NOMINAL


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


def map_livox_from_2d_pose(
    x: float,
    y: float,
    yaw: float,
    *,
    ground_plane: Optional[Sequence[float]] = None,
) -> np.ndarray:
    """Build an initial 4x4 T_map_livox seed from a 2D map pose (x, y, yaw) and map ground plane."""
    gp = ground_plane if (ground_plane is not None and len(ground_plane) >= 3) else AS2_GROUND_PLANE
    a, b, c = float(gp[0]), float(gp[1]), float(gp[2])
    z_floor = a * float(x) + b * float(y) + c
    t_map_pelvis = _se3((float(x), float(y), z_floor + PELVIS_GROUND_Z_M), (0.0, 0.0, float(yaw)))
    return t_map_pelvis @ T_PELVIS_LIVOX_NOMINAL


def compute_front_obstacle_m(obs_base: np.ndarray) -> Optional[float]:
    """Compute forward corridor clearance (m) in gravity-leveled base_link for slowdown (1.25m) & hard brake (0.72m)."""
    if obs_base is None or len(obs_base) < 5:
        return None
    fwd = (
        (obs_base[:, 0] >= 0.35)
        & (obs_base[:, 0] <= 2.50)
        & (np.abs(obs_base[:, 1]) <= 0.38)
        & (obs_base[:, 2] >= 0.22)
        & (obs_base[:, 2] <= 1.65)
    )
    xs = obs_base[fwd, 0]
    if len(xs) >= 5:
        return round(float(np.percentile(xs, 10)), 3)
    return None


def compute_rear_obstacle_m(obs_base: np.ndarray) -> Optional[float]:
    """Compute rear corridor clearance (m) in gravity-leveled base_link for backward hard-brake shield."""
    if obs_base is None or len(obs_base) < 5:
        return None
    bwd = (
        (obs_base[:, 0] <= -0.38)
        & (obs_base[:, 0] >= -1.80)
        & (np.abs(obs_base[:, 1]) <= 0.38)
        & (obs_base[:, 2] >= 0.24)
        & (obs_base[:, 2] <= 1.65)
    )
    xs = -obs_base[bwd, 0]
    if len(xs) >= 5:
        return round(float(np.percentile(xs, 10)), 3)
    return None


def quat_from_rpy(roll: float, pitch: float, yaw: float) -> Tuple[float, float, float, float]:
    q = Rotation.from_euler("xyz", (float(roll), float(pitch), float(yaw))).as_quat()
    return float(q[0]), float(q[1]), float(q[2]), float(q[3])


def livox_points_to_base_obstacles(
    pts_livox: np.ndarray,
    *,
    map_livox: Optional[np.ndarray] = None,
    waist_q: Sequence[float] = (0.0, 0.0, 0.0),
    min_height_m: float = 0.24,
    max_height_m: float = 1.65,
    min_range_m: float = 0.38,
    max_range_m: float = 10.0,
    max_points: int = 3200,
) -> Tuple[np.ndarray, Optional[float]]:
    """Transform MID-360 points into gravity-leveled ground-referenced base_link frame.

    When map_livox (4x4 T_map_livox from AS2) is provided, uses the exact 6-DoF gravity-aligned
    pose and AS2 ground plane so walking pitch/roll sway NEVER leaks floor points into Nav2 costmaps.
    Keeps wall points up to max_range_m (10m) so Nav2 raytrace_max_range continuously clears empty space.
    """
    if pts_livox is None or len(pts_livox) == 0:
        return np.empty((0, 3), dtype=np.float32), None
    pts = np.asarray(pts_livox[:, :3], dtype=np.float64)
    finite = np.isfinite(pts[:, 0]) & np.isfinite(pts[:, 1]) & np.isfinite(pts[:, 2])
    pts = pts[finite]
    if len(pts) == 0:
        return np.empty((0, 3), dtype=np.float32), None

    if map_livox is not None:
        m = np.asarray(map_livox, dtype=np.float64)
        p_map = pts @ m[:3, :3].T + m[:3, 3]
        bx, by, bz, _br, _bp, byaw = map_pelvis_from_map_livox(m, waist_q=waist_q)
        # Local ground height from live pelvis pose (invariant across 1801 / corridor / 1814 SLAM Z-drift)
        z_floor_local = bz - PELVIS_GROUND_Z_M
        dx = p_map[:, 0] - bx
        dy = p_map[:, 1] - by
        cy, sy = math.cos(byaw), math.sin(byaw)
        base = np.empty((len(pts), 3), dtype=np.float32)
        base[:, 0] = (dx * cy + dy * sy).astype(np.float32)
        base[:, 1] = (-dx * sy + dy * cy).astype(np.float32)
        base[:, 2] = (p_map[:, 2] - z_floor_local).astype(np.float32)
    else:
        t_pl = T_PELVIS_LIVOX_NOMINAL if tuple(waist_q) == (0.0, 0.0, 0.0) else pelvis_from_livox(waist_q)
        r_pl = t_pl[:3, :3].astype(np.float32)
        p_pl = t_pl[:3, 3].astype(np.float32)
        base = pts.astype(np.float32) @ r_pl.T + p_pl
        base[:, 2] += PELVIS_GROUND_Z_M

    # Exclude G1 torso/head/arms/feet self-return box & blind near sphere
    r2_xy = base[:, 0] ** 2 + base[:, 1] ** 2
    in_body = (
        (base[:, 0] >= -0.36)
        & (base[:, 0] <= 0.36)
        & (np.abs(base[:, 1]) <= 0.36)
        & (base[:, 2] <= 1.60)
    )
    keep = (
        (~in_body)
        & (r2_xy >= min_range_m ** 2)
        & (r2_xy <= max_range_m ** 2)
        & (base[:, 2] >= min_height_m)
        & (base[:, 2] <= max_height_m)
    )
    obs = base[keep]

    # Forward corridor clearance for telemetry, progressive slowdown (1.25m), and human-safe hard brake (0.72m).
    front_m = compute_front_obstacle_m(obs)

    if len(obs) > max_points:
        step = max(1, len(obs) // max_points)
        obs = obs[::step][:max_points]
    return np.ascontiguousarray(obs, dtype=np.float32), front_m


def d435_points_to_base_obstacles_and_clear(
    pts_d435: np.ndarray,
    *,
    map_livox: Optional[np.ndarray] = None,
    waist_q: Sequence[float] = (0.0, 0.0, 0.0),
    pitch_offset_rad: float = 0.0,
    min_height_m: float = 0.22,
    max_height_m: float = 1.65,
    min_range_m: float = 0.35,
    max_range_m: float = 3.50,
    num_beams: int = 720,
) -> Tuple[np.ndarray, np.ndarray]:
    """Transform D435i 3D points (in ROS d435_link frame) into gravity-leveled base_link obstacles + verified clear ranges.

    Uses the exact rigid torso transform T_livox_d435 + live 6-DoF AS2 pose map_livox so walking pitch/roll
    sway never leaks floor pixels into Nav2 costmaps.
    Returns:
      - obs_base: float32 (M, 3) front obstacle points in [min_height_m, max_height_m], [min_range_m, max_range_m]
      - clear_ranges: float32 (num_beams,) max verified obstacle-free horizontal range (m) per beam (0.0 = unobserved)
    """
    clear_ranges = np.zeros(num_beams, dtype=np.float32)
    if pts_d435 is None or len(pts_d435) == 0:
        return np.empty((0, 3), dtype=np.float32), clear_ranges
    pts = np.asarray(pts_d435[:, :3], dtype=np.float64)
    finite = np.isfinite(pts[:, 0]) & np.isfinite(pts[:, 1]) & np.isfinite(pts[:, 2])
    pts = pts[finite]
    if len(pts) == 0:
        return np.empty((0, 3), dtype=np.float32), clear_ranges

    use_nom = tuple(waist_q) == (0.0, 0.0, 0.0) and abs(float(pitch_offset_rad)) < 1e-6
    t_pd = T_PELVIS_D435_NOMINAL if use_nom else pelvis_from_d435(waist_q, pitch_offset_rad=pitch_offset_rad)

    if map_livox is not None:
        m = np.asarray(map_livox, dtype=np.float64)
        t_ld = T_LIVOX_D435_NOMINAL if use_nom else (np.linalg.inv(pelvis_from_livox(waist_q)) @ t_pd)
        m_d435 = m @ t_ld
        p_map = pts @ m_d435[:3, :3].T + m_d435[:3, 3]
        bx, by, bz, _br, _bp, byaw = map_pelvis_from_map_livox(m, waist_q=waist_q)
        z_floor_local = bz - PELVIS_GROUND_Z_M
        dx = p_map[:, 0] - bx
        dy = p_map[:, 1] - by
        cy, sy = math.cos(byaw), math.sin(byaw)
        base = np.empty((len(pts), 3), dtype=np.float32)
        base[:, 0] = (dx * cy + dy * sy).astype(np.float32)
        base[:, 1] = (-dx * sy + dy * cy).astype(np.float32)
        base[:, 2] = (p_map[:, 2] - z_floor_local).astype(np.float32)
    else:
        r_pd = t_pd[:3, :3].astype(np.float32)
        p_pd = t_pd[:3, 3].astype(np.float32)
        base = pts.astype(np.float32) @ r_pd.T + p_pd
        base[:, 2] += PELVIS_GROUND_Z_M

    r = np.hypot(base[:, 0], base[:, 1])
    in_body = (
        (base[:, 0] >= -0.34)
        & (base[:, 0] <= 0.34)
        & (np.abs(base[:, 1]) <= 0.34)
        & (base[:, 2] <= 1.60)
    )
    # Range-adaptive lower height threshold: keep strict 0.22m near feet (r<=1.5m) for zero floor leak,
    # and relax to 0.18m at r>1.5m so downward-pitched D435i detects pedestrians/robots earlier at 2.2..3.0m.
    eff_min_h = np.where(r > 1.50, min(float(min_height_m), 0.18), float(min_height_m))
    obs_mask = (
        (~in_body)
        & (base[:, 0] > 0.15)
        & (r >= float(min_range_m))
        & (r <= float(max_range_m))
        & (base[:, 2] >= eff_min_h)
        & (base[:, 2] <= float(max_height_m))
    )
    obs = np.ascontiguousarray(base[obs_mask], dtype=np.float32)

    # Verified clear-space rays: valid floor points (z in [-0.20, eff_min_h)) or distant valid points (r > max_range_m)
    # prove the space along that angular beam is genuinely observable and clear up to r.
    clr_mask = (
        (~in_body)
        & (base[:, 0] > 0.20)
        & (r >= float(min_range_m))
        & (
            ((base[:, 2] >= -0.20) & (base[:, 2] < eff_min_h))
            | ((r > float(max_range_m)) & (base[:, 2] >= -0.20) & (base[:, 2] <= 2.2))
        )
    )
    if np.any(clr_mask):
        c_ang = np.arctan2(base[clr_mask, 1], base[clr_mask, 0])
        c_beams = np.floor((c_ang + math.pi) * (float(num_beams) / math.tau)).astype(np.int32) % num_beams
        c_r = np.minimum(r[clr_mask], float(max_range_m)).astype(np.float32)
        beam_cnt = np.bincount(c_beams, minlength=num_beams)
        np.maximum.at(clear_ranges, c_beams, c_r)
        clear_ranges[beam_cnt < 2] = 0.0
        # Bridge 1..1.5 deg horizontal stride gaps across adjacent 0.5 deg beams (circular +/-2 beams)
        dilated = clear_ranges.copy()
        for shift in (-2, -1, 1, 2):
            dilated = np.maximum(dilated, np.roll(clear_ranges, shift))
        clear_ranges = dilated

    # Never allow a clear-space ray to punch through behind an obstacle (bridge +/-2 beams around every obstacle hit)
    if len(obs) > 0:
        o_ang = np.arctan2(obs[:, 1], obs[:, 0])
        o_beams = np.floor((o_ang + math.pi) * (float(num_beams) / math.tau)).astype(np.int32) % num_beams
        o_r = np.hypot(obs[:, 0], obs[:, 1]).astype(np.float32)
        obs_min_r = np.full(num_beams, np.inf, dtype=np.float32)
        np.minimum.at(obs_min_r, o_beams, o_r)
        obs_near = obs_min_r.copy()
        for shift in (-2, -1, 1, 2):
            obs_near = np.minimum(obs_near, np.roll(obs_min_r, shift))
        has_obs = np.isfinite(obs_near)
        clear_ranges[has_obs] = np.minimum(clear_ranges[has_obs], obs_near[has_obs])
        # Fill 1-beam horizontal stride gaps on obstacles so Nav2 sees a solid wall without comb-tooth leaks
        # by returning obs directly (and capping clear_ranges at obs_near so no beam clears past an obstacle).
    return obs, clear_ranges


def obstacles_to_laserscan_ranges(
    obs_base: np.ndarray,
    *,
    num_beams: int = 720,
    min_range_m: float = 0.38,
    max_range_m: float = 10.0,
    depth_bin_m: float = 0.14,
    min_support_pts: int = 2,
    blind_front_half_angle_deg: float = 0.0,
    clear_ranges_override: Optional[np.ndarray] = None,
    clear_inf_thresh_m: float = 2.6,
) -> np.ndarray:
    """Project gravity-leveled 3D obstacle points [0.22..1.65m] into a denoised 360-deg 2D LaserScan.

    - Uses 3x3 polar neighborhood voting (beam +/-1, depth_bin +/-1) to strip isolated single-point
      LiDAR/depth speckles while preserving every real obstacle (robots, legs, chairs, tables, walls).
    - Outside any unobservable blind sector, fills obstacle-free beams with +inf so Nav2 ObstacleLayer
      (inf_is_valid=true) clears dynamic ghosts in a single frame.
    - Inside [-blind_front_half_angle_deg, +blind_front_half_angle_deg] (e.g. +/-48 deg for G1 MID-360
      front occlusion), defaults unobserved beams to NaN (never falsely raytrace-erasing costmaps!), and
      only clears beams where clear_ranges_override (e.g. D435i depth) verified obstacle-free space.
    """
    ranges = np.full(num_beams, np.inf, dtype=np.float32)
    blind_deg = max(0.0, float(blind_front_half_angle_deg))
    if blind_deg > 0.0:
        beam_angles = -math.pi + (np.arange(num_beams, dtype=np.float32) + 0.5) * (math.tau / float(num_beams))
        blind_mask = np.abs(beam_angles) <= math.radians(blind_deg)
        ranges[blind_mask] = np.nan
        if clear_ranges_override is not None and len(clear_ranges_override) == num_beams:
            clr = np.asarray(clear_ranges_override, dtype=np.float32)
            has_clr = blind_mask & np.isfinite(clr) & (clr >= float(min_range_m))
            if np.any(has_clr):
                full_clr = has_clr & (clr >= float(clear_inf_thresh_m))
                part_clr = has_clr & (~full_clr)
                ranges[full_clr] = np.inf
                ranges[part_clr] = clr[part_clr]

    if obs_base is None or len(obs_base) == 0:
        return ranges

    xy = np.asarray(obs_base[:, :2], dtype=np.float32)
    r = np.hypot(xy[:, 0], xy[:, 1])
    valid = np.isfinite(r) & (r >= float(min_range_m)) & (r < float(max_range_m))
    if not np.any(valid):
        return ranges

    xy = xy[valid]
    r = r[valid]
    ang = np.arctan2(xy[:, 1], xy[:, 0])  # [-pi, pi]
    beam_f = (ang + math.pi) * (float(num_beams) / math.tau)
    beams = np.floor(beam_f).astype(np.int32) % num_beams

    if min_support_pts > 1:
        n_dbins = max(4, int(math.ceil(float(max_range_m) / max(0.05, float(depth_bin_m)))) + 1)
        dbins = np.clip(np.floor(r / float(depth_bin_m)).astype(np.int32), 0, n_dbins - 1)
        counts = np.zeros((num_beams, n_dbins), dtype=np.int32)
        np.add.at(counts, (beams, dbins), 1)
        # Sum 3x3 neighborhood (circular in beam, clamped in depth)
        c_beam = counts + np.roll(counts, 1, axis=0) + np.roll(counts, -1, axis=0)
        padded = np.pad(c_beam, ((0, 0), (1, 1)), mode="constant", constant_values=0)
        nbr = padded[:, :-2] + padded[:, 1:-1] + padded[:, 2:]
        keep = nbr[beams, dbins] >= int(min_support_pts)
        if not np.any(keep):
            return ranges
        beams = beams[keep]
        r = r[keep]

    # Use fmin (NOT minimum) so real obstacle hits always overwrite NaN blind-cone placeholders!
    np.fmin.at(ranges, beams, r)
    return ranges
