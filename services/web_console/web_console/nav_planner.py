"""Persistent 2D terrain costmap & 8-connected weighted A* global planner.

Directly adapted from the verified openloong_final navigation stack
(openloong_global_planner/grid_map.py + astar.py + terrain_analysis ground quantile logic)
for AgiBot Lingxi X2 Ultra (chest RoboSense E1R, sensor height ~0.94m).
Zero mandatory heavy dependencies: pure NumPy with optional OpenCV acceleration.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
import heapq
import math
import time
from typing import Any, Dict, List, Optional, Tuple

X2_FOOTPRINT_RADIUS_M = 0.38

try:
    import numpy as np  # type: ignore
except ImportError:  # pragma: no cover
    np = None  # type: ignore

try:
    import cv2  # type: ignore
except ImportError:  # pragma: no cover
    cv2 = None  # type: ignore


_SQRT2 = math.sqrt(2.0)
_SQRT2_MINUS_1 = _SQRT2 - 1.0
_NEIGHBORS_8 = (
    (1, 0, 1.0),
    (-1, 0, 1.0),
    (0, 1, 1.0),
    (0, -1, 1.0),
    (1, 1, _SQRT2),
    (1, -1, _SQRT2),
    (-1, 1, _SQRT2),
    (-1, -1, _SQRT2),
)


def _distance_transform_m(free_mask: Any, resolution: float, max_dist_m: float = 2.5) -> Any:
    """Compute Euclidean (via cv2) or 8-neighbor Chamfer distance to nearest obstacle in meters."""
    if cv2 is not None:
        free_u8 = free_mask.astype(np.uint8)
        return (cv2.distanceTransform(free_u8, cv2.DIST_L2, 5) * np.float32(resolution)).astype(np.float32)

    h, w = free_mask.shape
    inf = float(max_dist_m + resolution * 2.0)
    dist = np.where(free_mask, inf, 0.0).astype(np.float32)
    steps = max(1, min(36, int(math.ceil(max_dist_m / max(1e-3, resolution))) + 1))
    d1 = float(resolution)
    d2 = float(resolution * 1.41421356)
    for _ in range(steps):
        p = np.pad(dist, 1, mode="constant", constant_values=inf)
        cand = np.minimum(dist, p[0:h, 1 : w + 1] + d1)
        cand = np.minimum(cand, p[2 : h + 2, 1 : w + 1] + d1)
        cand = np.minimum(cand, p[1 : h + 1, 0:w] + d1)
        cand = np.minimum(cand, p[1 : h + 1, 2 : w + 2] + d1)
        cand = np.minimum(cand, p[0:h, 0:w] + d2)
        cand = np.minimum(cand, p[0:h, 2 : w + 2] + d2)
        cand = np.minimum(cand, p[2 : h + 2, 0:w] + d2)
        cand = np.minimum(cand, p[2 : h + 2, 2 : w + 2] + d2)
        if np.allclose(cand, dist, atol=1e-4):
            break
        dist = cand
    return dist


def compute_terrain_elevation_xyzi(
    points_xyz: Any,
    *,
    robot_z: float = 0.0,
    sensor_height_m: float = 0.94,
    tile_size_m: float = 0.60,
    quantile_z: float = 0.20,
    max_ground_lift_m: float = 0.16,
    min_rel_z: float = -0.35,
    max_rel_z: float = 1.45,
) -> Any:
    """Compute openloong_final-style tilted-plane + local-quantile ground-relative elevation (x, y, z, elev).

    Fits a robust 2D tilted floor plane (a*x + b*y + c) first so slight IMU pitch/roll drift across
    large 60m+ floors never lifts far rooms above the obstacle threshold, then refines per-tile local
    ground clamped around the fitted plane while stripping ceilings (> max_rel_z) and glass ghosts.
    """
    if np is None or points_xyz is None or len(points_xyz) == 0:
        return np.empty((0, 4), dtype=np.float32) if np is not None else []
    pts = np.asarray(points_xyz, dtype=np.float32)
    if pts.ndim != 2 or pts.shape[1] < 3:
        return np.empty((0, 4), dtype=np.float32)
    pts = pts[np.isfinite(pts[:, :3]).all(axis=1)]
    if pts.shape[0] == 0:
        return np.empty((0, 4), dtype=np.float32)

    z_all = pts[:, 2]
    z_p05 = float(np.percentile(z_all, 5))
    z_p15 = float(np.percentile(z_all, 15))
    z_p55 = float(np.percentile(z_all, 55))

    def _hist_mode(z_vals: Any, bin_size: float = 0.05) -> float:
        if len(z_vals) < 8:
            return float(np.median(z_vals)) if len(z_vals) > 0 else 0.0
        lo_v, hi_v = float(np.percentile(z_vals, 2)), float(np.percentile(z_vals, 98))
        if hi_v - lo_v < bin_size:
            return float(np.median(z_vals))
        bins = np.arange(lo_v, hi_v + bin_size, bin_size)
        if len(bins) < 2:
            return float(np.median(z_vals))
        hist, edges = np.histogram(z_vals, bins=bins)
        k = int(np.argmax(hist))
        return 0.5 * float(edges[k] + edges[k + 1])

    # 1) Robust rough floor height immune to sparse below-floor glass reflections
    expected_floor_a = float(robot_z) - float(sensor_height_m)
    if z_p15 < -0.35:
        # FAST-LIO2 /cloud_registered frame (z=0 at chest ~0.94m above floor)
        near_expected = z_all[(z_all >= expected_floor_a - 0.65) & (z_all <= expected_floor_a + 0.65)]
        if len(near_expected) >= 20:
            rough_floor = _hist_mode(near_expected, bin_size=0.05)
        else:
            rough_floor = max(expected_floor_a - 0.45, min(expected_floor_a + 0.45, z_p15))
    else:
        low_band = z_all[(z_all >= z_p05 - 0.05) & (z_all <= min(z_p55 + 0.10, z_p05 + 0.60))]
        if len(low_band) >= 20:
            rough_floor = _hist_mode(low_band, bin_size=0.05)
        else:
            rough_floor = z_p05 if abs(z_p15 - z_p05) <= 0.25 else z_p15

    # 2) IRLS 2D tilted floor plane fit (absorbs 0.5-3 deg FAST-LIO2 pitch/roll drift across 60m+ floors)
    pa = 0.0
    pb = 0.0
    pc = float(rough_floor)
    if pts.shape[0] >= 24:
        x_all = pts[:, 0].astype(np.float64)
        y_all = pts[:, 1].astype(np.float64)
        z_f64 = z_all.astype(np.float64)
        for tol in (0.35, 0.16, 0.09):
            resid = z_f64 - (pa * x_all + pb * y_all + pc)
            inlier = np.abs(resid) < tol
            n_in = int(inlier.sum())
            if n_in < 20:
                break
            xi, yi, zi = x_all[inlier], y_all[inlier], z_f64[inlier]
            if (float(xi.max() - xi.min()) < 1.0) and (float(yi.max() - yi.min()) < 1.0):
                break
            if n_in > 25_000:
                step = max(1, n_in // 25_000)
                xi, yi, zi = xi[::step], yi[::step], zi[::step]
            mat = np.column_stack((xi, yi, np.ones(len(xi), dtype=np.float64)))
            try:
                ca, cb, cc = np.linalg.lstsq(mat, zi, rcond=None)[0]
                if math.isfinite(ca) and math.isfinite(cb) and math.isfinite(cc) and math.hypot(ca, cb) <= 0.09:
                    pa, pb, pc = float(ca), float(cb), float(cc)
            except Exception:
                break

    z_plane_all = (pa * pts[:, 0] + pb * pts[:, 1] + pc).astype(np.float32)

    # 3) Filter out ceiling (> max_rel_z) & underground outliers (< min_rel_z) relative to tilted floor plane
    z_rel_rough = pts[:, 2] - z_plane_all
    band = (z_rel_rough >= min_rel_z) & (z_rel_rough <= max_rel_z)
    pts = pts[band]
    z_plane = z_plane_all[band]
    if pts.shape[0] == 0:
        return np.empty((0, 4), dtype=np.float32)

    # 4) Coarse tile local quantile ground height clamped around z_plane(tile) +/- max_ground_lift_m
    eff_tile = max(0.25, float(tile_size_m))
    tx = np.floor(pts[:, 0] / eff_tile).astype(np.int32)
    ty = np.floor(pts[:, 1] / eff_tile).astype(np.int32)
    keys = (tx.astype(np.int64) << 32) ^ (ty.astype(np.int64) & 0xFFFFFFFF)
    order = np.argsort(keys, kind="mergesort")
    sorted_keys = keys[order]
    sorted_z = pts[order, 2]
    sorted_zp = z_plane[order]
    uniq_idx = np.flatnonzero(np.concatenate(([True], sorted_keys[1:] != sorted_keys[:-1])))
    ends = np.concatenate((uniq_idx[1:], [len(sorted_keys)]))

    tile_ground = z_plane.copy()
    q = max(0.05, min(0.35, float(quantile_z)))
    lift = float(max_ground_lift_m)
    for s_i, e_i in zip(uniq_idx.tolist(), ends.tolist()):
        cnt = e_i - s_i
        if cnt >= 4:
            zs = sorted_z[s_i:e_i]
            zp_ref = float(sorted_zp[s_i])
            g_est = float(np.quantile(zs, q))
            # Limit ground lift around the local floor plane so solid tables/walls aren't treated as floor
            g_clamped = max(zp_ref - lift, min(zp_ref + lift, g_est))
            tile_ground[order[s_i:e_i]] = g_clamped

    elev = np.maximum(0.0, pts[:, 2] - tile_ground).astype(np.float32)
    return np.column_stack((pts[:, 0], pts[:, 1], pts[:, 2], elev)).astype(np.float32)


class PersistentGridMap:
    """Maintains persistent 2D log-odds terrain occupancy, static/virtual obstacles, and Euclidean costmap."""

    def __init__(
        self,
        width_m: float = 48.0,
        height_m: float = 48.0,
        resolution: float = 0.10,
        origin_x: float = -24.0,
        origin_y: float = -24.0,
        obstacle_height_thre: float = 0.22,
        inflation_radius_m: float = X2_FOOTPRINT_RADIUS_M,
        soft_inflation_radius_m: float = 0.60,
        soft_cost_weight: float = 4.0,
        unknown_cost_factor: float = 1.35,
        allow_unknown: bool = True,
        l_occ: float = 0.85,
        l_free: float = -0.45,
        l_ray_free: float = -0.35,
        l_min: float = -3.0,
        l_max: float = 4.0,
        occ_thresh: float = 0.40,
        min_obs_points_per_cell: int = 2,
        raytrace_max_range_m: float = 10.0,
    ) -> None:
        self.resolution = max(0.05, float(resolution))
        self.nx = max(16, int(round(float(width_m) / self.resolution)))
        self.ny = max(16, int(round(float(height_m) / self.resolution)))
        self.origin_x = float(origin_x)
        self.origin_y = float(origin_y)

        self.obstacle_height_thre = float(obstacle_height_thre)
        self.inflation_radius_m = float(inflation_radius_m)
        self.soft_inflation_radius_m = max(float(soft_inflation_radius_m), self.inflation_radius_m)
        self.soft_cost_weight = float(soft_cost_weight)
        self.unknown_cost_factor = max(1.0, float(unknown_cost_factor))
        self.allow_unknown = bool(allow_unknown)

        self.l_occ = float(l_occ)
        self.l_free = float(l_free)
        self.l_ray_free = float(l_ray_free)
        self.l_min = float(l_min)
        self.l_max = float(l_max)
        self.occ_thresh = float(occ_thresh)
        self.min_obs_points_per_cell = max(1, int(min_obs_points_per_cell))
        self.raytrace_max_range_m = max(1.0, float(raytrace_max_range_m))

        self.observed = np.zeros((self.ny, self.nx), dtype=bool)
        self.logodds = np.zeros((self.ny, self.nx), dtype=np.float32)
        self.added_obstacles_mask = np.zeros((self.ny, self.nx), dtype=bool)
        self.static_obstacles_mask = np.zeros((self.ny, self.nx), dtype=bool)
        self.dynamic_obstacles_ts = np.zeros((self.ny, self.nx), dtype=np.float64)

        self._raw_occ = np.zeros((self.ny, self.nx), dtype=bool)
        self._dist_m = np.full((self.ny, self.nx), 100.0, dtype=np.float32)
        self._lethal = np.zeros((self.ny, self.nx), dtype=bool)
        self._traversal_cost = np.ones((self.ny, self.nx), dtype=np.float32)
        self._dirty = True
        self.version: int = 0

    def in_bounds(self, gx: int, gy: int) -> bool:
        return 0 <= gx < self.nx and 0 <= gy < self.ny

    def world_to_grid(self, x: float, y: float) -> Tuple[int, int]:
        gx = int(math.floor((float(x) - self.origin_x) / self.resolution))
        gy = int(math.floor((float(y) - self.origin_y) / self.resolution))
        return gx, gy

    def grid_to_world(self, gx: int, gy: int) -> Tuple[float, float]:
        wx = self.origin_x + (float(gx) + 0.5) * self.resolution
        wy = self.origin_y + (float(gy) + 0.5) * self.resolution
        return wx, wy

    def _points_to_indices(self, xy: Any) -> Tuple[Any, Any, Any]:
        xy64 = np.asarray(xy, dtype=np.float64)
        gx = np.floor((xy64[:, 0] - self.origin_x) / self.resolution).astype(np.int32)
        gy = np.floor((xy64[:, 1] - self.origin_y) / self.resolution).astype(np.int32)
        valid = (gx >= 0) & (gx < self.nx) & (gy >= 0) & (gy < self.ny)
        return gx[valid], gy[valid], valid

    def _compute_raytrace_free_mask(
        self,
        robot_xy: Tuple[float, float],
        pts_xy: Any,
        confirmed_obs_pt: Any,
        is_free_pt: Any,
        obs_mask: Any,
        num_bins: int = 360,
    ) -> Any:
        """OpenLoong/Nav2-style 360-bin (1 deg) 2D polar raytrace clearing up to observed walls.

        Uses cv2.line when OpenCV is available (fast C rasterizer) with pure-NumPy fallback.
        Stops 1.5 cells before nearest obstacle in each 1-deg sector so walls never erode.
        """
        rgx, rgy = self.world_to_grid(robot_xy[0], robot_xy[1])
        if not self.in_bounds(rgx, rgy) or len(pts_xy) == 0:
            return np.zeros((self.ny, self.nx), dtype=bool)
        dx = pts_xy[:, 0] - float(robot_xy[0])
        dy = pts_xy[:, 1] - float(robot_xy[1])
        dist = np.hypot(dx, dy)
        in_range = (dist >= 0.25) & (dist <= self.raytrace_max_range_m)
        if not np.any(in_range):
            return np.zeros((self.ny, self.nx), dtype=bool)

        dx_r = dx[in_range]
        dy_r = dy[in_range]
        dist_r = dist[in_range]
        obs_r = confirmed_obs_pt[in_range]
        free_r = is_free_pt[in_range] & (~obs_r)

        step_rad = (2.0 * math.pi) / float(num_bins)
        bins = np.clip(np.floor((np.arctan2(dy_r, dx_r) + math.pi) / step_rad).astype(np.int32), 0, num_bins - 1)
        min_obs_d = np.full(num_bins, np.inf, dtype=np.float32)
        if np.any(obs_r):
            np.minimum.at(min_obs_d, bins[obs_r], dist_r[obs_r].astype(np.float32))
        max_free_d = np.zeros(num_bins, dtype=np.float32)
        if np.any(free_r):
            np.maximum.at(max_free_d, bins[free_r], dist_r[free_r].astype(np.float32))

        margin = 1.5 * self.resolution
        clear_d = np.where(
            np.isfinite(min_obs_d),
            np.maximum(0.0, min_obs_d - margin),
            np.minimum(max_free_d, self.raytrace_max_range_m * 0.85),
        )
        active = np.flatnonzero(clear_d >= 0.25)
        if active.size == 0:
            return np.zeros((self.ny, self.nx), dtype=bool)

        angs = -math.pi + (active.astype(np.float32) + 0.5) * step_rad
        cos_a = np.cos(angs)
        sin_a = np.sin(angs)
        if cv2 is not None:
            ray_u8 = np.zeros((self.ny, self.nx), dtype=np.uint8)
            rx0, ry0 = float(robot_xy[0]), float(robot_xy[1])
            ds = clear_d[active]
            ex_arr = np.clip(
                np.floor(((rx0 + cos_a * ds) - self.origin_x) / self.resolution).astype(np.int32),
                0,
                self.nx - 1,
            )
            ey_arr = np.clip(
                np.floor(((ry0 + sin_a * ds) - self.origin_y) / self.resolution).astype(np.int32),
                0,
                self.ny - 1,
            )
            for ex, ey in zip(ex_arr.tolist(), ey_arr.tolist()):
                cv2.line(ray_u8, (rgx, rgy), (ex, ey), 1, thickness=1)
            return (ray_u8 > 0) & (~obs_mask)

        ray_mask = np.zeros((self.ny, self.nx), dtype=bool)
        max_d = float(clear_d[active].max())
        step_m = self.resolution * 0.75
        n_steps = max(2, int(math.ceil(max_d / step_m)))
        radii = np.linspace(0.10, max_d, n_steps, dtype=np.float32)[None, :]  # (1, S)
        valid_r = radii <= clear_d[active][:, None]  # (B, S)
        rx0, ry0 = float(robot_xy[0]), float(robot_xy[1])
        wx = rx0 + cos_a[:, None] * radii
        wy = ry0 + sin_a[:, None] * radii
        gx = np.floor((wx[valid_r] - self.origin_x) / self.resolution).astype(np.int32)
        gy = np.floor((wy[valid_r] - self.origin_y) / self.resolution).astype(np.int32)
        inb = (gx >= 0) & (gx < self.nx) & (gy >= 0) & (gy < self.ny)
        if np.any(inb):
            ray_mask[gy[inb], gx[inb]] = True
        ray_mask &= ~obs_mask
        return ray_mask

    def update_from_terrain_points(
        self,
        points_xyzi: Any,
        *,
        robot_xy: Optional[Tuple[float, float]] = None,
    ) -> bool:
        """Update persistent terrain log-odds from (x, y, z, elev_above_ground) with 2D raytrace clearing."""
        if np is None or points_xyzi is None or len(points_xyzi) == 0:
            return False
        pts = np.asarray(points_xyzi, dtype=np.float32)
        if pts.ndim != 2 or pts.shape[1] < 4:
            return False
        finite = np.isfinite(pts[:, 0]) & np.isfinite(pts[:, 1]) & np.isfinite(pts[:, 3])
        if robot_xy is not None:
            dx, dy = pts[:, 0] - robot_xy[0], pts[:, 1] - robot_xy[1]
            # Do not accumulate body returns as obstacles or raytrace through them.
            finite &= (dx * dx + dy * dy > X2_FOOTPRINT_RADIUS_M ** 2) | (
                pts[:, 3] <= self.obstacle_height_thre
            )
        pts = pts[finite]
        if pts.shape[0] == 0:
            return False

        gx, gy, valid = self._points_to_indices(pts[:, :2])
        if gx.size == 0:
            return False
        pts_valid_xy = pts[valid, :2]
        elev = pts[valid, 3]

        is_obs = elev > self.obstacle_height_thre
        obs_mask = np.zeros((self.ny, self.nx), dtype=bool)
        if np.any(is_obs):
            if self.min_obs_points_per_cell <= 1:
                obs_mask[gy[is_obs], gx[is_obs]] = True
            else:
                obs_counts = np.zeros((self.ny, self.nx), dtype=np.int32)
                np.add.at(obs_counts, (gy[is_obs], gx[is_obs]), 1)
                obs_mask = obs_counts >= self.min_obs_points_per_cell

        is_free = (elev >= 0.0) & (~is_obs)
        free_mask = np.zeros((self.ny, self.nx), dtype=bool)
        if np.any(is_free):
            free_mask[gy[is_free], gx[is_free]] = True
        free_mask &= ~obs_mask

        confirmed_obs_pt = obs_mask[gy, gx]
        ray_mask = (
            self._compute_raytrace_free_mask(robot_xy, pts_valid_xy, confirmed_obs_pt, is_free, obs_mask)
            if robot_xy is not None
            else np.zeros((self.ny, self.nx), dtype=bool)
        )
        ray_only = ray_mask & (~free_mask) & (~obs_mask)

        if not np.any(obs_mask) and not np.any(free_mask) and not np.any(ray_only):
            return False

        prev_occ = self.logodds > self.occ_thresh
        prev_obs = self.observed.copy()
        self.observed |= obs_mask | free_mask | ray_only
        if np.any(obs_mask):
            self.logodds[obs_mask] = np.minimum(self.l_max, self.logodds[obs_mask] + self.l_occ)
        if np.any(free_mask):
            self.logodds[free_mask] = np.maximum(self.l_min, self.logodds[free_mask] + self.l_free)
        if np.any(ray_only):
            self.logodds[ray_only] = np.maximum(self.l_min, self.logodds[ray_only] + self.l_ray_free)

        new_occ = self.logodds > self.occ_thresh
        if not np.array_equal(prev_occ, new_occ) or not np.array_equal(prev_obs, self.observed):
            self._dirty = True
        return True

    def to_cropped_grayscale_grid(self, *, margin_m: float = 0.8) -> Tuple[Optional[Dict[str, Any]], Optional[Any]]:
        """Export observed log-odds terrain into a tightly cropped crisp uint8 grayscale grid (row 0 = top)."""
        if np is None:
            return None, None
        obs_eff = self.observed | self.added_obstacles_mask | self.static_obstacles_mask
        ys, xs = np.where(obs_eff)
        if len(xs) < 20:
            return None, None
        pad = max(2, int(math.ceil(float(margin_m) / self.resolution)))
        x0 = max(0, int(xs.min()) - pad)
        x1 = min(self.nx - 1, int(xs.max()) + pad)
        y0 = max(0, int(ys.min()) - pad)
        y1 = min(self.ny - 1, int(ys.max()) + pad)

        occ_sub = ((self.logodds[y0 : y1 + 1, x0 : x1 + 1] > self.occ_thresh)
                   | self.added_obstacles_mask[y0 : y1 + 1, x0 : x1 + 1]
                   | self.static_obstacles_mask[y0 : y1 + 1, x0 : x1 + 1])
        obs_sub = obs_eff[y0 : y1 + 1, x0 : x1 + 1]
        hgt, w = occ_sub.shape
        # Strip isolated 1-cell speckle obstacles for clean walls
        if hgt >= 3 and w >= 3 and np.any(occ_sub):
            oi = occ_sub.astype(np.uint8)
            p = np.pad(oi, 1, mode="constant", constant_values=0)
            nbrs = (
                p[0:hgt, 0:w] + p[0:hgt, 1 : w + 1] + p[0:hgt, 2 : w + 2]
                + p[1 : hgt + 1, 0:w] + p[1 : hgt + 1, 2 : w + 2]
                + p[2 : hgt + 2, 0:w] + p[2 : hgt + 2, 1 : w + 1] + p[2 : hgt + 2, 2 : w + 2]
            )
            occ_sub = occ_sub & (nbrs > 0)

        grid = np.full((hgt, w), 196, dtype=np.uint8)
        grid[obs_sub & (~occ_sub)] = 248
        grid[occ_sub] = 28
        flipped = np.ascontiguousarray(np.flipud(grid))
        meta = {
            "available": True,
            "source": "live_raytrace_grid",
            "resolution": round(self.resolution, 4),
            "width": int(w),
            "height": int(hgt),
            "origin": [
                round(self.origin_x + x0 * self.resolution, 3),
                round(self.origin_y + y0 * self.resolution, 3),
                0.0,
            ],
        }
        return meta, flipped

    def load_from_grayscale_grid(
        self,
        gray_top_down: Any,
        *,
        resolution: float,
        origin_x: float,
        origin_y: float,
    ) -> None:
        """Load a saved/edited 2D grayscale map (row 0 = top) directly into static_obstacles + observed."""
        if np is None or gray_top_down is None:
            return
        arr = np.asarray(gray_top_down, dtype=np.uint8)
        if arr.ndim != 2 or arr.shape[0] < 4 or arr.shape[1] < 4:
            return
        # Flip top-down image rows to bottom-up (+Y up) grid rows
        bottom_up = np.flipud(arr)
        gh, gw = bottom_up.shape
        self.resolution = max(0.05, float(resolution))
        self.nx = int(gw)
        self.ny = int(gh)
        self.origin_x = float(origin_x)
        self.origin_y = float(origin_y)
        self.observed = (bottom_up >= 220) | (bottom_up < 90)
        self.logodds = np.zeros((self.ny, self.nx), dtype=np.float32)
        self.logodds[bottom_up >= 220] = self.l_min
        self.static_obstacles_mask = bottom_up < 90
        self.added_obstacles_mask = np.zeros((self.ny, self.nx), dtype=bool)
        self.dynamic_obstacles_ts = np.zeros((self.ny, self.nx), dtype=np.float64)
        self._dirty = True
        self.recompute_costmap()

    def clear_terrain(self) -> None:
        self.observed.fill(False)
        self.logodds.fill(0.0)
        self.static_obstacles_mask.fill(False)
        self.dynamic_obstacles_ts.fill(0.0)
        self._dirty = True

    def update_dynamic_obstacles(
        self,
        world_xy: Any,
        *,
        now_mono: Optional[float] = None,
        ttl_s: float = 4.0,
        robot_xy: Optional[Tuple[float, float]] = None,
        min_points_per_cell: int = 1,
    ) -> bool:
        """Inject decaying live obstacle detections into dynamic layer without altering static map."""
        if np is None or world_xy is None or len(world_xy) == 0:
            return False
        now = float(now_mono) if now_mono is not None else time.monotonic()
        pts = np.asarray(world_xy, dtype=np.float64)[:, :2]
        finite = np.isfinite(pts).all(axis=1)
        if robot_xy is not None:
            dx = pts[:, 0] - float(robot_xy[0])
            dy = pts[:, 1] - float(robot_xy[1])
            finite &= (dx * dx + dy * dy) > (X2_FOOTPRINT_RADIUS_M ** 2)
        pts = pts[finite]
        if len(pts) == 0:
            return False
        gx, gy, _ = self._points_to_indices(pts)
        if gx.size == 0:
            return False
        expiry = now + max(0.5, float(ttl_s))
        if min_points_per_cell <= 1:
            self.dynamic_obstacles_ts[gy, gx] = np.maximum(self.dynamic_obstacles_ts[gy, gx], expiry)
        else:
            cnts = np.zeros((self.ny, self.nx), dtype=np.int32)
            np.add.at(cnts, (gy, gx), 1)
            hit = cnts >= int(min_points_per_cell)
            if not np.any(hit):
                return False
            self.dynamic_obstacles_ts[hit] = np.maximum(self.dynamic_obstacles_ts[hit], expiry)
        self._dirty = True
        return True

    def expire_dynamic_obstacles(self, now_mono: Optional[float] = None) -> bool:
        if np is None:
            return False
        now = float(now_mono) if now_mono is not None else time.monotonic()
        expired = (self.dynamic_obstacles_ts > 0.0) & (self.dynamic_obstacles_ts <= now)
        if np.any(expired):
            self.dynamic_obstacles_ts[expired] = 0.0
            self._dirty = True
            return True
        return False

    def rasterize_device_footprints(self, devices: Dict[str, Any]) -> bool:
        """Mark calibrated device footprint_bounds / footprint_polygon as static obstacles (keep standing poses clear)."""
        if np is None or not devices:
            return False
        changed = False
        for dev in devices.values():
            bounds = getattr(dev, "footprint_bounds", None) or []
            if len(bounds) < 4:
                continue
            bx0, by0, bx1, by1 = [float(v) for v in bounds[:4]]
            gx0, gy0 = self.world_to_grid(min(bx0, bx1), min(by0, by1))
            gx1, gy1 = self.world_to_grid(max(bx0, bx1), max(by0, by1))
            gx0, gx1 = max(0, gx0), min(self.nx - 1, gx1)
            gy0, gy1 = max(0, gy0), min(self.ny - 1, gy1)
            if gx0 <= gx1 and gy0 <= gy1:
                self.static_obstacles_mask[gy0 : gy1 + 1, gx0 : gx1 + 1] = True
                self.observed[gy0 : gy1 + 1, gx0 : gx1 + 1] = True
                changed = True
            pose = getattr(dev, "pose", None)
            if pose is not None:
                px, py = float(getattr(pose, "x", 0.0)), float(getattr(pose, "y", 0.0))
                pgx, pgy = self.world_to_grid(px, py)
                r = max(1, int(math.ceil(0.30 / self.resolution)))
                for dy in range(-r, r + 1):
                    for dx in range(-r, r + 1):
                        if dx * dx + dy * dy <= r * r and self.in_bounds(pgx + dx, pgy + dy):
                            self.static_obstacles_mask[pgy + dy, pgx + dx] = False
        if changed:
            self._dirty = True
        return changed

    def _ensure_clean(self) -> None:
        if self._dirty:
            self.recompute_costmap()

    def recompute_costmap(self) -> None:
        """Recompute Euclidean distance transform, lethal mask, and traversal costs."""
        now_mono = time.monotonic()
        dyn_active = self.dynamic_obstacles_ts > now_mono
        raw_occ = (self.logodds > self.occ_thresh) | self.added_obstacles_mask | self.static_obstacles_mask | dyn_active
        obs_eff = self.observed | self.added_obstacles_mask | self.static_obstacles_mask | dyn_active
        self._raw_occ = raw_occ

        if np.any(raw_occ):
            dist_m = _distance_transform_m(~raw_occ, self.resolution, max_dist_m=self.soft_inflation_radius_m + 0.5)
        else:
            dist_m = np.full((self.ny, self.nx), 100.0, dtype=np.float32)
        self._dist_m = dist_m

        lethal = dist_m < np.float32(self.inflation_radius_m)
        if not self.allow_unknown:
            lethal |= ~obs_eff
        self._lethal = lethal

        cost = np.ones((self.ny, self.nx), dtype=np.float32)
        if self.soft_inflation_radius_m > self.inflation_radius_m:
            span = np.float32(self.soft_inflation_radius_m - self.inflation_radius_m)
            band = (~lethal) & (dist_m < np.float32(self.soft_inflation_radius_m))
            if np.any(band):
                ratio = (np.float32(self.soft_inflation_radius_m) - dist_m[band]) / span
                cost[band] += np.float32(self.soft_cost_weight) * (ratio * ratio)

        if self.allow_unknown and self.unknown_cost_factor > 1.0:
            cost[~obs_eff] *= np.float32(self.unknown_cost_factor)

        self._traversal_cost = cost
        self._dirty = False
        self.version += 1

    @property
    def raw_occ(self) -> Any:
        self._ensure_clean()
        return self._raw_occ

    @property
    def dist_m(self) -> Any:
        self._ensure_clean()
        return self._dist_m

    @property
    def lethal(self) -> Any:
        self._ensure_clean()
        return self._lethal

    @property
    def traversal_cost(self) -> Any:
        self._ensure_clean()
        return self._traversal_cost

    def to_occupancy_grid_int8_2d(self) -> Any:
        """Export 2D int8 OccupancyGrid (+Y up: -1 unknown, 0 free, 1..98 soft, 99 lethal, 100 raw)."""
        self._ensure_clean()
        obs_eff = self.observed | self.added_obstacles_mask | self.static_obstacles_mask
        grid = np.zeros((self.ny, self.nx), dtype=np.int8)
        grid[~obs_eff] = -1
        if self.soft_inflation_radius_m > self.inflation_radius_m:
            band = (~self._lethal) & (self._dist_m < np.float32(self.soft_inflation_radius_m))
            if np.any(band):
                d_over = np.maximum(np.float32(0.0), self._dist_m[band] - np.float32(self.inflation_radius_m))
                decay = np.exp(-3.8 * d_over)
                grid[band] = np.clip(np.round(98.0 * decay), 1, 98).astype(np.int8)
        grid[self._lethal] = 99
        grid[self._raw_occ] = 100
        return grid

    def to_grayscale_top_down(self) -> Any:
        """Export clean grayscale 2D map (row 0 = top, 196=unknown, 248=free, 28=obstacle)."""
        self._ensure_clean()
        obs_eff = self.observed | self.added_obstacles_mask | self.static_obstacles_mask
        gray = np.full((self.ny, self.nx), 196, dtype=np.uint8)
        gray[obs_eff & (~self._raw_occ)] = 248
        gray[self._raw_occ] = 28
        return np.flipud(gray)

    def has_data(self) -> bool:
        return bool(np.any(self.observed) or np.any(self.static_obstacles_mask) or np.any(self.added_obstacles_mask))


@dataclass
class PlanResult:
    success: bool
    path_world: List[Tuple[float, float]]
    snapped_start: Tuple[float, float]
    snapped_goal: Tuple[float, float]
    reason: str


def _octile_heuristic(gx: int, gy: int, tx: int, ty: int) -> float:
    dx = abs(gx - tx)
    dy = abs(gy - ty)
    if dx < dy:
        return float(dy) + _SQRT2_MINUS_1 * float(dx)
    return float(dx) + _SQRT2_MINUS_1 * float(dy)


def snap_start_cell(
    grid_map: PersistentGridMap,
    cell: Tuple[int, int],
    escape_radius_m: float = 0.70,
) -> Optional[Tuple[int, int]]:
    sx, sy = cell
    if not grid_map.in_bounds(sx, sy):
        return None
    lethal = grid_map.lethal
    if not lethal[sy, sx]:
        return (sx, sy)
    raw_occ = grid_map.raw_occ
    dist_m = grid_map.dist_m
    max_steps = max(1, int(math.ceil(escape_radius_m / grid_map.resolution)))
    visited = {(sx, sy)}
    queue = deque([(sx, sy, 0)])
    best: Optional[Tuple[int, float, int, int]] = None
    while queue:
        cx, cy, depth = queue.popleft()
        if not lethal[cy, cx]:
            cand = (depth, -float(dist_m[cy, cx]), cx, cy)
            if best is None or cand < best:
                best = cand
            continue
        if depth >= max_steps:
            continue
        for dx, dy, _ in _NEIGHBORS_8:
            nx, ny = cx + dx, cy + dy
            if not grid_map.in_bounds(nx, ny) or (nx, ny) in visited:
                continue
            if raw_occ[ny, nx] and depth > 0:
                continue
            visited.add((nx, ny))
            queue.append((nx, ny, depth + 1))
    return (best[2], best[3]) if best is not None else None


def snap_goal_cell(
    grid_map: PersistentGridMap,
    cell: Tuple[int, int],
    snap_radius_m: float = 0.85,
) -> Optional[Tuple[int, int]]:
    gx, gy = cell
    if not grid_map.in_bounds(gx, gy):
        return None
    lethal = grid_map.lethal
    if not lethal[gy, gx]:
        return (gx, gy)
    max_cells = max(1, int(math.ceil(snap_radius_m / grid_map.resolution)))
    max_r2 = (snap_radius_m / grid_map.resolution) ** 2
    dist_m = grid_map.dist_m
    best: Optional[Tuple[float, float, int, int]] = None
    for dy in range(-max_cells, max_cells + 1):
        ny = gy + dy
        if ny < 0 or ny >= grid_map.ny:
            continue
        for dx in range(-max_cells, max_cells + 1):
            nx = gx + dx
            if nx < 0 or nx >= grid_map.nx:
                continue
            r2 = float(dx * dx + dy * dy)
            if r2 > max_r2 or lethal[ny, nx]:
                continue
            cand = (r2, -float(dist_m[ny, nx]), nx, ny)
            if best is None or cand < best:
                best = cand
    return (best[2], best[3]) if best is not None else None


def _line_is_clear(
    grid_map: PersistentGridMap,
    p0: Tuple[float, float],
    p1: Tuple[float, float],
    soft_margin_m: float = 0.08,
) -> bool:
    lethal = grid_map.lethal
    dist_m = grid_map.dist_m
    c0 = grid_map.world_to_grid(*p0)
    c1 = grid_map.world_to_grid(*p1)
    if not (grid_map.in_bounds(*c0) and grid_map.in_bounds(*c1)):
        return False
    endpoint_min = min(float(dist_m[c0[1], c0[0]]), float(dist_m[c1[1], c1[0]]))
    min_req = min(endpoint_min, grid_map.inflation_radius_m + soft_margin_m)
    dx, dy = p1[0] - p0[0], p1[1] - p0[1]
    length = math.hypot(dx, dy)
    steps = max(2, int(math.ceil(length / (0.5 * grid_map.resolution))))
    for i in range(steps + 1):
        t = float(i) / float(steps)
        gx, gy = grid_map.world_to_grid(p0[0] + t * dx, p0[1] + t * dy)
        if not grid_map.in_bounds(gx, gy) or lethal[gy, gx]:
            return False
        if float(dist_m[gy, gx]) + 1e-4 < min_req:
            return False
    return True


def _smooth_path_world(grid_map: PersistentGridMap, points: List[Tuple[float, float]]) -> List[Tuple[float, float]]:
    if len(points) <= 2:
        return list(points)
    smoothed = [points[0]]
    idx = 0
    last = len(points) - 1
    while idx < last:
        far = last
        while far > idx + 1:
            if _line_is_clear(grid_map, points[idx], points[far]):
                break
            far -= 1
        smoothed.append(points[far])
        idx = far
    return smoothed


def _resample_polyline(points: List[Tuple[float, float]], step_m: float = 0.25) -> List[Tuple[float, float]]:
    if len(points) <= 1 or step_m <= 0.0:
        return list(points)
    out = [points[0]]
    for p0, p1 in zip(points[:-1], points[1:]):
        dx, dy = p1[0] - p0[0], p1[1] - p0[1]
        seg_len = math.hypot(dx, dy)
        if seg_len < 1e-6:
            continue
        n_seg = max(1, int(math.ceil(seg_len / step_m)))
        for k in range(1, n_seg + 1):
            t = float(k) / float(n_seg)
            out.append((round(p0[0] + t * dx, 3), round(p0[1] + t * dy, 3)))
    return out


def plan_path_world(
    grid_map: PersistentGridMap,
    start_xy: Tuple[float, float],
    goal_xy: Tuple[float, float],
    escape_radius_m: float = 0.70,
    snap_radius_m: float = 0.85,
    resample_step_m: float = 0.25,
) -> PlanResult:
    """Run 8-connected weighted A* in world coordinates with start escape, goal snap, and smoothing."""
    start_raw = grid_map.world_to_grid(*start_xy)
    goal_raw = grid_map.world_to_grid(*goal_xy)
    if not grid_map.in_bounds(*start_raw):
        return PlanResult(False, [], start_xy, goal_xy, "start_out_of_bounds")
    if not grid_map.in_bounds(*goal_raw):
        return PlanResult(False, [], start_xy, goal_xy, "goal_out_of_bounds")

    start_cell = snap_start_cell(grid_map, start_raw, escape_radius_m=escape_radius_m)
    if start_cell is None:
        return PlanResult(False, [], start_xy, goal_xy, "start_blocked")
    goal_cell = snap_goal_cell(grid_map, goal_raw, snap_radius_m=snap_radius_m)
    if goal_cell is None:
        return PlanResult(False, [], grid_map.grid_to_world(*start_cell), goal_xy, "goal_blocked")

    snapped_start = start_xy if start_cell == start_raw else grid_map.grid_to_world(*start_cell)
    snapped_goal = goal_xy if goal_cell == goal_raw else grid_map.grid_to_world(*goal_cell)
    if start_cell == goal_cell:
        return PlanResult(True, [snapped_start, snapped_goal], snapped_start, snapped_goal, "ok")

    lethal = grid_map.lethal
    cost = grid_map.traversal_cost
    ny, nx = grid_map.ny, grid_map.nx
    total = nx * ny
    lethal_b = lethal.ravel().tobytes()
    cost_f = cost.ravel().tolist()
    inf_val = float("inf")
    g_score = [inf_val] * total
    parent = [-1] * total
    closed = bytearray(total)

    sx, sy = start_cell
    tx, ty = goal_cell
    start_idx = sy * nx + sx
    goal_idx = ty * nx + tx
    g_score[start_idx] = 0.0
    heappush = heapq.heappush
    heappop = heapq.heappop
    diag_diff = 0.4142135623730951
    heap: List[Tuple[float, float, int]] = [(_octile_heuristic(sx, sy, tx, ty), 0.0, start_idx)]

    found = False
    while heap:
        _, g_cur, cidx = heappop(heap)
        if closed[cidx]:
            continue
        if cidx == goal_idx:
            found = True
            break
        closed[cidx] = 1
        cy, cx = divmod(cidx, nx)
        c_cost = cost_f[cidx]
        for dx, dy, step_len in _NEIGHBORS_8:
            nx_c = cx + dx
            ny_c = cy + dy
            if nx_c < 0 or nx_c >= nx or ny_c < 0 or ny_c >= ny:
                continue
            nidx = ny_c * nx + nx_c
            if closed[nidx] or lethal_b[nidx]:
                continue
            if dx != 0 and dy != 0 and (lethal_b[cy * nx + nx_c] or lethal_b[ny_c * nx + cx]):
                continue
            tentative_g = g_cur + step_len * 0.5 * (c_cost + cost_f[nidx])
            if tentative_g < g_score[nidx]:
                g_score[nidx] = tentative_g
                parent[nidx] = cidx
                adx = abs(tx - nx_c)
                ady = abs(ty - ny_c)
                h_val = (adx + diag_diff * ady) if adx > ady else (ady + diag_diff * adx)
                heappush(heap, (tentative_g + h_val, tentative_g, nidx))

    if not found:
        return PlanResult(False, [], snapped_start, snapped_goal, "no_path_found")

    cells: List[Tuple[int, int]] = []
    cur = goal_idx
    while cur != -1:
        cy, cx = divmod(cur, nx)
        cells.append((cx, cy))
        if cur == start_idx:
            break
        cur = parent[cur]
    cells.reverse()

    raw_world = [grid_map.grid_to_world(gx, gy) for gx, gy in cells]
    raw_world[0] = snapped_start
    raw_world[-1] = snapped_goal
    smoothed = _smooth_path_world(grid_map, raw_world)
    resampled = _resample_polyline(smoothed, step_m=resample_step_m)
    return PlanResult(True, resampled, snapped_start, snapped_goal, "ok")
