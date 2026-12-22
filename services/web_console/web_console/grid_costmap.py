"""Pure-stdlib PNG encoders, height-band 3D->2D occupancy grid projection & RViz costmap synthesis.

Includes ground-dominance transient obstacle filtering and trajectory free-space carving
so open room centers never accumulate ghost obstacles from bipedal stepping or moving passersby.
"""

from __future__ import annotations

import math
import struct
from typing import Any, Dict, List, Optional, Sequence, Tuple
import zlib

try:
    import numpy as np  # type: ignore
except ImportError:  # pragma: no cover - fallback when host Python lacks numpy
    np = None  # type: ignore

from .nav_planner import compute_terrain_elevation_xyzi


def _png_chunk(chunk_type: bytes, data: bytes) -> bytes:
    crc = zlib.crc32(chunk_type + data) & 0xFFFFFFFF
    return struct.pack(">I", len(data)) + chunk_type + data + struct.pack(">I", crc)


def encode_grayscale_png(width: int, height: int, gray_rows: Any) -> bytes:
    """Encode an (H, W) uint8 array into a compressed grayscale PNG."""
    w = int(width)
    h = int(height)
    if w <= 0 or h <= 0:
        raise ValueError(f"Invalid PNG dimensions: {w}x{h}")
    if np is not None:
        buf = (
            np.frombuffer(gray_rows, dtype=np.uint8)
            if isinstance(gray_rows, (bytes, bytearray, memoryview))
            else np.asarray(gray_rows, dtype=np.uint8)
        )
        arr = buf.reshape((h, w))
        raw = np.hstack([np.zeros((h, 1), dtype=np.uint8), arr]).tobytes()
    else:
        rows_b = bytes(gray_rows)
        raw = b"".join(b"\x00" + rows_b[r * w : (r + 1) * w] for r in range(h))
    ihdr = struct.pack(">IIBBBBB", w, h, 8, 0, 0, 0, 0)
    idat = zlib.compress(raw, level=4)
    return b"\x89PNG\r\n\x1a\n" + _png_chunk(b"IHDR", ihdr) + _png_chunk(b"IDAT", idat) + _png_chunk(b"IEND", b"")


def encode_rgba_png(width: int, height: int, rgba_rows: Any) -> bytes:
    """Encode an (H, W, 4) uint8 array into a transparent RGBA PNG (for costmap overlays)."""
    w = int(width)
    h = int(height)
    if w <= 0 or h <= 0:
        raise ValueError(f"Invalid RGBA PNG dimensions: {w}x{h}")
    if np is not None:
        buf = (
            np.frombuffer(rgba_rows, dtype=np.uint8)
            if isinstance(rgba_rows, (bytes, bytearray, memoryview))
            else np.asarray(rgba_rows, dtype=np.uint8)
        )
        arr = buf.reshape((h, w * 4))
        raw = np.hstack([np.zeros((h, 1), dtype=np.uint8), arr]).tobytes()
    else:
        rows_b = bytes(rgba_rows)
        stride = w * 4
        raw = b"".join(b"\x00" + rows_b[r * stride : (r + 1) * stride] for r in range(h))
    ihdr = struct.pack(">IIBBBBB", w, h, 8, 6, 0, 0, 0)
    idat = zlib.compress(raw, level=4)
    return b"\x89PNG\r\n\x1a\n" + _png_chunk(b"IHDR", ihdr) + _png_chunk(b"IDAT", idat) + _png_chunk(b"IEND", b"")


def estimate_ground(z: Any, bin_size: float = 0.04) -> float:
    if len(z) == 0:
        return 0.0
    lo, hi = float(np.percentile(z, 2)), float(np.percentile(z, 98))
    if hi - lo < bin_size:
        return float(np.median(z))
    bins = np.arange(lo, hi + bin_size, bin_size)
    if len(bins) < 2:
        return float(np.median(z))
    hist, edges = np.histogram(z, bins=bins)
    k = int(np.argmax(hist))
    return 0.5 * float(edges[k] + edges[k + 1])


def fit_ground_plane(
    xyz: Any,
    z0: float,
    tols: Tuple[float, ...] = (0.2, 0.08, 0.05),
) -> Tuple[float, float, float]:
    a = b = 0.0
    c = float(z0)
    if len(xyz) < 12:
        return a, b, c
    for tol in tols:
        resid = xyz[:, 2] - (a * xyz[:, 0] + b * xyz[:, 1] + c)
        m = np.abs(resid) < tol
        if int(m.sum()) < 6:
            break
        mat = np.c_[xyz[m, 0], xyz[m, 1], np.ones(int(m.sum()))]
        a, b, c = np.linalg.lstsq(mat, xyz[m, 2], rcond=None)[0]
    return float(a), float(b), float(c)


def _dilate3(mask: Any) -> Any:
    h, w = mask.shape
    padded = np.pad(mask, 1, mode="constant", constant_values=False)
    out = np.zeros_like(mask, dtype=bool)
    for dy in range(3):
        for dx in range(3):
            out |= padded[dy : dy + h, dx : dx + w]
    return out


def _erode3(mask: Any) -> Any:
    h, w = mask.shape
    padded = np.pad(mask, 1, mode="constant", constant_values=False)
    out = np.ones_like(mask, dtype=bool)
    for dy in range(3):
        for dx in range(3):
            out &= padded[dy : dy + h, dx : dx + w]
    return out


def project_points_to_grid_with_array(
    xyz: Any,
    *,
    res: float = 0.10,
    obs_min: float = 0.22,
    obs_max: float = 1.45,
    ground_tol: float = 0.18,
    min_points: int = 1,
    robot_z: float = 0.0,
    trajectory_xy: Optional[Sequence[Sequence[float]]] = None,
    clear_radius_m: float = 0.25,
) -> Tuple[Dict[str, Any], bytes, Any]:
    """Project (N, 3) points into a grayscale OccupancyGrid PNG + top-down uint8 array.

    Applies tilted-plane + local-quantile terrain elevation filtering (stripping ceilings),
    ground-dominance & isolated-speckle ghost suppression, and narrow walked-trajectory
    free-space carving (exempting persistent high-density walls with obs_count >= 6).
    """
    res = max(0.05, float(res))
    if np is None or len(xyz) == 0:
        img = np.full((32, 32), 180, dtype=np.uint8) if np is not None else b"\xb4" * (32 * 32)
        meta = {
            "available": False,
            "source": "projected_empty",
            "resolution": res,
            "width": 32,
            "height": 32,
            "origin": [-2.4, -2.4, 0.0],
        }
        return meta, encode_grayscale_png(32, 32, img), img

    xyzi = compute_terrain_elevation_xyzi(
        xyz,
        robot_z=robot_z,
        sensor_height_m=0.94,
        tile_size_m=0.80,
        quantile_z=0.20,
        max_ground_lift_m=0.16,
        min_rel_z=-0.35,
        max_rel_z=max(1.45, float(obs_max)),
    )
    if len(xyzi) == 0:
        g0 = estimate_ground(xyz[:, 2])
        a, b, c = fit_ground_plane(xyz, g0)
        h_rel = xyz[:, 2] - (a * xyz[:, 0] + b * xyz[:, 1] + c)
        pts_xy = xyz[:, :2]
    else:
        pts_xy = xyzi[:, :2]
        h_rel = xyzi[:, 3]

    xmin, ymin = (pts_xy.min(axis=0) - 0.8).tolist()
    xmax, ymax = (pts_xy.max(axis=0) + 0.8).tolist()
    span_max = max(xmax - xmin, ymax - ymin)
    if span_max / res > 1180.0:
        res = round(max(res, span_max / 1180.0), 4)
    w = max(8, min(1200, int(math.ceil((xmax - xmin) / res))))
    hgt = max(8, min(1200, int(math.ceil((ymax - ymin) / res))))

    ix = np.clip(((pts_xy[:, 0] - xmin) / res).astype(np.int32), 0, w - 1)
    iy = np.clip(((pts_xy[:, 1] - ymin) / res).astype(np.int32), 0, hgt - 1)

    eff_min_pts = max(1, int(min_points))
    if eff_min_pts == 1 and len(pts_xy) >= 6000:
        eff_min_pts = 2

    obs = (h_rel >= obs_min) & (h_rel <= obs_max)
    gnd = h_rel <= ground_tol
    obs_count = np.zeros((hgt, w), dtype=np.int32)
    if np.any(obs):
        np.add.at(obs_count, (iy[obs], ix[obs]), 1)
    gnd_count = np.zeros((hgt, w), dtype=np.int32)
    if np.any(gnd):
        np.add.at(gnd_count, (iy[gnd], ix[gnd]), 1)

    occupied = obs_count >= eff_min_pts
    # Clear transient ghost obstacle pixels that are overwhelmingly dominated by ground returns
    ghost_noise = occupied & (obs_count <= 3) & (gnd_count >= obs_count * 3)
    if np.any(ghost_noise):
        occupied = occupied & ~ghost_noise

    # OpenLoong-style isolated 1-cell speckle suppression on dense maps (keeps walls & pillars crisp)
    if len(pts_xy) >= 4000 and hgt >= 3 and w >= 3 and np.any(occupied):
        occ_i = occupied.astype(np.uint8)
        p = np.pad(occ_i, 1, mode="constant", constant_values=0)
        nbrs = (
            p[0:hgt, 0:w]
            + p[0:hgt, 1 : w + 1]
            + p[0:hgt, 2 : w + 2]
            + p[1 : hgt + 1, 0:w]
            + p[1 : hgt + 1, 2 : w + 2]
            + p[2 : hgt + 2, 0:w]
            + p[2 : hgt + 2, 1 : w + 1]
            + p[2 : hgt + 2, 2 : w + 2]
        )
        speckle = occupied & (obs_count <= 2) & (nbrs == 0)
        if np.any(speckle):
            occupied = occupied & ~speckle

    free = (gnd_count > 0) & ~occupied
    free = _erode3(_dilate3(free)) & ~occupied

    # P2: Narrow free-space carving along walked trajectory (default 0.25m), exempting persistent walls (obs_count >= 6)
    if trajectory_xy:
        rad_cells = max(1, int(math.ceil(max(0.10, float(clear_radius_m)) / res)))
        dy_grid, dx_grid = np.ogrid[-rad_cells : rad_cells + 1, -rad_cells : rad_cells + 1]
        disk_offsets = np.argwhere((dx_grid * dx_grid + dy_grid * dy_grid) <= rad_cells * rad_cells) - rad_cells
        for pt in trajectory_xy:
            if len(pt) < 2:
                continue
            cx = int(math.floor((float(pt[0]) - xmin) / res))
            cy = int(math.floor((float(pt[1]) - ymin) / res))
            ys = cy + disk_offsets[:, 0]
            xs = cx + disk_offsets[:, 1]
            inb = (xs >= 0) & (xs < w) & (ys >= 0) & (ys < hgt)
            if np.any(inb):
                vy = ys[inb]
                vx = xs[inb]
                carvable = obs_count[vy, vx] < 6
                if np.any(carvable):
                    occupied[vy[carvable], vx[carvable]] = False
                    free[vy[carvable], vx[carvable]] = True

    grid = np.full((hgt, w), 196, dtype=np.uint8)
    grid[free] = 248
    grid[occupied] = 28
    flipped = np.ascontiguousarray(np.flipud(grid))
    meta = {
        "available": True,
        "source": "projected_cloud",
        "resolution": round(res, 4),
        "width": w,
        "height": hgt,
        "origin": [round(float(xmin), 3), round(float(ymin), 3), 0.0],
    }
    return meta, encode_grayscale_png(w, hgt, flipped), flipped


def project_points_to_grid(
    xyz: Any,
    *,
    res: float = 0.10,
    obs_min: float = 0.22,
    obs_max: float = 1.45,
    ground_tol: float = 0.18,
    min_points: int = 1,
    robot_z: float = 0.0,
    trajectory_xy: Optional[Sequence[Sequence[float]]] = None,
    clear_radius_m: float = 0.25,
) -> Tuple[Dict[str, Any], bytes]:
    """Project (N, 3) points into a clean grayscale OccupancyGrid PNG."""
    meta, png_bytes, _gray = project_points_to_grid_with_array(
        xyz,
        res=res,
        obs_min=obs_min,
        obs_max=obs_max,
        ground_tol=ground_tol,
        min_points=min_points,
        robot_z=robot_z,
        trajectory_xy=trajectory_xy,
        clear_radius_m=clear_radius_m,
    )
    return meta, png_bytes


def _build_rviz_costmap_lut() -> Any:
    """Crisp 3-tier costmap RGBA lookup table (openloong_final style, index = value + 1 for -1..100).

    - -1 (unknown): transparent -> dark unknown slate background
    - 0 (free): transparent -> clean dark navy navigable floor (#1a2433)
    - 1..98 (soft safety buffer): steel-blue halo
    - 99 (inscribed robot radius): warm terracotta-amber border
    - 100 (hard obstacle / wall): vivid OpenLoong coral-red (#f55c4c)
    """
    if np is None:
        return None
    lut = np.zeros((102, 4), dtype=np.uint8)
    k = np.linspace(0.0, 1.0, 98)[:, None]
    lut[2:100, :3] = np.round((1.0 - k) * [42, 92, 156] + k * [76, 148, 224]).astype(np.uint8)
    lut[2:100, 3] = np.round(76 + 100 * k[:, 0]).astype(np.uint8)
    lut[100] = [172, 92, 54, 215]    # 99: inscribed footprint radius (terracotta-amber)
    lut[101] = [245, 92, 76, 248]    # 100: lethal wall / obstacle (coral-red)
    return lut


COSTMAP_LUT = _build_rviz_costmap_lut()


def _chamfer_distance_m(occ_mask: Any, res: float, max_dist_m: float) -> Any:
    """Fast pure-NumPy 8-neighbor Chamfer distance transform (meters) bounded by max_dist_m."""
    h, w = occ_mask.shape
    inf = float(max_dist_m + res * 2.0)
    dist = np.where(occ_mask, 0.0, inf).astype(np.float32)
    steps = max(1, min(32, int(math.ceil(max_dist_m / max(1e-3, res))) + 1))
    d1 = float(res)
    d2 = float(res * 1.41421356)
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


def synthesize_rviz_costmap_rgba(
    occ_mask_top_down: Any,
    *,
    res: float,
    inscribed_r: float = 0.30,
    inflation_r: float = 0.90,
    decay_factor: float = 3.0,
    clear_mask: Any = None,
) -> bytes:
    """Inflate a binary obstacle mask (row 0 = top) into an RViz-colored RGBA PNG using COSTMAP_LUT."""
    h, w = occ_mask_top_down.shape
    if not np.any(occ_mask_top_down):
        return encode_rgba_png(w, h, np.zeros((h, w, 4), dtype=np.uint8))
    dist_m = _chamfer_distance_m(occ_mask_top_down, res=res, max_dist_m=inflation_r)
    costs = np.zeros((h, w), dtype=np.int16)
    in_infl = (dist_m > inscribed_r) & (dist_m <= inflation_r)
    if np.any(in_infl):
        decay = np.exp(-float(decay_factor) * (dist_m[in_infl] - inscribed_r))
        costs[in_infl] = np.clip(np.round(98.0 * decay), 1, 98).astype(np.int16)
    costs[dist_m <= inscribed_r] = 99
    costs[occ_mask_top_down] = 100
    if clear_mask is not None:
        costs[clear_mask] = 0
    rgba = COSTMAP_LUT[np.clip(costs, -1, 100) + 1]
    return encode_rgba_png(w, h, rgba)
