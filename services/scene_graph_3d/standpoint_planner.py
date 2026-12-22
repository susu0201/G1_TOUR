"""Safe navigable standpoint planner around 3D object footprints."""

from __future__ import annotations

import math
from typing import Any, Dict, List, Optional, Sequence, Tuple


def _parse_bbox_xy(bbox_xy: Any) -> Optional[Tuple[float, float, float, float]]:
    if bbox_xy is None:
        return None
    if isinstance(bbox_xy, (list, tuple)):
        if len(bbox_xy) >= 4 and not isinstance(bbox_xy[0], (list, tuple)):
            x0, y0, x1, y1 = [float(v) for v in bbox_xy[:4]]
            return (min(x0, x1), min(y0, y1), max(x0, x1), max(y0, y1))
        if (
            len(bbox_xy) >= 2
            and isinstance(bbox_xy[0], (list, tuple))
            and isinstance(bbox_xy[1], (list, tuple))
            and len(bbox_xy[0]) >= 2
            and len(bbox_xy[1]) >= 2
        ):
            x0, y0 = float(bbox_xy[0][0]), float(bbox_xy[0][1])
            x1, y1 = float(bbox_xy[1][0]), float(bbox_xy[1][1])
            return (min(x0, x1), min(y0, y1), max(x0, x1), max(y0, y1))
    return None


def _ray_exit_offset(
    cx: float,
    cy: float,
    ux: float,
    uy: float,
    bounds: Optional[Tuple[float, float, float, float]],
) -> float:
    """Distance along unit ray (ux, uy) from (cx, cy) to exit an AABB, or 0 if outside."""
    if bounds is None:
        return 0.0
    x0, y0, x1, y1 = bounds
    if not (x0 <= cx <= x1 and y0 <= cy <= y1):
        return 0.0
    tx = math.inf
    if ux > 1e-9:
        tx = (x1 - cx) / ux
    elif ux < -1e-9:
        tx = (x0 - cx) / ux
    ty = math.inf
    if uy > 1e-9:
        ty = (y1 - cy) / uy
    elif uy < -1e-9:
        ty = (y0 - cy) / uy
    exit_t = min(tx, ty)
    if not math.isfinite(exit_t) or exit_t < 0.0:
        return 0.0
    return float(exit_t)


def compute_safe_standpoint(
    center_xy: Sequence[float],
    bbox_xy: Any = None,
    nav_grid: Any = None,
    standoff_m: float = 1.05,
    min_clearance_m: float = 0.45,
) -> Dict[str, Any]:
    """Sample 16 angles at standoff radii and pick the safest navigable pose facing the object."""
    cx = float(center_xy[0])
    cy = float(center_xy[1])
    bounds = _parse_bbox_xy(bbox_xy)
    standoff = max(0.30, float(standoff_m))
    min_clear = max(0.0, float(min_clearance_m))

    radii: List[float] = []
    for r in (standoff, 1.25, 0.85):
        rf = float(r)
        if all(abs(rf - existing) > 1e-6 for existing in radii):
            radii.append(rf)

    angles = [math.radians(22.5 * i) for i in range(16)]
    grid_ready = bool(nav_grid is not None and hasattr(nav_grid, "has_data") and nav_grid.has_data())

    if grid_ready:
        raw_occ = nav_grid.raw_occ
        lethal = nav_grid.lethal
        dist_m = nav_grid.dist_m
        best_key: Optional[Tuple[int, float, float, int]] = None
        best_pose: Optional[Dict[str, Any]] = None

        for r in radii:
            r_diff = abs(r - standoff)
            for idx, theta in enumerate(angles):
                ux = math.cos(theta)
                uy = math.sin(theta)
                edge_offset = _ray_exit_offset(cx, cy, ux, uy, bounds)
                sx = cx + ux * (edge_offset + r)
                sy = cy + uy * (edge_offset + r)
                gx, gy = nav_grid.world_to_grid(sx, sy)
                if not nav_grid.in_bounds(gx, gy):
                    continue
                if bool(raw_occ[gy, gx]) or bool(lethal[gy, gx]):
                    continue
                clearance = float(dist_m[gy, gx])
                meets_min = 1 if clearance >= min_clear else 0
                key = (meets_min, round(clearance, 4), -round(r_diff, 4), -idx)
                if best_key is None or key > best_key:
                    best_key = key
                    yaw = math.atan2(cy - sy, cx - sx)
                    best_pose = {
                        "x": round(sx, 4),
                        "y": round(sy, 4),
                        "yaw": round(yaw, 4),
                        "clearance_m": round(clearance, 4),
                    }
        if best_pose is not None:
            return best_pose

    # Radial fallback facing the object
    edge_offset = _ray_exit_offset(cx, cy, 1.0, 0.0, bounds)
    sx = cx + (edge_offset + standoff)
    sy = cy
    yaw = math.atan2(cy - sy, cx - sx)
    return {
        "x": round(sx, 4),
        "y": round(sy, 4),
        "yaw": round(yaw, 4),
        "clearance_m": 0.0,
    }
