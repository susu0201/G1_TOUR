"""Pure-CPU numpy + scipy.spatial.cKDTree trimmed ICP relocalization (zero C++ compile deps).

Ported cleanly from openloong_final/src/openloong_bringup/openloong_bringup/prior_reloc.py
with additional support for `.npy` prior maps (tour_guide cloud.npy format).
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from pathlib import Path
from typing import Any, List, Optional, Tuple

try:
    import numpy as np  # type: ignore
except ImportError:  # pragma: no cover
    np = None  # type: ignore

try:
    from scipy.ndimage import distance_transform_edt, maximum_filter1d
    from scipy.spatial import cKDTree  # type: ignore
except ImportError:  # pragma: no cover
    cKDTree = None  # type: ignore


def _require_numpy_scipy() -> None:
    if np is None or cKDTree is None:
        raise ImportError("prior_reloc requires numpy and scipy.spatial.cKDTree")


@dataclass
class RelocResult:
    T_map_from_odom: Any
    inlier_ratio: float
    rmse_m: float
    converged: bool
    matched_count: int

    def quality(self) -> Tuple[float, float]:
        # A slightly higher count of loose matches is not preferable to precise alignment.
        return self.inlier_ratio - 2.0 * self.rmse_m, -self.rmse_m

def make_se3_xy_yaw(x: float, y: float, z: float, yaw_rad: float) -> Any:
    _require_numpy_scipy()
    c, s = math.cos(yaw_rad), math.sin(yaw_rad)
    T = np.eye(4, dtype=np.float64)
    T[0, 0], T[0, 1] = c, -s
    T[1, 0], T[1, 1] = s, c
    T[0, 3], T[1, 3], T[2, 3] = float(x), float(y), float(z)
    return T


def se3_to_xyzyaw(T: Any) -> Tuple[float, float, float, float]:
    return float(T[0, 3]), float(T[1, 3]), float(T[2, 3]), math.atan2(float(T[1, 0]), float(T[0, 0]))


def voxel_downsample(pts_xyz: Any, voxel_size: float = 0.10) -> Any:
    _require_numpy_scipy()
    if pts_xyz is None or len(pts_xyz) == 0:
        return np.zeros((0, 3), dtype=np.float32)
    pts = np.asarray(pts_xyz, dtype=np.float64)[:, :3]
    pts = pts[np.isfinite(pts).all(axis=1)]
    if len(pts) == 0:
        return np.zeros((0, 3), dtype=np.float32)
    keys = np.floor(pts / float(voxel_size)).astype(np.int64)
    _, idx = np.unique(keys, axis=0, return_index=True)
    return pts[idx].astype(np.float32)


def load_prior_map(path: Path) -> Any:
    """Load prior 3D point cloud from `.npy`, `.npz`, or ASCII `.pcd` into finite (N, 3) float64."""
    _require_numpy_scipy()
    p = Path(path)
    if not p.is_file():
        raise FileNotFoundError(f"Prior map missing: {p}")
    suf = p.suffix.lower()
    if suf == ".npy":
        arr = np.asarray(np.load(str(p)), dtype=np.float64)
        if arr.ndim == 1:
            arr = arr.reshape(-1, 3)
        arr = arr[:, :3]
        return np.ascontiguousarray(arr[np.isfinite(arr).all(axis=1)], dtype=np.float64)
    if suf == ".npz":
        with np.load(str(p)) as data:
            key = "points" if "points" in data else list(data.keys())[0]
            arr = np.asarray(data[key], dtype=np.float64)[:, :3]
            return np.ascontiguousarray(arr[np.isfinite(arr).all(axis=1)], dtype=np.float64)
    if suf == ".pcd":
        rows = []
        in_data = False
        with open(p, "r", encoding="utf-8") as fh:
            for line in fh:
                if not in_data:
                    if line.strip().startswith("DATA ascii"):
                        in_data = True
                    continue
                parts = line.strip().split()
                if len(parts) >= 3:
                    rows.append((float(parts[0]), float(parts[1]), float(parts[2])))
        arr = np.asarray(rows, dtype=np.float64)
        if arr.size == 0:
            return np.zeros((0, 3), dtype=np.float64)
        return np.ascontiguousarray(arr[np.isfinite(arr).all(axis=1)], dtype=np.float64)
    raise ValueError(f"Unsupported prior map format: {p.suffix}")


def trimmed_icp_se3(
    scan_xyz: Any,
    map_xyz: Any,
    init_T: Any,
    map_tree: Optional[Any] = None,
    max_iter: int = 25,
    max_corr_dist: float = 0.65,
    trim_ratio: float = 0.80,
) -> RelocResult:
    """Gravity-aligned (XY + Yaw + Z) trimmed ICP from scan_xyz into map_xyz."""
    _require_numpy_scipy()
    scan = np.asarray(scan_xyz, dtype=np.float64)[:, :3]
    scan = scan[np.isfinite(scan).all(axis=1)]
    if len(scan) > 800:
        scan = scan[:: max(1, len(scan) // 800)]
    if len(scan) < 20 or len(map_xyz) < 20:
        return RelocResult(np.asarray(init_T, dtype=np.float64).copy(), 0.0, 99.0, False, 0)

    tree = map_tree if map_tree is not None else cKDTree(np.asarray(map_xyz, dtype=np.float64)[:, :3])
    T = np.asarray(init_T, dtype=np.float64).copy()
    inlier_ratio = 0.0
    rmse_m = 99.0
    matched_n = 0

    for _ in range(max_iter):
        transformed = scan @ T[:3, :3].T + T[:3, 3]
        dists, indices = tree.query(transformed, distance_upper_bound=float(max_corr_dist))
        valid = np.isfinite(dists)
        matched_n = int(np.count_nonzero(valid))
        inlier_ratio = float(matched_n) / float(len(scan))
        if matched_n < 15:
            return RelocResult(T, inlier_ratio, 99.0, False, matched_n)

        valid_idx = np.nonzero(valid)[0]
        valid_dists = dists[valid_idx]
        keep_n = max(12, int(round(len(valid_dists) * float(trim_ratio))))
        order = np.argsort(valid_dists)[:keep_n]
        sel_scan = valid_idx[order]
        sel_map = indices[sel_scan]

        src = transformed[sel_scan]
        dst = np.asarray(map_xyz[sel_map, :3], dtype=np.float64)
        rmse_m = float(math.sqrt(float(np.mean(np.sum((src - dst) ** 2, axis=1)))))

        # 2D Procrustes on XY + mean Z alignment
        mu_s = np.mean(src[:, :2], axis=0)
        mu_d = np.mean(dst[:, :2], axis=0)
        H = (src[:, :2] - mu_s).T @ (dst[:, :2] - mu_d)
        dyaw = math.atan2(float(H[0, 1] - H[1, 0]), float(H[0, 0] + H[1, 1]))
        c, s = math.cos(dyaw), math.sin(dyaw)
        R2 = np.array([[c, -s], [s, c]], dtype=np.float64)
        t2 = mu_d - R2 @ mu_s
        dz = float(np.mean(dst[:, 2] - src[:, 2]))

        delta = make_se3_xy_yaw(float(t2[0]), float(t2[1]), dz, dyaw)
        T = delta @ T
        if math.hypot(float(t2[0]), float(t2[1])) < 5e-4 and abs(dyaw) < 5e-4 and abs(dz) < 5e-4:
            return RelocResult(T, inlier_ratio, rmse_m, True, matched_n)

    return RelocResult(T, inlier_ratio, rmse_m, inlier_ratio >= 0.5, matched_n)


def relocalize_coarse_to_fine(
    scan_xyz: Any,
    map_xyz: Any,
    init_xyzyaw: Tuple[float, float, float, float],
    yaw_search_deg: float = 30.0,
    yaw_step_deg: float = 10.0,
    map_tree: Optional[Any] = None,
    pivot_odom_xyz: Optional[Tuple[float, float, float]] = None,
) -> RelocResult:
    """Search coarse yaw offsets around robot's current map pose, then refine with trimmed ICP."""
    _require_numpy_scipy()
    tree = map_tree if map_tree is not None else cKDTree(np.asarray(map_xyz, dtype=np.float64)[:, :3])
    ix, iy, iz, iyaw = init_xyzyaw
    base_T = make_se3_xy_yaw(ix, iy, iz, iyaw)
    if pivot_odom_xyz is not None:
        # Rotate coarse yaw hypotheses around robot's current pose in map frame (not odom origin)
        p_odom = np.array(pivot_odom_xyz[:3], dtype=np.float64)
        p_map = base_T[:3, :3] @ p_odom + base_T[:3, 3]
        px, py = float(p_map[0]), float(p_map[1])
    else:
        px, py = ix, iy

    n_steps = max(1, int(round(yaw_search_deg / yaw_step_deg)))
    offsets_deg = [0.0]
    for k in range(1, n_steps + 1):
        offsets_deg.extend([k * yaw_step_deg, -k * yaw_step_deg])

    best: Optional[RelocResult] = None
    for off_deg in offsets_deg:
        dyaw = math.radians(off_deg)
        if abs(dyaw) < 1e-9:
            cand_T = base_T
        else:
            T_shift_pos = make_se3_xy_yaw(px, py, 0.0, 0.0)
            T_rot = make_se3_xy_yaw(0.0, 0.0, 0.0, dyaw)
            T_shift_neg = make_se3_xy_yaw(-px, -py, 0.0, 0.0)
            cand_T = T_shift_pos @ T_rot @ T_shift_neg @ base_T
        res = trimmed_icp_se3(scan_xyz, map_xyz, cand_T, map_tree=tree, max_iter=12)
        score = (res.inlier_ratio, -res.rmse_m)
        if best is None or score > (best.inlier_ratio, -best.rmse_m):
            best = res
        if best.inlier_ratio > 0.95 and best.rmse_m < 0.03:
            break
    assert best is not None
    stage1 = trimmed_icp_se3(
        scan_xyz,
        map_xyz,
        best.T_map_from_odom,
        map_tree=tree,
        max_iter=25,
        max_corr_dist=0.45,
        trim_ratio=0.95,
    )
    return trimmed_icp_se3(
        scan_xyz,
        map_xyz,
        stage1.T_map_from_odom,
        map_tree=tree,
        max_iter=25,
        max_corr_dist=0.20,
        trim_ratio=0.98,
    )


def _rot_z(yaw_rad: float) -> Any:
    c, s = math.cos(yaw_rad), math.sin(yaw_rad)
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)


def _fit_ground_plane_checked(points: Any) -> Tuple[Tuple[float, float, float], bool, dict]:
    """Fit ground plane z = a*x + b*y + c and verify 2D spatial support & vertical context."""
    pts = np.asarray(points, dtype=np.float64)
    if len(pts) < 24:
        z0 = float(np.percentile(pts[:, 2], 5)) if len(pts) else 0.0
        return (0.0, 0.0, z0), False, {"reason": "too_few_points", "n": int(len(pts))}
    z_vals = pts[:, 2]
    z0 = float(np.percentile(z_vals, 8))
    if float(np.percentile(z_vals, 95)) - z0 < 0.62:
        return (0.0, 0.0, z0), False, {"reason": "thin_elevation_band", "z_span": round(float(np.percentile(z_vals, 95)) - z0, 3)}
    pa, pb, pc = 0.0, 0.0, z0
    x_all, y_all = pts[:, 0], pts[:, 1]
    inlier = np.zeros(len(pts), dtype=bool)
    for tol in (0.22, 0.18, 0.11, 0.06):
        resid = z_vals - (pa * x_all + pb * y_all + pc)
        cand_inlier = np.abs(resid) <= tol
        n_in = int(np.count_nonzero(cand_inlier))
        if n_in < 24:
            break
        xi, yi, zi = x_all[cand_inlier], y_all[cand_inlier], z_vals[cand_inlier]
        if (float(xi.max() - xi.min()) < 1.5) or (float(yi.max() - yi.min()) < 1.5):
            break
        if n_in > 18_000:
            step = max(1, n_in // 18_000)
            xs, ys, zs = xi[::step], yi[::step], zi[::step]
        else:
            xs, ys, zs = xi, yi, zi
        mat = np.column_stack((xs, ys, np.ones(len(xs), dtype=np.float64)))
        try:
            ca, cb, cc = np.linalg.lstsq(mat, zs, rcond=None)[0]
            if math.isfinite(ca) and math.isfinite(cb) and math.isfinite(cc) and math.hypot(ca, cb) <= 0.12:
                pa, pb, pc = float(ca), float(cb), float(cc)
                inlier = cand_inlier
        except Exception:
            break

    n_inliers = int(np.count_nonzero(inlier))
    if n_inliers < max(60, int(0.12 * len(pts))):
        return (0.0, 0.0, z0), False, {"reason": "insufficient_inliers", "n_inliers": n_inliers}

    xi, yi, zi = x_all[inlier], y_all[inlier], z_vals[inlier]
    dx = float(xi.max() - xi.min())
    dy = float(yi.max() - yi.min())
    if dx < 2.0 or dy < 2.0:
        return (0.0, 0.0, z0), False, {"reason": "insufficient_xy_span", "dx": round(dx, 2), "dy": round(dy, 2)}

    cov = np.cov(np.vstack((xi, yi)))
    eigvals = np.linalg.eigvalsh(cov)
    eig_min = math.sqrt(max(0.0, float(eigvals[0])))
    if eig_min < 0.70:
        return (0.0, 0.0, z0), False, {"reason": "degenerate_1d_support", "eig_min": round(eig_min, 3)}

    fit_resid = zi - (pa * xi + pb * yi + pc)
    rmse = float(math.sqrt(float(np.mean(fit_resid ** 2))))
    if rmse > 0.045:
        return (0.0, 0.0, z0), False, {"reason": "high_plane_rmse", "rmse": round(rmse, 4)}

    rel_z_all = z_vals - (pa * x_all + pb * y_all + pc)
    if float(np.percentile(rel_z_all, 95)) < 0.65 or int(np.count_nonzero(rel_z_all >= 0.25)) < 20:
        return (0.0, 0.0, z0), False, {"reason": "no_vertical_walls_above_plane"}

    return (pa, pb, pc), True, {
        "reason": "ok",
        "n_inliers": n_inliers,
        "rmse": round(rmse, 4),
        "eig_min": round(eig_min, 3),
        "tilt_norm": round(math.hypot(pa, pb), 5),
    }


def _fit_ground_plane_irls(points: Any) -> Tuple[float, float, float]:
    """Robustly fit ground plane z = a*x + b*y + c when credible 2D floor support exists."""
    plane, _reliable, _metrics = _fit_ground_plane_checked(points)
    return plane


def _tilt_rotation_from_plane(plane: Tuple[float, float, float]) -> Any:
    """Return 3x3 rotation matrix mapping horizontal normal (0,0,1) to tilted map normal (-a,-b,1)/L."""
    a, b, _ = plane
    norm = math.sqrt(a * a + b * b + 1.0)
    nx, ny, nz = -a / norm, -b / norm, 1.0 / norm
    vx, vy = -ny, nx  # (0,0,1) x (nx,ny,nz) = (-ny, nx, 0)
    K = np.array([[0.0, 0.0, vy], [0.0, 0.0, -vx], [-vy, vx, 0.0]], dtype=np.float64)
    if 1.0 + nz > 1e-8:
        return np.eye(3, dtype=np.float64) + K + (K @ K) * (1.0 / (1.0 + nz))
    return np.eye(3, dtype=np.float64)


def _wall_mask(points: Any, floor_z: float, plane: Optional[Tuple[float, float, float]] = None) -> Any:
    if plane is not None and math.hypot(plane[0], plane[1]) > 0.004:
        rel_z = points[:, 2] - (plane[0] * points[:, 0] + plane[1] * points[:, 1] + plane[2])
        band = (rel_z >= 0.25) & (rel_z <= 1.85)
        if len(points) == 0 or np.percentile(rel_z, 95) < 0.65 or np.count_nonzero(band) < 20:
            return np.ones(len(points), dtype=bool)
        return band
    band = (points[:, 2] >= floor_z + 0.25) & (points[:, 2] <= floor_z + 1.85)
    # A cloud already cropped to a thin elevation band does not contain a visible floor.
    if len(points) == 0 or np.percentile(points[:, 2], 95) - floor_z < 0.65 or np.count_nonzero(band) < 20:
        return np.ones(len(points), dtype=bool)
    return band


class GlobalRelocIndex:
    """2D wall likelihood and 1.6/0.8/0.4/0.2m translation bounds for fixed yaw samples."""

    def __init__(
        self,
        map_xyz: Any,
        *,
        resolution: float = 0.20,
        sigma_m: float = 0.28,
        pad_m: float = 1.5,
    ) -> None:
        _require_numpy_scipy()
        self.resolution = float(max(0.08, resolution))
        self.sigma_m = float(max(0.10, sigma_m))
        pts = np.asarray(map_xyz, dtype=np.float64)[:, :3]
        pts = pts[np.isfinite(pts).all(axis=1)]
        if len(pts):
            self.ground_plane, self.ground_plane_reliable, self.ground_plane_metrics = _fit_ground_plane_checked(pts)
            cx_m = float(np.mean(pts[:, 0]))
            cy_m = float(np.mean(pts[:, 1]))
            self.floor_z = float(self.ground_plane[0] * cx_m + self.ground_plane[1] * cy_m + self.ground_plane[2])
        else:
            self.ground_plane = (0.0, 0.0, 0.0)
            self.ground_plane_reliable = False
            self.ground_plane_metrics = {"reason": "empty"}
            self.floor_z = 0.0
        wall = pts[_wall_mask(pts, self.floor_z, plane=self.ground_plane if self.ground_plane_reliable else None)]
        xy = wall[:, :2]
        if len(xy) == 0:
            self.valid = False
            self.ox = 0.0
            self.oy = 0.0
            self.nx = 1
            self.ny = 1
            self.score_grid = np.zeros((1, 1), dtype=np.float32)
            self.occ_centers_xy = np.zeros((0, 2), dtype=np.float64)
            return
        self.valid = True
        q = np.floor(xy / self.resolution).astype(np.int64)
        uniq = np.unique(q, axis=0)
        occ_xy = (uniq.astype(np.float64) + 0.5) * self.resolution
        self.occ_centers_xy = occ_xy
        self.min_x = float(np.min(occ_xy[:, 0]))
        self.max_x = float(np.max(occ_xy[:, 0]))
        self.min_y = float(np.min(occ_xy[:, 1]))
        self.max_y = float(np.max(occ_xy[:, 1]))

        self.ox = self.min_x - float(pad_m)
        self.oy = self.min_y - float(pad_m)
        self.nx = max(4, int(math.ceil((self.max_x - self.min_x + 2.0 * float(pad_m)) / self.resolution)))
        self.ny = max(4, int(math.ceil((self.max_y - self.min_y + 2.0 * float(pad_m)) / self.resolution)))

        gx = self.ox + (np.arange(self.nx, dtype=np.float64) + 0.5) * self.resolution
        gy = self.oy + (np.arange(self.ny, dtype=np.float64) + 0.5) * self.resolution
        yy, xx = np.meshgrid(gy, gx, indexing="ij")
        centers = np.column_stack((xx.ravel(), yy.ravel()))
        occ_tree = cKDTree(occ_xy)
        dists, _ = occ_tree.query(centers, distance_upper_bound=float(self.sigma_m * 3.5))
        scores = np.where(np.isfinite(dists), np.exp(-0.5 * (dists / self.sigma_m) ** 2), 0.0)
        self.score_grid = scores.reshape((self.ny, self.nx)).astype(np.float32)
        self._pyramid = self._max_pool(self.score_grid)
        self._height_points = pts
        self._height_pyramid = None

    def ground_z_at(self, x: float, y: float) -> float:
        a, b, c = getattr(self, "ground_plane", (0.0, 0.0, self.floor_z))
        return float(a * float(x) + b * float(y) + c)

    @staticmethod
    def _max_pool(scores: Any) -> dict:
        # Anchored/sliding maxima bound *all* fine translations of each scan return,
        # including returns which would cross a non-overlapping pooling tile boundary.
        grid = np.pad(scores, [(0, 0)] * (scores.ndim - 2) + [(7, 0), (7, 0)])
        pyramid = {1: grid}
        for size in (2, 4, 8):
            field = maximum_filter1d(grid, size, axis=-2, mode="constant", origin=-(size // 2))
            pyramid[size] = maximum_filter1d(field, size, axis=-1, mode="constant", origin=-(size // 2))
        return pyramid

    def _prepare_height_field(self) -> Any:
        if self._height_pyramid is None:
            pts = self._height_points
            low, high = np.percentile(pts[:, 2], [0.5, 99.5])
            self.height_res = max(0.20, float(high - low) / 32)
            self.oz = float(low) - 0.6
            nz = int(math.ceil((float(high) + 0.6 - self.oz) / self.height_res))
            # Height bins distinguish a densely filled 2D office projection from its actual walls/furniture.
            if nz * self.ny * self.nx > 6_000_000:
                return None
            ix, iy = np.floor((pts[:, :2] - [self.ox, self.oy]) / self.resolution).astype(np.int32).T
            iz = np.floor((pts[:, 2] - self.oz) / self.height_res).astype(np.int32)
            ok = (ix >= 0) & (iy >= 0) & (iz >= 0) & (ix < self.nx) & (iy < self.ny) & (iz < nz)
            vol = np.ones((nz, self.ny, self.nx), dtype=bool)
            vol[iz[ok], iy[ok], ix[ok]] = False
            dist = distance_transform_edt(vol, sampling=(self.height_res, self.resolution, self.resolution))
            prob = np.exp(-0.5 * (dist / 0.19) ** 2).astype(np.float32)
            prob[dist > 0.68] = 0.0
            self._height_pyramid = self._max_pool(prob)
        return self._height_pyramid

    def score_batch(
        self,
        scan_local_xy: Any,
        cand_x: Any,
        cand_y: Any,
        cand_yaw: Any,
    ) -> Any:
        """Vectorized scan-matching scores in [0, 1] for C candidate robot poses (mx, my, myaw)."""
        if not self.valid or len(scan_local_xy) == 0 or len(cand_x) == 0:
            return np.zeros((len(cand_x),), dtype=np.float32)
        c = np.cos(cand_yaw)[:, None]
        s = np.sin(cand_yaw)[:, None]
        sx = scan_local_xy[None, :, 0]
        sy = scan_local_xy[None, :, 1]
        wx = cand_x[:, None] + c * sx - s * sy
        wy = cand_y[:, None] + s * sx + c * sy
        ix = np.floor((wx - self.ox) / self.resolution).astype(np.int64)
        iy = np.floor((wy - self.oy) / self.resolution).astype(np.int64)
        inside = (ix >= 0) & (ix < self.nx) & (iy >= 0) & (iy < self.ny)
        ix_clip = np.clip(ix, 0, self.nx - 1)
        iy_clip = np.clip(iy, 0, self.ny - 1)
        vals = np.where(inside, self.score_grid[iy_clip, ix_clip], 0.0)
        return np.mean(vals, axis=1)


    def search_pyramid(self, scan_local_xy: Any, yaws: Any, *, keep: int = 64,
                       scan_local_z: Any = None, map_z: Any = None) -> Tuple[Any, ...]:
        """Branch and bound over 0.2m XY translations for each fixed yaw and optional map-Z seed."""
        if not self.valid or len(scan_local_xy) == 0:
            return (np.empty(0),) * 4
        z_field = self._prepare_height_field() if scan_local_z is not None else None
        if z_field is not None:
            z_seeds = np.tile(map_z, len(yaws))
            yaws = np.repeat(yaws, len(map_z))
            z_indices = np.floor((scan_local_z[None, :] + z_seeds[:, None] - self.oz) / self.height_res).astype(np.int32)
        c, s = np.cos(yaws)[:, None], np.sin(yaws)[:, None]
        sx, sy = scan_local_xy.T
        ox = np.floor((c * sx - s * sy) / self.resolution).astype(np.int32) + 7
        oy = np.floor((s * sx + c * sy) / self.resolution).astype(np.int32) + 7
        x0 = math.floor((self.min_x - self.ox) / self.resolution)
        y0 = math.floor((self.min_y - self.oy) / self.resolution)
        x1 = math.ceil((self.max_x - self.ox) / self.resolution)
        y1 = math.ceil((self.max_y - self.oy) / self.resolution)
        vertices = np.stack(np.meshgrid(np.arange(x0, x1 + 1, 8), np.arange(y0, y1 + 1, 8),
                                        np.arange(len(yaws)), indexing="ij"), axis=-1).reshape(-1, 3)

        def evaluate(rows: Any, size: int) -> Any:
            grid = self._pyramid[size] if z_field is None else z_field[size]
            ny, nx = grid.shape[-2:]
            result = np.empty(len(rows), dtype=np.float32)
            for i in range(0, len(rows), 1024):
                xx, yy, aa = rows[i:i + 1024].T
                x = xx[:, None] + ox[aa]
                y = yy[:, None] + oy[aa]
                inside = (x >= 0) & (x < nx) & (y >= 0) & (y < ny)
                xi, yi = x.clip(0, nx - 1), y.clip(0, ny - 1)
                if z_field is None:
                    scores = grid[yi, xi]
                else:
                    zi = z_indices[aa]
                    nz = grid.shape[0]
                    inside &= (zi >= 0) & (zi < nz)
                    scores = grid[zi.clip(0, nz - 1), yi, xi]
                result[i:i + len(xx)] = np.mean(np.where(inside, scores, 0.0), axis=1)
            return result

        def best(rows: Any, scores: Any) -> Tuple[Any, Any]:
            n = min(len(scores), keep)
            if len(scores) > n:
                top = np.argpartition(scores, len(scores) - n)[-n:]
                rows, scores = rows[top], scores[top]
            order = np.argsort(-scores, kind="stable")
            return rows[order], scores[order]

        # Centers used to tighten the lower bound are unique fine translations. They never replace an upper bound.
        winners = np.empty((0, 3), dtype=vertices.dtype)
        lower_scores = np.empty(0, dtype=np.float32)
        for size in (8, 4, 2, 1):
            if len(vertices) == 0:
                break
            upper = evaluate(vertices, size)
            top, _ = best(vertices, upper)
            centers = top + [size // 2, size // 2, 0]
            centers[:, 0] = centers[:, 0].clip(x0, x1)
            centers[:, 1] = centers[:, 1].clip(y0, y1)
            candidates = np.unique(np.concatenate((winners, centers)), axis=0)
            winners, lower_scores = best(candidates, evaluate(candidates, 1))
            if size == 1:
                candidates = np.unique(np.concatenate((winners, vertices)), axis=0)
                winners, lower_scores = best(candidates, evaluate(candidates, 1))
                break
            if len(lower_scores) >= keep:
                vertices = vertices[upper > lower_scores[-1]]
            half = size // 2
            offsets = np.array([[0, 0, 0], [half, 0, 0], [0, half, 0], [half, half, 0]])
            vertices = (vertices[:, None, :] + offsets).reshape(-1, 3)
            vertices = vertices[(vertices[:, 0] <= x1) & (vertices[:, 1] <= y1)]
        ix, iy, ia = winners.T
        result = (self.ox + (ix + 1e-5) * self.resolution, self.oy + (iy + 1e-5) * self.resolution,
                  yaws[ia], lower_scores)
        return (*result, z_seeds[ia]) if z_field is not None else result


def _transform_from_map_and_odom_pose(
    map_xyzyaw: Tuple[float, float, float, float],
    odom_xyzyaw: Tuple[float, float, float, float],
) -> Any:
    T_map_base = make_se3_xy_yaw(*map_xyzyaw)
    T_odom_base = make_se3_xy_yaw(*odom_xyzyaw)
    return T_map_base @ np.linalg.inv(T_odom_base)


def relocalize_global_2d_3d(
    scan_xyz: Any,
    map_xyz: Any,
    init_xyzyaw: Tuple[float, float, float, float],
    *,
    map_tree: Optional[Any] = None,
    global_index: Optional[GlobalRelocIndex] = None,
    pivot_odom_xyz: Optional[Tuple[float, float, float]] = None,
    odom_yaw_rad: float = 0.0,
    local_xy_radius_m: float = 2.4,
    local_xy_step_m: float = 0.40,
    yaw_step_deg: float = 10.0,
    full_map_fallback: bool = True,
    min_coarse_score: float = 0.68,
) -> RelocResult:
    """Full 360-degree local + kidnapped-robot global relocalization followed by 3D trimmed ICP."""
    _require_numpy_scipy()
    scan = np.asarray(scan_xyz, dtype=np.float64)[:, :3]
    scan = scan[np.isfinite(scan).all(axis=1)]
    if len(scan) < 20 or len(map_xyz) < 20:
        ix, iy, iz, iyaw = init_xyzyaw
        return RelocResult(make_se3_xy_yaw(ix, iy, iz, iyaw), 0.0, 99.0, False, 0)

    idx = global_index if global_index is not None else GlobalRelocIndex(map_xyz)
    tree = map_tree if map_tree is not None else cKDTree(np.asarray(map_xyz, dtype=np.float64)[:, :3])

    px_o, py_o, pz_o = pivot_odom_xyz if pivot_odom_xyz is not None else (0.0, 0.0, 0.0)
    odom_xyzyaw = (float(px_o), float(py_o), float(pz_o), float(odom_yaw_rad))
    T_init = make_se3_xy_yaw(*init_xyzyaw)
    p_init_map = T_init[:3, :3] @ np.array([px_o, py_o, pz_o], dtype=np.float64) + T_init[:3, 3]
    cx_init, cy_init = float(p_init_map[0]), float(p_init_map[1])
    scan_floor_z = float(np.percentile(scan[:, 2], 5))
    # The map pose represents the robot pivot, not the map<-odom transform translation.
    z_init = float(p_init_map[2])
    local_ground_z = idx.ground_z_at(cx_init, cy_init) if hasattr(idx, "ground_z_at") else idx.floor_z
    z_adaptive = float(pz_o) + local_ground_z - scan_floor_z

    # Pre-tilt only when ground plane is genuinely supported; conjugate per candidate yaw from odom->map frame.
    plane = getattr(idx, "ground_plane", (0.0, 0.0, idx.floor_z))
    plane_reliable = bool(getattr(idx, "ground_plane_reliable", math.hypot(plane[0], plane[1]) > 0.008))
    tilt_norm = math.hypot(plane[0], plane[1])
    use_tilt = plane_reliable and tilt_norm > 0.008
    R_tilt = _tilt_rotation_from_plane(plane) if use_tilt else None
    pivot_arr = np.array([px_o, py_o, pz_o], dtype=np.float64)
    tilt_cache: dict = {}

    def _tilted_scan_for_yaw(myaw: float) -> Any:
        if R_tilt is None:
            return scan
        qkey = round(float(myaw - odom_yaw_rad), 3)
        cached = tilt_cache.get(qkey)
        if cached is not None:
            return cached
        Rz = _rot_z(qkey)
        R_odom_tilt = Rz.T @ R_tilt @ Rz
        tilted = ((scan - pivot_arr) @ R_odom_tilt.T) + pivot_arr
        tilt_cache[qkey] = tilted
        return tilted

    # Express scan in robot-centered unrotated local frame so candidate poses are pure (mx, my, d_yaw)
    c_o, s_o = math.cos(-odom_yaw_rad), math.sin(-odom_yaw_rad)
    dx_s = scan[:, 0] - float(px_o)
    dy_s = scan[:, 1] - float(py_o)
    scan_rel_xy = np.column_stack((c_o * dx_s - s_o * dy_s, s_o * dx_s + c_o * dy_s))
    walls = _wall_mask(scan, scan_floor_z)
    scan_2d = scan_rel_xy[walls]
    # Equalize point density in XY, then bound evaluation cost across scan sizes.
    _, sample = np.unique(np.floor(scan_2d / 0.16).astype(np.int32), axis=0, return_index=True)
    scan_2d = scan_2d[sample[np.linspace(0, len(sample) - 1, min(160, len(sample)), dtype=int)]]

    n_angles = max(8, int(round(360.0 / float(yaw_step_deg))))
    yaws = np.radians(np.linspace(-180.0, 180.0, n_angles, endpoint=False))

    def _eval_xy_grid(xs_1d: Any, ys_1d: Any) -> Tuple[Any, Any, Any, Any]:
        gx, gy, gyaw = np.meshgrid(xs_1d, ys_1d, yaws, indexing="ij")
        cx = gx.ravel()
        cy = gy.ravel()
        cyaw = gyaw.ravel()
        # Evaluate in chunks to bound peak memory on Orin
        scores = np.empty((len(cx),), dtype=np.float32)
        chunk = 1024
        for i in range(0, len(cx), chunk):
            scores[i : i + chunk] = idx.score_batch(scan_2d, cx[i : i + chunk], cy[i : i + chunk], cyaw[i : i + chunk])
        return cx, cy, cyaw, scores

    xs_loc = np.arange(cx_init - local_xy_radius_m, cx_init + local_xy_radius_m + 1e-6, local_xy_step_m)
    ys_loc = np.arange(cy_init - local_xy_radius_m, cy_init + local_xy_radius_m + 1e-6, local_xy_step_m)
    cx, cy, cyaw, scores = _eval_xy_grid(xs_loc, ys_loc)
    def refine(xs: Any, ys: Any, angles: Any, fit: Any, heights: Any = None) -> Optional[RelocResult]:
        seeds: List[Tuple[float, float, float, Optional[float]]] = []
        for k in np.argsort(-fit, kind="stable")[:300]:
            x, y, yaw = float(xs[k]), float(ys[k]), float(angles[k])
            z = None if heights is None else float(heights[k])
            if any(math.hypot(x - sx, y - sy) < 0.45 and abs(math.remainder(yaw - syaw, 2 * math.pi)) < 0.26
                   and (z is None or sz is None or abs(z - sz) < 0.40) for sx, sy, syaw, sz in seeds):
                continue
            seeds.append((x, y, yaw, z))
            if len(seeds) >= 16:
                break
        best_icp: Optional[RelocResult] = None
        for mx, my, myaw, mz in seeds:
            local_gz = idx.ground_z_at(mx, my) if hasattr(idx, "ground_z_at") else idx.floor_z
            z_seed_adaptive = float(pz_o) + local_gz - scan_floor_z
            zs = (mz,) if mz is not None else ((z_seed_adaptive, z_init) if abs(z_seed_adaptive - z_init) > 0.18 else (z_init,))
            scan_variants = [_tilted_scan_for_yaw(myaw), scan] if use_tilt else [scan]
            for z in zs:
                candidate = _transform_from_map_and_odom_pose((mx, my, z, myaw), odom_xyzyaw)
                for scan_cand in scan_variants:
                    coarse = trimmed_icp_se3(scan_cand, map_xyz, candidate, map_tree=tree, max_iter=15,
                                             max_corr_dist=0.65, trim_ratio=0.82)
                    fine = trimmed_icp_se3(scan_cand, map_xyz, coarse.T_map_from_odom, map_tree=tree, max_iter=24,
                                           max_corr_dist=0.22, trim_ratio=0.95)
                    if best_icp is None or fine.quality() > best_icp.quality():
                        best_icp = fine
                    if best_icp.inlier_ratio > 0.95 and best_icp.rmse_m < 0.040:
                        break
            if best_icp is not None and best_icp.inlier_ratio > 0.95 and best_icp.rmse_m < 0.040:
                break
        return best_icp

    local_score = float(np.max(scores)) if len(scores) else 0.0
    local = None
    if not full_map_fallback or local_score >= min_coarse_score:
        local = refine(cx, cy, cyaw, scores)
        if local is not None and (not full_map_fallback or (local.inlier_ratio >= 0.85 and local.rmse_m <= 0.068)):
            return local
    if full_map_fallback and idx.valid:
        # Interleave mid-angle samples globally so points several metres from the pivot reach the fine ICP basin.
        dense_yaws = np.linspace(-math.pi, math.pi, max(72, n_angles), endpoint=False)
        whole = refine(*idx.search_pyramid(scan_2d, dense_yaws, keep=96))
        if whole is None or whole.inlier_ratio < 0.88 or whole.rmse_m > 0.065:
            # Dense occupancy can alias almost the whole floor in 2D. Reuse the same
            # admissible XY pyramid but score height bins for a small, fixed Z hypothesis set.
            sample = np.linspace(0, len(scan) - 1, min(80, len(scan)), dtype=int)
            base_z = z_adaptive if abs(z_adaptive - z_init) < 1.2 else z_init
            z_seeds = np.unique(np.round(np.r_[base_z + np.arange(-2, 3) * 0.30,
                                              z_init + np.arange(-2, 3) * 0.30], 2))
            height = refine(*idx.search_pyramid(scan_rel_xy[sample], dense_yaws, keep=128,
                                               scan_local_z=scan[sample, 2] - pz_o, map_z=z_seeds))
            if height is not None and (whole is None or height.quality() > whole.quality()):
                whole = height
        if whole is not None and (local is None or whole.quality() > local.quality()):
            return whole
    return local if local is not None else relocalize_coarse_to_fine(
        scan, map_xyz, init_xyzyaw, map_tree=tree, pivot_odom_xyz=pivot_odom_xyz,
    )
