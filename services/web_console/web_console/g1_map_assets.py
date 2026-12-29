"""Unitree G1 map asset utilities: binary PCD v0.7 writer & AS2 local plane feature builder.

Produces the exact binary `planes` format consumed by `pc2_g1/as2/tracker.cpp`:
  struct MapPt { float xyz[3], n[3], plan; };  // 28 bytes (<7f4) per point
and the `map.pcd` binary PCD v0.7 consumed by `pc2_g1/as2/registration.py`.

All functions are pure NumPy + SciPy with atomic writes so existing map folders are never corrupted.
"""

from __future__ import annotations

import json
import math
import os
from pathlib import Path
import shutil
from typing import Any, Dict, Optional, Sequence, Tuple

try:
    import numpy as np  # type: ignore
except ImportError:  # pragma: no cover
    np = None  # type: ignore

# Legacy AS2 bounds (retained as named constants for backward compatibility; tracker.cpp now computes dynamic bounds)
AS2_BOUNDS_MIN = (-21.0, -40.0, -2.2)
AS2_BOUNDS_MAX = (29.0, 15.0, 3.8)
DEFAULT_LIDAR_HEIGHT_M = 1.22


def _link_or_copy(src: Path, dst: Path) -> bool:
    if not src.is_file() or src.is_symlink():
        return False
    try:
        if dst.exists():
            dst.unlink()
        os.link(src, dst)
        return True
    except OSError:
        try:
            shutil.copy2(src, dst)
            return True
        except OSError:
            return False


def write_pcd_xyz(path: Path, pts: Any) -> int:
    """Write an (N, 3+) float32 point array to binary PCD v0.7 (`x y z`)."""
    if np is None:
        raise RuntimeError("numpy is required to write PCD files")
    arr = np.asarray(pts, dtype=np.float32)
    if arr.ndim != 2 or arr.shape[1] < 3:
        raise ValueError(f"Expected (N, >=3) array, got {arr.shape}")
    xyz = np.ascontiguousarray(arr[:, :3], dtype="<f4")
    finite = np.isfinite(xyz).all(axis=1)
    xyz = xyz[finite]
    n = int(len(xyz))
    header = (
        "# .PCD v0.7 - Point Cloud Data file format\n"
        "VERSION 0.7\n"
        "FIELDS x y z\n"
        "SIZE 4 4 4\n"
        "TYPE F F F\n"
        "COUNT 1 1 1\n"
        f"WIDTH {n}\n"
        "HEIGHT 1\n"
        "VIEWPOINT 0 0 0 1 0 0 0\n"
        f"POINTS {n}\n"
        "DATA binary\n"
    ).encode("ascii")
    tmp = path.with_suffix(path.suffix + ".tmp")
    with tmp.open("wb") as f:
        f.write(header)
        if n > 0:
            f.write(xyz.tobytes())
    tmp.replace(path)
    return n


def build_as2_planes(
    pts: Any,
    out_path: Path,
    *,
    k_neighbors: int = 12,
    max_points: int = 260_000,
    voxel_size_m: float = 0.08,
    clip_as2_bounds: bool = False,
) -> int:
    """Compute AS2 local plane normals + planarity and write binary `planes` file.

    Matches `planes.py` and `pc2_g1/as2/tracker.cpp` (`struct MapPt { float xyz[3], n[3], plan; }`).
    """
    if np is None:
        raise RuntimeError("numpy is required to build AS2 planes")
    from scipy.spatial import cKDTree  # type: ignore

    arr = np.asarray(pts, dtype=np.float32)
    if arr.ndim != 2 or arr.shape[1] < 3:
        return 0
    xyz = np.ascontiguousarray(arr[:, :3], dtype=np.float32)
    xyz = xyz[np.isfinite(xyz).all(axis=1)]
    if len(xyz) == 0:
        return 0

    if clip_as2_bounds:
        mask = (
            (xyz[:, 0] > AS2_BOUNDS_MIN[0])
            & (xyz[:, 0] < AS2_BOUNDS_MAX[0])
            & (xyz[:, 1] > AS2_BOUNDS_MIN[1])
            & (xyz[:, 1] < AS2_BOUNDS_MAX[1])
            & (xyz[:, 2] > AS2_BOUNDS_MIN[2])
            & (xyz[:, 2] < AS2_BOUNDS_MAX[2])
        )
        clipped = xyz[mask]
        if len(clipped) >= k_neighbors:
            xyz = clipped

    # Deduplicate / cap density while keeping geometric structure intact
    if len(xyz) > max_points and voxel_size_m > 0:
        q = np.floor(xyz / float(voxel_size_m)).astype(np.int32)
        _, uniq = np.unique(q, axis=0, return_index=True)
        xyz = xyz[np.sort(uniq)]
    if len(xyz) > max_points:
        stride = max(1, int(len(xyz) // max_points))
        xyz = xyz[::stride][:max_points]

    if len(xyz) < k_neighbors:
        return 0

    tree = cKDTree(xyz)
    n_chunks = max(1, min(32, len(xyz) // 4096))
    tmp = out_path.with_suffix(".planes.tmp")
    written = 0
    try:
        with tmp.open("wb") as f:
            for chunk in np.array_split(xyz, n_chunks):
                if len(chunk) == 0:
                    continue
                _d, idx = tree.query(chunk, k=k_neighbors, workers=2)
                neigh = xyz[idx]
                neigh = neigh - neigh.mean(axis=1, keepdims=True)
                cov = neigh.transpose(0, 2, 1) @ neigh
                evals, evecs = np.linalg.eigh(cov)
                plan = np.clip(1.0 - 4.0 * evals[:, 0] / np.maximum(evals[:, 1], 1e-4), 0.0, 1.0)
                normals = evecs[:, :, 0]
                packed = np.column_stack([chunk, normals, plan]).astype("<f4")
                packed.tofile(f)
                written += len(packed)
        tmp.replace(out_path)
    except Exception:
        try:
            tmp.unlink(missing_ok=True)
        except OSError:
            pass
        raise
    return written


def fit_ground_plane_from_points(pts: Any) -> Tuple[float, float, float]:
    """Fit a robust tilted floor plane z = a*x + b*y + c from a 3D map point cloud."""
    if np is None or pts is None or len(pts) == 0:
        return (0.0, 0.0, 0.0)
    arr = np.asarray(pts, dtype=np.float64)
    if arr.ndim != 2 or arr.shape[1] < 3:
        return (0.0, 0.0, 0.0)
    xyz = arr[:, :3]
    xyz = xyz[np.isfinite(xyz).all(axis=1)]
    if len(xyz) < 20:
        z0 = float(np.median(xyz[:, 2])) if len(xyz) > 0 else 0.0
        return (0.0, 0.0, round(z0, 5))

    z_all = xyz[:, 2]
    z_p02, z_p25 = float(np.percentile(z_all, 2)), float(np.percentile(z_all, 25))
    low = z_all[(z_all >= z_p02 - 0.05) & (z_all <= z_p25 + 0.35)]
    if len(low) >= 20 and (float(low.max() - low.min()) >= 0.06):
        bins = np.arange(float(low.min()), float(low.max()) + 0.05, 0.04)
        hist, edges = np.histogram(low, bins=bins)
        k = int(np.argmax(hist))
        z_seed = 0.5 * float(edges[k] + edges[k + 1])
    else:
        z_seed = float(np.percentile(z_all, 8))

    pa, pb, pc = 0.0, 0.0, z_seed
    x_all, y_all = xyz[:, 0], xyz[:, 1]
    for tol in (0.30, 0.14, 0.08):
        resid = z_all - (pa * x_all + pb * y_all + pc)
        inlier = np.abs(resid) < tol
        n_in = int(inlier.sum())
        if n_in < 20:
            break
        xi, yi, zi = x_all[inlier], y_all[inlier], z_all[inlier]
        if float(xi.max() - xi.min()) < 0.8 and float(yi.max() - yi.min()) < 0.8:
            break
        if n_in > 30_000:
            step = max(1, n_in // 30_000)
            xi, yi, zi = xi[::step], yi[::step], zi[::step]
        mat = np.column_stack((xi, yi, np.ones(len(xi), dtype=np.float64)))
        try:
            ca, cb, cc = np.linalg.lstsq(mat, zi, rcond=None)[0]
            if math.isfinite(ca) and math.isfinite(cb) and math.isfinite(cc) and math.hypot(ca, cb) <= 0.12:
                pa, pb, pc = float(ca), float(cb), float(cc)
        except Exception:
            break
    return (round(pa, 6), round(pb, 6), round(pc, 6))


def read_map_ground_plane(map_dir: Path) -> Optional[Tuple[float, float, float]]:
    """Read ground_plane [a, b, c] from as2_meta.json or meta.json in `map_dir` if present."""
    for fname in ("as2_meta.json", "meta.json"):
        p = Path(map_dir) / fname
        if not p.is_file():
            continue
        try:
            data = json.loads(p.read_text(encoding="utf-8"))
            gp = data.get("ground_plane") if isinstance(data, dict) else None
            if isinstance(gp, (list, tuple)) and len(gp) >= 3:
                vals = (float(gp[0]), float(gp[1]), float(gp[2]))
                if all(math.isfinite(v) for v in vals):
                    return vals
        except Exception:
            continue
    return None


def write_as2_meta(
    map_dir: Path,
    pts: Any = None,
    *,
    ground_plane: Optional[Sequence[float]] = None,
    lidar_height_m: float = DEFAULT_LIDAR_HEIGHT_M,
) -> Dict[str, Any]:
    """Write self-contained `as2_meta.json` (ground_plane + 3D bounds) for zero-hardcode AS2 reloc/tracking."""
    map_dir = Path(map_dir)
    gp: Tuple[float, float, float]
    if ground_plane is not None and len(ground_plane) >= 3:
        gp = (float(ground_plane[0]), float(ground_plane[1]), float(ground_plane[2]))
    else:
        existing_gp = read_map_ground_plane(map_dir)
        if existing_gp is not None:
            gp = existing_gp
        elif pts is not None and np is not None and len(pts) > 0:
            gp = fit_ground_plane_from_points(pts)
        else:
            gp = (0.0, 0.0, 0.0)

    bounds_min = list(AS2_BOUNDS_MIN)
    bounds_max = list(AS2_BOUNDS_MAX)
    if pts is not None and np is not None and len(pts) > 0:
        arr = np.asarray(pts, dtype=np.float32)
        if arr.ndim == 2 and arr.shape[1] >= 3:
            xyz = arr[:, :3]
            xyz = xyz[np.isfinite(xyz).all(axis=1)]
            if len(xyz) > 0:
                pmin = xyz.min(axis=0)
                pmax = xyz.max(axis=0)
                bounds_min = [round(float(pmin[0]) - 2.0, 3), round(float(pmin[1]) - 2.0, 3), round(float(pmin[2]) - 1.0, 3)]
                bounds_max = [round(float(pmax[0]) + 2.0, 3), round(float(pmax[1]) + 2.0, 3), round(float(pmax[2]) + 1.0, 3)]

    payload = {
        "ground_plane": [round(gp[0], 6), round(gp[1], 6), round(gp[2], 6)],
        "bounds_min": bounds_min,
        "bounds_max": bounds_max,
        "lidar_height_m": round(float(lidar_height_m), 3),
    }
    dst = map_dir / "as2_meta.json"
    tmp = map_dir / "as2_meta.json.tmp"
    tmp.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    tmp.replace(dst)
    return payload


def inspect_g1_map_assets(map_dir: Path) -> Dict[str, Any]:
    """Return non-destructive readiness flags for a saved map directory."""
    has_pcd = (map_dir / "map.pcd").is_file() and (map_dir / "map.pcd").stat().st_size > 64
    planes_file = map_dir / "planes"
    has_planes = planes_file.is_file() and planes_file.stat().st_size >= 28 * 12
    planes_pts = int(planes_file.stat().st_size // 28) if has_planes else 0
    has_2d = (map_dir / "map.yaml").is_file() and (
        (map_dir / "map.pgm").is_file() or (map_dir / "map.png").is_file()
    )
    has_cloud = (map_dir / "cloud.npy").is_file()
    has_as2_meta = (map_dir / "as2_meta.json").is_file()
    return {
        "has_pcd": has_pcd,
        "has_planes": has_planes,
        "has_as2_meta": has_as2_meta,
        "planes_point_count": planes_pts,
        "as2_ready": bool(has_pcd and has_planes and has_2d),
        "has_2d": has_2d,
        "has_cloud": has_cloud,
    }


def ensure_g1_map_assets(
    map_dir: Path,
    pts: Any = None,
    *,
    inherit_from: Optional[Path] = None,
    build_planes: bool = True,
) -> Dict[str, Any]:
    """Ensure `map.pcd`, AS2 `planes`, and `as2_meta.json` exist in `map_dir`.

    Never raises on optional SciPy absence; returns accurate readiness metadata.
    """
    map_dir = Path(map_dir)
    pcd_dst = map_dir / "map.pcd"
    planes_dst = map_dir / "planes"
    meta_dst = map_dir / "as2_meta.json"

    inherited_gp: Optional[Tuple[float, float, float]] = None
    if inherit_from is not None:
        src_dir = Path(inherit_from)
        if not pcd_dst.is_file() and (src_dir / "map.pcd").is_file():
            _link_or_copy(src_dir / "map.pcd", pcd_dst)
        if not planes_dst.is_file() and (src_dir / "planes").is_file():
            _link_or_copy(src_dir / "planes", planes_dst)
        if not meta_dst.is_file() and (src_dir / "as2_meta.json").is_file():
            _link_or_copy(src_dir / "as2_meta.json", meta_dst)
        inherited_gp = read_map_ground_plane(src_dir)

    need_pts = (not pcd_dst.is_file()) or (build_planes and not planes_dst.is_file()) or (not meta_dst.is_file())
    cloud_arr = pts
    if need_pts and cloud_arr is None and np is not None:
        cloud_npy = map_dir / "cloud.npy"
        if cloud_npy.is_file():
            try:
                cloud_arr = np.load(cloud_npy)
            except Exception:
                cloud_arr = None

    if cloud_arr is not None and np is not None and len(cloud_arr) > 0:
        if not pcd_dst.is_file():
            try:
                write_pcd_xyz(pcd_dst, cloud_arr)
            except Exception:
                pass
        if build_planes and not planes_dst.is_file():
            try:
                build_as2_planes(cloud_arr, planes_dst)
            except Exception:
                pass
        if not meta_dst.is_file():
            try:
                write_as2_meta(map_dir, cloud_arr, ground_plane=inherited_gp)
            except Exception:
                pass
    elif not meta_dst.is_file():
        existing_gp = inherited_gp or read_map_ground_plane(map_dir)
        if existing_gp is not None:
            try:
                write_as2_meta(map_dir, None, ground_plane=existing_gp)
            except Exception:
                pass

    return inspect_g1_map_assets(map_dir)
