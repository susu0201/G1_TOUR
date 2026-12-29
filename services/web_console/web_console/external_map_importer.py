"""External map archive (.zip / .pcd / .occ.npz / .pgm+.yaml) importer for AgiBot X2 Ops Console.

Supports single-map archives and multi-map bundles (e.g. AS2/Unitree quadruped exports
containing .pcd + .occ.npz + .walk.json per map), fitting exact tilted ground planes so
multi-room 2D reprojections stay complete and aligned without double sensor-height shifts.
"""

from __future__ import annotations

from collections import defaultdict
import io
import json
import math
from pathlib import Path
import shutil
import tempfile
import time
import uuid
import zipfile
from typing import Any, Dict, List, Optional, Tuple

try:
    import numpy as np  # type: ignore
except ImportError:  # pragma: no cover
    np = None  # type: ignore

from .grid_costmap import (
    _dilate3,
    _erode3,
    encode_grayscale_png,
    estimate_ground,
    fit_ground_plane,
)
from .map_editor import (
    OCCUPIED,
    FREE,
    UNKNOWN,
    OUT_THRESH,
    classify_grayscale_to_trinary,
    decode_grayscale_png,
    read_pgm_l,
    sanitize_map_name,
    write_map_yaml,
    write_pgm_l,
)
from .official_slam_proto import load_pcd_xyz


_COMPOUND_EXTS = (".occ.npz", ".walk.json", ".inspect.json")
_SIMPLE_EXTS = (".pcd", ".npy", ".pgm", ".png", ".yaml", ".yml")


def _split_map_stem(path: Path) -> Tuple[str, str]:
    """Return (stem, canonical_ext) supporting compound extensions like .occ.npz / .walk.json."""
    low = path.name.lower()
    for ext in _COMPOUND_EXTS:
        if low.endswith(ext):
            return path.name[: -len(ext)], ext
    for ext in _SIMPLE_EXTS:
        if low.endswith(ext):
            return path.name[: -len(ext)], ext
    return path.stem, path.suffix.lower()


def _safe_extract_zip(archive_bytes: bytes, dest_dir: Path) -> List[Path]:
    extracted: List[Path] = []
    dest_root = dest_dir.resolve()
    with zipfile.ZipFile(io.BytesIO(archive_bytes), "r") as zf:
        for info in zf.infolist():
            if info.is_dir():
                continue
            rel = Path(info.filename)
            if rel.is_absolute() or ".." in rel.parts:
                raise ValueError(f"压缩包包含非法路径: {info.filename!r}")
            target = (dest_root / rel).resolve()
            if dest_root not in target.parents and target != dest_root:
                raise ValueError(f"压缩包包含越界路径: {info.filename!r}")
            target.parent.mkdir(parents=True, exist_ok=True)
            with zf.open(info, "r") as src, open(target, "wb") as dst:
                shutil.copyfileobj(src, dst)
            extracted.append(target)
    return extracted


def _parse_map_yaml(yaml_path: Optional[Path]) -> Dict[str, Any]:
    if yaml_path is None or not yaml_path.is_file():
        return {}
    text = yaml_path.read_text(encoding="utf-8", errors="replace")
    try:
        import yaml  # type: ignore

        loaded = yaml.safe_load(text) or {}
        if isinstance(loaded, dict):
            return loaded
    except Exception:
        pass
    parsed: Dict[str, Any] = {}
    for line in text.splitlines():
        clean = line.split("#", 1)[0].strip()
        if ":" not in clean:
            continue
        k, v = clean.split(":", 1)
        k, v = k.strip(), v.strip()
        if v.startswith("[") and v.endswith("]"):
            try:
                parsed[k] = [float(x.strip()) for x in v[1:-1].split(",") if x.strip()]
                continue
            except Exception:
                pass
        try:
            parsed[k] = float(v)
        except ValueError:
            parsed[k] = v.strip("'\"")
    return parsed


def _load_walk_trajectory(walk_path: Optional[Path]) -> Any:
    if walk_path is None or not walk_path.is_file() or np is None:
        return None
    try:
        data = json.loads(walk_path.read_text(encoding="utf-8", errors="replace"))
        pts = data.get("path") if isinstance(data, dict) else None
        if isinstance(pts, list) and len(pts) >= 2:
            arr = np.asarray(pts, dtype=np.float32)
            if arr.ndim == 2 and arr.shape[1] >= 2:
                return arr
    except Exception:
        pass
    return None


def _load_occ_npz(npz_path: Optional[Path]) -> Optional[Dict[str, Any]]:
    if npz_path is None or not npz_path.is_file() or np is None:
        return None
    try:
        with np.load(npz_path, allow_pickle=True) as d:
            cells = np.asarray(d["cells"], dtype=np.uint8)
            origin = [float(v) for v in np.asarray(d["origin"], dtype=np.float64).tolist()[:2]]
            res = float(d["res"]) if "res" in d.files else 0.10
            plane = [float(v) for v in np.asarray(d["plane"], dtype=np.float64).tolist()[:3]] if "plane" in d.files else None
        if cells.ndim != 2 or len(origin) < 2 or res <= 0:
            return None
        return {"cells": cells, "origin": origin, "res": res, "plane": plane}
    except Exception:
        return None


def _fit_tilted_ground(
    pts: Any,
    occ_npz: Optional[Dict[str, Any]],
    traj: Any,
) -> Tuple[float, float, float]:
    """Estimate ground plane (a, b, c) where z_ground(x, y) = a*x + b*y + c."""
    if occ_npz is not None and occ_npz.get("plane") and len(occ_npz["plane"]) == 3:
        p = occ_npz["plane"]
        return float(p[0]), float(p[1]), float(p[2])
    if traj is not None and traj.shape[1] >= 3 and len(traj) >= 2:
        z_est = float(np.median(traj[:, 2])) - 0.30
    else:
        lo = float(np.percentile(pts[:, 2], 4))
        hi = float(np.percentile(pts[:, 2], 58))
        band_z = pts[(pts[:, 2] >= lo) & (pts[:, 2] <= hi), 2]
        z_est = estimate_ground(band_z if len(band_z) >= 20 else pts[:, 2])
    near = pts[np.abs(pts[:, 2] - z_est) <= 0.65]
    return fit_ground_plane(near if len(near) >= 16 else pts, z_est)


def level_pointcloud_to_horizontal(pts: Any, plane: Tuple[float, float, float]) -> Any:
    """Rotate 3D point cloud so tilted ground plane z = a*x + b*y + c becomes horizontal at z = 0."""
    if np is None or pts is None or len(pts) == 0:
        return pts
    a, b, c = float(plane[0]), float(plane[1]), float(plane[2])
    if math.hypot(a, b) < 1e-4 and abs(c) < 1e-4:
        return np.ascontiguousarray(pts, dtype=np.float32)
    norm = math.sqrt(a * a + b * b + 1.0)
    nx, ny, nz = -a / norm, -b / norm, 1.0 / norm
    # Cross product n x (0, 0, 1) = (ny, -nx, 0)
    vx, vy = ny, -nx
    K = np.array([[0.0, 0.0, vy], [0.0, 0.0, -vx], [-vy, vx, 0.0]], dtype=np.float64)
    if 1.0 + nz > 1e-8:
        R = np.eye(3, dtype=np.float64) + K + (K @ K) * (1.0 / (1.0 + nz))
    else:
        R = np.diag([1.0, -1.0, -1.0])
    shifted = np.asarray(pts[:, :3], dtype=np.float64).copy()
    shifted[:, 2] -= c
    leveled = shifted @ R.T
    return np.ascontiguousarray(leveled, dtype=np.float32)


def _compute_clean_bounds(
    pts: Any,
    traj: Any,
    res_req: float,
) -> Tuple[float, float, int, int, float]:
    """Compute XY grid bounds immune to 90m+ glass reflection outliers."""
    if traj is not None and len(traj) >= 2:
        tx0, ty0 = float(traj[:, 0].min()), float(traj[:, 1].min())
        tx1, ty1 = float(traj[:, 0].max()), float(traj[:, 1].max())
        px0, py0 = float(pts[:, 0].min()), float(pts[:, 1].min())
        px1, py1 = float(pts[:, 0].max()), float(pts[:, 1].max())
        xmin = max(px0 - 0.8, tx0 - 18.0)
        xmax = min(px1 + 0.8, tx1 + 18.0)
        ymin = max(py0 - 0.8, ty0 - 18.0)
        ymax = min(py1 + 0.8, ty1 + 18.0)
    elif len(pts) >= 2000:
        xmin = float(np.percentile(pts[:, 0], 0.3)) - 1.5
        xmax = float(np.percentile(pts[:, 0], 99.7)) + 1.5
        ymin = float(np.percentile(pts[:, 1], 0.3)) - 1.5
        ymax = float(np.percentile(pts[:, 1], 99.7)) + 1.5
    else:
        xmin, ymin = (pts[:, :2].min(axis=0) - 0.8).tolist()
        xmax, ymax = (pts[:, :2].max(axis=0) + 0.8).tolist()

    res = max(0.05, min(0.5, float(res_req)))
    span_max = max(xmax - xmin, ymax - ymin)
    if span_max / res > 1180.0:
        res = round(max(res, span_max / 1180.0), 4)
    w = max(8, min(1200, int(math.ceil((xmax - xmin) / res))))
    hgt = max(8, min(1200, int(math.ceil((ymax - ymin) / res))))
    return xmin, ymin, w, hgt, res


def _project_humanoid_grid(
    pts: Any,
    plane: Tuple[float, float, float],
    traj: Any,
    res_req: float,
) -> Tuple[Dict[str, Any], bytes, Any]:
    """Re-project 3D point cloud into humanoid-height (0.15~1.85m) occupancy grid."""
    xmin, ymin, w, hgt, res = _compute_clean_bounds(pts, traj, res_req)
    xmax = xmin + w * res
    ymax = ymin + hgt * res

    inb = (
        (pts[:, 0] >= xmin)
        & (pts[:, 0] < xmax)
        & (pts[:, 1] >= ymin)
        & (pts[:, 1] < ymax)
    )
    sub = pts[inb] if np.any(inb) else pts
    a, b, c = plane
    h_rel = sub[:, 2] - (a * sub[:, 0] + b * sub[:, 1] + c)

    ix = np.clip(np.floor((sub[:, 0] - xmin) / res).astype(np.int32), 0, w - 1)
    iy = np.clip(np.floor((sub[:, 1] - ymin) / res).astype(np.int32), 0, hgt - 1)

    eff_min_pts = 2 if len(sub) >= 6000 else 1
    obs = (h_rel >= 0.15) & (h_rel <= 1.85)
    gnd = (h_rel >= -0.28) & (h_rel <= 0.18)

    obs_count = np.zeros((hgt, w), dtype=np.int32)
    if np.any(obs):
        np.add.at(obs_count, (iy[obs], ix[obs]), 1)
    gnd_count = np.zeros((hgt, w), dtype=np.int32)
    if np.any(gnd):
        np.add.at(gnd_count, (iy[gnd], ix[gnd]), 1)

    occupied = obs_count >= eff_min_pts
    ghost_noise = occupied & (obs_count <= 3) & (gnd_count >= obs_count * 3)
    if np.any(ghost_noise):
        occupied = occupied & ~ghost_noise

    if len(sub) >= 4000 and hgt >= 3 and w >= 3 and np.any(occupied):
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

    # Carve narrow free corridor along recorded walk trajectory (exempting dense walls)
    if traj is not None and len(traj) >= 2:
        rad_cells = max(1, int(math.ceil(0.30 / res)))
        dg_y, dg_x = np.ogrid[-rad_cells : rad_cells + 1, -rad_cells : rad_cells + 1]
        offsets = np.argwhere((dg_x * dg_x + dg_y * dg_y) <= rad_cells * rad_cells) - rad_cells
        cxs = np.floor((traj[:, 0] - xmin) / res).astype(np.int32)
        cys = np.floor((traj[:, 1] - ymin) / res).astype(np.int32)
        for cx, cy in zip(cxs.tolist(), cys.tolist()):
            ys = cy + offsets[:, 0]
            xs = cx + offsets[:, 1]
            m = (xs >= 0) & (xs < w) & (ys >= 0) & (ys < hgt)
            if np.any(m):
                vx, vy = xs[m], ys[m]
                # Where the robot physically drove, dynamic operator trails in raw PCD must not block the path
                occupied[vy, vx] = False
                free[vy, vx] = True

    free = _erode3(_dilate3(free)) & ~occupied

    gray = np.full((hgt, w), 196, dtype=np.uint8)
    gray[free] = 248
    gray[occupied] = 28
    flipped = np.ascontiguousarray(np.flipud(gray))
    meta = {
        "width": w,
        "height": hgt,
        "resolution": round(res, 4),
        "origin": [round(float(xmin), 3), round(float(ymin), 3), 0.0],
    }
    return meta, encode_grayscale_png(w, hgt, flipped), classify_grayscale_to_trinary(flipped)


def _import_single_group(
    assets: Dict[str, Path],
    target_name: str,
    raw_fname: str,
    scene_maps_dir: Path,
    *,
    humanoid_regrid: bool = True,
    z_offset_m: Optional[float] = None,
    resolution: float = 0.10,
) -> Dict[str, Any]:
    cloud_path = assets.get(".pcd") or assets.get(".npy")
    occ_path = assets.get(".occ.npz")
    walk_path = assets.get(".walk.json")
    img_path = assets.get(".pgm") or assets.get(".png")
    yaml_path = assets.get(".yaml") or assets.get(".yml")

    pts: Optional[Any] = None
    if cloud_path is not None:
        raw_pts = load_pcd_xyz(cloud_path) if cloud_path.suffix.lower() == ".pcd" else np.asarray(np.load(cloud_path), dtype=np.float32)
        if raw_pts.ndim == 2 and raw_pts.shape[1] >= 3 and len(raw_pts) > 0:
            raw_pts = np.ascontiguousarray(raw_pts[:, :3], dtype=np.float32)
            raw_pts = raw_pts[np.isfinite(raw_pts).all(axis=1)]
            if len(raw_pts) > 0:
                pts = raw_pts

    occ_npz = _load_occ_npz(occ_path)
    traj = _load_walk_trajectory(walk_path)
    plane = (0.0, 0.0, 0.0)
    orig_plane = (0.0, 0.0, 0.0)
    leveled = False
    if pts is not None:
        a, b, c = _fit_tilted_ground(pts, occ_npz, traj)
        if z_offset_m is not None:
            pts[:, 2] += float(z_offset_m)
            c += float(z_offset_m)
        orig_plane = (a, b, c)
        if humanoid_regrid and (math.hypot(a, b) > 0.004 or abs(c) > 0.05):
            pts = level_pointcloud_to_horizontal(pts, orig_plane)
            if traj is not None and traj.shape[1] >= 3:
                traj_3d = level_pointcloud_to_horizontal(traj[:, :3], orig_plane)
                traj = traj_3d
            plane = (0.0, 0.0, 0.0)
            leveled = True
        else:
            plane = orig_plane

    ydata = _parse_map_yaml(yaml_path)
    res_f = max(0.05, min(0.5, float(resolution or 0.10)))
    used_regrid = False

    if pts is not None and (humanoid_regrid or (occ_npz is None and img_path is None)):
        meta_proj, png_bytes, trinary = _project_humanoid_grid(pts, plane, traj, res_f)
        used_regrid = True
    elif occ_npz is not None:
        cells = occ_npz["cells"]
        h_img, w_img = int(cells.shape[0]), int(cells.shape[1])
        r_n = float(occ_npz["res"])
        ori = [float(occ_npz["origin"][0]), float(occ_npz["origin"][1]), 0.0]
        tri_bot = np.full((h_img, w_img), UNKNOWN, dtype=np.uint8)
        tri_bot[cells == 0] = FREE
        tri_bot[cells == 100] = OCCUPIED
        trinary = np.ascontiguousarray(np.flipud(tri_bot))
        gray_vis = np.full((h_img, w_img), 196, dtype=np.uint8)
        gray_vis[trinary == FREE] = 248
        gray_vis[trinary == OCCUPIED] = 28
        meta_proj = {"width": w_img, "height": h_img, "resolution": round(r_n, 4), "origin": ori}
        png_bytes = encode_grayscale_png(w_img, h_img, gray_vis)
    elif img_path is not None:
        raw_gray = read_pgm_l(img_path) if img_path.suffix.lower() == ".pgm" else decode_grayscale_png(img_path.read_bytes())
        trinary = classify_grayscale_to_trinary(
            raw_gray,
            occupied_thresh=float(ydata.get("occupied_thresh") or OUT_THRESH["occupied_thresh"]),
            free_thresh=float(ydata.get("free_thresh") or OUT_THRESH["free_thresh"]),
            negate=int(ydata.get("negate") or 0),
        )
        h_img, w_img = int(trinary.shape[0]), int(trinary.shape[1])
        yaml_res = float(ydata.get("resolution") or res_f)
        ori_raw = ydata.get("origin")
        ori = (
            [float(ori_raw[0]), float(ori_raw[1]), float(ori_raw[2]) if len(ori_raw) >= 3 else 0.0]
            if isinstance(ori_raw, (list, tuple)) and len(ori_raw) >= 2
            else [round(-w_img * yaml_res * 0.5, 3), round(-h_img * yaml_res * 0.5, 3), 0.0]
        )
        meta_proj = {"width": w_img, "height": h_img, "resolution": yaml_res, "origin": ori}
        png_bytes = encode_grayscale_png(w_img, h_img, trinary)
    else:
        raise ValueError(f"地图组 '{target_name}' 缺少可用的 3D 点云或 2D 栅格数据")

    clean = sanitize_map_name(target_name)
    scene_maps_dir.mkdir(parents=True, exist_ok=True)
    target_dir = scene_maps_dir / clean
    if target_dir.exists():
        clean = sanitize_map_name(f"{clean}_{time.strftime('%H%M%S')}")
        target_dir = scene_maps_dir / clean

    w_out = int(meta_proj["width"])
    h_out = int(meta_proj["height"])
    res_out = float(meta_proj["resolution"])
    ori_out = [float(v) for v in (meta_proj.get("origin") or [0.0, 0.0, 0.0])[:3]]
    pts_count = int(len(pts)) if pts is not None else 0
    has_cloud = pts_count > 0

    stage = scene_maps_dir / f".import_{uuid.uuid4().hex}"
    stage.mkdir()
    try:
        (stage / "map.png").write_bytes(png_bytes)
        write_pgm_l(stage / "map.pgm", trinary)
        write_map_yaml(stage / "map.yaml", resolution=res_out, origin=ori_out, image="map.pgm")
        if has_cloud and pts is not None:
            np.save(stage / "cloud.npy", pts)
        import os as _os
        from .g1_map_assets import ensure_g1_map_assets

        g1_assets = ensure_g1_map_assets(
            stage,
            pts=pts if has_cloud else None,
            build_planes=bool(has_cloud and (_os.environ.get("ROBOT_TYPE", "").strip().lower() == "g1" or _os.environ.get("G1_BUILD_AS2_ASSETS", "0") == "1")),
        )
        meta = {
            "name": clean,
            "map_version": str(time.time_ns()),
            "engine": "fast_lio" if has_cloud else "external_import",
            "storage_type": "local_scene",
            "source": "external_archive_regrid" if used_regrid else "external_archive_2d",
            "source_filename": raw_fname,
            "saved_at": time.strftime("%Y-%m-%d %H:%M:%S"),
            "resolution": round(res_out, 4),
            "width": w_out,
            "height": h_out,
            "origin": [round(v, 4) for v in ori_out],
            "floor_z_m": round(float(plane[2]), 3),
            "ground_plane": [round(float(v), 5) for v in plane],
            "original_ground_plane": [round(float(v), 5) for v in orig_plane],
            "leveled": bool(leveled),
            "has_cloud": has_cloud,
            "has_pcd": bool(g1_assets.get("has_pcd", False)),
            "has_planes": bool(g1_assets.get("has_planes", False)),
            "planes_point_count": int(g1_assets.get("planes_point_count", 0)),
            "as2_ready": bool(g1_assets.get("as2_ready", False)),
            "point_count": pts_count,
            "occupied_thresh": OUT_THRESH["occupied_thresh"],
            "free_thresh": OUT_THRESH["free_thresh"],
        }
        (stage / "meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
        stage.rename(target_dir)
    except Exception:
        shutil.rmtree(stage, ignore_errors=True)
        raise

    return {
        "success": True,
        "map_name": clean,
        "name": clean,
        "has_cloud": has_cloud,
        "point_count": pts_count,
        "width": w_out,
        "height": h_out,
        "resolution": round(res_out, 4),
        "reprojected_2d": used_regrid,
    }


def import_external_map_archive(
    archive_bytes: bytes,
    filename: str,
    scene_maps_dir: Path,
    *,
    map_name: str = "",
    humanoid_regrid: bool = True,
    z_offset_m: Optional[float] = None,
    resolution: float = 0.10,
) -> Dict[str, Any]:
    """Import an external .zip (single or multi-map) or .pcd/.npy/.occ.npz map into scene_maps_dir."""
    if np is None:
        raise RuntimeError("numpy is required to import map archives")
    if not archive_bytes:
        raise ValueError("上传的地图文件为空")

    raw_fname = str(filename or "external_map").strip()
    lower_fname = raw_fname.lower()
    default_stem = _split_map_stem(Path(raw_fname))[0] or "external_map"
    suffix = Path(raw_fname).suffix.lower()

    with tempfile.TemporaryDirectory() as tmp_str:
        tmp_dir = Path(tmp_str)
        if suffix == ".zip":
            files = _safe_extract_zip(archive_bytes, tmp_dir)
            groups_raw: Dict[Tuple[Path, str], Dict[str, Path]] = defaultdict(dict)
            for p in files:
                if any(part.startswith((".", "__MACOSX")) for part in p.relative_to(tmp_dir).parts):
                    continue
                stem, ext = _split_map_stem(p)
                if ext in _COMPOUND_EXTS or ext in _SIMPLE_EXTS:
                    groups_raw[(p.parent, stem)][ext] = p
            groups: List[Tuple[str, Dict[str, Path]]] = [
                (stem, assets)
                for (_parent, stem), assets in sorted(groups_raw.items(), key=lambda kv: kv[0][1])
                if any(k in assets for k in (".pcd", ".npy", ".occ.npz", ".pgm", ".png"))
            ]
        elif lower_fname.endswith(".occ.npz") or suffix in (".pcd", ".npy", ".pgm", ".png"):
            ext_key = ".occ.npz" if lower_fname.endswith(".occ.npz") else suffix
            single_path = tmp_dir / f"map{ext_key}"
            single_path.write_bytes(archive_bytes)
            groups = [(default_stem, {ext_key: single_path})]
        else:
            raise ValueError(f"不支持的文件格式 {suffix or '(无扩展名)'}，请上传 .zip、.pcd、.npy 或 .occ.npz")

        if not groups:
            raise ValueError("压缩包内未找到可用地图文件（支持 .pcd/.npy/.occ.npz 与 .pgm/.png+.yaml）")

        imported: List[Dict[str, Any]] = []
        multi = len(groups) > 1
        for stem, assets in groups:
            if multi:
                chosen_name = f"{map_name.strip()}_{stem}" if map_name.strip() else stem
            else:
                chosen_name = map_name.strip() or default_stem
            item = _import_single_group(
                assets,
                chosen_name,
                raw_fname,
                scene_maps_dir,
                humanoid_regrid=humanoid_regrid,
                z_offset_m=z_offset_m,
                resolution=resolution,
            )
            imported.append(item)

    primary = max(imported, key=lambda it: (int(it.get("point_count") or 0), int(it.get("width") or 0) * int(it.get("height") or 0)))
    if len(imported) == 1:
        msg = (
            f"已导入外部地图「{primary['map_name']}」"
            f"（{primary['width']}×{primary['height']} @ {primary['resolution']:.2f}m，{primary['point_count']:,} 点）"
        )
    else:
        msg = (
            f"已从压缩包批量导入 {len(imported)} 张地图"
            f"（默认选中最大图「{primary['map_name']}」：{primary['width']}×{primary['height']}，{primary['point_count']:,} 点）"
        )
    return {
        **primary,
        "imported_maps": imported,
        "message": msg,
    }
