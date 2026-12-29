"""2D occupancy grid editor & 3D->2D regrid engine for AgiBot X2 Ops Console.

Adapted under the MIT License from:
  https://github.com/Leonhart999/slam-autonav-console (robot_console/map_edit.py, map_regrid.py).

Pure stdlib + NumPy implementation (no PIL/cv2 required on Orin NX) with atomic staging saves:
edits and regrids ALWAYS create a new immutable map version folder and never corrupt the source map.
"""

from __future__ import annotations

import json
import math
import os
from pathlib import Path
import re
import shutil
import struct
import time
import uuid
import zlib
from typing import Any, Dict, List, Optional, Tuple

try:
    import numpy as np  # type: ignore
except ImportError:  # pragma: no cover - host fallback without numpy
    np = None  # type: ignore

OCCUPIED, UNKNOWN, FREE = 0, 205, 254
TRINARY_VALUES = (OCCUPIED, UNKNOWN, FREE)
MODE_OF = {FREE: "free", OCCUPIED: "occupied", UNKNOWN: "unknown"}
OUT_THRESH = {"occupied_thresh": 0.65, "free_thresh": 0.15}
MAP_NAME_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_-]{0,47}$")
MAX_GRID_CELLS = 4_000_000


def sanitize_map_name(name: str) -> str:
    raw = str(name or "").strip()
    if not raw or ".." in raw or "/" in raw or "\\" in raw:
        raise ValueError(f"无效地图名称: {name!r}（不允许路径分隔符或 ..）")
    clean = re.sub(r"[^A-Za-z0-9_-]", "_", raw)[:48].strip("_")
    if not clean or not MAP_NAME_RE.fullmatch(clean):
        raise ValueError(f"无效地图名称: {name!r}（仅支持字母、数字、下划线和短横线）")
    return clean


def _ensure_within(root: Path, target: Path) -> Path:
    r = root.resolve()
    t = target.resolve()
    if t != r and r not in t.parents:
        raise ValueError("非法地图路径")
    return t


def write_pgm_l(path: Path, grid_u8: Any) -> None:
    """Write a 2D uint8 array (row 0 = top) as binary P5 PGM."""
    if np is not None and hasattr(grid_u8, "shape"):
        h, w = int(grid_u8.shape[0]), int(grid_u8.shape[1])
        body = np.ascontiguousarray(grid_u8, dtype=np.uint8).tobytes()
    else:
        raise RuntimeError("numpy is required to write PGM grids")
    header = f"P5\n{w} {h}\n255\n".encode("ascii")
    path.write_bytes(header + body)


def read_pgm_l(path: Path) -> Any:
    """Read binary P5 or ASCII P2 PGM into a 2D uint8 NumPy array (row 0 = top)."""
    if np is None:
        raise RuntimeError("numpy is required to read PGM grids")
    raw = path.read_bytes()
    idx = 0
    n = len(raw)

    def _next_token() -> bytes:
        nonlocal idx
        while idx < n:
            b = raw[idx : idx + 1]
            if b in b" \t\r\n":
                idx += 1
                continue
            if b == b"#":
                nl = raw.find(b"\n", idx)
                idx = n if nl < 0 else nl + 1
                continue
            break
        start = idx
        while idx < n and raw[idx : idx + 1] not in b" \t\r\n#":
            idx += 1
        return raw[start:idx]

    magic = _next_token()
    w = int(_next_token())
    h = int(_next_token())
    maxval = int(_next_token())
    if magic == b"P5":
        if idx < n and raw[idx : idx + 1] in b" \t\r\n":
            idx += 1
        expected = w * h * (2 if maxval > 255 else 1)
        payload = raw[idx : idx + expected]
        if len(payload) < w * h:
            raise ValueError(f"PGM data truncated ({len(payload)} < {w * h})")
        if maxval > 255:
            arr16 = np.frombuffer(payload, dtype=">u2", count=w * h).reshape((h, w))
            return np.clip((arr16.astype(np.float32) * 255.0) / float(maxval), 0, 255).astype(np.uint8)
        return np.frombuffer(payload, dtype=np.uint8, count=w * h).reshape((h, w)).copy()
    if magic == b"P2":
        vals = [int(tok) for tok in raw[idx:].split() if tok]
        if len(vals) < w * h:
            raise ValueError("ASCII PGM data truncated")
        arr = np.asarray(vals[: w * h], dtype=np.float32).reshape((h, w))
        if maxval != 255 and maxval > 0:
            arr = arr * (255.0 / float(maxval))
        return np.clip(arr, 0, 255).astype(np.uint8)
    raise ValueError(f"Unsupported PGM format: {magic!r}")


def decode_grayscale_png(png_bytes: bytes) -> Any:
    """Decode standard 8-bit grayscale/RGB/RGBA PNG into a 2D uint8 NumPy array (pure stdlib + numpy)."""
    if np is None:
        raise RuntimeError("numpy is required to decode PNG grids")
    if len(png_bytes) < 24 or png_bytes[:8] != b"\x89PNG\r\n\x1a\n":
        raise ValueError("Invalid PNG header")
    pos = 8
    w = h = bit_depth = color_type = 0
    idat_parts: List[bytes] = []
    while pos + 8 <= len(png_bytes):
        chunk_len, chunk_type = struct.unpack(">I4s", png_bytes[pos : pos + 8])
        pos += 8
        chunk_data = png_bytes[pos : pos + chunk_len]
        pos += chunk_len + 4  # skip CRC
        if chunk_type == b"IHDR":
            w, h, bit_depth, color_type, _comp, _filt, interlace = struct.unpack(">IIBBBBB", chunk_data[:13])
            if bit_depth != 8 or interlace != 0:
                raise ValueError(f"Unsupported PNG bit_depth={bit_depth} interlace={interlace}")
        elif chunk_type == b"IDAT":
            idat_parts.append(chunk_data)
        elif chunk_type == b"IEND":
            break
    if w <= 0 or h <= 0 or not idat_parts:
        raise ValueError("Incomplete PNG image")

    bpp_map = {0: 1, 2: 3, 4: 2, 6: 4}
    bpp = bpp_map.get(color_type)
    if bpp is None:
        raise ValueError(f"Unsupported PNG color_type={color_type}")
    raw = zlib.decompress(b"".join(idat_parts))
    stride = w * bpp
    expected = h * (stride + 1)
    if len(raw) < expected:
        raise ValueError("Truncated PNG scanlines")

    out = np.zeros((h, stride), dtype=np.uint8)
    prev = np.zeros(stride, dtype=np.uint8)
    for y in range(h):
        off = y * (stride + 1)
        filt = raw[off]
        row = np.frombuffer(raw, dtype=np.uint8, count=stride, offset=off + 1).copy()
        if filt == 0:
            recon = row
        elif filt == 1:  # Sub
            recon = row.astype(np.int32)
            for i in range(bpp, stride):
                recon[i] = (recon[i] + recon[i - bpp]) & 0xFF
            recon = recon.astype(np.uint8)
        elif filt == 2:  # Up
            recon = ((row.astype(np.int32) + prev.astype(np.int32)) & 0xFF).astype(np.uint8)
        elif filt == 3:  # Average
            recon = row.astype(np.int32)
            p_i = prev.astype(np.int32)
            for i in range(stride):
                left = int(recon[i - bpp]) if i >= bpp else 0
                recon[i] = (recon[i] + ((left + int(p_i[i])) >> 1)) & 0xFF
            recon = recon.astype(np.uint8)
        elif filt == 4:  # Paeth
            recon = row.astype(np.int32)
            p_i = prev.astype(np.int32)
            for i in range(stride):
                a = int(recon[i - bpp]) if i >= bpp else 0
                b = int(p_i[i])
                c = int(p_i[i - bpp]) if i >= bpp else 0
                p = a + b - c
                pa, pb, pc = abs(p - a), abs(p - b), abs(p - c)
                pr = a if (pa <= pb and pa <= pc) else (b if pb <= pc else c)
                recon[i] = (recon[i] + pr) & 0xFF
            recon = recon.astype(np.uint8)
        else:
            raise ValueError(f"Unsupported PNG filter={filt}")
        out[y] = recon
        prev = recon

    if color_type == 0:
        return out.reshape((h, w))
    if color_type == 4:
        return out.reshape((h, w, 2))[:, :, 0].copy()
    ch = 3 if color_type == 2 else 4
    rgb = out.reshape((h, w, ch))[:, :, :3].astype(np.float32)
    return np.clip(0.299 * rgb[:, :, 0] + 0.587 * rgb[:, :, 1] + 0.114 * rgb[:, :, 2], 0, 255).astype(np.uint8)


def classify_grayscale_to_trinary(
    gray: Any,
    *,
    occupied_thresh: float = 0.65,
    free_thresh: float = 0.15,
    negate: int = 0,
) -> Any:
    """Classify grayscale map pixels into Nav2 trinary (0=occupied, 205=unknown, 254=free)."""
    if np is None:
        raise RuntimeError("numpy is required to classify occupancy grids")
    arr = np.asarray(gray, dtype=np.float32)
    p = (arr / 255.0) if int(negate) else ((255.0 - arr) / 255.0)
    out = np.full(arr.shape, UNKNOWN, dtype=np.uint8)
    out[p > float(occupied_thresh)] = OCCUPIED
    out[p < float(free_thresh)] = FREE
    return out


def write_map_yaml(path: Path, *, resolution: float, origin: List[float], image: str = "map.pgm") -> None:
    """Write standard ROS 2 / Nav2 map.yaml metadata."""
    ox = round(float(origin[0]), 4) if len(origin) > 0 else 0.0
    oy = round(float(origin[1]), 4) if len(origin) > 1 else 0.0
    oyaw = round(float(origin[2]), 4) if len(origin) > 2 else 0.0
    text = (
        f"image: {image}\n"
        f"mode: trinary\n"
        f"resolution: {round(float(resolution), 5)}\n"
        f"origin: [{ox}, {oy}, {oyaw}]\n"
        f"negate: 0\n"
        f"occupied_thresh: {OUT_THRESH['occupied_thresh']}\n"
        f"free_thresh: {OUT_THRESH['free_thresh']}\n"
    )
    path.write_text(text, encoding="utf-8")


def _load_map_meta(target_dir: Path) -> Dict[str, Any]:
    try:
        from tour_guide_bringup.map_metadata import load_map_metadata

        return load_map_metadata(target_dir).to_dict()
    except Exception:
        pass
    meta_file = target_dir / "meta.json"
    if meta_file.is_file():
        try:
            data = json.loads(meta_file.read_text(encoding="utf-8"))
            if isinstance(data, dict):
                return data
        except Exception:
            pass
    return {"name": target_dir.name, "resolution": 0.15, "origin": [0.0, 0.0, 0.0]}


def _load_map_grayscale(target_dir: Path) -> Any:
    pgm = target_dir / "map.pgm"
    png = target_dir / "map.png"
    if pgm.is_file():
        return read_pgm_l(pgm)
    if png.is_file():
        return decode_grayscale_png(png.read_bytes())
    raise FileNotFoundError(f"地图 {target_dir.name} 缺少 2D 栅格图像 (map.pgm/map.png)")


def get_map_detail(maps_dir: Path, map_name: str) -> Dict[str, Any]:
    clean = sanitize_map_name(map_name)
    target_dir = _ensure_within(maps_dir, maps_dir / clean)
    if not target_dir.is_dir():
        raise FileNotFoundError(f"未找到地图: {clean}")
    meta = _load_map_meta(target_dir)
    has_grid = (target_dir / "map.pgm").is_file() or (target_dir / "map.png").is_file()
    has_cloud = (target_dir / "cloud.npy").is_file()
    w = int(meta.get("width") or 0)
    h = int(meta.get("height") or 0)
    res = float(meta.get("resolution") or 0.15)
    if (w <= 0 or h <= 0) and has_grid and np is not None:
        try:
            g = _load_map_grayscale(target_dir)
            h, w = int(g.shape[0]), int(g.shape[1])
        except Exception:
            pass
    total_bytes = sum(p.stat().st_size for p in target_dir.rglob("*") if p.is_file())
    from .g1_map_assets import inspect_g1_map_assets

    g1_assets = inspect_g1_map_assets(target_dir)
    return {
        **meta,
        "name": clean,
        "width": w,
        "height": h,
        "resolution": round(res, 4),
        "origin": list(meta.get("origin") or [0.0, 0.0, 0.0]),
        "size_m": [round(w * res, 2), round(h * res, 2)],
        "has_grid": has_grid,
        "has_cloud": has_cloud,
        "has_pcd": g1_assets["has_pcd"],
        "has_planes": g1_assets["has_planes"],
        "planes_point_count": g1_assets["planes_point_count"],
        "as2_ready": g1_assets["as2_ready"],
        "file_size_kb": round(total_bytes / 1024.0, 1),
        "edits": list(meta.get("edits") or []),
    }


def get_map_grid_png(maps_dir: Path, map_name: str, encode_grayscale_png_fn: Any) -> Tuple[Dict[str, Any], bytes]:
    clean = sanitize_map_name(map_name)
    target_dir = _ensure_within(maps_dir, maps_dir / clean)
    if not target_dir.is_dir():
        raise FileNotFoundError(f"未找到地图: {clean}")
    detail = get_map_detail(maps_dir, clean)
    png_file = target_dir / "map.png"
    if png_file.is_file():
        return detail, png_file.read_bytes()
    gray = _load_map_grayscale(target_dir)
    h, w = int(gray.shape[0]), int(gray.shape[1])
    return detail, encode_grayscale_png_fn(w, h, gray)


def get_map_cloud_bin(maps_dir: Path, map_name: str, encode_cloud_frame_fn: Any, max_points: int = 5_000_000) -> bytes:
    if np is None:
        raise RuntimeError("numpy is required to serve 3D map clouds")
    clean = sanitize_map_name(map_name)
    target_dir = _ensure_within(maps_dir, maps_dir / clean)
    cloud_file = target_dir / "cloud.npy"
    if not cloud_file.is_file():
        return encode_cloud_frame_fn({"type": "map", "epoch": 1, "offset": 0, "count": 0, "total": 0, "reset": True}, np.empty((0, 3), dtype=np.float32))
    pts = np.load(cloud_file)
    if pts.ndim != 2 or pts.shape[1] < 3:
        pts = np.empty((0, 3), dtype=np.float32)
    else:
        pts = np.ascontiguousarray(pts[:, :3], dtype=np.float32)
        pts = pts[np.isfinite(pts).all(axis=1)]
    if len(pts) > max_points:
        stride = max(1, int(math.ceil(len(pts) / float(max_points))))
        pts = pts[::stride]
    extent = None
    if len(pts) >= 4:
        lo = pts.min(axis=0)
        hi = pts.max(axis=0)
        extent = [round(float(v), 2) for v in (lo[0], lo[1], lo[2], hi[0], hi[1], hi[2])]
    head = {
        "type": "map",
        "epoch": 1,
        "offset": 0,
        "count": int(len(pts)),
        "total": int(len(pts)),
        "reset": True,
        "voxel": 0.08,
        "extent": extent,
        "synthetic": False,
        "map_name": clean,
    }
    return encode_cloud_frame_fn(head, pts)


def get_map_edit_grid(maps_dir: Path, map_name: str) -> Tuple[bytes, int, int, float, List[float]]:
    """Load saved map 2D grid classified to Nav2 trinary (0/205/254) raw uint8 bytes (row 0 = top)."""
    clean = sanitize_map_name(map_name)
    target_dir = _ensure_within(maps_dir, maps_dir / clean)
    if not target_dir.is_dir():
        raise FileNotFoundError(f"未找到地图: {clean}")
    meta = _load_map_meta(target_dir)
    gray = _load_map_grayscale(target_dir)
    trinary = classify_grayscale_to_trinary(
        gray,
        occupied_thresh=float(meta.get("occupied_thresh", OUT_THRESH["occupied_thresh"])),
        free_thresh=float(meta.get("free_thresh", OUT_THRESH["free_thresh"])),
        negate=int(meta.get("negate", 0)),
    )
    h, w = int(trinary.shape[0]), int(trinary.shape[1])
    res = float(meta.get("resolution") or 0.15)
    origin = [float(v) for v in (meta.get("origin") or [0.0, 0.0, 0.0])[:3]]
    while len(origin) < 3:
        origin.append(0.0)
    return trinary.tobytes(), w, h, res, origin


def save_edited_map(
    maps_dir: Path,
    source_name: str,
    new_name: str,
    body: bytes,
    encode_grayscale_png_fn: Any,
    *,
    overwrite: bool = False,
) -> Dict[str, Any]:
    """Save an edited 2D trinary grid as a new immutable version or atomic overwrite."""
    if np is None:
        raise RuntimeError("numpy is required to save edited maps")
    src_clean = sanitize_map_name(source_name)
    dst_clean = src_clean if (overwrite and not str(new_name or "").strip()) else sanitize_map_name(new_name)
    src_dir = _ensure_within(maps_dir, maps_dir / src_clean)
    dst_dir = _ensure_within(maps_dir, maps_dir / dst_clean)
    if not src_dir.is_dir():
        raise FileNotFoundError(f"未找到源地图: {src_clean}")
    if dst_dir.exists() and not overwrite:
        raise ValueError(f"目标地图版本「{dst_clean}」已存在，请换一个名称")

    orig_bytes, w, h, res, origin = get_map_edit_grid(maps_dir, src_clean)
    if len(body) != w * h or (w * h) > MAX_GRID_CELLS:
        raise ValueError(f"栅格字节长度不匹配（期望 {w * h}，收到 {len(body)}）")
    original = np.frombuffer(orig_bytes, dtype=np.uint8).reshape((h, w))
    grid = np.frombuffer(body, dtype=np.uint8).reshape((h, w)).copy()
    if not np.isin(grid, TRINARY_VALUES).all():
        raise ValueError("栅格像素仅允许 0(障碍) / 205(未知) / 254(空闲)")

    changed = grid != original
    if not np.any(changed):
        raise ValueError("尚未对地图做任何涂改")
    counts = {MODE_OF[v]: int(np.count_nonzero(changed & (grid == v))) for v in TRINARY_VALUES}

    maps_dir.mkdir(parents=True, exist_ok=True)
    stage = maps_dir / f".edit_{uuid.uuid4().hex}"
    stage.mkdir()
    try:
        cloud_src = src_dir / "cloud.npy"
        has_cloud = False
        if cloud_src.is_file() and not cloud_src.is_symlink():
            try:
                os.link(cloud_src, stage / "cloud.npy")
            except OSError:
                shutil.copy2(cloud_src, stage / "cloud.npy")
            has_cloud = True

        # Preserve G1 AS2 localization assets (map.pcd + planes) when editing 2D occupancy grid
        from .g1_map_assets import ensure_g1_map_assets

        g1_assets = ensure_g1_map_assets(
            stage,
            inherit_from=src_dir,
            build_planes=(os.environ.get("ROBOT_TYPE", "").strip().lower() == "g1"),
        )

        write_pgm_l(stage / "map.pgm", grid)
        png_bytes = encode_grayscale_png_fn(w, h, grid)
        (stage / "map.png").write_bytes(png_bytes)
        write_map_yaml(stage / "map.yaml", resolution=res, origin=origin, image="map.pgm")

        src_meta = _load_map_meta(src_dir)
        edits = list(src_meta.get("edits") or [])
        edits.append(
            {
                "parent": src_clean,
                "time": time.strftime("%Y-%m-%d %H:%M:%S"),
                "cells": counts,
                "tool": "x2_ops_map_editor",
            }
        )
        new_meta = {
            **src_meta,
            "name": dst_clean,
            "parent": src_clean,
            "source": "edit",
            "map_version": f"v{time.time_ns()}",
            "saved_at": time.strftime("%Y-%m-%d %H:%M:%S"),
            "resolution": round(res, 5),
            "width": w,
            "height": h,
            "origin": [round(v, 4) for v in origin],
            "has_cloud": has_cloud,
            "has_pcd": bool(g1_assets.get("has_pcd", False)),
            "has_planes": bool(g1_assets.get("has_planes", False)),
            "planes_point_count": int(g1_assets.get("planes_point_count", 0)),
            "as2_ready": bool(g1_assets.get("has_pcd", False) and g1_assets.get("has_planes", False)),
            "occupied_thresh": OUT_THRESH["occupied_thresh"],
            "free_thresh": OUT_THRESH["free_thresh"],
            "edits": edits,
        }
        (stage / "meta.json").write_text(json.dumps(new_meta, ensure_ascii=False, indent=2), encoding="utf-8")
        if overwrite and dst_dir.exists():
            backup_dir = maps_dir / f".bak_{dst_clean}_{uuid.uuid4().hex}"
            dst_dir.rename(backup_dir)
            try:
                stage.rename(dst_dir)
            except Exception:
                if backup_dir.exists() and not dst_dir.exists():
                    backup_dir.rename(dst_dir)
                raise
            shutil.rmtree(backup_dir, ignore_errors=True)
        else:
            stage.rename(dst_dir)
    except Exception:
        shutil.rmtree(stage, ignore_errors=True)
        raise

    return {
        "success": True,
        "name": dst_clean,
        "parent": src_clean,
        "overwrite": bool(overwrite),
        "changed": counts,
        "width": w,
        "height": h,
        "map": new_meta,
        "message": (
            f"已直接覆盖保存地图「{dst_clean}」（空闲 {counts['free']} · 障碍 {counts['occupied']} · 未知 {counts['unknown']} 格）"
            if overwrite
            else f"已另存修图版本「{dst_clean}」（空闲 {counts['free']} · 障碍 {counts['occupied']} · 未知 {counts['unknown']} 格）"
        ),
    }


def _dilate_radius(mask: Any, radius_cells: int) -> Any:
    r = max(0, int(radius_cells))
    if r == 0:
        return mask
    h, w = mask.shape
    out = mask.copy()
    padded = np.pad(mask, r, mode="constant", constant_values=False)
    for dy in range(-r, r + 1):
        for dx in range(-r, r + 1):
            if dx * dx + dy * dy <= r * r:
                out |= padded[r + dy : r + dy + h, r + dx : r + dx + w]
    return out


def regrid_saved_map(
    maps_dir: Path,
    source_name: str,
    new_name: str,
    *,
    res: float = 0.12,
    obs_min: float = 0.15,
    obs_max: float = 2.1,
    ground_tol: float = 0.15,
    inflate_m: float = 0.0,
    min_points: int = 1,
    level_ground: bool = True,
    project_fn: Any,
    encode_grayscale_png_fn: Any,
) -> Dict[str, Any]:
    """Re-project a saved map's 3D cloud.npy into a new 2D occupancy grid version."""
    if np is None:
        raise RuntimeError("numpy is required to regrid maps")
    src_clean = sanitize_map_name(source_name)
    dst_clean = sanitize_map_name(new_name)
    src_dir = _ensure_within(maps_dir, maps_dir / src_clean)
    dst_dir = _ensure_within(maps_dir, maps_dir / dst_clean)
    if not src_dir.is_dir():
        raise FileNotFoundError(f"未找到源地图: {src_clean}")
    if dst_dir.exists():
        raise ValueError(f"目标地图版本「{dst_clean}」已存在，请换一个名称")
    cloud_file = src_dir / "cloud.npy"
    if not cloud_file.is_file():
        raise ValueError(f"地图「{src_clean}」没有保存 3D 点云 (cloud.npy)，无法重新投影生成 2D 栅格")

    res_f = max(0.05, min(0.5, float(res)))
    omin = max(-1.0, min(5.0, float(obs_min)))
    omax = max(omin + 0.1, min(6.0, float(obs_max)))
    gtol = max(0.02, min(0.5, float(ground_tol)))
    inf_m = max(0.0, min(0.6, float(inflate_m)))
    min_pts = max(1, min(20, int(min_points)))

    pts = np.load(cloud_file)
    src_meta = _load_map_meta(src_dir)
    leveled = bool(src_meta.get("leveled", False))
    orig_plane = src_meta.get("ground_plane")
    if level_ground and not leveled and len(pts) >= 24:
        from .external_map_importer import _fit_tilted_ground, level_pointcloud_to_horizontal

        plane_fit = (
            (float(orig_plane[0]), float(orig_plane[1]), float(orig_plane[2]))
            if isinstance(orig_plane, (list, tuple)) and len(orig_plane) >= 3
            else _fit_tilted_ground(pts, None, None)
        )
        if math.hypot(plane_fit[0], plane_fit[1]) > 0.004 or abs(plane_fit[2]) > 0.05:
            pts = level_pointcloud_to_horizontal(pts, plane_fit)
            leveled = True
            orig_plane = [round(float(v), 5) for v in plane_fit]
    meta_proj, png_bytes = project_fn(
        pts,
        res=res_f,
        obs_min=omin,
        obs_max=omax,
        ground_tol=gtol,
        min_points=min_pts,
    )
    gray = decode_grayscale_png(png_bytes)
    trinary = classify_grayscale_to_trinary(gray)
    if inf_m > 0.0:
        rad_cells = max(1, int(round(inf_m / res_f)))
        occ = _dilate_radius(trinary == OCCUPIED, rad_cells)
        trinary[occ] = OCCUPIED
    h, w = int(trinary.shape[0]), int(trinary.shape[1])
    origin = [float(v) for v in (meta_proj.get("origin") or [0.0, 0.0, 0.0])[:3]]

    stage = maps_dir / f".regrid_{uuid.uuid4().hex}"
    stage.mkdir()
    try:
        if leveled:
            np.save(stage / "cloud.npy", np.asarray(pts, dtype=np.float32))
        else:
            try:
                os.link(cloud_file, stage / "cloud.npy")
            except OSError:
                shutil.copy2(cloud_file, stage / "cloud.npy")
        from .g1_map_assets import ensure_g1_map_assets

        g1_assets = ensure_g1_map_assets(
            stage,
            pts=pts if leveled else None,
            inherit_from=None if leveled else src_dir,
            build_planes=(os.environ.get("ROBOT_TYPE", "").strip().lower() == "g1"),
        )
        write_pgm_l(stage / "map.pgm", trinary)
        (stage / "map.png").write_bytes(encode_grayscale_png_fn(w, h, trinary))
        write_map_yaml(stage / "map.yaml", resolution=res_f, origin=origin, image="map.pgm")

        new_meta = {
            **src_meta,
            "name": dst_clean,
            "parent": src_clean,
            "source": "regrid",
            "leveled": leveled,
            **({"ground_plane": [0.0, 0.0, 0.0], "floor_z_m": 0.0, "original_ground_plane": orig_plane} if leveled else {}),
            "map_version": f"v{time.time_ns()}",
            "saved_at": time.strftime("%Y-%m-%d %H:%M:%S"),
            "resolution": round(res_f, 4),
            "width": w,
            "height": h,
            "origin": [round(v, 4) for v in origin],
            "has_cloud": True,
            "has_pcd": bool(g1_assets.get("has_pcd", False)),
            "has_planes": bool(g1_assets.get("has_planes", False)),
            "planes_point_count": int(g1_assets.get("planes_point_count", 0)),
            "as2_ready": bool(g1_assets.get("has_pcd", False) and g1_assets.get("has_planes", False)),
            "point_count": int(len(pts)),
            "occupied_thresh": OUT_THRESH["occupied_thresh"],
            "free_thresh": OUT_THRESH["free_thresh"],
            "regrid_params": {
                "res": res_f,
                "obs_min": omin,
                "obs_max": omax,
                "ground_tol": gtol,
                "inflate_m": inf_m,
                "min_points": min_pts,
            },
        }
        (stage / "meta.json").write_text(json.dumps(new_meta, ensure_ascii=False, indent=2), encoding="utf-8")
        stage.rename(dst_dir)
    except Exception:
        shutil.rmtree(stage, ignore_errors=True)
        raise

    return {
        "success": True,
        "name": dst_clean,
        "parent": src_clean,
        "map": new_meta,
        "message": f"已按 {res_f:.2f}m/格（高度 {omin:.2f}~{omax:.2f}m）重新生成地图「{dst_clean}」",
    }


def delete_saved_map(maps_dir: Path, map_name: str) -> Dict[str, Any]:
    clean = sanitize_map_name(map_name)
    target_dir = _ensure_within(maps_dir, maps_dir / clean)
    if not target_dir.is_dir():
        raise FileNotFoundError(f"未找到地图: {clean}")
    shutil.rmtree(target_dir)
    return {"success": True, "deleted": clean, "message": f"已删除地图「{clean}」"}


_FLOOR_18F_RECTS: Tuple[Tuple[float, float, float, float], ...] = (
    (46.0, 36.0, 728.0, 848.0),
    # North wing
    (46.0, 36.0, 361.0, 201.0),
    (413.0, 36.0, 361.0, 201.0),
    # West wing
    (46.0, 285.0, 192.0, 251.0),
    (46.0, 542.0, 192.0, 170.0),
    # East wing
    (587.0, 281.0, 187.0, 268.0),
    (587.0, 555.0, 187.0, 151.0),
    # South wing
    (46.0, 798.0, 110.0, 86.0),
    (160.0, 798.0, 86.0, 86.0),
    (250.0, 798.0, 76.0, 86.0),
    (330.0, 798.0, 78.0, 86.0),
    (412.0, 798.0, 74.0, 86.0),
    (490.0, 798.0, 86.0, 86.0),
    (580.0, 798.0, 86.0, 86.0),
    (670.0, 798.0, 104.0, 86.0),
    # Inner core halls & vestibule
    (292.0, 348.0, 238.0, 60.0),
    (476.0, 532.0, 54.0, 98.0),
)

_FLOOR_18F_CORE_POLY: Tuple[Tuple[float, float], ...] = (
    (286.0, 286.0),
    (536.0, 286.0),
    (536.0, 636.0),
    (424.0, 636.0),
    (424.0, 706.0),
    (286.0, 706.0),
    (286.0, 286.0),
)


def _build_18f_wall_samples(step_px: float = 3.0) -> Any:
    """Sample points along the 18F SVG architectural walls in (820x920) viewBox coords."""
    if np is None:
        raise RuntimeError("numpy is required for 18F auto-alignment")
    segs: List[Tuple[float, float, float, float]] = []
    for x, y, w, h in _FLOOR_18F_RECTS:
        segs.append((x, y, x + w, y))
        segs.append((x + w, y, x + w, y + h))
        segs.append((x + w, y + h, x, y + h))
        segs.append((x, y + h, x, y))
    for i in range(len(_FLOOR_18F_CORE_POLY) - 1):
        x0, y0 = _FLOOR_18F_CORE_POLY[i]
        x1, y1 = _FLOOR_18F_CORE_POLY[i + 1]
        segs.append((x0, y0, x1, y1))

    pts: List[Tuple[float, float]] = []
    for x0, y0, x1, y1 in segs:
        length = math.hypot(x1 - x0, y1 - y0)
        n = max(2, int(math.ceil(length / step_px)) + 1)
        for k in range(n):
            t = k / float(n - 1)
            pts.append((x0 + (x1 - x0) * t, y0 + (y1 - y0) * t))
    arr = np.asarray(pts, dtype=np.float32)
    # Deduplicate on a 1.5px grid
    q = np.round(arr / 1.5).astype(np.int32)
    _, uniq_idx = np.unique(q, axis=0, return_index=True)
    return arr[np.sort(uniq_idx)]


def _dominant_wall_angles_mod90(pts: Any) -> List[float]:
    """Estimate top wall orientation mod 90 deg from local neighbor vectors."""
    n = len(pts)
    if n < 12:
        return [0.0]
    sample = pts[:: max(1, n // 350)]
    diff = sample[:, None, :] - sample[None, :, :]
    d2 = (diff * diff).sum(axis=-1)
    mask = (d2 >= 0.04) & (d2 <= 1.2)
    ii, jj = np.where(mask)
    if len(ii) < 10:
        return [0.0]
    angs = np.degrees(np.arctan2(diff[ii, jj, 1], diff[ii, jj, 0])) % 90.0
    hist, edges = np.histogram(angs, bins=90, range=(0.0, 90.0))
    # Circular smoothing by 3 bins
    smooth = np.roll(hist, -1) + 2.0 * hist + np.roll(hist, 1)
    top_bins = np.argsort(smooth)[::-1][:2]
    out: List[float] = []
    for b in top_bins:
        deg = float(0.5 * (edges[b] + edges[b + 1]))
        if all(min(abs(deg - prev), 90.0 - abs(deg - prev)) > 8.0 for prev in out):
            out.append(deg)
    return out or [0.0]


def _wrap_deg(deg: float) -> float:
    return ((float(deg) + 180.0) % 360.0) - 180.0


def auto_align_floorplan_18f(
    maps_dir: Path,
    map_name: str,
    *,
    initial_cal: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Automatically align SLAM 2D occupancy walls to the 18F architectural blueprint."""
    if np is None:
        raise RuntimeError("numpy is required for 18F auto-alignment")
    clean = sanitize_map_name(map_name)
    raw_bytes, w, h, res, origin = get_map_edit_grid(maps_dir, clean)
    grid = np.frombuffer(raw_bytes, dtype=np.uint8).reshape((h, w))
    rows, cols = np.where(grid <= 40)
    if len(rows) < 15:
        raise ValueError("当前地图占用墙体点过少，无法执行自动特征匹配")

    ox, oy = float(origin[0]), float(origin[1])
    wx = ox + (cols.astype(np.float32) + 0.5) * float(res)
    wy = oy + (float(h - 1) - rows.astype(np.float32) + 0.5) * float(res)
    pts_all = np.column_stack((wx, wy))
    stride = max(1, len(pts_all) // 700)
    pts_sub = pts_all[::stride]
    cx_w = float(pts_sub[:, 0].mean())
    cy_w = float(pts_sub[:, 1].mean())
    pts_c = pts_sub - np.array([cx_w, cy_w], dtype=np.float32)

    tmpl_pts = _build_18f_wall_samples(step_px=3.0)
    try:
        from scipy.spatial import cKDTree  # type: ignore

        tmpl_tree: Any = cKDTree(tmpl_pts)
    except Exception:
        tmpl_tree = None

    def _dist_to_tmpl(svg_xy: Any) -> Any:
        if tmpl_tree is not None:
            dists, _ = tmpl_tree.query(svg_xy, workers=1)
            return dists
        diff = svg_xy[:, None, :] - tmpl_pts[None, :, :]
        return np.sqrt((diff * diff).sum(axis=-1).min(axis=1))

    # Coarse 4px/cell FFT template covering [-60..880, -60..980]
    cell = 4.0
    pad_x, pad_y = 60.0, 60.0
    gw = int(round((820.0 + 2 * pad_x) / cell))
    gh = int(round((920.0 + 2 * pad_y) / cell))
    w_grid = np.zeros((gh, gw), dtype=np.float32)
    tx_idx = np.clip(np.round((tmpl_pts[:, 0] + pad_x) / cell).astype(np.int32), 0, gw - 1)
    ty_idx = np.clip(np.round((tmpl_pts[:, 1] + pad_y) / cell).astype(np.int32), 0, gh - 1)
    w_grid[ty_idx, tx_idx] = 1.0
    # Smooth distance field kernel for FFT correlation
    w_blur = np.zeros_like(w_grid)
    for dy_k in range(-3, 4):
        for dx_k in range(-3, 4):
            weight = math.exp(-0.5 * (dx_k * dx_k + dy_k * dy_k) / 2.2)
            shifted = np.roll(np.roll(w_grid, dy_k, axis=0), dx_k, axis=1)
            w_blur = np.maximum(w_blur, shifted * float(weight))
    fft_w = np.fft.rfft2(w_blur)

    mod90_peaks = _dominant_wall_angles_mod90(pts_c)
    cand_angles: List[float] = []
    for base in mod90_peaks:
        for k in range(4):
            ang = _wrap_deg(-base + 90.0 * k)
            if all(abs(_wrap_deg(ang - a)) > 4.0 for a in cand_angles):
                cand_angles.append(ang)
    for k in range(4):
        ang = _wrap_deg(90.0 * k)
        if all(abs(_wrap_deg(ang - a)) > 4.0 for a in cand_angles):
            cand_angles.append(ang)

    scales = [13.5, 15.0, 16.5, 18.0, 19.5, 21.0, 22.5]
    candidates: List[Tuple[float, float, float, float, float]] = []

    if isinstance(initial_cal, dict) and initial_cal.get("scale_x"):
        try:
            init_s = max(6.0, min(40.0, abs(float(initial_cal.get("scale_x") or 18.0))))
            init_r = float(initial_cal.get("rotation_deg") or 0.0)
            init_ox = float(initial_cal.get("origin_x") or cx_w)
            init_oy = float(initial_cal.get("origin_y") or cy_w)
            init_sox = float(initial_cal.get("svg_origin_x") or 410.0)
            init_soy = float(initial_cal.get("svg_origin_y") or 460.0)
            rad = math.radians(init_r)
            dx0, dy0 = cx_w - init_ox, cy_w - init_oy
            c_sx = init_sox + (math.cos(rad) * dx0 - math.sin(rad) * dy0) * init_s
            c_sy = init_soy - (math.sin(rad) * dx0 + math.cos(rad) * dy0) * init_s
            candidates.append((0.0, init_s, init_r, c_sx, c_sy))
        except Exception:
            pass

    for ang in cand_angles:
        rad = math.radians(ang)
        ca, sa = math.cos(rad), math.sin(rad)
        rx = ca * pts_c[:, 0] - sa * pts_c[:, 1]
        ry = sa * pts_c[:, 0] + ca * pts_c[:, 1]
        for sc in scales:
            ux = rx * sc
            uy = -ry * sc
            # Shift so min fits into [0, gw*cell) safely via modulo wrap check
            ix = np.mod(np.round(ux / cell).astype(np.int32), gw)
            iy = np.mod(np.round(uy / cell).astype(np.int32), gh)
            p_grid = np.zeros((gh, gw), dtype=np.float32)
            p_grid[iy, ix] = 1.0
            n_active = max(1.0, float(p_grid.sum()))
            corr = np.fft.irfft2(fft_w * np.conj(np.fft.rfft2(p_grid)), s=(gh, gw))
            # Check top 3 spatial peaks from FFT
            flat_top = np.argpartition(corr.ravel(), -3)[-3:]
            for flat_i in flat_top:
                py_i, px_i = divmod(int(flat_i), gw)
                cx_svg = px_i * cell - pad_x
                cy_svg = py_i * cell - pad_y
                # Also wrap cx_svg/cy_svg if points extend over right/bottom
                if cx_svg > 860.0:
                    cx_svg -= gw * cell
                if cy_svg > 960.0:
                    cy_svg -= gh * cell
                sx_cand = cx_svg + ux
                sy_cand = cy_svg + uy
                in_box = float(np.mean((sx_cand >= 24.0) & (sx_cand <= 796.0) & (sy_cand >= 16.0) & (sy_cand <= 904.0)))
                if in_box < 0.72:
                    continue
                score = float(corr[py_i, px_i]) / n_active
                # Mild prior favoring standard 18F scale (~18 px/m)
                score *= 1.0 - 0.008 * abs(sc - 18.0)
                candidates.append((score, sc, ang, cx_svg, cy_svg))

    def _eval_pose(sc: float, ang: float, cx_svg: float, cy_svg: float) -> Tuple[float, float, float]:
        rad = math.radians(ang)
        ca, sa = math.cos(rad), math.sin(rad)
        rx = ca * pts_c[:, 0] - sa * pts_c[:, 1]
        ry = sa * pts_c[:, 0] + ca * pts_c[:, 1]
        svg_xy = np.column_stack((cx_svg + rx * sc, cy_svg - ry * sc))
        dists = _dist_to_tmpl(svg_xy)
        in_box = (
            (svg_xy[:, 0] >= 24.0)
            & (svg_xy[:, 0] <= 796.0)
            & (svg_xy[:, 1] >= 16.0)
            & (svg_xy[:, 1] <= 904.0)
        )
        kernels = np.exp(-0.5 * (dists / 9.0) ** 2) * in_box.astype(np.float32)
        inliers = float(np.mean((dists <= 14.0) & in_box))
        obj = float(kernels.mean()) * (1.0 - 0.006 * abs(sc - 18.0))
        valid_dists = dists[dists <= 28.0]
        mean_err_m = float(valid_dists.mean() / sc) if len(valid_dists) > 0 else float(dists.mean() / sc)
        return obj, inliers, mean_err_m

    candidates.sort(key=lambda item: item[0], reverse=True)
    shortlist = candidates[:12] if candidates else [(0.0, 18.0, 0.0, 410.0, 460.0)]

    best_obj = -1.0
    best_params = (18.0, 0.0, 410.0, 460.0)
    best_inliers = 0.0
    best_err_m = 0.0

    for _, sc0, ang0, sx0, sy0 in shortlist:
        sc, ang, sx, sy = sc0, ang0, sx0, sy0
        obj, inl, err_m = _eval_pose(sc, ang, sx, sy)
        steps = [
            (0.6, 2.0, 12.0, 12.0),
            (0.25, 0.8, 5.0, 5.0),
            (0.10, 0.3, 2.0, 2.0),
        ]
        for d_sc, d_ang, d_x, d_y in steps:
            for _ in range(3):
                improved = False
                for delta in (-d_x, d_x):
                    o2, i2, e2 = _eval_pose(sc, ang, sx + delta, sy)
                    if o2 > obj:
                        sx += delta
                        obj, inl, err_m, improved = o2, i2, e2, True
                for delta in (-d_y, d_y):
                    o2, i2, e2 = _eval_pose(sc, ang, sx, sy + delta)
                    if o2 > obj:
                        sy += delta
                        obj, inl, err_m, improved = o2, i2, e2, True
                for delta in (-d_ang, d_ang):
                    o2, i2, e2 = _eval_pose(sc, ang + delta, sx, sy)
                    if o2 > obj:
                        ang = _wrap_deg(ang + delta)
                        obj, inl, err_m, improved = o2, i2, e2, True
                for delta in (-d_sc, d_sc):
                    if sc + delta < 8.0 or sc + delta > 34.0:
                        continue
                    o2, i2, e2 = _eval_pose(sc + delta, ang, sx, sy)
                    if o2 > obj:
                        sc += delta
                        obj, inl, err_m, improved = o2, i2, e2, True
                if not improved:
                    break
        if obj > best_obj:
            best_obj = obj
            best_params = (sc, ang, sx, sy)
            best_inliers = inl
            best_err_m = err_m

    sc_f, ang_f, sx_f, sy_f = best_params
    cal = {
        "calibrated": True,
        "origin_x": round(cx_w, 4),
        "origin_y": round(cy_w, 4),
        "scale_x": round(sc_f, 4),
        "scale_y": round(-sc_f, 4),
        "rotation_deg": round(_wrap_deg(ang_f), 3),
        "svg_origin_x": round(sx_f, 2),
        "svg_origin_y": round(sy_f, 2),
        "view_width": 820,
        "view_height": 920,
    }
    return {
        "success": True,
        "map_name": clean,
        "world_to_map": cal,
        "floor_plan_calibration": dict(cal),
        "inlier_ratio": round(best_inliers, 3),
        "mean_err_m": round(best_err_m, 3),
        "message": (
            f"18F 自动墙体配准完成：比例 {sc_f:.2f} px/m · 旋转 {cal['rotation_deg']:+.1f}° · "
            f"内点率 {best_inliers * 100:.0f}% · 平均误差 {best_err_m:.2f}m"
        ),
    }
