"""Export Web Console map + scene.yaml device footprints into Nav2 static map and keepout mask."""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import shutil
import struct
import sys
import tempfile
from typing import Any, Dict, List, Optional, Sequence, Tuple
import zlib


def _read_png_gray(png_path: Path) -> Tuple[int, int, bytearray]:
    """Minimal stdlib PNG reader supporting 8-bit grayscale/RGB/RGBA images."""
    raw = png_path.read_bytes()
    if raw[:8] != b"\x89PNG\r\n\x1a\n":
        raise ValueError(f"Not a PNG file: {png_path}")
    pos = 8
    width = height = color_type = bit_depth = 0
    idat = bytearray()
    while pos + 8 <= len(raw):
        length = struct.unpack_from(">I", raw, pos)[0]
        chunk_type = raw[pos + 4 : pos + 8]
        chunk_data = raw[pos + 8 : pos + 8 + length]
        pos += 12 + length
        if chunk_type == b"IHDR":
            width, height, bit_depth, color_type = struct.unpack_from(">IIBB", chunk_data, 0)
            if bit_depth != 8:
                raise ValueError(f"Unsupported PNG bit depth {bit_depth} in {png_path}")
        elif chunk_type == b"IDAT":
            idat.extend(chunk_data)
        elif chunk_type == b"IEND":
            break
    channels = {0: 1, 2: 3, 4: 2, 6: 4}.get(color_type)
    if channels is None:
        raise ValueError(f"Unsupported PNG color type {color_type} in {png_path}")

    decompressed = zlib.decompress(bytes(idat))
    stride = width * channels
    recon = bytearray(height * stride)
    src_idx = 0
    for r in range(height):
        filt = decompressed[src_idx]
        src_idx += 1
        row_out = r * stride
        for c in range(stride):
            x = decompressed[src_idx]
            src_idx += 1
            a = recon[row_out + c - channels] if c >= channels else 0
            b = recon[row_out - stride + c] if r > 0 else 0
            c_val = recon[row_out - stride + c - channels] if (r > 0 and c >= channels) else 0
            if filt == 0:
                val = x
            elif filt == 1:
                val = (x + a) & 0xFF
            elif filt == 2:
                val = (x + b) & 0xFF
            elif filt == 3:
                val = (x + ((a + b) >> 1)) & 0xFF
            elif filt == 4:
                p = a + b - c_val
                pa, pb, pc = abs(p - a), abs(p - b), abs(p - c_val)
                pr = a if pa <= pb and pa <= pc else (b if pb <= pc else c_val)
                val = (x + pr) & 0xFF
            else:
                raise ValueError(f"Unsupported PNG filter {filt}")
            recon[row_out + c] = val

    gray = bytearray(width * height)
    if channels == 1:
        gray[:] = recon
    else:
        for i in range(width * height):
            r_v = recon[i * channels]
            g_v = recon[i * channels + 1]
            b_v = recon[i * channels + 2]
            gray[i] = (r_v * 30 + g_v * 59 + b_v * 11) // 100
    return width, height, gray


def _read_pgm(pgm_path: Path) -> Tuple[int, int, bytearray]:
    raw = pgm_path.read_bytes()
    idx = 0

    def _next_token() -> bytes:
        nonlocal idx
        n = len(raw)
        while idx < n:
            if raw[idx : idx + 1] in b" \t\r\n":
                idx += 1
                continue
            if raw[idx : idx + 1] == b"#":
                while idx < n and raw[idx : idx + 1] != b"\n":
                    idx += 1
                continue
            break
        start = idx
        while idx < n and raw[idx : idx + 1] not in b" \t\r\n#":
            idx += 1
        return raw[start:idx]

    magic = _next_token()
    width = int(_next_token())
    height = int(_next_token())
    maxval = int(_next_token())
    if magic != b"P5" or maxval > 255:
        raise ValueError(f"Unsupported PGM format {magic!r} maxval={maxval} in {pgm_path}")
    while idx < len(raw) and raw[idx : idx + 1] in b" \t\r\n":
        idx += 1
        break
    pixels = bytearray(raw[idx : idx + width * height])
    if len(pixels) < width * height:
        raise ValueError(f"Truncated PGM pixel payload in {pgm_path}")
    return width, height, pixels


def _write_pgm(path: Path, width: int, height: int, pixels: bytearray) -> None:
    header = f"P5\n{width} {height}\n255\n".encode("ascii")
    path.write_bytes(header + bytes(pixels))


def _write_map_yaml(path: Path, image_name: str, resolution: float, origin: Sequence[float]) -> None:
    ox, oy = float(origin[0]), float(origin[1])
    oz = float(origin[2]) if len(origin) > 2 else 0.0
    content = (
        f"image: {image_name}\n"
        f"mode: trinary\n"
        f"resolution: {float(resolution):.6f}\n"
        f"origin: [{ox:.6f}, {oy:.6f}, {oz:.6f}]\n"
        "negate: 0\n"
        "occupied_thresh: 0.65\n"
        "free_thresh: 0.15\n"
    )
    path.write_text(content, encoding="utf-8")


def _point_in_polygon(x: float, y: float, poly: Sequence[Tuple[float, float]]) -> bool:
    inside = False
    n = len(poly)
    if n < 3:
        return False
    j = n - 1
    for i in range(n):
        xi, yi = poly[i]
        xj, yj = poly[j]
        if ((yi > y) != (yj > y)) and (x < (xj - xi) * (y - yi) / ((yj - yi) or 1e-12) + xi):
            inside = not inside
        j = i
    return inside


def _load_source_grid(map_dir: Path) -> Tuple[int, int, bytearray, float, List[float]]:
    map_yaml = map_dir / "map.yaml"
    map_pgm = map_dir / "map.pgm"
    meta_json = map_dir / "meta.json"
    map_png = map_dir / "map.png"

    resolution = 0.08
    origin = [0.0, 0.0, 0.0]

    if meta_json.is_file():
        meta = json.loads(meta_json.read_text(encoding="utf-8"))
        resolution = float(meta.get("resolution", resolution))
        orig = meta.get("origin") or origin
        origin = [float(orig[0]), float(orig[1]), float(orig[2]) if len(orig) > 2 else 0.0]
    elif map_yaml.is_file():
        import yaml

        ydata = yaml.safe_load(map_yaml.read_text(encoding="utf-8")) or {}
        resolution = float(ydata.get("resolution", resolution))
        orig = ydata.get("origin") or origin
        origin = [float(orig[0]), float(orig[1]), float(orig[2]) if len(orig) > 2 else 0.0]

    if map_pgm.is_file():
        w, h, gray = _read_pgm(map_pgm)
        return w, h, gray, resolution, origin
    if map_png.is_file():
        w, h, gray = _read_png_gray(map_png)
        trinary = bytearray(w * h)
        for i, val in enumerate(gray):
            if val < 90:
                trinary[i] = 0
            elif val > 210:
                trinary[i] = 254
            else:
                trinary[i] = 205
        return w, h, trinary, resolution, origin
    raise FileNotFoundError(f"Neither map.pgm nor map.png found in {map_dir}")


def _extract_device_polygons(scene_yaml: Optional[Path]) -> List[List[Tuple[float, float]]]:
    if scene_yaml is None or not scene_yaml.is_file():
        return []
    import yaml

    data = yaml.safe_load(scene_yaml.read_text(encoding="utf-8")) or {}
    polys: List[List[Tuple[float, float]]] = []
    for section_key in ("devices", "nodes"):
        nodes = data.get(section_key) or {}
        items = nodes.values() if isinstance(nodes, dict) else (nodes if isinstance(nodes, list) else [])
        for item in items:
            if not isinstance(item, dict):
                continue
            fp = item.get("footprint_polygon")
            if isinstance(fp, list) and len(fp) >= 3:
                pts: List[Tuple[float, float]] = []
                for p in fp:
                    if isinstance(p, (list, tuple)) and len(p) >= 2:
                        pts.append((float(p[0]), float(p[1])))
                if len(pts) >= 3:
                    polys.append(pts)
                    continue
            fb = item.get("footprint_bounds")
            if isinstance(fb, (list, tuple)) and len(fb) >= 4:
                x0, y0, x1, y1 = float(fb[0]), float(fb[1]), float(fb[2]), float(fb[3])
                if x1 > x0 and y1 > y0:
                    polys.append([(x0, y0), (x1, y0), (x1, y1), (x0, y1)])
                    continue
            bbox = item.get("bbox")
            if isinstance(bbox, dict) and {"xmin", "xmax", "ymin", "ymax"}.issubset(bbox.keys()):
                x0, x1 = float(bbox["xmin"]), float(bbox["xmax"])
                y0, y1 = float(bbox["ymin"]), float(bbox["ymax"])
                if x1 > x0 and y1 > y0:
                    polys.append([(x0, y0), (x1, y0), (x1, y1), (x0, y1)])
    return polys


def resolve_active_map_dir(project_root: Path) -> Tuple[Path, Path, Dict[str, Any]]:
    """Resolve active_scene.yaml -> scene.yaml -> active_map_name and validate map files & consistency."""
    import yaml

    project_root = Path(project_root)
    active_scene_cfg = project_root / "config" / "active_scene.yaml"
    scene_id = "floor_18f"
    if active_scene_cfg.is_file():
        ac = yaml.safe_load(active_scene_cfg.read_text(encoding="utf-8")) or {}
        cand = str(ac.get("active_scene_id") or "").strip()
        if cand:
            scene_id = cand
    scene_dir = project_root / "config" / "scenes" / scene_id
    scene_yaml = scene_dir / "scene.yaml"
    if not scene_yaml.is_file():
        raise FileNotFoundError(f"Active scene.yaml not found: {scene_yaml}")
    sdata = yaml.safe_load(scene_yaml.read_text(encoding="utf-8")) or {}
    active_map_name = str(sdata.get("active_map_name") or "").strip()
    if not active_map_name:
        raise ValueError(f"active_map_name is empty in {scene_yaml}")
    map_dir = scene_dir / "maps" / active_map_name
    if not map_dir.is_dir():
        raise FileNotFoundError(f"Active map directory missing: {map_dir}")
    has_img = (map_dir / "map.pgm").is_file() or (map_dir / "map.png").is_file()
    has_meta = (map_dir / "meta.json").is_file() or (map_dir / "map.yaml").is_file()
    if not has_img or not has_meta:
        raise FileNotFoundError(f"Active map incomplete in {map_dir} (image={has_img}, meta={has_meta})")
    meta: Dict[str, Any] = {"scene_id": scene_id, "active_map_name": active_map_name}
    if (map_dir / "meta.json").is_file():
        mjson = json.loads((map_dir / "meta.json").read_text(encoding="utf-8"))
        meta.update(mjson)
        map_rev = str(mjson.get("map_version") or "").strip()
        if map_rev:
            for dev_id, dev in (sdata.get("devices") or {}).items():
                if not isinstance(dev, dict):
                    continue
                d_map = str(dev.get("map_name") or "").strip()
                d_rev = str(dev.get("map_version") or "").strip()
                if d_map and d_map == active_map_name and d_rev and d_rev != map_rev:
                    meta.setdefault("version_mismatches", []).append(dev_id)
    return map_dir, scene_yaml, meta


def export_nav2_maps(
    map_dir: Path,
    scene_yaml: Optional[Path],
    out_dir: Path,
) -> Dict[str, Any]:
    """Atomically generate Nav2 map.pgm/map.yaml and keepout_mask.pgm/keepout_mask.yaml without altering source files."""
    map_dir = Path(map_dir)
    out_dir = Path(out_dir)
    out_dir.parent.mkdir(parents=True, exist_ok=True)
    staging_dir = Path(tempfile.mkdtemp(prefix=f".{out_dir.name}.staging.", dir=str(out_dir.parent)))
    try:
        width, height, map_pixels, resolution, origin = _load_source_grid(map_dir)
        polys = _extract_device_polygons(Path(scene_yaml) if scene_yaml else None)

        keepout = bytearray([254] * (width * height))
        ox, oy = float(origin[0]), float(origin[1])
        keepout_cells = 0
        for poly in polys:
            xs = [p[0] for p in poly]
            ys = [p[1] for p in poly]
            c0 = max(0, int((min(xs) - ox) / resolution) - 1)
            c1 = min(width - 1, int((max(xs) - ox) / resolution) + 1)
            # Image row 0 corresponds to top y = oy + height * resolution in ROS map_server.
            r_min_world = min(ys)
            r_max_world = max(ys)
            r0 = max(0, int(height - 1 - ((r_max_world - oy) / resolution)) - 1)
            r1 = min(height - 1, int(height - 1 - ((r_min_world - oy) / resolution)) + 1)
            for row in range(r0, r1 + 1):
                wy = oy + (height - 1 - row + 0.5) * resolution
                base = row * width
                for col in range(c0, c1 + 1):
                    wx = ox + (col + 0.5) * resolution
                    if _point_in_polygon(wx, wy, poly):
                        if keepout[base + col] != 0:
                            keepout[base + col] = 0
                            keepout_cells += 1

        _write_pgm(staging_dir / "map.pgm", width, height, map_pixels)
        _write_map_yaml(staging_dir / "map.yaml", "map.pgm", resolution, origin)
        _write_pgm(staging_dir / "keepout_mask.pgm", width, height, keepout)
        _write_map_yaml(staging_dir / "keepout_mask.yaml", "keepout_mask.pgm", resolution, origin)

        for fname in ("map.pgm", "map.yaml", "keepout_mask.pgm", "keepout_mask.yaml"):
            fpath = staging_dir / fname
            if not fpath.is_file() or fpath.stat().st_size == 0:
                raise IOError(f"Nav2 map export produced empty/missing artifact: {fname}")

        backup_dir: Optional[Path] = None
        if out_dir.exists():
            backup_dir = out_dir.parent / f".{out_dir.name}.old.{os.getpid()}"
            if backup_dir.exists():
                shutil.rmtree(backup_dir, ignore_errors=True)
            out_dir.rename(backup_dir)
        staging_dir.rename(out_dir)
        if backup_dir is not None and backup_dir.exists():
            shutil.rmtree(backup_dir, ignore_errors=True)
    except Exception:
        shutil.rmtree(staging_dir, ignore_errors=True)
        raise

    return {
        "width": width,
        "height": height,
        "resolution": resolution,
        "origin": origin,
        "keepout_polygons": len(polys),
        "keepout_cells": keepout_cells,
        "map_yaml": str(out_dir / "map.yaml"),
        "keepout_yaml": str(out_dir / "keepout_mask.yaml"),
    }


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Export X2 active map + scene keepout footprints for Nav2.")
    parser.add_argument("--map-dir", type=Path, default=None, help="Active Web Console map directory")
    parser.add_argument("--scene-yaml", type=Path, default=None, help="Optional scene.yaml with device footprints")
    parser.add_argument("--project-root", type=Path, default=None, help="Resolve active_scene.yaml -> scene.yaml -> active_map_name")
    parser.add_argument("--out-dir", type=Path, default=Path("/tmp/x2_nav2_map"), help="Output directory for Nav2 maps")
    args = parser.parse_args(argv)
    map_dir = args.map_dir
    scene_yaml = args.scene_yaml
    meta_info: Dict[str, Any] = {}
    if args.project_root is not None:
        map_dir, resolved_scene, meta_info = resolve_active_map_dir(args.project_root)
        if scene_yaml is None:
            scene_yaml = resolved_scene
    if map_dir is None:
        parser.error("either --map-dir or --project-root must be provided")
    summary = export_nav2_maps(map_dir, scene_yaml, args.out_dir)
    if meta_info:
        summary["scene_id"] = meta_info.get("scene_id", "")
        summary["active_map_name"] = meta_info.get("active_map_name", "")
        if meta_info.get("version_mismatches"):
            summary["version_mismatches"] = meta_info["version_mismatches"]
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
