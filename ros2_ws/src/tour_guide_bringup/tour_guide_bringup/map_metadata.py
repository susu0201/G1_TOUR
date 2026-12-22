"""Unified 2D/3D map metadata model, validation, and coordinate transforms."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
import hashlib
import json
import math
from pathlib import Path
import struct
from typing import Any, Dict, List, Mapping, Optional, Tuple


@dataclass
class MapMetadata:
    scene_id: str = ""
    map_name: str = ""
    map_revision: str = ""
    frame_id: str = "map"
    resolution: float = 0.08
    origin: List[float] = field(default_factory=lambda: [0.0, 0.0, 0.0])
    width: int = 0
    height: int = 0
    image_file: str = ""
    source_files: List[str] = field(default_factory=list)
    created_ts: float = 0.0
    calibration: Dict[str, Any] = field(default_factory=dict)
    has_cloud: bool = False
    has_grid: bool = False
    raw_extra: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        out = dict(self.raw_extra)
        out.update(
            {
                "scene_id": self.scene_id,
                "name": self.map_name,
                "map_name": self.map_name,
                "map_version": self.map_revision,
                "map_revision": self.map_revision,
                "frame_id": self.frame_id,
                "resolution": float(self.resolution),
                "origin": [float(v) for v in self.origin[:3]],
                "width": int(self.width),
                "height": int(self.height),
                "image_file": self.image_file,
                "source_files": list(self.source_files),
                "created_ts": float(self.created_ts),
                "calibration": dict(self.calibration),
                "has_cloud": bool(self.has_cloud),
                "has_grid": bool(self.has_grid),
            }
        )
        return out


def _probe_image_dims(map_dir: Path) -> Tuple[int, int, str]:
    pgm = map_dir / "map.pgm"
    if pgm.is_file():
        try:
            raw = pgm.read_bytes()
            if raw.startswith(b"P5"):
                i = 2
                tokens: List[bytes] = []
                n = len(raw)
                while len(tokens) < 3 and i < n:
                    while i < n and raw[i] in b" \t\r\n":
                        i += 1
                    if i < n and raw[i : i + 1] == b"#":
                        while i < n and raw[i] != 10:
                            i += 1
                        continue
                    j = i
                    while j < n and raw[j] not in b" \t\r\n#":
                        j += 1
                    if j > i:
                        tokens.append(raw[i:j])
                    i = j
                if len(tokens) >= 2:
                    return int(tokens[0]), int(tokens[1]), "map.pgm"
        except Exception:
            pass
    png = map_dir / "map.png"
    if png.is_file():
        try:
            head = png.read_bytes()[:32]
            if head[:8] == b"\x89PNG\r\n\x1a\n" and head[12:16] == b"IHDR":
                w, h = struct.unpack(">II", head[16:24])
                return int(w), int(h), "map.png"
        except Exception:
            pass
    return 0, 0, ""


def _parse_map_yaml(path: Path) -> Dict[str, Any]:
    if not path.is_file():
        return {}
    try:
        import yaml  # type: ignore

        data = yaml.safe_load(path.read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else {}
    except Exception:
        return {}


def _compute_revision(map_dir: Path, raw_meta: Mapping[str, Any], ydata: Mapping[str, Any]) -> str:
    explicit = str(raw_meta.get("map_revision") or raw_meta.get("map_version") or "").strip()
    if explicit:
        return explicit
    h = hashlib.sha256()
    any_bytes = False
    for fname in ("meta.json", "map.yaml"):
        fp = map_dir / fname
        if fp.is_file():
            try:
                h.update(fp.read_bytes())
                any_bytes = True
            except OSError:
                pass
    if any_bytes:
        return f"rev_{h.hexdigest()[:12]}"
    seed = f"{map_dir.name}:{ydata.get('resolution', '')}:{ydata.get('origin', '')}"
    return f"rev_{hashlib.sha256(seed.encode('utf-8')).hexdigest()[:12]}"


def load_map_metadata(
    map_dir: Path,
    *,
    scene_id: str = "",
    map_name: str = "",
) -> MapMetadata:
    """Read-only unified loader merging meta.json, map.yaml, and PNG/PGM headers."""
    map_dir = Path(map_dir)
    raw_meta: Dict[str, Any] = {}
    meta_file = map_dir / "meta.json"
    if meta_file.is_file():
        try:
            loaded = json.loads(meta_file.read_text(encoding="utf-8"))
            if isinstance(loaded, dict):
                raw_meta = loaded
        except Exception:
            raw_meta = {}

    ydata = _parse_map_yaml(map_dir / "map.yaml")
    w_hdr, h_hdr, img_hdr = _probe_image_dims(map_dir)
    width = int(raw_meta.get("width") or w_hdr or 0)
    height = int(raw_meta.get("height") or h_hdr or 0)

    try:
        res = float(raw_meta.get("resolution") or ydata.get("resolution") or 0.08)
    except (TypeError, ValueError):
        res = 0.08

    raw_origin = raw_meta.get("origin") or ydata.get("origin") or [0.0, 0.0, 0.0]
    if isinstance(raw_origin, (list, tuple)) and len(raw_origin) >= 2:
        try:
            origin = [
                float(raw_origin[0]),
                float(raw_origin[1]),
                float(raw_origin[2]) if len(raw_origin) > 2 else 0.0,
            ]
        except (TypeError, ValueError):
            origin = [0.0, 0.0, 0.0]
    else:
        origin = [0.0, 0.0, 0.0]

    has_grid = (map_dir / "map.pgm").is_file() or (map_dir / "map.png").is_file()
    has_cloud = (map_dir / "cloud.npy").is_file()
    src_files = [
        fn
        for fn in ("meta.json", "map.yaml", "map.pgm", "map.png", "cloud.npy", "keepout.pgm", "keepout.yaml")
        if (map_dir / fn).is_file()
    ]
    image_file = str(ydata.get("image") or raw_meta.get("image_file") or img_hdr or ("map.png" if (map_dir / "map.png").is_file() else ""))
    try:
        created_ts = float(raw_meta.get("created_ts") or (meta_file.stat().st_mtime if meta_file.is_file() else map_dir.stat().st_mtime))
    except OSError:
        created_ts = 0.0

    cal = raw_meta.get("calibration")
    return MapMetadata(
        scene_id=scene_id or str(raw_meta.get("scene_id") or ""),
        map_name=map_name or str(raw_meta.get("name") or raw_meta.get("map_name") or map_dir.name),
        map_revision=_compute_revision(map_dir, raw_meta, ydata),
        frame_id=str(raw_meta.get("frame_id") or "map"),
        resolution=res,
        origin=origin,
        width=width,
        height=height,
        image_file=image_file,
        source_files=src_files,
        created_ts=round(created_ts, 3),
        calibration=dict(cal) if isinstance(cal, dict) else {},
        has_cloud=has_cloud,
        has_grid=has_grid,
        raw_extra=dict(raw_meta),
    )


def validate_map_dir(map_dir: Path) -> Tuple[bool, str, Optional[MapMetadata]]:
    """Validate structural integrity and coordinate metadata of a map directory."""
    map_dir = Path(map_dir)
    if not map_dir.is_dir():
        return False, "map_dir_missing", None
    meta = load_map_metadata(map_dir)
    if not (meta.has_grid or meta.has_cloud):
        return False, "missing_grid_and_cloud", meta
    if not math.isfinite(meta.resolution) or meta.resolution <= 0.0:
        return False, f"invalid_resolution:{meta.resolution}", meta
    if len(meta.origin) < 2 or not all(math.isfinite(v) for v in meta.origin[:3]):
        return False, "invalid_origin", meta
    if meta.has_grid and (meta.width <= 0 or meta.height <= 0):
        return False, "invalid_grid_dimensions", meta
    return True, "ok", meta


def _extract_geom(meta: Any) -> Tuple[float, float, float, float, int]:
    if isinstance(meta, MapMetadata):
        res, orig, h = meta.resolution, meta.origin, meta.height
    elif isinstance(meta, Mapping):
        res = float(meta.get("resolution") or 0.08)
        orig = list(meta.get("origin") or [0.0, 0.0, 0.0])
        h = int(meta.get("height") or 0)
    else:
        raise TypeError("meta must be MapMetadata or Mapping")
    if res <= 0.0:
        raise ValueError(f"resolution must be positive, got {res}")
    if h <= 0:
        raise ValueError(f"height must be positive, got {h}")
    ox = float(orig[0]) if len(orig) > 0 else 0.0
    oy = float(orig[1]) if len(orig) > 1 else 0.0
    oyaw = float(orig[2]) if len(orig) > 2 else 0.0
    return res, ox, oy, oyaw, h


def world_to_pixel(wx: float, wy: float, meta: Any) -> Tuple[float, float]:
    """Convert ROS map world coordinates (m) to top-down PNG/PGM pixel (px, py)."""
    res, ox, oy, oyaw, height = _extract_geom(meta)
    dx = float(wx) - ox
    dy = float(wy) - oy
    if abs(oyaw) > 1e-7:
        c, s = math.cos(-oyaw), math.sin(-oyaw)
        dx, dy = c * dx - s * dy, s * dx + c * dy
    px = dx / res
    py = float(height - 1) - (dy / res)
    return (px, py)


def pixel_to_world(px: float, py: float, meta: Any) -> Tuple[float, float]:
    """Convert top-down PNG/PGM pixel (px, py) back to ROS map world coordinates (m)."""
    res, ox, oy, oyaw, height = _extract_geom(meta)
    lx = float(px) * res
    ly = (float(height - 1) - float(py)) * res
    if abs(oyaw) > 1e-7:
        c, s = math.cos(oyaw), math.sin(oyaw)
        lx, ly = c * lx - s * ly, s * lx + c * ly
    return (ox + lx, oy + ly)
