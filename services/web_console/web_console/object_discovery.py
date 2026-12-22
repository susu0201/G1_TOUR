"""Optional throttled open-vocabulary YOLOE object discovery during SLAM mapping for POI calibration."""

from __future__ import annotations

import base64
import io
import json
import math
import os
import re
import threading
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

try:
    import numpy as np  # type: ignore
except ImportError:  # pragma: no cover
    np = None  # type: ignore

try:
    import cv2  # type: ignore
except ImportError:  # pragma: no cover
    cv2 = None  # type: ignore

DEFAULT_OPEN_VOCAB_PROMPTS: Tuple[str, ...] = (
    "cabinet",
    "orange cabinet",
    "curtain",
    "green curtain",
    "display screen",
    "table",
    "desk",
    "chair",
    "robotic arm",
    "humanoid robot",
    "material cart",
    "whiteboard",
    "potted plant",
    "door",
    "glass door",
    "fire extinguisher",
    "3d printer",
    "shelf",
    "charging station",
    "computer",
)

def load_shared_object_lexicon() -> Dict[str, Any]:
    try:
        from scene_graph_3d._lexicon import load_object_lexicon

        data = load_object_lexicon()
        if isinstance(data, dict) and data:
            return data
    except Exception:
        pass
    env_root = os.environ.get("AGIBOT_PROJECT_ROOT", "").strip()
    candidates: List[Path] = []
    if env_root:
        candidates.append(Path(env_root) / "config" / "object_lexicon.json")
    for parent in Path(__file__).resolve().parents:
        candidates.append(parent / "config" / "object_lexicon.json")
    candidates.append(Path.cwd() / "config" / "object_lexicon.json")
    for path in candidates:
        if path.is_file():
            try:
                data = json.loads(path.read_text(encoding="utf-8"))
                if isinstance(data, dict):
                    return data
            except Exception:
                pass
    return {}


_SHARED_LEXICON = load_shared_object_lexicon()

_COLOR_PAIRS: Tuple[Tuple[str, str, Tuple[str, ...]], ...] = tuple(
    (str(row[0]), str(row[1]), tuple(str(a) for a in row[2]))
    for row in (_SHARED_LEXICON.get("color_pairs") or ())
    if isinstance(row, (list, tuple)) and len(row) >= 3
)

_CHROMATIC_COLORS = frozenset({"orange", "green", "red", "blue", "yellow", "purple", "pink", "brown"})

_CANONICAL_SYNONYM_GROUPS: Tuple[Tuple[str, Tuple[str, ...]], ...] = tuple(
    (str(row[0]), tuple(str(a) for a in row[1]))
    for row in (_SHARED_LEXICON.get("canonical_synonym_groups") or ())
    if isinstance(row, (list, tuple)) and len(row) >= 2
)

_LARGE_FIXTURE_CANONICALS = frozenset(
    {"cabinet", "curtain", "table", "whiteboard", "shelf", "display screen", "robotic arm", "humanoid robot", "door"}
)

_NON_COLOR_CN_WORDS: Tuple[str, ...] = tuple(
    str(w) for w in (_SHARED_LEXICON.get("non_color_compounds") or ())
)


def _extract_color_from_text(text: str) -> Tuple[str, str]:
    raw = str(text or "").strip()
    low = raw.lower()
    masked = raw
    for cmpd in _NON_COLOR_CN_WORDS:
        if cmpd in masked:
            masked = masked.replace(cmpd, " " * len(cmpd))
    masked_low = masked.lower()
    for c_en, c_cn, aliases in _COLOR_PAIRS:
        for al in sorted(aliases, key=len, reverse=True):
            if al.isascii():
                if re.search(rf"\b{re.escape(al)}\b", low):
                    return c_en, c_cn
            else:
                if al in masked_low:
                    if len(al) == 1:
                        idx = masked_low.find(al)
                        if idx < 0 or idx + 1 >= len(masked_low) or masked_low[idx + 1].isspace():
                            continue
                    return c_en, c_cn
    return "", ""


def canonicalize_discovery_label(raw_label: str, *, explicit_canonical: str = "") -> Tuple[str, str, str]:
    """Return (canonical_label, color_en, color_cn) for synonym merging and semantic matching."""
    color_en, color_cn = _extract_color_from_text(raw_label)
    cand = str(explicit_canonical or raw_label or "").strip().lower()
    stripped = cand
    if color_en:
        stripped = re.sub(rf"\b{re.escape(color_en)}\b", "", stripped).strip()
    if color_cn:
        stripped = stripped.replace(color_cn, "").replace(color_cn.rstrip("色"), "").strip()
    for check_txt in (stripped, cand, str(raw_label or "").strip().lower()):
        if not check_txt:
            continue
        for canon, syns in _CANONICAL_SYNONYM_GROUPS:
            if check_txt == canon or check_txt in syns:
                return canon, color_en, color_cn
        for canon, syns in _CANONICAL_SYNONYM_GROUPS:
            if any((len(s) >= 2 and s in check_txt) for s in syns):
                return canon, color_en, color_cn
    base = stripped or str(raw_label or "").strip().lower()
    return base, color_en, color_cn


def _bbox_iou(b1: List[float], b2: List[float]) -> float:
    if len(b1) < 4 or len(b2) < 4:
        return 0.0
    ix1 = max(float(b1[0]), float(b2[0]))
    iy1 = max(float(b1[1]), float(b2[1]))
    ix2 = min(float(b1[2]), float(b2[2]))
    iy2 = min(float(b1[3]), float(b2[3]))
    iw = max(0.0, ix2 - ix1)
    ih = max(0.0, iy2 - iy1)
    inter = iw * ih
    if inter <= 0.0:
        return 0.0
    a1 = max(1e-6, (float(b1[2]) - float(b1[0])) * (float(b1[3]) - float(b1[1])))
    a2 = max(1e-6, (float(b2[2]) - float(b2[0])) * (float(b2[3]) - float(b2[1])))
    return inter / max(1e-6, a1 + a2 - inter)


def _decode_rgb_array(jpeg_bytes: bytes) -> Any:
    if np is None or not jpeg_bytes or len(jpeg_bytes) < 12:
        return None
    if cv2 is not None:
        try:
            arr = np.frombuffer(jpeg_bytes, dtype=np.uint8)
            bgr = cv2.imdecode(arr, cv2.IMREAD_COLOR)
            if bgr is not None and bgr.size > 0:
                return bgr[:, :, ::-1]
        except Exception:
            pass
    try:
        from PIL import Image  # type: ignore

        with Image.open(io.BytesIO(jpeg_bytes)) as im:
            return np.asarray(im.convert("RGB"), dtype=np.uint8)
    except Exception:
        return None


def extract_bbox_dominant_color(jpeg_bytes: bytes, bbox_xyxy: List[float]) -> Tuple[str, str]:
    """Estimate dominant color (en, cn) inside the inner 50% crop of bbox_xyxy."""
    if np is None or not bbox_xyxy or len(bbox_xyxy) < 4:
        return "", ""
    rgb = _decode_rgb_array(jpeg_bytes)
    if rgb is None or rgb.ndim != 3:
        return "", ""
    h, w = int(rgb.shape[0]), int(rgb.shape[1])
    if h < 4 or w < 4:
        return "", ""
    x1, y1, x2, y2 = [float(v) for v in bbox_xyxy[:4]]
    bw = max(1.0, x2 - x1)
    bh = max(1.0, y2 - y1)
    cx1 = max(0, min(w - 1, int(round(x1 + 0.25 * bw))))
    cy1 = max(0, min(h - 1, int(round(y1 + 0.25 * bh))))
    cx2 = max(cx1 + 1, min(w, int(round(x2 - 0.25 * bw))))
    cy2 = max(cy1 + 1, min(h, int(round(y2 - 0.25 * bh))))
    crop = rgb[cy1:cy2, cx1:cx2]
    if crop.size == 0:
        return "", ""

    # Subsample to max 64x64 for speed, compute HSV in pure numpy
    step_y = max(1, crop.shape[0] // 48)
    step_x = max(1, crop.shape[1] // 48)
    sub = crop[::step_y, ::step_x].astype(np.float32) / 255.0
    r, g, b = sub[:, :, 0], sub[:, :, 1], sub[:, :, 2]
    cmax = np.maximum(np.maximum(r, g), b)
    cmin = np.minimum(np.minimum(r, g), b)
    delta = cmax - cmin
    sat = np.where(cmax > 1e-4, delta / np.maximum(cmax, 1e-4), 0.0)
    val = cmax

    hue = np.zeros_like(cmax)
    nonzero = delta > 1e-4
    r_dom = nonzero & (cmax == r)
    g_dom = nonzero & (cmax == g)
    b_dom = nonzero & (cmax == b)
    hue[r_dom] = (60.0 * (((g[r_dom] - b[r_dom]) / delta[r_dom]) % 6.0))
    hue[g_dom] = (60.0 * (((b[g_dom] - r[g_dom]) / delta[g_dom]) + 2.0))
    hue[b_dom] = (60.0 * (((r[b_dom] - g[b_dom]) / delta[b_dom]) + 4.0))

    # Prefer chromatic pixels when well represented (>= 18% of center crop)
    chrom_mask = (sat >= 0.28) & (val >= 0.16)
    chrom_ratio = float(np.mean(chrom_mask))
    if chrom_ratio >= 0.18:
        h_vals = hue[chrom_mask]
        v_med = float(np.median(val[chrom_mask]))
        # Histogram over 360 deg via circular median / dominant bucket
        bins = {
            ("orange", "橙色"): float(np.sum((h_vals >= 11.0) & (h_vals < 38.0))),
            ("yellow", "黄色"): float(np.sum((h_vals >= 38.0) & (h_vals < 68.0))),
            ("green", "绿色"): float(np.sum((h_vals >= 68.0) & (h_vals < 168.0))),
            ("blue", "蓝色"): float(np.sum((h_vals >= 168.0) & (h_vals < 258.0))),
            ("purple", "紫色"): float(np.sum((h_vals >= 258.0) & (h_vals < 312.0))),
            ("pink", "粉色"): float(np.sum((h_vals >= 312.0) & (h_vals < 342.0))),
            ("red", "红色"): float(np.sum((h_vals < 11.0) | (h_vals >= 342.0))),
        }
        best_pair = max(bins.items(), key=lambda kv: kv[1])[0]
        if best_pair[0] == "orange" and v_med < 0.34:
            return "brown", "棕色"
        return best_pair

    v_mean = float(np.mean(val))
    if v_mean >= 0.78:
        return "white", "白色"
    if v_mean <= 0.24:
        return "black", "黑色"
    return "gray", "灰色"


def _prepare_thumbnail_b64(jpeg_bytes: bytes, max_bytes: int = 220_000) -> str:
    """Keep high-res JPEG snapshot up to `max_bytes`, downscaling gracefully if larger."""
    if not jpeg_bytes:
        return ""
    if len(jpeg_bytes) <= max_bytes:
        return base64.b64encode(jpeg_bytes).decode("ascii")
    if cv2 is not None and np is not None:
        try:
            arr = np.frombuffer(jpeg_bytes, dtype=np.uint8)
            img = cv2.imdecode(arr, cv2.IMREAD_COLOR)
            if img is not None and img.size > 0:
                h, w = img.shape[:2]
                if w > 960:
                    nh = max(64, int(round(h * (960.0 / float(w)))))
                    img = cv2.resize(img, (960, nh), interpolation=cv2.INTER_AREA)
                for q in (82, 70, 58):
                    ok, enc = cv2.imencode(".jpg", img, [int(cv2.IMWRITE_JPEG_QUALITY), q])
                    if ok and len(enc) <= max_bytes:
                        return base64.b64encode(enc.tobytes()).decode("ascii")
        except Exception:
            pass
    try:
        from PIL import Image  # type: ignore

        with Image.open(io.BytesIO(jpeg_bytes)) as im:
            im = im.convert("RGB")
            w, h = im.size
            if w > 960:
                im = im.resize((960, max(64, int(round(h * (960.0 / float(w)))))))
            for q in (82, 70, 58):
                buf = io.BytesIO()
                im.save(buf, format="JPEG", quality=q)
                raw = buf.getvalue()
                if len(raw) <= max_bytes:
                    return base64.b64encode(raw).decode("ascii")
    except Exception:
        pass
    return base64.b64encode(jpeg_bytes).decode("ascii")


def _wrap_angle_rad(ang: float) -> float:
    return math.atan2(math.sin(ang), math.cos(ang))


def _estimate_lidar_ray_distance(
    lidar_points_base: Any,
    bearing_rad: float,
    *,
    half_cone_rad: float = math.radians(8.0),
    min_range_m: float = 0.35,
    max_range_m: float = 5.5,
    min_z_m: float = 0.15,
    max_z_m: float = 1.65,
) -> Optional[float]:
    """Return robust 25th-percentile horizontal lidar range along camera bearing in robot base frame."""
    if lidar_points_base is None:
        return None
    if np is not None:
        try:
            pts = np.asarray(lidar_points_base, dtype=np.float32)
        except Exception:
            pts = None
        if pts is not None and pts.ndim == 2 and pts.shape[1] >= 3 and len(pts) > 0:
            x = pts[:, 0]
            y = pts[:, 1]
            z = pts[:, 2]
            r = np.hypot(x, y)
            ang = np.arctan2(y, x)
            diff = np.arctan2(np.sin(ang - bearing_rad), np.cos(ang - bearing_rad))
            mask = (
                (r >= min_range_m)
                & (r <= max_range_m)
                & (z >= min_z_m)
                & (z <= max_z_m)
                & (np.abs(diff) <= half_cone_rad)
            )
            hits = r[mask]
            if len(hits) >= 3:
                return float(np.percentile(hits, 25))
            return None
    # Pure-Python fallback
    ranges: List[float] = []
    for pt in lidar_points_base or ():
        if len(pt) < 3:
            continue
        px, py, pz = float(pt[0]), float(pt[1]), float(pt[2])
        if not (min_z_m <= pz <= max_z_m):
            continue
        r = math.hypot(px, py)
        if not (min_range_m <= r <= max_range_m):
            continue
        if abs(_wrap_angle_rad(math.atan2(py, px) - bearing_rad)) <= half_cone_rad:
            ranges.append(r)
    if len(ranges) < 3:
        return None
    ranges.sort()
    idx = max(0, min(len(ranges) - 1, int(0.25 * (len(ranges) - 1))))
    return float(ranges[idx])


def _raycast_wall_limit(
    nav_grid: Any,
    rx: float,
    ry: float,
    world_ang: float,
    max_dist_m: float,
) -> Optional[float]:
    """March ray from robot pose and return distance to first wall/map boundary, or None."""
    if nav_grid is None:
        return None
    has_data_fn = getattr(nav_grid, "has_data", None)
    if callable(has_data_fn) and not has_data_fn():
        return None
    occ = getattr(nav_grid, "raw_occ", None)
    if callable(occ):
        occ = occ()
    if occ is None:
        return None
    cos_a = math.cos(world_ang)
    sin_a = math.sin(world_ang)
    d = 0.40
    while d <= max_dist_m + 1e-6:
        wx = rx + d * cos_a
        wy = ry + d * sin_a
        gx, gy = nav_grid.world_to_grid(wx, wy)
        if not nav_grid.in_bounds(gx, gy):
            return float(d)
        if bool(occ[gy, gx]):
            return float(d)
        d += 0.10
    return None


def _point_in_valid_map(nav_grid: Any, wx: float, wy: float) -> bool:
    """Return True if (wx, wy) lies inside bounds and within/adjacent to observed map cells."""
    if nav_grid is None:
        return True
    has_data_fn = getattr(nav_grid, "has_data", None)
    if callable(has_data_fn) and not has_data_fn():
        return True
    gx, gy = nav_grid.world_to_grid(float(wx), float(wy))
    if not nav_grid.in_bounds(gx, gy):
        return False
    to_grid_fn = getattr(nav_grid, "to_occupancy_grid_int8_2d", None)
    if not callable(to_grid_fn):
        return True
    grid2d = to_grid_fn()
    if grid2d is None or np is None:
        return True
    y0 = max(0, gy - 1)
    y1 = min(int(grid2d.shape[0]), gy + 2)
    x0 = max(0, gx - 1)
    x1 = min(int(grid2d.shape[1]), gx + 2)
    return bool(np.any(grid2d[y0:y1, x0:x1] >= 0))


class MappingObjectDiscoveryManager:
    """Projects 2D open-vocabulary detections + robot SLAM pose into deduplicated world-frame object clusters."""

    def __init__(self, detector_url: str = "") -> None:
        self._lock = threading.Lock()
        self.enabled: bool = False
        self.prompts: List[str] = list(DEFAULT_OPEN_VOCAB_PROMPTS)
        self.interval_s: float = 2.0
        self.conf_thresh: float = 0.36
        self.merge_radius_m: float = 1.65
        self.detector_url: str = self._resolve_detector_url(detector_url)
        self._objects: List[Dict[str, Any]] = []
        self._seq: int = 0
        self._scan_count: int = 0
        self._last_scan_wall: float = 0.0
        self._last_error: str = ""
        self._ingest_listeners: List[Any] = []

    def add_ingest_listener(self, callback: Any) -> None:
        """Register a callback invoked with newly updated detection dicts after ingest."""
        if not callable(callback):
            return
        with self._lock:
            if callback not in self._ingest_listeners:
                self._ingest_listeners.append(callback)

    @staticmethod
    def _resolve_detector_url(explicit: str = "") -> str:
        raw = str(explicit or os.environ.get("VISION_DETECTOR_URL", "")).strip().rstrip("/")
        if raw:
            return raw
        brain = str(os.environ.get("BRAIN_SERVER_URL", "http://127.0.0.1:8100")).strip()
        try:
            from urllib.parse import urlparse

            parsed = urlparse(brain)
            host = parsed.hostname or "127.0.0.1"
            scheme = parsed.scheme or "http"
            return f"{scheme}://{host}:8120"
        except Exception:
            return "http://127.0.0.1:8120"

    @staticmethod
    def parse_prompts(raw: Any) -> List[str]:
        if raw is None:
            return []
        if isinstance(raw, str):
            parts = re.split(r"[,，;；/\n]+", raw)
        elif isinstance(raw, (list, tuple)):
            parts = [str(x or "") for x in raw]
        else:
            return []
        out: List[str] = []
        seen = set()
        for item in parts:
            clean = item.strip()
            if not clean or clean.lower() in seen:
                continue
            seen.add(clean.lower())
            out.append(clean[:48])
        return out[:32]

    def configure(
        self,
        *,
        enabled: Optional[bool] = None,
        prompts: Any = None,
        interval_s: Optional[float] = None,
        conf_thresh: Optional[float] = None,
        detector_url: str = "",
    ) -> Dict[str, Any]:
        with self._lock:
            if enabled is not None:
                self.enabled = bool(enabled)
            if prompts is not None:
                parsed = self.parse_prompts(prompts)
                if parsed:
                    self.prompts = parsed
            if interval_s is not None:
                self.interval_s = max(0.8, min(10.0, float(interval_s)))
            if conf_thresh is not None:
                self.conf_thresh = max(0.10, min(0.90, float(conf_thresh)))
            if detector_url.strip():
                self.detector_url = detector_url.strip().rstrip("/")
            return self._status_locked()

    def clear(self) -> int:
        with self._lock:
            n = len(self._objects)
            self._objects.clear()
            self._last_error = ""
            return n

    def delete(self, obj_id: str) -> bool:
        clean = str(obj_id or "").strip()
        with self._lock:
            before = len(self._objects)
            self._objects = [o for o in self._objects if o.get("id") != clean]
            return len(self._objects) < before

    def get_object(self, obj_id: str) -> Optional[Dict[str, Any]]:
        clean = str(obj_id or "").strip()
        with self._lock:
            for o in self._objects:
                if o.get("id") == clean:
                    return dict(o)
        return None

    def get_thumbnail_jpeg(self, obj_id: str) -> Optional[bytes]:
        clean = str(obj_id or "").strip()
        b64 = ""
        with self._lock:
            for o in self._objects:
                if o.get("id") == clean:
                    b64 = str(o.get("thumbnail_b64") or "")
                    break
        if not b64:
            return None
        try:
            return base64.b64decode(b64)
        except Exception:
            return None

    def mark_promoted(self, obj_id: str, poi_id: str, room_id: str = "") -> Optional[Dict[str, Any]]:
        clean = str(obj_id or "").strip()
        with self._lock:
            for o in self._objects:
                if o.get("id") == clean:
                    o["promoted_poi_id"] = str(poi_id)
                    if room_id:
                        o["promoted_room_id"] = str(room_id)
                    return dict(o)
        return None

    def _effective_merge_radius(self, canon_label: str) -> float:
        base = float(self.merge_radius_m)
        if canon_label in _LARGE_FIXTURE_CANONICALS:
            return max(base, 1.85)
        return min(base, 1.35) if base >= 1.5 else base

    @staticmethod
    def _colors_compatible(c1: str, c2: str, dist_m: float) -> bool:
        if not c1 or not c2 or c1 == c2:
            return True
        if c1 in _CHROMATIC_COLORS and c2 in _CHROMATIC_COLORS:
            return dist_m < 0.70
        return True

    def _deduplicate_locked(self) -> None:
        merged: List[Dict[str, Any]] = []
        ordered = sorted(
            self._objects,
            key=lambda x: (int(x.get("seen_count", 1)), float(x.get("confidence", 0.0))),
            reverse=True,
        )
        for o in ordered:
            raw_lbl = str(o.get("label") or o.get("raw_label") or "").strip()
            canon = str(o.get("canonical_label") or "").strip().lower()
            c_en, c_cn = str(o.get("color") or "").strip().lower(), str(o.get("color_cn") or "").strip()
            if not canon or not c_en:
                c_canon, txt_c_en, txt_c_cn = canonicalize_discovery_label(raw_lbl, explicit_canonical=canon)
                canon = canon or c_canon
                c_en = c_en or txt_c_en
                c_cn = c_cn or txt_c_cn
                o["canonical_label"] = canon
                if c_en and not o.get("color"):
                    o["color"] = c_en
                    o["color_cn"] = c_cn
            wx = float(o.get("world_x", 0.0))
            wy = float(o.get("world_y", 0.0))
            max_r = self._effective_merge_radius(canon)
            hit = None
            best_d = max_r
            for ex in merged:
                ex_canon = str(ex.get("canonical_label") or str(ex.get("label", "")).lower())
                if ex_canon != canon:
                    continue
                d = math.hypot(float(ex["world_x"]) - wx, float(ex["world_y"]) - wy)
                if d <= best_d and self._colors_compatible(c_en, str(ex.get("color") or ""), d):
                    best_d = d
                    hit = ex
            if hit is not None:
                w1 = max(1, int(hit.get("seen_count", 1)))
                w2 = max(1, int(o.get("seen_count", 1)))
                tot = w1 + w2
                hit["world_x"] = round((float(hit["world_x"]) * w1 + wx * w2) / float(tot), 3)
                hit["world_y"] = round((float(hit["world_y"]) * w1 + wy * w2) / float(tot), 3)
                hit["seen_count"] = tot
                if float(o.get("confidence", 0.0)) > float(hit.get("confidence", 0.0)):
                    hit["confidence"] = round(float(o["confidence"]), 3)
                    if o.get("thumbnail_b64"):
                        hit["thumbnail_b64"] = o["thumbnail_b64"]
                    if o.get("bbox_xyxy"):
                        hit["bbox_xyxy"] = o["bbox_xyxy"]
                    if o.get("image_width"):
                        hit["image_width"] = o["image_width"]
                    if o.get("image_height"):
                        hit["image_height"] = o["image_height"]
                if not hit.get("color") and c_en:
                    hit["color"] = c_en
                    hit["color_cn"] = c_cn
            else:
                merged.append(dict(o))
        self._objects = merged

    def deduplicate_clusters(self) -> int:
        with self._lock:
            self._deduplicate_locked()
            return len(self._objects)

    def ingest_detections(
        self,
        detections: List[Dict[str, Any]],
        *,
        robot_pose: Tuple[float, float, float],
        image_size: Tuple[int, int] = (640, 480),
        camera_id: str = "rgb_front",
        thumbnail_b64: str = "",
        raw_jpeg_bytes: bytes = b"",
        default_range_m: float = 2.0,
        head_yaw_rad: float = 0.0,
        lidar_points_base: Any = None,
        nav_grid: Any = None,
        localized: Optional[bool] = None,
    ) -> List[Dict[str, Any]]:
        if localized is False:
            return []
        rx, ry, ryaw = float(robot_pose[0]), float(robot_pose[1]), float(robot_pose[2])
        img_w = max(64, int(image_size[0] or 640))
        img_h = max(64, int(image_size[1] or 480))
        fov_h_rad = math.radians(82.0)
        now_wall = time.time()
        updated: List[Dict[str, Any]] = []

        # Same-frame NMS: filter below threshold and keep non-overlapping boxes per canonical label
        prepared: List[Dict[str, Any]] = []
        for det in detections or []:
            if not isinstance(det, dict):
                continue
            raw_conf = det.get("confidence")
            if raw_conf is None:
                raw_conf = det.get("conf")
            if raw_conf is None:
                raw_conf = det.get("score")
            conf = float(raw_conf or 0.0)
            if conf < self.conf_thresh:
                continue
            label = str(det.get("canonical_label") or det.get("label") or det.get("class_name") or "").strip()
            if not label:
                continue
            canon_lbl, txt_c_en, txt_c_cn = canonicalize_discovery_label(
                str(det.get("label") or label),
                explicit_canonical=str(det.get("canonical_label") or ""),
            )
            raw_bbox = det.get("bbox_xyxy") or det.get("bbox") or []
            bbox_norm: List[float] = []
            if isinstance(raw_bbox, (list, tuple)) and len(raw_bbox) >= 4:
                bbox_norm = [round(float(v), 1) for v in raw_bbox[:4]]
            prepared.append(
                {
                    "det": det,
                    "conf": conf,
                    "label": label,
                    "canonical_label": canon_lbl,
                    "txt_c_en": txt_c_en,
                    "txt_c_cn": txt_c_cn,
                    "bbox_xyxy": bbox_norm,
                }
            )
        prepared.sort(key=lambda item: item["conf"], reverse=True)
        nms_kept: List[Dict[str, Any]] = []
        for item in prepared:
            if item["bbox_xyxy"] and any(
                k["canonical_label"] == item["canonical_label"]
                and k["bbox_xyxy"]
                and _bbox_iou(k["bbox_xyxy"], item["bbox_xyxy"]) > 0.45
                for k in nms_kept
            ):
                continue
            nms_kept.append(item)

        with self._lock:
            self._scan_count += 1
            self._last_scan_wall = now_wall
            for item_d in nms_kept:
                det = item_d["det"]
                conf = item_d["conf"]
                label = item_d["label"]
                canon_lbl = item_d["canonical_label"]
                bbox_xyxy = item_d["bbox_xyxy"]

                color_en = str(det.get("color") or item_d["txt_c_en"] or "").strip().lower()
                color_cn = str(det.get("color_cn") or item_d["txt_c_cn"] or "").strip()
                if (not color_en or color_en not in _CHROMATIC_COLORS) and raw_jpeg_bytes and bbox_xyxy:
                    vis_en, vis_cn = extract_bbox_dominant_color(raw_jpeg_bytes, bbox_xyxy)
                    if vis_en and (not color_en or vis_en in _CHROMATIC_COLORS):
                        color_en, color_cn = vis_en, vis_cn

                if det.get("world_x") is not None and det.get("world_y") is not None:
                    wx = float(det["world_x"])
                    wy = float(det["world_y"])
                    dist_m = float(det.get("distance_m") or math.hypot(wx - rx, wy - ry))
                    geom_src = str(det.get("geometry_source") or "depth_3d")
                else:
                    if bbox_xyxy:
                        x1, y1, x2, y2 = bbox_xyxy
                        u_norm = ((0.5 * (x1 + x2)) / float(img_w)) - 0.5
                        bh_frac = max(0.08, min(0.95, abs(y2 - y1) / float(img_h)))
                    else:
                        u_norm = 0.0
                        bh_frac = 0.35
                    bearing_rad = -u_norm * fov_h_rad
                    if camera_id == "rgb_rear":
                        bearing_rad += math.pi
                    else:
                        bearing_rad += float(head_yaw_rad or 0.0)

                    if det.get("distance_m") is not None:
                        dist_m = max(0.35, min(5.5, float(det["distance_m"])))
                        geom_src = "rgbd_depth"
                    else:
                        lidar_d = _estimate_lidar_ray_distance(lidar_points_base, bearing_rad)
                        if lidar_d is not None:
                            dist_m = lidar_d
                            geom_src = "lidar_ray"
                        else:
                            if nav_grid is not None and conf < max(self.conf_thresh, 0.42):
                                continue
                            raw_mono = 0.95 / bh_frac if bbox_xyxy else float(default_range_m)
                            dist_m = max(0.65, min(3.2, raw_mono))
                            geom_src = "monocular_est"

                    world_ang = ryaw + bearing_rad
                    if nav_grid is not None and callable(getattr(nav_grid, "has_data", None)) and nav_grid.has_data():
                        wall_d = _raycast_wall_limit(nav_grid, rx, ry, world_ang, dist_m)
                        if wall_d is not None and wall_d < dist_m - 0.15:
                            if geom_src == "monocular_est" and wall_d < 0.45:
                                continue
                            dist_m = max(0.35, wall_d - 0.10)
                    wx = rx + dist_m * math.cos(world_ang)
                    wy = ry + dist_m * math.sin(world_ang)

                if not _point_in_valid_map(nav_grid, wx, wy):
                    continue

                matched = None
                best_d = self._effective_merge_radius(canon_lbl)
                for existing in self._objects:
                    ex_canon = str(existing.get("canonical_label") or "").strip().lower()
                    if not ex_canon:
                        ex_canon, _, _ = canonicalize_discovery_label(str(existing.get("label") or ""))
                        existing["canonical_label"] = ex_canon
                    if ex_canon != canon_lbl and str(existing.get("label", "")).lower() != label.lower():
                        continue
                    d = math.hypot(float(existing["world_x"]) - wx, float(existing["world_y"]) - wy)
                    if d <= best_d and self._colors_compatible(color_en, str(existing.get("color") or ""), d):
                        best_d = d
                        matched = existing

                if matched is not None:
                    cnt = int(matched.get("seen_count", 1)) + 1
                    prev_geom = str(matched.get("geometry_source") or "estimate")
                    metric_new = geom_src in ("lidar_ray", "rgbd_depth", "depth_3d")
                    metric_prev = prev_geom in ("lidar_ray", "rgbd_depth", "depth_3d")
                    if metric_new and not metric_prev:
                        alpha = 0.72
                    elif metric_prev and not metric_new:
                        alpha = 0.12
                    else:
                        alpha = 1.0 / min(6.0, float(cnt))
                    prev_conf = float(matched.get("confidence", 0.0))
                    matched["world_x"] = round(float(matched["world_x"]) * (1.0 - alpha) + wx * alpha, 3)
                    matched["world_y"] = round(float(matched["world_y"]) * (1.0 - alpha) + wy * alpha, 3)
                    matched["yaw"] = round(ryaw, 3)
                    matched["confidence"] = round(max(prev_conf, conf), 3)
                    matched["seen_count"] = cnt
                    matched["distance_m"] = round(dist_m, 2)
                    if metric_new or not metric_prev:
                        matched["geometry_source"] = geom_src
                    matched["last_seen_at"] = round(now_wall, 1)
                    if color_en and (not matched.get("color") or (color_en in _CHROMATIC_COLORS and str(matched.get("color")) not in _CHROMATIC_COLORS)):
                        matched["color"] = color_en
                        matched["color_cn"] = color_cn
                    if conf >= prev_conf:
                        if thumbnail_b64:
                            matched["thumbnail_b64"] = thumbnail_b64
                        if bbox_xyxy:
                            matched["bbox_xyxy"] = bbox_xyxy
                            matched["image_width"] = img_w
                            matched["image_height"] = img_h
                    updated.append(dict(matched))
                else:
                    if len(self._objects) >= 200:
                        continue
                    self._seq += 1
                    item: Dict[str, Any] = {
                        "id": f"ov_{self._seq:04d}",
                        "label": label,
                        "canonical_label": canon_lbl,
                        "raw_label": str(det.get("label") or label),
                        "color": color_en,
                        "color_cn": color_cn,
                        "world_x": round(wx, 3),
                        "geometry_source": geom_src,
                        "navigable": False,
                        "world_y": round(wy, 3),
                        "world_z": round(float(det.get("world_z", 0.85) or 0.85), 3),
                        "yaw": round(ryaw, 3),
                        "confidence": round(conf, 3),
                        "seen_count": 1,
                        "distance_m": round(dist_m, 2),
                        "camera_id": camera_id,
                        "image_width": img_w,
                        "image_height": img_h,
                        "first_seen_at": round(now_wall, 1),
                        "last_seen_at": round(now_wall, 1),
                        "thumbnail_b64": thumbnail_b64,
                        "promoted_poi_id": "",
                        "promoted_room_id": "",
                    }
                    if bbox_xyxy:
                        item["bbox_xyxy"] = bbox_xyxy
                    self._objects.append(item)
                    updated.append(dict(item))
            self._last_error = ""
            listeners = list(self._ingest_listeners)
        if updated and listeners:
            for cb in listeners:
                try:
                    cb(updated, robot_pose=robot_pose, camera_id=camera_id)
                except Exception:
                    pass
        return updated

    def match_semantic_target(self, query: str) -> Optional[Dict[str, Any]]:
        """Match a natural-language Chinese/English object phrase (optionally with color) against discovered objects."""
        q_raw = str(query or "").strip()
        if not q_raw:
            return None
        q_canon, q_color_en, q_color_cn = canonicalize_discovery_label(q_raw)
        q_low = q_raw.lower()
        q_tokens = {q_low, q_canon}
        for canon, syns in _CANONICAL_SYNONYM_GROUPS:
            if any(s in q_low for s in syns) or canon in q_low:
                q_tokens.add(canon)

        with self._lock:
            cands = list(self._objects)
        if not cands:
            return None

        best_score = -1e9
        best_obj: Optional[Dict[str, Any]] = None
        for obj in cands:
            o_label = str(obj.get("label") or "").strip().lower()
            o_canon = str(obj.get("canonical_label") or "").strip().lower()
            if not o_canon:
                o_canon, _, _ = canonicalize_discovery_label(o_label)
            noun_score = 0.0
            if o_canon and (o_canon in q_tokens or o_canon in q_low or q_canon == o_canon):
                noun_score = 3.0
            elif o_label and (o_label in q_low or q_low in o_label):
                noun_score = 2.5
            else:
                for canon, syns in _CANONICAL_SYNONYM_GROUPS:
                    if canon == o_canon and any(s in q_low for s in syns):
                        noun_score = 2.8
                        break
            if noun_score <= 0.0:
                continue

            o_color = str(obj.get("color") or "").strip().lower()
            o_color_cn = str(obj.get("color_cn") or "").strip()
            color_score = 0.0
            if q_color_en:
                if o_color == q_color_en or q_color_en in o_label or (q_color_cn and (q_color_cn in o_color_cn or q_color_cn in o_label)):
                    color_score = 3.5
                elif o_color in _CHROMATIC_COLORS and q_color_en in _CHROMATIC_COLORS and o_color != q_color_en:
                    color_score = -4.0
                else:
                    # Query asked for an explicit color (e.g. orange cabinet) and this cluster has no matching color
                    color_score = -2.0

            tot = noun_score + color_score + min(1.0, float(obj.get("seen_count", 1)) * 0.15) + float(obj.get("confidence", 0.0)) * 0.5
            if tot > best_score:
                best_score = tot
                best_obj = dict(obj)

        if best_obj is None:
            return None
        # When query required a specific chromatic color, reject mismatched chromatic clusters so Path 2 RGB-D can run
        if q_color_en and q_color_en in _CHROMATIC_COLORS:
            b_color = str(best_obj.get("color") or "").strip().lower()
            b_lbl = str(best_obj.get("label") or "").strip().lower()
            if b_color != q_color_en and q_color_en not in b_lbl and (not q_color_cn or q_color_cn not in str(best_obj.get("color_cn") or "")):
                return None
        return best_obj

    def prune_out_of_bounds(self, nav_grid: Any) -> int:
        """Remove discovered nodes projected outside the valid known floorplan."""
        if nav_grid is None:
            return 0
        has_data_fn = getattr(nav_grid, "has_data", None)
        if callable(has_data_fn) and not has_data_fn():
            return 0
        with self._lock:
            before = len(self._objects)
            self._objects = [
                o
                for o in self._objects
                if o.get("promoted_poi_id")
                or _point_in_valid_map(nav_grid, float(o.get("world_x", 0.0)), float(o.get("world_y", 0.0)))
            ]
            return before - len(self._objects)

    def run_detection_on_frame(
        self,
        jpeg_bytes: bytes,
        *,
        robot_pose: Tuple[float, float, float],
        camera_id: str = "rgb_front",
        timeout_s: float = 2.5,
        head_yaw_rad: float = 0.0,
        lidar_points_base: Any = None,
        nav_grid: Any = None,
        localized: Optional[bool] = None,
    ) -> Dict[str, Any]:
        if localized is False:
            return {"ok": True, "detected": 0, "skipped": "unlocalized", "objects": self.list_objects(include_thumbnails=False)}
        if not jpeg_bytes:
            return {"ok": False, "detected": 0, "error": "empty_frame"}
        with self._lock:
            prompts = list(self.prompts)
            conf = self.conf_thresh
            url = self.detector_url
        b64 = base64.b64encode(jpeg_bytes).decode("ascii")
        thumb_b64 = _prepare_thumbnail_b64(jpeg_bytes, max_bytes=220_000)
        payload = {
            "image_b64": b64,
            "query": ", ".join(prompts),
            "conf_thresh": conf,
            "max_detections": 10,
            "return_polygon": False,
        }
        try:
            from .http_client import http_post_json

            post_fn = getattr(self, "_http_post_json", None) or http_post_json
            data = post_fn(f"{url}/v1/detect", payload=payload, timeout_s=timeout_s)
            dets = data.get("detections") if isinstance(data, dict) else []
            iw = int((data or {}).get("image_width") or 640)
            ih = int((data or {}).get("image_height") or 480)
            merged = self.ingest_detections(
                dets if isinstance(dets, list) else [],
                robot_pose=robot_pose,
                image_size=(iw, ih),
                camera_id=camera_id,
                thumbnail_b64=thumb_b64,
                raw_jpeg_bytes=jpeg_bytes,
                head_yaw_rad=head_yaw_rad,
                lidar_points_base=lidar_points_base,
                nav_grid=nav_grid,
                localized=localized,
            )
            return {"ok": True, "detected": len(merged), "objects": self.list_objects(include_thumbnails=False)}
        except Exception as exc:
            with self._lock:
                self._last_error = f"YOLOE检测不可达 ({url}): {exc}"
            return {"ok": False, "detected": 0, "error": str(exc)}

    def export_list(self) -> List[Dict[str, Any]]:
        with self._lock:
            return [dict(o) for o in self._objects]

    def load_list(self, items: List[Dict[str, Any]]) -> None:
        with self._lock:
            self._objects = [dict(x) for x in (items or []) if isinstance(x, dict) and x.get("id")]
            max_seq = 0
            for o in self._objects:
                m = re.search(r"(\d+)$", str(o.get("id") or ""))
                if m:
                    max_seq = max(max_seq, int(m.group(1)))
            self._seq = max(self._seq, max_seq)
            self._deduplicate_locked()

    def list_objects(self, *, include_thumbnails: bool = True) -> List[Dict[str, Any]]:
        with self._lock:
            ordered = sorted(
                self._objects,
                key=lambda x: (int(x.get("seen_count", 0)), float(x.get("confidence", 0.0))),
                reverse=True,
            )
            out: List[Dict[str, Any]] = []
            for o in ordered:
                d = dict(o)
                has_thumb = bool(d.get("thumbnail_b64"))
                d["has_thumbnail"] = has_thumb
                d["thumbnail_url"] = (
                    f"/api/mapping/discovered_objects/{d['id']}/thumbnail.jpg" if has_thumb else ""
                )
                if not include_thumbnails:
                    d.pop("thumbnail_b64", None)
                out.append(d)
            return out

    def _status_locked(self) -> Dict[str, Any]:
        return {
            "enabled": self.enabled,
            "prompts": list(self.prompts),
            "interval_s": self.interval_s,
            "conf_thresh": self.conf_thresh,
            "detector_url": self.detector_url,
            "count": len(self._objects),
            "scan_count": self._scan_count,
            "last_scan_at": round(self._last_scan_wall, 1) if self._last_scan_wall > 0 else None,
            "last_error": self._last_error,
        }

    def status(self) -> Dict[str, Any]:
        with self._lock:
            return self._status_locked()
