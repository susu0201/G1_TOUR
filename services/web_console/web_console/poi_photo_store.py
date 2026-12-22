"""Persistent POI reference photo storage, MobileCLIP2 embedding index, and visual matching."""

from __future__ import annotations

import base64
import io
import json
import math
import os
import re
import uuid
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

POI_PHOTOS_DIRNAME = "poi_photos"
POI_VISUAL_INDEX_FILENAME = "poi_visual_index.json"
MAX_PHOTOS_PER_POI = 5
MAX_PHOTO_BYTES = 4 * 1024 * 1024

_SAFE_ID_RE = re.compile(r"^[A-Za-z0-9_-]{1,80}$")
_SAFE_FILE_RE = re.compile(r"^[A-Za-z0-9_.-]{1,120}$")


def validate_safe_poi_id(poi_id: str) -> str:
    pid = str(poi_id or "").strip()
    if not pid or ".." in pid or not _SAFE_ID_RE.fullmatch(pid):
        raise ValueError(f"非法 poi_id: {poi_id!r}")
    return pid


def validate_safe_filename(filename: str) -> str:
    fn = str(filename or "").strip()
    if not fn or ".." in fn or "/" in fn or "\\" in fn or "\x00" in fn or not _SAFE_FILE_RE.fullmatch(fn):
        raise ValueError(f"非法文件名: {filename!r}")
    return fn


def poi_photo_path(scene_dir: Path, poi_id: str, filename: str) -> Path:
    validate_safe_poi_id(poi_id)
    fn = validate_safe_filename(filename)
    base = (Path(scene_dir) / POI_PHOTOS_DIRNAME).resolve()
    target = (base / fn).resolve()
    if base != target.parent:
        raise ValueError("非法照片路径")
    return target


def _l2_normalize(vec: Sequence[float]) -> List[float]:
    arr = [float(v) for v in vec]
    norm = math.sqrt(sum(v * v for v in arr))
    if norm <= 1e-8:
        return arr
    return [round(v / norm, 6) for v in arr]


def _cosine(a: Sequence[float], b: Sequence[float]) -> float:
    if not a or not b or len(a) != len(b):
        return 0.0
    na = math.sqrt(sum(x * x for x in a))
    nb = math.sqrt(sum(y * y for y in b))
    if na <= 1e-8 or nb <= 1e-8:
        return 0.0
    return float(sum(x * y for x, y in zip(a, b)) / (na * nb))


def _atomic_write_bytes(path: Path, data: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.parent / f".{path.name}.tmp.{os.getpid()}"
    tmp.write_bytes(data)
    os.replace(tmp, path)


def _atomic_write_json(path: Path, payload: Dict[str, Any]) -> None:
    text = json.dumps(payload, ensure_ascii=False, indent=2)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.parent / f".{path.name}.tmp.{os.getpid()}"
    tmp.write_text(text, encoding="utf-8")
    os.replace(tmp, path)


def _http_post_json(url: str, payload: Dict[str, Any], timeout_s: float = 3.5) -> Dict[str, Any]:
    from .http_client import http_post_json

    return http_post_json(url, payload=payload, timeout_s=timeout_s)


def normalize_photo_bytes(raw_bytes: bytes, *, max_edge: int = 960) -> Tuple[bytes, int, int]:
    """Decode uploaded image bytes, cap long edge to `max_edge`, and return clean JPEG bytes + (w, h)."""
    if not raw_bytes:
        raise ValueError("照片内容不能为空")
    if len(raw_bytes) > MAX_PHOTO_BYTES:
        raise ValueError(f"单张参考照片大小不能超过 {MAX_PHOTO_BYTES // (1024 * 1024)} MB")

    try:
        from PIL import Image, ImageOps  # type: ignore

        with Image.open(io.BytesIO(raw_bytes)) as im:
            im = ImageOps.exif_transpose(im)
            if im.mode not in ("RGB", "L"):
                im = im.convert("RGB")
            elif im.mode == "L":
                im = im.convert("RGB")
            w, h = im.size
            if w < 8 or h < 8:
                raise ValueError("图片尺寸过小")
            long_e = max(w, h)
            if long_e > max_edge:
                scale = float(max_edge) / float(long_e)
                nw, nh = max(1, int(round(w * scale))), max(1, int(round(h * scale)))
                resamp = getattr(getattr(Image, "Resampling", Image), "BILINEAR", 2)
                im = im.resize((nw, nh), resamp)
                w, h = nw, nh
            out_buf = io.BytesIO()
            im.save(out_buf, format="JPEG", quality=86)
            return out_buf.getvalue(), int(w), int(h)
    except ValueError:
        raise
    except Exception:
        pass

    try:
        import cv2  # type: ignore
        import numpy as np  # type: ignore

        arr = np.frombuffer(raw_bytes, dtype=np.uint8)
        img = cv2.imdecode(arr, cv2.IMREAD_COLOR)
        if img is not None and img.ndim == 3 and img.shape[0] >= 8 and img.shape[1] >= 8:
            h, w = int(img.shape[0]), int(img.shape[1])
            long_e = max(w, h)
            if long_e > max_edge:
                scale = float(max_edge) / float(long_e)
                w, h = max(1, int(round(w * scale))), max(1, int(round(h * scale)))
                img = cv2.resize(img, (w, h), interpolation=cv2.INTER_AREA)
            ok, enc = cv2.imencode(".jpg", img, [int(cv2.IMWRITE_JPEG_QUALITY), 86])
            if ok:
                return bytes(enc), w, h
    except Exception:
        pass

    # Fallback check: require valid JPEG/PNG/WEBP magic bytes if no decoder available
    is_magic = (
        raw_bytes[:2] == b"\xff\xd8"
        or raw_bytes[:8] == b"\x89PNG\r\n\x1a\n"
        or (raw_bytes[:4] == b"RIFF" and raw_bytes[8:12] == b"WEBP")
    )
    if not is_magic:
        raise ValueError("不支持的图片格式，请上传 JPG/PNG/WEBP 图片")
    return raw_bytes, 640, 480


def load_visual_index(scene_dir: Path) -> Dict[str, Any]:
    idx_path = Path(scene_dir) / POI_VISUAL_INDEX_FILENAME
    if not idx_path.is_file():
        return {"version": 1, "pois": {}}
    try:
        data = json.loads(idx_path.read_text(encoding="utf-8"))
        if isinstance(data, dict) and isinstance(data.get("pois"), dict):
            return data
    except Exception:
        pass
    return {"version": 1, "pois": {}}


def _recompute_poi_mean(poi_entry: Dict[str, Any]) -> None:
    photos = poi_entry.get("photos") or {}
    vecs = [p.get("embedding") for p in photos.values() if isinstance(p, dict) and isinstance(p.get("embedding"), list) and p.get("embedding")]
    if not vecs:
        poi_entry["embedding"] = []
        poi_entry["encoder"] = ""
        return
    dim = len(vecs[0])
    valid = [v for v in vecs if len(v) == dim]
    if not valid:
        poi_entry["embedding"] = []
        return
    mean = [sum(float(v[i]) for v in valid) / float(len(valid)) for i in range(dim)]
    poi_entry["embedding"] = _l2_normalize(mean)
    first_meta = next((p for p in photos.values() if isinstance(p, dict) and p.get("encoder")), {})
    poi_entry["encoder"] = str(first_meta.get("encoder") or "open_clip_mobileclip2")


def encode_image_embedding(
    image_bytes: bytes,
    *,
    label: str = "",
    vision_url: str = "",
    bbox_xyxy: Optional[List[float]] = None,
) -> Tuple[Optional[List[float]], str]:
    base = str(vision_url or os.environ.get("X2_VISION_URL", "http://127.0.0.1:8120")).strip().rstrip("/")
    if not base or not image_bytes:
        return None, "unavailable"
    b64 = base64.b64encode(image_bytes).decode("ascii")
    box = bbox_xyxy if (bbox_xyxy and len(bbox_xyxy) == 4) else [0.0, 0.0, 99999.0, 99999.0]
    try:
        res = _http_post_json(
            f"{base}/v1/encode_crops",
            {"image_b64": b64, "bboxes_xyxy": [box], "labels": [str(label or "")]},
            timeout_s=3.5,
        )
        embs = res.get("embeddings") or []
        if embs and isinstance(embs[0], list) and embs[0]:
            return _l2_normalize(embs[0]), str(res.get("encoder") or "open_clip")
    except Exception:
        pass
    return None, "unavailable"


def describe_photo_via_brain(
    image_bytes: bytes,
    *,
    poi_name: str = "",
    room_id: str = "",
    brain_url: str = "",
) -> Dict[str, Any]:
    base = str(brain_url or os.environ.get("BRAIN_SERVER_URL", "")).strip().rstrip("/")
    if not base or not image_bytes:
        return {}
    b64 = base64.b64encode(image_bytes).decode("ascii")
    try:
        res = _http_post_json(
            f"{base}/v1/poi/describe_photo",
            {"image_b64": b64, "poi_name": poi_name, "room_id": room_id},
            timeout_s=8.0,
        )
        if isinstance(res, dict):
            return {
                "visual_desc": str(res.get("visual_desc") or "").strip(),
                "suggested_aliases": [str(x).strip() for x in (res.get("suggested_aliases") or []) if str(x).strip()],
            }
    except Exception:
        pass
    return {}


def save_poi_photo(
    scene_dir: Path,
    poi_id: str,
    raw_bytes: bytes,
    *,
    poi_name: str = "",
    room_id: str = "",
    vision_url: str = "",
    brain_url: str = "",
    auto_describe: bool = True,
    existing_count: int = 0,
) -> Dict[str, Any]:
    pid = validate_safe_poi_id(poi_id)
    if existing_count >= MAX_PHOTOS_PER_POI:
        raise ValueError(f"每个设备最多保留 {MAX_PHOTOS_PER_POI} 张参考照片，请先删除旧照")
    jpg_bytes, width, height = normalize_photo_bytes(raw_bytes)
    fn = f"{pid}_{uuid.uuid4().hex[:8]}.jpg"
    out_path = poi_photo_path(scene_dir, pid, fn)
    _atomic_write_bytes(out_path, jpg_bytes)

    emb, encoder = encode_image_embedding(
        jpg_bytes,
        label=poi_name,
        vision_url=vision_url,
        bbox_xyxy=[0.0, 0.0, float(width), float(height)],
    )
    index = load_visual_index(scene_dir)
    pois = index.setdefault("pois", {})
    pentry = pois.setdefault(pid, {"name": poi_name, "photos": {}, "embedding": [], "encoder": ""})
    if poi_name:
        pentry["name"] = poi_name
    pentry.setdefault("photos", {})[fn] = {
        "embedding": emb or [],
        "encoder": encoder,
        "width": width,
        "height": height,
    }
    _recompute_poi_mean(pentry)
    _atomic_write_json(Path(scene_dir) / POI_VISUAL_INDEX_FILENAME, index)

    desc_info: Dict[str, Any] = {}
    if auto_describe and brain_url:
        desc_info = describe_photo_via_brain(
            jpg_bytes, poi_name=poi_name, room_id=room_id, brain_url=brain_url
        )

    return {
        "filename": fn,
        "url": f"/api/scene/pois/{pid}/photos/{fn}",
        "embedding_ok": bool(emb),
        "encoder": encoder,
        "visual_desc": str(desc_info.get("visual_desc") or ""),
        "suggested_aliases": list(desc_info.get("suggested_aliases") or []),
    }


def delete_poi_photo(scene_dir: Path, poi_id: str, filename: str) -> bool:
    pid = validate_safe_poi_id(poi_id)
    fn = validate_safe_filename(filename)
    path = poi_photo_path(scene_dir, pid, fn)
    existed = path.is_file()
    if existed:
        path.unlink()
    index = load_visual_index(scene_dir)
    pentry = (index.get("pois") or {}).get(pid)
    if isinstance(pentry, dict) and isinstance(pentry.get("photos"), dict):
        pentry["photos"].pop(fn, None)
        _recompute_poi_mean(pentry)
        if not pentry["photos"]:
            index["pois"].pop(pid, None)
        _atomic_write_json(Path(scene_dir) / POI_VISUAL_INDEX_FILENAME, index)
    return existed


def match_frame_against_poi_index(
    scene_dir: Path,
    frame_b64: str,
    *,
    candidate_poi_ids: Optional[Sequence[str]] = None,
    direction_hint: str = "",
    vision_url: str = "",
    top_k: int = 3,
    min_score: float = 0.22,
) -> List[Dict[str, Any]]:
    """Compute CLIP cosine similarity between current camera frame and cached POI reference photos."""
    index = load_visual_index(scene_dir)
    pois = index.get("pois") or {}
    if not pois or not frame_b64:
        return []
    raw_b64 = str(frame_b64)
    if "," in raw_b64 and raw_b64.startswith("data:image"):
        raw_b64 = raw_b64.split(",", 1)[1]
    try:
        frame_bytes = base64.b64decode(raw_b64)
    except Exception:
        return []

    w, h = 960, 540
    try:
        from PIL import Image  # type: ignore

        with Image.open(io.BytesIO(frame_bytes)) as im:
            w, h = im.size
    except Exception:
        pass
    if direction_hint == "left":
        box = [0.0, 0.0, round(w * 0.58, 1), float(h)]
    elif direction_hint == "right":
        box = [round(w * 0.42, 1), 0.0, float(w), float(h)]
    else:
        box = [0.0, 0.0, float(w), float(h)]

    q_vec, encoder = encode_image_embedding(frame_bytes, vision_url=vision_url, bbox_xyxy=box)
    if not q_vec:
        return []

    cand_set = {str(p) for p in candidate_poi_ids} if candidate_poi_ids else None
    hits: List[Dict[str, Any]] = []
    for pid, pentry in pois.items():
        if cand_set is not None and pid not in cand_set:
            continue
        p_vec = pentry.get("embedding") if isinstance(pentry, dict) else None
        if not isinstance(p_vec, list) or not p_vec:
            continue
        sim = _cosine(q_vec, p_vec)
        if sim >= float(min_score):
            hits.append(
                {
                    "poi_id": pid,
                    "name": str(pentry.get("name") or pid),
                    "score": round(sim, 4),
                    "encoder": str(pentry.get("encoder") or encoder),
                }
            )
    hits.sort(key=lambda item: float(item["score"]), reverse=True)
    return hits[: max(1, int(top_k))]
