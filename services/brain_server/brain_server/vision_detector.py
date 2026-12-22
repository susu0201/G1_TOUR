"""Read-only YOLOE-26s open-vocabulary perception microservice (:8120).

Loads weights strictly from `models/weights/` (or explicit env overrides).
"""

from __future__ import annotations

import os

os.environ["YOLO_OFFLINE"] = "true"
os.environ["YOLO_AUTOINSTALL"] = "false"
os.environ.setdefault("YOLO_CONFIG_DIR", "/tmp/ultralytics_cfg")

import base64
from collections import OrderedDict
import io
import json
import math
from pathlib import Path
import re
import threading
import time
from typing import Any, Dict, List, Optional, Tuple

try:
    import cv2  # type: ignore
except ImportError:  # pragma: no cover - PIL fallback available
    cv2 = None  # type: ignore

try:
    import numpy as np  # type: ignore
except ImportError:  # pragma: no cover
    np = None  # type: ignore

try:
    from fastapi import FastAPI, HTTPException
    from pydantic import BaseModel, Field
    from starlette.concurrency import run_in_threadpool
except ImportError:  # Allow pure helper tests on minimal hosts without FastAPI
    FastAPI = None  # type: ignore
    HTTPException = RuntimeError  # type: ignore
    BaseModel = object  # type: ignore
    Field = lambda *args, **kwargs: None  # type: ignore
    run_in_threadpool = None  # type: ignore

_PROJECT_ROOT = Path(__file__).resolve().parents[3]
DEFAULT_YOLOE_MODEL_PATH = Path(
    os.environ.get(
        "YOLOE_MODEL_PATH",
        str(_PROJECT_ROOT / "models" / "weights" / "yoloe-26s-seg.pt"),
    )
)
DEFAULT_MOBILECLIP_PATH = Path(
    os.environ.get(
        "MOBILECLIP_TS_PATH",
        str(_PROJECT_ROOT / "models" / "weights" / "mobileclip2_b.ts"),
    )
)

def _load_shared_object_lexicon() -> Dict[str, Any]:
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


_OBJECT_LEXICON = _load_shared_object_lexicon()

CN_TO_EN_OBJECT_PROMPTS: Dict[str, List[str]] = {
    str(k): [str(v) for v in vals]
    for k, vals in (_OBJECT_LEXICON.get("cn_to_en_object_prompts") or {}).items()
    if isinstance(vals, list)
}

_CN_COLOR_PREFIXES: Dict[str, str] = {
    str(k): str(v)
    for k, v in (_OBJECT_LEXICON.get("cn_color_prefixes") or {}).items()
}

_CN_SHAPE_NOUNS: Dict[str, List[str]] = {
    "小方块": ["small cube", "cube", "small box", "square object"],
    "方块": ["cube", "square box", "square object", "block"],
    "方形物体": ["square object", "cube", "box"],
    "方形": ["square object", "cube", "box"],
    "正方体": ["cube", "block"],
    "立方体": ["cube", "block"],
    "小盒子": ["small box", "box"],
    "盒子": ["box", "square box"],
    "物体": ["object"],
    "东西": ["object"],
    "球": ["ball", "sphere"],
    "小车": ["mobile robot", "small car", "cart"],
}


_CN_NON_COLOR_COMPOUNDS: Tuple[str, ...] = tuple(
    str(item) for item in (_OBJECT_LEXICON.get("non_color_compounds") or ())
)


def expand_object_prompts(
    query: str = "",
    explicit_prompts: Optional[List[str]] = None,
    prompt_en: str = "",
) -> Tuple[List[str], Dict[str, str]]:
    """Expand a Chinese/English object query into clean YOLOE prompts & canonical mapping."""
    if explicit_prompts:
        cleaned: List[str] = []
        mapping: Dict[str, str] = {}
        seen = set()
        for raw in explicit_prompts:
            p = re.sub(r"\s+", " ", str(raw or "")).strip()
            if not p or p.lower() in seen:
                continue
            seen.add(p.lower())
            cleaned.append(p)
            mapping[p] = p
        return cleaned, mapping

    q = re.sub(r"\s+", " ", str(query or "")).strip()
    extra_en = re.sub(r"\s+", " ", str(prompt_en or "")).strip()
    if not q and not extra_en:
        return [], {}

    prompts: List[str] = []
    mapping = {}
    seen = set()

    def _add(prompt: str, canonical: str) -> None:
        clean_p = re.sub(r"\s+", " ", str(prompt or "")).strip()
        if not clean_p or clean_p.lower() in seen:
            return
        seen.add(clean_p.lower())
        prompts.append(clean_p)
        mapping[clean_p] = canonical

    canonical_hint = q or extra_en
    if extra_en:
        for part in re.split(r"[,;/]+", extra_en):
            if part.strip():
                _add(part.strip(), canonical_hint)

    # Compositional Chinese "<color>[小/大]<shape/object>" -> English phrases (MobileCLIP2 friendly)
    # Mask non-color compounds (e.g. 红外相机, 蓝牙手柄, 白板, 黑板) before checking color words!
    q_for_color = q
    for compound in _CN_NON_COLOR_COMPOUNDS:
        if compound in q_for_color:
            q_for_color = q_for_color.replace(compound, " " * len(compound))
    matched_color = ""
    for c_cn in sorted(_CN_COLOR_PREFIXES.keys(), key=len, reverse=True):
        if c_cn in q_for_color:
            # Single-character color only matches when acting as a modifier prefix (not trailing char)
            if len(c_cn) == 1:
                idx = q_for_color.find(c_cn)
                if idx + 1 >= len(q_for_color) or q_for_color[idx + 1].isspace():
                    continue
            matched_color = _CN_COLOR_PREFIXES[c_cn]
            break
    matched_shapes: List[str] = []
    for s_cn in sorted(_CN_SHAPE_NOUNS.keys(), key=len, reverse=True):
        if s_cn in q:
            matched_shapes = _CN_SHAPE_NOUNS[s_cn]
            break
    if matched_color and matched_shapes:
        for en_s in matched_shapes:
            _add(f"{matched_color} {en_s}", canonical_hint)

    # Match longest Chinese alias keys first so '机器人' won't also match '人', and '玻璃门' beats '门'
    matched_cn: List[str] = []
    q_masked = q.lower()
    for cn_key in sorted(CN_TO_EN_OBJECT_PROMPTS.keys(), key=len, reverse=True):
        if cn_key in q_masked:
            matched_cn.append(cn_key)
            q_masked = q_masked.replace(cn_key, " " * len(cn_key))
            for en_prompt in CN_TO_EN_OBJECT_PROMPTS[cn_key]:
                if matched_color and matched_color not in en_prompt:
                    _add(f"{matched_color} {en_prompt}", cn_key)
                _add(en_prompt, cn_key)

    # Extract any ASCII/English phrases inside the query as fallback/supplement
    for tok in re.findall(r"[A-Za-z][A-Za-z0-9_\- ]{1,30}", q):
        _add(tok, matched_cn[0] if matched_cn else tok.strip())

    if not prompts:
        _add(q, q)

    return prompts, mapping


def decode_image_b64(image_b64: str) -> Any:
    """Decode base64 JPEG/PNG (optional data URI prefix) into BGR numpy uint8 array."""
    if np is None:  # pragma: no cover
        raise RuntimeError("numpy is required to decode images")
    raw_str = str(image_b64 or "").strip()
    if not raw_str:
        raise ValueError("image_b64 is empty")
    if raw_str.startswith("data:") and "," in raw_str:
        raw_str = raw_str.split(",", 1)[1].strip()
    try:
        raw_bytes = base64.b64decode(raw_str, validate=True)
    except Exception:
        raw_bytes = base64.b64decode(raw_str)
    if not raw_bytes:
        raise ValueError("Decoded image bytes are empty")

    if cv2 is not None:
        arr = np.frombuffer(raw_bytes, dtype=np.uint8)
        bgr = cv2.imdecode(arr, cv2.IMREAD_COLOR)
        if bgr is not None and bgr.size > 0:
            return bgr

    from PIL import Image  # type: ignore

    with Image.open(io.BytesIO(raw_bytes)) as im:
        rgb = np.asarray(im.convert("RGB"), dtype=np.uint8)
        return rgb[:, :, ::-1].copy()


def _downsample_polygon(poly: Any, max_points: int = 32) -> List[List[float]]:
    if np is None or poly is None:
        return []
    pts = np.asarray(poly, dtype=np.float32)
    if pts.ndim != 2 or pts.shape[0] < 3 or pts.shape[1] < 2:
        return []
    if pts.shape[0] > max_points:
        indices = np.linspace(0, pts.shape[0] - 1, max_points, dtype=int)
        pts = pts[indices]
    return [[round(float(x), 1), round(float(y), 1)] for x, y in pts[:, :2]]


class VisionDetectorRuntime:
    """Thread-safe YOLOE-26s + MobileCLIP2 open-vocabulary detector runtime."""

    def __init__(
        self,
        model_path: Optional[Path] = None,
        text_encoder_path: Optional[Path] = None,
        device: str = "auto",
        max_pe_cache: int = 64,
    ) -> None:
        self.model_path = Path(model_path or DEFAULT_YOLOE_MODEL_PATH)
        self.text_encoder_path = Path(text_encoder_path or DEFAULT_MOBILECLIP_PATH)
        self.requested_device = device
        self.device: str = "cpu"
        self.ready: bool = False
        self.error: str = ""
        self._lock = threading.Lock()
        self._model: Any = None
        self._clip_model: Any = None
        self._active_prompts: Tuple[str, ...] = ()
        self._pe_cache: "OrderedDict[Tuple[str, ...], Any]" = OrderedDict()
        self._max_pe_cache = max(4, int(max_pe_cache))
        self._image_encoder: Any = None
        self._image_preprocess: Any = None
        self._image_encoder_device: str = "cpu"
        self._image_encoder_dim: int = 512
        self._image_encoder_attempted: bool = False
        self._image_encoder_name: str = "uninitialized"
        self._image_encoder_degraded_reason: str = ""
        self._instance_matching_reliable: bool = False
        self._hsv_proj_cache: Dict[Tuple[int, int], Any] = {}

    def image_encoder_status(self) -> Dict[str, Any]:
        with self._lock:
            real_loaded = self._image_encoder is not None and self._image_preprocess is not None
            enc_name = self._image_encoder_name if self._image_encoder_name != "uninitialized" else (
                "open_clip_mobileclip2" if real_loaded else "hsv_descriptor_fallback"
            )
            reason = "" if real_loaded else (self._image_encoder_degraded_reason or "open_clip_not_loaded")
            return {
                "image_encoder": enc_name,
                "image_encoder_real": bool(real_loaded),
                "image_encoder_dim": int(self._image_encoder_dim if real_loaded else 0),
                "instance_matching_reliable": bool(real_loaded and self._instance_matching_reliable),
                "degraded_reason": reason,
            }

    def _vram_stats_mb(self) -> Dict[str, float]:
        try:
            import torch  # type: ignore

            if torch.cuda.is_available() and str(self.device).startswith("cuda"):
                return {
                    "vram_allocated_mb": round(torch.cuda.memory_allocated(self.device) / (1024 * 1024), 1),
                    "vram_reserved_mb": round(torch.cuda.memory_reserved(self.device) / (1024 * 1024), 1),
                }
        except Exception:
            pass
        return {"vram_allocated_mb": 0.0, "vram_reserved_mb": 0.0}

    def load(self) -> None:
        if not self.model_path.is_file():
            self.error = f"YOLOE weights missing: {self.model_path}"
            self.ready = False
            return
        if not self.text_encoder_path.is_file():
            self.error = f"MobileCLIP TorchScript weights missing: {self.text_encoder_path}"
            self.ready = False
            return

        try:
            import torch  # type: ignore
            import clip  # type: ignore

            if not hasattr(clip, "clip"):
                # ultralytics.nn.text_model.MobileCLIPTS accesses clip.clip.tokenize
                clip.clip = clip  # type: ignore[attr-defined]

            from ultralytics import YOLOE  # type: ignore
            from ultralytics.nn.text_model import MobileCLIPTS  # type: ignore

            if self.requested_device == "auto":
                self.device = "cuda:0" if torch.cuda.is_available() else "cpu"
            else:
                self.device = self.requested_device

            model = YOLOE(str(self.model_path), task="segment")
            model.to(self.device)
            clip_model = MobileCLIPTS(device=self.device, weight=str(self.text_encoder_path)).eval()
            model.model.clip_model = clip_model

            with self._lock:
                self._model = model
                self._clip_model = clip_model
                self._active_prompts = ()
                self._pe_cache.clear()
                self.ready = True
                self.error = ""

            if os.environ.get("VISION_DETECTOR_WARMUP_ON_STARTUP", "1") == "1" and np is not None:
                dummy = np.zeros((480, 640, 3), dtype=np.uint8)
                # Warm up both TorchScript MobileCLIP CUDA graph and YOLOE segmentor
                self.detect_bgr(dummy, prompts=["fire extinguisher"], conf_thresh=0.5, imgsz=640, return_polygon=False)
                self.detect_bgr(dummy, prompts=["person", "chair"], conf_thresh=0.5, imgsz=640, return_polygon=False)
        except Exception as exc:
            self.ready = False
            self.error = f"Failed to initialize YOLOE detector: {exc}"

    def _set_prompts_locked(self, prompts: List[str]) -> None:
        key = tuple(prompts)
        if key == self._active_prompts:
            return
        pe = self._pe_cache.get(key)
        if pe is None:
            self._model.model.clip_model = self._clip_model
            pe = self._model.model.get_text_pe(prompts, cache_clip_model=True)
            if hasattr(pe, "detach"):
                pe = pe.detach().clone()
            while len(self._pe_cache) >= self._max_pe_cache:
                self._pe_cache.popitem(last=False)
            self._pe_cache[key] = pe
        else:
            self._pe_cache.move_to_end(key)

        self._model.set_classes(prompts, pe)
        self._active_prompts = key

    def detect_bgr(
        self,
        image_bgr: Any,
        prompts: List[str],
        *,
        prompt_to_canonical: Optional[Dict[str, str]] = None,
        conf_thresh: float = 0.25,
        imgsz: int = 640,
        max_detections: int = 10,
        return_polygon: bool = True,
    ) -> Dict[str, Any]:
        if not self.ready or self._model is None:
            raise RuntimeError(self.error or "Vision detector is not loaded")
        clean_prompts = [re.sub(r"\s+", " ", str(p or "")).strip() for p in prompts]
        clean_prompts = [p for p in clean_prompts if p]
        if not clean_prompts:
            raise ValueError("prompts must not be empty")

        h, w = int(image_bgr.shape[0]), int(image_bgr.shape[1])
        canonical_map = dict(prompt_to_canonical or {})
        t0 = time.perf_counter()

        with self._lock:
            self._set_prompts_locked(clean_prompts)
            results = self._model.predict(
                np.ascontiguousarray(image_bgr),
                imgsz=int(imgsz),
                conf=float(conf_thresh),
                device=self.device,
                half=str(self.device).startswith("cuda"),
                verbose=False,
            )

        infer_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        res = results[0] if results else None
        detections: List[Dict[str, Any]] = []

        if res is not None and res.boxes is not None and len(res.boxes) > 0:
            xyxy_arr = res.boxes.xyxy.cpu().numpy()
            confs_arr = res.boxes.conf.cpu().numpy()
            cls_arr = res.boxes.cls.cpu().numpy().astype(int)
            polys = res.masks.xy if (return_polygon and res.masks is not None and getattr(res.masks, "xy", None) is not None) else None

            order = np.argsort(-confs_arr)[: max(1, int(max_detections))]
            for idx in order:
                i = int(idx)
                cls_id = int(cls_arr[i])
                names_dict = res.names if isinstance(res.names, dict) else {j: n for j, n in enumerate(res.names)}
                label = str(names_dict.get(cls_id, clean_prompts[min(cls_id, len(clean_prompts) - 1)]))
                canonical = canonical_map.get(label, label)
                x1, y1, x2, y2 = [round(float(v), 1) for v in xyxy_arr[i].tolist()]
                cx = round((x1 + x2) * 0.5, 1)
                cy = round((y1 + y2) * 0.5, 1)

                poly_uv: List[List[float]] = []
                if polys is not None and i < len(polys) and polys[i] is not None and len(polys[i]) >= 3:
                    poly_uv = _downsample_polygon(polys[i], max_points=32)
                    pts_arr = np.asarray(polys[i], dtype=np.float32)
                    cx = round(float(np.mean(pts_arr[:, 0])), 1)
                    cy = round(float(np.mean(pts_arr[:, 1])), 1)

                detections.append(
                    {
                        "label": label,
                        "canonical_label": canonical,
                        "conf": round(float(confs_arr[i]), 4),
                        "bbox_xyxy": [x1, y1, x2, y2],
                        "centroid_uv": [cx, cy],
                        "polygon_uv": poly_uv,
                    }
                )

        vram = self._vram_stats_mb()
        return {
            "ok": True,
            "image_width": w,
            "image_height": h,
            "prompts": clean_prompts,
            "detections": detections,
            "infer_ms": infer_ms,
            "device": self.device,
            **vram,
        }

    @staticmethod
    def _l2_normalize_rows(arr: Any) -> Any:
        if np is None:  # pragma: no cover
            raise RuntimeError("numpy is required")
        mat = np.asarray(arr, dtype=np.float32)
        if mat.ndim == 1:
            mat = mat[None, :]
        norms = np.linalg.norm(mat, axis=1, keepdims=True)
        norms = np.where(norms > 1e-8, norms, 1.0)
        return (mat / norms).astype(np.float32)

    def _encode_texts_locked(self, clean_texts: List[str]) -> Any:
        if self._clip_model is not None and hasattr(self._model, "model"):
            self._model.model.clip_model = self._clip_model
        pe = self._model.model.get_text_pe(clean_texts, cache_clip_model=True)
        if hasattr(pe, "detach"):
            arr = pe.detach().cpu().float().numpy()
        else:
            arr = np.asarray(pe, dtype=np.float32)
        if arr.ndim == 3 and arr.shape[0] == 1:
            arr = arr[0]
        elif arr.ndim == 3:
            arr = arr.reshape(-1, arr.shape[-1])
        elif arr.ndim == 1:
            arr = arr[None, :]
        return self._l2_normalize_rows(arr)

    def encode_text(self, texts: List[str]) -> Dict[str, Any]:
        """Encode text prompts using the already-loaded MobileCLIP text encoder (+0 MB VRAM)."""
        if np is None:  # pragma: no cover
            raise RuntimeError("numpy is required to encode text")
        clean_texts = [re.sub(r"\s+", " ", str(t or "")).strip() for t in (texts or [])]
        clean_texts = [t for t in clean_texts if t]
        if not clean_texts:
            raise ValueError("texts must not be empty")
        if not self.ready or self._model is None:
            raise RuntimeError(self.error or "Vision detector is not loaded")

        t0 = time.perf_counter()
        with self._lock:
            arr = self._encode_texts_locked(clean_texts)
        infer_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        dim = int(arr.shape[1]) if arr.ndim == 2 and arr.shape[0] > 0 else 0
        return {
            "ok": True,
            "dim": dim,
            "texts": clean_texts,
            "embeddings": [[float(x) for x in row] for row in arr.tolist()],
            "infer_ms": infer_ms,
            "device": self.device,
            **self._vram_stats_mb(),
        }

    def encode_text_vectors(self, texts: List[str]) -> List[List[float]]:
        """Convenience helper returning L2-normalized text embedding vectors."""
        return self.encode_text(texts)["embeddings"]

    @staticmethod
    def _bgr_to_hsv_u8(crop_bgr: Any) -> Any:
        if cv2 is not None:
            return cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2HSV)
        rgb = crop_bgr[:, :, ::-1].astype(np.float32) / 255.0
        r, g, b = rgb[:, :, 0], rgb[:, :, 1], rgb[:, :, 2]
        mx = np.max(rgb, axis=2)
        mn = np.min(rgb, axis=2)
        diff = mx - mn
        h = np.zeros_like(mx)
        mask = diff > 1e-6
        rm = mask & (mx == r)
        gm = mask & (mx == g)
        bm = mask & (mx == b)
        h[rm] = (60.0 * ((g[rm] - b[rm]) / diff[rm]) + 360.0) % 360.0
        h[gm] = (60.0 * ((b[gm] - r[gm]) / diff[gm]) + 120.0) % 360.0
        h[bm] = (60.0 * ((r[bm] - g[bm]) / diff[bm]) + 240.0) % 360.0
        s = np.where(mx > 1e-6, diff / np.maximum(mx, 1e-6), 0.0)
        v = mx
        hsv = np.stack([(h * 0.5), (s * 255.0), (v * 255.0)], axis=-1)
        return np.clip(hsv, 0.0, 255.0).astype(np.uint8)

    def _extract_hsv_spatial_descriptor(self, crop_bgr: Any, img_hw: Tuple[int, int], out_dim: int = 512) -> Any:
        ch, cw = int(crop_bgr.shape[0]), int(crop_bgr.shape[1])
        ih, iw = max(1, int(img_hw[0])), max(1, int(img_hw[1]))
        hsv = self._bgr_to_hsv_u8(crop_bgr)
        h_vals = hsv[:, :, 0].ravel()
        s_vals = hsv[:, :, 1].ravel()
        v_vals = hsv[:, :, 2].ravel()

        h_hist, _ = np.histogram(h_vals, bins=16, range=(0, 180))
        s_hist, _ = np.histogram(s_vals, bins=8, range=(0, 256))
        v_hist, _ = np.histogram(v_vals, bins=8, range=(0, 256))
        h_hist = h_hist.astype(np.float32) / max(1.0, float(h_hist.sum()))
        s_hist = s_hist.astype(np.float32) / max(1.0, float(s_hist.sum()))
        v_hist = v_hist.astype(np.float32) / max(1.0, float(v_hist.sum()))

        # 2x2 spatial grid HSV mean/std (24 dims)
        mid_y = max(1, ch // 2)
        mid_x = max(1, cw // 2)
        cells = [
            hsv[:mid_y, :mid_x],
            hsv[:mid_y, mid_x:] if cw > 1 else hsv[:mid_y, :mid_x],
            hsv[mid_y:, :mid_x] if ch > 1 else hsv[:mid_y, :mid_x],
            hsv[mid_y:, mid_x:] if (ch > 1 and cw > 1) else hsv[:mid_y, :mid_x],
        ]
        spatial_stats: List[float] = []
        hsv_scale = np.array([180.0, 255.0, 255.0], dtype=np.float32)
        for cell in cells:
            if cell.size == 0:
                spatial_stats.extend([0.0] * 6)
            else:
                flat = cell.reshape(-1, 3).astype(np.float32) / hsv_scale
                spatial_stats.extend(flat.mean(axis=0).tolist())
                spatial_stats.extend(flat.std(axis=0).tolist())

        bgr_flat = crop_bgr.reshape(-1, 3).astype(np.float32) / 255.0
        bgr_stats = bgr_flat.mean(axis=0).tolist() + bgr_flat.std(axis=0).tolist()
        geom_stats = [
            float(cw) / float(iw),
            float(ch) / float(ih),
        ]

        raw_desc = np.concatenate(
            [
                h_hist,
                s_hist,
                v_hist,
                np.asarray(spatial_stats, dtype=np.float32),
                np.asarray(bgr_stats, dtype=np.float32),
                np.asarray(geom_stats, dtype=np.float32),
            ]
        ).astype(np.float32)
        raw_norm = float(np.linalg.norm(raw_desc))
        if raw_norm > 1e-8:
            raw_desc = raw_desc / raw_norm

        key = (int(raw_desc.shape[0]), int(out_dim))
        proj = self._hsv_proj_cache.get(key)
        if proj is None:
            rng = np.random.default_rng(20260401)
            proj = rng.normal(0.0, 1.0 / max(1.0, float(out_dim) ** 0.5), size=key).astype(np.float32)
            self._hsv_proj_cache[key] = proj
        vec = raw_desc @ proj
        vnorm = float(np.linalg.norm(vec))
        if vnorm > 1e-8:
            vec = vec / vnorm
        return vec.astype(np.float32)

    def _try_load_open_clip_image_encoder(self) -> bool:
        with self._lock:
            if self._image_encoder is not None and self._image_preprocess is not None:
                return True
            if self._image_encoder_attempted:
                return False
            self._image_encoder_attempted = True
            prev_hf_offline = os.environ.get("HF_HUB_OFFLINE")
            prev_tf_offline = os.environ.get("TRANSFORMERS_OFFLINE")
            os.environ["HF_HUB_OFFLINE"] = "1"
            os.environ["TRANSFORMERS_OFFLINE"] = "1"
            try:
                try:
                    import torch  # type: ignore
                    import open_clip  # type: ignore
                except Exception as exc:
                    self._image_encoder_name = "hsv_descriptor"
                    self._instance_matching_reliable = False
                    self._image_encoder_degraded_reason = f"open_clip_import_error:{type(exc).__name__}"
                    return False

                local_ckpt = os.environ.get("MOBILECLIP_IMAGE_WEIGHTS", "").strip()
                candidates = [
                    ("MobileCLIP2-S0", "dfndr2b"),
                    ("MobileCLIP-S0", "datacompdr"),
                    ("MobileCLIP2-B", "dfndr2b"),
                ]
                model = None
                preprocess = None
                if local_ckpt and Path(local_ckpt).is_file():
                    model_name = os.environ.get("MOBILECLIP_IMAGE_ARCH", "MobileCLIP2-S0")
                    model, _, preprocess = open_clip.create_model_and_transforms(
                        model_name, pretrained=local_ckpt
                    )
                else:
                    for arch, pretrained in candidates:
                        try:
                            model, _, preprocess = open_clip.create_model_and_transforms(
                                arch, pretrained=pretrained
                            )
                            break
                        except Exception:
                            model = None
                            preprocess = None
                if model is None or preprocess is None:
                    self._image_encoder_name = "hsv_descriptor"
                    self._instance_matching_reliable = False
                    self._image_encoder_degraded_reason = "open_clip_weights_unavailable_offline"
                    return False

                target_device = "cpu"
                use_half = False
                if torch.cuda.is_available() and str(self.device).startswith("cuda"):
                    try:
                        free_bytes, _ = torch.cuda.mem_get_info(self.device)
                        if free_bytes >= 700 * 1024 * 1024:
                            target_device = self.device
                            use_half = True
                    except Exception:
                        target_device = "cpu"

                model = model.eval().to(target_device)
                if use_half:
                    model = model.half()
                self._image_encoder = model
                self._image_preprocess = preprocess
                self._image_encoder_device = target_device
                self._image_encoder_dim = int(getattr(getattr(model, "visual", None), "output_dim", 512) or 512)
                self._image_encoder_name = "open_clip_mobileclip2"
                self._instance_matching_reliable = True
                self._image_encoder_degraded_reason = ""
                return True
            except Exception as exc:
                self._image_encoder_name = "hsv_descriptor"
                self._instance_matching_reliable = False
                self._image_encoder_degraded_reason = f"open_clip_load_failed:{type(exc).__name__}"
                return False
            finally:
                if prev_hf_offline is None:
                    os.environ.pop("HF_HUB_OFFLINE", None)
                else:
                    os.environ["HF_HUB_OFFLINE"] = prev_hf_offline
                if prev_tf_offline is None:
                    os.environ.pop("TRANSFORMERS_OFFLINE", None)
                else:
                    os.environ["TRANSFORMERS_OFFLINE"] = prev_tf_offline

    def encode_crops(
        self,
        image_bgr: Any,
        bboxes_xyxy: List[List[float]],
        labels: Optional[List[str]] = None,
    ) -> Dict[str, Any]:
        """Encode cropped image regions into unit-norm embeddings (<0.5 GB VRAM)."""
        if np is None:  # pragma: no cover
            raise RuntimeError("numpy is required to encode crops")
        img = np.asarray(image_bgr)
        if img.ndim != 3 or img.shape[0] < 1 or img.shape[1] < 1:
            raise ValueError("image_bgr must be a non-empty HxWx3 array")
        if not bboxes_xyxy:
            raise ValueError("bboxes_xyxy must not be empty")

        ih, iw = int(img.shape[0]), int(img.shape[1])
        crops: List[Any] = []
        for raw_box in bboxes_xyxy:
            if not isinstance(raw_box, (list, tuple)) or len(raw_box) < 4:
                raise ValueError("Each bbox must have 4 coordinates [x1, y1, x2, y2]")
            x1, y1, x2, y2 = [float(v) for v in raw_box[:4]]
            ix1 = max(0, min(iw - 1, int(math.floor(min(x1, x2)))))
            iy1 = max(0, min(ih - 1, int(math.floor(min(y1, y2)))))
            ix2 = max(ix1 + 1, min(iw, int(math.ceil(max(x1, x2)))))
            iy2 = max(iy1 + 1, min(ih, int(math.ceil(max(y1, y2)))))
            crops.append(np.ascontiguousarray(img[iy1:iy2, ix1:ix2]))

        t0 = time.perf_counter()
        encoder_name = "hsv_descriptor"
        embeddings_arr: Any = None

        # Attempt lightweight locally-cached open_clip image encoder (<0.5 GB VRAM, offline only)
        if self._try_load_open_clip_image_encoder():
            try:
                import torch  # type: ignore
                from PIL import Image  # type: ignore

                tensors = []
                for crop_bgr in crops:
                    pil_im = Image.fromarray(crop_bgr[:, :, ::-1])
                    tensors.append(self._image_preprocess(pil_im))
                batch = torch.stack(tensors, dim=0).to(self._image_encoder_device)
                if next(self._image_encoder.parameters()).dtype == torch.float16:
                    batch = batch.half()
                with torch.no_grad():
                    feats = self._image_encoder.encode_image(batch)
                arr = feats.detach().cpu().float().numpy()
                embeddings_arr = self._l2_normalize_rows(arr)
                encoder_name = "open_clip_mobileclip2"
            except Exception:
                embeddings_arr = None

        if embeddings_arr is None:
            clean_labels = [
                re.sub(r"\s+", " ", str(labels[i] or "")).strip()
                if (labels is not None and i < len(labels))
                else ""
                for i in range(len(crops))
            ]
            label_vecs: Dict[str, Any] = {}
            target_dim = 512
            unique_labels = [lbl for lbl in dict.fromkeys(clean_labels) if lbl]
            if unique_labels and self.ready and self._model is not None:
                try:
                    with self._lock:
                        t_arr = self._encode_texts_locked(unique_labels)
                    if t_arr.ndim == 2 and t_arr.shape[0] == len(unique_labels) and t_arr.shape[1] > 0:
                        target_dim = int(t_arr.shape[1])
                        for idx, lbl in enumerate(unique_labels):
                            label_vecs[lbl] = t_arr[idx]
                except Exception:
                    label_vecs = {}

            rows: List[Any] = []
            used_text_pe = False
            for idx, crop_bgr in enumerate(crops):
                hsv_vec = self._extract_hsv_spatial_descriptor(crop_bgr, (ih, iw), out_dim=target_dim)
                lbl = clean_labels[idx]
                if lbl and lbl in label_vecs:
                    fused = 0.80 * label_vecs[lbl] + 0.20 * hsv_vec
                    fnorm = float(np.linalg.norm(fused))
                    if fnorm > 1e-8:
                        fused = fused / fnorm
                    rows.append(fused.astype(np.float32))
                    used_text_pe = True
                else:
                    rows.append(hsv_vec)
            embeddings_arr = self._l2_normalize_rows(np.stack(rows, axis=0))
            encoder_name = "text_pe+hsv_fusion" if used_text_pe else "hsv_descriptor"

        infer_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        dim = int(embeddings_arr.shape[1]) if embeddings_arr.ndim == 2 and embeddings_arr.shape[0] > 0 else 0
        enc_st = self.image_encoder_status()
        is_real = encoder_name == "open_clip_mobileclip2"
        return {
            "ok": True,
            "dim": dim,
            "encoder": encoder_name,
            "image_encoder": encoder_name,
            "image_encoder_real": bool(is_real),
            "image_encoder_dim": dim,
            "instance_matching_reliable": bool(is_real),
            "degraded_reason": "" if is_real else (enc_st["degraded_reason"] or "fallback_descriptor_not_image_clip"),
            "embeddings": [[float(x) for x in row] for row in embeddings_arr.tolist()],
            "infer_ms": infer_ms,
            "device": self.device,
            **self._vram_stats_mb(),
        }


YoloeOpenVocabDetector = VisionDetectorRuntime
runtime = VisionDetectorRuntime()

if FastAPI is not None:

    class DetectPayload(BaseModel):
        image_b64: str = Field(..., description="Base64 encoded JPEG/PNG image")
        query: str = ""
        prompt_en: str = ""
        prompts: List[str] = Field(default_factory=list)
        conf_thresh: float = 0.25
        imgsz: int = 640
        max_detections: int = 10
        return_polygon: bool = True

    class EncodeTextPayload(BaseModel):
        texts: List[str] = Field(default_factory=list)

    class EncodeCropsPayload(BaseModel):
        image_b64: str = Field(..., description="Base64 encoded JPEG/PNG image")
        bboxes_xyxy: List[List[float]] = Field(default_factory=list)
        labels: Optional[List[str]] = None

    app = FastAPI(title="AgiBot X2 YOLOE-26s Perception Service", version="0.1.0")

    @app.on_event("startup")
    async def _startup() -> None:
        if os.environ.get("VISION_DETECTOR_LOAD_ON_STARTUP", "1") == "1":
            await run_in_threadpool(runtime.load)

    @app.get("/health")
    async def health() -> Dict[str, Any]:
        with runtime._lock:
            active_prompts = list(runtime._active_prompts)
            cached_sets = len(runtime._pe_cache)
            ready = runtime.ready
            err = runtime.error
            dev = runtime.device
        enc_info = runtime.image_encoder_status() if hasattr(runtime, "image_encoder_status") else {}
        return {
            "healthy": ready,
            "ready": ready,
            "device": dev,
            "model_path": str(runtime.model_path),
            "text_encoder_path": str(runtime.text_encoder_path),
            "active_prompts": active_prompts,
            "cached_prompt_sets": cached_sets,
            "error": err,
            **enc_info,
            **runtime._vram_stats_mb(),
        }

    @app.post("/v1/detect")
    async def detect(payload: DetectPayload) -> Dict[str, Any]:
        prompts, canonical_map = expand_object_prompts(
            payload.query,
            payload.prompts or None,
            prompt_en=payload.prompt_en,
        )
        if not prompts:
            raise HTTPException(status_code=400, detail="Either 'query' or non-empty 'prompts' is required")
        try:
            image_bgr = await run_in_threadpool(decode_image_b64, payload.image_b64)
        except Exception as exc:
            raise HTTPException(status_code=400, detail=f"Invalid image_b64: {exc}") from exc

        if not runtime.ready:
            raise HTTPException(status_code=503, detail=runtime.error or "Vision detector not ready")

        try:
            res = await run_in_threadpool(
                runtime.detect_bgr,
                image_bgr,
                prompts,
                prompt_to_canonical=canonical_map,
                conf_thresh=payload.conf_thresh,
                imgsz=payload.imgsz,
                max_detections=payload.max_detections,
                return_polygon=payload.return_polygon,
            )
            if not res.get("detections") and float(payload.conf_thresh) > 0.16:
                retry = await run_in_threadpool(
                    runtime.detect_bgr,
                    image_bgr,
                    prompts,
                    prompt_to_canonical=canonical_map,
                    conf_thresh=0.15,
                    imgsz=payload.imgsz,
                    max_detections=payload.max_detections,
                    return_polygon=payload.return_polygon,
                )
                if retry.get("detections"):
                    for d in retry["detections"]:
                        d["low_confidence"] = True
                    retry["retried_low_conf"] = True
                    return retry
            return res
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        except Exception as exc:
            raise HTTPException(status_code=503, detail=f"Detection inference failed: {exc}") from exc

    @app.post("/v1/encode_text")
    async def encode_text_route(payload: EncodeTextPayload) -> Dict[str, Any]:
        clean_texts = [re.sub(r"\s+", " ", str(t or "")).strip() for t in (payload.texts or [])]
        clean_texts = [t for t in clean_texts if t]
        if not clean_texts:
            raise HTTPException(status_code=400, detail="texts must not be empty")
        if not runtime.ready:
            raise HTTPException(status_code=503, detail=runtime.error or "Vision detector not ready")
        try:
            return await run_in_threadpool(runtime.encode_text, clean_texts)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        except RuntimeError as exc:
            raise HTTPException(status_code=503, detail=str(exc)) from exc
        except Exception as exc:
            raise HTTPException(status_code=503, detail=f"Text encoding failed: {exc}") from exc

    @app.post("/v1/encode_crops")
    async def encode_crops_route(payload: EncodeCropsPayload) -> Dict[str, Any]:
        if not payload.bboxes_xyxy:
            raise HTTPException(status_code=400, detail="bboxes_xyxy must not be empty")
        try:
            image_bgr = await run_in_threadpool(decode_image_b64, payload.image_b64)
        except Exception as exc:
            raise HTTPException(status_code=400, detail=f"Invalid image_b64: {exc}") from exc
        try:
            return await run_in_threadpool(
                runtime.encode_crops,
                image_bgr,
                payload.bboxes_xyxy,
                payload.labels,
            )
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        except Exception as exc:
            raise HTTPException(status_code=503, detail=f"Crop encoding failed: {exc}") from exc
else:  # pragma: no cover
    app = None
