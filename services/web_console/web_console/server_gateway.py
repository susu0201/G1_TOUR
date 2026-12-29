"""4090 Server-Forwarding Gateway (:8090) for AGIBOT X2 Tour Guide Web Console.

All browsers connect to the 4090 GPU server instead of hitting Orin directly:
- Static SPA bundle served directly from 4090 with Cache-Control: no-store
- Multi-browser GET telemetry/map/cloud requests coalesced via single-flight TTL cache
- MJPEG camera feeds fanned out 1-to-N from a single upstream robot stream
- ASR diagnostics & Brain LLM/Prompt/WebSearch routed directly to local 4090 ports
- Auto-discovers robot DHCP IP from brain_server /v1/telemetry (or explicit register)
- Offline standalone fallback for local map library, bags, KB, POIs, and 4090 refinement
"""

from __future__ import annotations

import base64
from collections import deque
from dataclasses import dataclass
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import re
import sys
import threading
import time
from typing import Any, Callable, Dict, Iterator, Optional, Tuple
from urllib.parse import parse_qsl, urlencode
import uuid

from flask import Flask, Response, jsonify, request, send_from_directory, stream_with_context
import requests
from requests.adapters import HTTPAdapter

try:
    from flask_cors import CORS  # type: ignore
except ImportError:  # pragma: no cover
    CORS = None


_HOP_BY_HOP_HEADERS = frozenset(
    {
        "connection",
        "keep-alive",
        "proxy-authenticate",
        "proxy-authorization",
        "te",
        "trailers",
        "transfer-encoding",
        "upgrade",
        "host",
        "content-length",
    }
)

_EXPOSED_HEADERS = [
    "X-Grid-Width",
    "X-Grid-Height",
    "X-Grid-Resolution",
    "X-Grid-Origin",
    "X-Origin",
    "X-Resolution",
    "X-Size",
    "X-Version",
    "X-Source",
    "Content-Disposition",
]

_OFFLINE_MUTATION_EXACT = frozenset(
    {
        "/api/command",
        "/api/teleop/vel",
        "/api/teleop/stop",
        "/api/slam/localization",
        "/api/slam/engines/stop",
        "/api/mapping/start",
        "/api/mapping/stop",
        "/api/mapping/relocalize",
        "/api/mapping/engine",
        "/api/mapping/bag",
        "/api/builtin_voice",
        "/api/audio/volume",
        "/api/motion/range_limit",
    }
)

_STREAMING_PATHS = frozenset({"/api/interact/stream", "/api/tts/stream"})
_SLOW_RPC_EXACT = frozenset(
    {
        "/api/audio/interact",
        "/api/kb/ai_parse",
        "/api/builtin_voice",
        "/api/mapping/maps/import_archive",
        "/api/slam/official_maps/import",
        "/api/slam/localization",
    }
)
_CACHE_BUSTER_PARAMS = frozenset({"t", "_", "ts"})
_MAX_CACHE_ENTRIES = 128

_SAFE_NAME_RE = re.compile(r"^[A-Za-z0-9._-]+$")


def _resolve_project_root() -> Path:
    here = Path(__file__).resolve()
    for p in here.parents:
        if (p / "config").is_dir() and (p / "scripts").is_dir():
            return p
    return here.parents[3]


def _default_bags_dir(project_root: Path) -> Path:
    return project_root / "data" / "bags"


def _default_maps_dir(project_root: Path) -> Path:
    scene_id = "floor_18f"
    yaml_cfg = project_root / "config" / "active_scene.yaml"
    if yaml_cfg.is_file():
        try:
            text = yaml_cfg.read_text(encoding="utf-8")
            m = re.search(r"^\s*active_scene_id\s*:\s*['\"]?([A-Za-z0-9._-]+)['\"]?", text, flags=re.MULTILINE)
            if m and _SAFE_NAME_RE.match(m.group(1)):
                scene_id = m.group(1)
        except Exception:
            pass
    else:
        scene_cfg = project_root / "config" / "scenes" / "active_scene.json"
        if scene_cfg.is_file():
            try:
                data = json.loads(scene_cfg.read_text(encoding="utf-8"))
                cand = str(data.get("active_scene") or data.get("scene_id") or "").strip()
                if cand and _SAFE_NAME_RE.match(cand):
                    scene_id = cand
            except Exception:
                pass
    scene_maps = project_root / "config" / "scenes" / scene_id / "maps"
    if scene_maps.parent.exists():
        return scene_maps
    return project_root / "config" / "maps"


def _filter_headers(headers: Any) -> Dict[str, str]:
    out: Dict[str, str] = {}
    if not headers:
        return out
    items = headers.items() if hasattr(headers, "items") else list(headers)
    for k, v in items:
        ks = str(k)
        if ks.lower() in _HOP_BY_HOP_HEADERS:
            continue
        out[ks] = str(v)
    return out


def _canonical_cache_qs(qs: str) -> str:
    if not qs:
        return ""
    kept = [(k, v) for k, v in parse_qsl(qs, keep_blank_values=True) if k not in _CACHE_BUSTER_PARAMS]
    return urlencode(kept)


def _is_slow_rpc(api_path: str) -> bool:
    return (
        api_path in _SLOW_RPC_EXACT
        or api_path.endswith("/regrid")
        or api_path.endswith("/auto_align_floorplan")
    )


def _is_safe_segment(name: str) -> bool:
    clean = (name or "").strip()
    if not clean or clean in {".", ".."}:
        return False
    if "/" in clean or "\\" in clean or "\x00" in clean or ".." in clean:
        return False
    return bool(_SAFE_NAME_RE.match(clean))


def _is_robot_control_mutation(path: str, method: str) -> bool:
    if method.upper() == "GET":
        return False
    norm = "/" + path.lstrip("/")
    if norm in _OFFLINE_MUTATION_EXACT:
        return True
    if norm.startswith("/api/nav/"):
        return True
    if (norm.startswith("/api/scene_graph_3d/") or norm.startswith("/api/scene_graph/")) and norm.endswith("/navigate"):
        return True
    if norm.startswith("/api/slam/") and norm in {
        "/api/slam/start",
        "/api/slam/stop",
        "/api/slam/localize",
        "/api/slam/relocalize",
        "/api/slam/engine",
    }:
        return True
    return False


@dataclass
class _CacheEntry:
    expires_mono: float
    status_code: int
    body: bytes
    content_type: str
    headers: Dict[str, str]
    stale_until_mono: float = 0.0


class _MjpegChannel:
    """Fans one upstream robot MJPEG stream out to N browser clients."""

    def __init__(
        self,
        cam: str,
        url_fn: Callable[[], str],
        session: requests.Session,
        upstream_path: Optional[str] = None,
    ) -> None:
        self.cam = cam
        self._url_fn = url_fn
        self._session = session
        self._upstream_path = upstream_path or f"/api/camera/{self.cam}.mjpg"
        self._cond = threading.Condition()
        self._subscribers = 0
        self._latest_frame: bytes = b""
        self._latest_frame_ts: float = 0.0
        self._frame_seq = 0
        self._last_zero_mono = time.monotonic()
        self._running = False
        self._thread: Optional[threading.Thread] = None

    def _ensure_worker(self) -> None:
        if self._thread is not None and self._thread.is_alive():
            return
        self._running = True
        t = threading.Thread(target=self._reader_loop, name=f"mjpeg-hub-{self.cam}", daemon=True)
        self._thread = t
        t.start()

    def _publish(self, jpeg_bytes: bytes) -> None:
        with self._cond:
            self._latest_frame = jpeg_bytes
            self._latest_frame_ts = time.time()
            self._frame_seq += 1
            self._cond.notify_all()

    def latest_frame(self) -> Tuple[bytes, int]:
        with self._cond:
            return self._latest_frame, self._frame_seq

    def latest_frame_with_ts(self) -> Tuple[bytes, int, float]:
        with self._cond:
            return self._latest_frame, self._frame_seq, self._latest_frame_ts

    def _reader_loop(self) -> None:
        while self._running:
            with self._cond:
                if self._subscribers <= 0 and (time.monotonic() - self._last_zero_mono) > 5.0:
                    self._running = False
                    return
            base = self._url_fn().rstrip("/")
            if not base:
                time.sleep(0.25)
                continue
            upstream_url = f"{base}{self._upstream_path}"
            try:
                with self._session.get(upstream_url, stream=True, timeout=(2.0, 5.0)) as resp:
                    if resp.status_code != 200:
                        time.sleep(0.35)
                        continue
                    buf = bytearray()
                    for chunk in resp.iter_content(chunk_size=16384):
                        if not chunk:
                            continue
                        buf.extend(chunk)
                        while True:
                            soi = buf.find(b"\xff\xd8")
                            if soi < 0:
                                if len(buf) > 131072:
                                    del buf[:-16]
                                break
                            if soi > 0:
                                del buf[:soi]
                            eoi = buf.find(b"\xff\xd9", 2)
                            if eoi < 0:
                                if len(buf) > 2 * 1024 * 1024:
                                    buf.clear()
                                break
                            frame = bytes(buf[: eoi + 2])
                            del buf[: eoi + 2]
                            self._publish(frame)
                        with self._cond:
                            if self._subscribers <= 0 and (time.monotonic() - self._last_zero_mono) > 5.0:
                                self._running = False
                                return
            except Exception:
                time.sleep(0.35)

    def iter_client_frames(self) -> Iterator[bytes]:
        with self._cond:
            self._subscribers += 1
            last_seq = -1
            self._ensure_worker()
        try:
            while True:
                with self._cond:
                    if self._frame_seq == last_seq:
                        self._cond.wait(timeout=2.0)
                    if self._frame_seq == last_seq:
                        if not self._url_fn():
                            break
                        continue
                    last_seq = self._frame_seq
                    frame = self._latest_frame
                if frame:
                    yield (
                        b"--frame\r\nContent-Type: image/jpeg\r\nContent-Length: "
                        + str(len(frame)).encode("ascii")
                        + b"\r\n\r\n"
                        + frame
                        + b"\r\n"
                    )
        finally:
            with self._cond:
                self._subscribers = max(0, self._subscribers - 1)
                if self._subscribers == 0:
                    self._last_zero_mono = time.monotonic()


def _load_refine_bag_fn(project_root: Path) -> Callable[..., Dict[str, Any]]:
    script_path = project_root / "scripts" / "refine_mapping_bag.py"
    svc_dir = str(project_root / "services" / "web_console")
    bringup_dir = str(project_root / "ros2_ws" / "src" / "tour_guide_bringup")
    for p in (svc_dir, bringup_dir):
        if p not in sys.path:
            sys.path.insert(0, p)
    spec = importlib.util.spec_from_file_location("x2_refine_mapping_bag", str(script_path))
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Cannot load {script_path}")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod.refine_bag_to_map


def create_gateway_app(
    *,
    robot_url: str = "",
    brain_url: str = "http://127.0.0.1:8100",
    speech_url: str = "http://127.0.0.1:8115",
    vision_url: str = "",
    console_port: int = 8090,
    static_dir: Optional[Path] = None,
    bags_dir: Optional[Path] = None,
    maps_dir: Optional[Path] = None,
    enable_auto_discover: bool = True,
) -> Flask:
    """Build the 4090 server-forwarding gateway Flask app."""
    project_root = _resolve_project_root()
    resolved_static = Path(static_dir) if static_dir is not None else (Path(__file__).resolve().parent / "static")
    resolved_bags = Path(bags_dir) if bags_dir is not None else _default_bags_dir(project_root)
    resolved_maps = Path(maps_dir) if maps_dir is not None else _default_maps_dir(project_root)
    brain_base = (brain_url or os.environ.get("BRAIN_SERVER_URL", "http://127.0.0.1:8100") or "http://127.0.0.1:8100").strip().rstrip("/")
    speech_base = (
        speech_url
        or os.environ.get("SPEECH_SERVER_URL")
        or os.environ.get("SPEECH_SERVICE_URL")
        or "http://127.0.0.1:8115"
    ).strip().rstrip("/")
    vision_base = (
        vision_url
        or os.environ.get("VISION_DETECTOR_URL")
        or os.environ.get("X2_VISION_URL")
        or "http://127.0.0.1:8120"
    ).strip().rstrip("/")

    app = Flask(__name__, static_folder=str(resolved_static), static_url_path="/static")
    app.config["GATEWAY_PORT"] = int(os.environ.get("GATEWAY_PORT", os.environ.get("WEB_CONSOLE_PORT", "8090")))
    if CORS is not None:
        CORS(app, expose_headers=_EXPOSED_HEADERS)
    else:

        @app.after_request
        def _add_cors(resp: Response) -> Response:
            resp.headers.setdefault("Access-Control-Allow-Origin", "*")
            resp.headers.setdefault("Access-Control-Allow-Methods", "GET, POST, PUT, PATCH, DELETE, OPTIONS")
            resp.headers.setdefault("Access-Control-Allow-Headers", "Content-Type, Authorization")
            resp.headers.setdefault("Access-Control-Expose-Headers", ", ".join(_EXPOSED_HEADERS))
            return resp

    session = requests.Session()
    session.trust_env = False
    adapter = HTTPAdapter(pool_connections=32, pool_maxsize=64)
    session.mount("http://", adapter)
    session.mount("https://", adapter)

    state_lock = threading.RLock()
    offline_fail_threshold = max(1, int(os.environ.get("GATEWAY_OFFLINE_FAIL_THRESHOLD", "3") or "3"))
    state: Dict[str, Any] = {
        "robot_url": robot_url.strip().rstrip("/") if robot_url else "",
        "robot_ip": "",
        "robot_online": False,
        "offline_reason": "robot_not_configured" if not robot_url else "not_probed",
        "consecutive_failures": 0,
        "last_ok_mono": -1e9,
        "last_probe_mono": -1e9,
        "last_discovery_mono": -1e9,
        "explicit_robot_url": bool(robot_url and robot_url.strip()),
    }
    if state["robot_url"]:
        m = re.match(r"^https?://([^/:]+)", state["robot_url"])
        if m:
            state["robot_ip"] = m.group(1)

    cache_lock = threading.Lock()
    cache_store: Dict[str, _CacheEntry] = {}
    inflight: Dict[str, threading.Event] = {}
    cache_stats: Dict[str, int] = {"hits": 0, "misses": 0, "coalesced": 0}

    mjpeg_lock = threading.Lock()
    mjpeg_channels: Dict[str, _MjpegChannel] = {}

    yolo_box_lock = threading.Lock()
    yolo_cam_locks: Dict[str, threading.Lock] = {}
    yolo_box_cache: Dict[str, Tuple[float, Dict[str, Any]]] = {}

    offline_lock = threading.Lock()
    offline_holder: Dict[str, Any] = {"app": None}

    refine_lock = threading.Lock()
    refine_jobs: Dict[str, Dict[str, Any]] = {}
    refine_order: deque[str] = deque(maxlen=32)

    build_id_cache = [-1, "dev"]

    def _get_console_build_id() -> str:
        idx = resolved_static / "index.html"
        try:
            mt = int(idx.stat().st_mtime_ns)
            if build_id_cache[0] == mt and build_id_cache[1]:
                return str(build_id_cache[1])
            digest = hashlib.sha256(idx.read_bytes()).hexdigest()[:12]
            build_id_cache[0] = mt
            build_id_cache[1] = digest
            return digest
        except Exception:
            return "dev"

    def _apply_no_store(resp: Response) -> Response:
        ctype = (resp.mimetype or "").lower()
        if ctype in ("text/html", "application/json") or resp.status_code >= 400:
            resp.headers["Cache-Control"] = "no-store, no-cache, must-revalidate, max-age=0"
            resp.headers["Pragma"] = "no-cache"
            resp.headers["Expires"] = "0"
        return resp

    @app.after_request
    def _after_request(resp: Response) -> Response:
        return _apply_no_store(resp)

    def _get_offline_app() -> Flask:
        with offline_lock:
            if offline_holder["app"] is None:
                from . import flask_app as _flask_mod

                console_app = _flask_mod.create_app()
                _flask_mod.bridge.slam_monitor.set_synthetic_enabled(False)
                offline_holder["app"] = console_app
            return offline_holder["app"]

    def _clear_gateway_cache() -> None:
        with cache_lock:
            cache_store.clear()

    def _probe_url_alive(candidate_url: str, timeout: Any = (1.8, 3.0)) -> Tuple[bool, str]:
        if not candidate_url:
            return False, "robot_not_configured"
        try:
            r = session.get(f"{candidate_url.rstrip('/')}/api/status", timeout=timeout)
            if r.status_code < 500:
                return True, ""
            return False, f"upstream_http_{r.status_code}"
        except requests.RequestException as exc:
            return False, f"unreachable:{type(exc).__name__}"

    upstream_lock = threading.Lock()
    upstream_cache: Dict[str, Tuple[float, Dict[str, Any]]] = {}

    def _probe_json_cached(key: str, url: str, *, ttl_s: float = 2.5, timeout_s: float = 0.4) -> Dict[str, Any]:
        now_m = time.monotonic()
        with upstream_lock:
            hit = upstream_cache.get(key)
            if hit is not None and (now_m - hit[0]) < ttl_s:
                return dict(hit[1])
        out: Dict[str, Any] = {"reachable": False}
        try:
            r = session.get(url, timeout=timeout_s)
            out["http_status"] = int(r.status_code)
            if r.status_code == 200:
                body = r.json()
                if isinstance(body, dict):
                    out.update(body)
                out["reachable"] = True
        except Exception as exc:
            out["error"] = type(exc).__name__
        with upstream_lock:
            upstream_cache[key] = (time.monotonic(), out)
        return dict(out)

    def _probe_brain_status() -> Dict[str, Any]:
        d = _probe_json_cached("brain", f"{brain_base}/health", ttl_s=2.0, timeout_s=0.6)
        reachable = bool(d.get("reachable"))
        healthy = bool(d.get("healthy")) and d.get("mode") == "live_gpu_inference"
        return {
            "reachable": reachable,
            "healthy": healthy,
            "mode": str(d.get("mode") or ("unreachable" if not reachable else "unknown")),
            "active_profile": str(d.get("active_profile") or ""),
            "degraded": reachable and not healthy,
            "degraded_reason": str(d.get("degraded_reason") or ("" if healthy else ("unreachable" if not reachable else str(d.get("mode") or "degraded")))),
        }

    def _probe_speech_status() -> Dict[str, Any]:
        d = _probe_json_cached("speech", f"{speech_base}/health", ttl_s=2.5, timeout_s=0.5)
        reachable = bool(d.get("reachable"))
        asr_ready = bool(d.get("asr_ready"))
        tts_ready = bool(d.get("tts_ready"))
        return {
            "reachable": reachable,
            "ready": reachable and asr_ready and tts_ready,
            "asr_ready": asr_ready,
            "tts_ready": tts_ready,
            "asr_engine": str(d.get("asr_engine") or ""),
        }

    def _probe_vision_status() -> Dict[str, Any]:
        d = _probe_json_cached("vision", f"{vision_base}/health", ttl_s=2.5, timeout_s=0.5)
        reachable = bool(d.get("reachable"))
        return {
            "reachable": reachable,
            "ready": reachable and bool(d.get("ready")),
            "image_encoder": str(d.get("image_encoder") or ""),
        }

    def _probe_brain_online(timeout: float = 0.8) -> bool:
        return bool(_probe_brain_status().get("healthy"))

    def _current_robot_mjpeg_url() -> str:
        with state_lock:
            return str(state["robot_url"] or "") if state["robot_online"] else ""

    def _mark_online(url: str = "", ip: str = "") -> None:
        now_m = time.monotonic()
        switched = False
        with state_lock:
            was_online = bool(state["robot_online"])
            if url:
                state["robot_url"] = url
            if ip:
                state["robot_ip"] = ip
            state["robot_online"] = True
            state["offline_reason"] = ""
            state["consecutive_failures"] = 0
            state["last_ok_mono"] = now_m
            state["last_probe_mono"] = now_m
            switched = not was_online
            cur_url = str(state["robot_url"] or "")
        if switched:
            print(f"[server_gateway] Robot link ONLINE -> {cur_url}", flush=True)

    def _mark_offline(reason: str, *, force: bool = False) -> bool:
        now_m = time.monotonic()
        tripped = False
        with state_lock:
            was_online = bool(state["robot_online"])
            fails = int(state.get("consecutive_failures") or 0) + 1
            state["consecutive_failures"] = fails
            state["last_probe_mono"] = now_m
            if force or not was_online or fails >= offline_fail_threshold:
                state["robot_online"] = False
                state["offline_reason"] = reason
                tripped = was_online
            else:
                state["offline_reason"] = f"degraded({fails}/{offline_fail_threshold}):{reason}"
            is_offline = not bool(state["robot_online"])
            cur_url = str(state["robot_url"] or "")
        if tripped:
            print(
                f"[server_gateway] Robot link OFFLINE ({cur_url}) after {fails} failure(s): {reason}",
                flush=True,
            )
        return is_offline

    def _maybe_discover_and_probe(force: bool = False) -> Tuple[bool, str, str]:
        now = time.monotonic()
        with state_lock:
            cur_url = str(state["robot_url"] or "")
            online = bool(state["robot_online"])
            reason = str(state["offline_reason"] or "")
            last_probe = float(state["last_probe_mono"])
            last_disc = float(state["last_discovery_mono"])
            explicit = bool(state["explicit_robot_url"])

        if not force and (now - last_probe) < 2.0 and (cur_url or (now - last_disc) < 3.0):
            return online, cur_url, reason

        if cur_url:
            ok, err = _probe_url_alive(cur_url)
            if ok:
                _mark_online(cur_url)
                return True, cur_url, ""
            _mark_offline(err, force=False)
            with state_lock:
                online = bool(state["robot_online"])
                reason = str(state["offline_reason"] or err)
            if online:
                return True, cur_url, reason

        if enable_auto_discover and (force or (now - last_disc) >= 3.0):
            with state_lock:
                state["last_discovery_mono"] = time.monotonic()
            try:
                tr = session.get(f"{brain_base}/v1/telemetry", timeout=1.0)
                if tr.status_code == 200:
                    tdata = tr.json()
                    disc_ip = str(tdata.get("robot_ip") or "").strip()
                    if disc_ip and disc_ip not in ("127.0.0.1", "::1", "localhost"):
                        cand_url = f"http://{disc_ip}:{int(console_port)}"
                        if (not cur_url and not explicit) or (cand_url != cur_url):
                            ok, _ = _probe_url_alive(cand_url, timeout=(1.5, 2.5))
                            if ok:
                                _mark_online(cand_url, disc_ip)
                                return True, cand_url, ""
            except Exception:
                pass

        with state_lock:
            return bool(state["robot_online"]), str(state["robot_url"] or ""), str(state["offline_reason"] or "")

    def _offline_error_response(robot_target: str) -> tuple[Response, int]:
        return (
            jsonify(
                {
                    "ok": False,
                    "success": False,
                    "error": "robot_offline",
                    "message": "机器人当前离线，请开机并联网后重试",
                    "robot_url": robot_target,
                }
            ),
            503,
        )

    def _coalesced_get(
        cache_key: str,
        upstream_path: str,
        ttl_s: float,
        *,
        robot_base: str,
        query_string: str = "",
        timeout: Any = (2.0, 5.0),
        stale_grace_s: float = 0.0,
    ) -> Tuple[Optional[bytes], int, str, Dict[str, str], str]:
        now = time.monotonic()
        wait_ev: Optional[threading.Event] = None
        stale_ent: Optional[_CacheEntry] = None
        is_leader = False
        with cache_lock:
            ent = cache_store.get(cache_key)
            if ent is not None and now < ent.expires_mono:
                cache_stats["hits"] += 1
                return ent.body, ent.status_code, ent.content_type, dict(ent.headers), ""
            if ent is not None and now < ent.stale_until_mono:
                stale_ent = ent
            wait_ev = inflight.get(cache_key)
            if wait_ev is None:
                wait_ev = threading.Event()
                inflight[cache_key] = wait_ev
                is_leader = True

        if not is_leader and wait_ev is not None:
            wait_s = float(timeout[1] if isinstance(timeout, tuple) else timeout)
            wait_ev.wait(timeout=min(6.0, wait_s + 1.0))
            with cache_lock:
                cache_stats["coalesced"] += 1
                ent = cache_store.get(cache_key)
                if ent is not None:
                    return ent.body, ent.status_code, ent.content_type, dict(ent.headers), ""
            return None, 503, "application/json", {}, "coalesce_empty"

        try:
            url = f"{robot_base.rstrip('/')}{upstream_path}"
            if query_string:
                url = f"{url}?{query_string}"
            resp = session.get(url, timeout=timeout)
            ctype = resp.headers.get("Content-Type", "application/octet-stream")
            resp_headers = _filter_headers(resp.headers)
            body = resp.content
            if resp.status_code < 500:
                _mark_online(robot_base)
            if resp.status_code == 200:
                now_put = time.monotonic()
                exp_mono = now_put + float(ttl_s)
                stale_mono = exp_mono + max(0.0, float(stale_grace_s))
                with cache_lock:
                    cache_stats["misses"] += 1
                    expired = [k for k, v in cache_store.items() if max(v.expires_mono, v.stale_until_mono) <= now_put]
                    for k in expired:
                        cache_store.pop(k, None)
                    while len(cache_store) >= _MAX_CACHE_ENTRIES:
                        oldest_k = min(cache_store.items(), key=lambda kv: kv[1].expires_mono)[0]
                        cache_store.pop(oldest_k, None)
                    cache_store[cache_key] = _CacheEntry(
                        expires_mono=exp_mono,
                        status_code=resp.status_code,
                        body=body,
                        content_type=ctype,
                        headers=resp_headers,
                        stale_until_mono=stale_mono,
                    )
            return body, resp.status_code, ctype, resp_headers, ""
        except requests.RequestException as exc:
            # Heavy background GETs (pointcloud/costmap/grid) must not flap the whole console offline on one hiccup
            is_now_offline = _mark_offline(f"upstream_error:{type(exc).__name__}", force=False)
            if stale_ent is not None and not is_now_offline:
                hdrs = dict(stale_ent.headers)
                hdrs["X-Gateway-Stale"] = "1"
                return stale_ent.body, stale_ent.status_code, stale_ent.content_type, hdrs, ""
            return None, 503, "application/json", {}, str(exc)
        finally:
            with cache_lock:
                ev = inflight.pop(cache_key, None)
                if ev is not None:
                    ev.set()

    def _forward_direct(target_url: str, *, method: str, timeout: float = 5.0) -> Response:
        qs = request.query_string.decode("utf-8", errors="replace")
        full = f"{target_url}?{qs}" if qs else target_url
        fwd_headers = {
            k: v
            for k, v in request.headers.items()
            if k.lower() not in _HOP_BY_HOP_HEADERS
        }
        try:
            resp = session.request(
                method=method,
                url=full,
                headers=fwd_headers,
                data=request.get_data() if method.upper() != "GET" else None,
                timeout=timeout,
            )
            out_headers = {
                k: v
                for k, v in resp.headers.items()
                if k.lower() not in _HOP_BY_HOP_HEADERS
            }
            return Response(resp.content, status=resp.status_code, headers=out_headers)
        except requests.RequestException as exc:
            return Response(
                json.dumps({"ok": False, "error": "service_unreachable", "detail": str(exc)}),
                status=503,
                mimetype="application/json",
            )

    def _augment_status_payload(
        raw_json: Dict[str, Any],
        *,
        robot_online: bool,
        robot_target: str,
        offline_reason: str,
        brain_online: Optional[bool] = None,
    ) -> Dict[str, Any]:
        out = dict(raw_json)
        out["robot_online"] = bool(robot_online)
        if brain_online is not None:
            out["brain_online"] = bool(brain_online)
        out["console_build_id"] = _get_console_build_id()
        out["gateway"] = {
            "mode": "server_proxy",
            "robot_online": bool(robot_online),
            "robot_url": robot_target,
            "offline_reason": "" if robot_online else offline_reason,
            "brain_url": brain_base,
            "speech_url": speech_base,
        }
        return out

    # ------------------------------------------------------------------
    # Static SPA & Gateway Info / Registry Routes
    # ------------------------------------------------------------------

    @app.route("/", methods=["GET"])
    def index() -> Response:
        resp = send_from_directory(str(resolved_static), "index.html", max_age=0)
        return _apply_no_store(resp)

    @app.route("/api/gateway/register_robot", methods=["POST"])
    def register_robot() -> tuple[Response, int]:
        payload = request.get_json(silent=True) or {}
        req_url = str(payload.get("robot_url") or "").strip().rstrip("/")
        req_ip = str(payload.get("robot_ip") or "").strip()
        req_port = int(payload.get("port") or console_port)
        if not req_url:
            if not req_ip and request.remote_addr and request.remote_addr not in ("127.0.0.1", "::1"):
                req_ip = str(request.remote_addr)
            if not req_ip:
                return jsonify({"ok": False, "detail": "robot_url or robot_ip required"}), 400
            req_url = f"http://{req_ip}:{req_port}"
        else:
            m = re.match(r"^https?://([^/:]+)", req_url)
            if m and not req_ip:
                req_ip = m.group(1)

        with state_lock:
            state["robot_url"] = req_url
            state["robot_ip"] = req_ip
            state["explicit_robot_url"] = True
            state["last_probe_mono"] = -1e9
        _clear_gateway_cache()
        ok, err = _probe_url_alive(req_url, timeout=1.5)
        with state_lock:
            state["robot_online"] = ok
            state["offline_reason"] = "" if ok else err
            state["last_probe_mono"] = time.monotonic()
        return (
            jsonify(
                {
                    "ok": True,
                    "robot_url": req_url,
                    "robot_ip": req_ip,
                    "robot_online": ok,
                    "offline_reason": "" if ok else err,
                }
            ),
            200,
        )

    @app.route("/health", methods=["GET"])
    def gateway_health() -> Response:
        online, r_url, reason = _maybe_discover_and_probe()
        brain_st = _probe_brain_status()
        speech_st = _probe_speech_status()
        vision_st = _probe_vision_status()
        return jsonify(
            {
                "ok": True,
                "service": "agibot_web_gateway",
                "gateway_mode": "server_proxy",
                "listen_port": int(app.config.get("GATEWAY_PORT", 8090)),
                "robot_online": online,
                "robot_url": r_url,
                "offline_reason": reason,
                "brain_online": brain_st["healthy"],
                "brain_status": brain_st,
                "speech_status": speech_st,
                "vision_status": vision_st,
            }
        )

    @app.route("/api/gateway/info", methods=["GET"])
    def gateway_info() -> Response:
        online, r_url, reason = _maybe_discover_and_probe()
        with state_lock:
            r_ip = str(state["robot_ip"] or "")
            c_fails = int(state.get("consecutive_failures") or 0)
        with cache_lock:
            cstats = dict(cache_stats)
        with refine_lock:
            jobs = [dict(refine_jobs[jid]) for jid in reversed(refine_order) if jid in refine_jobs]
        brain_st = _probe_brain_status()
        speech_st = _probe_speech_status()
        vision_st = _probe_vision_status()
        return jsonify(
            {
                "ok": True,
                "service": "agibot_web_gateway",
                "gateway_mode": "server_proxy",
                "listen_port": int(app.config.get("GATEWAY_PORT", 8090)),
                "robot_online": online,
                "robot_url": r_url,
                "robot_ip": r_ip,
                "offline_reason": reason,
                "consecutive_failures": c_fails,
                "brain_url": brain_base,
                "speech_url": speech_base,
                "vision_url": vision_base,
                "brain_status": brain_st,
                "speech_status": speech_st,
                "vision_status": vision_st,
                "cache_stats": cstats,
                "refine_jobs": jobs[:10],
            }
        )

    # ------------------------------------------------------------------
    # Direct 4090 Local Routes (zero Orin hop)
    # ------------------------------------------------------------------

    @app.route("/api/asr/debug/recent", methods=["GET"])
    def asr_debug_recent() -> Response:
        return _forward_direct(f"{speech_base}/asr/debug/recent", method="GET", timeout=3.0)

    @app.route("/api/asr/debug/file/<path:filename>", methods=["GET"])
    @app.route("/api/asr/debug/wav/<path:filename>", methods=["GET"])
    def asr_debug_wav(filename: str) -> Response:
        if ".." in filename or "/" in filename or "\\" in filename:
            return jsonify({"detail": "invalid filename"}), 400  # type: ignore[return-value]
        return _forward_direct(f"{speech_base}/asr/debug/file/{filename}", method="GET", timeout=5.0)

    @app.route("/api/brain/health", methods=["GET"])
    def brain_health_direct() -> Response:
        return _forward_direct(f"{brain_base}/health", method="GET", timeout=2.0)

    @app.route("/api/prompt/config", methods=["GET", "POST"])
    @app.route("/api/brain/prompt", methods=["GET", "POST"])
    def brain_prompt_direct() -> Any:
        if request.method == "POST":
            if request.content_length is not None and request.content_length > 100_000:
                return jsonify({"detail": "Prompt 配置超限。"}), 413
            payload = request.get_json(silent=True)
            if not isinstance(payload, dict) or set(payload) != {"sections"}:
                return jsonify({"detail": "只接受 sections；工具协议只读。"}), 400
        return _forward_direct(f"{brain_base}/v1/prompt/config", method=request.method, timeout=5.0)

    @app.route("/api/prompt/reset", methods=["POST"])
    @app.route("/api/brain/prompt/reset", methods=["POST"])
    def brain_prompt_reset_direct() -> Response:
        return _forward_direct(f"{brain_base}/v1/prompt/reset", method="POST", timeout=5.0)

    @app.route("/api/brain/web_search", methods=["GET", "POST"])
    def brain_web_search_direct() -> Response:
        return _forward_direct(f"{brain_base}/v1/web_search/config", method=request.method, timeout=3.0)

    @app.route("/api/brain/cloud_llm", methods=["GET", "POST"])
    def brain_cloud_llm_direct() -> Response:
        return _forward_direct(f"{brain_base}/v1/cloud_llm/config", method=request.method, timeout=5.0)

    @app.route("/api/brain/cloud_llm/test", methods=["POST"])
    def brain_cloud_llm_test_direct() -> Response:
        return _forward_direct(f"{brain_base}/v1/cloud_llm/test", method="POST", timeout=18.0)

    @app.route("/api/agent/policy", methods=["GET", "POST"])
    def agent_policy_direct() -> Response:
        if request.method == "POST":
            # Forward to Orin bridge if online so both bridge and Brain stay synced, else direct Brain
            online, r_url, _ = _maybe_discover_and_probe()
            if online and r_url:
                return _forward_direct(f"{r_url.rstrip('/')}/api/agent/policy", method="POST", timeout=3.0)
        return _forward_direct(f"{brain_base}/v1/agent/policy", method=request.method, timeout=3.0)

    @app.route("/api/agent/cancel", methods=["POST"])
    def agent_cancel_direct() -> Response:
        online, r_url, _ = _maybe_discover_and_probe()
        if online and r_url:
            return _forward_direct(f"{r_url.rstrip('/')}/api/agent/cancel", method="POST", timeout=3.0)
        return _forward_direct(f"{brain_base}/v1/agent/cancel", method="POST", timeout=3.0)

    @app.route("/api/agent/tasks", methods=["GET"])
    @app.route("/api/agent/tasks/recent", methods=["GET"])
    def agent_tasks_recent_direct() -> Response:
        return _forward_direct(f"{brain_base}/v1/agent/tasks/recent", method="GET", timeout=3.0)

    @app.route("/api/agent/tools", methods=["GET"])
    def agent_tools_direct() -> Response:
        return _forward_direct(f"{brain_base}/v1/agent/tools", method="GET", timeout=3.0)

    # ------------------------------------------------------------------
    # Async 4090 Offline Loop-Closure Refinement
    # ------------------------------------------------------------------

    def _run_refine_job(job_id: str, bag_path: Path, out_dir: Path, out_name: str) -> None:
        try:
            refine_fn = _load_refine_bag_fn(project_root)
            metrics = refine_fn(bag_path, out_dir, map_name=out_name)
            with refine_lock:
                job = refine_jobs[job_id]
                job["status"] = "done"
                job["finished_ts"] = time.time()
                job["metrics"] = metrics
        except Exception as exc:
            with refine_lock:
                job = refine_jobs[job_id]
                job["status"] = "failed"
                job["finished_ts"] = time.time()
                job["error"] = str(exc)

    @app.route("/api/mapping/bag/refine", methods=["POST"])
    def start_bag_refine() -> tuple[Response, int]:
        payload = request.get_json(silent=True) or {}
        bag_name = str(payload.get("bag_name") or "").strip()
        if not _is_safe_segment(bag_name):
            return jsonify({"ok": False, "detail": "invalid bag_name"}), 400
        bag_path = (resolved_bags / bag_name).resolve()
        try:
            bag_path.relative_to(resolved_bags.resolve())
        except ValueError:
            return jsonify({"ok": False, "detail": "invalid bag_name path"}), 400
        if not (bag_path / "metadata.yaml").is_file():
            return jsonify({"ok": False, "detail": f"bag not found: {bag_name}"}), 404

        req_out = str(payload.get("output_name") or "").strip()
        if req_out:
            if not _is_safe_segment(req_out):
                return jsonify({"ok": False, "detail": "invalid output_name"}), 400
            out_name = req_out
        else:
            out_name = f"{bag_name}_refined"
        if (resolved_maps / out_name).exists():
            out_name = f"{out_name}_{time.strftime('%H%M%S')}"
        out_dir = (resolved_maps / out_name).resolve()

        job_id = uuid.uuid4().hex[:12]
        job_rec: Dict[str, Any] = {
            "job_id": job_id,
            "status": "running",
            "bag_name": bag_name,
            "output_name": out_name,
            "output_dir": str(out_dir),
            "started_ts": time.time(),
            "finished_ts": None,
            "error": "",
            "metrics": None,
        }
        with refine_lock:
            refine_jobs[job_id] = job_rec
            refine_order.append(job_id)
        t = threading.Thread(
            target=_run_refine_job,
            args=(job_id, bag_path, out_dir, out_name),
            name=f"bag-refine-{job_id}",
            daemon=True,
        )
        t.start()
        return (
            jsonify(
                {
                    "ok": True,
                    "job_id": job_id,
                    "status": "running",
                    "bag_name": bag_name,
                    "output_name": out_name,
                }
            ),
            202,
        )

    @app.route("/api/mapping/bag/refine/status", methods=["GET"])
    def get_bag_refine_status() -> tuple[Response, int]:
        req_id = str(request.args.get("job_id") or "").strip()
        with refine_lock:
            if req_id:
                job = refine_jobs.get(req_id)
                if job is None:
                    return jsonify({"ok": False, "detail": "job_id not found"}), 404
                return jsonify({"ok": True, "job": dict(job)}), 200
            jobs = [dict(refine_jobs[jid]) for jid in reversed(refine_order) if jid in refine_jobs]
            latest = jobs[0] if jobs else None
            return jsonify({"ok": True, "job": latest, "jobs": jobs[:10]}), 200

    # ------------------------------------------------------------------
    # MJPEG 1-to-N Fan-Out Camera Stream
    # ------------------------------------------------------------------

    @app.route("/api/vision/mjpeg", methods=["GET"])
    def stream_vision_mjpeg_hub() -> Any:
        source = str(request.args.get("source") or "rgb_front").strip()
        if not _is_safe_segment(source):
            return jsonify({"detail": "invalid source"}), 400
        raw_fps = str(request.args.get("fps") or "6").strip()
        try:
            fps_val = max(1, min(30, int(float(raw_fps))))
        except (TypeError, ValueError):
            fps_val = 6
        online, r_url, _ = _maybe_discover_and_probe()
        if not online or not r_url:
            return _offline_error_response(r_url)
        key = f"vision:{source}:{fps_val}"
        upstream_path = f"/api/vision/mjpeg?source={source}&fps={fps_val}"
        with mjpeg_lock:
            ch = mjpeg_channels.get(key)
            if ch is None:
                ch = _MjpegChannel(
                    cam=key,
                    url_fn=_current_robot_mjpeg_url,
                    session=session,
                    upstream_path=upstream_path,
                )
                mjpeg_channels[key] = ch
        return Response(
            stream_with_context(ch.iter_client_frames()),
            mimetype="multipart/x-mixed-replace; boundary=frame",
            headers={"Cache-Control": "no-store, no-cache, must-revalidate, max-age=0"},
        )

    @app.route("/api/vision/yolo_boxes", methods=["GET"])
    def get_vision_yolo_boxes_gateway() -> Response:
        source = str(request.args.get("source") or "rgb_front").strip() or "rgb_front"
        if not _is_safe_segment(source):
            return _apply_no_store(jsonify({"ok": False, "source": source, "reason": "invalid_source", "stale": True, "detections": []}))
        try:
            conf_thresh = max(0.10, min(0.90, float(request.args.get("conf_thresh") or 0.28)))
        except (TypeError, ValueError):
            conf_thresh = 0.28
        cache_key = f"{source}:{conf_thresh:.2f}"
        max_frame_age_ms = 2500.0
        now_wall = time.time()

        with yolo_box_lock:
            cam_lock = yolo_cam_locks.setdefault(source, threading.Lock())

        with cam_lock:
            image_b64 = ""
            frame_id = ""
            frame_ts = 0.0
            with mjpeg_lock:
                matching = [
                    ch
                    for k, ch in mjpeg_channels.items()
                    if k == source or k.startswith(f"vision:{source}:")
                ]
            for ch in matching:
                jpg, fseq, fts = ch.latest_frame_with_ts()
                if jpg:
                    image_b64 = base64.b64encode(jpg).decode("ascii")
                    frame_ts = float(fts or 0.0)
                    frame_id = f"{source}_{int(fseq)}"
                    break

            online, r_url, _ = _maybe_discover_and_probe()
            if not image_b64 and online and r_url:
                try:
                    r = session.get(f"{r_url.rstrip('/')}/api/vision/latest", params={"source": source}, timeout=1.5)
                    if r.status_code == 200:
                        payload_j = r.json()
                        if payload_j.get("available") and payload_j.get("image_b64"):
                            image_b64 = str(payload_j["image_b64"])
                            frame_ts = float(payload_j.get("timestamp_s") or now_wall)
                            frame_id = str(payload_j.get("frame_id") or f"{source}_{int(frame_ts * 1000)}")
                except Exception:
                    pass
            if not image_b64:
                try:
                    with _get_offline_app().test_client() as client:
                        resp = client.get(f"/api/vision/latest?source={source}")
                        if resp.status_code == 200:
                            payload_j = json.loads(resp.get_data(as_text=True))
                            if payload_j.get("available") and payload_j.get("image_b64"):
                                image_b64 = str(payload_j["image_b64"])
                                frame_ts = float(payload_j.get("timestamp_s") or now_wall)
                                frame_id = str(payload_j.get("frame_id") or f"{source}_{int(frame_ts * 1000)}")
                except Exception:
                    pass

            frame_age_ms = round(max(0.0, (now_wall - frame_ts) * 1000.0), 1) if frame_ts > 0.0 else None
            if not image_b64 or (frame_age_ms is not None and frame_age_ms > max_frame_age_ms):
                with yolo_box_lock:
                    yolo_box_cache.pop(cache_key, None)
                return _apply_no_store(
                    jsonify(
                        {
                            "ok": False,
                            "source": source,
                            "reason": "camera_stale_or_offline" if image_b64 else "no_frame",
                            "stale": True,
                            "time_synced": False,
                            "frame_id": frame_id,
                            "frame_timestamp_s": round(frame_ts, 3) if frame_ts > 0.0 else None,
                            "frame_age_ms": frame_age_ms,
                            "detections": [],
                        }
                    )
                )

            now_m = time.monotonic()
            with yolo_box_lock:
                hit = yolo_box_cache.get(cache_key)
                if hit is not None and (now_m - hit[0]) <= 0.35 and hit[1].get("frame_id") == frame_id:
                    return _apply_no_store(jsonify({**hit[1], "frame_age_ms": frame_age_ms, "cached": True}))

            try:
                from scene_graph_3d._lexicon import get_default_live_yolo_prompts

                prompts = get_default_live_yolo_prompts()
            except Exception:
                prompts = [
                    "person", "chair", "desk", "door", "cart", "robotic arm",
                    "quadruped robot", "humanoid robot", "monitor", "drone", "box", "obstacle",
                ]
            t0 = time.perf_counter()
            try:
                det_resp = session.post(
                    f"{vision_base}/v1/detect",
                    json={
                        "image_b64": image_b64,
                        "prompts": prompts,
                        "conf_thresh": conf_thresh,
                        "max_detections": 15,
                        "return_polygon": False,
                    },
                    timeout=2.5,
                )
                if det_resp.status_code != 200:
                    return _apply_no_store(
                        jsonify(
                            {
                                "ok": False,
                                "source": source,
                                "reason": f"vision_http_{det_resp.status_code}",
                                "stale": False,
                                "frame_id": frame_id,
                                "frame_timestamp_s": round(frame_ts, 3) if frame_ts > 0.0 else None,
                                "frame_age_ms": frame_age_ms,
                                "detections": [],
                            }
                        )
                    )
                det_json = det_resp.json()
            except requests.RequestException as exc:
                return _apply_no_store(
                    jsonify(
                        {
                            "ok": False,
                            "source": source,
                            "reason": "vision_unreachable",
                            "detail": str(exc),
                            "stale": False,
                            "frame_id": frame_id,
                            "frame_timestamp_s": round(frame_ts, 3) if frame_ts > 0.0 else None,
                            "frame_age_ms": frame_age_ms,
                            "detections": [],
                        }
                    )
                )

            boxes = []
            for det in det_json.get("detections") or []:
                if not isinstance(det, dict):
                    continue
                raw_box = det.get("bbox_xyxy") or []
                if not isinstance(raw_box, (list, tuple)) or len(raw_box) < 4:
                    continue
                conf_val = det.get("conf")
                if conf_val is None:
                    conf_val = det.get("confidence", 0.0)
                boxes.append(
                    {
                        "label": str(det.get("label") or ""),
                        "canonical_label": str(det.get("canonical_label") or det.get("label") or ""),
                        "conf": round(float(conf_val or 0.0), 4),
                        "bbox_xyxy": [round(float(v), 1) for v in raw_box[:4]],
                    }
                )
            out = {
                "ok": True,
                "source": source,
                "frame_id": frame_id,
                "frame_timestamp_s": round(frame_ts, 3) if frame_ts > 0.0 else None,
                "frame_age_ms": frame_age_ms,
                "stale": False,
                "time_synced": True,
                "image_width": int(det_json.get("image_width") or 640),
                "image_height": int(det_json.get("image_height") or 480),
                "detections": boxes,
                "latency_ms": round((time.perf_counter() - t0) * 1000.0, 1),
                "ts": round(time.time(), 3),
            }
            with yolo_box_lock:
                yolo_box_cache[cache_key] = (time.monotonic(), out)
            return _apply_no_store(jsonify(out))

    @app.route("/api/camera/<cam>.mjpg", methods=["GET"])
    def stream_camera_hub(cam: str) -> Response:
        if not _is_safe_segment(cam):
            return jsonify({"detail": "invalid camera"}), 400  # type: ignore[return-value]
        online, r_url, _ = _maybe_discover_and_probe()
        if not online or not r_url:
            return _offline_error_response(r_url)  # type: ignore[return-value]
        with mjpeg_lock:
            ch = mjpeg_channels.get(cam)
            if ch is None:
                ch = _MjpegChannel(
                    cam=cam,
                    url_fn=_current_robot_mjpeg_url,
                    session=session,
                )
                mjpeg_channels[cam] = ch
        return Response(
            stream_with_context(ch.iter_client_frames()),
            mimetype="multipart/x-mixed-replace; boundary=frame",
            headers={"Cache-Control": "no-store, no-cache, must-revalidate, max-age=0"},
        )

    # ------------------------------------------------------------------
    # Coalesced High-Frequency Telemetry & Maps
    # ------------------------------------------------------------------

    def _handle_coalesced_or_offline(
        path: str,
        ttl_s: float,
        *,
        stale_grace_s: float = 0.0,
        timeout: Any = (2.0, 5.0),
    ) -> Response:
        qs = request.query_string.decode("utf-8", errors="replace")
        ck_qs = _canonical_cache_qs(qs)
        if path == "/api/status":
            with state_lock:
                direct_url = str(state["robot_url"] or "")
            if direct_url:
                ck = f"{path}?{ck_qs}"
                body, code, ctype, r_headers, err = _coalesced_get(
                    ck,
                    path,
                    ttl_s,
                    robot_base=direct_url,
                    query_string=qs,
                    timeout=timeout,
                    stale_grace_s=stale_grace_s,
                )
                if body is not None and code < 500:
                    if "application/json" in ctype.lower():
                        try:
                            parsed = json.loads(body.decode("utf-8"))
                            aug = _augment_status_payload(
                                parsed,
                                robot_online=True,
                                robot_target=direct_url,
                                offline_reason="",
                            )
                            return Response(json.dumps(aug), status=code, mimetype="application/json")
                        except Exception:
                            pass
                    return Response(body, status=code, headers=r_headers or None, mimetype=ctype.split(";")[0])
        online, r_url, reason = _maybe_discover_and_probe()
        if online and r_url:
            ck = f"{path}?{ck_qs}"
            body, code, ctype, r_headers, err = _coalesced_get(
                ck,
                path,
                ttl_s,
                robot_base=r_url,
                query_string=qs,
                timeout=timeout,
                stale_grace_s=stale_grace_s,
            )
            if body is not None and code < 500:
                if path == "/api/status" and "application/json" in ctype.lower():
                    try:
                        parsed = json.loads(body.decode("utf-8"))
                        aug = _augment_status_payload(
                            parsed,
                            robot_online=True,
                            robot_target=r_url,
                            offline_reason="",
                        )
                        return Response(json.dumps(aug), status=code, mimetype="application/json")
                    except Exception:
                        pass
                return Response(body, status=code, headers=r_headers or None, mimetype=ctype.split(";")[0])
            reason = err or f"http_{code}"

        # Offline fallback via standalone bridge
        target = f"{path}?{qs}" if qs else path
        with _get_offline_app().test_client() as client:
            resp = client.get(target)
        if path == "/api/status":
            try:
                parsed = json.loads(resp.get_data(as_text=True))
            except Exception:
                parsed = {}
            brain_st = _probe_brain_status()
            aug = _augment_status_payload(
                parsed,
                robot_online=False,
                robot_target=r_url,
                offline_reason=reason,
                brain_online=bool(brain_st.get("healthy")),
            )
            aug["brain_mode"] = brain_st.get("mode", "unreachable")
            aug["brain_degraded"] = bool(brain_st.get("degraded") or not brain_st.get("healthy"))
            aug["brain_degraded_reason"] = brain_st.get("degraded_reason", "")
            aug["brain_link_state"] = (
                "ONLINE"
                if brain_st.get("healthy")
                else ("DEGRADED" if brain_st.get("reachable") else "OFFLINE")
            )
            return Response(json.dumps(aug), status=200, mimetype="application/json")
        return Response(resp.get_data(), status=resp.status_code, headers=_filter_headers(resp.headers))

    @app.route("/api/status", methods=["GET"])
    def proxy_status() -> Response:
        return _handle_coalesced_or_offline("/api/status", 0.40, stale_grace_s=2.5, timeout=(1.8, 4.0))

    @app.route("/api/slam/monitor", methods=["GET"])
    @app.route("/api/slam/status", methods=["GET"])
    def proxy_slam_monitor() -> Response:
        return _handle_coalesced_or_offline(request.path, 0.70, stale_grace_s=4.0, timeout=(2.0, 4.5))

    @app.route("/api/slam/pointcloud.bin", methods=["GET"])
    @app.route("/api/slam/pointcloud", methods=["GET"])
    def proxy_slam_pointcloud() -> Response:
        return _handle_coalesced_or_offline(request.path, 0.85, stale_grace_s=5.0, timeout=(2.0, 5.5))

    @app.route("/api/slam/grid.png", methods=["GET"])
    def proxy_slam_grid_png() -> Response:
        return _handle_coalesced_or_offline("/api/slam/grid.png", 1.50, stale_grace_s=8.0, timeout=(2.0, 5.5))

    @app.route("/api/slam/costmap.png", methods=["GET"])
    def proxy_slam_costmap_root_png() -> Response:
        return _handle_coalesced_or_offline("/api/slam/costmap.png", 1.20, stale_grace_s=6.0, timeout=(2.0, 5.5))

    @app.route("/api/slam/costmap/<layer>.png", methods=["GET"])
    def proxy_slam_costmap_png(layer: str) -> Response:
        return _handle_coalesced_or_offline(f"/api/slam/costmap/{layer}.png", 1.20, stale_grace_s=6.0, timeout=(2.0, 5.5))

    @app.route("/api/mapping/maps", methods=["GET"])
    @app.route("/api/slam/maps", methods=["GET"])
    def proxy_slam_maps() -> Response:
        return _handle_coalesced_or_offline(request.path, 1.50, stale_grace_s=6.0)

    @app.route("/api/mapping/bags", methods=["GET"])
    @app.route("/api/slam/bags", methods=["GET"])
    def proxy_slam_bags() -> Response:
        return _handle_coalesced_or_offline(request.path, 1.50, stale_grace_s=6.0)

    # ------------------------------------------------------------------
    # Catch-All Transparent Proxy & Offline Control Guard
    # ------------------------------------------------------------------

    @app.route("/api/<path:subpath>", methods=["GET", "POST", "PUT", "PATCH", "DELETE"])
    def proxy_api_catchall(subpath: str) -> Any:
        api_path = f"/api/{subpath.lstrip('/')}"
        qs = request.query_string.decode("utf-8", errors="replace")
        if request.method != "GET" and (
            api_path.startswith("/api/mapping/")
            or api_path.startswith("/api/maps/")
            or api_path.startswith("/api/scene")
        ):
            _clear_gateway_cache()

        online, r_url, _ = _maybe_discover_and_probe()
        is_ctrl = _is_robot_control_mutation(api_path, request.method)

        if is_ctrl and not r_url:
            return _offline_error_response(r_url)

        fwd_headers = _filter_headers(request.headers)
        trace_id = str(fwd_headers.get("X-Trace-Id") or fwd_headers.get("x-trace-id") or "").strip()
        if not trace_id and api_path in {"/api/interact", "/api/interact/stream", "/api/audio/interact", "/api/command"}:
            trace_id = f"tr_{uuid.uuid4().hex[:12]}"
        if trace_id:
            fwd_headers["X-Trace-Id"] = trace_id
        # Control mutations (pause/estop/nav/teleop) always attempt direct forward when r_url is known,
        # so a transient background-poll timeout never locks out emergency/navigation controls.
        if (online or is_ctrl) and r_url:
            full_url = f"{r_url.rstrip('/')}{api_path}"
            if qs:
                full_url = f"{full_url}?{qs}"
            is_stream = api_path in _STREAMING_PATHS
            try:
                proxy_timeout: Any = (3.0, 90.0) if (is_stream or _is_slow_rpc(api_path)) else ((2.5, 8.0) if is_ctrl else (2.5, 10.0))
                req_data = request.get_data() if request.method != "GET" else None
                resp = session.request(
                    method=request.method,
                    url=full_url,
                    headers=fwd_headers,
                    data=req_data,
                    timeout=proxy_timeout,
                    stream=is_stream,
                )
                if resp.status_code < 500:
                    _mark_online(r_url)
                out_headers = _filter_headers(resp.headers)
                if trace_id:
                    out_headers["X-Trace-Id"] = trace_id
                if is_stream:

                    def _iter_and_close() -> Iterator[bytes]:
                        try:
                            for chunk in resp.iter_content(chunk_size=1024):
                                if chunk:
                                    yield chunk
                        finally:
                            resp.close()

                    return Response(
                        stream_with_context(_iter_and_close()),
                        status=resp.status_code,
                        headers=out_headers,
                    )
                return Response(resp.content, status=resp.status_code, headers=out_headers)
            except requests.Timeout as exc:
                _mark_offline(f"upstream_timeout:{type(exc).__name__}", force=False)
                return (
                    jsonify(
                        {
                            "ok": False,
                            "success": False,
                            "error": "upstream_timeout",
                            "detail": str(exc),
                        }
                    ),
                    504,
                )
            except requests.RequestException as exc:
                _mark_offline(f"upstream_error:{type(exc).__name__}", force=is_ctrl)
                if is_ctrl or request.method != "GET":
                    return _offline_error_response(r_url)

        if _is_robot_control_mutation(api_path, request.method):
            return _offline_error_response(r_url)

        target = f"{api_path}?{qs}" if qs else api_path
        with _get_offline_app().test_client() as client:
            resp = client.open(
                target,
                method=request.method,
                headers=fwd_headers,
                data=request.get_data() if request.method != "GET" else None,
                content_type=request.content_type,
            )
        off_headers = _filter_headers(resp.headers)
        if trace_id:
            off_headers["X-Trace-Id"] = trace_id
        return Response(resp.get_data(), status=resp.status_code, headers=off_headers)

    return app


def main() -> None:
    host = os.environ.get("GATEWAY_HOST", "0.0.0.0")
    port = int(os.environ.get("GATEWAY_PORT", os.environ.get("WEB_CONSOLE_PORT", "8090")))
    robot_url = os.environ.get("ROBOT_CONSOLE_URL", "").strip()
    brain_url = os.environ.get("BRAIN_SERVER_URL", "http://127.0.0.1:8100").strip()
    speech_url = (
        os.environ.get("SPEECH_SERVER_URL")
        or os.environ.get("SPEECH_SERVICE_URL")
        or "http://127.0.0.1:8115"
    ).strip()
    vision_url = (
        os.environ.get("VISION_DETECTOR_URL")
        or os.environ.get("X2_VISION_URL")
        or "http://127.0.0.1:8120"
    ).strip()
    console_port = int(os.environ.get("ROBOT_CONSOLE_PORT", "8090"))
    app = create_gateway_app(
        robot_url=robot_url,
        brain_url=brain_url,
        speech_url=speech_url,
        vision_url=vision_url,
        console_port=console_port,
    )
    app.config["GATEWAY_PORT"] = port
    try:
        from waitress import serve  # type: ignore

        serve(app, host=host, port=port, threads=24)
    except ImportError:
        app.run(host=host, port=port, threaded=True, use_reloader=False)


if __name__ == "__main__":
    main()
