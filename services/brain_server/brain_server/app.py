"""FastAPI Brain Server exposing health, multimodal/audio interaction, RAG hot-reload, and vision sampler."""

from __future__ import annotations

import asyncio
from contextlib import asynccontextmanager
import json
import logging
import os
from pathlib import Path
import hashlib
import sys
import yaml
import re
import time
import uuid
from typing import Any, AsyncIterator, Dict, List, Optional

import httpx
from fastapi import FastAPI, File, Form, HTTPException, Request, UploadFile
from fastapi.responses import Response, StreamingResponse
from pydantic import BaseModel, Field
from starlette.concurrency import run_in_threadpool

from .action_catalog import PROJECT_ROOT

_SERVICES_DIR = PROJECT_ROOT / "services"
if _SERVICES_DIR.is_dir() and str(_SERVICES_DIR) not in sys.path:
    sys.path.insert(0, str(_SERVICES_DIR))

try:
    from services.observability import emit_trace_event, get_recent_trace_events, new_trace_id  # type: ignore
except ImportError:
    from observability import emit_trace_event, get_recent_trace_events, new_trace_id  # type: ignore

from .adapters.openai_stream import call_openai_stream
from .adapters.prompt_builder import get_readonly_prompt_protocol
from .agent import (
    AutonomyPolicyState,
    EmbodiedMcpClient,
    ReActOrchestrator,
    WorkingMemoryStore,
)
from .prompt_config import get_prompt_config, reset_prompt_config, save_prompt_config
from .action_tags import StreamingActionTagFilter, extract_action_tags
from .factory import BrainAdapterManager
from .schemas import BrainRequest, BrainResponse, PrivacyPolicy, VisionFrame
from .tts_normalizer import (
    StreamingSentenceBuffer,
    get_tts_style_state,
    load_tts_config,
    normalize_text_for_tts,
    split_sentences_for_tts,
    update_tts_style_config,
)
from .cloud_llm_config import get_cloud_llm_config, update_cloud_llm_config
from .vision_locator import locate_object_via_services
from .vision_sampler import DynamicVisionSampler, MULTIVIEW_QUERY_KEYWORDS, VISUAL_QUERY_KEYWORDS
from .web_tools import get_web_search_config, update_web_search_config

_LOGGER = logging.getLogger("brain_server")
_SHARED_HTTP_CLIENT: Optional[httpx.AsyncClient] = None
_SHARED_HTTP_LOOP_ID: int = 0


def _get_http_client() -> httpx.AsyncClient:
    global _SHARED_HTTP_CLIENT, _SHARED_HTTP_LOOP_ID
    loop_id = id(asyncio.get_running_loop())
    if _SHARED_HTTP_CLIENT is None or _SHARED_HTTP_CLIENT.is_closed or _SHARED_HTTP_LOOP_ID != loop_id:
        _SHARED_HTTP_CLIENT = httpx.AsyncClient(
            trust_env=False,
            timeout=60.0,
            limits=httpx.Limits(max_connections=30, max_keepalive_connections=15),
        )
        _SHARED_HTTP_LOOP_ID = loop_id
    return _SHARED_HTTP_CLIENT


@asynccontextmanager
async def _lifespan(_app: FastAPI):
    global _SHARED_HTTP_CLIENT
    try:
        yield
    finally:
        if _SHARED_HTTP_CLIENT is not None and not _SHARED_HTTP_CLIENT.is_closed:
            try:
                await _SHARED_HTTP_CLIENT.aclose()
            except Exception:
                pass
        _SHARED_HTTP_CLIENT = None
        for name in ("local_omni", "cloud_api"):
            adp = manager.adapters.get(name)
            if adp is not None and hasattr(adp, "aclose"):
                try:
                    await adp.aclose()
                except Exception:
                    pass


app = FastAPI(title="AgiBot Lingxi X2 Tour Guide Brain Server", version="0.2.0", lifespan=_lifespan)
manager = BrainAdapterManager()
if os.environ.get("BRAIN_BACKEND") in manager.adapters:
    manager.switch_backend(os.environ["BRAIN_BACKEND"])
vision_sampler = DynamicVisionSampler(baseline_fps=1.0)
_latest_vision_frame: Optional[VisionFrame] = None
_latest_robot_telemetry: Dict[str, Any] = {}
_latest_robot_telemetry_ts: float = 0.0
_robot_network_info: Dict[str, Any] = {"robot_ip": "", "last_seen_ts": 0.0}
_vision_detector_health_cache: Dict[str, Any] = {"ts": 0.0, "data": None}
_scene_sync_meta: Dict[str, Any] = {
    "scene_id": "",
    "scene_rev": "",
    "devices_count": 0,
    "updated_ts": 0.0,
    "stale": False,
    "robot_scene_rev": "",
}


def _build_agent_runtime() -> tuple[AutonomyPolicyState, WorkingMemoryStore, EmbodiedMcpClient, ReActOrchestrator]:
    policy = AutonomyPolicyState()
    memory = WorkingMemoryStore()
    mcp_url = os.environ.get("ROBOT_MCP_URL", "").strip()
    runtime = None
    if not mcp_url:
        try:
            from robot_mcp.adapters.x2_adapter import AgiBotX2Adapter
            from robot_mcp.policy_gate import SafetyPolicyGate
            from robot_mcp.schemas import parse_autonomy_level
            from robot_mcp.server import RobotMcpRuntime
        except ImportError:
            from services.robot_mcp.adapters.x2_adapter import AgiBotX2Adapter
            from services.robot_mcp.policy_gate import SafetyPolicyGate
            from services.robot_mcp.schemas import parse_autonomy_level
            from services.robot_mcp.server import RobotMcpRuntime

        def _resolve_live_locator_url() -> str:
            loc = str(_latest_robot_telemetry.get("locator_url") or "").strip().rstrip("/")
            if loc:
                return loc
            rip = str(_robot_network_info.get("robot_ip") or "").strip()
            if rip:
                return f"http://{rip}:8095"
            return os.environ.get("ONBOARD_LOCATOR_URL", "http://127.0.0.1:8095").strip().rstrip("/")

        gate = SafetyPolicyGate(autonomy_level=parse_autonomy_level(policy.get_state()["autonomy_level"]))
        adapter = AgiBotX2Adapter(
            console_url=os.environ.get("ROBOT_CONSOLE_URL", "http://127.0.0.1:8090"),
            locator_url=os.environ.get("ONBOARD_LOCATOR_URL", "http://127.0.0.1:8095"),
            locator_url_resolver=_resolve_live_locator_url,
            rag_engine=manager.rag_engine,
        )
        runtime = RobotMcpRuntime(adapter=adapter, policy_gate=gate)
    mcp_client = EmbodiedMcpClient(runtime=runtime, mcp_url=mcp_url)

    async def _llm_step(messages: List[Dict[str, Any]], openai_tools: List[Dict[str, Any]]) -> Dict[str, Any]:
        adapter = manager.adapters.get(manager.active_backend)
        if adapter is None:
            return {"content": "", "tool_calls": []}
        if hasattr(adapter, "get_stream_params"):
            base_url, prof, api_key, extra_headers, timeout_s = adapter.get_stream_params()
            if not base_url or not api_key or not prof.get("model_id"):
                return {"content": "", "tool_calls": []}
            out = await call_openai_stream(
                endpoint_url=base_url,
                prof=prof,
                messages=messages,
                scene_graph=getattr(manager.rag_engine, "scene_graph", None),
                include_tools=bool(openai_tools),
                tools_override=openai_tools,
                http_client=adapter._get_http_client(),
                api_key=api_key,
                extra_headers=extra_headers,
                timeout_s=timeout_s,
                is_cloud_api=True,
            )
            return {"content": str(out.get("content") or ""), "tool_calls": list(out.get("tool_calls") or [])}
        if not hasattr(adapter, "profiles") or not hasattr(adapter, "_probe_endpoint"):
            return {"content": "", "tool_calls": []}
        prof = adapter.profiles.get(getattr(adapter, "active_profile", ""), {})
        endpoint = adapter._effective_endpoint(prof)
        if not await adapter._probe_endpoint(endpoint):
            return {"content": "", "tool_calls": []}
        out = await call_openai_stream(
            endpoint_url=endpoint,
            prof=prof,
            messages=messages,
            scene_graph=getattr(manager.rag_engine, "scene_graph", None),
            include_tools=bool(openai_tools),
            tools_override=openai_tools,
            http_client=adapter._get_http_client(),
        )
        return {"content": str(out.get("content") or ""), "tool_calls": list(out.get("tool_calls") or [])}

    orch = ReActOrchestrator(
        mcp_client=mcp_client,
        working_memory=memory,
        policy_state=policy,
        max_steps=8,
        llm_step_fn=_llm_step,
        scene_graph_getter=lambda: getattr(manager.rag_engine, "scene_graph", None),
    )
    return policy, memory, mcp_client, orch


agent_policy_state, agent_working_memory, agent_mcp_client, agent_orchestrator = _build_agent_runtime()


def _compute_local_scene_rev() -> Dict[str, Any]:
    sg = getattr(manager.rag_engine, "scene_graph", None)
    sg_path = getattr(manager.rag_engine, "scene_graph_path", None)
    sid = str(getattr(sg, "scene_id", "") or "")
    devs = len(getattr(sg, "devices", {}) or {})
    rev = ""
    if isinstance(sg_path, Path) and sg_path.is_file():
        try:
            rev = hashlib.sha256(sg_path.read_bytes()).hexdigest()[:12]
        except OSError:
            rev = ""
    return {"scene_id": sid, "scene_rev": rev, "devices_count": devs}

_VISUAL_QUERY_KEYWORDS = VISUAL_QUERY_KEYWORDS


def _is_meaningful_asr_transcript(text: str) -> bool:
    """Filter out bare punctuation or single-ASCII-letter SenseVoice noise artifacts."""
    cleaned = (text or "").strip()
    if not cleaned:
        return False
    if re.search(r"[\u4e00-\u9fff]", cleaned):
        return True
    latin_digits = re.findall(r"[A-Za-z0-9]+", cleaned)
    return any(len(tok) >= 2 for tok in latin_digits)


def _resolve_robot_telemetry(req_telemetry: Optional[Dict[str, Any]], now_ts: float) -> Dict[str, Any]:
    merged: Dict[str, Any] = {}
    if _latest_robot_telemetry and (now_ts - _latest_robot_telemetry_ts) <= 30.0:
        merged.update(_latest_robot_telemetry)
    if isinstance(req_telemetry, dict) and req_telemetry:
        merged.update({k: v for k, v in req_telemetry.items() if v is not None})
    return merged


def _parse_optional_bool_str(raw: Any) -> Optional[bool]:
    if raw is None or isinstance(raw, bool):
        return raw if isinstance(raw, bool) else None
    val = str(raw).strip().lower()
    if val in ("", "auto", "none", "null"):
        return None
    if val in ("1", "true", "yes", "on"):
        return True
    if val in ("0", "false", "no", "off"):
        return False
    return None


def _resolve_interaction_frames(
    now_ts: float,
    attach_recent_frames: Optional[bool],
    query_text: str,
    reason: str,
) -> tuple[List[VisionFrame], bool]:
    q = str(query_text or "")
    needs_multiview = any(k in q for k in MULTIVIEW_QUERY_KEYWORDS)
    is_visual = needs_multiview or any(k in q for k in _VISUAL_QUERY_KEYWORDS)
    multiview = vision_sampler.get_multiview_keyframes(now_ts, is_visual_query=is_visual)
    recent = multiview or vision_sampler.get_recent_keyframes(now_ts, limit=3)

    if attach_recent_frames is True:
        should_attach = bool(recent)
        max_views = 3
    else:
        # Both auto (None) and False only attach frames for visual/spatial queries, saving >1.5s VLM prefill
        should_attach = bool(recent) and is_visual
        max_views = 3 if needs_multiview else 1

    if should_attach or attach_recent_frames is True:
        vision_sampler.trigger_boost(now_ts, duration_s=8.0, reason=reason)
    if not should_attach or not recent:
        return [], bool(attach_recent_frames is True)
    return recent[:max_views], True


class InteractPayload(BaseModel):
    query_text: str
    room_id: str = ""
    poi_id: str = ""
    audience_level: str = "standard"
    session_id: str = "default"
    attach_recent_frames: Optional[bool] = None
    privacy_mode: Optional[str] = None
    explicit_raw_video_opt_in: bool = False
    enable_tts: bool = False
    enable_agent_loop: bool = False
    robot_telemetry: Optional[Dict[str, Any]] = None


class AgentPolicyPayload(BaseModel):
    autonomy_level: Optional[str] = None
    require_confirm_for_nav: Optional[bool] = None
    reason: str = "operator"


class AgentCancelPayload(BaseModel):
    task_id: str = ""
    reason: str = "operator_takeover"


class TtsSynthPayload(BaseModel):
    text: str
    stream: bool = True
    speed: Optional[float] = None
    mode: str = ""
    instruct_text: str = ""
    prompt_wav: str = ""


class TtsConfigUpdatePayload(BaseModel):
    preset_id: Optional[str] = None
    speed: Optional[float] = None
    mode: Optional[str] = None
    instruct_text: Optional[str] = None
    prompt_wav: Optional[str] = None


class VisionFramePayload(BaseModel):
    timestamp_s: Optional[float] = None
    frame_id: str
    width: int = 640
    height: int = 480
    is_hd: bool = False
    faces_blurred: bool = False
    image_b64: str = ""
    room_id: str = ""
    reason: str = "baseline"
    trigger_boost: bool = False
    camera_id: str = "rgb_front"
    batch_id: str = ""


class VisionConfigPayload(BaseModel):
    multiview_mode: str = Field(..., description="all_3 | front_only")


class SwitchBackendPayload(BaseModel):
    backend: str = Field(..., description="local_omni | cloud_api | offline_fallback")


class SwitchProfilePayload(BaseModel):
    profile: str = Field(
        ...,
        description="modular_bonsai_27b_medium | modular_bonsai_27b_nothink",
    )


class LocateObjectPayload(BaseModel):
    object_name: str = Field(..., description="Target object query, e.g. 灭火器 / chair")
    prompt_en: str = ""
    conf_thresh: float = 0.25
    image_b64: str = ""
    head_yaw_rad: Optional[float] = None


class WebSearchConfigPayload(BaseModel):
    enabled: Optional[bool] = None
    default_city: Optional[str] = None


async def _probe_vision_detector_cached(now_ts: float) -> Dict[str, Any]:
    detector_url = os.environ.get("VISION_DETECTOR_URL", "http://127.0.0.1:8120").strip().rstrip("/")
    cached = _vision_detector_health_cache.get("data")
    if isinstance(cached, dict) and (now_ts - float(_vision_detector_health_cache.get("ts") or 0.0)) < 10.0:
        return dict(cached)
    result: Dict[str, Any] = {"ready": False, "url": detector_url}
    if detector_url:
        try:
            client = _get_http_client()
            r = await client.get(f"{detector_url}/health", timeout=0.45)
            if r.status_code == 200:
                body = r.json()
                result = {
                    "ready": bool(body.get("ready")),
                    "healthy": bool(body.get("healthy")),
                    "url": detector_url,
                    "device": body.get("device"),
                    "vram_allocated_mb": body.get("vram_allocated_mb"),
                }
        except Exception as exc:
            result["error"] = str(exc)
    _vision_detector_health_cache["ts"] = now_ts
    _vision_detector_health_cache["data"] = result
    return dict(result)


_speech_health_cache: Dict[str, Any] = {"ts": 0.0, "data": None}


async def _probe_speech_service_cached(now_ts: float) -> Dict[str, Any]:
    speech_url = (
        os.environ.get("SPEECH_SERVER_URL")
        or os.environ.get("SPEECH_SERVICE_URL")
        or "http://127.0.0.1:8115"
    ).strip().rstrip("/")
    cached = _speech_health_cache.get("data")
    if isinstance(cached, dict) and (now_ts - float(_speech_health_cache.get("ts") or 0.0)) < 5.0:
        return dict(cached)
    result: Dict[str, Any] = {
        "ready": False,
        "asr_ready": False,
        "tts_ready": False,
        "url": speech_url,
    }
    if speech_url:
        try:
            client = _get_http_client()
            r = await client.get(f"{speech_url}/health", timeout=0.45)
            if r.status_code == 200:
                body = r.json()
                asr_r = bool(body.get("asr_ready"))
                tts_r = bool(body.get("tts_ready"))
                result = {
                    "ready": asr_r and tts_r,
                    "asr_ready": asr_r,
                    "tts_ready": tts_r,
                    "asr_engine": body.get("asr_engine", ""),
                    "url": speech_url,
                }
        except Exception as exc:
            result["error"] = str(exc)
    _speech_health_cache["ts"] = now_ts
    _speech_health_cache["data"] = result
    return dict(result)


@app.get("/health")
async def get_health() -> Dict[str, Any]:
    now_ts = time.time()
    h = await manager.health()
    data = h.to_dict()
    speech_st = await _probe_speech_service_cached(now_ts)
    vision_st = await _probe_vision_detector_cached(now_ts)
    data["vision_sampler"] = vision_sampler.stats(now_ts)
    data["vision_detector"] = vision_st
    data["speech"] = speech_st
    if h.healthy and speech_st.get("ready") and vision_st.get("ready"):
        data["service_status"] = "ready"
    elif h.healthy and speech_st.get("ready"):
        data["service_status"] = "ready_vision_degraded"
    elif h.healthy or h.degraded:
        data["service_status"] = "degraded"
    else:
        data["service_status"] = "unhealthy"
    wcfg = get_web_search_config()
    data["web_search_enabled"] = bool(wcfg["enabled"])
    data["default_weather_city"] = str(wcfg["default_city"])
    data["telemetry_age_s"] = round(now_ts - _latest_robot_telemetry_ts, 2) if _latest_robot_telemetry_ts > 0 else None
    last_seen = float(_robot_network_info.get("last_seen_ts") or 0.0)
    data["robot_ip"] = str(_robot_network_info.get("robot_ip") or "")
    data["robot_last_seen_s"] = round(now_ts - last_seen, 2) if last_seen > 0 else None
    data["available_backends"] = list(manager.adapters.keys())
    local_adapter = manager.adapters.get("local_omni")
    data["available_profiles"] = list(getattr(local_adapter, "profiles", {}).keys())
    ccfg = get_cloud_llm_config(include_secret=False)
    data["cloud_llm_configured"] = bool(ccfg.get("configured"))
    data["cloud_llm_model"] = str(ccfg.get("model_id") or "")
    data["cloud_llm_provider"] = str(ccfg.get("provider") or "")
    data["scene_sync"] = {**_compute_local_scene_rev(), **_scene_sync_meta}
    return data


def _with_prompt_protocol(state: Dict[str, Any]) -> Dict[str, Any]:
    return {**state, "tool_protocol": get_readonly_prompt_protocol()}


@app.get("/v1/prompt/config")
def get_system_prompt_config() -> Dict[str, Any]:
    return _with_prompt_protocol(get_prompt_config())


@app.post("/v1/prompt/config")
def post_system_prompt_config(payload: Dict[str, Any]) -> Dict[str, Any]:
    try:
        if set(payload) != {"sections"}:
            raise ValueError("只接受 sections；工具协议只读。")
        return _with_prompt_protocol(save_prompt_config(payload["sections"]))
    except ValueError as exc:
        raise HTTPException(400, str(exc)) from exc


@app.post("/v1/prompt/reset")
def post_system_prompt_reset() -> Dict[str, Any]:
    return _with_prompt_protocol(reset_prompt_config())


@app.get("/v1/web_search/config")
async def get_web_search_cfg() -> Dict[str, Any]:
    return get_web_search_config()


@app.post("/v1/web_search/config")
async def post_web_search_cfg(payload: WebSearchConfigPayload) -> Dict[str, Any]:
    return update_web_search_config(enabled=payload.enabled, default_city=payload.default_city)


@app.get("/v1/cloud_llm/config")
async def get_cloud_llm_cfg() -> Dict[str, Any]:
    return get_cloud_llm_config(include_secret=False)


@app.post("/v1/cloud_llm/config")
async def post_cloud_llm_cfg(payload: Dict[str, Any]) -> Dict[str, Any]:
    try:
        return update_cloud_llm_config(payload)
    except ValueError as exc:
        raise HTTPException(400, str(exc)) from exc


@app.post("/v1/cloud_llm/test")
async def post_cloud_llm_test(payload: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    adapter = manager.adapters.get("cloud_api")
    if adapter is None or not hasattr(adapter, "test_connection"):
        raise HTTPException(500, "cloud_api adapter unavailable")
    return await adapter.test_connection(override=payload)


@app.post("/v1/telemetry")
async def post_telemetry(payload: Dict[str, Any], request: Request) -> Dict[str, Any]:
    global _latest_robot_telemetry, _latest_robot_telemetry_ts
    now_ts = time.time()
    if isinstance(payload, dict):
        merged = dict(_latest_robot_telemetry) if (_latest_robot_telemetry and (now_ts - _latest_robot_telemetry_ts) <= 30.0) else {}
        merged.update({k: v for k, v in payload.items() if v is not None})
        if request.client and request.client.host:
            host_ip = str(request.client.host).strip()
            if host_ip and host_ip not in ("127.0.0.1", "::1", "localhost", "testclient"):
                _robot_network_info["robot_ip"] = host_ip
                _robot_network_info["last_seen_ts"] = now_ts
                if payload.get("locator_url") or merged.get("is_real_robot") or merged.get("backend") == "aimdk_x2_hal":
                    if not merged.get("locator_url"):
                        merged["locator_url"] = f"http://{host_ip}:8095"
        _latest_robot_telemetry = merged
        _latest_robot_telemetry_ts = now_ts
        r_rev = str(merged.get("scene_rev") or "").strip()
        if r_rev:
            local_info = _compute_local_scene_rev()
            _scene_sync_meta["robot_scene_rev"] = r_rev
            _scene_sync_meta["stale"] = bool(local_info["scene_rev"] and r_rev != local_info["scene_rev"])
    return {"ok": True, "updated_ts": round(_latest_robot_telemetry_ts, 3), "scene_stale": bool(_scene_sync_meta.get("stale"))}


@app.get("/v1/telemetry")
async def get_telemetry() -> Dict[str, Any]:
    now_ts = time.time()
    last_seen = float(_robot_network_info.get("last_seen_ts") or 0.0)
    return {
        "telemetry": dict(_latest_robot_telemetry),
        "age_s": round(now_ts - _latest_robot_telemetry_ts, 2) if _latest_robot_telemetry_ts > 0 else None,
        "robot_ip": str(_robot_network_info.get("robot_ip") or ""),
        "robot_last_seen_s": round(now_ts - last_seen, 2) if last_seen > 0 else None,
    }


def _build_tts_req_json(
    spoken: str,
    *,
    stream: bool,
    speed: Optional[float] = None,
    mode: str = "",
    instruct_text: str = "",
    prompt_wav: str = "",
) -> Dict[str, Any]:
    req_json: Dict[str, Any] = {"text": spoken, "stream": stream, "normalize": False}
    if speed is not None:
        req_json["speed"] = float(speed)
    if mode:
        req_json["mode"] = mode
    if instruct_text:
        req_json["instruct_text"] = instruct_text
    if prompt_wav:
        req_json["prompt_wav"] = prompt_wav
    return req_json


async def _synthesize_tts(
    text: str,
    stream: bool = True,
    normalize: bool = True,
    *,
    speed: Optional[float] = None,
    mode: str = "",
    instruct_text: str = "",
    prompt_wav: str = "",
) -> Dict[str, Any]:
    speech_url = os.environ.get("SPEECH_SERVER_URL", "http://127.0.0.1:8115").rstrip("/")
    spoken = normalize_text_for_tts(text) if normalize else text.strip()
    if not spoken:
        spoken = text.strip()
    req_json = _build_tts_req_json(
        spoken, stream=stream, speed=speed, mode=mode, instruct_text=instruct_text, prompt_wav=prompt_wav
    )
    client = _get_http_client()
    tr = await client.post(f"{speech_url}/tts", json=req_json, timeout=60.0)
    tr.raise_for_status()
    tdata = tr.json()
    return {
        "tts_audio_b64": str(tdata.get("wav_b64", "")),
        "tts_ttfa_ms": float(tdata.get("ttfa_ms", 0.0)),
        "total_tts_ms": float(tdata.get("total_tts_ms", tdata.get("ttfa_ms", 0.0))),
        "sample_rate": int(tdata.get("sample_rate", 24000)),
        "normalized_text": spoken,
        "speed": float(tdata.get("speed", speed if speed is not None else 1.05)),
        "tts_mode": str(tdata.get("tts_mode", mode or "")),
        "prompt_wav": str(tdata.get("prompt_wav", prompt_wav or "")),
    }


_DEFAULT_SYNTHESIZE_TTS_FN = _synthesize_tts


async def _synthesize_tts_stream(
    text: str,
    *,
    stream: bool = True,
    normalize: bool = True,
    speed: Optional[float] = None,
    mode: str = "",
    instruct_text: str = "",
    prompt_wav: str = "",
) -> AsyncIterator[Dict[str, Any]]:
    speech_url = os.environ.get("SPEECH_SERVER_URL", "http://127.0.0.1:8115").rstrip("/")
    spoken = normalize_text_for_tts(text) if normalize else text.strip()
    if not spoken:
        spoken = text.strip()
    req_json = _build_tts_req_json(
        spoken, stream=stream, speed=speed, mode=mode, instruct_text=instruct_text, prompt_wav=prompt_wav
    )
    client = _get_http_client()
    async with client.stream("POST", f"{speech_url}/tts/stream", json=req_json, timeout=120.0) as resp:
        resp.raise_for_status()
        async for line in resp.aiter_lines():
            if not line:
                continue
            item = json.loads(line)
            if isinstance(item, dict):
                yield item


async def _stream_brain_interact_ndjson(
    req: BrainRequest,
    frames: List[VisionFrame],
    enable_tts: bool,
    extra_final_fields: Optional[Dict[str, Any]] = None,
    t0_override: Optional[float] = None,
    enable_agent_loop: bool = False,
    trace_id: str = "",
) -> AsyncIterator[bytes]:
    t0 = t0_override if t0_override is not None else time.perf_counter()
    turn_id = f"turn_{uuid.uuid4().hex[:10]}"
    eff_trace_id = str(trace_id or "").strip() or new_trace_id("tr")
    emit_trace_event("brain_server", "interact_stream_start", trace_id=eff_trace_id, request_id=turn_id)
    cfg = load_tts_config()
    stream_cfg = dict(cfg.get("streaming") or {})
    sent_buf = StreamingSentenceBuffer(
        first_clause_min_chars=int(stream_cfg.get("first_clause_min_chars", 4)),
        first_clause_comma_chars=int(stream_cfg.get("first_clause_comma_chars", 8)),
        max_sentence_chars=int(stream_cfg.get("max_sentence_chars", 40)),
        subsequent_min_chars=int(stream_cfg.get("subsequent_min_chars", 6)),
    )
    max_chars = int(stream_cfg.get("max_sentence_chars", 42))

    sentence_q: "asyncio.Queue[Optional[str]]" = asyncio.Queue()
    out_q: "asyncio.Queue[Optional[Dict[str, Any]]]" = asyncio.Queue()
    streamed_clauses: List[str] = []
    first_audio_ms: Optional[float] = None
    tts_chunk_count = 0
    tts_gen_id = 0
    tag_filter = StreamingActionTagFilter()
    emitted_cue: Dict[str, str] = {}

    async def _emit_action_cue(cue: Dict[str, str]) -> None:
        if not cue:
            return
        clean_cue = {k: str(v) for k, v in cue.items() if k in ("expression_id", "gesture_id") and v}
        if not clean_cue:
            return
        emitted_cue.update(clean_cue)
        await out_q.put(
            {
                "type": "action_cue",
                "turn_id": turn_id,
                **clean_cue,
            }
        )

    async def _on_delta(delta: str) -> None:
        if not delta:
            return
        clean_delta, cues = tag_filter.push(delta)
        for cue in cues:
            await _emit_action_cue(cue)
        if not clean_delta:
            return
        await out_q.put({"type": "text_delta", "turn_id": turn_id, "delta": clean_delta})
        if not enable_tts:
            return
        for clause in sent_buf.push(clean_delta):
            streamed_clauses.append(clause)
            await sentence_q.put(clause)

    async def _emit_audio_chunk(
        clause: str, spoken: str, chunk: Dict[str, Any], idx: int, *, expected_gen: int
    ) -> bool:
        nonlocal first_audio_ms, tts_chunk_count
        if expected_gen != tts_gen_id:
            return False
        b64 = str(chunk.get("wav_b64") or chunk.get("tts_audio_b64") or "")
        if not b64:
            return False
        elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        if first_audio_ms is None:
            first_audio_ms = elapsed_ms
        tts_chunk_count += 1
        await out_q.put(
            {
                "type": "audio_chunk",
                "turn_id": turn_id,
                "index": idx,
                "text": clause,
                "spoken_text": spoken,
                "wav_b64": b64,
                "sample_rate": int(chunk.get("sample_rate", 24000)),
                "tts_ms": float(chunk.get("synth_ms", chunk.get("total_tts_ms", 0.0))),
                "ttfa_ms": float(chunk.get("ttfa_ms", chunk.get("tts_ttfa_ms", elapsed_ms))),
                "elapsed_ms": elapsed_ms,
                "speed": chunk.get("speed"),
            }
        )
        return True

    async def _tts_worker(gen_id: int, q: "asyncio.Queue[Optional[str]]") -> None:
        idx = 0
        use_legacy_single = _synthesize_tts is not _DEFAULT_SYNTHESIZE_TTS_FN
        while True:
            clause = await q.get()
            if clause is None or gen_id != tts_gen_id:
                break
            spoken = normalize_text_for_tts(clause, config=cfg)
            if not spoken:
                continue
            try:
                if use_legacy_single:
                    tdata = await _synthesize_tts(spoken, stream=True, normalize=False)
                    if gen_id != tts_gen_id:
                        break
                    if await _emit_audio_chunk(clause, spoken, tdata, idx, expected_gen=gen_id):
                        idx += 1
                else:
                    async for chunk in _synthesize_tts_stream(spoken, stream=True, normalize=False):
                        if gen_id != tts_gen_id:
                            break
                        if await _emit_audio_chunk(clause, spoken, chunk, idx, expected_gen=gen_id):
                            idx += 1
            except asyncio.CancelledError:
                raise
            except Exception as exc:
                _LOGGER.warning("TTS worker failed on clause %r: %s", clause[:30], exc)
                continue

    async def _run_pipeline() -> None:
        nonlocal sentence_q, tts_gen_id, tts_chunk_count, first_audio_ms
        tts_task = asyncio.create_task(_tts_worker(tts_gen_id, sentence_q)) if enable_tts else None
        try:
            _attach_working_history(req)
            # Always check deterministic fast-path first (even when web UI sends enable_agent_loop=True)
            # so unambiguous short commands ("带我去看看机械狗", "前进一米", "转90度", "握个手", "停下")
            # execute in <1ms with guaranteed tool_calls instead of wandering inside the ReAct agent.
            from .adapters.fast_path import try_fast_path_control

            _fp_hit = try_fast_path_control(req, scene_graph=getattr(getattr(manager, "rag_engine", None), "scene_graph", None))
            if _fp_hit is not None:
                fp_calls, fp_reply = _fp_hit
                agent_working_memory.record_turn(req.session_id, "user", req.query_text)
                if fp_reply:
                    await _on_delta(fp_reply)
                    agent_working_memory.record_turn(req.session_id, "assistant", fp_reply)
                resp = BrainResponse(
                    reply_text=fp_reply,
                    tool_calls=fp_calls,
                    backend_name=manager.active_backend,
                    grounded=True,
                    confidence=1.0,
                    latency_ms=round((time.perf_counter() - t0) * 1000.0, 2),
                    metadata={"fast_path": True},
                )
            elif enable_agent_loop and str(req.query_text or "").strip():
                async def _on_agent_ev(ev: Dict[str, Any]) -> None:
                    await out_q.put(ev)

                if agent_mcp_client._runtime is not None:
                    from robot_mcp.schemas import parse_autonomy_level

                    pol = agent_policy_state.get_state()
                    agent_mcp_client._runtime.policy_gate.autonomy_level = parse_autonomy_level(pol["autonomy_level"])
                    agent_mcp_client._runtime.policy_gate.require_confirm_for_nav = bool(pol["require_confirm_for_nav"])

                agent_res = await agent_orchestrator.run_goal(
                    session_id=req.session_id,
                    query_text=req.query_text,
                    telemetry=req.robot_telemetry,
                    room_id=req.room_id,
                    trace_id=eff_trace_id,
                    on_event=_on_agent_ev,
                )
                reply_txt = str(agent_res.get("reply_text") or "").strip()
                if reply_txt:
                    await _on_delta(reply_txt)
                    resp = BrainResponse(
                        reply_text=reply_txt,
                        backend_name=manager.active_backend,
                        grounded=True,
                        confidence=0.85,
                        latency_ms=round((time.perf_counter() - t0) * 1000.0, 2),
                        metadata={"agent_task_id": agent_res.get("task_id"), "agent_status": agent_res.get("status")},
                    )
                else:
                    agent_working_memory.record_turn(req.session_id, "user", req.query_text)
                    resp = await manager.interact(req, frames=frames, on_text_delta=_on_delta)
                    if resp.reply_text:
                        agent_working_memory.record_turn(req.session_id, "assistant", resp.reply_text)
            else:
                agent_working_memory.record_turn(req.session_id, "user", req.query_text)
                resp = await manager.interact(req, frames=frames, on_text_delta=_on_delta)
                if resp.reply_text:
                    agent_working_memory.record_turn(req.session_id, "assistant", resp.reply_text)
            if resp.tool_calls:
                await out_q.put(
                    {
                        "type": "tool_calls",
                        "turn_id": turn_id,
                        "tool_calls": [tc.to_dict() for tc in resp.tool_calls],
                    }
                )
            rem_text, rem_cues = tag_filter.flush()
            for cue in rem_cues:
                await _emit_action_cue(cue)
            need_override_tts = bool((resp.metadata or {}).get("tts_override_needed"))
            if rem_text:
                await out_q.put({"type": "text_delta", "turn_id": turn_id, "delta": rem_text})
                if enable_tts and not need_override_tts:
                    for clause in sent_buf.push(rem_text):
                        streamed_clauses.append(clause)
                        await sentence_q.put(clause)

            clean_reply, final_cue = extract_action_tags(resp.reply_text or "")
            if clean_reply != resp.reply_text:
                resp.reply_text = clean_reply
            tool_names = {str(getattr(tc, "name", "") or "") for tc in (resp.tool_calls or [])}
            meta_cue = dict((resp.metadata or {}).get("action_cue") or {})
            merged_final_cue = {**meta_cue, **final_cue}
            if "set_expression" in tool_names:
                merged_final_cue.pop("expression_id", None)
                emitted_cue.pop("expression_id", None)
            _loco_tools = {"move_relative", "turn_body", "approach_object", "navigate_to_room", "return_to_standby"}
            _short_no_gesture = len(str(resp.reply_text or "").strip()) <= 24 and not ("play_gesture" in tool_names)
            if "play_gesture" in tool_names or bool(tool_names & _loco_tools) or _short_no_gesture:
                merged_final_cue.pop("gesture_id", None)
                emitted_cue.pop("gesture_id", None)
            if merged_final_cue:
                unseen = {k: v for k, v in merged_final_cue.items() if emitted_cue.get(k) != v}
                if unseen:
                    await _emit_action_cue(unseen)
            if emitted_cue:
                resp.metadata = dict(resp.metadata or {})
                resp.metadata["action_cue"] = dict(emitted_cue)

            if enable_tts:
                if need_override_tts and resp.reply_text:
                    # P1-5: Bump generation ID, cancel & await stale TTS worker, always emit
                    # audio_reset, and spawn a clean replacement worker on a fresh queue.
                    tts_gen_id += 1
                    sent_buf.flush()
                    if tts_task is not None:
                        tts_task.cancel()
                        try:
                            await tts_task
                        except asyncio.CancelledError:
                            pass
                        except Exception:
                            pass
                    await out_q.put({"type": "audio_reset", "turn_id": turn_id})
                    tts_chunk_count = 0
                    first_audio_ms = None
                    sentence_q = asyncio.Queue()
                    tts_task = asyncio.create_task(_tts_worker(tts_gen_id, sentence_q))
                    for cl in split_sentences_for_tts(resp.reply_text, max_chars=max_chars) or [resp.reply_text]:
                        await sentence_q.put(cl)
                else:
                    for rem in sent_buf.flush():
                        streamed_clauses.append(rem)
                        await sentence_q.put(rem)
                    if resp.reply_text and not streamed_clauses:
                        for cl in split_sentences_for_tts(resp.reply_text, max_chars=max_chars) or [resp.reply_text]:
                            await sentence_q.put(cl)

                await sentence_q.put(None)
                if tts_task is not None:
                    await tts_task
            resp.metadata = dict(resp.metadata or {})
            resp.metadata.setdefault("trace_id", eff_trace_id)
            out = resp.to_dict()
            if extra_final_fields:
                out.update(extra_final_fields)
            out["turn_id"] = turn_id
            out["trace_id"] = eff_trace_id
            out["first_audio_ms"] = first_audio_ms
            out["tts_sentences"] = tts_chunk_count
            ctx_budget = resp.metadata.get("context_budget")
            emit_trace_event(
                "brain_server",
                "interact_stream_final",
                trace_id=eff_trace_id,
                request_id=turn_id,
                task_id=str(resp.metadata.get("agent_task_id") or ""),
                latency_ms=round((time.perf_counter() - t0) * 1000.0, 2),
                extra={"context_budget": ctx_budget} if ctx_budget is not None else None,
            )
            final_ev: Dict[str, Any] = {"type": "final", "turn_id": turn_id, "trace_id": eff_trace_id, "response": out}
            if ctx_budget is not None:
                final_ev["context_budget"] = ctx_budget
            await out_q.put(final_ev)
        except asyncio.CancelledError:
            if tts_task is not None and not tts_task.done():
                tts_task.cancel()
            raise
        except Exception as exc:
            _LOGGER.exception("Unhandled error in _stream_brain_interact_ndjson pipeline: %s", exc)
            await out_q.put({"type": "error", "turn_id": turn_id, "detail": str(exc)})
        finally:
            if tts_task is not None and not tts_task.done():
                tts_task.cancel()
                try:
                    await tts_task
                except (asyncio.CancelledError, Exception):
                    pass
            await out_q.put(None)

    runner = asyncio.create_task(_run_pipeline())
    try:
        while True:
            item = await out_q.get()
            if item is None:
                break
            yield (json.dumps(item, ensure_ascii=False) + "\n").encode("utf-8")
    finally:
        if not runner.done():
            runner.cancel()


def _attach_working_history(req: BrainRequest, *, max_turns: int = 6, max_age_s: float = 900.0) -> None:
    """Populate recent multi-turn dialogue history from WorkingMemoryStore for context-aware replies."""
    if req.conversation_history:
        return
    try:
        mem = agent_working_memory.get_session(req.session_id)
        now = time.time()
        hist: List[Dict[str, str]] = []
        for turn in list(mem.recent_turns)[-max_turns:]:
            ts = float(turn.get("ts") or 0.0)
            if ts > 0.0 and (now - ts) > max_age_s:
                continue
            role = str(turn.get("role") or "").strip()
            txt = str(turn.get("text") or "").strip()
            if role in ("user", "assistant") and txt:
                hist.append({"role": role, "content": txt})
        req.conversation_history = hist
    except Exception:
        pass


def _prepare_text_brain_request(payload: InteractPayload) -> tuple[BrainRequest, List[VisionFrame]]:
    now_ts = time.time()
    frames, eff_attach = _resolve_interaction_frames(
        now_ts,
        payload.attach_recent_frames,
        payload.query_text,
        reason="user_question",
    )
    telemetry = _resolve_robot_telemetry(payload.robot_telemetry, now_ts)
    policy = (
        PrivacyPolicy(mode=payload.privacy_mode, explicit_raw_video_opt_in=payload.explicit_raw_video_opt_in)
        if payload.privacy_mode
        else None
    )
    req = BrainRequest(
        query_text=payload.query_text,
        room_id=payload.room_id,
        poi_id=payload.poi_id,
        audience_level=payload.audience_level,
        session_id=payload.session_id,
        attach_recent_frames=eff_attach,
        privacy_policy=policy,
        robot_telemetry=telemetry,
    )
    _attach_working_history(req)
    return req, frames


@app.post("/v1/interact")
async def interact(payload: InteractPayload, request: Request) -> Dict[str, Any]:
    t0 = time.perf_counter()
    trace_id = str(request.headers.get("X-Trace-Id") or "").strip() or new_trace_id("tr")
    req, frames = _prepare_text_brain_request(payload)
    emit_trace_event("brain_server", "interact_start", trace_id=trace_id, request_id=req.session_id)
    agent_working_memory.record_turn(req.session_id, "user", req.query_text)
    resp = await manager.interact(req, frames=frames)
    clean_reply, _ = extract_action_tags(resp.reply_text or "")
    resp.reply_text = clean_reply
    if resp.reply_text:
        agent_working_memory.record_turn(req.session_id, "assistant", resp.reply_text)
    resp.metadata = dict(resp.metadata or {})
    resp.metadata.setdefault("trace_id", trace_id)
    out = resp.to_dict()
    out["trace_id"] = trace_id
    emit_trace_event(
        "brain_server",
        "interact_final",
        trace_id=trace_id,
        request_id=req.session_id,
        latency_ms=round((time.perf_counter() - t0) * 1000.0, 2),
    )
    if payload.enable_tts and resp.reply_text:
        try:
            tts_data = await _synthesize_tts(resp.reply_text, stream=True)
            out["tts_audio_b64"] = tts_data["tts_audio_b64"]
            out["tts_ttfa_ms"] = tts_data["tts_ttfa_ms"]
        except Exception:
            out["tts_audio_b64"] = ""
            out["tts_ttfa_ms"] = 0.0
    return out


@app.post("/v1/interact/stream")
async def interact_stream(payload: InteractPayload, request: Request) -> StreamingResponse:
    trace_id = str(request.headers.get("X-Trace-Id") or "").strip() or new_trace_id("tr")
    req, frames = _prepare_text_brain_request(payload)
    return StreamingResponse(
        _stream_brain_interact_ndjson(
            req,
            frames=frames,
            enable_tts=payload.enable_tts,
            enable_agent_loop=payload.enable_agent_loop,
            trace_id=trace_id,
        ),
        media_type="application/x-ndjson",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no", "X-Trace-Id": trace_id},
    )


@app.post("/v1/tts")
async def synthesize_tts(payload: TtsSynthPayload) -> Dict[str, Any]:
    text = payload.text.strip()
    if not text:
        raise HTTPException(status_code=400, detail="TTS text must not be empty")
    try:
        return await _synthesize_tts(
            text,
            stream=payload.stream,
            speed=payload.speed,
            mode=payload.mode,
            instruct_text=payload.instruct_text,
            prompt_wav=payload.prompt_wav,
        )
    except Exception as exc:
        raise HTTPException(status_code=503, detail=f"Speech TTS unavailable: {exc}") from exc


@app.get("/v1/tts/config")
async def get_tts_config() -> Dict[str, Any]:
    return get_tts_style_state()


@app.post("/v1/tts/config")
async def post_tts_config(payload: TtsConfigUpdatePayload) -> Dict[str, Any]:
    try:
        return await run_in_threadpool(
            update_tts_style_config,
            preset_id=payload.preset_id,
            speed=payload.speed,
            mode=payload.mode,
            instruct_text=payload.instruct_text,
            prompt_wav=payload.prompt_wav,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.post("/v1/tts/stream")
async def synthesize_tts_stream(payload: TtsSynthPayload) -> StreamingResponse:
    text = payload.text.strip()
    if not text:
        raise HTTPException(status_code=400, detail="TTS text must not be empty")
    speech_url = os.environ.get("SPEECH_SERVER_URL", "http://127.0.0.1:8115").rstrip("/")
    req_json: Dict[str, Any] = {"text": text, "stream": payload.stream, "normalize": True}
    if payload.speed is not None:
        req_json["speed"] = float(payload.speed)
    if payload.mode:
        req_json["mode"] = payload.mode
    if payload.instruct_text:
        req_json["instruct_text"] = payload.instruct_text
    if payload.prompt_wav:
        req_json["prompt_wav"] = payload.prompt_wav

    async def _proxy() -> AsyncIterator[bytes]:
        client = _get_http_client()
        async with client.stream("POST", f"{speech_url}/tts/stream", json=req_json, timeout=120.0) as resp:
            resp.raise_for_status()
            async for line in resp.aiter_lines():
                if line:
                    yield (line + "\n").encode("utf-8")

    return StreamingResponse(
        _proxy(),
        media_type="application/x-ndjson",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )


@app.post('/v1/audio/transcribe')
async def transcribe_audio(audio: UploadFile) -> Dict[str, Any]:
    from urllib.parse import urlsplit
    speech_url = os.environ.get("SPEECH_SERVER_URL", "http://127.0.0.1:8115").rstrip("/")
    if urlsplit(speech_url).hostname not in ('localhost', '127.0.0.1', '::1'):
        raise HTTPException(status_code=503, detail='ASR must run on the local workstation')
    audio_bytes = await audio.read()
    client = _get_http_client()
    try:
        r = await client.post(
            f"{speech_url}/asr",
            files={"file": (audio.filename or "input.wav", audio_bytes, audio.content_type or "audio/wav")},
            timeout=60.0,
        )
        r.raise_for_status()
        asr_data = r.json()
        return {k: asr_data.get(k) for k in ('text', 'asr_ms', 'engine', 'audio_prep')}
    except Exception as exc:
        raise HTTPException(status_code=503, detail=f"Speech ASR unavailable at {speech_url}: {exc}") from exc


async def _run_asr_and_build_audio_req(
    audio: UploadFile,
    *,
    room_id: str,
    poi_id: str,
    audience_level: str,
    attach_recent_frames: Optional[bool],
    robot_telemetry_json: str,
) -> tuple[float, str, float, Optional[BrainRequest], List[VisionFrame]]:
    t0 = time.perf_counter()
    asr_data = await transcribe_audio(audio)
    asr_text = str(asr_data.get('text') or '').strip()
    asr_ms = float(asr_data.get('asr_ms') or 0.)
    if not _is_meaningful_asr_transcript(asr_text):
        return t0, asr_text, asr_ms, None, []

    now_ts = time.time()
    frames, eff_attach = _resolve_interaction_frames(
        now_ts,
        attach_recent_frames,
        query_text=asr_text,
        reason="audio_question",
    )
    req_telem: Optional[Dict[str, Any]] = None
    if robot_telemetry_json.strip():
        try:
            parsed = json.loads(robot_telemetry_json)
            if isinstance(parsed, dict):
                req_telem = parsed
        except Exception:
            req_telem = None
    telemetry = _resolve_robot_telemetry(req_telem, now_ts)
    req = BrainRequest(
        query_text=asr_text,
        room_id=room_id,
        poi_id=poi_id,
        audience_level=audience_level,
        session_id="voice_onboard",
        attach_recent_frames=eff_attach,
        robot_telemetry=telemetry,
    )
    _attach_working_history(req)
    return t0, asr_text, asr_ms, req, frames


@app.post("/v1/audio/interact")
async def audio_interact(
    audio: UploadFile = File(...),
    room_id: str = Form(""),
    poi_id: str = Form(""),
    audience_level: str = Form("standard"),
    attach_recent_frames: Optional[str] = Form(None),
    enable_tts: bool = Form(True),
    robot_telemetry_json: str = Form(""),
) -> Dict[str, Any]:
    t0, asr_text, asr_ms, req, frames = await _run_asr_and_build_audio_req(
        audio,
        room_id=room_id,
        poi_id=poi_id,
        audience_level=audience_level,
        attach_recent_frames=_parse_optional_bool_str(attach_recent_frames),
        robot_telemetry_json=robot_telemetry_json,
    )
    if req is None:
        return {
            "reply_text": "",
            "backend_name": manager.active_backend,
            "grounded": True,
            "confidence": 1.0,
            "latency_ms": round((time.perf_counter() - t0) * 1000.0, 2),
            "citations": [],
            "tool_calls": [],
            "metadata": {"empty_transcript": True, "raw_transcript": asr_text},
            "transcript": "",
            "asr_ms": asr_ms,
            "tts_audio_b64": "",
            "tts_ttfa_ms": 0.0,
            "e2e_audio_ms": round((time.perf_counter() - t0) * 1000.0, 2),
        }

    agent_working_memory.record_turn(req.session_id, "user", req.query_text)
    resp = await manager.interact(req, frames=frames)
    clean_reply, _ = extract_action_tags(resp.reply_text or "")
    resp.reply_text = clean_reply
    if resp.reply_text:
        agent_working_memory.record_turn(req.session_id, "assistant", resp.reply_text)
    out = resp.to_dict()
    out["transcript"] = asr_text
    out["asr_ms"] = asr_ms
    out["tts_audio_b64"] = ""
    out["tts_ttfa_ms"] = 0.0

    if enable_tts and resp.reply_text:
        try:
            tts_data = await _synthesize_tts(resp.reply_text, stream=True)
            out["tts_audio_b64"] = tts_data["tts_audio_b64"]
            out["tts_ttfa_ms"] = tts_data["tts_ttfa_ms"]
        except Exception:
            pass

    out["e2e_audio_ms"] = round((time.perf_counter() - t0) * 1000.0, 2)
    return out


@app.post("/v1/audio/interact/stream")
async def audio_interact_stream(
    audio: UploadFile = File(...),
    room_id: str = Form(""),
    poi_id: str = Form(""),
    audience_level: str = Form("standard"),
    attach_recent_frames: Optional[str] = Form(None),
    enable_tts: bool = Form(True),
    robot_telemetry_json: str = Form(""),
) -> StreamingResponse:
    t0, asr_text, asr_ms, req, frames = await _run_asr_and_build_audio_req(
        audio,
        room_id=room_id,
        poi_id=poi_id,
        audience_level=audience_level,
        attach_recent_frames=_parse_optional_bool_str(attach_recent_frames),
        robot_telemetry_json=robot_telemetry_json,
    )
    if req is None:
        turn_id = f"turn_{uuid.uuid4().hex[:10]}"
        empty_resp = {
            "reply_text": "",
            "backend_name": manager.active_backend,
            "grounded": True,
            "confidence": 1.0,
            "latency_ms": round((time.perf_counter() - t0) * 1000.0, 2),
            "citations": [],
            "tool_calls": [],
            "metadata": {"empty_transcript": True, "raw_transcript": asr_text},
            "transcript": "",
            "asr_ms": asr_ms,
            "turn_id": turn_id,
            "first_audio_ms": None,
            "tts_sentences": 0,
        }

        async def _empty_stream() -> AsyncIterator[bytes]:
            yield (json.dumps({"type": "final", "turn_id": turn_id, "response": empty_resp}, ensure_ascii=False) + "\n").encode("utf-8")

        return StreamingResponse(_empty_stream(), media_type="application/x-ndjson")

    return StreamingResponse(
        _stream_brain_interact_ndjson(
            req,
            frames=frames,
            enable_tts=enable_tts,
            extra_final_fields={"transcript": asr_text, "asr_ms": asr_ms},
            t0_override=t0,
        ),
        media_type="application/x-ndjson",
    )


@app.post("/v1/vision/frame")
async def submit_vision_frame(payload: VisionFramePayload) -> Dict[str, Any]:
    global _latest_vision_frame
    now_ts = payload.timestamp_s if payload.timestamp_s is not None else time.time()
    if payload.trigger_boost:
        vision_sampler.trigger_boost(now_ts, duration_s=8.0, reason=payload.reason)
    cam_id = str(payload.camera_id or "rgb_front").strip() or "rgb_front"
    frame = VisionFrame(
        timestamp_s=now_ts,
        frame_id=payload.frame_id,
        width=payload.width,
        height=payload.height,
        is_hd=payload.is_hd,
        faces_blurred=payload.faces_blurred,
        image_b64=payload.image_b64,
        room_id=payload.room_id,
        reason=payload.reason,
        camera_id=cam_id,
        batch_id=str(payload.batch_id or ""),
    )
    if frame.image_b64:
        _latest_vision_frame = frame
    accepted = vision_sampler.submit_frame(frame, bypass_rate_limit=bool(payload.is_hd or payload.trigger_boost))
    return {"accepted": accepted, "stats": vision_sampler.stats(now_ts)}


@app.get("/v1/vision/config")
async def get_vision_config() -> Dict[str, Any]:
    return {
        "multiview_mode": vision_sampler.multiview_mode,
        "stats": vision_sampler.stats(time.time()),
    }


@app.post("/v1/vision/config")
async def post_vision_config(payload: VisionConfigPayload) -> Dict[str, Any]:
    try:
        mode = vision_sampler.set_multiview_mode(payload.multiview_mode)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    return {"multiview_mode": mode, "stats": vision_sampler.stats(time.time())}


@app.get("/v1/vision/latest")
async def get_latest_vision_frame(source: str = "") -> Dict[str, Any]:
    now_ts = time.time()
    src = str(source or "").strip()
    frame = vision_sampler.get_latest_for_camera(now_ts, camera_id=src)
    from_ring = frame is not None
    if not from_ring and not src:
        frame = _latest_vision_frame
    stats = vision_sampler.stats(now_ts)
    if frame is None or not frame.image_b64:
        return {
            "available": False,
            "image_b64": "",
            "frame_id": "",
            "timestamp_s": None,
            "age_s": None,
            "width": 0,
            "height": 0,
            "is_hd": False,
            "fps": float(stats.get("current_target_fps", 0.0)),
            "ring_buffer_len": int(stats.get("ring_buffer_len", 0)),
            "camera_id": src or "",
            "source": "none",
        }
    return {
        "available": True,
        "image_b64": frame.image_b64,
        "frame_id": frame.frame_id,
        "timestamp_s": float(frame.timestamp_s),
        "age_s": round(max(0.0, now_ts - float(frame.timestamp_s)), 2),
        "width": int(frame.width),
        "height": int(frame.height),
        "is_hd": bool(frame.is_hd),
        "fps": float(stats.get("current_target_fps", 0.0)),
        "ring_buffer_len": int(stats.get("ring_buffer_len", 0)),
        "camera_id": getattr(frame, "camera_id", "rgb_front"),
        "source": "brain_ring_buffer" if from_ring else "brain_last_frame",
    }


@app.post("/v1/rag/reload")
async def rag_reload(request: Request) -> Dict[str, Any]:
    scene_path_arg: Optional[Path] = None
    try:
        body = await request.json()
        if isinstance(body, dict) and body.get("scene_path"):
            raw_sp = str(body["scene_path"]).strip()
            cand = Path(raw_sp).resolve()
            allowed_root = (PROJECT_ROOT / "config").resolve()
            try:
                cand.relative_to(allowed_root)
            except ValueError as exc:
                raise HTTPException(
                    status_code=400,
                    detail="scene_path must reside inside config/ directory",
                ) from exc
            if cand.suffix.lower() not in (".yaml", ".yml"):
                raise HTTPException(status_code=400, detail="scene_path must be a YAML file")
            scene_path_arg = cand
    except HTTPException:
        raise
    except Exception:
        pass

    def _do_reload() -> int:
        if hasattr(manager.rag_engine, "reload_scene_graph"):
            manager.rag_engine.reload_scene_graph(scene_path_arg)
        return manager.rag_engine.reload(force=True)

    count = await run_in_threadpool(_do_reload)
    return {"reloaded": True, "chunk_count": count}


@app.post("/v1/scene/sync")
async def sync_scene_from_robot(request: Request) -> Dict[str, Any]:
    """Receive atomic scene.yaml (and optional KB chunks) pushed from Orin NX so 4090 Brain & ASR stay in sync."""
    body = await request.json()
    if not isinstance(body, dict):
        raise HTTPException(status_code=400, detail="Invalid JSON payload")
    scene_id = str(body.get("scene_id") or body.get("active_scene_id") or "floor_18f").strip()
    if not re.fullmatch(r"[A-Za-z0-9_-]{1,64}", scene_id):
        raise HTTPException(status_code=400, detail=f"Invalid scene_id: {scene_id!r}")

    scene_yaml_text = body.get("scene_yaml_text")
    scene_data = body.get("scene_data")
    if not isinstance(scene_yaml_text, str) and not isinstance(scene_data, dict):
        raise HTTPException(status_code=400, detail="scene_yaml_text or scene_data is required")
    if isinstance(scene_yaml_text, str):
        parsed = yaml.safe_load(scene_yaml_text)
        if not isinstance(parsed, dict):
            raise HTTPException(status_code=400, detail="scene_yaml_text must parse to a YAML mapping")
        out_text = scene_yaml_text
    else:
        out_text = yaml.safe_dump(scene_data, allow_unicode=True, sort_keys=False)

    scenes_dir = PROJECT_ROOT / "config" / "scenes" / scene_id
    scenes_dir.mkdir(parents=True, exist_ok=True)
    target_scene_path = scenes_dir / "scene.yaml"
    tmp_scene = scenes_dir / f".scene.yaml.tmp.{os.getpid()}"
    tmp_scene.write_text(out_text, encoding="utf-8")
    os.replace(tmp_scene, target_scene_path)

    if scene_id == "floor_18f":
        legacy_path = PROJECT_ROOT / "config" / "floor_scene_graph.yaml"
        tmp_legacy = legacy_path.parent / f".floor_scene_graph.yaml.tmp.{os.getpid()}"
        tmp_legacy.write_text(out_text, encoding="utf-8")
        os.replace(tmp_legacy, legacy_path)

    active_id = str(body.get("active_scene_id") or "").strip()
    if active_id and re.fullmatch(r"[A-Za-z0-9_-]{1,64}", active_id):
        act_path = PROJECT_ROOT / "config" / "active_scene.yaml"
        act_tmp = act_path.parent / f".active_scene.yaml.tmp.{os.getpid()}"
        act_tmp.write_text(
            yaml.safe_dump({"active_scene_id": active_id, "updated_ts": round(time.time(), 2)}, allow_unicode=True, sort_keys=False),
            encoding="utf-8",
        )
        os.replace(act_tmp, act_path)

    kb_chunks = body.get("kb_chunks_jsonl")
    if isinstance(kb_chunks, str):
        parsed_dir = PROJECT_ROOT / "data" / "knowledge_base" / "parsed"
        parsed_dir.mkdir(parents=True, exist_ok=True)
        chunks_path = parsed_dir / "chunks.jsonl"
        tmp_ch = parsed_dir / f".chunks.jsonl.tmp.{os.getpid()}"
        tmp_ch.write_text(kb_chunks, encoding="utf-8")
        os.replace(tmp_ch, chunks_path)

    sg3d_raw = body.get("scene_graph_3d_json")
    if isinstance(sg3d_raw, str) and sg3d_raw.strip():
        parsed_sg3d = json.loads(sg3d_raw)
        if not isinstance(parsed_sg3d, dict):
            raise HTTPException(status_code=400, detail="scene_graph_3d_json must parse to a JSON object")
        sg3d_path = scenes_dir / "scene_graph_3d.json"
        tmp_sg3d = scenes_dir / f".scene_graph_3d.json.tmp.{os.getpid()}"
        tmp_sg3d.write_text(sg3d_raw, encoding="utf-8")
        os.replace(tmp_sg3d, sg3d_path)

    pidx_raw = body.get("poi_visual_index_json")
    if isinstance(pidx_raw, str) and pidx_raw.strip():
        parsed_pidx = json.loads(pidx_raw)
        if not isinstance(parsed_pidx, dict):
            raise HTTPException(status_code=400, detail="poi_visual_index_json must parse to a JSON object")
        pidx_path = scenes_dir / "poi_visual_index.json"
        tmp_pidx = scenes_dir / f".poi_visual_index.json.tmp.{os.getpid()}"
        tmp_pidx.write_text(pidx_raw, encoding="utf-8")
        os.replace(tmp_pidx, pidx_path)

    def _reload_synced() -> Dict[str, Any]:
        if hasattr(manager.rag_engine, "reload_scene_graph"):
            manager.rag_engine.reload_scene_graph(target_scene_path)
        cnt = manager.rag_engine.reload(force=True)
        info = _compute_local_scene_rev()
        _scene_sync_meta.update(
            {
                "scene_id": scene_id,
                "scene_rev": str(body.get("scene_rev") or info["scene_rev"]),
                "robot_scene_rev": str(body.get("scene_rev") or info["scene_rev"]),
                "devices_count": info["devices_count"],
                "updated_ts": round(time.time(), 3),
                "stale": False,
            }
        )
        return {"ok": True, "synced": True, "chunk_count": cnt, **info}

    return await run_in_threadpool(_reload_synced)


@app.post("/v1/poi/describe_photo")
async def describe_poi_photo(request: Request) -> Dict[str, Any]:
    """Generate concise Chinese appearance summary + colloquial aliases for a POI reference photo."""
    body = await request.json()
    if not isinstance(body, dict):
        raise HTTPException(status_code=400, detail="Invalid JSON payload")
    image_b64 = str(body.get("image_b64") or "").strip()
    poi_name = str(body.get("poi_name") or "").strip()
    if not image_b64:
        raise HTTPException(status_code=400, detail="image_b64 is required")
    if not image_b64.startswith("data:image"):
        image_b64 = f"data:image/jpeg;base64,{image_b64}"

    adapter = manager.adapters.get("local_omni")
    if adapter is None or not hasattr(adapter, "_effective_endpoint") or not hasattr(adapter, "_probe_endpoint"):
        return {"ok": False, "visual_desc": "", "suggested_aliases": []}
    prof = adapter.profiles.get(adapter.active_profile, {})
    endpoint = adapter._effective_endpoint(prof)
    try:
        if not await adapter._probe_endpoint(endpoint):
            return {"ok": False, "visual_desc": "", "suggested_aliases": []}
        fast_prof = {**prof, "enable_thinking": False, "thinking_mode": "nothink", "reasoning_budget": 0, "max_tokens": 160}
        msgs = [
            {
                "role": "system",
                "content": (
                    "你是展厅设备外观标注助手。根据图片和设备名称，仅输出一行合法 JSON："
                    '{"visual_desc":"15~45字中文外观特征(颜色/外形/结构)","aliases":["2到4个游客常用口语简称"]}。'
                ),
            },
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": f"设备名称：{poi_name or '展区设备'}"},
                    {"type": "image_url", "image_url": {"url": image_b64}},
                ],
            },
        ]
        out = await call_openai_stream(
            endpoint_url=endpoint,
            prof=fast_prof,
            messages=msgs,
            include_tools=False,
            http_client=adapter._get_http_client(),
        )
        raw_txt = str((out or {}).get("content") or "").strip()
        m_js = re.search(r"\{.*\}", raw_txt, re.DOTALL)
        if m_js:
            parsed = json.loads(m_js.group(0))
            vdesc = str(parsed.get("visual_desc") or "").strip()[:300]
            als = [str(a).strip() for a in (parsed.get("aliases") or []) if str(a).strip()][:6]
            return {"ok": bool(vdesc or als), "visual_desc": vdesc, "suggested_aliases": als}
    except Exception:
        pass
    return {"ok": False, "visual_desc": "", "suggested_aliases": []}


@app.post("/v1/kb/ai_parse")
async def kb_ai_parse(request: Request) -> Dict[str, Any]:
    from tour_guide_fsm.kb_binder import ai_parse_material

    body = await request.json()
    if not isinstance(body, dict):
        raise HTTPException(status_code=400, detail="Invalid JSON payload")
    raw_text = str(body.get("raw_text") or body.get("text") or "").strip()
    if not raw_text:
        raise HTTPException(status_code=400, detail="raw_text must not be empty")
    known_rooms = body.get("known_rooms")
    if not isinstance(known_rooms, list):
        sg = getattr(manager.rag_engine, "scene_graph", None)
        known_rooms = sorted(sg.rooms.keys()) if (sg is not None and sg.rooms) else []

    llm_endpoint = ""
    model_id = "local-model"
    local_adapter = manager.adapters.get("local_omni")
    if local_adapter is not None:
        prof = getattr(local_adapter, "profiles", {}).get(getattr(local_adapter, "active_profile", ""), {})
        if isinstance(prof, dict):
            llm_endpoint = local_adapter._effective_endpoint(prof)
            model_id = str(prof.get("model_id", "local-model"))
    try:
        return await ai_parse_material(
            raw_text,
            known_rooms=known_rooms,
            llm_endpoint=llm_endpoint,
            model_id=model_id,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.post("/v1/backend/switch")
async def switch_backend(payload: SwitchBackendPayload) -> Dict[str, Any]:
    try:
        active = manager.switch_backend(payload.backend)
    except KeyError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    return {"active_backend": active}


@app.post("/v1/profile/switch")
async def switch_profile(payload: SwitchProfilePayload) -> Dict[str, Any]:
    try:
        active_profile = manager.switch_local_profile(payload.profile)
    except KeyError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    return {"active_profile": active_profile}


@app.get("/v1/agent/policy")
async def get_agent_policy_endpoint() -> Dict[str, Any]:
    return agent_policy_state.get_state()


@app.post("/v1/agent/policy")
async def post_agent_policy_endpoint(payload: AgentPolicyPayload) -> Dict[str, Any]:
    try:
        st = agent_policy_state.set_policy(
            autonomy_level=payload.autonomy_level,
            require_confirm_for_nav=payload.require_confirm_for_nav,
            reason=payload.reason,
        )
        if agent_mcp_client._runtime is not None:
            from robot_mcp.schemas import parse_autonomy_level

            agent_mcp_client._runtime.policy_gate.autonomy_level = parse_autonomy_level(st["autonomy_level"])
            agent_mcp_client._runtime.policy_gate.require_confirm_for_nav = bool(st["require_confirm_for_nav"])
        return st
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.post("/v1/agent/cancel")
async def post_agent_cancel_endpoint(payload: AgentCancelPayload) -> Dict[str, Any]:
    cancelled_task = agent_working_memory.cancel_task(payload.task_id)
    if payload.reason == "estop":
        agent_policy_state.downgrade_on_estop()
    stop_res = await agent_mcp_client.call_tool("safety.stop_all", {"reason": payload.reason})
    return {
        "ok": True,
        "cancelled_task_id": cancelled_task.task_id if cancelled_task else payload.task_id,
        "stop_result": stop_res,
    }


@app.get("/v1/agent/tasks/recent")
async def get_recent_agent_tasks_endpoint(limit: int = 10) -> Dict[str, Any]:
    active = agent_working_memory.get_active_task()
    return {
        "ok": True,
        "active_task": active.to_dict() if active else None,
        "tasks": agent_working_memory.list_recent_tasks(limit=limit),
    }


@app.get("/v1/agent/tools")
async def get_agent_tools_endpoint() -> Dict[str, Any]:
    tools = await agent_mcp_client.list_tools()
    return {"ok": True, "tools": tools}


@app.get("/v1/observability/traces")
async def get_observability_traces(trace_id: str = "", limit: int = 50) -> Dict[str, Any]:
    events = get_recent_trace_events(trace_id=trace_id, limit=limit)
    return {"ok": True, "count": len(events), "events": events}


@app.get("/v1/asr/debug/recent")
async def proxy_asr_debug_recent(limit: int = 30) -> Dict[str, Any]:
    speech_url = os.environ.get("SPEECH_SERVER_URL", "http://127.0.0.1:8115").rstrip("/")
    try:
        r = await _get_http_client().get(f"{speech_url}/asr/debug/recent", params={"limit": int(limit)}, timeout=4.0)
        r.raise_for_status()
        return r.json()
    except Exception as exc:
        raise HTTPException(status_code=502, detail=f"speech_service unavailable: {exc}") from exc


@app.get("/v1/asr/debug/file/{filename}")
async def proxy_asr_debug_file(filename: str) -> Response:
    clean = Path(str(filename or "").strip()).name
    if not clean or not (clean.endswith(".wav") or clean.endswith(".json")):
        raise HTTPException(status_code=400, detail="invalid filename")
    speech_url = os.environ.get("SPEECH_SERVER_URL", "http://127.0.0.1:8115").rstrip("/")
    try:
        r = await _get_http_client().get(f"{speech_url}/asr/debug/file/{clean}", timeout=8.0)
        if r.status_code == 404:
            raise HTTPException(status_code=404, detail="file not found")
        r.raise_for_status()
        ctype = r.headers.get("content-type", "audio/wav" if clean.endswith(".wav") else "application/json")
        return Response(content=r.content, media_type=ctype)
    except HTTPException:
        raise
    except Exception as exc:
        raise HTTPException(status_code=502, detail=f"speech_service unavailable: {exc}") from exc
