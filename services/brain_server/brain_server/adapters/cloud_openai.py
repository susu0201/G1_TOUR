"""OpenAI-compatible Cloud LLM API adapter for 4090 Brain server."""

from __future__ import annotations

import re
import time
from typing import Any, Awaitable, Callable, Dict, List, Optional, Tuple

try:
    import httpx
except ImportError:  # pragma: no cover
    httpx = None  # type: ignore

from ..adapter_base import OmniBrainAdapter
from ..cloud_llm_config import get_cloud_llm_config
from ..rag_engine import GroundedRAGEngine
from ..schemas import BackendHealth, BrainRequest, BrainResponse, ToolCall, VisionFrame
from ..web_tools import (
    fetch_weather,
    is_lab_restricted_query,
    search_web_snippets,
)
from ..action_tags import extract_action_tags
from .fast_path import try_fast_path_control
from .local_omni import LocalOmniAdapter
from .openai_stream import call_openai_stream
from .prompt_builder import (
    _extract_explicit_compound_actions,
    _normalize_spoken_room_digits,
    build_llm_messages,
    summarize_robot_telemetry_speech,
)


class CloudOpenAiAdapter(OmniBrainAdapter):
    """Adapter calling any user-configured OpenAI-compatible Cloud LLM API."""

    backend_name = "cloud_api"

    def __init__(self, rag_engine: GroundedRAGEngine) -> None:
        self.rag_engine = rag_engine
        self._http_client: Any = None

    def _get_http_client(self) -> Any:
        if httpx is None:
            return None
        if self._http_client is None or getattr(self._http_client, "is_closed", False):
            self._http_client = httpx.AsyncClient(
                timeout=60.0,
                limits=httpx.Limits(max_connections=20, max_keepalive_connections=10),
            )
        return self._http_client

    async def aclose(self) -> None:
        if self._http_client is not None:
            try:
                await self._http_client.aclose()
            except Exception:
                pass
            self._http_client = None

    def get_stream_params(self) -> Tuple[str, Dict[str, Any], str, Dict[str, str], float]:
        cfg = get_cloud_llm_config(include_secret=True)
        prof = {
            "model_id": str(cfg.get("model_id") or ""),
            "temperature": float(cfg.get("temperature", 0.45)),
            "top_p": 0.9,
            "max_tokens": int(cfg.get("max_tokens", 320)),
            "provider": str(cfg.get("provider") or "custom"),
        }
        return (
            str(cfg.get("base_url") or "").rstrip("/"),
            prof,
            str(cfg.get("api_key") or ""),
            dict(cfg.get("extra_headers") or {}),
            float(cfg.get("timeout_s", 45.0)),
        )

    async def health(self) -> BackendHealth:
        cfg = get_cloud_llm_config(include_secret=False)
        ready = bool(cfg.get("configured"))
        model_id = str(cfg.get("model_id") or "unconfigured")
        provider = str(cfg.get("provider") or "custom")
        return BackendHealth(
            backend_name=self.backend_name,
            healthy=ready,
            mode="cloud_api",
            detail=f"cloud_api provider={provider} model={model_id} configured={ready}",
        )

    async def test_connection(self, override: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
        if httpx is None:
            return {"ok": False, "error": "httpx 未安装，无法发起云端 API 测试"}
        saved = get_cloud_llm_config(include_secret=True)
        ov = dict(override or {})
        base_url = str(ov.get("base_url") if ov.get("base_url") is not None else saved.get("base_url") or "").strip().rstrip("/")
        model_id = str(ov.get("model_id") if ov.get("model_id") is not None else saved.get("model_id") or "").strip()
        raw_key = ov.get("api_key")
        if raw_key and "***" not in str(raw_key):
            api_key = str(raw_key).strip()
        else:
            api_key = str(saved.get("api_key") or "").strip()
        extra_headers = dict(saved.get("extra_headers") or {})
        if isinstance(ov.get("extra_headers"), dict):
            extra_headers = {str(k).strip(): str(v).strip() for k, v in ov["extra_headers"].items() if str(k).strip()}

        if not base_url or not model_id or not api_key:
            return {
                "ok": False,
                "model_id": model_id,
                "error": "请先填写完整的 Base URL、Model ID 和 API Key。",
            }

        headers = {"Authorization": f"Bearer {api_key}", **extra_headers}
        payload = {
            "model": model_id,
            "messages": [{"role": "user", "content": "请回复 OK"}],
            "max_tokens": 12,
            "temperature": 0.1,
            "stream": False,
        }
        t0 = time.perf_counter()
        try:
            client = self._get_http_client()
            resp = await client.post(
                f"{base_url}/chat/completions",
                json=payload,
                headers=headers,
                timeout=12.0,
            )
            latency_ms = round((time.perf_counter() - t0) * 1000.0, 1)
            if resp.status_code >= 400:
                detail = resp.text[:240]
                return {
                    "ok": False,
                    "latency_ms": latency_ms,
                    "model_id": model_id,
                    "status_code": resp.status_code,
                    "error": f"HTTP {resp.status_code}: {detail}",
                }
            data = resp.json()
            choices = data.get("choices") or []
            msg = (choices[0].get("message") or {}) if choices else {}
            preview = str(msg.get("content") or msg.get("reasoning_content") or "OK").strip()[:120]
            return {
                "ok": True,
                "latency_ms": latency_ms,
                "model_id": str(data.get("model") or model_id),
                "reply_preview": preview,
            }
        except Exception as exc:
            return {
                "ok": False,
                "latency_ms": round((time.perf_counter() - t0) * 1000.0, 1),
                "model_id": model_id,
                "error": str(exc)[:220],
            }

    async def interact(
        self,
        request: BrainRequest,
        frames: List[VisionFrame] | None = None,
        on_text_delta: Optional[Callable[[str], Awaitable[None]]] = None,
    ) -> BrainResponse:
        t0 = time.perf_counter()
        sg_ref = getattr(getattr(self, "rag_engine", None), "scene_graph", None)
        frames_list = list(frames or [])

        if not frames_list:
            fp = try_fast_path_control(request, scene_graph=sg_ref)
            if fp is not None:
                fp_calls, fp_reply = fp
                if on_text_delta is not None and fp_reply:
                    await on_text_delta(fp_reply)
                return BrainResponse(
                    reply_text=fp_reply,
                    backend_name=self.backend_name,
                    grounded=True,
                    confidence=0.96,
                    latency_ms=round((time.perf_counter() - t0) * 1000.0, 2),
                    citations=[],
                    tool_calls=fp_calls,
                    metadata={"fast_path": True, "cloud_api": True},
                )

        cfg = get_cloud_llm_config(include_secret=True)
        base_url, prof, api_key, extra_headers, timeout_s = self.get_stream_params()
        if not base_url or not api_key or not prof.get("model_id"):
            msg = "云端大模型 API 尚未配置完整，请在中控台系统设置中填写 Base URL、Model ID 和 API Key。"
            if on_text_delta is not None:
                await on_text_delta(msg)
            return BrainResponse(
                reply_text=msg,
                backend_name=self.backend_name,
                grounded=False,
                confidence=0.2,
                latency_ms=round((time.perf_counter() - t0) * 1000.0, 2),
                citations=[],
                tool_calls=[],
                metadata={"cloud_unconfigured": True},
            )

        eff_frames = frames_list if cfg.get("supports_vision", False) else []
        rag_res = self.rag_engine.build_grounded_answer(
            query=request.query_text,
            room_id=request.room_id,
            poi_id=request.poi_id,
            audience_level=request.audience_level,
        )
        messages = build_llm_messages(
            request=request,
            frames=eff_frames,
            rag_hits=list(rag_res.get("hits") or []),
            scene_ctx=str(rag_res.get("scene_context", "")),
            scene_graph=sg_ref,
            include_text_tool_protocol=False,
        )
        out = await call_openai_stream(
            endpoint_url=base_url,
            prof=prof,
            messages=messages,
            scene_graph=sg_ref,
            include_tools=True,
            on_text_delta=on_text_delta,
            http_client=self._get_http_client(),
            api_key=api_key,
            extra_headers=extra_headers,
            timeout_s=timeout_s,
            is_cloud_api=True,
        )

        reply = str(out.get("content") or "").strip()
        tool_calls: List[ToolCall] = list(out.get("tool_calls") or [])
        tts_override_needed = False
        round1_streamed = bool(reply and on_text_delta is not None)

        telem_req = getattr(request, "robot_telemetry", None) or {}
        extra_compound = _extract_explicit_compound_actions(
            request.query_text,
            tool_calls,
            unbounded_motion=bool(telem_req.get("unbounded_motion", False)),
            telemetry=telem_req,
            scene_graph=sg_ref,
        )
        if extra_compound:
            tool_calls.extend(extra_compound)

        exp_call = next((tc for tc in tool_calls if tc.name == "explain_device"), None)
        if exp_call is not None:
            exp = self.rag_engine.get_device_explanation(
                poi_id=str(exp_call.arguments.get("poi_id") or request.poi_id),
                room_id=str(exp_call.arguments.get("room_id") or request.room_id),
                audience_level=str(exp_call.arguments.get("audience_level") or request.audience_level),
            )
            if exp.get("grounded") and exp.get("explanation"):
                if not reply or len(reply) < 30:
                    reply = str(exp["explanation"])
                    tts_override_needed = True

        if next((tc for tc in tool_calls if tc.name == "get_robot_status"), None) is not None:
            if not reply or len(reply) < 12:
                reply = summarize_robot_telemetry_speech(telem_req)
                tts_override_needed = True

        locate_res: Optional[Dict[str, Any]] = None
        locate_call = next((tc for tc in tool_calls if tc.name == "locate_object"), None)
        if locate_call is not None:
            obj_name = str(locate_call.arguments.get("object_name") or request.query_text).strip()
            prompt_en = str(locate_call.arguments.get("prompt_en") or "").strip()
            locate_res = await LocalOmniAdapter._execute_locate_object(
                self,  # type: ignore[arg-type]
                obj_name,
                telemetry=telem_req,
                prompt_en=prompt_en,
            )
            reply = str(locate_res.get("summary_cn") or reply)
            tts_override_needed = True

        weather_call = next((tc for tc in tool_calls if tc.name == "get_weather"), None)
        if weather_call is not None:
            w_res = await fetch_weather(city=str(weather_call.arguments.get("city") or "").strip())
            reply = str(w_res.get("summary_cn") or "暂时无法获取实时天气。")
            tts_override_needed = True

        web_call = next((tc for tc in tool_calls if tc.name == "web_search"), None)
        if web_call is not None:
            blocked, _ = is_lab_restricted_query(request.query_text, sg_ref)
            if blocked:
                reply = "抱歉，实验室内部数据暂不支持通过公网检索。"
            else:
                w_snips = await search_web_snippets(
                    str(web_call.arguments.get("query") or request.query_text).strip(),
                    scene_graph=sg_ref,
                    max_results=3,
                )
                reply = str(w_snips.get("summary_cn") or reply or "暂时无法联网检索该问题。")
            tts_override_needed = True

        reply, action_cue = extract_action_tags(reply)
        # Strip residual markdown emphasis/lists from cloud responses before TTS
        reply = re.sub(r"[*_`#]+", "", reply).strip()
        if not reply and tool_calls:
            tts_override_needed = True
            reply = "好的，我这就为您安排。"

        resp_meta: Dict[str, Any] = {
            "cloud_api": True,
            "provider": cfg.get("provider"),
            "model_id": prof.get("model_id"),
            "frames_attached": len(eff_frames),
            "ttft_answer_ms": out.get("ttft_answer_ms"),
        }
        if tts_override_needed or (round1_streamed and not reply):
            resp_meta["tts_override_needed"] = True
        if action_cue:
            resp_meta["action_cue"] = action_cue
        if locate_res is not None:
            resp_meta["locate_result"] = locate_res

        return BrainResponse(
            reply_text=reply,
            backend_name=self.backend_name,
            grounded=bool(rag_res.get("grounded") or tool_calls or locate_res),
            confidence=0.92 if (rag_res.get("grounded") or tool_calls) else 0.78,
            latency_ms=round((time.perf_counter() - t0) * 1000.0, 2),
            citations=list(rag_res.get("citations") or []),
            tool_calls=[tc for tc in tool_calls if tc.name != "locate_object"],
            metadata=resp_meta,
        )
