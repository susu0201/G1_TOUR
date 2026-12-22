"""Local RTX 5090 D v2 (24GB) Omni Brain adapter supporting llama.cpp and dry-run fallback.

Decomposed into cohesive helpers (all legacy symbols re-exported here):
- `prompt_builder.py`: telemetry context, system/user prompt construction, context budget, tool catalog
- `openai_stream.py`: pooled OpenAI SSE streaming client & incremental tag block filter
"""

from __future__ import annotations

import os
import re
import time
from typing import Any, Awaitable, Callable, Dict, List, Optional, Tuple

try:
    import httpx  # type: ignore
except ImportError:  # Allow host unit tests without httpx installed
    httpx = None  # type: ignore

from ..action_tags import extract_action_tags
from ..adapter_base import OmniBrainAdapter
from ..rag_engine import GroundedRAGEngine
from ..schemas import BackendHealth, BrainRequest, BrainResponse, ToolCall, VisionFrame
from ..vision_locator import locate_object_via_services
from ..web_tools import (
    fetch_weather,
    format_local_time_context,
    get_web_search_config,
    is_lab_restricted_query,
    search_web_snippets,
)
from .fast_path import try_fast_path_control
from .openai_stream import (
    TAG_TOOL_RE,
    THINK_BLOCK_RE,
    _StreamingTagBlockFilter,
    _extract_tag_tool_calls,
    call_openai_stream,
)
from .prompt_builder import (
    ROOM_RE,
    _CONCURRENT_ACTION_TOOLS,
    _VISUAL_Q_HINTS,
    _build_openai_tools,
    _extract_explicit_compound_actions,
    _has_question_intent,
    _infer_tool_calls,
    _normalize_spoken_room_digits,
    _is_status_query,
    _is_time_query,
    _parse_cn_or_float,
    build_llm_messages,
    format_robot_telemetry_context,
    get_last_prompt_budget,
    summarize_robot_telemetry_speech,
)


class LocalOmniAdapter(OmniBrainAdapter):
    """LAN private workstation adapter supporting live llama.cpp SSE streaming and dry-run fallback."""

    backend_name = "local_omni"

    def __init__(self, config: Dict[str, Any], rag_engine: GroundedRAGEngine) -> None:
        self.config = config
        self.rag_engine = rag_engine
        self.active_profile = str(config.get("active_profile", "modular_bonsai_27b_nothink"))
        env_mock = os.environ.get("BRAIN_ALLOW_MOCK")
        if env_mock is not None and env_mock.strip() != "":
            self.allow_mock = env_mock.strip().lower() in ("1", "true", "yes", "on")
        else:
            self.allow_mock = bool(config.get("allow_mock_when_unloaded", True))
        self.profiles = dict(config.get("profiles") or {})
        self._http_client: Any = None
        # TTL cache avoids a redundant /health round-trip on every single user turn
        self._probe_cache: Dict[str, Tuple[float, bool]] = {}
        self._loaded_model_id: str = ""

    def _get_http_client(self) -> Any:
        if httpx is None:
            return None
        if self._http_client is None or getattr(self._http_client, "is_closed", False):
            self._http_client = httpx.AsyncClient(
                trust_env=False,
                timeout=120.0,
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

    def switch_profile(self, profile_name: str) -> str:
        if profile_name not in self.profiles:
            raise KeyError(f"Unknown profile '{profile_name}'. Available: {list(self.profiles.keys())}")
        self.active_profile = profile_name
        self._probe_cache.clear()
        return self.active_profile

    def _effective_endpoint(self, prof: Dict[str, Any]) -> str:
        runtime = str(prof.get("runtime", ""))
        if runtime == "llama_cpp_openai" and os.environ.get("LLAMA_SERVER_URL"):
            return os.environ["LLAMA_SERVER_URL"].rstrip("/")
        return str(prof.get("endpoint_url", "http://127.0.0.1:8110/v1")).rstrip("/")

    async def _probe_endpoint(self, endpoint_url: str, *, force: bool = False) -> bool:
        if httpx is None:
            return False
        now = time.monotonic()
        if not force:
            cached = self._probe_cache.get(endpoint_url)
            if cached is not None:
                ttl = 15.0 if cached[1] else 2.0
                if (now - cached[0]) < ttl:
                    return cached[1]
        base = endpoint_url[:-3] if endpoint_url.endswith("/v1") else endpoint_url
        ok = False
        try:
            client = self._get_http_client()
            r_health = await client.get(f"{base}/health", timeout=0.8)
            if r_health.status_code == 200:
                try:
                    body = r_health.json()
                    status = str(body.get("status", "ok")).strip().lower() if isinstance(body, dict) else "ok"
                    ok = status in ("ok", "ready", "")
                except Exception:
                    ok = True
            if ok:
                try:
                    r_models = await client.get(f"{base}/v1/models", timeout=0.8)
                    if r_models.status_code == 200:
                        mdata = (r_models.json() or {}).get("data") or []
                        if mdata and isinstance(mdata[0], dict):
                            self._loaded_model_id = str(mdata[0].get("id") or "")
                except Exception:
                    pass
            else:
                r_models = await client.get(f"{base}/v1/models", timeout=0.8)
                if r_models.status_code == 200:
                    mdata = (r_models.json() or {}).get("data") or []
                    if mdata:
                        ok = True
                        if isinstance(mdata[0], dict):
                            self._loaded_model_id = str(mdata[0].get("id") or "")
        except Exception:
            ok = False
        self._probe_cache[endpoint_url] = (now, ok)
        return ok

    async def health(self) -> BackendHealth:
        prof = self.profiles.get(self.active_profile, {})
        endpoint = self._effective_endpoint(prof)
        live_ready = await self._probe_endpoint(endpoint, force=True)
        mode = "live_gpu_inference" if live_ready else ("rag_dry_run" if self.allow_mock else "endpoint_unreachable")
        return BackendHealth(
            backend_name=self.backend_name,
            healthy=bool(live_ready),
            mode=mode,
            detail=f"profile={self.active_profile}, endpoint={endpoint}, live_ready={live_ready}",
            active_profile=self.active_profile,
            ttft_target_ms=float(prof.get("ttft_target_ms", 1000.0)),
            live_ready=bool(live_ready),
            degraded=bool(not live_ready and self.allow_mock),
            degraded_reason="" if live_ready else "llm_endpoint_unreachable",
            model_loaded=bool(live_ready),
            loaded_model=self._loaded_model_id if live_ready else "",
        )

    def _build_messages(
        self,
        request: BrainRequest,
        frames: List[VisionFrame],
        rag_hits: List[Any],
        scene_ctx: str,
        include_text_tool_protocol: bool = False,
        visual_poi_hints: Optional[List[Dict[str, Any]]] = None,
    ) -> List[Dict[str, Any]]:
        return build_llm_messages(
            request=request,
            frames=frames,
            rag_hits=rag_hits,
            scene_ctx=scene_ctx,
            scene_graph=getattr(self.rag_engine, "scene_graph", None),
            include_text_tool_protocol=include_text_tool_protocol,
            visual_poi_hints=visual_poi_hints,
        )

    async def _call_openai_stream(
        self,
        endpoint_url: str,
        prof: Dict[str, Any],
        messages: List[Dict[str, Any]],
        include_tools: bool = True,
        on_text_delta: Optional[Callable[[str], Awaitable[None]]] = None,
    ) -> Dict[str, Any]:
        return await call_openai_stream(
            endpoint_url=endpoint_url,
            prof=prof,
            messages=messages,
            scene_graph=getattr(self.rag_engine, "scene_graph", None),
            include_tools=include_tools,
            on_text_delta=on_text_delta,
            http_client=self._get_http_client(),
        )

    async def _execute_locate_object(
        self,
        object_name: str,
        telemetry: Optional[Dict[str, Any]] = None,
        prompt_en: str = "",
    ) -> Dict[str, Any]:
        return await locate_object_via_services(
            object_name, telemetry=telemetry, prompt_en=prompt_en, http_client=self._get_http_client(),
        )

    async def _synthesize_tool_answer(
        self,
        *,
        endpoint: str,
        prof: Dict[str, Any],
        messages: List[Dict[str, Any]],
        user_query_text: str,
        prompt_content: str,
        fallback_reply: str,
        on_text_delta: Optional[Callable[[str], Awaitable[None]]],
        keep_user_multimodal: bool = False,
        prior_streamed: bool = False,
    ) -> Tuple[str, bool]:
        user_msg = messages[1] if (keep_user_multimodal and len(messages) > 1) else {"role": "user", "content": user_query_text}
        synth_msgs = [
            messages[0],
            user_msg,
            {"role": "assistant", "content": "好的，我先为您确认一下。"},
            {"role": "user", "content": prompt_content},
        ]
        # P1-9: If round 1 already streamed deltas to the client/TTS queue, do NOT reuse
        # the same on_text_delta callback; force tts_override_needed=True so brain_server
        # emits audio_reset and synthesizes the clean replacement answer.
        eff_delta = None if prior_streamed else on_text_delta
        try:
            out2 = await self._call_openai_stream(
                endpoint,
                {**prof, "max_tokens": min(int(prof.get("max_tokens", 256)), 256)},
                synth_msgs,
                include_tools=False,
                on_text_delta=eff_delta,
            )
            txt = str(out2.get("content", "")).strip()
            if txt:
                return txt, bool(prior_streamed)
        except Exception:
            pass
        return fallback_reply, bool(prior_streamed or fallback_reply)

    def _fallback_tool_reply(
        self,
        first: ToolCall,
        request: BrainRequest,
        *,
        locate_res: Optional[Dict[str, Any]],
        weather_res: Optional[Dict[str, Any]],
        web_res: Optional[Dict[str, Any]],
    ) -> str:
        if first.name == "navigate_to_room":
            rid = str(first.arguments.get("room_id", "")).strip()
            room = self.rag_engine.scene_graph.get_room(rid) if (self.rag_engine.scene_graph and rid) else None
            room_label = f"{rid} {room.name}".strip() if room else rid
            return f"好嘞，我这就带您去 {room_label} 逛逛。"
        if first.name == "switch_audience_level":
            lvl = str(first.arguments.get("audience_level", "standard"))
            lvl_label = {"brief": "简略版", "standard": "标准版", "expert": "专家版"}.get(lvl, lvl)
            return f"好嘞，接下来我用{lvl_label}给您讲解。"
        if first.name == "pause_tour":
            return "好的，我先停一下，您有什么想问的随时跟我说。"
        if first.name == "resume_tour":
            return "好嘞，咱们接着往下走！"
        if first.name == "return_to_standby":
            return "好，这趟参观先到这里，我回大厅待机位啦。"
        if first.name == "play_gesture":
            telem_now = getattr(request, "robot_telemetry", None) or {}
            if telem_now.get("enable_gestures") is False:
                return "手势现在锁着呢，麻烦先在中控台解锁手势，我再给您比划。"
            return "没问题，看我的！"
        if first.name == "set_expression":
            return "好呀，换个表情给您看看。"
        if first.name == "set_volume":
            if first.arguments.get("volume") is not None:
                return f"好，音量帮您调到 {int(round(float(first.arguments['volume'])))}% 了。"
            if float(first.arguments.get("delta") or 0) > 0:
                return "好嘞，声音调大一点。"
            return "好，我小声一点。"
        if first.name == "get_robot_status":
            return summarize_robot_telemetry_speech(getattr(request, "robot_telemetry", None) or {})
        if first.name == "locate_object" and locate_res is not None:
            return str(locate_res.get("summary_cn") or "我刚看了一圈，已经定位到目标啦。")
        if first.name == "get_weather" and weather_res is not None:
            return str(weather_res.get("summary_cn") or "天气情况帮您查到啦。")
        if first.name == "web_search" and web_res is not None:
            return str(web_res.get("summary_cn") or "网上公开信息帮您查到啦。")
        if first.name in ("turn_body", "move_relative", "approach_object", "stop_motion"):
            telem_now = getattr(request, "robot_telemetry", None) or {}
            if first.name != "stop_motion" and telem_now.get("enable_locomotion") is False:
                return "我现在底盘还是锁定状态，麻烦在中控台帮我解锁自主微动再走哈。"
            if first.name == "turn_body":
                ang = float(first.arguments.get("angle_deg") or 0.0)
                ang_s = str(int(round(ang))) if abs(ang - round(ang)) < 0.05 else str(round(ang, 1))
                return f"好嘞，我转身 {ang_s} 度。"
            if first.name == "move_relative":
                dx_req = float(first.arguments.get("dx_m") or 0.0)
                is_unbounded = bool(telem_now.get("unbounded_motion", False))
                asked_over_limit = any(k in (request.query_text or "") for k in ("两米", "2米", "三米", "3米", "四米", "4米", "五米", "5米"))
                if not is_unbounded and (asked_over_limit or dx_req > 1.0):
                    return "现在开着 1 米安全限距，我先往前走 1 米，要走更远可以在中控台放开限距。"
                if dx_req > 0:
                    cap = 15.0 if is_unbounded else 1.0
                    return f"好嘞，我注意着周围避障往前走 {round(min(dx_req, cap), 2)} 米。"
                if dx_req < 0:
                    cap_b = 5.0 if is_unbounded else 0.6
                    return f"好，我留意身后安全退后 {round(min(abs(dx_req), cap_b), 2)} 米。"
                return "好嘞，我安全微调一下站位。"
            if first.name == "approach_object":
                obj = str(first.arguments.get("object_name") or "目标")
                return f"好嘞，我先找一下{obj}的位置，小心走过去看看。"
            return "好，我马上停稳。"
        return f"好嘞，帮您处理好了。"

    async def interact(
        self,
        request: BrainRequest,
        frames: List[VisionFrame] | None = None,
        on_text_delta: Optional[Callable[[str], Awaitable[None]]] = None,
    ) -> BrainResponse:
        t0 = time.perf_counter()
        active_profile_snap = self.active_profile
        prof = self.profiles.get(active_profile_snap, {})
        endpoint = self._effective_endpoint(prof)
        frames_list = list(frames or [])

        sg_ref = getattr(getattr(self, "rag_engine", None), "scene_graph", None)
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
                    metadata={"fast_path": True, "profile": active_profile_snap},
                )

        visual_poi_hints: List[Dict[str, Any]] = []
        valid_frames = [f for f in frames_list if f.image_b64 and not f.image_b64.startswith("[")]
        q_str = str(request.query_text or "")
        if valid_frames and any(k in q_str for k in _VISUAL_Q_HINTS):
            sg_path = getattr(self.rag_engine, "scene_graph_path", None)
            if sg_path is not None:
                try:
                    from starlette.concurrency import run_in_threadpool
                    from web_console.poi_photo_store import match_frame_against_poi_index

                    scene_dir = sg_path.parent
                    if (scene_dir / "poi_visual_index.json").is_file():
                        dir_hint = (
                            "left"
                            if any(k in q_str for k in ("左", "左边", "左侧"))
                            else ("right" if any(k in q_str for k in ("右", "右边", "右侧")) else "")
                        )
                        visual_poi_hints = await run_in_threadpool(
                            match_frame_against_poi_index,
                            scene_dir,
                            valid_frames[0].image_b64,
                            direction_hint=dir_hint,
                            vision_url=os.environ.get("X2_VISION_URL", "http://127.0.0.1:8120"),
                            top_k=3,
                        )
                except Exception:
                    visual_poi_hints = []

        rag_res = self.rag_engine.build_grounded_answer(
            query=request.query_text,
            room_id=request.room_id,
            poi_id=request.poi_id,
            audience_level=request.audience_level,
        )
        rag_hits = list(rag_res.get("hits") or [])
        scene_ctx = str(rag_res.get("scene_context", ""))

        round1_streamed = False
        live_ready = await self._probe_endpoint(endpoint)
        if live_ready:
            use_native_tools = prof.get("runtime") == "llama_cpp_openai"
            messages = self._build_messages(
                request,
                frames_list,
                rag_hits,
                scene_ctx,
                include_text_tool_protocol=not use_native_tools,
                visual_poi_hints=visual_poi_hints,
            )
            try:
                r1_delta_cb: Optional[Callable[[str], Awaitable[None]]] = None
                if on_text_delta is not None:
                    async def _r1_delta(d: str) -> None:
                        nonlocal round1_streamed
                        if d:
                            round1_streamed = True
                        await on_text_delta(d)
                    r1_delta_cb = _r1_delta

                out = await self._call_openai_stream(
                    endpoint,
                    prof,
                    messages,
                    include_tools=use_native_tools,
                    on_text_delta=r1_delta_cb,
                )
                tool_calls: List[ToolCall] = list(out["tool_calls"])
                reply = str(out["content"])
                if on_text_delta is not None and reply.strip():
                    round1_streamed = True
                tts_override_needed = False
                if not use_native_tools:
                    reply, tag_tools = _extract_tag_tool_calls(reply)
                    tool_calls.extend(tag_tools)

                q_txt = _normalize_spoken_room_digits(str(request.query_text or ""))
                sg_chk = getattr(getattr(self, "rag_engine", None), "scene_graph", None)
                filtered_tcs: List[ToolCall] = []
                for tc in tool_calls:
                    if tc.name == "navigate_to_room":
                        rid = str(tc.arguments.get("room_id", "")).strip()
                        pid = str(tc.arguments.get("poi_id", "")).strip()
                        rm_obj = sg_chk.get_room(rid) if (sg_chk and rid) else None
                        rm_name = str(getattr(rm_obj, "name", "") or "").strip()
                        mentioned_id = bool(
                            rid
                            and (
                                rid in q_txt
                                or (len(rid) == 4 and rid[-2:] in q_txt and ("18" in q_txt or "房" in q_txt or "室" in q_txt or "去" in q_txt))
                            )
                        )
                        mentioned_name = bool(
                            rm_name
                            and rm_name != "待录入资料"
                            and any(tok in q_txt for tok in re.split(r"[与及、\s/]+", rm_name) if len(tok) >= 2)
                        )
                        mentioned_poi = False
                        if sg_chk is not None and pid:
                            dev_obj = (getattr(sg_chk, "devices", None) or {}).get(pid)
                            if dev_obj is not None:
                                poi_toks = [str(getattr(dev_obj, "name", "") or "")] + [
                                    str(a or "") for a in (getattr(dev_obj, "aliases", None) or [])
                                ]
                                q_low_chk = q_txt.lower()
                                mentioned_poi = any(len(t.strip()) >= 2 and t.strip().lower() in q_low_chk for t in poi_toks)
                        if not mentioned_id and not mentioned_name and not mentioned_poi:
                            continue
                    filtered_tcs.append(tc)
                tool_calls = filtered_tcs

                telem_req = getattr(request, "robot_telemetry", None) or {}
                unbounded_now = bool(telem_req.get("unbounded_motion", False))
                extra_compound = _extract_explicit_compound_actions(
                    request.query_text,
                    tool_calls,
                    unbounded_motion=unbounded_now,
                    telemetry=telem_req,
                    scene_graph=sg_chk,
                )
                if extra_compound:
                    tool_calls.extend(extra_compound)

                extra_citations: List[str] = []
                exp_call = next((tc for tc in tool_calls if tc.name == "explain_device"), None)
                if exp_call is not None:
                    exp = self.rag_engine.get_device_explanation(
                        poi_id=str(exp_call.arguments.get("poi_id") or request.poi_id),
                        room_id=str(exp_call.arguments.get("room_id") or request.room_id),
                        audience_level=str(exp_call.arguments.get("audience_level") or request.audience_level),
                    )
                    if exp.get("grounded") and exp.get("explanation"):
                        extra_citations = list(exp.get("citations") or [])
                        if not reply or "explain_device" in reply or "正在为您执行" in reply or len(reply) < 30:
                            reply = str(exp["explanation"])
                            tts_override_needed = True

                status_call = next((tc for tc in tool_calls if tc.name == "get_robot_status"), None)
                if status_call is not None:
                    if not reply or "get_robot_status" in reply or "正在为您查询" in reply or len(reply) < 12:
                        reply = summarize_robot_telemetry_speech(telem_req)
                        tts_override_needed = True

                locate_res: Optional[Dict[str, Any]] = None
                locate_call = next((tc for tc in tool_calls if tc.name == "locate_object"), None)
                if locate_call is not None:
                    obj_name = str(locate_call.arguments.get("object_name") or request.query_text).strip()
                    prompt_en = str(locate_call.arguments.get("prompt_en") or "").strip()
                    locate_res = await self._execute_locate_object(
                        obj_name,
                        telemetry=getattr(request, "robot_telemetry", None),
                        prompt_en=prompt_en,
                    )
                    reply = str(locate_res.get("summary_cn") or reply)
                    tts_override_needed = True

                weather_res: Optional[Dict[str, Any]] = None
                weather_call = next((tc for tc in tool_calls if tc.name == "get_weather"), None)
                if weather_call is not None:
                    req_city = str(weather_call.arguments.get("city") or "").strip()
                    weather_res = await fetch_weather(city=req_city)
                    if weather_res.get("ok"):
                        reply, need_tts = await self._synthesize_tool_answer(
                            endpoint=endpoint,
                            prof=prof,
                            messages=messages,
                            user_query_text=request.query_text,
                            prompt_content=(
                                f"已调用 get_weather 获取到实时气象数据：{weather_res.get('summary_cn', '')}\n"
                                "请直接用 1-2 句亲切自然的中文口语播报给访客（不要提及函数名或工具名）。"
                            ),
                            fallback_reply=str(weather_res.get("summary_cn") or ""),
                            on_text_delta=on_text_delta,
                            prior_streamed=round1_streamed,
                        )
                        tts_override_needed = tts_override_needed or need_tts or round1_streamed
                        round1_streamed = True
                    else:
                        reply = str(weather_res.get("summary_cn") or "暂时无法获取实时天气。")
                        tts_override_needed = True

                web_res: Optional[Dict[str, Any]] = None
                web_call = next((tc for tc in tool_calls if tc.name == "web_search"), None)
                if web_call is not None:
                    sg_obj = getattr(self.rag_engine, "scene_graph", None)
                    orig_blocked, orig_reason = is_lab_restricted_query(request.query_text, sg_obj)
                    if orig_blocked:
                        web_res = {
                            "ok": False,
                            "blocked": True,
                            "reason": orig_reason,
                            "query": request.query_text,
                            "results": [],
                            "summary_cn": (
                                "抱歉，当前实验室官方资料库中暂未收录该实验室问题的确切参数；"
                                "为严格防止幻觉，系统已禁止通过公网检索实验室内部数据。"
                            ),
                        }
                    else:
                        req_q = str(web_call.arguments.get("query") or request.query_text).strip()
                        web_res = await search_web_snippets(req_q, scene_graph=sg_obj, max_results=3)
                    if web_res.get("ok"):
                        ctx_txt = str(web_res.get("context_text") or web_res.get("summary_cn") or "")
                        reply, need_tts = await self._synthesize_tool_answer(
                            endpoint=endpoint,
                            prof=prof,
                            messages=messages,
                            user_query_text=request.query_text,
                            prompt_content=(
                                f"已调用 web_search 检索到公开网络摘要（仅限公共信息）：\n{ctx_txt}\n"
                                "请严格基于以上摘要，用 2-3 句简练口语中文直接回答访客（每句<=25字，不要编造摘要外信息，不要提工具名）。"
                            ),
                            fallback_reply=str(web_res.get("summary_cn") or ""),
                            on_text_delta=on_text_delta,
                            prior_streamed=round1_streamed,
                        )
                        tts_override_needed = tts_override_needed or need_tts or round1_streamed
                        round1_streamed = True
                    else:
                        reply = str(web_res.get("summary_cn") or "抱歉，暂时无法联网检索该问题。")
                        tts_override_needed = True

                reply, action_cue = extract_action_tags(reply)

                is_visual_q_pre = any(k in (request.query_text or "") for k in _VISUAL_Q_HINTS)
                has_q_pre = _has_question_intent(request.query_text or "")
                valid_vis_imgs = [f for f in frames_list if f.image_b64 and not f.image_b64.startswith("[")]
                only_action_tools = bool(tool_calls) and all(tc.name in _CONCURRENT_ACTION_TOOLS for tc in tool_calls)
                brief_ack_only = (not reply) or (
                    len(reply) <= 18
                    and any(k in reply for k in ("好的", "正在为您", "已为您", "向前", "后退", "转向", "移动"))
                )
                if only_action_tools and brief_ack_only and (has_q_pre or (is_visual_q_pre and valid_vis_imgs)):
                    q_prompt = (
                        "用户刚才在同一句话里既提了问题又下达了动作指令（动作已在后台并行执行，无需再重复调用工具）。"
                        "请仅针对用户问题中的提问/看图/知识/状态部分，用 1-3 句简练自然的中文直接作答，并在结尾简短说明正在同步执行对应动作。"
                    )
                    qa_part, need_tts_qa = await self._synthesize_tool_answer(
                        endpoint=endpoint,
                        prof=prof,
                        messages=messages,
                        user_query_text=request.query_text,
                        prompt_content=q_prompt,
                        fallback_reply="",
                        on_text_delta=on_text_delta,
                        keep_user_multimodal=bool(valid_vis_imgs),
                        prior_streamed=round1_streamed,
                    )
                    if qa_part:
                        qa_clean, qa_cue = extract_action_tags(qa_part)
                        if qa_cue:
                            action_cue = {**action_cue, **qa_cue}
                        reply = qa_clean
                        tts_override_needed = True if (need_tts_qa or round1_streamed) else tts_override_needed

                if not reply and tool_calls:
                    tts_override_needed = True
                    if len(tool_calls) > 1:
                        reply = f"好的，我按顺序为您执行这 {len(tool_calls)} 项操作。"
                    else:
                        reply = self._fallback_tool_reply(
                            tool_calls[0],
                            request,
                            locate_res=locate_res,
                            weather_res=weather_res,
                            web_res=web_res,
                        )

                has_telem = bool(telem_req)
                status_grounded = (has_telem and _is_status_query(request.query_text)) or _is_time_query(request.query_text)
                web_blocked = bool(web_res and web_res.get("blocked"))
                web_failed = bool(web_res and not web_res.get("ok"))
                weather_failed = bool(weather_res and not weather_res.get("ok"))
                effective_tool_calls = [
                    tc
                    for tc in tool_calls
                    if not (
                        (tc.name == "web_search" and (web_blocked or web_failed))
                        or (tc.name == "get_weather" and weather_failed)
                        or tc.name == "locate_object"  # Already executed by the onboard locator RPC.
                    )
                ]
                is_visual_q = any(k in (request.query_text or "") for k in _VISUAL_Q_HINTS)
                has_explicit_frames = bool(frames_list) and any(
                    str(getattr(f, "reason", "")) == "browser_stream" or bool(getattr(f, "is_hd", False))
                    for f in frames_list
                )
                visual_grounded = bool(frames_list) and (is_visual_q or has_explicit_frames) and not web_failed and not weather_failed
                if locate_res is not None:
                    grounded = bool(locate_res.get("found"))
                    confidence = 0.9 if grounded else 0.4
                elif web_blocked or web_failed or weather_failed:
                    grounded = False
                    confidence = min(float(rag_res["confidence"]), 0.35)
                elif not rag_res["grounded"] and not effective_tool_calls and not visual_grounded and not status_grounded:
                    grounded = False
                    confidence = float(rag_res["confidence"])
                else:
                    grounded = bool(rag_res["grounded"] or effective_tool_calls or visual_grounded or status_grounded)
                    confidence = max(float(rag_res["confidence"]), 0.9 if (effective_tool_calls or status_grounded) else 0.75)

                merged_citations = list(dict.fromkeys([*extra_citations, *(rag_res.get("citations") or [])]))
                resp_meta: Dict[str, Any] = {
                    "profile": active_profile_snap,
                    "runtime": prof.get("runtime", ""),
                    "frames_attached": len(frames_list),
                    "mock_inference": False,
                    "context_budget": get_last_prompt_budget(),
                    "first_any_ms": out["first_any_ms"],
                    "ttft_answer_ms": out["ttft_answer_ms"],
                    "reasoning_chars": len(out["reasoning"]),
                }
                if tts_override_needed:
                    resp_meta["tts_override_needed"] = True
                if action_cue:
                    resp_meta["action_cue"] = action_cue
                if locate_res is not None:
                    resp_meta["locate_result"] = locate_res
                if weather_res is not None:
                    resp_meta["weather_result"] = weather_res
                if web_res is not None:
                    resp_meta["web_search_result"] = web_res
                if out.get("first_audio_ms") is not None:
                    resp_meta["first_audio_ms"] = out["first_audio_ms"]
                if out.get("inline_wav_chars"):
                    resp_meta["inline_wav_chars"] = int(out["inline_wav_chars"])

                return BrainResponse(
                    reply_text=reply,
                    backend_name=self.backend_name,
                    grounded=grounded,
                    confidence=confidence,
                    latency_ms=round((time.perf_counter() - t0) * 1000.0, 2),
                    citations=merged_citations,
                    tool_calls=effective_tool_calls,
                    metadata=resp_meta,
                )
            except Exception as exc:
                self._probe_cache.pop(endpoint, None)
                if not self.allow_mock:
                    raise RuntimeError(f"Live inference failed on {endpoint}: {exc}") from exc

        if not self.allow_mock:
            raise RuntimeError(f"Live inference endpoint unreachable: {endpoint}")

        # Dry-run fallback when llama-server is offline
        tool_calls = _infer_tool_calls(request.query_text, scene_graph=sg_ref)
        locate_res_mock: Optional[Dict[str, Any]] = None
        if tool_calls and (
            tool_calls[0].name in ("get_weather",)
            or (tool_calls[0].name == "get_robot_status" and bool(getattr(request, "robot_telemetry", None)))
            or tool_calls[0].name == "locate_object"
            or not rag_res["grounded"]
        ):
            first = tool_calls[0]
            if first.name == "navigate_to_room":
                reply = f"好的，我现在带您前往 {first.arguments['room_id']} 房间。"
                grounded, confidence = True, 0.95
            elif first.name == "set_expression":
                reply = "好的，已为您切换表情。"
                grounded, confidence = True, 0.95
            elif first.name == "get_robot_status":
                reply = summarize_robot_telemetry_speech(getattr(request, "robot_telemetry", None) or {})
                grounded = bool(getattr(request, "robot_telemetry", None))
                confidence = 0.95 if grounded else 0.3
            elif first.name == "get_weather":
                wcfg = get_web_search_config()
                city = str(first.arguments.get("city") or wcfg.get("default_city") or "珠海")
                if not wcfg.get("enabled"):
                    reply = "当前已关闭联网查询功能，暂时无法查询实时天气，您可以随时在 Web 中控台重新开启。"
                    grounded, confidence = False, 0.4
                else:
                    reply = f"好的，当前处于离线演练模式，无法连接外网查询{city}实时天气。"
                    grounded, confidence = True, 0.8
            elif first.name == "locate_object":
                locate_res_mock = await self._execute_locate_object(
                    str(first.arguments.get("object_name") or request.query_text),
                    telemetry=getattr(request, "robot_telemetry", None),
                    prompt_en=str(first.arguments.get("prompt_en") or ""),
                )
                reply = str(locate_res_mock.get("summary_cn") or "已完成视觉定位。")
                grounded = bool(locate_res_mock.get("found"))
                confidence = 0.9 if grounded else 0.4
            else:
                reply = f"好的，已收到指令，正在为您执行 {first.name}。"
                grounded, confidence = True, 0.95
        elif any(k in request.query_text for k in ("现在几点", "今天几号", "几月几号", "星期几", "周几", "当前时间")) and not rag_res["grounded"]:
            reply = f"现在是 {format_local_time_context()}。"
            grounded, confidence = True, 0.95
        else:
            reply = str(rag_res["answer"])
            grounded = bool(rag_res["grounded"])
            confidence = float(rag_res["confidence"])

        reply, mock_action_cue = extract_action_tags(reply)
        latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        dry_meta: Dict[str, Any] = {
            "profile": self.active_profile,
            "frames_attached": len(frames_list),
            "mock_inference": True,
            "ttft_answer_ms": latency_ms,
        }
        if mock_action_cue:
            dry_meta["action_cue"] = mock_action_cue
        if round1_streamed:
            dry_meta["tts_override_needed"] = True
        if locate_res_mock is not None:
            dry_meta["locate_result"] = locate_res_mock
        return BrainResponse(
            reply_text=reply,
            backend_name=self.backend_name,
            grounded=grounded,
            confidence=confidence,
            latency_ms=latency_ms,
            citations=list(rag_res.get("citations") or []),
            tool_calls=[tc for tc in tool_calls if tc.name != "locate_object"],
            metadata=dry_meta,
        )
