"""OpenAI-compatible SSE streaming client & incremental tag block filter for LocalOmniAdapter."""

from __future__ import annotations

import json
import re
import time
from typing import Any, Awaitable, Callable, Dict, List, Optional, Tuple

try:
    import httpx  # type: ignore
except ImportError:  # pragma: no cover - host tests without httpx
    httpx = None  # type: ignore

from ..schemas import ToolCall
from .prompt_builder import _build_openai_tools

TAG_TOOL_RE = re.compile(r"<tool_call>\s*(\{.*?\})\s*</tool_call>", re.DOTALL)
THINK_BLOCK_RE = re.compile(r"<think>(.*?)</think>\s*", re.DOTALL)


class _StreamingTagBlockFilter:
    """Incrementally strips <think>...</think> and <tool_call>...</tool_call> during SSE streaming."""

    def __init__(self, tags: Tuple[str, ...] = ("think", "tool_call")) -> None:
        self._buf: str = ""
        self._inside: Optional[str] = None
        self._tags = tags
        self._open_tags = tuple(f"<{t}>" for t in tags)
        self._max_open_len = max(len(t) for t in self._open_tags)

    def push(self, chunk: str) -> str:
        if not chunk:
            return ""
        self._buf += chunk
        out: List[str] = []
        while self._buf:
            if self._inside is not None:
                close_tag = f"</{self._inside}>"
                end_idx = self._buf.find(close_tag)
                if end_idx == -1:
                    keep = len(close_tag) - 1
                    if len(self._buf) > keep:
                        self._buf = self._buf[-keep:]
                    break
                self._buf = self._buf[end_idx + len(close_tag) :]
                self._inside = None
                continue

            lt_idx = self._buf.find("<")
            if lt_idx == -1:
                out.append(self._buf)
                self._buf = ""
                break
            if lt_idx > 0:
                out.append(self._buf[:lt_idx])
                self._buf = self._buf[lt_idx:]

            matched_tag: Optional[str] = None
            maybe_prefix = False
            for t in self._tags:
                ot = f"<{t}>"
                if self._buf.startswith(ot):
                    matched_tag = t
                    self._buf = self._buf[len(ot) :]
                    break
                if len(self._buf) < len(ot) and ot.startswith(self._buf):
                    maybe_prefix = True
            if matched_tag is not None:
                self._inside = matched_tag
                continue
            if maybe_prefix:
                break
            out.append(self._buf[0])
            self._buf = self._buf[1:]
        return "".join(out)

    def flush(self) -> str:
        if self._inside is not None:
            self._buf = ""
            return ""
        rem = self._buf
        self._buf = ""
        return rem


def _extract_tag_tool_calls(content: str) -> Tuple[str, List[ToolCall]]:
    """Extract <tool_call>...</tool_call> strictly from model output and strip tags from spoken text."""
    extracted: List[ToolCall] = []
    for match in TAG_TOOL_RE.findall(content):
        try:
            obj = json.loads(match)
            name = str(obj.get("name", "")).strip()
            args = dict(obj.get("arguments") or {})
            if name:
                extracted.append(ToolCall(name=name, arguments=args))
        except json.JSONDecodeError:
            continue
    cleaned = TAG_TOOL_RE.sub("", content).strip()
    return cleaned, extracted


async def call_openai_stream(
    *,
    endpoint_url: str,
    prof: Dict[str, Any],
    messages: List[Dict[str, Any]],
    scene_graph: Any = None,
    include_tools: bool = True,
    tools_override: Optional[List[Dict[str, Any]]] = None,
    on_text_delta: Optional[Callable[[str], Awaitable[None]]] = None,
    http_client: Any = None,
    api_key: str = "",
    extra_headers: Optional[Dict[str, str]] = None,
    timeout_s: float = 120.0,
    is_cloud_api: bool = False,
) -> Dict[str, Any]:
    if httpx is None:
        raise RuntimeError("httpx is required for live OpenAI SSE streaming")

    payload: Dict[str, Any] = {
        "model": str(prof.get("model_id", "local-model")),
        "messages": messages,
        "temperature": float(prof.get("temperature", 0.7)),
        "top_p": float(prof.get("top_p", 0.9)),
        "max_tokens": int(prof.get("max_tokens", 512)),
        "stream": True,
    }
    if include_tools:
        if tools_override is not None:
            payload["tools"] = list(tools_override)
        else:
            poi_ids = list(scene_graph.devices.keys()) if scene_graph is not None else None
            room_ids = list(scene_graph.rooms.keys()) if scene_graph is not None else None
            payload["tools"] = _build_openai_tools(poi_ids=poi_ids, room_ids=room_ids)
        payload["tool_choice"] = "auto"

    if not is_cloud_api:
        if prof.get("modalities"):
            payload["modalities"] = list(prof["modalities"])
        if "min_p" in prof:
            payload["min_p"] = float(prof["min_p"])
        if prof.get("thinking_mode") == "medium":
            payload["chat_template_kwargs"] = {"reasoning_effort": "medium"}
        elif prof.get("thinking_mode") == "nothink":
            payload["chat_template_kwargs"] = {"enable_thinking": False}
            if "reasoning_budget" in prof:
                payload["reasoning_budget"] = int(prof["reasoning_budget"])

    req_headers: Dict[str, str] = {}
    if api_key and str(api_key).strip():
        req_headers["Authorization"] = f"Bearer {str(api_key).strip()}"
    if extra_headers:
        for hk, hv in extra_headers.items():
            if str(hk).strip():
                req_headers[str(hk).strip()] = str(hv)

    t0 = time.perf_counter()
    first_any_ms: Optional[float] = None
    ttft_answer_ms: Optional[float] = None
    first_audio_ms: Optional[float] = None
    inline_wav_chars = 0
    in_inline_wav = False
    reasoning_buf: List[str] = []
    content_buf: List[str] = []
    tool_acc: Dict[int, Dict[str, str]] = {}
    stream_tag_filter = _StreamingTagBlockFilter() if on_text_delta is not None else None

    own_client = http_client is None
    eff_timeout = max(5.0, float(timeout_s or 120.0))
    client = http_client if not own_client else httpx.AsyncClient(timeout=eff_timeout)
    try:
        async with client.stream(
            "POST",
            f"{endpoint_url.rstrip('/')}/chat/completions",
            json=payload,
            headers=req_headers or None,
            timeout=eff_timeout,
        ) as resp:
            resp.raise_for_status()
            async for line in resp.aiter_lines():
                if not line or not line.startswith("data:"):
                    continue
                raw = line[5:].strip()
                if raw == "[DONE]":
                    break
                chunk = json.loads(raw)
                choices = chunk.get("choices") or []
                if not choices:
                    continue
                delta = choices[0].get("delta") or {}

                rc = delta.get("reasoning_content")
                if rc:
                    if first_any_ms is None:
                        first_any_ms = round((time.perf_counter() - t0) * 1000.0, 2)
                    reasoning_buf.append(rc)

                ct = delta.get("content")
                if ct:
                    now_ms = round((time.perf_counter() - t0) * 1000.0, 2)
                    if in_inline_wav:
                        inline_wav_chars += len(ct)
                    elif "UklGR" in ct:
                        wav_idx = ct.index("UklGR")
                        text_head = ct[:wav_idx]
                        if text_head:
                            if first_any_ms is None:
                                first_any_ms = now_ms
                            if ttft_answer_ms is None:
                                ttft_answer_ms = now_ms
                            content_buf.append(text_head)
                        in_inline_wav = True
                        if first_audio_ms is None:
                            first_audio_ms = now_ms
                        if first_any_ms is None:
                            first_any_ms = now_ms
                        inline_wav_chars += len(ct) - wav_idx
                    else:
                        if first_any_ms is None:
                            first_any_ms = now_ms
                        if ttft_answer_ms is None:
                            ttft_answer_ms = now_ms
                        content_buf.append(ct)
                        if on_text_delta is not None and stream_tag_filter is not None and not in_inline_wav:
                            filtered_ct = stream_tag_filter.push(ct)
                            if filtered_ct:
                                await on_text_delta(filtered_ct)

                tcs = delta.get("tool_calls") or []
                for tc in tcs:
                    now_ms = round((time.perf_counter() - t0) * 1000.0, 2)
                    if first_any_ms is None:
                        first_any_ms = now_ms
                    if ttft_answer_ms is None:
                        ttft_answer_ms = now_ms
                    idx = int(tc.get("index", 0))
                    entry = tool_acc.setdefault(idx, {"name": "", "arguments": ""})
                    fn = tc.get("function") or {}
                    if fn.get("name"):
                        entry["name"] += fn["name"]
                    if fn.get("arguments"):
                        entry["arguments"] += fn["arguments"]
    finally:
        if own_client:
            await client.aclose()

    if on_text_delta is not None and stream_tag_filter is not None:
        tail_ct = stream_tag_filter.flush()
        if tail_ct:
            await on_text_delta(tail_ct)

    total_ms = round((time.perf_counter() - t0) * 1000.0, 2)
    parsed_tools: List[ToolCall] = []
    for idx in sorted(tool_acc.keys()):
        raw_entry = tool_acc[idx]
        try:
            args = json.loads(raw_entry["arguments"]) if raw_entry["arguments"] else {}
        except json.JSONDecodeError:
            args = {"raw": raw_entry["arguments"]}
        if raw_entry["name"]:
            parsed_tools.append(ToolCall(name=raw_entry["name"], arguments=args))

    raw_content = "".join(content_buf)
    inline_thinks = [m.strip() for m in THINK_BLOCK_RE.findall(raw_content) if m.strip()]
    cleaned_content = THINK_BLOCK_RE.sub("", raw_content).strip()
    cleaned_content = re.sub(r"</?think>", "", cleaned_content).strip()
    reasoning_text = "".join(reasoning_buf).strip()
    if not reasoning_text and inline_thinks:
        reasoning_text = "\n".join(inline_thinks)

    return {
        "content": cleaned_content,
        "reasoning": reasoning_text,
        "tool_calls": parsed_tools,
        "first_any_ms": first_any_ms or total_ms,
        "ttft_answer_ms": ttft_answer_ms or total_ms,
        "total_ms": total_ms,
        "first_audio_ms": first_audio_ms,
        "inline_wav_chars": inline_wav_chars,
    }
