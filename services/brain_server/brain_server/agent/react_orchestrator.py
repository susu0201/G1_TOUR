"""ReAct agent orchestrator coordinating LLM reasoning, MCP tool execution, and safety policy."""

from __future__ import annotations

import inspect
import json
import re
import time
from typing import Any, Awaitable, Callable, Dict, List, Optional, Tuple

from ..adapters.prompt_builder import build_contextual_walk_hint
from ..prompt_config import get_prompt_config
from .autonomy_policy import AutonomyPolicyState
from .mcp_client import EmbodiedMcpClient
from .working_memory import TaskState, WorkingMemoryStore

LlmStepFn = Callable[[List[Dict[str, Any]], List[Dict[str, Any]]], Any]
EventCallback = Callable[[Dict[str, Any]], Any]

_MD_DECORATION_RE = re.compile(r"[*`#_]+")
_ACTION_PROMISE_RE = re.compile(r"(这就|带您去|带你去|我去找|正在前往|准备前往|走过去|过去看看|转向|前进|后退|回到待机)")
_MOVE_GOAL_RE = re.compile(
    r"^(?!.*(?:吗|呢|\?|？|在哪|哪里|多远|怎么去|为什么|别|不要|不去))(?=.*(?:带我去|带我们去|前往|导航|走过去|靠近|去找|去看看|回到待机|回待机|去\s*18\d\d|往[前后左右]走|左转|右转|转\d|走\d|迈\d)).+"
)
_NON_IDEMPOTENT_PHYSICAL_TOOLS = frozenset(
    {
        "nav.navigate_to_node",
        "nav.explore_room_for_object",
        "motion.move_relative",
        "motion.turn_body",
        "motion.turn_and_approach",
        "body.play_gesture",
    }
)
_ASYNC_ACTION_TOOLS = frozenset(
    {
        "nav.navigate_to_node",
        "nav.explore_room_for_object",
        "motion.move_relative",
        "motion.turn_body",
        "motion.turn_and_approach",
        "speech.explain_node",
        "body.play_gesture",
        "body.stop_gesture",
        "body.set_expression",
        "safety.stop_all",
    }
)


def _clean_spoken_reply(text: str) -> str:
    """Strip Markdown bullets/bold markers so TTS & UI get clean natural spoken Chinese."""
    s = str(text or "").strip()
    if not s:
        return ""
    lines = [re.sub(r"^\s*[-*•\d+\.]+\s+", "", ln).strip() for ln in s.splitlines()]
    joined = " ".join(ln for ln in lines if ln)
    joined = _MD_DECORATION_RE.sub("", joined)
    return re.sub(r"\s{2,}", " ", joined).strip()


def _normalize_tool_calls(raw_calls: Any, step: int) -> List[Tuple[str, str, Dict[str, Any]]]:
    """Normalize tool calls from dict/OpenAI payloads or ToolCall dataclasses."""
    normalized: List[Tuple[str, str, Dict[str, Any]]] = []
    for idx, tc in enumerate(raw_calls or []):
        call_id = f"call_{step}_{idx}"
        name = ""
        raw_args: Any = {}

        if isinstance(tc, dict):
            if tc.get("id"):
                call_id = str(tc["id"])
            fn = tc.get("function")
            if isinstance(fn, dict):
                name = str(fn.get("name") or "").strip()
                raw_args = fn.get("arguments")
            else:
                name = str(tc.get("name") or "").strip()
                raw_args = tc.get("arguments")
        else:
            name = str(getattr(tc, "name", "") or "").strip()
            raw_args = getattr(tc, "arguments", {})
            if getattr(tc, "id", None):
                call_id = str(getattr(tc, "id"))

        if not name:
            continue

        if isinstance(raw_args, str):
            try:
                parsed = json.loads(raw_args) if raw_args.strip() else {}
                args = parsed if isinstance(parsed, dict) else {"value": parsed}
            except json.JSONDecodeError:
                args = {"raw": raw_args}
        elif isinstance(raw_args, dict):
            args = dict(raw_args)
        else:
            args = {}

        normalized.append((call_id, name, args))
    return normalized


def _build_system_prompt(
    *,
    autonomy_state: Dict[str, Any],
    room_id: str,
    telemetry: Optional[Dict[str, Any]],
    scene_graph: Any = None,
) -> str:
    telem = telemetry or {}
    cfg_sections = {}
    try:
        cfg_sections = get_prompt_config().get("sections") or {}
    except Exception:
        cfg_sections = {}

    room_keys = sorted(getattr(scene_graph, "rooms", {}).keys()) if scene_graph is not None and getattr(scene_graph, "rooms", None) else []
    scene_scope = (
        f"{getattr(scene_graph, 'floor_name', '18F')}（{'、'.join(room_keys[:6])}）"
        if room_keys
        else "18F 科研实验室"
    )
    persona_raw = str(cfg_sections.get("persona") or "你是智元灵犀 X2 Ultra 展厅现场导览伙伴，性格开朗自然，像一位熟悉的同事在边走边聊。")
    persona = persona_raw.replace("{scene_scope}", scene_scope)
    spoken_raw = str(cfg_sections.get("spoken_style") or "").replace("{scene_scope}", scene_scope).replace("{audience_level}", "standard")

    parts = [
        persona,
        "工作规则：",
        "1. 这是一场真实的语音对话：常规确认与问答只用 1~2 句简短自然的口语（尽量 45 字以内），严禁使用 Markdown（**、#、列表符），不要背诵工具名、英文括号注释或内部 ID。",
        "2. 只要涉及前往某地、移动、转向、找物体或做动作，必须**真正调用对应 MCP 工具**；严禁嘴上说“这就去/正在前往”却不调用工具！",
        "3. `nav.navigate_to_node` / `motion.*` / `body.*` 均属于**异步启动**动作：只要工具返回 `ok=True`（或 `dispatched_async=True`），就表示机器人已经开始执行！请**立刻简短回复用户并结束**，**绝对不要重复调用 `telemetry.get_state` 等待到达**！",
        "4. 若目标已是下面场景目录里的已知房间或设备，优先直接调用 `nav.navigate_to_node(room_id=..., node_id=...)` 或 `speech.explain_node`，不必多此一举先搜图或绕圈。",
        "5. 若用户刚在对话中看到某物体并说“走过去/过去看看/带我过去”，或说“去门口/到大门”，**严禁**只调小步盲走 `motion.move_relative(0.35)`；必须先用 `scene_graph.query` / `vision.observe_and_locate` / `skill.active_visual_search` 找准位置后调用 `motion.turn_and_approach` 或 `nav.navigate_to_node`！",
        "6. 若工具返回 `POLICY_DENIED` 或 `SAFETY_BLOCKED`，直接用自然口语如实说明（如底盘未解锁/权限为仅问答），严禁编造已完成。",
        f"当前自主权限等级: {autonomy_state.get('autonomy_level')} (require_confirm_for_nav={bool(autonomy_state.get('require_confirm_for_nav', False))})。",
    ]
    if spoken_raw:
        parts.append(f"口语风格要求：{spoken_raw}")
    if scene_graph is not None:
        cat_lines: List[str] = []
        if getattr(scene_graph, "rooms", None):
            r_str = "、".join(f"{rid}:{getattr(r, 'name', rid)}" for rid, r in list(scene_graph.rooms.items())[:8])
            cat_lines.append(f"已标定房间: {r_str}")
        if getattr(scene_graph, "devices", None):
            d_str = "、".join(
                f"{getattr(d, 'name', pid)}[node_id={pid},room={getattr(d, 'room_id', '')}]"
                for pid, d in list(scene_graph.devices.items())[:16]
            )
            cat_lines.append(f"已标定设备: {d_str}")
        if cat_lines:
            parts.append("【当前已标定场景目录（可直接导航）】\n" + "\n".join(cat_lines))
    if room_id:
        parts.append(f"当前所在区域: {room_id}。")
    if telem:
        summary_items = []
        for key in ("battery_pct", "estop", "enable_locomotion", "enable_gestures", "current_room"):
            if key in telem:
                summary_items.append(f"{key}={telem[key]}")
        if summary_items:
            parts.append("实时本体遥测: " + ", ".join(summary_items) + "。")
    return "\n".join(parts)


class ReActOrchestrator:
    """Bounded multi-step ReAct orchestrator over EmbodiedMcpClient and WorkingMemoryStore."""

    def __init__(
        self,
        mcp_client: EmbodiedMcpClient,
        working_memory: WorkingMemoryStore,
        policy_state: AutonomyPolicyState,
        max_steps: int = 8,
        llm_step_fn: Optional[LlmStepFn] = None,
        scene_graph_getter: Optional[Callable[[], Any]] = None,
    ) -> None:
        self.mcp_client = mcp_client
        self.working_memory = working_memory
        self.policy_state = policy_state
        self.max_steps = max(1, int(max_steps))
        self.llm_step_fn = llm_step_fn
        self.scene_graph_getter = scene_graph_getter

    async def _emit(
        self,
        task_id: str,
        event: Dict[str, Any],
        on_event: Optional[EventCallback],
    ) -> None:
        ev = dict(event)
        ev.setdefault("ts", time.time())
        self.working_memory.append_event(task_id, ev)
        if on_event is not None:
            res = on_event(ev)
            if inspect.isawaitable(res):
                await res

    async def _maybe_await(self, value: Any) -> Any:
        if inspect.isawaitable(value):
            return await value
        return value

    async def _call_stop_all(self, telemetry: Optional[Dict[str, Any]]) -> None:
        try:
            await self._maybe_await(
                self.mcp_client.call_tool(
                    "safety.stop_all",
                    {"reason": "task_cancelled"},
                    cancel_event=None,
                    telemetry=telemetry,
                )
            )
        except Exception:
            pass

    async def _finish_cancelled(
        self,
        task: TaskState,
        steps_used: int,
        telemetry: Optional[Dict[str, Any]],
        on_event: Optional[EventCallback],
    ) -> Dict[str, Any]:
        cancel_reply = "好的，已取消当前任务并触发安全停止。"
        await self._call_stop_all(telemetry)
        subgoals = [{"id": "sg_1", "title": task.goal, "status": "cancelled"}]
        self.working_memory.update_subgoals(task.task_id, subgoals)
        await self._emit(
            task.task_id,
            {
                "type": "agent_step",
                "task_id": task.task_id,
                "step": steps_used,
                "status": "cancelled",
                "summary": cancel_reply,
            },
            on_event,
        )
        self.working_memory.finish_task(task.task_id, "cancelled", final_reply=cancel_reply)
        snap = self.working_memory.get_task(task.task_id).to_dict()  # type: ignore[union-attr]
        return {
            "task_id": task.task_id,
            "trace_id": str(getattr(task, "trace_id", "")),
            "generation": int(getattr(task, "generation", 0)),
            "status": "cancelled",
            "reply_text": cancel_reply,
            "subgoals": snap["subgoals"],
            "trace_events": snap["trace_events"],
            "steps_used": steps_used,
        }

    def _is_task_cancelled_or_stale(self, task: TaskState) -> bool:
        if task.cancel_event.is_set():
            return True
        if hasattr(self.working_memory, "is_current_generation"):
            return not bool(self.working_memory.is_current_generation(task.session_id, task.generation))
        return False

    async def run_goal(
        self,
        *,
        session_id: str,
        query_text: str,
        telemetry: Optional[Dict[str, Any]] = None,
        room_id: str = "",
        trace_id: str = "",
        on_event: Optional[EventCallback] = None,
    ) -> Dict[str, Any]:
        """Execute a bounded ReAct reasoning/tool-calling loop for a user goal."""
        if self.llm_step_fn is None:
            raise RuntimeError("llm_step_fn must be configured before calling run_goal")

        policy = self.policy_state.get_state()
        autonomy_level = str(policy["autonomy_level"])
        initial_subgoals = [{"id": "sg_1", "title": query_text, "status": "in_progress"}]
        task = self.working_memory.create_task(
            session_id=session_id,
            goal=query_text,
            autonomy_level=autonomy_level,
            subgoals=initial_subgoals,
            trace_id=trace_id,
        )
        t_meta = {"trace_id": str(task.trace_id), "generation": int(task.generation)}

        await self._emit(
            task.task_id,
            {
                "type": "agent_plan",
                "task_id": task.task_id,
                "session_id": task.session_id,
                "goal": query_text,
                "autonomy_level": autonomy_level,
                "subgoals": initial_subgoals,
                "max_steps": self.max_steps,
                **t_meta,
            },
            on_event,
        )

        sg_obj = self.scene_graph_getter() if callable(getattr(self, "scene_graph_getter", None)) else None
        messages: List[Dict[str, Any]] = [
            {
                "role": "system",
                "content": _build_system_prompt(
                    autonomy_state=policy,
                    room_id=room_id,
                    telemetry=telemetry,
                    scene_graph=sg_obj,
                ),
            }
        ]
        recent_turns = self.working_memory.get_recent_turns(session_id, limit=6)
        for turn in recent_turns:
            messages.append({"role": turn["role"], "content": turn["text"]})
        walk_hint = build_contextual_walk_hint(query_text, recent_turns)
        messages.append({"role": "user", "content": f"{query_text}\n{walk_hint}" if walk_hint else query_text})

        steps_used = 0
        executed_actions: List[Tuple[str, bool, str]] = []
        executed_physical_calls: set[Tuple[str, str]] = set()
        consecutive_telemetry_polls = 0
        action_hallucination_retried = False
        needs_move_tool = bool(_MOVE_GOAL_RE.match(str(query_text or "").strip())) and autonomy_level != "L0_QA_ONLY"

        async def _finish_with_reply(reply_txt: str, step_num: int) -> Dict[str, Any]:
            clean_rep = _clean_spoken_reply(reply_txt) or "好嘞，已经开始处理了。"
            done_subgoals = [{"id": "sg_1", "title": query_text, "status": "completed"}]
            self.working_memory.update_subgoals(task.task_id, done_subgoals)
            await self._emit(
                task.task_id,
                {
                    "type": "agent_step",
                    "task_id": task.task_id,
                    "step": step_num,
                    "status": "completed",
                    "summary": clean_rep,
                    **t_meta,
                },
                on_event,
            )
            self.working_memory.finish_task(task.task_id, "completed", final_reply=clean_rep)
            self.working_memory.record_turn(session_id, "user", query_text)
            self.working_memory.record_turn(session_id, "assistant", clean_rep)
            snap = self.working_memory.get_task(task.task_id).to_dict()  # type: ignore[union-attr]
            return {
                "task_id": task.task_id,
                "status": "completed",
                "reply_text": clean_rep,
                "subgoals": snap["subgoals"],
                "trace_events": snap["trace_events"],
                "steps_used": steps_used,
                **t_meta,
            }

        for step in range(1, self.max_steps + 1):
            if self._is_task_cancelled_or_stale(task):
                return await self._finish_cancelled(task, steps_used, telemetry, on_event)

            steps_used = step
            openai_tools = await self._maybe_await(
                self.mcp_client.to_openai_tools(autonomy_level=autonomy_level)
            )
            llm_out = await self._maybe_await(self.llm_step_fn(messages, openai_tools))

            if self._is_task_cancelled_or_stale(task):
                return await self._finish_cancelled(task, steps_used, telemetry, on_event)

            content = str((llm_out or {}).get("content") or "").strip()
            tool_calls = _normalize_tool_calls((llm_out or {}).get("tool_calls"), step)

            if not tool_calls:
                # Guard against LLM saying "好的，我这就过去" without calling any motion/nav tool
                if (
                    needs_move_tool
                    and not executed_actions
                    and not action_hallucination_retried
                    and step < self.max_steps
                    and _ACTION_PROMISE_RE.search(content)
                ):
                    action_hallucination_retried = True
                    messages.append({"role": "assistant", "content": content})
                    messages.append(
                        {
                            "role": "user",
                            "content": "你刚才只回复了文字，没有调用任何导航或运动 MCP 工具，机器人身体并没有动。请立刻调用对应的工具（如 nav.navigate_to_node 或 motion.*）真实执行！",
                        }
                    )
                    continue
                return await _finish_with_reply(content, step)

            # Break telemetry polling loop immediately if an async physical action already succeeded
            has_succeeded_async = any(ok and name in _ASYNC_ACTION_TOOLS for name, ok, _ in executed_actions)
            if has_succeeded_async and all(tname == "telemetry.get_state" for _, tname, _ in tool_calls):
                consecutive_telemetry_polls += 1
                if consecutive_telemetry_polls >= 1:
                    last_ok_summary = next(
                        (s for name, ok, s in reversed(executed_actions) if ok and name in _ASYNC_ACTION_TOOLS),
                        "",
                    )
                    messages.append(
                        {
                            "role": "user",
                            "content": "异步动作已经成功下发并正在执行，请直接用1句简短自然的中文口语向用户确认（不要再调用工具）。",
                        }
                    )
                    synth = await self._maybe_await(self.llm_step_fn(messages, []))
                    synth_txt = str((synth or {}).get("content") or "").strip() or last_ok_summary or "好嘞，已经在过去的路上了。"
                    return await _finish_with_reply(synth_txt, step)

            messages.append(
                {
                    "role": "assistant",
                    "content": content,
                    "tool_calls": [
                        {
                            "id": cid,
                            "type": "function",
                            "function": {
                                "name": tname,
                                "arguments": json.dumps(targs, ensure_ascii=False),
                            },
                        }
                        for cid, tname, targs in tool_calls
                    ],
                }
            )

            for cid, tname, targs in tool_calls:
                if self._is_task_cancelled_or_stale(task):
                    return await self._finish_cancelled(task, steps_used, telemetry, on_event)

                await self._emit(
                    task.task_id,
                    {
                        "type": "agent_step",
                        "task_id": task.task_id,
                        "step": step,
                        "status": "running",
                        "tool_name": tname,
                        **t_meta,
                    },
                    on_event,
                )
                await self._emit(
                    task.task_id,
                    {
                        "type": "mcp_tool_call",
                        "task_id": task.task_id,
                        "step": step,
                        "call_id": cid,
                        "name": tname,
                        "arguments": targs,
                        **t_meta,
                    },
                    on_event,
                )

                t_call0 = time.perf_counter()
                phys_sig = (tname, json.dumps(targs, ensure_ascii=False, sort_keys=True))
                if tname in _NON_IDEMPOTENT_PHYSICAL_TOOLS and phys_sig in executed_physical_calls:
                    result = {
                        "ok": False,
                        "code": "DUPLICATE_ACTION_BLOCKED",
                        "human_summary": "已阻止重复下发物理动作指令。",
                    }
                    await self._emit(
                        task.task_id,
                        {
                            "type": "policy_gate",
                            "task_id": task.task_id,
                            "step": step,
                            "tool_name": tname,
                            "code": "DUPLICATE_ACTION_BLOCKED",
                            "reason": "duplicate_non_idempotent_physical_tool",
                            "autonomy_level": autonomy_level,
                            **t_meta,
                        },
                        on_event,
                    )
                else:
                    if tname in _NON_IDEMPOTENT_PHYSICAL_TOOLS:
                        executed_physical_calls.add(phys_sig)
                    result = await self._maybe_await(
                        self.mcp_client.call_tool(
                            tname,
                            targs,
                            cancel_event=task.cancel_event,
                            telemetry=telemetry,
                        )
                    )
                call_dur_ms = round((time.perf_counter() - t_call0) * 1000.0, 2)
                if not isinstance(result, dict):
                    result = {"ok": True, "code": "OK", "data": {"value": result}}

                code = str(result.get("code") or ("OK" if result.get("ok", True) else "ERROR"))
                ok_flag = bool(result.get("ok", False))
                summary_txt = str(result.get("human_summary") or result.get("message") or "").strip()
                executed_actions.append((tname, ok_flag, summary_txt))
                if tname == "telemetry.get_state":
                    consecutive_telemetry_polls += 1
                else:
                    consecutive_telemetry_polls = 0

                if code in ("POLICY_DENIED", "SAFETY_BLOCKED"):
                    await self._emit(
                        task.task_id,
                        {
                            "type": "policy_gate",
                            "task_id": task.task_id,
                            "step": step,
                            "tool_name": tname,
                            "code": code,
                            "reason": str(result.get("message") or result.get("error") or code),
                            "autonomy_level": autonomy_level,
                            **t_meta,
                        },
                        on_event,
                    )

                data = result.get("data") if isinstance(result.get("data"), dict) else {}
                if bool(data.get("bbox_xyxy")) or bool(data.get("found")):
                    await self._emit(
                        task.task_id,
                        {
                            "type": "vision_hit",
                            "task_id": task.task_id,
                            "step": step,
                            "tool_name": tname,
                            "found": bool(data.get("found", True)),
                            "bbox_xyxy": data.get("bbox_xyxy"),
                            "object_name": data.get("object_name") or data.get("label") or targs.get("object_name", ""),
                            "distance_m": data.get("distance_m"),
                            "bearing_deg": data.get("bearing_deg"),
                            **t_meta,
                        },
                        on_event,
                    )

                await self._emit(
                    task.task_id,
                    {
                        "type": "mcp_tool_result",
                        "task_id": task.task_id,
                        "step": step,
                        "call_id": cid,
                        "name": tname,
                        "ok": bool(result.get("ok", True)),
                        "code": code,
                        "duration_ms": call_dur_ms,
                        "result": result,
                        **t_meta,
                    },
                    on_event,
                )

                messages.append(
                    {
                        "role": "tool",
                        "tool_call_id": cid,
                        "name": tname,
                        "content": json.dumps(result, ensure_ascii=False),
                    }
                )

                if self._is_task_cancelled_or_stale(task) or code == "CANCELLED":
                    return await self._finish_cancelled(task, steps_used, telemetry, on_event)

        # Before failing on max_steps, synthesize a clean final answer if tools already ran (especially successful async nav/motion!)
        if executed_actions and not task.cancel_event.is_set():
            has_any_ok = any(ok for _, ok, _ in executed_actions)
            try:
                synth_msgs = list(messages) + [
                    {
                        "role": "user",
                        "content": "请根据上面已执行的工具结果，用1~2句自然简短的中文直接回复用户并结束任务。",
                    }
                ]
                synth = await self._maybe_await(self.llm_step_fn(synth_msgs, []))
                synth_txt = str((synth or {}).get("content") or "").strip()
                if synth_txt and has_any_ok:
                    return await _finish_with_reply(synth_txt, steps_used)
                if has_any_ok:
                    last_ok = next((s for _, ok, s in reversed(executed_actions) if ok and s), "好的，已经开始执行了。")
                    return await _finish_with_reply(last_ok, steps_used)
            except Exception:
                pass

        fallback_reply = "刚才查了一圈没能完成这个操作，您能换个说法或再确认一下吗？"
        failed_subgoals = [{"id": "sg_1", "title": query_text, "status": "failed"}]
        self.working_memory.update_subgoals(task.task_id, failed_subgoals)
        await self._emit(
            task.task_id,
            {
                "type": "agent_step",
                "task_id": task.task_id,
                "step": steps_used,
                "status": "failed",
                "reason": "max_steps_exceeded",
                "summary": fallback_reply,
            },
            on_event,
        )
        self.working_memory.finish_task(task.task_id, "failed", final_reply=fallback_reply)
        self.working_memory.record_turn(session_id, "user", query_text)
        self.working_memory.record_turn(session_id, "assistant", fallback_reply)
        snap = self.working_memory.get_task(task.task_id).to_dict()  # type: ignore[union-attr]
        return {
            "task_id": task.task_id,
            "status": "failed",
            "reply_text": fallback_reply,
            "subgoals": snap["subgoals"],
            "trace_events": snap["trace_events"],
            "steps_used": steps_used,
            **t_meta,
        }
