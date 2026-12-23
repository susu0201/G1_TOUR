"""Ultra-low-latency fast-path for unambiguous short embodied control commands.

Skips 27B LLM vision/text prefill when the user issues a short, crystal-clear
command (e.g. 停下 / 暂停 / 恢复导航 / 回到待机位 / 比个心 / 左转90度).
Never bypasses hardware safety checks (telemetry locomotion/gesture locks respected).
"""

from __future__ import annotations

import os
import re
from typing import Any, List, Optional, Tuple

from ..action_catalog import GESTURE_IMPERATIVE_RULES
from ..schemas import BrainRequest, ToolCall
from .prompt_builder import _VOL_SET_RE, explicit_motion, is_return_to_standby_intent, resolve_room_or_poi_intent

_FAST_NEG_RE = re.compile(r"不|别|禁止|取消不了|假如|如果|或者|还是|不要|吗|呢|\?|？")
_FAST_INFO_RE = re.compile(r"介绍|讲解|说明|什么|哪个|哪台|哪里|在哪|多远|为什么|怎么|几|多少|看图|照片|画面|前面|左边|右边|旁边")

_STOP_PHRASES = frozenset({"停", "停下", "停一下", "先停一下", "别动", "停下来", "立即停止", "停止运动", "站住"})
_PAUSE_PHRASES = frozenset({"暂停", "暂停导航", "暂停导览", "先暂停", "等一下", "稍等", "暂停一下"})
_RESUME_PHRASES = frozenset({"继续", "继续走", "恢复", "恢复导航", "继续导航", "继续导览", "恢复导览", "接着走"})


def _strip_politeness(text: str) -> str:
    s = re.sub(r"[\s，,。！!~～]+", "", str(text or "").strip())
    s = re.sub(r"^(?:请|麻烦|帮我|给我|你|小宇|宇树|G1|g1|小智|灵犀|机器人)+", "", s)
    s = re.sub(r"(?:吧|啊|呀|哦|哈|谢谢|好吗|行吗)+$", "", s)
    return s.strip()


def try_fast_path_control(
    request: BrainRequest,
    scene_graph: Any = None,
) -> Optional[Tuple[List[ToolCall], str]]:
    """Return `(tool_calls, reply_text)` in <1ms if query is an unambiguous short control command."""
    if os.environ.get("X2_ENABLE_FAST_PATH", "1").strip().lower() in ("0", "false", "off"):
        return None
    raw = str(request.query_text or "").strip()
    if not raw or len(raw) > 22:
        return None
    if _FAST_INFO_RE.search(raw):
        return None
    # Allow explicit 停下 / 不要动 checks carefully
    clean = _strip_politeness(raw)
    if not clean:
        return None

    telem = getattr(request, "robot_telemetry", None) or {}

    if clean in _STOP_PHRASES or raw in ("停下", "停下来", "别动", "不要动"):
        return [ToolCall(name="stop_motion", arguments={"reason": "voice_fast_stop"})], "好，我马上停稳。"

    if _FAST_NEG_RE.search(raw):
        return None

    if clean in _PAUSE_PHRASES:
        return [ToolCall(name="pause_tour", arguments={})], "好的，我先停一下，您随时叫我继续。"

    if clean in _RESUME_PHRASES:
        return [ToolCall(name="resume_tour", arguments={})], "好嘞，咱们接着往下走！"

    if is_return_to_standby_intent(raw):
        return [ToolCall(name="return_to_standby", arguments={})], "好嘞，我这就回大厅待机位啦。"

    # Volume fast-path
    m_vol = _VOL_SET_RE.search(raw)
    if m_vol and len(clean) <= 12:
        vol = max(0, min(100, int(m_vol.group(1))))
        return [ToolCall(name="set_volume", arguments={"volume": vol})], f"好，音量帮您调到 {vol}% 了。"
    if clean in ("声音大一点", "大声一点", "音量调大", "提高音量", "调高音量"):
        return [ToolCall(name="set_volume", arguments={"delta": 15})], "好嘞，声音调大一点。"
    if clean in ("声音小一点", "小声一点", "音量调小", "降低音量", "调低音量", "小声点"):
        return [ToolCall(name="set_volume", arguments={"delta": -15})], "好，我小声一点。"

    # Pure relative motion / rotation (strictly single unambiguous clause)
    unbounded = bool(telem.get("unbounded_motion", False))
    mot = explicit_motion(raw, unbounded)
    if mot and len(mot) == 1 and "手势" not in raw and "表情" not in raw and "然后" not in raw:
        tc = mot[0][1]
        if telem.get("enable_locomotion") is False:
            return [tc], "我现在底盘还锁着呢，麻烦在中控台解锁自主微动后再试。"
        if tc.name == "turn_body":
            ang = float(tc.arguments.get("angle_deg") or 0.0)
            ang_s = str(int(round(ang))) if abs(ang - round(ang)) < 0.05 else str(round(ang, 1))
            direction = "左转" if ang >= 0 else "右转"
            return [tc], f"好嘞，我{direction} {ang_s.lstrip('-')} 度。"
        if tc.name == "move_relative":
            dx = float(tc.arguments.get("dx_m") or 0.0)
            dy = float(tc.arguments.get("dy_m") or 0.0)
            if abs(dx) >= abs(dy):
                verb = "往前走" if dx >= 0 else "后退"
                return [tc], f"好嘞，我注意安全{verb} {round(abs(dx), 2)} 米。"
            verb = "往左移" if dy >= 0 else "往右移"
            return [tc], f"好嘞，我{verb} {round(abs(dy), 2)} 米。"

    # Pure explicit gesture command
    if not any(k in raw for k in ("然后", "再", "并且", "顺便", "走", "转", "去", "找")):
        for kws, gid in GESTURE_IMPERATIVE_RULES:
            if any(clean == _strip_politeness(k) or clean == k for k in kws):
                if telem.get("enable_gestures") is False:
                    return [ToolCall(name="play_gesture", arguments={"gesture_id": gid})], "手势现在锁着呢，麻烦先在中控台解锁手势。"
                return [ToolCall(name="play_gesture", arguments={"gesture_id": gid})], "好嘞，看我的！"

    # Direct unambiguous navigation to calibrated room/POI
    if (
        scene_graph is not None
        and not any(k in raw for k in ("然后", "再", "并且", "顺便", "介绍", "讲解"))
    ):
        nav_tc = resolve_room_or_poi_intent(raw, scene_graph=scene_graph)
        if nav_tc is not None:
            rid = str(nav_tc.arguments.get("room_id") or "")
            pid = str(nav_tc.arguments.get("poi_id") or "")
            devices = getattr(scene_graph, "devices", None) or {}
            rooms = getattr(scene_graph, "rooms", None) or {}
            if pid and pid in devices:
                pname = str(getattr(devices[pid], "name", "") or pid)
                return [nav_tc], f"好嘞，我这就带您去看看{pname}。"
            rm = rooms.get(rid)
            rname = str(getattr(rm, "name", "") or "").strip() if rm is not None else ""
            if rname and rname != "待录入资料":
                return [nav_tc], f"好嘞，我这就带您去{rid}{rname}。"
            if rid:
                return [nav_tc], f"好嘞，我这就带您去{rid}看看。"

    return None
