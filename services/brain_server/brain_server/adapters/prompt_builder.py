"""Prompt construction, telemetry formatting, tool schemas, and compound imperative recovery for LocalOmniAdapter."""

from __future__ import annotations

import base64
import io
import os
import re
import threading
from typing import Any, Dict, List, Optional, Tuple

from ..action_catalog import (
    GESTURE_IMPERATIVE_RULES,
    PROMPT_EXPRESSION_CUES,
    PROMPT_GESTURE_CUES,
    TOOL_EXPRESSION_IDS,
    TOOL_GESTURE_IDS,
)
from ..prompt_config import get_prompt_config
from ..schemas import BrainRequest, TOUR_FUNCTION_TOOLS, ToolCall, VisionFrame
from ..vision_detector import expand_object_prompts
from ..vision_sampler import VISUAL_QUERY_KEYWORDS
from ..web_tools import format_local_time_context, get_web_search_config, is_lab_restricted_query

ROOM_RE = re.compile(r"(18(?:0[1-9]|1[0-4]))")

_VISUAL_Q_HINTS = VISUAL_QUERY_KEYWORDS

_QUESTION_INTENT_HINTS = (
    "?",
    "？",
    "什么",
    "是谁",
    "你是谁",
    "哪",
    "几",
    "多少",
    "怎么",
    "为什么",
    "吗",
    "呢",
    "介绍",
    "讲讲",
    "说明",
    "天气",
    "时间",
    "几点",
    "电量",
    "温度",
    "状态",
    *_VISUAL_Q_HINTS,
)

_CN_NUM_MAP: Dict[str, float] = {
    "半": 0.5,
    "零": 0.0,
    "一": 1.0,
    "二": 2.0,
    "两": 2.0,
    "三": 3.0,
    "四": 4.0,
    "五": 5.0,
    "六": 6.0,
    "七": 7.0,
    "八": 8.0,
    "九": 9.0,
    "十": 10.0,
}

STEP_M = 0.35
RELATIVE_TOOLS = {"move_relative", "turn_body"}
_MOTION_HINT = re.compile(
    r"(?:往|向|朝)[前后左右](?:走|迈|移动|转|退|进|\d|[半一二两三四五六七八九十]|$)"
    r"|前进|后退|倒退|退后|[左右]转|(?:[走迈退转]|移动)(?=[\d半一二两三四五六七八九十几])"
    r"|^(?:请|先|再|然后|接着|你|机器人)*(?:[走迈退转]|移动)$"
)
_MOTION = re.compile(
    r"(?:请|麻烦|帮我|你|机器人|先|再|然后|接着|顺便|同时|并且)*"
    r"(?:(?P<turn>(?:向|往)?[左右]转(?:身|动|向)?)|"
    r"(?P<move>(?:往|向|朝)(?:前进|后退)|"
    r"(?:(?:往|向|朝)[前后左右]|前进|后退|倒退|退后)(?:走|移动|迈)?|走|迈))"
    r"(?P<num>\d{1,3}(?:\.\d{1,3})?|半|[一二三四五六七八九]?十[一二三四五六七八九]?|[一二两三四五六七八九])"
    r"(?P<unit>厘米|cm|米|m|步|度|°)(?:吧|谢谢)?", re.I)
_VOL_SET_RE = re.compile(r"(?:音量|声音)\s*(?:调|设|设置|改)?(?:到|成|为|至)\s*(\d{1,3})\s*%?")

_CONCURRENT_ACTION_TOOLS = frozenset(
    {
        "move_relative",
        "turn_body",
        "approach_object",
        "stop_motion",
        "play_gesture",
        "set_expression",
        "set_volume",
        "navigate_to_room",
    }
)

_GESTURE_META_Q_HINTS = ("有哪些手势", "什么手势", "支持哪些动作", "会哪些动作", "几个手势", "怎么用手势")

_STATUS_QUERY_KEYWORDS = (
    "电量",
    "电池",
    "电压",
    "电流",
    "温度",
    "体温",
    "运控",
    "告警",
    "报警",
    "急停",
    "静音",
    "自带语音",
    "麦克风",
    "降噪",
    "自身状态",
    "本体状态",
    "机器人状态",
    "当前状态",
    "状态怎么样",
)

_CAMERA_VIEW_LABELS: Dict[str, str] = {
    "rgb_front": "[主前视平视视角：机器人头部正前方水平远景]",
    "rgbd_head": "[头部俯视RGB-D视角：斜向下近景与桌面/地面物体]",
    "rgb_rear": "[头部后视视角：机器人正后方环境]",
    "browser_upload": "[用户上传现场参考图]",
    "browser_stream": "[中控网页相机画面]",
}

_LOCATE_OBJ_RE = re.compile(
    r"(?:帮我(?:找一下|找一找|定位|看看)|请问)?\s*([^\s，。！？?]{1,12}?)\s*(?:在哪里|在哪儿|在哪|离(?:我|你|机器人)多远|距离多远|什么方位)"
)

_GO_TO_OBJECT_RE = re.compile(
    r"(?:前往|带我去|带我到|走到|靠近|移到|开到|去)\s*(?:那个|那台|那块|那扇|这张|那个)?\s*([^\s，。！？?、]{2,14}?)(?:那里|那边|旁边|前面|面前|附近|这里|处)?(?=$|[，。！？?、\s]|然后|再|顺便|并)"
)

_AUTONOMOUS_GESTURES: Tuple[str, ...] = (
    "wave_welcome",
    "ye",
    "like",
    "heart",
    "salute",
    "clap",
    "zuoyi",
    "bow_farewell",
)
_AUTONOMOUS_EXPRESSIONS: Tuple[str, ...] = ("happy", "excited", "cute", "adore", "thinking", "shock")

_WEATHER_CITY_RE = re.compile(
    r"(?:今天|明天|现在|当前|查一下|看看|请问)?\s*([\u4e00-\u9fffA-Za-z]{2,8}?)\s*(?:的)?(?:天气|气温|多少度|下雨吗|冷不冷|热不热)"
)

_STANDBY_INTENT_RE = re.compile(
    r"(?:(?:回(?:到|去)?|返回|去|带我(?:们)?去|走回|退回)\s*(?:大厅)?(?:待机位|待机点|待机区|待机处|待机|起点|原点)|结束(?:参观|导览|讲解))"
)


_SPOKEN_18F_DIGIT_MAP = {
    "零": "0",
    "〇": "0",
    "幺": "1",
    "一": "1",
    "二": "2",
    "两": "2",
    "三": "3",
    "四": "4",
    "五": "5",
    "六": "6",
    "七": "7",
    "八": "8",
    "九": "9",
}
_SPOKEN_18F_ROOM_RE = re.compile(r"([幺一]八[零〇幺一][零〇幺一二三四五六七八九])")
_NAV_INTENT_ACTION_RE = re.compile(
    r"(?:带我(?:们)?去|带我到|前往|走到|走去|跳转到|逛逛|参观|去(?:看看)?|到[^\s，。！？?]{1,12}看看|看看\s*18\d\d)"
)


def _normalize_spoken_room_digits(text: str) -> str:
    return _SPOKEN_18F_ROOM_RE.sub(
        lambda m: "".join(_SPOKEN_18F_DIGIT_MAP.get(ch, ch) for ch in m.group(1)),
        str(text or ""),
    )


def resolve_room_or_poi_intent(query_text: str, scene_graph: Any = None) -> Optional[ToolCall]:
    """Resolve calibrated 18F room IDs, spoken room digits, room names, or scene POIs into navigate_to_room."""
    raw = str(query_text or "").strip()
    if not raw or is_return_to_standby_intent(raw):
        return None
    if any(neg in raw for neg in ("不去", "别去", "不要去", "不用去", "多远", "在哪", "哪里", "介绍一下", "是什么", "吗", "么", "?", "？")):
        return None
    q_norm = _normalize_spoken_room_digits(raw)
    if not _NAV_INTENT_ACTION_RE.search(q_norm):
        return None

    m_room = ROOM_RE.search(q_norm)
    if m_room:
        rid = m_room.group(1)
        rooms = getattr(scene_graph, "rooms", None)
        if not isinstance(rooms, dict) or not rooms or rid in rooms:
            return ToolCall(name="navigate_to_room", arguments={"room_id": rid})

    if scene_graph is None:
        return None

    q_low = q_norm.lower()
    rooms = getattr(scene_graph, "rooms", None)
    if isinstance(rooms, dict):
        for rid, rm in rooms.items():
            rname = str(getattr(rm, "name", "") or "").strip()
            if not rname or rname == "待录入资料":
                continue
            rname_low = rname.lower()
            if len(rname_low) >= 2 and rname_low in q_low:
                return ToolCall(name="navigate_to_room", arguments={"room_id": str(rid)})
            for seg in re.split(r"[与及、\s/]+", rname_low):
                seg_clean = seg.replace("实验室", "").strip()
                if len(seg_clean) >= 3 and seg_clean in q_low:
                    return ToolCall(name="navigate_to_room", arguments={"room_id": str(rid)})

    devices = getattr(scene_graph, "devices", None)
    if isinstance(devices, dict) and devices:
        # Score ALL devices globally (never early-return on dict order) so longer/more specific names
        # like "无人机测试场地" always beat short generic aliases like "无人机".
        best_sub: Optional[Tuple[Tuple[int, int, int], str, str]] = None
        for pid, dev in devices.items():
            rid = str(getattr(dev, "room_id", "") or "").strip()
            if not rid:
                continue
            dname = str(getattr(dev, "name", "") or "").strip().lower()
            aliases = [str(a or "").strip().lower() for a in (getattr(dev, "aliases", None) or [])]
            cand_score: Optional[Tuple[int, int, int]] = None
            if len(dname) >= 2 and dname in q_low:
                cand_score = (2, len(dname), len(dname))
            else:
                hit_lens = [len(al) for al in aliases if len(al) >= 2 and al in q_low]
                if hit_lens:
                    max_al = max(hit_lens)
                    # Tie-break by character overlap with full canonical device name
                    overlap = sum(1 for ch in set(dname) if ch.strip() and ch in q_low)
                    cand_score = (1, max_al, overlap)
            if cand_score is not None and (best_sub is None or cand_score > best_sub[0]):
                best_sub = (cand_score, rid, str(pid))

        fuzzy_fn = getattr(scene_graph, "fuzzy_match_devices", None)
        best_fuzzy: Optional[Tuple[float, str, str]] = None
        if callable(fuzzy_fn):
            matches = fuzzy_fn(q_norm, top_k=1)
            if matches:
                best = matches[0]
                score = float(best.get("score") or 0.0)
                pid = str(best.get("poi_id") or "").strip()
                rid = str(best.get("room_id") or "").strip()
                dev_obj = devices.get(pid)
                hay = ""
                if dev_obj is not None:
                    hay = " ".join([
                        str(getattr(dev_obj, "name", "") or ""),
                        *[str(a) for a in (getattr(dev_obj, "aliases", None) or [])],
                        str(getattr(dev_obj, "visual_desc", "") or ""),
                    ]).lower()
                # Do not override open-vocab color+object queries (e.g. "蓝色机械臂") if device hay lacks that color
                m_col = re.search(r"([红黄蓝绿白黑灰棕橙紫]色?)", q_low)
                color_conflict = bool(m_col and hay and m_col.group(1)[0] not in hay)
                if not color_conflict and score >= 0.60 and rid and pid:
                    best_fuzzy = (score, rid, pid)

        if best_sub is not None:
            # If substring hit was ONLY a short generic alias (<=3 chars) while fuzzy match strongly prefers
            # another specific device (e.g. "无人机测试场景" -> "无人机测试场地"), honor the specific fuzzy match.
            if (
                best_fuzzy is not None
                and best_sub[0][0] == 1
                and best_sub[0][1] <= 3
                and best_fuzzy[2] != best_sub[2]
                and best_fuzzy[0] >= 0.68
            ):
                return ToolCall(name="navigate_to_room", arguments={"room_id": best_fuzzy[1], "poi_id": best_fuzzy[2]})
            return ToolCall(name="navigate_to_room", arguments={"room_id": best_sub[1], "poi_id": best_sub[2]})
        if best_fuzzy is not None:
            return ToolCall(name="navigate_to_room", arguments={"room_id": best_fuzzy[1], "poi_id": best_fuzzy[2]})
    return None


_CONTEXT_WALK_RE = re.compile(
    r"^(?:那你?|请|好嘞?|现在|快)?(?:走过去|过去看看|过去|走近|靠近|过去吧|那你过去啊|带我(?:们)?(?:去门口|到大门|去大门|过去|到门口)|去门口|到大门|去大门|到门口)(?:吧|啊|呀|吗|呢)?$"
)
_CONTEXT_TARGET_KEYWORDS = (
    (("大门", "门口", "棕色门", "门"), "门", "door"),
    (("机器狗", "四足"), "机器狗", "quadruped robot"),
    (("机械臂",), "机械臂", "robotic arm"),
    (("小车", "远程驾驶"), "小车", "cart"),
    (("人形机器人", "宇树", "G1", "g1"), "宇树G1人形机器人", "humanoid robot"),
)


def build_contextual_walk_hint(query_text: str, history: Any = None) -> str:
    """Resolve short follow-up walk commands (e.g. '走过去' / '去门口') against recent dialogue context."""
    q = re.sub(r"[\s，,。！!？?]+", "", str(query_text or "").strip())
    if not q:
        return ""
    if any(k in q for k in ("门口", "大门")):
        return (
            "[上文目标提示: 用户要前往「门口/大门 (door)」；当前已支持开放词汇视觉与 3D 场景图检索，"
            "请先查询 scene_graph 或用 vision.observe_and_locate(door) / skill.active_visual_search(door) "
            "定位门并调用 motion.turn_and_approach（或单轮 approach_object(object_name='门', prompt_en='door')），"
            "切勿只调用短距 move_relative(0.35)。]"
        )
    if not _CONTEXT_WALK_RE.match(q):
        return ""
    recent_texts: List[str] = []
    for item in list(history or [])[-4:]:
        if isinstance(item, dict):
            txt = str(item.get("content") or item.get("text") or "").strip()
            if txt:
                recent_texts.append(txt)
    merged = "\n".join(reversed(recent_texts))
    for kws, cn_label, en_label in _CONTEXT_TARGET_KEYWORDS:
        if any(k in merged for k in kws):
            return (
                f"[上文目标提示: 用户说「{q}」紧接上文提及的「{cn_label} ({en_label})」；"
                f"请用 vision.observe_and_locate / skill.active_visual_search 定位「{cn_label}」并调用 motion.turn_and_approach"
                f"（或 approach_object(object_name='{cn_label}', prompt_en='{en_label}')），切勿盲走 move_relative(0.35)。]"
            )
    return ""


def is_return_to_standby_intent(text: str) -> bool:
    """Detect natural-language return/go-to standby point requests without firing on questions or negations."""
    q = str(text or "").strip()
    if not q:
        return False
    if any(neg in q for neg in ("不回", "别回", "不要回", "不用回", "不去", "别去")):
        return False
    if any(qh in q for qh in ("在哪", "哪里", "多远", "是什么", "怎么去", "为什么")):
        return False
    return bool(_STANDBY_INTENT_RE.search(q))


def _parse_cn_or_float(raw: str, default: float = 0.5) -> float:
    tok = (raw or "").strip()
    if not tok:
        return default
    try:
        return float(tok)
    except ValueError:
        pass
    if tok in _CN_NUM_MAP:
        return _CN_NUM_MAP[tok]
    if "十" in tok:
        parts = tok.split("十", 1)
        tens = _CN_NUM_MAP.get(parts[0], 1.0) if parts[0] else 1.0
        ones = _CN_NUM_MAP.get(parts[1], 0.0) if parts[1] else 0.0
        return tens * 10.0 + ones
    return default


def _has_question_intent(query_text: str) -> bool:
    q = (query_text or "").strip()
    if not q:
        return False
    return any(h in q for h in _QUESTION_INTENT_HINTS)


def explicit_motion(query: str, unbounded: bool) -> Optional[List[Tuple[int, ToolCall]]]:
    """None: ambiguous motion (reject the whole sequence); []: no relative intent."""
    clauses = list(re.finditer(r'[^，,。！!？?；;、]+', query))
    if not any(_MOTION_HINT.search(re.sub(r'\s+', '', part.group())) for part in clauses):
        return []
    if re.search(r'不|别|禁止|取消|假如|如果|或者|还是|不要|停下|急停|等一下|行吗|可以吗|好吗', query):
        return None
    actions = []
    for part in clauses:
        clause = re.sub(r'\s+', '', part.group())
        for text in re.split(r'(?<=米|度|步|°|m)(?=顺便|并且|然后|再|同时)', clause):
            if not _MOTION_HINT.search(text):
                continue
            match = _MOTION.fullmatch(text)
            if not match or query[part.end():].startswith(('?', '？')):
                return None
            unit = match['unit'].lower()
            value = _parse_cn_or_float(match['num'], 0)
            if match['turn']:
                if unit not in ('度', '°') or value < 5:
                    return None
                degrees = min(value, 360)
                call = ToolCall('turn_body', {'angle_deg': degrees if '左' in match['turn'] else -degrees})
            else:
                if unit in ('度', '°'):
                    return None
                d = round(value * {'厘米': .01, 'cm': .01, '步': STEP_M}.get(unit, 1), 4)
                if d < .1:
                    return None
                verb = match['move']
                x, y = 0., 0.
                if '左' in verb or '右' in verb:
                    y = min(d, 5 if unbounded else .4) * (1 if '左' in verb else -1)
                elif '后' in verb or '退' in verb:
                    x = -min(d, 5 if unbounded else .6)
                else:
                    x = min(d, 15 if unbounded else 1)
                call = ToolCall('move_relative', {'dx_m': x, 'dy_m': y})
            actions.append((part.start(), call))
    return actions or None


def _is_status_query(query_text: str) -> bool:
    q = (query_text or "").strip()
    return any(k in q for k in _STATUS_QUERY_KEYWORDS)


def _is_time_query(query_text: str) -> bool:
    q = (query_text or "").strip()
    return any(
        k in q
        for k in ("几点", "几月几号", "几号", "星期几", "周几", "哪一年", "今天日期", "当前时间", "现在时间")
    )


def _pick_autonomous_gesture(last_gesture: str = "") -> str:
    last_low = str(last_gesture or "").strip().lower()
    avail = [g for g in _AUTONOMOUS_GESTURES if not TOOL_GESTURE_IDS or g in TOOL_GESTURE_IDS] or list(TOOL_GESTURE_IDS or _AUTONOMOUS_GESTURES)
    for g in avail:
        if g.lower() != last_low:
            return g
    return avail[0] if avail else "wave_welcome"


def _pick_autonomous_expression(query_text: str, last_expression: str = "") -> str:
    q = str(query_text or "")
    last_low = str(last_expression or "").strip().lower()
    if any(k in q for k in ("思考", "想一想")):
        return "thinking"
    if any(k in q for k in ("疑惑", "困惑", "疑问")):
        return "confuse"
    if any(k in q for k in ("严肃", "认真")):
        return "serious"
    if any(k in q for k in ("惊讶", "震惊")):
        return "shock"
    if any(k in q for k in ("卖萌", "可爱")):
        return "cute"
    if any(k in q for k in ("喜爱", "崇拜")):
        return "adore"
    if any(k in q for k in ("眨眼", "恢复默认", "默认表情")):
        return "blink"
    if any(k in q for k in ("开心", "微笑", "笑一个", "笑一下")):
        return "happy" if last_low != "happy" else "excited"
    avail = [e for e in _AUTONOMOUS_EXPRESSIONS if not TOOL_EXPRESSION_IDS or e in TOOL_EXPRESSION_IDS] or list(TOOL_EXPRESSION_IDS or _AUTONOMOUS_EXPRESSIONS)
    for e in avail:
        if e.lower() != last_low:
            return e
    return avail[0] if avail else "happy"


_PRONOUN_OR_FILLER_OBJECT_CANDS = frozenset(
    {
        "看他",
        "看它",
        "看她",
        "他",
        "它",
        "她",
        "那个",
        "这个",
        "那里",
        "这里",
        "那边",
        "这边",
        "一下",
        "看看",
        "前面",
        "过来",
        "这里吧",
        "那里吧",
    }
)


def _clean_object_nav_candidate(raw: str) -> str:
    cand = re.sub(r"^(?:看看|找找|找一下|看一看|那|这)", "", str(raw or "").strip())
    cand = re.sub(r"(?:那里|那边|旁边|前面|面前|附近|这里|处)$", "", cand).strip()
    if cand in _PRONOUN_OR_FILLER_OBJECT_CANDS or re.fullmatch(r"[他它她你我这那][边里处]?", cand):
        return ""
    return cand


def _extract_explicit_compound_actions(
    query_text: str,
    existing: List[ToolCall],
    *,
    unbounded_motion: bool = False,
    telemetry: Optional[Dict[str, Any]] = None,
    scene_graph: Any = None,
) -> List[ToolCall]:
    """Safely recover explicit/open-ended compound actions in exact chronological order."""
    q = (query_text or "").strip()
    if not q:
        return []
    telem = telemetry or {}
    existing_names = {tc.name for tc in existing}
    timed: List[Tuple[int, ToolCall]] = []

    motion = explicit_motion(q, unbounded_motion)
    if motion is None:
        return []
    if not existing_names.intersection({'navigate_to_room', 'approach_object', 'stop_motion'}):
        timed.extend((i, tc) for i, tc in motion if tc.name not in existing_names)

    if (
        "approach_object" not in existing_names
        and "navigate_to_room" not in existing_names
        and "return_to_standby" not in existing_names
        and is_return_to_standby_intent(q)
    ):
        m_sb = _STANDBY_INTENT_RE.search(q)
        if m_sb is not None:
            timed.append((m_sb.start(), ToolCall(name="return_to_standby", arguments={})))
    elif (
        "approach_object" not in existing_names
        and "navigate_to_room" not in existing_names
        and "return_to_standby" not in existing_names
        and "move_relative" not in existing_names
        and not any(t[1].name == "move_relative" for t in timed)
    ):
        nav_tc = resolve_room_or_poi_intent(q, scene_graph=scene_graph)
        if nav_tc is not None:
            timed.append((0, nav_tc))
        else:
            m_go = _GO_TO_OBJECT_RE.search(q)
            if m_go:
                obj_cand = _clean_object_nav_candidate(m_go.group(1))
                if (
                    obj_cand
                    and len(obj_cand) >= 2
                    and not ROOM_RE.search(_normalize_spoken_room_digits(obj_cand))
                    and not any(sw in obj_cand for sw in ("待机", "起点", "房间", "楼层", "前走", "后退", "左转", "右转", "厕所"))
                ):
                    prompts_en, _ = expand_object_prompts(obj_cand)
                    args_ap: Dict[str, Any] = {"object_name": obj_cand}
                    if prompts_en:
                        args_ap["prompt_en"] = ", ".join(prompts_en[:4])
                    timed.append((m_go.start(), ToolCall(name="approach_object", arguments=args_ap)))

    if "play_gesture" not in existing_names and not any(k in q for k in _GESTURE_META_Q_HINTS):
        matched_gid = ""
        matched_pos = len(q)
        for kws, gid in GESTURE_IMPERATIVE_RULES:
            for k in kws:
                idx = q.find(k)
                if idx != -1:
                    matched_gid = gid
                    matched_pos = idx
                    break
            if matched_gid:
                break
        if not matched_gid:
            m_open_g = re.search(r"(?:换个动作|换个手势|做个动作|做个手势|表演个动作|表演个手势|随便来个动作)", q)
            if m_open_g:
                matched_gid = _pick_autonomous_gesture(str(telem.get("last_gesture_id") or ""))
                matched_pos = m_open_g.start()
        if matched_gid:
            timed.append((matched_pos, ToolCall(name="play_gesture", arguments={"gesture_id": matched_gid})))

    if "set_expression" not in existing_names:
        m_expr = re.search(
            r"(?:换个表情|换表情|做个表情|变个表情|表情|微笑|笑一下|笑一个|卖萌|可爱|思考|想一想|疑惑|惊讶|震惊|眨眼|恢复默认表情)",
            q,
        )
        if m_expr and not any(k in q for k in ("有哪些表情", "什么表情", "几个表情")):
            expr_id = _pick_autonomous_expression(q, str(telem.get("last_expression_id") or ""))
            timed.append((m_expr.start(), ToolCall(name="set_expression", arguments={"expression_id": expr_id})))

    if "set_volume" not in existing_names:
        m_vol = _VOL_SET_RE.search(q)
        if m_vol:
            vol = max(0, min(100, int(m_vol.group(1))))
            timed.append((m_vol.start(), ToolCall(name="set_volume", arguments={"volume": vol})))
        else:
            for k in ("声音大一点", "大声一点", "音量调大", "提高音量", "调高音量", "听不清", "声音太小"):
                idx = q.find(k)
                if idx != -1:
                    timed.append((idx, ToolCall(name="set_volume", arguments={"delta": 15})))
                    break
            else:
                for k in ("声音小一点", "小声一点", "音量调小", "降低音量", "调低音量", "动静太大", "太吵", "声音太大"):
                    idx = q.find(k)
                    if idx != -1:
                        timed.append((idx, ToolCall(name="set_volume", arguments={"delta": -15})))
                        break

    timed.sort(key=lambda pair: pair[0])
    return [tc for _, tc in timed]


def format_robot_telemetry_context(telemetry: Dict[str, Any]) -> str:
    """Format live X2 hardware telemetry into concise grounded context lines."""
    if not telemetry:
        return ""
    lines: List[str] = []
    if telemetry.get("battery_pct") is not None:
        v_str = f"（电压 {telemetry['battery_voltage']} V）" if telemetry.get("battery_voltage") is not None else ""
        lines.append(f"- 电池电量：{telemetry['battery_pct']}%{v_str}")
    if telemetry.get("chassis_temp_c") is not None:
        lines.append(f"- 本体温度：{telemetry['chassis_temp_c']} °C")
    if telemetry.get("mc_action") or telemetry.get("mc_fsm_state") is not None:
        mc_desc = telemetry.get("mc_action") or "UNKNOWN"
        fsm_val = telemetry.get("mc_fsm_state")
        lines.append(f"- 运控状态：{mc_desc}" + (f" (mc_fsm_state={fsm_val})" if fsm_val is not None else ""))
    if telemetry.get("alert_count") is not None:
        lines.append(f"- 硬件告警数：{int(telemetry['alert_count'])}")
    if telemetry.get("state"):
        room = telemetry.get("current_room_id") or "未定位"
        poi = telemetry.get("current_poi_id") or ""
        loc = f"{room}" + (f" / {poi}" if poi else "")
        lines.append(f"- 导览状态机：{telemetry['state']}（当前位置：{loc}）")
    flags: List[str] = []
    if "muted" in telemetry:
        flags.append("已静音" if telemetry["muted"] else "未静音")
    if telemetry.get("speaker_volume") is not None:
        flags.append(f"扬声器音量 {int(telemetry['speaker_volume'])}%")
    if "estop" in telemetry or "estop_active" in telemetry:
        estop_on = bool(telemetry.get("estop") or telemetry.get("estop_active"))
        flags.append("急停已激活" if estop_on else "急停未激活")
    if "enable_locomotion" in telemetry:
        flags.append("底盘运动未锁定" if telemetry["enable_locomotion"] else "底盘运动已安全锁定")
    if "unbounded_motion" in telemetry:
        flags.append(
            "单次移动已解除1m限距（最大15m，全程避障保护）"
            if telemetry["unbounded_motion"]
            else "单次移动默认限距1.0m"
        )
    if "enable_gestures" in telemetry:
        flags.append("手势已启用" if telemetry["enable_gestures"] else "手势已锁定")
    if flags:
        lines.append("- 安全与控制状态：" + "，".join(flags))
    if telemetry.get("last_gesture_id") or telemetry.get("last_expression_id"):
        lines.append(
            f"- 最近已执行动作/表情：手势={telemetry.get('last_gesture_id') or '无'}，表情={telemetry.get('last_expression_id') or '无'}"
        )
    if telemetry.get("agent_run_mode") or "builtin_voice_enabled" in telemetry:
        eff_mode = telemetry.get("agent_effective_run_mode") or telemetry.get("agent_run_mode") or "unknown"
        lines.append(f"- 原厂自带语音：{eff_mode}；机载降噪VQE：{'活跃' if telemetry.get('local_vqe_active') else '待机/离线'}")
    disc_summary = telemetry.get("discovered_objects_summary")
    if isinstance(disc_summary, list) and disc_summary:
        items_txt = "、".join(
            f"{d.get('color_cn', '')}{d.get('label', '')}({d.get('x', 0):.1f},{d.get('y', 0):.1f})".strip()
            for d in disc_summary[:12]
            if isinstance(d, dict) and d.get("label")
        )
        if items_txt:
            lines.append(f"- 已建图 3D 语义目标（可直接说前往目标名）：{items_txt}")
    if telemetry.get("brain_link_state"):
        rtt = telemetry.get("brain_rtt_ms")
        rtt_str = f" ({rtt} ms)" if rtt is not None else ""
        lines.append(f"- 4090 大脑链路：{telemetry['brain_link_state']}{rtt_str}")
    return "\n".join(lines)


def summarize_robot_telemetry_speech(telemetry: Dict[str, Any]) -> str:
    """Render concise spoken status summary from telemetry dict."""
    if not telemetry:
        return "抱歉，当前暂未收到机器人本体实时遥测数据。"
    parts: List[str] = []
    if telemetry.get("battery_pct") is not None:
        v_txt = f"，电压约 {telemetry['battery_voltage']} 伏" if telemetry.get("battery_voltage") is not None else ""
        parts.append(f"当前电池电量 {telemetry['battery_pct']}%{v_txt}")
    if telemetry.get("chassis_temp_c") is not None:
        parts.append(f"本体温度 {telemetry['chassis_temp_c']} 摄氏度")
    if telemetry.get("mc_action"):
        parts.append(f"运控处于 {telemetry['mc_action']} 模式")
    if telemetry.get("alert_count") is not None:
        alerts = int(telemetry["alert_count"])
        parts.append("无硬件告警" if alerts == 0 else f"当前有 {alerts} 条硬件告警")
    if telemetry.get("state"):
        room = telemetry.get("current_room_id") or "待定位"
        parts.append(f"导览处于 {telemetry['state']}，位置 {room}")
    if telemetry.get("estop") or telemetry.get("estop_active"):
        parts.append("急停已激活")
    elif telemetry.get("muted"):
        parts.append("扬声器处于静音状态")
    if not parts:
        return "机器人在线，目前运行正常。"
    return "我现在的运行状态正常：" + "，".join(parts) + "。"


_PROMPT_EXPR_CUES_STR = "、".join(f"`{x}`" for x in PROMPT_EXPRESSION_CUES)
_PROMPT_GEST_CUES_STR = "、".join(f"`{x}`" for x in PROMPT_GESTURE_CUES)
_TOOL_GEST_ENUM_STR = "|".join(TOOL_GESTURE_IDS)
_TOOL_EXPR_ENUM_STR = "|".join(TOOL_EXPRESSION_IDS)

_LOCKED_SYSTEM_RULES = (
    """3. 工具调用区分规则：
   - 仅当用户明确发出导览控制指令时调用工具：带路前往某房间调用 `navigate_to_room`；明确要求“正式讲解/开始讲解”某台设备时直接调用 `explain_device` 并严格从【全楼层设备 POI 目录】选用精确的 `poi_id`（即使用户提到的设备不在当前房间也直接调用 `explain_device`，不要改调 `navigate_to_room`）；当用户说“回到待机位 / 返回待机位 / 去待机位 / 回起点 / 结束参观”时直接调用 `return_to_standby`；暂停/继续/切换讲解版本/手势调用对应工具，并用简练自然的中文回复。
   - 当用户对设备名称说得不够精确，或使用方位/指代提问（如“前面/左边这个设备”“那个小车/四条腿的/拍4D的/刚才那台”）时，请优先结合【机器人当前周边设备实时方位与待机位】、【模糊/方位候选设备提示】、【设备参考照视觉匹配候选】与【全楼层设备 POI 目录】综合推断最可能的目标设备，自然口语确认后直接给出介绍；仅在两个以上候选概率接近且无视觉依据时礼貌追问一句区分，切勿直接机械拒答“没找到设备”。
   - 当用户要求“做个手势/做个动作/挥手/欢迎手势/鼓掌/鞠躬/敬礼/点赞/比耶/比心/碰拳/击掌/飞吻/作揖/挠头/跳舞/点头/摇头/握手/换个手势/打个招呼”时，必须显式调用 `play_gesture(gesture_id)`；要求“换个表情/做个表情/笑一下/思考/卖萌/惊讶/恢复眨眼”时，必须显式调用 `set_expression(expression_id)`。**即使用户没有指定具体名称，也严禁反问“不知道换哪个”或让用户选择**，必须结合语境立即自主挑选一个合适的已验证 ID（若说“换一个”则避开【最近已执行动作/表情】）并直接调用工具，同时在回复里自然带出你做的动作/表情。
   - 若用户在同一句话中同时发出多个按顺序执行的复合指令（例如“先左转30度，再往前走1米，然后挥手微笑”），请**按时间顺序一次输出全部对应工具调用**（例如先 `turn_body`、再 `move_relative`、再 `play_gesture`、再 `set_expression`），系统会严格按顺序逐步执行并同步播报回答，绝不要漏掉其中任何一步。
   - “带我去看看机器狗”“去灵巧手那边”是目标请求，用 `approach_object(object_name, prompt_en)` 保留用户原称呼，交给系统匹配已标定站位。不要猜房间、方向、距离或坐标。多个候选时只问一个能区分目标的问题。单纯询问位置不移动。
   - 当用户刚问过或刚确认看到某物体（如“看到大门了吗？”->“看到了”->“走过去”或直接说“去门口/到大门”），严禁只调用盲目短距 `move_relative(0.35)`；必须调用 `approach_object(object_name="门", prompt_en="door")`（或对应上文物体）视觉/3D 趋近到达！
   - 像现场讲解员一样先回答眼前的问题，口语短句，避免逐条复述指令、工具名和状态码。未收到执行回执时只说意图，不说已经出发或到达。动作由播报调度，行走时不叠加手势。
   - 当用户要求调节音量（如“声音大一点/小一点/动静太大/音量调到60”）时，调用 `set_volume(volume)` 或 `set_volume(delta)`。
   - 查询机器人自身电量、电压、温度、运控模式、告警、静音等实时状态时，请优先直接根据下面【机器人实时本体状态】作答；必要时也可调用只读工具 `get_robot_status`。
   - 当用户询问“今天几月几号/星期几/现在几点”等时间问题时，直接依据下面【当前本地时间】回答，无需调用联网工具。
   - 当用户询问“某物体在哪里/离我多远/帮我找找某物体”时，调用只读视觉测距工具 `locate_object(object_name, prompt_en)`，尽量顺便给出简洁英文名词 `prompt_en`（如 `white cube`、`fire extinguisher`）提升检出率。
   - 当用户发出自然语言移动或转向请求时（例如“走两步往前”“往前走一点”“向后退一小步”“左转30度”“往右转一点看看”“转过来面向我”“过来一下”），你可以自主理解口语表达与语序并直接调用 `move_relative` 或 `turn_body`：一步约 0.35 米，“走一点/一小步”取约 0.35 米，“转一点”取约 30 度，“转过来/掉头”取 180 度；仅当用户的表述**自相矛盾**（如“向前退一步”“同时既左转又右转”）或是否定句（“别走”“不要动”）或纯询问句时才不调用运动工具并礼貌确认。硬件安全层（底盘锁、站立姿态与雷达避障急刹）会自动兜底保障物理安全。停下可直接调用 `stop_motion`。底盘锁定时提示解锁；解除限距后前进最多 15 米，否则 1 米。发出请求不代表动作已执行完成。
   - 严禁在用户未明确提及具体房间号（如 {room_hint}）时凭空调用 `navigate_to_room`。
   - 仅当用户询问天气、公共新闻、通用百科等与当前展区/实验室无关的公共实时信息且联网功能开启时，才可调用 `get_weather`（未指定城市时默认“{default_weather_city}”）或只读 `web_search`；{web_search_status_note}
   - 普通知识问答及常规看图问答，必须直接用中文作答，严禁调用 `explain_device` 或 `web_search`。
6. 非语言表情与动作标签（可选）：你可以在回复最开头附上至多一对结构化标签 `[EMOTION:<id>][GESTURE:<id>]`，系统会自动剥离标签并用真机头部表情和动作执行（绝不会被读出）。可用表情 ID："""
    + _PROMPT_EXPR_CUES_STR
    + "；可用动作 ID："
    + _PROMPT_GEST_CUES_STR
    + "。示例：`[EMOTION:happy][GESTURE:wave_welcome]您好，欢迎来到科研实验室！`"
)

_TEXT_TOOL_PROTOCOL_BASE = (
    """
【受控工具调用协议】
仅当用户明确发出导览动作控制指令、查询实时状态、视觉定位或查询与本实验室无关的公共天气/公共联网信息时，才在回复中输出一行：
<tool_call>{{"name": "<工具名>", "arguments": {{...}}}}</tool_call>
可用工具：
- navigate_to_room: {{"room_id": {room_enum_str}}}
- explain_device: {{"poi_id": "poi_..."}}（仅限用户明确要求正式开始讲解某设备时使用）
- pause_tour: {{}}
- resume_tour: {{}}
- return_to_standby: {{}}（回到/前往大厅待机位，结束参观返回起点）
- play_gesture: {{"gesture_id": \""""
    + _TOOL_GEST_ENUM_STR
    + """\"}}
- set_expression: {{"expression_id": \""""
    + _TOOL_EXPR_ENUM_STR
    + """\"}}
- switch_audience_level: {{"audience_level": "brief"|"standard"|"expert"}}
- get_robot_status: {{}}
- locate_object: {{"object_name": "要查找的物体名，如 灭火器 / 椅子 / 人", "prompt_en": "可选英文名"}}
- turn_body: {{"angle_deg": -360~360}}（+左转/-右转，原地转向支持完整一圈 360°）
- move_relative: {{"dx_m": -0.6~1.0 (解除限距后 -5.0~15.0), "dy_m": -0.4~0.4 (解除限距后 -5.0~5.0)}}（+前/-后，+左/-右）
- approach_object: {{"object_name": "目标物体", "stop_distance_m": 1.0, "prompt_en": "可选英文名"}}
- stop_motion: {{}}
- set_volume: {{"volume": 0~100, "delta": -20~20}}（调节扬声器音量）"""
)

_TEXT_TOOL_PROTOCOL_WEB = """
- get_weather: {{"city": "城市名，默认珠海"}}（仅天气询问）
- web_search: {{"query": "公共搜索关键词"}}（严禁用于当前实验室（{room_hint}）或实验设备问题）"""

_TEXT_TOOL_PROTOCOL_FOOTER = """
非控制类的实验室知识问答、拒答以及普通看图描述严禁输出 <tool_call> 标签，直接用中文自然作答。"""


def _infer_tool_calls(query_text: str, scene_graph: Any = None) -> List[ToolCall]:
    """Dry-run regex helper used ONLY when mock_inference=True."""
    text = query_text.strip()
    calls: List[ToolCall] = []
    if any(k in text for k in ("暂停", "等一下", "停一下")):
        calls.append(ToolCall(name="pause_tour", arguments={}))
    elif any(k in text for k in ("继续", "恢复")) and "表情" not in text:
        calls.append(ToolCall(name="resume_tour", arguments={}))
    elif is_return_to_standby_intent(text):
        calls.append(ToolCall(name="return_to_standby", arguments={}))
    elif any(k in text for k in ("换个手势", "做个手势")):
        calls.append(ToolCall(name="play_gesture", arguments={"gesture_id": "salute" if "换" in text else "wave_welcome"}))
        if "表情" in text:
            calls.append(ToolCall(name="set_expression", arguments={"expression_id": "excited"}))
    elif any(k in text for k in ("换个表情", "换表情", "做个表情", "表情", "笑一个", "笑一下", "卖萌", "眨眼", "恢复默认表情")):
        expr = "excited"
        if any(k in text for k in ("思考", "想一想")):
            expr = "thinking"
        elif any(k in text for k in ("疑惑", "困惑", "疑问")):
            expr = "confuse"
        elif any(k in text for k in ("严肃", "认真")):
            expr = "serious"
        elif any(k in text for k in ("惊讶", "震惊")):
            expr = "shock"
        elif any(k in text for k in ("卖萌", "可爱")):
            expr = "cute"
        elif any(k in text for k in ("喜爱", "崇拜")):
            expr = "adore"
        elif any(k in text for k in ("眨眼", "恢复", "默认")):
            expr = "blink"
        elif any(k in text for k in ("开心", "微笑", "笑")):
            expr = "happy"
        calls.append(ToolCall(name="set_expression", arguments={"expression_id": expr}))
    elif any(k in text for k in ("专家版", "专业版")):
        calls.append(ToolCall(name="switch_audience_level", arguments={"audience_level": "expert"}))
    elif any(k in text for k in ("简略版", "精简版")):
        calls.append(ToolCall(name="switch_audience_level", arguments={"audience_level": "brief"}))
    elif (nav_tc := resolve_room_or_poi_intent(text, scene_graph=scene_graph)) is not None:
        calls.append(nav_tc)
    elif any(k in text for k in ("去", "带我去", "前往", "跳转到")) or ("看看" in text and ROOM_RE.search(_normalize_spoken_room_digits(text))):
        m = ROOM_RE.search(_normalize_spoken_room_digits(text))
        if m:
            calls.append(ToolCall(name="navigate_to_room", arguments={"room_id": m.group(1)}))
    elif _is_status_query(text):
        calls.append(ToolCall(name="get_robot_status", arguments={}))
    elif any(k in text for k in ("天气", "气温", "多少度", "下雨")) and not is_lab_restricted_query(text)[0]:
        city = ""
        mw = _WEATHER_CITY_RE.search(text)
        if mw:
            cand = mw.group(1).strip()
            if cand not in ("今天", "明天", "现在", "当前", "外面", "室外", "这里", "最近"):
                city = cand
        args = {"city": city} if city else {}
        calls.append(ToolCall(name="get_weather", arguments=args))
    else:
        m_loc = _LOCATE_OBJ_RE.search(text)
        if m_loc:
            obj = m_loc.group(1).strip()
            for prefix in ("这里", "房间里", "前面", "眼前", "前方"):
                obj = obj.replace(prefix, "").strip()
            if obj and not ROOM_RE.search(obj):
                prompts_en, _ = expand_object_prompts(obj)
                l_args: Dict[str, Any] = {"object_name": obj}
                if prompts_en:
                    l_args["prompt_en"] = ", ".join(prompts_en[:4])
                calls.append(ToolCall(name="locate_object", arguments=l_args))
        else:
            m_go = _GO_TO_OBJECT_RE.search(text)
            if m_go:
                obj_cand = _clean_object_nav_candidate(m_go.group(1))
                if obj_cand and not ROOM_RE.search(obj_cand) and not any(sw in obj_cand for sw in ("待机", "起点")):
                    prompts_en, _ = expand_object_prompts(obj_cand)
                    ap_args: Dict[str, Any] = {"object_name": obj_cand}
                    if prompts_en:
                        ap_args["prompt_en"] = ", ".join(prompts_en[:4])
                    calls.append(ToolCall(name="approach_object", arguments=ap_args))
    calls.extend(_extract_explicit_compound_actions(text, calls, scene_graph=scene_graph))
    return calls


def _build_openai_tools(
    poi_ids: Optional[List[str]] = None,
    room_ids: Optional[List[str]] = None,
    *,
    enable_web_search: Optional[bool] = None,
) -> List[Dict[str, Any]]:
    if enable_web_search is None:
        enable_web_search = bool(get_web_search_config().get("enabled", True))
    tools: List[Dict[str, Any]] = []
    for t in TOUR_FUNCTION_TOOLS:
        if not enable_web_search and t["name"] in ("get_weather", "web_search"):
            continue
        props: Dict[str, Any] = {}
        required: List[str] = []
        for pname, pdesc in (t.get("parameters") or {}).items():
            raw_desc = str(pdesc)
            is_optional = "optional" in raw_desc.lower()
            clean_desc = re.sub(r"\s*\(optional\)\s*", "", raw_desc, flags=re.IGNORECASE).strip()
            if pname == "poi_id" and poi_ids:
                props[pname] = {
                    "type": "string",
                    "enum": list(poi_ids),
                    "description": "Exact device POI ID from the lab scene graph.",
                }
            elif pname == "room_id" and room_ids:
                props[pname] = {
                    "type": "string",
                    "enum": list(room_ids),
                    "description": f"Target lab room ID from active scene ({', '.join(room_ids)}).",
                }
            elif clean_desc.lower().startswith("number:"):
                props[pname] = {
                    "type": "number",
                    "description": clean_desc.split(":", 1)[1].strip(),
                }
            elif "|" in clean_desc:
                opts = [o.strip() for o in clean_desc.split("|") if o.strip()]
                props[pname] = {"type": "string", "enum": opts}
            else:
                props[pname] = {"type": "string", "description": clean_desc}
            if not is_optional:
                required.append(pname)
        tools.append(
            {
                "type": "function",
                "function": {
                    "name": t["name"],
                    "description": t["description"],
                    "parameters": {
                        "type": "object",
                        "properties": props,
                        "required": required,
                    },
                },
            }
        )
    return tools


def get_readonly_prompt_protocol() -> str:
    # Display a template, not per-request context or execution state.
    return _LOCKED_SYSTEM_RULES + _TEXT_TOOL_PROTOCOL_BASE + _TEXT_TOOL_PROTOCOL_WEB + _TEXT_TOOL_PROTOCOL_FOOTER


_BUDGET_TLS = threading.local()


def get_last_prompt_budget() -> Dict[str, Any]:
    val = getattr(_BUDGET_TLS, "last_budget", None)
    return dict(val) if isinstance(val, dict) else {}


def _estimate_text_tokens(text: str) -> int:
    if not text:
        return 0
    cjk = len(re.findall(r"[\u4e00-\u9fff]", text))
    other = max(0, len(text) - cjk)
    return int(round(cjk * 1.45 + other * 0.42))


def _estimate_image_tokens(image_b64: str, max_per_image: int = 2116) -> int:
    raw = str(image_b64 or "")
    if not raw or raw.startswith("["):
        return 0
    if "," in raw and raw.startswith("data:image"):
        raw = raw.split(",", 1)[1]
    try:
        from PIL import Image  # type: ignore

        im = Image.open(io.BytesIO(base64.b64decode(raw)))
        w, h = im.size
        # Qwen-VL / Bonsai mmproj processes 28x28 patches capped by llama.cpp --image-max-tokens (2116)
        tokens = max(64, ((w + 27) // 28) * ((h + 27) // 28))
        return min(max_per_image, int(tokens))
    except Exception:
        return min(max_per_image, max(512, len(raw) // 90))


def _downscale_b64_image_if_needed(image_b64: str, max_dim: int = 640) -> str:
    raw = str(image_b64 or "").strip()
    if not raw or raw.startswith("["):
        return raw
    payload = raw.split(",", 1)[1] if (raw.startswith("data:image") and "," in raw) else raw
    try:
        from PIL import Image  # type: ignore

        img = Image.open(io.BytesIO(base64.b64decode(payload)))
        w, h = img.size
        if max(w, h) <= max_dim:
            return raw if raw.startswith("data:image") else f"data:image/jpeg;base64,{payload}"
        scale = float(max_dim) / float(max(w, h))
        nw = max(64, int(round(w * scale)))
        nh = max(64, int(round(h * scale)))
        resized = img.convert("RGB").resize((nw, nh))
        out_buf = io.BytesIO()
        resized.save(out_buf, format="JPEG", quality=80)
        enc = base64.b64encode(out_buf.getvalue()).decode("ascii")
        return f"data:image/jpeg;base64,{enc}"
    except Exception:
        return raw if raw.startswith("data:image") else f"data:image/jpeg;base64,{payload}"


def _truncate_text_to_tokens(text: str, max_tokens: int) -> str:
    if max_tokens <= 0 or not text:
        return ""
    if _estimate_text_tokens(text) <= max_tokens:
        return text
    # Approximate binary/proportional trim keeping leading lines intact
    ratio = max(0.05, float(max_tokens) / float(max(1, _estimate_text_tokens(text))))
    cut = max(24, int(len(text) * ratio * 0.92))
    return text[:cut].rstrip() + "\n...(已按上下文预算截断)"


def build_llm_messages(
    *,
    request: BrainRequest,
    frames: List[VisionFrame],
    rag_hits: List[Any],
    scene_ctx: str,
    scene_graph: Any = None,
    include_text_tool_protocol: bool = False,
    visual_poi_hints: Optional[List[Dict[str, Any]]] = None,
) -> List[Dict[str, Any]]:
    ctx_limit = int(os.environ.get("BRAIN_CTX_LIMIT", "8192") or "8192")
    reserved_out = int(os.environ.get("BRAIN_RESERVED_OUTPUT_TOKENS", "512") or "512")
    tools_overhead = 0 if include_text_tool_protocol else int(os.environ.get("BRAIN_TOOLS_OVERHEAD_TOKENS", "900") or "900")
    input_budget = max(1500, ctx_limit - reserved_out - tools_overhead)

    kb_block = (
        "\n".join(
            f"- [{h.chunk_id}]"
            + (f" (poi={h.poi_id}, score={h.score})" if getattr(h, "poi_id", "") else f" (score={h.score})")
            + f": {h.text}"
            for h in rag_hits
        )
        or "（无匹配片段）"
    )
    poi_catalog = scene_graph.to_device_catalog_text() if scene_graph is not None else ""
    poi_section = f"\n\n【全楼层设备 POI 目录】\n{poi_catalog}" if poi_catalog else ""
    room_keys = sorted(scene_graph.rooms.keys()) if (scene_graph is not None and scene_graph.rooms) else []
    room_hint = "、".join(room_keys) if room_keys else "当前场景房间"
    room_enum_str = "|".join(f'"{r}"' for r in room_keys) if room_keys else '"<room_id>"'
    if room_keys:
        scene_scope = (
            f"{scene_graph.floor_name}（共 {len(room_keys)} 个区域：{', '.join(room_keys[:6])}"
            f"{' 等' if len(room_keys) > 6 else ''}）"
        )
    else:
        scene_scope = getattr(scene_graph, "floor_name", "") or "导览场景"
    telem_dict = getattr(request, "robot_telemetry", None) or {}
    telem_text = format_robot_telemetry_context(telem_dict)
    telem_section = f"\n\n【机器人实时本体状态（/x2_hal/telemetry）】\n{telem_text}" if telem_text else ""
    robot_pose_obj = None
    pose_raw = telem_dict.get("pose") if isinstance(telem_dict, dict) else None
    if isinstance(pose_raw, dict) and pose_raw.get("x") is not None and pose_raw.get("y") is not None:
        try:
            from types import SimpleNamespace
            robot_pose_obj = SimpleNamespace(
                x=float(pose_raw.get("x", 0.0)),
                y=float(pose_raw.get("y", 0.0)),
                yaw=float(pose_raw.get("yaw", 0.0)),
            )
        except Exception:
            robot_pose_obj = None
    spatial_section = ""
    fuzzy_section = ""
    if scene_graph is not None:
        if hasattr(scene_graph, "format_spatial_context_text"):
            sp_txt = scene_graph.format_spatial_context_text(robot_pose_obj)
            if sp_txt:
                spatial_section = f"\n\n【机器人当前周边设备实时方位与待机位】\n{sp_txt}"
        if hasattr(scene_graph, "fuzzy_match_devices") and str(request.query_text or "").strip():
            f_hits = scene_graph.fuzzy_match_devices(
                request.query_text, room_id=str(request.room_id or ""), robot_pose=robot_pose_obj, top_k=2
            )
            f_hits = [fh for fh in f_hits if float(fh.get("score", 0.0)) >= 0.30]
            if f_hits:
                f_lines = [
                    f"- {fh['name']} [{fh['poi_id']}] (房间 {fh['room_id']}, 匹配度={fh['score']}"
                    + (f", {fh['sector']} {fh['distance_m']}m" if fh.get("sector") else "")
                    + ")"
                    for fh in f_hits
                ]
                fuzzy_section = "\n\n【模糊/方位候选设备提示】\n" + "\n".join(f_lines)
    visual_hint_section = ""
    if visual_poi_hints:
        vh_lines = [
            f"- {vh.get('name', vh.get('poi_id', ''))} [{vh.get('poi_id', '')}] (视觉参考照相似度={vh.get('score', 0.0)})"
            for vh in visual_poi_hints[:3]
        ]
        visual_hint_section = "\n\n【设备参考照视觉匹配候选】\n" + "\n".join(vh_lines)
    web_cfg = get_web_search_config()
    web_enabled = bool(web_cfg.get("enabled", True))
    default_city = str(web_cfg.get("default_city") or "珠海")
    web_note = (
        "目前轻量联网已开启。"
        if web_enabled
        else "当前联网查询功能已关闭，如用户询问实时天气或联网新闻，请礼貌说明联网功能已关闭并提示可在中控台开启，严禁编造。"
    )
    local_time_str = format_local_time_context()
    text_tool_proto = ""
    if include_text_tool_protocol:
        text_tool_proto = (
            _TEXT_TOOL_PROTOCOL_BASE.format(room_enum_str=room_enum_str)
            + (_TEXT_TOOL_PROTOCOL_WEB.format(room_hint=room_hint) if web_enabled else "")
            + _TEXT_TOOL_PROTOCOL_FOOTER
        )
    # Static prefix first for >85% llama-server KV cache hit rate; dynamic per-turn fields strictly at tail.
    editable = get_prompt_config()["sections"]
    context = {"scene_scope": scene_scope, "audience_level": request.audience_level}
    render = lambda text: re.sub(r"\{(scene_scope|audience_level)\}", lambda m: str(context[m[1]]), text)
    tool_rules, label_rules = _LOCKED_SYSTEM_RULES.split("\n6. ", 1)
    static_core = (
        render(editable["persona"])
        + "\n请严格遵守以下规则：\n"
        + render(editable["safety"])
        + "\n" + tool_rules.format(default_weather_city=default_city, web_search_status_note=web_note, room_hint=room_hint)
        + "\n" + render(editable["tour_rules"])
        + "\n" + render(editable["spoken_style"])
        + "\n6. " + label_rules
        + text_tool_proto
    )
    scene_section = f"\n\n【展区空间上下文】\n{scene_ctx or scene_scope}"
    time_section = f"\n\n【当前本地时间】\n{local_time_str}"
    kb_section = f"\n\n【官方知识库检索片段】\n{kb_block}"

    walk_hint = build_contextual_walk_hint(request.query_text, getattr(request, "conversation_history", None))
    user_query_for_prompt = f"{request.query_text}\n{walk_hint}" if walk_hint else request.query_text

    # Downscale images cleanly to control mmproj KV/token footprint under 8192 context.
    valid_images = [f for f in frames if f.image_b64 and not f.image_b64.startswith("[")][:3]
    img_max_dim = 560 if len(valid_images) > 1 else 768
    prepared_imgs: List[Tuple[VisionFrame, str, int]] = []
    for fr in valid_images:
        scaled_b64 = _downscale_b64_image_if_needed(fr.image_b64, max_dim=img_max_dim)
        prepared_imgs.append((fr, scaled_b64, _estimate_image_tokens(scaled_b64)))

    history_items: List[Dict[str, str]] = []
    for item in list(getattr(request, "conversation_history", None) or [])[-6:]:
        if isinstance(item, dict):
            role = str(item.get("role") or "").strip()
            content = str(item.get("content") or "").strip()
            if role in ("user", "assistant") and content:
                history_items.append({"role": role, "content": content})

    # Enforce context budget strictly before inference, never dropping static_core or user_query.
    trimmed_sections: List[str] = []
    core_tokens = _estimate_text_tokens(static_core) + _estimate_text_tokens(user_query_for_prompt) + _estimate_text_tokens(time_section)
    max_img_budget = max(0, input_budget - core_tokens - 512)
    while len(prepared_imgs) > 1 and sum(x[2] for x in prepared_imgs) > max_img_budget:
        prepared_imgs.pop()
        if "extra_images" not in trimmed_sections:
            trimmed_sections.append("extra_images")
    img_tokens = sum(x[2] for x in prepared_imgs)

    def _current_total() -> int:
        sys_t = _estimate_text_tokens(
            static_core
            + poi_section
            + scene_section
            + time_section
            + telem_section
            + spatial_section
            + fuzzy_section
            + visual_hint_section
            + kb_section
        )
        hist_t = sum(_estimate_text_tokens(h["content"]) + 8 for h in history_items)
        usr_t = _estimate_text_tokens(user_query_for_prompt) + img_tokens + 16 * len(prepared_imgs)
        return sys_t + hist_t + usr_t

    # 1) Trim older conversation history turns first (keeping at least last 2 turns trimmed if needed)
    while len(history_items) > 2 and _current_total() > input_budget:
        history_items.pop(0)
        if "history_oldest" not in trimmed_sections:
            trimmed_sections.append("history_oldest")
    if _current_total() > input_budget and history_items:
        for h in history_items:
            if len(h["content"]) > 260:
                h["content"] = h["content"][:257] + "..."
        if "history_truncated" not in trimmed_sections:
            trimmed_sections.append("history_truncated")
    while history_items and _current_total() > input_budget:
        history_items.pop(0)
        if "history_dropped" not in trimmed_sections:
            trimmed_sections.append("history_dropped")

    # 2) Trim verbose telemetry/POI/scene/KB tails while preserving safety core + query
    if _current_total() > input_budget and telem_section:
        over = _current_total() - input_budget
        telem_section = _truncate_text_to_tokens(telem_section, max(120, _estimate_text_tokens(telem_section) - over))
        trimmed_sections.append("telemetry")
    if _current_total() > input_budget and poi_section:
        over = _current_total() - input_budget
        poi_section = _truncate_text_to_tokens(poi_section, max(120, _estimate_text_tokens(poi_section) - over))
        trimmed_sections.append("poi_catalog")
    if _current_total() > input_budget and kb_section:
        over = _current_total() - input_budget
        kb_section = _truncate_text_to_tokens(kb_section, max(180, _estimate_text_tokens(kb_section) - over))
        trimmed_sections.append("kb_chunks")
    if _current_total() > input_budget and scene_section:
        over = _current_total() - input_budget
        scene_section = _truncate_text_to_tokens(scene_section, max(120, _estimate_text_tokens(scene_section) - over))
        trimmed_sections.append("scene_context")

    sys_msg = (
        static_core
        + poi_section
        + scene_section
        + time_section
        + telem_section
        + spatial_section
        + fuzzy_section
        + visual_hint_section
        + kb_section
    )

    user_content: Any
    if prepared_imgs:
        parts: List[Dict[str, Any]] = [{"type": "text", "text": user_query_for_prompt}]
        for fr, scaled_b64, _tok in prepared_imgs:
            cam_id = str(getattr(fr, "camera_id", "") or "rgb_front").strip()
            cam_label = _CAMERA_VIEW_LABELS.get(cam_id, f"[相机视角: {cam_id}]")
            parts.append({"type": "text", "text": cam_label})
            parts.append({"type": "image_url", "image_url": {"url": scaled_b64}})
        user_content = parts
    else:
        user_content = user_query_for_prompt

    msgs: List[Dict[str, Any]] = [{"role": "system", "content": sys_msg}]
    for h in history_items:
        msgs.append({"role": h["role"], "content": h["content"]})
    msgs.append({"role": "user", "content": user_content})

    _BUDGET_TLS.last_budget = {
        "ctx_limit": ctx_limit,
        "reserved_output_tokens": reserved_out,
        "tools_est": tools_overhead,
        "system_est": _estimate_text_tokens(sys_msg),
        "history_est": sum(_estimate_text_tokens(h["content"]) + 8 for h in history_items),
        "user_text_est": _estimate_text_tokens(user_query_for_prompt),
        "images_count": len(prepared_imgs),
        "images_est": img_tokens,
        "total_est": _current_total(),
        "trimmed_sections": trimmed_sections,
    }
    return msgs
