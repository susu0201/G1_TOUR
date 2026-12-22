"""Zero-latency local time, keyless weather (Zhuhai default), and isolated web search tools."""

from __future__ import annotations

import asyncio
from datetime import datetime
import html
import json
import os
from pathlib import Path
import re
import threading
import time
from typing import Any, Dict, List, Optional, Tuple
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET

try:
    from zoneinfo import ZoneInfo
except ImportError:  # pragma: no cover
    ZoneInfo = None  # type: ignore

try:
    import httpx  # type: ignore
except ImportError:  # pragma: no cover - urllib fallback on minimal hosts
    httpx = None  # type: ignore

import yaml

DEFAULT_CONFIG_PATH = Path(__file__).resolve().parents[3] / "config" / "brain_backends.yaml"

_WEEKDAY_CN = ("星期一", "星期二", "星期三", "星期四", "星期五", "星期六", "星期日")

# Verified CMA station IDs (`weather.cma.cn/api/weather/view?stationid=<id>`)
CMA_CITY_STATION_IDS: Dict[str, str] = {
    "珠海": "59488",
    "香洲": "59488",
    "横琴": "59488",
    "金湾": "59488",
    "斗门": "59488",
    "zhuhai": "59488",
    "广州": "59287",
    "guangzhou": "59287",
    "深圳": "59493",
    "shenzhen": "59493",
    "中山": "59485",
    "东莞": "59289",
    "香港": "45005",
    "hongkong": "45005",
    "北京": "54511",
    "beijing": "54511",
    "上海": "58367",
    "shanghai": "58367",
    "天津": "54517_tj",
    "tianjin": "54517_tj",
    "成都": "S1003",
    "chengdu": "S1003",
    "三亚": "M1068",
    "sanya": "M1068",
    "杭州": "58457",
    "hangzhou": "58457",
    "南京": "58238",
    "nanjing": "58238",
    "苏州": "58349",
    "武汉": "57494",
    "wuhan": "57494",
    "长沙": "57687",
    "合肥": "58321",
    "青岛": "54857",
    "厦门": "59134",
    "福州": "58847",
    "昆明": "56778",
    "沈阳": "54342",
    "哈尔滨": "50953",
    "大连": "54662",
    "济南": "54823",
    "郑州": "57083",
    "海口": "59758",
}

_LAB_ROOM_RE = re.compile(r"(?<!\d)18(?:0[1-9]|1[0-4])(?!\d)")
_LAB_CN_ROOM_RE = re.compile(r"幺八(?:零[一二三四五六七八九]|一[零一二三四])")
_LAB_LOCATION_RE = re.compile(
    r"(?:18\s*(?:楼|层|f|F)|本实验室|我们实验室|咱们实验室|贵实验室|该实验室|实验室地下|地下[一二三四五1-5]层|本展厅)"
)
_HTML_TAG_RE = re.compile(r"<[^>]+>")


def _parse_bool(val: Any, default: bool = True) -> bool:
    if isinstance(val, bool):
        return val
    if val is None:
        return default
    raw = str(val).strip().lower()
    if raw in ("1", "true", "yes", "on", "y"):
        return True
    if raw in ("0", "false", "no", "off", "n"):
        return False
    return default


def format_local_time_context(
    now: Optional[datetime] = None,
    tz_name: str = "Asia/Shanghai",
) -> str:
    """Format current local date, Chinese weekday, and HH:MM without network calls."""
    dt = now
    if dt is None:
        if ZoneInfo is not None:
            try:
                dt = datetime.now(ZoneInfo(tz_name))
            except Exception:
                dt = datetime.now()
        else:
            dt = datetime.now()
    weekday = _WEEKDAY_CN[dt.weekday()]
    return f"{dt.year}年{dt.month:02d}月{dt.day:02d}日 {weekday} {dt.hour:02d}:{dt.minute:02d}（本地时间）"


class _WebToolsState:
    def __init__(self, config_path: Path = DEFAULT_CONFIG_PATH) -> None:
        self._lock = threading.Lock()
        self._config_path = config_path
        self._enabled: bool = True
        self._default_city: str = "珠海"
        self._weather_timeout_s: float = 2.5
        self._search_timeout_s: float = 3.0
        self.reload_from_config()

    def reload_from_config(self) -> None:
        enabled = True
        default_city = "珠海"
        weather_timeout = 2.5
        search_timeout = 3.0
        if self._config_path.exists():
            try:
                data = yaml.safe_load(self._config_path.read_text(encoding="utf-8")) or {}
                wt = dict(data.get("web_tools") or {})
                if "enable_web_search" in wt:
                    enabled = _parse_bool(wt["enable_web_search"], default=True)
                if wt.get("default_city"):
                    default_city = str(wt["default_city"]).strip() or "珠海"
                if wt.get("weather_timeout_s") is not None:
                    weather_timeout = max(0.5, min(5.0, float(wt["weather_timeout_s"])))
                if wt.get("search_timeout_s") is not None:
                    search_timeout = max(0.5, min(5.0, float(wt["search_timeout_s"])))
            except Exception:
                pass
        if "ENABLE_WEB_SEARCH" in os.environ:
            enabled = _parse_bool(os.environ.get("ENABLE_WEB_SEARCH"), default=enabled)
        if os.environ.get("DEFAULT_WEATHER_CITY", "").strip():
            default_city = os.environ["DEFAULT_WEATHER_CITY"].strip()
        with self._lock:
            self._enabled = enabled
            self._default_city = default_city
            self._weather_timeout_s = weather_timeout
            self._search_timeout_s = search_timeout

    def snapshot(self) -> Dict[str, Any]:
        with self._lock:
            return {
                "enabled": self._enabled,
                "default_city": self._default_city,
                "weather_timeout_s": self._weather_timeout_s,
                "search_timeout_s": self._search_timeout_s,
            }

    def update(
        self,
        *,
        enabled: Optional[bool] = None,
        default_city: Optional[str] = None,
    ) -> Dict[str, Any]:
        with self._lock:
            if enabled is not None:
                self._enabled = bool(enabled)
            if default_city is not None:
                cleaned = str(default_city).strip()
                if cleaned:
                    self._default_city = cleaned
            return {
                "enabled": self._enabled,
                "default_city": self._default_city,
                "weather_timeout_s": self._weather_timeout_s,
                "search_timeout_s": self._search_timeout_s,
            }


_STATE = _WebToolsState()


def get_web_search_config() -> Dict[str, Any]:
    return _STATE.snapshot()


def update_web_search_config(
    *,
    enabled: Optional[bool] = None,
    default_city: Optional[str] = None,
) -> Dict[str, Any]:
    return _STATE.update(enabled=enabled, default_city=default_city)


def is_lab_restricted_query(query: str, scene_graph: Any = None) -> Tuple[bool, str]:
    """Enforce code-level isolation: forbid web_search on lab rooms 1801-1814 or lab equipment."""
    q = re.sub(r"\s+", " ", str(query or "")).strip()
    if not q:
        return False, ""
    m_room = _LAB_ROOM_RE.search(q)
    if m_room:
        return True, f"lab_room_restricted:{m_room.group(0)}"
    m_cn_room = _LAB_CN_ROOM_RE.search(q)
    if m_cn_room:
        return True, f"lab_room_restricted:{m_cn_room.group(0)}"
    m_loc = _LAB_LOCATION_RE.search(q)
    if m_loc:
        return True, f"lab_location_restricted:{m_loc.group(0)}"

    if scene_graph is not None:
        for pid, dev in getattr(scene_graph, "devices", {}).items():
            if pid and pid.lower() in q.lower():
                return True, f"lab_poi_restricted:{pid}"
            dname = str(getattr(dev, "name", "") or "").strip()
            if dname and dname in q:
                return True, f"lab_device_restricted:{dname}"
        for rid, room in getattr(scene_graph, "rooms", {}).items():
            rname = str(getattr(room, "name", "") or "").strip()
            if rname and rname in q:
                return True, f"lab_room_name_restricted:{rid}"

    # Catch unambiguous internal lab equipment phrases even without scene_graph instance
    # (generic robotics/AI concepts like "数字孪生" or "灵巧手" are only restricted when present in scene_graph)
    for kw in (
        "算力机房",
        "算力节点",
        "康复外骨骼",
        "步态台架",
        "双臂装配",
        "双足人形动态步态",
        "实验室智能沙盘",
        "实验室设备",
        "科研设备参数",
        "特种移动底盘",
    ):
        if kw in q:
            return True, f"lab_keyword_restricted:{kw}"
    return False, ""


async def _http_get_text(
    url: str,
    *,
    timeout_s: float,
    headers: Optional[Dict[str, str]] = None,
) -> str:
    hdrs = {"Accept-Language": "zh-CN,zh;q=0.9", "User-Agent": "Mozilla/5.0"}
    if headers:
        hdrs.update(headers)
    eff_timeout = max(0.3, float(timeout_s))
    if httpx is not None:
        async with httpx.AsyncClient(timeout=eff_timeout, follow_redirects=True) as client:
            resp = await client.get(url, headers=hdrs)
            resp.raise_for_status()
            return resp.text

    def _sync_get() -> str:
        req = urllib.request.Request(url, headers=hdrs)
        with urllib.request.urlopen(req, timeout=eff_timeout) as resp:
            return resp.read().decode("utf-8", errors="replace")

    return await asyncio.to_thread(_sync_get)


def _normalize_city_key(city: str) -> str:
    c = str(city or "").strip()
    for suffix in ("特别行政区", "市", "区", "县"):
        if len(c) > 2 and c.endswith(suffix):
            c = c[: -len(suffix)]
            break
    return c


def _format_cma_weather(data: Dict[str, Any], requested_city: str) -> Optional[Dict[str, Any]]:
    payload = data.get("data") if isinstance(data, dict) else None
    if not isinstance(payload, dict):
        return None
    loc = payload.get("location") or {}
    now = payload.get("now") or {}
    daily = (payload.get("daily") or [{}])[0] or {}

    loc_name = str(loc.get("name") or requested_city).strip()
    temp = now.get("temperature")
    feelst = now.get("feelst")
    humidity = now.get("humidity")
    wind_dir = str(now.get("windDirection") or "").strip()
    wind_scale = str(now.get("windScale") or "").strip()
    day_txt = str(daily.get("dayText") or "").strip()
    night_txt = str(daily.get("nightText") or "").strip()
    high = daily.get("high")
    low = daily.get("low")
    updated = str(now.get("lastUpdate") or "").strip()

    if temp is None and not day_txt:
        return None

    weather_desc = day_txt or night_txt or "天气平稳"
    if day_txt and night_txt and night_txt != day_txt:
        weather_desc = f"{day_txt}转{night_txt}"

    parts: List[str] = [f"{loc_name}当前天气{weather_desc}"]
    if temp is not None:
        parts.append(f"实时气温 {round(float(temp), 1)} 摄氏度")
    if feelst is not None:
        parts.append(f"体感约 {round(float(feelst), 1)} 摄氏度")
    if low is not None and high is not None:
        parts.append(f"今日 {round(float(low))} 到 {round(float(high))} 度")
    if humidity is not None:
        parts.append(f"湿度 {round(float(humidity))}%")
    if wind_scale:
        if wind_dir and wind_dir != "9999":
            parts.append(f"{wind_dir}{wind_scale}")
        else:
            parts.append(wind_scale)

    return {
        "ok": True,
        "source": "cma",
        "city": loc_name,
        "weather": weather_desc,
        "temperature_c": temp,
        "feels_like_c": feelst,
        "humidity_pct": humidity,
        "high_c": high,
        "low_c": low,
        "wind_scale": wind_scale,
        "last_update": updated,
        "summary_cn": "，".join(parts) + "。",
    }


def _format_wttr_weather(data: Dict[str, Any], requested_city: str) -> Optional[Dict[str, Any]]:
    cur_list = data.get("current_condition") if isinstance(data, dict) else None
    if not isinstance(cur_list, list) or not cur_list:
        return None
    cur = cur_list[0] or {}
    daily = (data.get("weather") or [{}])[0] or {}
    temp = cur.get("temp_C")
    feels = cur.get("FeelsLikeC")
    hum = cur.get("humidity")
    lang_zh = cur.get("lang_zh") or cur.get("weatherDesc") or []
    desc = str(lang_zh[0].get("value", "")).strip() if isinstance(lang_zh, list) and lang_zh else ""
    high = daily.get("maxtempC")
    low = daily.get("mintempC")

    parts = [f"{requested_city}当前{desc or '天气平稳'}"]
    if temp is not None:
        parts.append(f"实时气温 {temp} 摄氏度")
    if feels is not None:
        parts.append(f"体感 {feels} 摄氏度")
    if low is not None and high is not None:
        parts.append(f"今日 {low} 到 {high} 度")
    if hum is not None:
        parts.append(f"湿度 {hum}%")
    return {
        "ok": True,
        "source": "wttr",
        "city": requested_city,
        "weather": desc,
        "temperature_c": temp,
        "feels_like_c": feels,
        "humidity_pct": hum,
        "high_c": high,
        "low_c": low,
        "summary_cn": "，".join(parts) + "。",
    }


async def fetch_weather(
    city: str = "",
    *,
    timeout_s: Optional[float] = None,
) -> Dict[str, Any]:
    """Fetch concise real-time weather without API keys (strict <= 2.5s timeout budget)."""
    cfg = get_web_search_config()
    target_city = str(city or "").strip() or cfg["default_city"] or "珠海"
    if not cfg["enabled"]:
        return {
            "ok": False,
            "disabled": True,
            "city": target_city,
            "summary_cn": "当前已关闭联网查询功能，暂时无法查询实时天气，您可以随时在 Web 中控台重新开启。",
        }

    budget_s = float(timeout_s if timeout_s is not None else cfg["weather_timeout_s"])
    deadline = time.monotonic() + max(0.4, budget_s)
    key = _normalize_city_key(target_city)
    station_id = CMA_CITY_STATION_IDS.get(key) or CMA_CITY_STATION_IDS.get(key.lower())

    last_err = ""
    if not station_id and (deadline - time.monotonic()) > 0.7:
        try:
            ac_url = "https://weather.cma.cn/api/autocomplete?q=" + urllib.parse.quote(key)
            ac_raw = await _http_get_text(ac_url, timeout_s=min(1.0, deadline - time.monotonic()))
            ac_data = json.loads(ac_raw)
            rows = ac_data.get("data") or []
            for exact_only in (True, False):
                for row in rows:
                    parts = str(row).split("|")
                    if len(parts) < 4 or parts[3].strip() != "中国":
                        continue
                    name_cn = parts[1].strip()
                    if (exact_only and name_cn == key) or (not exact_only and name_cn.startswith(key)):
                        station_id = parts[0].strip()
                        break
                if station_id:
                    break
        except Exception as exc:
            last_err = str(exc)
            station_id = None

    rem = deadline - time.monotonic()
    if station_id and rem > 0.25:
        try:
            view_url = f"https://weather.cma.cn/api/weather/view?stationid={urllib.parse.quote(station_id)}"
            view_raw = await _http_get_text(view_url, timeout_s=min(1.8, rem))
            parsed = _format_cma_weather(json.loads(view_raw), target_city)
            if parsed is not None:
                return parsed
        except Exception as exc:
            last_err = str(exc)

    rem = deadline - time.monotonic()
    if rem > 0.4:
        try:
            wttr_url = f"https://wttr.in/{urllib.parse.quote(target_city)}?format=j1&lang=zh"
            wttr_raw = await _http_get_text(wttr_url, timeout_s=rem)
            parsed_wttr = _format_wttr_weather(json.loads(wttr_raw), target_city)
            if parsed_wttr is not None:
                return parsed_wttr
        except Exception as exc:
            last_err = str(exc)

    if last_err:
        return {
            "ok": False,
            "degraded": True,
            "city": target_city,
            "error": last_err,
            "summary_cn": f"当前外网连接超时或暂不可用，暂时无法获取{target_city}的实时天气，室内导览服务正常运行。",
        }

    return {
        "ok": False,
        "degraded": True,
        "city": target_city,
        "error": "weather_unavailable",
        "summary_cn": f"暂时未查到{target_city}的实时天气信息，室内导览服务正常运行。",
    }


def _clean_html_snippet(raw: str, max_chars: int = 140) -> str:
    txt = html.unescape(_HTML_TAG_RE.sub(" ", str(raw or "")))
    txt = re.sub(r"\s+", " ", txt).strip()
    if len(txt) > max_chars:
        return txt[: max_chars - 1].rstrip() + "…"
    return txt


def parse_bing_rss_items(xml_text: str, max_results: int = 3) -> List[Dict[str, str]]:
    """Parse concise search snippets from Bing CN RSS XML."""
    results: List[Dict[str, str]] = []
    if not xml_text or "<item" not in xml_text:
        return results
    try:
        root = ET.fromstring(xml_text)
    except ET.ParseError:
        return results
    for item in root.findall(".//item"):
        title = _clean_html_snippet(item.findtext("title") or "", max_chars=60)
        snippet = _clean_html_snippet(item.findtext("description") or "", max_chars=140)
        link = str(item.findtext("link") or "").strip()
        if not (title or snippet):
            continue
        results.append({"title": title, "snippet": snippet, "url": link})
        if len(results) >= max(1, int(max_results)):
            break
    return results


def parse_bing_html_items(html_text: str, max_results: int = 3) -> List[Dict[str, str]]:
    """Parse fallback search results from Bing CN HTML page."""
    results: List[Dict[str, str]] = []
    if not html_text:
        return results
    for block in re.findall(r'<li class="b_algo".*?</li>', html_text, flags=re.DOTALL):
        h2_m = re.search(r"<h2[^>]*>(.*?)</h2>", block, flags=re.DOTALL)
        p_m = re.search(r"<p[^>]*>(.*?)</p>", block, flags=re.DOTALL)
        title = _clean_html_snippet(h2_m.group(1) if h2_m else "", max_chars=60)
        snippet = _clean_html_snippet(p_m.group(1) if p_m else "", max_chars=140)
        if not (title or snippet):
            continue
        results.append({"title": title, "snippet": snippet, "url": ""})
        if len(results) >= max(1, int(max_results)):
            break
    return results


def _looks_like_bing_dict_fallback(query: str, results: List[Dict[str, str]]) -> bool:
    """Detect when Bing CN truncated a multi-term CJK query into a single-char dictionary lookup."""
    if not results or any(tok in query for tok in ("汉语", "意思", "怎么读", "拼音", "字典", "词典")):
        return False
    first_title = str(results[0].get("title") or "")
    return any(marker in first_title for marker in ("汉语文字", "汉语词汇", "汉典", "新华字典"))


async def search_web_snippets(
    query: str,
    *,
    scene_graph: Any = None,
    max_results: int = 3,
    timeout_s: Optional[float] = None,
) -> Dict[str, Any]:
    """Perform lightweight keyless web search returning <= 3 concise snippets (strict lab isolation)."""
    q = re.sub(r"\s+", " ", str(query or "")).strip()
    cfg = get_web_search_config()
    if not q:
        return {"ok": False, "query": q, "results": [], "summary_cn": "请告诉我您想联网查询的公共信息关键词。"}

    blocked, reason = is_lab_restricted_query(q, scene_graph=scene_graph)
    if blocked:
        return {
            "ok": False,
            "blocked": True,
            "reason": reason,
            "query": q,
            "results": [],
            "summary_cn": "抱歉，当前实验室官方资料库中暂未收录该问题的确切内容，为避免误导，我不能凭空猜测。",
        }

    if not cfg["enabled"]:
        return {
            "ok": False,
            "disabled": True,
            "query": q,
            "results": [],
            "summary_cn": "当前已关闭联网搜索功能，仅支持基于本地实验室知识库为您解答，您可以在中控台重新开启。",
        }

    cap = max(1, min(3, int(max_results)))
    budget_s = float(timeout_s if timeout_s is not None else cfg["search_timeout_s"])
    deadline = time.monotonic() + max(0.5, budget_s)
    results: List[Dict[str, str]] = []
    source = ""
    last_err = ""

    # 1) Primary: Bing CN HTML (~500ms, preserves full multi-word Chinese queries accurately)
    rem = deadline - time.monotonic()
    if rem > 0.5:
        try:
            html_url = "https://cn.bing.com/search?q=" + urllib.parse.quote(q)
            html_raw = await _http_get_text(
                html_url,
                timeout_s=min(2.3, rem),
                headers={
                    "User-Agent": (
                        "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 "
                        "(KHTML, like Gecko) Chrome/126.0.0.0 Safari/537.36"
                    )
                },
            )
            results = parse_bing_html_items(html_raw, max_results=cap)
            if results and _looks_like_bing_dict_fallback(q, results) and len(q.split()) > 2:
                compact_q = " ".join(q.split()[:2])
                rem_retry = deadline - time.monotonic()
                if rem_retry > 0.5:
                    retry_url = "https://cn.bing.com/search?q=" + urllib.parse.quote(compact_q)
                    retry_raw = await _http_get_text(
                        retry_url,
                        timeout_s=min(1.5, rem_retry),
                        headers={
                            "User-Agent": (
                                "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 "
                                "(KHTML, like Gecko) Chrome/126.0.0.0 Safari/537.36"
                            )
                        },
                    )
                    retry_res = parse_bing_html_items(retry_raw, max_results=cap)
                    if retry_res and not _looks_like_bing_dict_fallback(compact_q, retry_res):
                        results = retry_res
            if results:
                source = "bing_html"
        except Exception as exc:
            last_err = str(exc)

    # 2) Fallback: Bing CN RSS (XML)
    rem = deadline - time.monotonic()
    if not results and rem > 0.4:
        try:
            rss_url = "https://cn.bing.com/search?q=" + urllib.parse.quote(q) + "&format=rss"
            rss_raw = await _http_get_text(
                rss_url,
                timeout_s=rem,
                headers={"User-Agent": "curl/8.5.0"},
            )
            results = parse_bing_rss_items(rss_raw, max_results=cap)
            if results:
                source = "bing_rss"
        except Exception as exc:
            last_err = str(exc)

    # 3) Fallback: Baidu Baike summary API for encyclopedic terms
    rem = deadline - time.monotonic()
    if not results and rem > 0.4:
        try:
            baike_url = (
                "https://baike.baidu.com/api/openapi/BaikeLemmaCardApi"
                "?scope=103&format=json&appid=379020&bk_length=240&bk_key="
                + urllib.parse.quote(q)
            )
            bk_raw = await _http_get_text(baike_url, timeout_s=rem)
            bk_data = json.loads(bk_raw)
            abstract = _clean_html_snippet(bk_data.get("abstract") or bk_data.get("desc") or "", max_chars=180)
            if abstract:
                results = [{"title": str(bk_data.get("title") or q), "snippet": abstract, "url": str(bk_data.get("url") or "")}]
                source = "baike"
        except Exception as exc:
            last_err = str(exc)

    if not results:
        if last_err:
            return {
                "ok": False,
                "degraded": True,
                "query": q,
                "results": [],
                "error": last_err,
                "summary_cn": "当前外网连接超时或暂不可用，暂时无法联网检索最新公共信息，室内导览知识库服务正常。",
            }
        return {
            "ok": False,
            "query": q,
            "results": [],
            "summary_cn": f"抱歉，刚才联网检索「{q}」没有找到明确摘要。",
        }

    lines = []
    for idx, item in enumerate(results[:cap], start=1):
        snippet = item.get("snippet") or item.get("title") or ""
        title = item.get("title") or ""
        lines.append(f"{idx}. {title}：{snippet}" if (title and snippet and title not in snippet) else f"{idx}. {snippet or title}")

    first_summary = results[0].get("snippet") or results[0].get("title") or ""
    return {
        "ok": True,
        "source": source,
        "query": q,
        "results": results[:cap],
        "context_text": "\n".join(lines),
        "summary_cn": f"为您查到相关公共信息：{first_summary}",
    }
