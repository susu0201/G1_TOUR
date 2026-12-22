"""Lightweight hybrid grounded RAG engine with scene-graph injection & anti-hallucination guard."""

from __future__ import annotations

import json
import math
import re
import threading
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional

from tour_guide_fsm.scene_graph import DEFAULT_PROJECT_ROOT, DEFAULT_SCENE_GRAPH_PATH, FloorSceneGraph
try:
    from tour_guide_fsm.scene_manager import SceneManager
except ImportError:  # pragma: no cover
    SceneManager = None  # type: ignore

DEFAULT_CHUNKS_PATH = DEFAULT_PROJECT_ROOT / "data" / "knowledge_base" / "parsed" / "chunks.jsonl"


@dataclass
class RetrievalHit:
    chunk_id: str
    title: str
    text: str
    room_id: str
    poi_id: str
    audience_level: str
    score: float


_STOP_TOKENS = {
    "请问", "什么", "多少", "怎么", "如何", "可以", "是否", "这个", "那个", "一下", "我们", "你们",
    "实验室", "实验", "的", "了", "是", "在", "和", "有", "吗", "呢", "啊", "吧",
}


def _tokenize_mixed(text: str) -> List[str]:
    """Tokenize English/digits by word and CJK runs by bigrams for anti-hallucination precision."""
    lowered = text.lower()
    words = [w for w in re.findall(r"[a-z0-9_]+", lowered) if w not in _STOP_TOKENS]
    cjk_runs = re.findall(r"[\u4e00-\u9fff]+", lowered)
    tokens: List[str] = list(words)
    for run in cjk_runs:
        if len(run) == 1:
            if run not in _STOP_TOKENS:
                tokens.append(run)
        else:
            for i in range(len(run) - 1):
                bg = run[i : i + 2]
                if bg not in _STOP_TOKENS:
                    tokens.append(bg)
    return tokens


def _extract_queried_room_ids(query: str, scene_graph: Optional[FloorSceneGraph]) -> List[str]:
    """Identify room IDs explicitly mentioned by ID or name inside the user's query."""
    if scene_graph is None or not getattr(scene_graph, "rooms", None):
        return []
    q = str(query or "").strip()
    q_low = q.lower()
    if not q_low:
        return []
    matched: List[str] = []
    for rid, room in scene_graph.rooms.items():
        rid_str = str(rid).strip()
        rname = str(getattr(room, "name", "") or "").strip()
        if rid_str and rid_str.lower() in q_low:
            matched.append(rid_str)
        elif rname and rname != "待录入资料" and len(rname) >= 2 and rname.lower() in q_low:
            matched.append(rid_str)
    return matched


class GroundedRAGEngine:
    """Retrieves verified lab knowledge chunks with hot-reload and strict refusal on low confidence."""

    def __init__(
        self,
        chunks_path: Path = DEFAULT_CHUNKS_PATH,
        scene_graph_path: Optional[Path] = None,
        min_score_threshold: float = 0.24,
    ) -> None:
        self.chunks_path = chunks_path
        self._explicit_scene_path = scene_graph_path is not None
        resolved_scene_path = scene_graph_path
        if resolved_scene_path is None and SceneManager is not None:
            try:
                mgr = SceneManager(DEFAULT_PROJECT_ROOT)
                cand = mgr.get_active_scene_path()
                if cand.exists():
                    resolved_scene_path = cand
            except Exception:
                resolved_scene_path = None
        self.scene_graph_path = resolved_scene_path or DEFAULT_SCENE_GRAPH_PATH
        self._active_scene_cfg_path = self.scene_graph_path.parents[2] / "active_scene.yaml" if (
            len(self.scene_graph_path.parents) >= 3 and self.scene_graph_path.parent.parent.name == "scenes"
        ) else (DEFAULT_PROJECT_ROOT / "config" / "active_scene.yaml")
        self.min_score_threshold = min_score_threshold
        self.chunks: List[Dict[str, Any]] = []
        self._last_mtime: float = -1.0
        self._last_scene_mtime: int = -1
        self._last_active_scene_mtime: int = -1
        self._idf: Dict[str, float] = {}
        self._lock = threading.RLock()
        self.scene_graph: Optional[FloorSceneGraph] = (
            FloorSceneGraph.from_yaml(self.scene_graph_path) if self.scene_graph_path.exists() else None
        )
        self._refresh_scene_mtimes_locked()
        self.reload(force=True)

    def _refresh_scene_mtimes_locked(self) -> None:
        try:
            self._last_scene_mtime = self.scene_graph_path.stat().st_mtime_ns if self.scene_graph_path.exists() else -1
        except OSError:
            self._last_scene_mtime = -1
        try:
            self._last_active_scene_mtime = (
                self._active_scene_cfg_path.stat().st_mtime_ns if self._active_scene_cfg_path.exists() else -1
            )
        except OSError:
            self._last_active_scene_mtime = -1

    def reload_scene_graph(self, scene_graph_path: Optional[Path] = None) -> None:
        with self._lock:
            target = scene_graph_path
            if target is None and not self._explicit_scene_path and SceneManager is not None:
                try:
                    mgr = SceneManager(DEFAULT_PROJECT_ROOT)
                    cand = mgr.get_active_scene_path()
                    if cand.exists():
                        target = cand
                except Exception:
                    pass
            if target is None:
                target = self.scene_graph_path
            else:
                self._explicit_scene_path = scene_graph_path is not None
            self.scene_graph_path = target
            if target.exists():
                self.scene_graph = FloorSceneGraph.from_yaml(target)
            self._refresh_scene_mtimes_locked()

    def reload(self, force: bool = False) -> int:
        with self._lock:
            if not self.chunks_path.exists():
                self.chunks = []
                self._idf = {}
                self._last_mtime = -1.0
                return 0
            mtime = self.chunks_path.stat().st_mtime
            if not force and mtime == self._last_mtime:
                return len(self.chunks)

            loaded: List[Dict[str, Any]] = []
            with self.chunks_path.open("r", encoding="utf-8") as f:
                for line in f:
                    line = line.strip()
                    if not line:
                        continue
                    obj = json.loads(line)
                    obj["_tokens"] = set(_tokenize_mixed(obj.get("text", "")))
                    loaded.append(obj)

            df: Dict[str, int] = {}
            for item in loaded:
                for tok in item["_tokens"]:
                    df[tok] = df.get(tok, 0) + 1
            n_docs = max(1, len(loaded))
            self._idf = {tok: math.log(1.0 + (n_docs - cnt + 0.5) / (cnt + 0.5)) for tok, cnt in df.items()}
            self.chunks = loaded
            self._last_mtime = mtime
            return len(self.chunks)

    def maybe_hot_reload(self) -> bool:
        reloaded = False
        with self._lock:
            if self.chunks_path.exists() and self.chunks_path.stat().st_mtime != self._last_mtime:
                self.reload(force=True)
                reloaded = True
            cur_scene_mtime = self.scene_graph_path.stat().st_mtime_ns if self.scene_graph_path.exists() else -1
            cur_act_mtime = (
                self._active_scene_cfg_path.stat().st_mtime_ns
                if self._active_scene_cfg_path.exists()
                else -1
            )
            if cur_scene_mtime != self._last_scene_mtime or (
                not self._explicit_scene_path and cur_act_mtime != self._last_active_scene_mtime
            ):
                self.reload_scene_graph(self.scene_graph_path if self._explicit_scene_path else None)
                reloaded = True
        return reloaded

    def retrieve(
        self,
        query: str,
        room_id: str = "",
        poi_id: str = "",
        audience_level: str = "standard",
        top_k: int = 3,
    ) -> List[RetrievalHit]:
        self.maybe_hot_reload()
        q_tokens = _tokenize_mixed(query)
        fuzzy_poi_ids: set[str] = set()
        if self.scene_graph is not None and hasattr(self.scene_graph, "fuzzy_match_devices"):
            try:
                f_hits = self.scene_graph.fuzzy_match_devices(query, room_id=room_id, top_k=2)
                for fh in f_hits:
                    if float(fh.get("score", 0.0)) >= 0.42:
                        fuzzy_poi_ids.add(str(fh["poi_id"]))
                        q_tokens.extend(_tokenize_mixed(str(fh.get("name") or "")))
            except Exception:
                pass
        with self._lock:
            chunks = self.chunks
            idf_map = self._idf
        if not q_tokens or not chunks:
            return []

        q_set = set(q_tokens)
        oov_idf = max(idf_map.values(), default=1.0)
        q_weights = sum(idf_map.get(t, oov_idf) for t in q_set) or 1.0

        hits: List[RetrievalHit] = []
        for ch in chunks:
            c_tokens = ch.get("_tokens", set())
            overlap = q_set.intersection(c_tokens)
            if not overlap:
                continue
            lexical = sum(idf_map.get(t, oov_idf) for t in overlap) / q_weights

            bonus = 0.0
            if lexical >= 0.14:
                if room_id and ch.get("room_id") == str(room_id):
                    bonus += 0.15
                if poi_id and ch.get("poi_id") == poi_id:
                    bonus += 0.15
                elif fuzzy_poi_ids and ch.get("poi_id") in fuzzy_poi_ids:
                    bonus += 0.12
                if audience_level and ch.get("audience_level") == audience_level:
                    bonus += 0.08

            score = round(min(1.0, lexical + bonus), 4)
            hits.append(
                RetrievalHit(
                    chunk_id=str(ch["chunk_id"]),
                    title=str(ch["title"]),
                    text=str(ch["text"]),
                    room_id=str(ch.get("room_id", "")),
                    poi_id=str(ch.get("poi_id", "")),
                    audience_level=str(ch.get("audience_level", "standard")),
                    score=score,
                )
            )

        hits.sort(key=lambda h: h.score, reverse=True)
        return hits[:top_k]

    def build_grounded_answer(
        self,
        query: str,
        room_id: str = "",
        poi_id: str = "",
        audience_level: str = "standard",
    ) -> Dict[str, Any]:
        hits = self.retrieve(query=query, room_id=room_id, poi_id=poi_id, audience_level=audience_level, top_k=3)
        sg = self.scene_graph
        queried_rids = _extract_queried_room_ids(query, sg)
        ctx_parts: List[str] = []
        if sg is not None:
            if room_id and str(room_id) in sg.rooms:
                ctx_parts.append(sg.to_context_summary(room_id))
            for qrid in queried_rids:
                if qrid != str(room_id or ""):
                    ctx_parts.append(sg.to_context_summary(qrid))
            if not ctx_parts:
                ctx_parts.append(sg.to_context_summary(room_id))
        scene_ctx = "\n".join(ctx_parts)

        if not hits or hits[0].score < self.min_score_threshold:
            if sg is not None:
                for qrid in queried_rids:
                    devs = sg.get_devices_in_room(qrid)
                    room = sg.get_room(qrid)
                    if devs:
                        names = "、".join(d.name for d in devs)
                        summary = f"（{room.summary}）" if (room and room.summary) else ""
                        return {
                            "grounded": True,
                            "confidence": 0.78,
                            "answer": f"房间 {qrid}{summary} 已标注设备有：{names}。",
                            "citations": [f"scene:{qrid}"],
                            "scene_context": scene_ctx,
                            "hits": hits,
                        }
                q_low = str(query or "").strip().lower()
                matched_devs = [
                    d for d in sg.devices.values()
                    if d.name.lower() in q_low or any(a.lower() in q_low for a in d.aliases if a)
                ]
                if not matched_devs and hasattr(sg, "fuzzy_match_devices"):
                    for fh in sg.fuzzy_match_devices(query, room_id=room_id, top_k=2):
                        if float(fh.get("score", 0.0)) >= 0.42 and fh["poi_id"] in sg.devices:
                            matched_devs.append(sg.devices[fh["poi_id"]])
                if matched_devs:
                    parts = [f"{d.name}位于房间 {d.room_id}" for d in matched_devs[:5]]
                    return {
                        "grounded": True,
                        "confidence": 0.75,
                        "answer": "；".join(parts) + "。",
                        "citations": [f"scene:{d.poi_id}" for d in matched_devs[:5]],
                        "scene_context": scene_ctx,
                        "hits": hits,
                    }
            return {
                "grounded": False,
                "confidence": hits[0].score if hits else 0.0,
                "answer": "抱歉，当前实验室官方讲解资料库中暂未收录该问题的确切参数或说明，为避免误导，我不能凭空猜测。我可以为您呼叫实验室老师解答，或继续带您参观已收录的房间设备。",
                "citations": [],
                "scene_context": scene_ctx,
                "hits": hits,
            }

        top = hits[0]
        # Strip title duplicate line if present
        lines = [ln.strip() for ln in top.text.splitlines() if ln.strip()]
        body = " ".join(lines[1:]) if len(lines) > 1 else top.text
        prefix = f"[{scene_ctx}] " if scene_ctx and room_id else ""
        return {
            "grounded": True,
            "confidence": top.score,
            "answer": f"{prefix}{body}".strip(),
            "citations": [h.chunk_id for h in hits if h.score >= self.min_score_threshold],
            "scene_context": scene_ctx,
            "hits": hits,
        }

    def get_device_explanation(
        self,
        poi_id: str = "",
        room_id: str = "",
        audience_level: str = "standard",
    ) -> Dict[str, Any]:
        """Look up grounded spoken explanation text for a device POI or room from KB chunks."""
        self.maybe_hot_reload()
        target_poi = poi_id.strip()
        target_room = room_id.strip()
        target_level = (audience_level or "standard").strip() or "standard"

        with self._lock:
            sg = self.scene_graph
            chunks_snap = list(self.chunks)

        dev = sg.devices.get(target_poi) if (sg and target_poi) else None
        if dev is not None and not target_room:
            target_room = dev.room_id
        if sg and not dev and target_room:
            primary = sg.get_primary_device(target_room)
            if primary is not None:
                target_poi = primary.poi_id
                dev = primary

        def _pick_chunk(chunks: List[Dict[str, Any]], level: str) -> Optional[Dict[str, Any]]:
            for ch in chunks:
                if str(ch.get("audience_level", "standard")) == level:
                    return ch
            for fallback in ("standard", "brief", "expert"):
                for ch in chunks:
                    if str(ch.get("audience_level", "")) == fallback:
                        return ch
            return chunks[0] if chunks else None

        poi_chunks = [c for c in chunks_snap if target_poi and str(c.get("poi_id", "")) == target_poi]
        room_chunks = [c for c in chunks_snap if target_room and str(c.get("room_id", "")) == target_room]
        chosen = _pick_chunk(poi_chunks, target_level) or _pick_chunk(room_chunks, target_level)

        room = sg.get_room(target_room) if (sg and target_room) else None
        room_name = room.name if room else target_room
        dev_name = dev.name if dev else ""

        if chosen is not None:
            raw_text = str(chosen.get("text", "")).strip()
            lines = [ln.strip() for ln in raw_text.splitlines() if ln.strip()]
            title = str(chosen.get("title", "")).strip()
            if len(lines) > 1 and (lines[0] == title or lines[0].startswith("#")):
                body = " ".join(lines[1:])
            else:
                body = " ".join(lines)
            intro = f"现在为您介绍 {target_room} {room_name}的{dev_name}。" if (target_room and dev_name) else ""
            if intro and dev_name and dev_name not in body:
                explanation = f"{intro}{body}"
            elif target_room and room_name and target_room not in body:
                explanation = f"{target_room} {room_name}：{body}"
            else:
                explanation = body
            cid = str(chosen.get("chunk_id", ""))
            return {
                "grounded": True,
                "explanation": explanation.strip(),
                "citations": [cid] if cid else [],
                "poi_id": str(chosen.get("poi_id", target_poi)),
                "room_id": str(chosen.get("room_id", target_room)),
                "device_name": dev_name or title,
                "audience_level": str(chosen.get("audience_level", target_level)),
            }

        if room is not None:
            summary = room.summary.strip()
            if dev_name:
                text = f"现在来到 {room.room_id} {room.name}，为您介绍核心设备 {dev_name}。{summary}"
            else:
                text = f"现在来到 {room.room_id} {room.name}。{summary}"
            return {
                "grounded": True,
                "explanation": text.strip(),
                "citations": [],
                "poi_id": target_poi,
                "room_id": room.room_id,
                "device_name": dev_name,
                "audience_level": target_level,
            }

        return {
            "grounded": False,
            "explanation": "",
            "citations": [],
            "poi_id": target_poi,
            "room_id": target_room,
            "device_name": dev_name,
            "audience_level": target_level,
        }
