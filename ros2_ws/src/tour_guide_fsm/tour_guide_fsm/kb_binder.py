"""AI-assisted real lab material parser & scene-graph / knowledge-base binder.

Converts unstructured real lab documents (Markdown/text/JSON pasted or uploaded by teachers)
into structured room bindings (1801-1814 or custom scene rooms), device/item POIs, and
standardized [room:...][poi:...][level:...] Markdown files ready for RAG ingestion.
"""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import re
import tempfile
import time
from typing import Any, Dict, List, Optional, Sequence, Tuple
import yaml

try:
    import httpx  # type: ignore
except ImportError:  # pragma: no cover
    httpx = None  # type: ignore

ROOM_TOKEN_RE = re.compile(r"\b(18(?:0[1-9]|1[0-4]))\b")
SAFE_NAME_RE = re.compile(r"[^A-Za-z0-9_\u4e00-\u9fff-]+")
ASCII_SLUG_RE = re.compile(r"[^a-z0-9_]+")
JSON_FENCE_RE = re.compile(r"```(?:json)?\s*(\{.*?\})\s*```", re.DOTALL)


def _slugify_poi(room_id: str, name: str, idx: int = 0) -> str:
    low = ASCII_SLUG_RE.sub("_", name.lower()).strip("_")
    if low and len(low) >= 3:
        return f"poi_{room_id}_{low[:24]}"
    digest = hashlib.sha1(f"{room_id}:{name}:{idx}".encode("utf-8")).hexdigest()[:8]
    return f"poi_{room_id}_{digest}"


def sanitize_source_filename(name: str) -> str:
    base = Path(str(name or "real_lab_material")).stem.strip()
    clean = SAFE_NAME_RE.sub("_", base).strip("_")[:48]
    if not clean:
        clean = f"material_{time.strftime('%Y%m%d_%H%M%S')}"
    return f"{clean}.md"


def parse_material_deterministic(
    raw_text: str,
    known_rooms: Optional[Sequence[str]] = None,
) -> Dict[str, Any]:
    """Deterministic fallback parser extracting room blocks, names, summaries, and bullet items."""
    text = str(raw_text or "").strip()
    known_set = {str(r).strip() for r in (known_rooms or ()) if str(r).strip()}
    room_pattern = (
        re.compile(r"\b(" + "|".join(re.escape(r) for r in sorted(known_set, key=len, reverse=True)) + r")\b")
        if known_set
        else ROOM_TOKEN_RE
    )

    rooms_map: Dict[str, Dict[str, Any]] = {}
    devices: List[Dict[str, Any]] = []
    general_lines: List[str] = []
    cur_room: Optional[str] = None

    for raw_line in text.splitlines():
        line = raw_line.strip()
        if not line:
            continue
        clean_hdr = re.sub(r"^#{1,6}\s*", "", line).strip()
        m_room = room_pattern.search(clean_hdr)
        is_room_header = bool(
            m_room
            and (
                line.startswith("#")
                or clean_hdr.startswith(m_room.group(1))
                or re.match(r"^(?:房间|展厅|实验室|室)\s*" + re.escape(m_room.group(1)), clean_hdr)
            )
        )
        if is_room_header and m_room is not None:
            rid = m_room.group(1)
            cur_room = rid
            rest = clean_hdr[m_room.end() :].lstrip(" :：-—–|·、，,")
            rest = re.sub(r"^(?:房间|室)\s*[:：\-—]?\s*", "", rest).strip()
            entry = rooms_map.setdefault(
                rid,
                {"room_id": rid, "name": "", "summary": "", "details": []},
            )
            if rest and not entry["name"]:
                # Split "名称：简介" or "名称 - 简介"
                parts = re.split(r"[：:]\s*|\s+[—–\-]\s+", rest, maxsplit=1)
                entry["name"] = parts[0].strip()[:40]
                if len(parts) > 1 and parts[1].strip():
                    entry["details"].append(parts[1].strip())
            continue

        if cur_room is None and m_room is not None:
            rid = m_room.group(1)
            cur_room = rid
            rooms_map.setdefault(rid, {"room_id": rid, "name": "", "summary": "", "details": []})

        if cur_room is not None:
            entry = rooms_map[cur_room]
            bullet_m = re.match(r"^(?:[-*•·]|\d+[.、)])\s*(.+)$", line)
            if bullet_m:
                item_txt = bullet_m.group(1).strip()
                item_parts = re.split(r"[：:]\s*|\s+[—–\-]\s+", item_txt, maxsplit=1)
                dev_name = item_parts[0].strip()[:36]
                dev_desc = item_parts[1].strip() if len(item_parts) > 1 else item_txt
                if dev_name and len(dev_name) >= 2:
                    devices.append(
                        {
                            "poi_id": _slugify_poi(cur_room, dev_name, len(devices)),
                            "room_id": cur_room,
                            "name": dev_name,
                            "brief": dev_desc[:80],
                            "standard": dev_desc,
                            "expert": dev_desc,
                        }
                    )
                continue
            entry["details"].append(clean_hdr)
        else:
            general_lines.append(clean_hdr)

    rooms_out: List[Dict[str, Any]] = []
    for rid in sorted(rooms_map.keys()):
        r = rooms_map[rid]
        joined = " ".join(r["details"]).strip()
        summary = joined[:120] if joined else ""
        rooms_out.append(
            {
                "room_id": rid,
                "name": r["name"] or f"{rid} 实验室",
                "summary": summary,
                "details": joined,
            }
        )

    return {
        "rooms": rooms_out,
        "devices": devices,
        "general_notes": "\n".join(general_lines).strip(),
        "parser_mode": "deterministic_fallback",
    }


def _normalize_bindings_payload(raw_obj: Dict[str, Any], known_rooms: Optional[Sequence[str]] = None) -> Dict[str, Any]:
    rooms_out: List[Dict[str, Any]] = []
    seen_rooms: set[str] = set()
    for item in raw_obj.get("rooms") or []:
        if not isinstance(item, dict):
            continue
        rid = str(item.get("room_id") or "").strip()
        if not rid or rid in seen_rooms:
            continue
        seen_rooms.add(rid)
        name = str(item.get("name") or "").strip() or f"{rid} 实验室"
        summary = str(item.get("summary") or "").strip()
        details = str(item.get("details") or summary).strip()
        rooms_out.append(
            {
                "room_id": rid,
                "name": name[:60],
                "summary": summary[:200],
                "details": details,
            }
        )

    devices_out: List[Dict[str, Any]] = []
    seen_pois: set[str] = set()
    for idx, item in enumerate(raw_obj.get("devices") or []):
        if not isinstance(item, dict):
            continue
        rid = str(item.get("room_id") or "").strip()
        name = str(item.get("name") or "").strip()
        if not rid or not name:
            continue
        pid = str(item.get("poi_id") or "").strip() or _slugify_poi(rid, name, idx)
        if pid in seen_pois:
            pid = f"{pid}_{idx}"
        seen_pois.add(pid)
        std = str(item.get("standard") or item.get("description") or item.get("brief") or "").strip()
        brief = str(item.get("brief") or std[:90]).strip()
        expert = str(item.get("expert") or std).strip()
        devices_out.append(
            {
                "poi_id": pid,
                "room_id": rid,
                "name": name[:60],
                "brief": brief,
                "standard": std or brief,
                "expert": expert or std or brief,
            }
        )

    return {
        "rooms": rooms_out,
        "devices": devices_out,
        "general_notes": str(raw_obj.get("general_notes") or "").strip(),
        "parser_mode": str(raw_obj.get("parser_mode") or "manual"),
    }


async def ai_parse_material(
    raw_text: str,
    *,
    known_rooms: Optional[Sequence[str]] = None,
    llm_endpoint: str = "",
    model_id: str = "local-model",
) -> Dict[str, Any]:
    """Use local 4090 LLM to extract factual room & device bindings strictly from user material."""
    text = str(raw_text or "").strip()
    if not text:
        raise ValueError("待解析资料内容不能为空")
    room_hint = ", ".join(sorted(str(r) for r in (known_rooms or ()) if str(r).strip())) or "1801-1814"

    if llm_endpoint and httpx is not None:
        sys_prompt = (
            "你是科研展厅资料结构化整理助手。请严格根据用户提供的真实资料原文，抽取房间绑定信息与设备/物品讲解资料，"
            "输出纯 JSON 对象（不要任何多余说明或 Markdown 以外的文字），严禁编造原文中不存在的参数、设备或房间用途。\n"
            f"已知场景房间号范围：{room_hint}。\n"
            "JSON 格式要求：\n"
            "{\n"
            '  "rooms": [{"room_id": "1801", "name": "房间真实名称", "summary": "1-2句简介", "details": "完整介绍"}],\n'
            '  "devices": [{"poi_id": "poi_1801_xxx", "room_id": "1801", "name": "设备/展品名", "brief": "简略版1-2句", "standard": "标准版", "expert": "专家原理版"}],\n'
            '  "general_notes": "未归属到具体房间的通用说明（如无可留空）"\n'
            "}"
        )
        payload = {
            "model": model_id,
            "messages": [
                {"role": "system", "content": sys_prompt},
                {"role": "user", "content": text[:16000]},
            ],
            "temperature": 0.1,
            "max_tokens": 2048,
            "stream": False,
        }
        try:
            async with httpx.AsyncClient(timeout=45.0) as client:
                r = await client.post(f"{llm_endpoint.rstrip('/')}/chat/completions", json=payload)
                if r.status_code == 200:
                    data = r.json()
                    content = str(((data.get("choices") or [{}])[0].get("message") or {}).get("content") or "").strip()
                    m_fence = JSON_FENCE_RE.search(content)
                    json_str = m_fence.group(1) if m_fence else content
                    start_i = json_str.find("{")
                    end_i = json_str.rfind("}")
                    if start_i != -1 and end_i > start_i:
                        parsed = json.loads(json_str[start_i : end_i + 1])
                        if isinstance(parsed, dict) and (parsed.get("rooms") or parsed.get("devices") or parsed.get("general_notes")):
                            parsed["parser_mode"] = "ai_llm"
                            return _normalize_bindings_payload(parsed, known_rooms)
        except Exception:
            pass

    return parse_material_deterministic(text, known_rooms=known_rooms)


def render_bound_markdown(bindings: Dict[str, Any], source_title: str = "真实实验室导览资料") -> str:
    """Render structured bindings into standardized [room:...][poi:...][level:...] Markdown."""
    lines: List[str] = [f"# {source_title}", ""]
    general = str(bindings.get("general_notes") or "").strip()
    if general:
        lines.extend(["## [level:standard] 展区总览说明", general, ""])
    for room in bindings.get("rooms") or []:
        rid = str(room.get("room_id") or "").strip()
        rname = str(room.get("name") or "").strip()
        details = str(room.get("details") or room.get("summary") or "").strip()
        if not rid or not (rname or details):
            continue
        lines.append(f"## [room:{rid}][level:standard] {rid} {rname}".strip())
        lines.append(details or f"{rid} 为{rname}。")
        lines.append("")
    for dev in bindings.get("devices") or []:
        rid = str(dev.get("room_id") or "").strip()
        pid = str(dev.get("poi_id") or "").strip()
        dname = str(dev.get("name") or "").strip()
        if not rid or not pid or not dname:
            continue
        for lvl in ("brief", "standard", "expert"):
            txt = str(dev.get(lvl) or "").strip()
            if txt:
                lines.append(f"## [room:{rid}][poi:{pid}][level:{lvl}] {rid} {dname}")
                lines.append(txt)
                lines.append("")
    return "\n".join(lines).strip() + "\n"


def _atomic_write_yaml(path: Path, data: Dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=".kb_scene_", suffix=".yaml", dir=str(path.parent))
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            yaml.safe_dump(data, f, allow_unicode=True, sort_keys=False, default_flow_style=False)
        os.replace(tmp_name, path)
    except Exception:
        if os.path.exists(tmp_name):
            os.unlink(tmp_name)
        raise


def _run_ingest(raw_dir: Path, parsed_dir: Path) -> Dict[str, Any]:
    import importlib.util

    ingest_script = raw_dir.parent / "ingest.py"
    if ingest_script.exists():
        spec = importlib.util.spec_from_file_location("_kb_ingest_mod", str(ingest_script))
        if spec and spec.loader:
            mod = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(mod)  # type: ignore[union-attr]
            return dict(mod.ingest_directory(raw_dir=raw_dir, out_dir=parsed_dir))
    # Minimal fallback ingest if script not alongside raw_dir (e.g., isolated temp dir tests)
    parsed_dir.mkdir(parents=True, exist_ok=True)
    chunks: List[Dict[str, Any]] = []
    for p in sorted(raw_dir.glob("*.md")):
        body = p.read_text(encoding="utf-8").strip()
        if body:
            chunks.append(
                {
                    "chunk_id": f"{p.stem}_s0_c0",
                    "source_file": p.name,
                    "title": p.stem,
                    "room_id": "",
                    "poi_id": "",
                    "audience_level": "standard",
                    "text": body,
                }
            )
    with (parsed_dir / "chunks.jsonl").open("w", encoding="utf-8") as f:
        for ch in chunks:
            f.write(json.dumps(ch, ensure_ascii=False) + "\n")
    meta = {"total_chunks": len(chunks), "files": {}}
    (parsed_dir / "index_meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
    return meta


def apply_kb_bindings(
    bindings: Dict[str, Any],
    *,
    scene_graph_path: Path,
    kb_raw_dir: Path,
    kb_parsed_dir: Path,
    source_name: str = "real_lab_material",
) -> Dict[str, Any]:
    """Persist verified room/device bindings into scene_graph.yaml & data/knowledge_base, then re-ingest."""
    norm = _normalize_bindings_payload(bindings)
    raw_scene = yaml.safe_load(scene_graph_path.read_text(encoding="utf-8")) or {}
    rooms = dict(raw_scene.get("rooms") or {})
    devices = dict(raw_scene.get("devices") or {})

    rooms_updated = 0
    for r in norm["rooms"]:
        rid = r["room_id"]
        existing = dict(rooms.get(rid) or {})
        rooms[rid] = {
            "name": r["name"],
            "zone": str(existing.get("zone") or "custom"),
            "corridor_waypoint": str(existing.get("corridor_waypoint") or ""),
            "door_waypoint": dict(existing.get("door_waypoint") or {"x": 0.0, "y": 0.0, "yaw": 0.0}),
            "entry_anchor": dict(existing.get("entry_anchor") or {"x": 0.0, "y": 0.0, "yaw": 0.0}),
            "door_check_required": bool(existing.get("door_check_required", True)),
            "summary": r["summary"],
            **({"polygon": existing["polygon"]} if isinstance(existing.get("polygon"), list) else {}),
        }
        rooms_updated += 1

    devices_updated = 0
    for d in norm["devices"]:
        pid = d["poi_id"]
        rid = d["room_id"]
        if rid not in rooms:
            rooms[rid] = {
                "name": f"{rid} 实验室",
                "zone": "custom",
                "corridor_waypoint": "",
                "door_waypoint": {"x": 0.0, "y": 0.0, "yaw": 0.0},
                "entry_anchor": {"x": 0.0, "y": 0.0, "yaw": 0.0},
                "door_check_required": True,
                "summary": "",
            }
        existing_d = dict(devices.get(pid) or {})
        devices[pid] = {
            **existing_d,
            "name": d["name"],
            "room_id": rid,
            "size_class": str(existing_d.get("size_class") or "medium"),
            "pose": dict(existing_d.get("pose") or {"x": 0.0, "y": 0.0, "yaw": 0.0}),
            "standoff_distance_m": float(existing_d.get("standoff_distance_m") or 1.1),
            "movable": bool(existing_d.get("movable", True)),
            "gesture_cue": str(existing_d.get("gesture_cue") or "present_right_open"),
            "expression_cue": str(existing_d.get("expression_cue") or "smile_welcome"),
            "offline_audio_id": str(existing_d.get("offline_audio_id") or f"offline_{pid}"),
            "script_ids": dict(existing_d.get("script_ids") or {}),
            "visual_align": dict(existing_d.get("visual_align") or {"enabled": False, "max_yaw_adjust_deg": 8.0, "max_xy_adjust_m": 0.2}),
        }
        devices_updated += 1

    raw_scene["rooms"] = rooms
    raw_scene["devices"] = devices
    _atomic_write_yaml(scene_graph_path, raw_scene)

    kb_raw_dir.mkdir(parents=True, exist_ok=True)
    out_filename = sanitize_source_filename(source_name)
    md_text = render_bound_markdown(norm, source_title=Path(out_filename).stem)
    (kb_raw_dir / out_filename).write_text(md_text, encoding="utf-8")
    ingest_meta = _run_ingest(kb_raw_dir, kb_parsed_dir)

    return {
        "success": True,
        "rooms_updated": rooms_updated,
        "devices_updated": devices_updated,
        "raw_file": out_filename,
        "total_chunks": int(ingest_meta.get("total_chunks") or 0),
        "message": f"已绑定更新 {rooms_updated} 个房间、{devices_updated} 项展品，并生成 {int(ingest_meta.get('total_chunks') or 0)} 条知识切片（{out_filename}）",
    }


def list_kb_sources(kb_raw_dir: Path, kb_parsed_dir: Path) -> Dict[str, Any]:
    files: List[Dict[str, Any]] = []
    if kb_raw_dir.exists():
        for p in sorted(kb_raw_dir.iterdir()):
            if p.is_file() and p.suffix.lower() in {".md", ".txt", ".json", ".docx", ".pdf", ".pptx"}:
                st = p.stat()
                files.append(
                    {
                        "name": p.name,
                        "size_bytes": st.st_size,
                        "modified_at": time.strftime("%Y-%m-%d %H:%M:%S", time.localtime(st.st_mtime)),
                    }
                )
    total_chunks = 0
    meta_file = kb_parsed_dir / "index_meta.json"
    if meta_file.exists():
        try:
            total_chunks = int((json.loads(meta_file.read_text(encoding="utf-8")) or {}).get("total_chunks") or 0)
        except Exception:
            pass
    return {"files": files, "total_chunks": total_chunks}


def delete_kb_source(filename: str, *, kb_raw_dir: Path, kb_parsed_dir: Path) -> Dict[str, Any]:
    clean = Path(str(filename or "").strip()).name
    if not clean or clean != str(filename or "").strip() or clean.startswith("."):
        raise ValueError("Invalid KB filename")
    target = kb_raw_dir / clean
    if not target.exists() or not target.is_file():
        raise FileNotFoundError(f"资料文件不存在: {clean}")
    target.unlink()
    ingest_meta = _run_ingest(kb_raw_dir, kb_parsed_dir)
    return {
        "success": True,
        "deleted": clean,
        "total_chunks": int(ingest_meta.get("total_chunks") or 0),
        "message": f"已删除资料文件 {clean} 并重建索引（当前 {int(ingest_meta.get('total_chunks') or 0)} 条切片）",
    }
