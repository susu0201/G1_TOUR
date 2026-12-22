"""Scene graph CRUD, hierarchical route composer, KB ingest/binding, and POI calibration mixin."""

from __future__ import annotations

import json
import math
import os
import re
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from agibot_x2_hal.base_hal import Pose2D
from tour_guide_fsm.scene_graph import (
    DEFAULT_SCENE_GRAPH_PATH,
    validate_device_calibration,
    validate_device_footprint_polygon,
)

from .http_client import http_post_json as _default_http_post_json
from .request_helpers import parse_float_field


def _http_post_json(url: str, payload: Dict[str, Any], timeout_s: float = 2.0):
    mod = sys.modules.get("web_console.state_bridge")
    fn = getattr(mod, "_http_post_json", None) if mod is not None else None
    return (fn or _default_http_post_json)(url, payload=payload, timeout_s=timeout_s)


def _resolve_root() -> Path:
    mod = sys.modules.get("web_console.state_bridge")
    fn = getattr(mod, "_resolve_root", None) if mod is not None else None
    if fn is not None:
        return fn()
    here = Path(__file__).resolve()
    for parent in here.parents:
        if (parent / "config" / "floor_scene_graph.yaml").exists():
            return parent
    return Path.cwd()


def _compute_scene_rev(scene_path: Path) -> str:
    try:
        if scene_path.is_file():
            import hashlib

            return hashlib.sha256(scene_path.read_bytes()).hexdigest()[:12]
    except OSError:
        pass
    return ""


class SceneKbBridgeMixin:
    """Scene management, hierarchical route authoring/preview, knowledge base, and POI capture."""

    def _load_raw_scene_yaml(self) -> Dict[str, Any]:
        return self.scene_manager.load_raw_scene(self.scene_manager.get_active_scene_id())

    def _sync_scene_to_brain(self, *, include_kb: bool = False) -> bool:
        """Push active scene.yaml (and optional KB chunks) from Orin/console to workstation Brain."""
        url = str(getattr(self, "brain_server_url", "") or "").strip().rstrip("/")
        if not url:
            return False
        try:
            sid = self.scene_manager.get_active_scene_id()
            spath = self.scene_manager.get_active_scene_path()
            if not spath.is_file():
                return False
            # Prevent temp-workspace unit tests from accidentally overwriting production config on a live :8100 Brain.
            is_mocked_post = getattr(_http_post_json, "__name__", "") != "_http_post_json"
            if not is_mocked_post and not getattr(self, "_force_brain_sync", False):
                cfg_root = (_resolve_root() / "config").resolve()
                try:
                    spath.resolve().relative_to(cfg_root)
                except ValueError:
                    return False
                if os.environ.get("AGIBOT_TEST_DISABLE_BRAIN_SYNC") == "1":
                    return False
            yaml_text = spath.read_text(encoding="utf-8")
            rev = _compute_scene_rev(spath)
            self._scene_rev = rev
            payload: Dict[str, Any] = {
                "scene_id": sid,
                "active_scene_id": sid,
                "scene_rev": rev,
                "scene_yaml_text": yaml_text,
            }
            if include_kb:
                _, parsed_dir = self._kb_dirs()
                ch_path = parsed_dir / "chunks.jsonl"
                if ch_path.is_file():
                    payload["kb_chunks_jsonl"] = ch_path.read_text(encoding="utf-8", errors="ignore")
            sg3d_path = spath.parent / "scene_graph_3d.json"
            if sg3d_path.is_file():
                payload["scene_graph_3d_json"] = sg3d_path.read_text(encoding="utf-8", errors="ignore")
            pidx_path = spath.parent / "poi_visual_index.json"
            if pidx_path.is_file():
                payload["poi_visual_index_json"] = pidx_path.read_text(encoding="utf-8", errors="ignore")
            _http_post_json(f"{url}/v1/scene/sync", payload=payload, timeout_s=2.5)
            return True
        except Exception:
            return False

    def _reload_active_scene_in_runtime(self) -> None:
        sid = self.scene_manager.get_active_scene_id()
        self.scene_graph_path = self.scene_manager.get_active_scene_path()
        self.scene_graph = self.scene_manager.load_scene_graph(sid)
        self.fsm.scene_graph = self.scene_graph
        _, parsed_dir = self._kb_dirs()
        self.fsm._kb_chunks_path = parsed_dir / "chunks.jsonl"
        self._sync_scene_to_brain(include_kb=True)
        try:
            _http_post_json(f"{self.brain_server_url}/v1/rag/reload", payload={}, timeout_s=2.0)
        except Exception:
            pass

    def _atomic_write_scene_yaml(self, raw: Dict[str, Any]) -> None:
        sid = self.scene_manager.get_active_scene_id()
        self.scene_graph = self.scene_manager.save_raw_scene(sid, raw)
        self.scene_graph_path = self.scene_manager.get_active_scene_path()
        self.fsm.scene_graph = self.scene_graph
        self._sync_scene_to_brain(include_kb=False)

    def _search_kb_room_for_object(self, query: str) -> Optional[Dict[str, Any]]:
        """L2 offline semantic fallback: resolve uncalibrated device / object / room query via SceneGraph + KB markdown."""
        q = str(query or "").strip()
        if not q:
            return None
        q_low = q.lower()
        tokens = [t for t in re.split(r"[\s,，。、；;:/\-()（）]+", q_low) if len(t) >= 2]
        if not tokens and len(q_low) >= 1:
            tokens = [q_low]

        sg = getattr(self, "scene_graph", None)
        if sg is None or not getattr(sg, "rooms", None):
            return None

        def _room_anchor_payload(room: Any, matched_label: str) -> Optional[Dict[str, Any]]:
            anchor = getattr(room, "entry_anchor", None)
            if anchor is None:
                return None
            ax, ay, ayaw = (
                float(getattr(anchor, "x", 0.0)),
                float(getattr(anchor, "y", 0.0)),
                float(getattr(anchor, "yaw", 0.0)),
            )
            if abs(ax) < 1e-4 and abs(ay) < 1e-4 and len(sg.rooms) > 1:
                return None
            return {
                "room_id": str(getattr(room, "room_id", "")),
                "room_name": str(getattr(room, "name", "") or getattr(room, "room_id", "")),
                "x": ax,
                "y": ay,
                "yaw": ayaw,
                "matched_label": matched_label,
            }

        if getattr(sg, "devices", None):
            for dev in sg.devices.values():
                d_name = str(getattr(dev, "name", "") or "").strip()
                d_id = str(getattr(dev, "poi_id", "") or "").strip()
                d_aliases = " ".join(str(x) for x in (getattr(dev, "aliases", ()) or ()))
                hay = f"{d_name} {d_id} {d_aliases}".lower()
                if (d_name and (d_name.lower() in q_low or q_low in d_name.lower())) or any(t in hay for t in tokens):
                    room = sg.rooms.get(str(getattr(dev, "room_id", "") or ""))
                    if room is not None:
                        hit = _room_anchor_payload(room, d_name or q)
                        if hit is not None:
                            return hit

        for room in sg.rooms.values():
            rid = str(getattr(room, "room_id", "") or "")
            rname = str(getattr(room, "name", "") or "")
            rsum = str(getattr(room, "summary", "") or "")
            hay = f"{rid} {rname} {rsum}".lower()
            if (rid and rid.lower() in q_low) or (rname and rname.lower() in q_low) or any(t in hay for t in tokens):
                hit = _room_anchor_payload(room, rname or rid)
                if hit is not None:
                    return hit

        candidate_dirs: List[Path] = []
        try:
            raw_dir, _ = self._kb_dirs()
            candidate_dirs.append(Path(raw_dir))
        except Exception:
            pass
        candidate_dirs.append(_resolve_root() / "data" / "knowledge_base")
        seen_dirs: set[Path] = set()
        for kb_dir in candidate_dirs:
            if kb_dir in seen_dirs or not kb_dir.is_dir():
                continue
            seen_dirs.add(kb_dir)
            for md_file in sorted(kb_dir.glob("*.md")):
                try:
                    content = md_file.read_text(encoding="utf-8", errors="ignore")
                except Exception:
                    continue
                low_txt = content.lower()
                if not (q_low in low_txt or any(t in low_txt for t in tokens)):
                    continue
                matched_room = None
                for m_rid in re.findall(r"\b(18\d{2})\b", f"{md_file.stem} {content}"):
                    if m_rid in sg.rooms:
                        matched_room = sg.rooms[m_rid]
                        break
                if matched_room is None:
                    for room in sg.rooms.values():
                        rname = str(getattr(room, "name", "") or "").strip()
                        if rname and rname.lower() in low_txt:
                            matched_room = room
                            break
                if matched_room is not None:
                    hit = _room_anchor_payload(matched_room, f"{matched_room.name}·{q}")
                    if hit is not None:
                        return hit
        return None

    @staticmethod
    def _resolve_scene_pose_target(raw: Dict[str, Any], target_id: str) -> tuple[str, Dict[str, Any]]:
        devices = raw.get("devices") or {}
        if target_id in devices and isinstance(devices[target_id], dict):
            dev = devices[target_id]
            pose = dev.setdefault("pose", {"x": 0.0, "y": 0.0, "yaw": 0.0})
            return str(dev.get("name") or target_id), pose
        if target_id in ("standby_point", "welcome_point") and isinstance(raw.get(target_id), dict):
            pt = raw[target_id]
            pt.setdefault("x", 0.0)
            pt.setdefault("y", 0.0)
            pt.setdefault("yaw", 0.0)
            return str(pt.get("name") or target_id), pt
        corridors = raw.get("corridor_waypoints") or {}
        if target_id in corridors and isinstance(corridors[target_id], dict):
            pt = corridors[target_id]
            pt.setdefault("x", 0.0)
            pt.setdefault("y", 0.0)
            pt.setdefault("yaw", 0.0)
            return f"走廊路标 {target_id}", pt
        if ":" in target_id:
            room_id, kind = target_id.split(":", 1)
            rooms = raw.get("rooms") or {}
            if room_id in rooms and kind in ("door", "entry") and isinstance(rooms[room_id], dict):
                room = rooms[room_id]
                field = "door_waypoint" if kind == "door" else "entry_anchor"
                pt = room.setdefault(field, {"x": 0.0, "y": 0.0, "yaw": 0.0})
                label = "门口等待点" if kind == "door" else "进门讲解锚点"
                return f"{room_id} {room.get('name', '')} ({label})", pt
        raise KeyError(target_id)

    def calibrate_poi(self, poi_id: str, dx: float, dy: float) -> Dict[str, Any]:
        if poi_id not in self.scene_graph.devices:
            raise KeyError(f"Unknown device POI: {poi_id}")
        if abs(dx) > 5.0 or abs(dy) > 5.0:
            raise ValueError("POI offset must stay within +/-5.0m safety envelope")

        raw = self._load_raw_scene_yaml()
        if poi_id not in (raw.get("devices") or {}):
            raise KeyError(f"POI '{poi_id}' missing in YAML: {self.scene_graph_path}")

        pose = raw["devices"][poi_id].setdefault("pose", {"x": 0.0, "y": 0.0, "yaw": 0.0})
        new_x = round(float(pose.get("x", 0.0)) + float(dx), 4)
        new_y = round(float(pose.get("y", 0.0)) + float(dy), 4)
        pose["x"] = new_x
        pose["y"] = new_y
        self._atomic_write_scene_yaml(raw)
        return {
            "success": True,
            "poi_id": poi_id,
            "pose": {"x": new_x, "y": new_y},
            "message": f"已保存 {poi_id} 偏移 (Δx={dx:+.2f}m, Δy={dy:+.2f}m)",
        }


    # --- Custom Routes CRUD (replaces hardcoded standard/vip/tech presets) ---

    def list_custom_routes(self) -> Dict[str, Any]:
        routes = list(getattr(self.scene_graph, "custom_routes", []) or [])
        return {
            "scene_id": getattr(self.scene_graph, "scene_id", self.scene_manager.get_active_scene_id()),
            "custom_routes": routes,
        }

    def save_custom_route(
        self,
        *,
        route_id: str = "",
        name: str,
        room_ids: Optional[List[str]] = None,
        stops: Optional[List[Dict[str, Any]]] = None,
        return_to_standby: bool = True,
        description: str = "",
    ) -> Dict[str, Any]:
        clean_name = str(name or "").strip()
        if not clean_name:
            raise ValueError("路线名称不能为空")

        norm_stops: List[Dict[str, Any]] = []
        if isinstance(stops, list) and len(stops) > 0:
            for st in stops:
                if not isinstance(st, dict):
                    continue
                s_rid = str(st.get("room_id") or "").strip()
                if not s_rid:
                    continue
                if s_rid not in self.scene_graph.rooms:
                    raise ValueError(f"包含未知房间 ID: {s_rid}")
                raw_pids = st.get("poi_ids")
                if not raw_pids and st.get("poi_id"):
                    raw_pids = [st.get("poi_id")]
                clean_pids = [str(pid).strip() for pid in (raw_pids or []) if str(pid).strip()]
                unknown_pids = [pid for pid in clean_pids if pid not in self.scene_graph.devices]
                if unknown_pids:
                    raise ValueError(f"包含未知设备 POI: {', '.join(unknown_pids)}")
                default_intro = (str(st.get("kind") or "").strip().lower() == "room") if st.get("kind") else (not clean_pids)
                norm_stops.append(
                    {
                        "room_id": s_rid,
                        "poi_ids": clean_pids,
                        "include_room_intro": bool(st.get("include_room_intro", default_intro)),
                    }
                )
            if not norm_stops:
                raise ValueError("请至少添加一个有效站点")
            clean_rooms: List[str] = []
            for st in norm_stops:
                if not clean_rooms or clean_rooms[-1] != st["room_id"]:
                    clean_rooms.append(st["room_id"])
        else:
            clean_rooms = [str(r).strip() for r in (room_ids or []) if str(r).strip()]
            if not clean_rooms:
                raise ValueError("请至少选择一个房间/区域")
            unknown = [r for r in clean_rooms if r not in self.scene_graph.rooms]
            if unknown:
                raise ValueError(f"包含未知房间 ID: {', '.join(unknown)}")
            norm_stops = [
                {"room_id": r, "poi_ids": [], "include_room_intro": True}
                for r in clean_rooms
            ]

        raw = self._load_raw_scene_yaml()
        existing = list(raw.get("custom_routes") or [])
        rid = str(route_id or "").strip()
        if not rid:
            rid = f"route_{int(time.time() * 1000)}"
        entry = {
            "route_id": rid,
            "name": clean_name,
            "description": str(description or "").strip(),
            "room_ids": clean_rooms,
            "stops": norm_stops,
            "return_to_standby": bool(return_to_standby),
        }
        replaced = False
        for idx, item in enumerate(existing):
            if isinstance(item, dict) and str(item.get("route_id", "")) == rid:
                existing[idx] = entry
                replaced = True
                break
        if not replaced:
            existing.append(entry)
        raw["custom_routes"] = existing
        raw.setdefault("routes", {})
        if isinstance(raw["routes"], dict):
            raw["routes"][rid] = list(clean_rooms)
        self._atomic_write_scene_yaml(raw)
        return {
            "success": True,
            "route": entry,
            "custom_routes": list(getattr(self.scene_graph, "custom_routes", []) or []),
            "message": f"已保存路线「{clean_name}」（{len(self.scene_graph.expand_route_stops(rid))} 讲解站）",
        }

    def preview_route_path(
        self,
        *,
        route_id: str = "",
        stops: Optional[List[Dict[str, Any]]] = None,
        room_ids: Optional[List[str]] = None,
        return_to_standby: Optional[bool] = None,
    ) -> Dict[str, Any]:
        """Compute chained A* global polyline across all route stops (and optional return to standby)."""
        atomic_stops: List[Dict[str, Any]] = []
        ret_standby = True if return_to_standby is None else bool(return_to_standby)
        if route_id:
            cr = self.scene_graph.find_custom_route(route_id)
            if cr is None and route_id not in self.scene_graph.routes:
                raise KeyError(f"Unknown route '{route_id}'")
            atomic_stops = self.scene_graph.expand_route_stops(route_id)
            if return_to_standby is None:
                ret_standby = self.scene_graph.route_returns_to_standby(route_id)
        elif isinstance(stops, list) and len(stops) > 0:
            atomic_stops = self.scene_graph.expand_stops_list(stops)
        elif isinstance(room_ids, list) and len(room_ids) > 0:
            synth = [{"room_id": str(r).strip(), "poi_ids": [], "include_room_intro": True} for r in room_ids if str(r).strip()]
            atomic_stops = self.scene_graph.expand_stops_list(synth)

        sp = getattr(self.scene_graph, "standby_point", None)
        mon_pose = self.slam_monitor.get_robot_pose()
        start_xy = (
            (float(sp.x), float(sp.y))
            if sp is not None and (abs(float(sp.x)) > 1e-4 or abs(float(sp.y)) > 1e-4 or len(atomic_stops) > 0)
            else (float(mon_pose[0]), float(mon_pose[1]))
        )

        # Ensure nav_grid reflects active grid before chaining A* legs
        self.slam_monitor._sync_nav_grid()
        nav_grid = getattr(self.slam_monitor, "nav_grid", None)
        from .nav_planner import plan_path_world  # local import avoids import cycles

        waypoints_xy: List[Tuple[float, float]] = [(float(s["x"]), float(s["y"])) for s in atomic_stops]
        if ret_standby and sp is not None and waypoints_xy:
            waypoints_xy.append((float(sp.x), float(sp.y)))

        polyline: List[List[float]] = []
        if waypoints_xy:
            cur_xy = start_xy
            polyline.append([round(cur_xy[0], 3), round(cur_xy[1], 3)])
            for nxt_xy in waypoints_xy:
                leg_pts: List[Tuple[float, float]] = []
                if nav_grid is not None and nav_grid.has_data():
                    try:
                        res = plan_path_world(nav_grid, cur_xy, nxt_xy)
                        if res.success and len(res.path_world) >= 2:
                            leg_pts = [(float(p[0]), float(p[1])) for p in res.path_world]
                    except Exception:
                        leg_pts = []
                if not leg_pts:
                    leg_pts = [cur_xy, nxt_xy]
                for pt in leg_pts:
                    last = polyline[-1]
                    if math.hypot(pt[0] - last[0], pt[1] - last[1]) >= 0.03:
                        polyline.append([round(pt[0], 3), round(pt[1], 3)])
                if math.hypot(nxt_xy[0] - polyline[-1][0], nxt_xy[1] - polyline[-1][1]) >= 0.02:
                    polyline.append([round(nxt_xy[0], 3), round(nxt_xy[1], 3)])
                cur_xy = nxt_xy

        total_dist = 0.0
        for i in range(1, len(polyline)):
            total_dist += math.hypot(polyline[i][0] - polyline[i - 1][0], polyline[i][1] - polyline[i - 1][1])

        return {
            "success": True,
            "route_id": route_id,
            "stops": atomic_stops,
            "polyline": polyline,
            "total_distance_m": round(total_dist, 2),
            "return_to_standby": ret_standby,
        }

    def delete_custom_route(self, route_id: str) -> Dict[str, Any]:
        rid = str(route_id or "").strip()
        if not rid:
            raise ValueError("route_id 不能为空")
        raw = self._load_raw_scene_yaml()
        existing = list(raw.get("custom_routes") or [])
        filtered = [item for item in existing if not (isinstance(item, dict) and str(item.get("route_id", "")) == rid)]
        if len(filtered) == len(existing):
            raise KeyError(f"未找到路线 '{rid}'")
        raw["custom_routes"] = filtered
        if isinstance(raw.get("routes"), dict):
            raw["routes"].pop(rid, None)
        self._atomic_write_scene_yaml(raw)
        return {
            "success": True,
            "deleted": rid,
            "custom_routes": list(getattr(self.scene_graph, "custom_routes", []) or []),
            "message": f"已删除路线 {rid}",
        }


    def _kb_dirs(self) -> tuple[Path, Path]:
        root = getattr(self.scene_manager, "root", None) or _resolve_root()
        kb_root = Path(root) / "data" / "knowledge_base"
        sid = self.scene_manager.get_active_scene_id()
        if sid and sid != "floor_18f":
            scene_kb = kb_root / "scenes" / sid
            return scene_kb / "raw", scene_kb / "parsed"
        return kb_root / "raw", kb_root / "parsed"

    def extract_kb_file(self, filename: str, raw_bytes: bytes) -> Dict[str, Any]:
        import tempfile as _tf

        fname = Path(str(filename or "material.txt").strip()).name or "material.txt"
        suffix = Path(fname).suffix.lower() or ".txt"
        if suffix not in {".md", ".txt", ".json", ".yaml", ".yml", ".pdf", ".docx", ".pptx"}:
            raise ValueError(f"不支持的文件格式: {suffix}（支持 md/txt/json/yaml/pdf/docx/pptx）")
        if not raw_bytes:
            raise ValueError("上传文件为空")
        import importlib.util as _ilu

        ingest_py = _resolve_root() / "data" / "knowledge_base" / "ingest.py"
        spec = _ilu.spec_from_file_location("_kb_ingest_extract", str(ingest_py))
        if spec is None or spec.loader is None:
            raise RuntimeError("ingest.py unavailable")
        mod = _ilu.module_from_spec(spec)
        spec.loader.exec_module(mod)  # type: ignore[union-attr]
        with _tf.TemporaryDirectory(prefix="kb_extract_") as td:
            tmp_path = Path(td) / f"upload{suffix}"
            tmp_path.write_bytes(raw_bytes)
            text = str(mod.extract_text_from_file(tmp_path) or "").strip()
        if not text:
            raise ValueError(f"未从「{fname}」提取到有效文字内容")
        return {
            "success": True,
            "filename": fname,
            "source_name": Path(fname).stem,
            "text": text,
            "char_count": len(text),
        }

    def list_kb_sources(self) -> Dict[str, Any]:
        from tour_guide_fsm.kb_binder import list_kb_sources as _list_kb

        raw_dir, parsed_dir = self._kb_dirs()
        return _list_kb(raw_dir, parsed_dir)

    def delete_kb_source(self, filename: str) -> Dict[str, Any]:
        from tour_guide_fsm.kb_binder import delete_kb_source as _del_kb

        raw_dir, parsed_dir = self._kb_dirs()
        res = _del_kb(filename, kb_raw_dir=raw_dir, kb_parsed_dir=parsed_dir)
        try:
            self.reload_rag()
        except Exception:
            pass
        return {**res, **self.list_kb_sources()}

    def ai_parse_kb_material(self, raw_text: str) -> Dict[str, Any]:
        from tour_guide_fsm.kb_binder import parse_material_deterministic

        text = str(raw_text or "").strip()
        if not text:
            raise ValueError("请粘贴或上传真实的实验室资料文本")
        known_rooms = sorted(self.scene_graph.rooms.keys())
        try:
            resp = _http_post_json(
                f"{self.brain_server_url}/v1/kb/ai_parse",
                payload={"raw_text": text, "known_rooms": known_rooms},
                timeout_s=45.0,
            )
            if isinstance(resp, dict) and ("rooms" in resp or "devices" in resp):
                return resp
        except Exception:
            pass
        return parse_material_deterministic(text, known_rooms=known_rooms)

    def apply_kb_binding(
        self,
        bindings: Dict[str, Any],
        *,
        source_name: str = "real_lab_material",
    ) -> Dict[str, Any]:
        from tour_guide_fsm.kb_binder import apply_kb_bindings as _apply_kb

        raw_dir, parsed_dir = self._kb_dirs()
        res = _apply_kb(
            bindings,
            scene_graph_path=self.scene_graph_path,
            kb_raw_dir=raw_dir,
            kb_parsed_dir=parsed_dir,
            source_name=source_name,
        )
        # Keep legacy floor_scene_graph.yaml mirror synced if editing active default scene
        if self.scene_graph_path != DEFAULT_SCENE_GRAPH_PATH and self.scene_manager.get_active_scene_id() == "floor_18f":
            try:
                DEFAULT_SCENE_GRAPH_PATH.write_text(self.scene_graph_path.read_text(encoding="utf-8"), encoding="utf-8")
            except OSError:
                pass
        self._reload_active_scene_in_runtime()
        try:
            self.reload_rag()
        except Exception:
            pass
        return {**res, **self.list_kb_sources()}

    # --- Multi-Scene CRUD & Room/POI/Standby Annotations ---

    def list_scenes(self) -> Dict[str, Any]:
        return self.scene_manager.list_scenes()

    def create_scene(
        self,
        *,
        scene_id: str,
        floor_name: str = "",
        description: str = "",
        map_source: str = "slam_grid",
        clone_from: str = "",
        activate: bool = True,
    ) -> Dict[str, Any]:
        res = self.scene_manager.create_scene(
            scene_id=scene_id,
            floor_name=floor_name,
            description=description,
            map_source=map_source,
            clone_from=clone_from,
            activate=activate,
        )
        if activate:
            self._reload_active_scene_in_runtime()
        return {**res, "scenes": self.scene_manager.list_scenes()}

    def activate_scene(self, scene_id: str) -> Dict[str, Any]:
        res = self.scene_manager.activate_scene(scene_id)
        self._reload_active_scene_in_runtime()
        return {**res, "scenes": self.scene_manager.list_scenes(), "status": self.get_status()}

    def delete_scene(self, scene_id: str) -> Dict[str, Any]:
        res = self.scene_manager.delete_scene(scene_id)
        return {**res, "scenes": self.scene_manager.list_scenes()}

    def export_scene_bundle(self, scene_id: Optional[str] = None) -> tuple[str, bytes]:
        return self.scene_manager.export_scene_bundle(scene_id=scene_id)

    def import_scene_bundle(
        self,
        bundle_bytes: bytes,
        *,
        new_scene_id: str = "",
        activate: bool = False,
    ) -> Dict[str, Any]:
        res = self.scene_manager.import_scene_bundle(
            bundle_bytes,
            new_scene_id=new_scene_id,
            activate=activate,
        )
        if activate:
            self._reload_active_scene_in_runtime()
        return {**res, "scenes": self.scene_manager.list_scenes()}

    def upsert_scene_room(self, payload: Dict[str, Any]) -> Dict[str, Any]:
        rid = str(payload.get("room_id") or "").strip()
        name = str(payload.get("name") or "").strip()
        if not rid or not name:
            raise ValueError("room_id 和房间名称不能为空")
        raw = self._load_raw_scene_yaml()
        rooms = dict(raw.get("rooms") or {})
        existing = dict(rooms.get(rid) or {})
        raw_poly = payload.get("polygon")
        polygon: List[List[float]] = []
        if isinstance(raw_poly, list):
            for pt in raw_poly:
                if isinstance(pt, (list, tuple)) and len(pt) >= 2:
                    polygon.append([round(float(pt[0]), 4), round(float(pt[1]), 4)])
        elif isinstance(existing.get("polygon"), list):
            polygon = list(existing["polygon"])

        def _norm_pose(val: Any, fallback: Dict[str, Any]) -> Dict[str, float]:
            if isinstance(val, dict) and "x" in val and "y" in val:
                return {
                    "x": round(float(val["x"]), 4),
                    "y": round(float(val["y"]), 4),
                    "yaw": round(float(val.get("yaw", 0.0)), 4),
                }
            return {
                "x": round(float(fallback.get("x", 0.0)), 4),
                "y": round(float(fallback.get("y", 0.0)), 4),
                "yaw": round(float(fallback.get("yaw", 0.0)), 4),
            }

        centroid = {"x": 0.0, "y": 0.0, "yaw": 0.0}
        if polygon:
            centroid["x"] = sum(p[0] for p in polygon) / len(polygon)
            centroid["y"] = sum(p[1] for p in polygon) / len(polygon)

        door_wp = _norm_pose(payload.get("door_waypoint"), existing.get("door_waypoint") or centroid)
        entry_anc = _norm_pose(payload.get("entry_anchor"), existing.get("entry_anchor") or door_wp)

        rooms[rid] = {
            "name": name,
            "zone": str(payload.get("zone") or existing.get("zone") or "custom"),
            "corridor_waypoint": str(payload.get("corridor_waypoint") or existing.get("corridor_waypoint") or ""),
            "door_waypoint": door_wp,
            "entry_anchor": entry_anc,
            "door_check_required": bool(
                payload.get("door_check_required")
                if "door_check_required" in payload
                else existing.get("door_check_required", False)
            ),
            "summary": str(payload.get("summary") if "summary" in payload else existing.get("summary", "")),
            "polygon": polygon,
        }
        raw["rooms"] = rooms
        self._atomic_write_scene_yaml(raw)
        return {"success": True, "room_id": rid, "message": f"已保存房间标注 {rid} ({name})"}

    def delete_scene_room(self, room_id: str) -> Dict[str, Any]:
        rid = str(room_id or "").strip()
        raw = self._load_raw_scene_yaml()
        rooms = dict(raw.get("rooms") or {})
        if rid not in rooms:
            raise KeyError(f"Unknown room_id: {rid}")
        rooms.pop(rid, None)
        raw["rooms"] = rooms
        devices = dict(raw.get("devices") or {})
        for pid in [k for k, v in devices.items() if str((v or {}).get("room_id", "")) == rid]:
            devices.pop(pid, None)
        raw["devices"] = devices
        raw["custom_routes"] = [
            {
                **cr,
                "room_ids": [r for r in (cr.get("room_ids") or []) if r != rid],
                **(
                    {"stops": [st for st in (cr.get("stops") or []) if isinstance(st, dict) and st.get("room_id") != rid]}
                    if isinstance(cr.get("stops"), list)
                    else {}
                ),
            }
            for cr in (raw.get("custom_routes") or [])
            if isinstance(cr, dict)
        ]
        if isinstance(raw.get("routes"), dict):
            raw["routes"] = {
                k: [r for r in (v or []) if r != rid]
                for k, v in raw["routes"].items()
            }
        self._atomic_write_scene_yaml(raw)
        return {"success": True, "deleted": rid, "message": f"已删除房间 {rid}"}

    def upsert_scene_poi(self, payload: Dict[str, Any]) -> Dict[str, Any]:
        pid = str(payload.get("poi_id") or "").strip()
        name = str(payload.get("name") or "").strip()
        room_id = str(payload.get("room_id") or "").strip()
        if not pid or not name or not room_id:
            raise ValueError("poi_id、物品名称和所属 room_id 不能为空")
        raw = self._load_raw_scene_yaml()
        rooms = raw.get("rooms") or {}
        if room_id not in rooms:
            raise KeyError(f"所属房间 '{room_id}' 不存在")
        devices = dict(raw.get("devices") or {})
        existing = dict(devices.get(pid) or {})
        pose_in = payload.get("pose") if isinstance(payload.get("pose"), dict) else payload
        pose_x = float(pose_in.get("x", existing.get("pose", {}).get("x", 0.0)))
        pose_y = float(pose_in.get("y", existing.get("pose", {}).get("y", 0.0)))
        pose_yaw = float(pose_in.get("yaw", existing.get("pose", {}).get("yaw", 0.0)))
        pose = Pose2D(round(pose_x, 4), round(pose_y, 4), round(pose_yaw, 4))
        calibration = {
            **existing,
            **{k: payload[k] for k in ("footprint_bounds", "footprint_polygon", "arrival_tolerance_m") if k in payload},
        }
        if "footprint_bounds" in payload and "footprint_polygon" not in payload:
            calibration["footprint_polygon"] = []
        if "footprint_polygon" in payload and "footprint_bounds" not in payload:
            calibration.pop("footprint_bounds", None)
        if "footprint_bounds" in calibration or calibration.get("footprint_polygon") or "arrival_tolerance_m" in payload:
            poly = validate_device_footprint_polygon(calibration)
            bounds, tol = validate_device_calibration(calibration, pose)
            existing.update(footprint_bounds=bounds, footprint_polygon=poly, arrival_tolerance_m=tol)
            monitor = self.slam_monitor
            with monitor._lock:
                meta = monitor._grid_meta or {}
                if monitor._ros_attached and (not monitor._saved_grid_active or not meta.get('map_version')):
                    raise ValueError('请先加载带版本的工作地图，再确认讲解站位')
                existing.update(map_name=monitor._active_map_name, map_version=str(meta.get('map_version') or ''))
        aliases = payload.get('aliases', existing.get('aliases', []))
        if not isinstance(aliases, list) or len(aliases) > 20 or not all(isinstance(a, str) and 0 < len(a.strip()) <= 64 for a in aliases):
            raise ValueError('设备别名应为最多 20 个非空短语')
        visual_desc = str(payload.get("visual_desc", existing.get("visual_desc", "")) or "").strip()[:300]
        ref_imgs = [
            str(x).strip()
            for x in (payload.get("reference_images", existing.get("reference_images", [])) or [])
            if str(x).strip()
        ][:5]
        movable = payload.get('movable', existing.get('movable', False))
        if not isinstance(movable, bool):
            raise ValueError('movable 必须是布尔值')
        devices[pid] = {
            **existing,
            "name": name,
            "room_id": room_id,
            "size_class": str(payload.get("size_class") or existing.get("size_class") or "medium"),
            "pose": {"x": pose.x, "y": pose.y, "yaw": pose.yaw},
            "standoff_distance_m": float(payload.get("standoff_distance_m") or existing.get("standoff_distance_m") or 1.1),
            "movable": movable,
            "aliases": list(dict.fromkeys(a.strip() for a in aliases)),
            "visual_desc": visual_desc,
            "reference_images": ref_imgs,
            "gesture_cue": str(payload.get("gesture_cue") or existing.get("gesture_cue") or "present_right_open"),
            "expression_cue": str(payload.get("expression_cue") or existing.get("expression_cue") or "smile_welcome"),
            "offline_audio_id": str(payload.get("offline_audio_id") or existing.get("offline_audio_id") or f"offline_{pid}"),
            "script_ids": dict(existing.get("script_ids") or {}),
            "visual_align": {**(existing.get('visual_align') or {}), 'enabled': movable},
        }
        raw["devices"] = devices
        self._atomic_write_scene_yaml(raw)
        return {"success": True, "poi_id": pid, "message": f"已保存物品/展位标注 {pid} ({name})"}

    def delete_scene_poi(self, poi_id: str) -> Dict[str, Any]:
        pid = str(poi_id or "").strip()
        raw = self._load_raw_scene_yaml()
        devices = dict(raw.get("devices") or {})
        if pid not in devices:
            raise KeyError(f"Unknown poi_id: {pid}")
        devices.pop(pid, None)
        raw["devices"] = devices
        raw["custom_routes"] = [
            {
                **cr,
                **(
                    {
                        "stops": [
                            s
                            for s in (
                                {**st, "poi_ids": [p for p in (st.get("poi_ids") or []) if p != pid]}
                                for st in (cr.get("stops") or [])
                                if isinstance(st, dict)
                            )
                            if s["poi_ids"] or s.get("include_room_intro", True)
                        ]
                    }
                    if isinstance(cr.get("stops"), list)
                    else {}
                ),
            }
            for cr in (raw.get("custom_routes") or [])
            if isinstance(cr, dict)
        ]
        self._atomic_write_scene_yaml(raw)
        return {"success": True, "deleted": pid, "message": f"已删除物品标注 {pid}"}

    def get_poi_photo_path(self, poi_id: str, filename: str) -> Path:
        from . import poi_photo_store

        sid = self.scene_manager.get_active_scene_id()
        return poi_photo_store.poi_photo_path(self.scene_manager.get_scene_dir(sid), poi_id, filename)

    def upload_poi_photo(
        self,
        poi_id: str,
        *,
        image_bytes: Optional[bytes] = None,
        image_b64: str = "",
        capture_live: bool = False,
        auto_describe: bool = True,
    ) -> Dict[str, Any]:
        import base64
        from . import poi_photo_store

        pid = poi_photo_store.validate_safe_poi_id(poi_id)
        raw = self._load_raw_scene_yaml()
        devices = dict(raw.get("devices") or {})
        if pid not in devices:
            raise KeyError(f"Unknown poi_id: {pid}")
        dev = dict(devices[pid] or {})
        raw_bytes: Optional[bytes] = image_bytes
        if raw_bytes is None and capture_live:
            snap = self.get_latest_vision_frame()
            b64_live = str(snap.get("image_b64") or "")
            if not b64_live:
                raise ValueError("当前没有可用的实时相机画面，请先确保相机画面在线或改用本地上传")
            if "," in b64_live and b64_live.startswith("data:image"):
                b64_live = b64_live.split(",", 1)[1]
            raw_bytes = base64.b64decode(b64_live)
        elif raw_bytes is None and image_b64:
            b64_in = str(image_b64).strip()
            if "," in b64_in and b64_in.startswith("data:image"):
                b64_in = b64_in.split(",", 1)[1]
            raw_bytes = base64.b64decode(b64_in)
        if not raw_bytes:
            raise ValueError("请提供照片文件、image_b64 或启用 capture_live")

        sid = self.scene_manager.get_active_scene_id()
        scene_dir = self.scene_manager.get_scene_dir(sid)
        cur_imgs = [str(x).strip() for x in (dev.get("reference_images") or []) if str(x).strip()]
        vision_url = getattr(self, "vision_url", "") or os.environ.get("X2_VISION_URL", "")
        saved = poi_photo_store.save_poi_photo(
            scene_dir,
            pid,
            raw_bytes,
            poi_name=str(dev.get("name") or pid),
            room_id=str(dev.get("room_id") or ""),
            vision_url=str(vision_url),
            brain_url=str(getattr(self, "brain_server_url", "") or ""),
            auto_describe=bool(auto_describe),
            existing_count=len(cur_imgs),
        )
        cur_imgs.append(saved["filename"])
        dev["reference_images"] = cur_imgs[: poi_photo_store.MAX_PHOTOS_PER_POI]
        if saved.get("visual_desc") and not str(dev.get("visual_desc") or "").strip():
            dev["visual_desc"] = str(saved["visual_desc"])[:300]
        if saved.get("suggested_aliases") and not (dev.get("aliases") or []):
            dev["aliases"] = [str(a) for a in saved["suggested_aliases"][:6]]
        devices[pid] = dev
        raw["devices"] = devices
        self._atomic_write_scene_yaml(raw)
        return {
            "success": True,
            "poi_id": pid,
            "reference_images": dev["reference_images"],
            "visual_desc": str(dev.get("visual_desc") or ""),
            "aliases": list(dev.get("aliases") or []),
            **saved,
        }

    def delete_poi_photo(self, poi_id: str, filename: str) -> Dict[str, Any]:
        from . import poi_photo_store

        pid = poi_photo_store.validate_safe_poi_id(poi_id)
        fn = poi_photo_store.validate_safe_filename(filename)
        sid = self.scene_manager.get_active_scene_id()
        scene_dir = self.scene_manager.get_scene_dir(sid)
        poi_photo_store.delete_poi_photo(scene_dir, pid, fn)
        raw = self._load_raw_scene_yaml()
        devices = dict(raw.get("devices") or {})
        if pid in devices:
            dev = dict(devices[pid] or {})
            dev["reference_images"] = [x for x in (dev.get("reference_images") or []) if str(x) != fn]
            devices[pid] = dev
            raw["devices"] = devices
            self._atomic_write_scene_yaml(raw)
        return {
            "success": True,
            "poi_id": pid,
            "deleted": fn,
            "reference_images": list(((raw.get("devices") or {}).get(pid) or {}).get("reference_images") or []),
        }

    def set_scene_anchor(
        self,
        *,
        target_id: str,
        use_live: bool = False,
        x: Optional[float] = None,
        y: Optional[float] = None,
        yaw: Optional[float] = None,
    ) -> Dict[str, Any]:
        tid = str(target_id or "standby_point").strip()
        return self.capture_poi_from_live_pose(
            poi_id=tid,
            dry_run=False,
            x_override=None if use_live else x,
            y_override=None if use_live else y,
            yaw_override=None if use_live else yaw,
        )

    def list_capturable_poi_targets(self) -> Dict[str, Any]:
        targets: List[Dict[str, Any]] = []
        raw = self._load_raw_scene_yaml()
        for key in ("standby_point", "welcome_point"):
            pt = raw.get(key)
            if isinstance(pt, dict):
                targets.append({
                    "id": key,
                    "kind": "base",
                    "label": str(pt.get("name") or key),
                    "pose": {"x": float(pt.get("x", 0.0)), "y": float(pt.get("y", 0.0)), "yaw": float(pt.get("yaw", 0.0))},
                })
        for poi_id, dev in (raw.get("devices") or {}).items():
            p = (dev or {}).get("pose") or {}
            targets.append({
                "id": str(poi_id),
                "kind": "device",
                "room_id": str((dev or {}).get("room_id") or ""),
                "label": f"{(dev or {}).get('room_id', '')} · {(dev or {}).get('name', poi_id)}",
                "pose": {"x": float(p.get("x", 0.0)), "y": float(p.get("y", 0.0)), "yaw": float(p.get("yaw", 0.0))},
            })
        for cid, pt in (raw.get("corridor_waypoints") or {}).items():
            if isinstance(pt, dict):
                targets.append({
                    "id": str(cid),
                    "kind": "corridor",
                    "label": f"走廊路标 {cid}",
                    "pose": {"x": float(pt.get("x", 0.0)), "y": float(pt.get("y", 0.0)), "yaw": float(pt.get("yaw", 0.0))},
                })
        for rid in sorted((raw.get("rooms") or {}).keys()):
            room = raw["rooms"][rid] or {}
            for kind, field, suffix in (("door", "door_waypoint", "门口等待点"), ("entry", "entry_anchor", "进门讲解锚点")):
                pt = room.get(field) or {}
                targets.append({
                    "id": f"{rid}:{kind}",
                    "kind": f"room_{kind}",
                    "room_id": str(rid),
                    "label": f"{rid} {room.get('name', '')} ({suffix})",
                    "pose": {"x": float(pt.get("x", 0.0)), "y": float(pt.get("y", 0.0)), "yaw": float(pt.get("yaw", 0.0))},
                })
        return {"targets": targets}

    def capture_poi_from_live_pose(
        self,
        poi_id: str,
        *,
        dry_run: bool = False,
        x_override: Optional[float] = None,
        y_override: Optional[float] = None,
        yaw_override: Optional[float] = None,
    ) -> Dict[str, Any]:
        tid = str(poi_id or "").strip()
        if not tid:
            raise ValueError("poi_id must not be empty")
        raw = self._load_raw_scene_yaml()
        label, pose_dict = self._resolve_scene_pose_target(raw, tid)
        st = self.get_status()
        live = dict(st.get("robot_pose") or {})
        nx = float(x_override) if x_override is not None else float(live.get("x", 0.0))
        ny = float(y_override) if y_override is not None else float(live.get("y", 0.0))
        nyaw = float(yaw_override) if yaw_override is not None else float(live.get("yaw", 0.0))
        if abs(nx) > 200.0 or abs(ny) > 200.0:
            raise ValueError("Captured pose exceeds +/-200m bounds")
        nyaw = round(math.atan2(math.sin(nyaw), math.cos(nyaw)), 4)

        before = {"x": float(pose_dict.get("x", 0.0)), "y": float(pose_dict.get("y", 0.0)), "yaw": float(pose_dict.get("yaw", 0.0))}
        after = {"x": round(nx, 4), "y": round(ny, 4), "yaw": nyaw}
        if not dry_run:
            pose_dict["x"] = after["x"]
            pose_dict["y"] = after["y"]
            pose_dict["yaw"] = after["yaw"]
            self._atomic_write_scene_yaml(raw)
        return {
            "success": True,
            "poi_id": tid,
            "label": label,
            "before": before,
            "after": after,
            "dry_run": bool(dry_run),
            "message": f"{'预览' if dry_run else '已采集写入'} {tid} ({label}): x={after['x']:.3f}, y={after['y']:.3f}, yaw={after['yaw']:.3f}",
        }

    def update_map_calibration(self, payload: Dict[str, Any]) -> Dict[str, Any]:
        raw = self._load_raw_scene_yaml()
        w2m = dict(raw.get("world_to_map") or {})
        cal_patch: Dict[str, Any] = {}
        if "scale" in payload and payload.get("scale") is not None:
            sc = parse_float_field(payload.get("scale"), default=None, field_name="scale")
            if sc is not None:
                if abs(sc) < 1e-3:
                    raise ValueError("scale must be non-zero")
                cal_patch["scale_x"] = round(abs(float(sc)), 4)
                cal_patch["scale_y"] = round(-abs(float(sc)), 4)
        for key in ("origin_x", "origin_y", "scale_x", "scale_y", "rotation_deg", "svg_origin_x", "svg_origin_y"):
            if key in payload and payload.get(key) is not None:
                val = parse_float_field(payload.get(key), default=None, field_name=key)
                if val is not None:
                    if key in ("scale_x", "scale_y") and abs(val) < 1e-3:
                        raise ValueError(f"{key} must be non-zero")
                    cal_patch[key] = round(float(val), 4)
        if "overlay_opacity" in payload and payload.get("overlay_opacity") is not None:
            op = parse_float_field(payload.get("overlay_opacity"), default=0.45, field_name="overlay_opacity")
            if op is not None:
                cal_patch["overlay_opacity"] = round(max(0.05, min(1.0, float(op))), 3)
        if "overlay_enabled" in payload and payload.get("overlay_enabled") is not None:
            cal_patch["overlay_enabled"] = bool(payload.get("overlay_enabled"))
        if "calibrated" in payload and payload.get("calibrated") is not None:
            cal_patch["calibrated"] = bool(payload.get("calibrated"))

        w2m.update(cal_patch)
        target_map_name = str(payload.get("map_name") or "").strip()
        active_map_name = str(raw.get("active_map_name") or "").strip()
        saved_to_map = ""

        # Bind calibration to target saved map's meta.json if provided or active map exists
        bind_name = target_map_name or active_map_name
        if bind_name and hasattr(self, "_active_maps_dir"):
            from .map_editor import sanitize_map_name

            clean_bind = sanitize_map_name(bind_name)
            meta_file = self._active_maps_dir() / clean_bind / "meta.json"
            if meta_file.exists():
                m_obj = json.loads(meta_file.read_text(encoding="utf-8"))
                cur_cal = dict(m_obj.get("floor_plan_calibration") or {})
                next_cal = {**w2m, **cur_cal, **cal_patch}
                m_obj["floor_plan_calibration"] = next_cal
                meta_file.write_text(json.dumps(m_obj, ensure_ascii=False, indent=2), encoding="utf-8")
                saved_to_map = clean_bind
                if target_map_name and active_map_name and clean_bind != active_map_name:
                    return {
                        "success": True,
                        "map_name": saved_to_map,
                        "world_to_map": next_cal,
                        "floor_plan_calibration": next_cal,
                        "message": f"已将 18F 布局图等比配准保存至地图「{saved_to_map}」",
                    }

        raw["world_to_map"] = w2m
        self._atomic_write_scene_yaml(raw)
        return {
            "success": True,
            "map_name": saved_to_map,
            "world_to_map": dict(self.scene_graph.world_to_map),
            "floor_plan_calibration": dict(self.scene_graph.world_to_map),
            "message": f"已保存 18F 布局图等比配准参数{f'（已绑定地图 {saved_to_map}）' if saved_to_map else ''}",
        }

    def calibrate_map_two_point(self, payload: Dict[str, Any]) -> Dict[str, Any]:
        """Compute and save world_to_map similarity transform from 2 SLAM<->SVG points (or 1 pt + yaw/scale)."""
        slam_p1 = payload.get("slam_p1") or {}
        svg_p1 = payload.get("svg_p1") or {}
        if not isinstance(slam_p1, dict) or not isinstance(svg_p1, dict):
            raise ValueError("slam_p1 和 svg_p1 必须是对象 {x, y}")
        if "x" not in slam_p1 or "y" not in slam_p1 or "x" not in svg_p1 or "y" not in svg_p1:
            raise ValueError("slam_p1 与 svg_p1 必须包含 x, y")

        sx1 = parse_float_field(slam_p1.get("x"), default=0.0, field_name="slam_p1.x")
        sy1 = parse_float_field(slam_p1.get("y"), default=0.0, field_name="slam_p1.y")
        vx1 = parse_float_field(svg_p1.get("x"), default=562.0, field_name="svg_p1.x")
        vy1 = parse_float_field(svg_p1.get("y"), default=380.0, field_name="svg_p1.y")

        slam_p2 = payload.get("slam_p2")
        svg_p2 = payload.get("svg_p2")
        if (
            isinstance(slam_p2, dict)
            and isinstance(svg_p2, dict)
            and "x" in slam_p2
            and "y" in slam_p2
            and "x" in svg_p2
            and "y" in svg_p2
        ):
            sx2 = parse_float_field(slam_p2.get("x"), default=0.0, field_name="slam_p2.x")
            sy2 = parse_float_field(slam_p2.get("y"), default=0.0, field_name="slam_p2.y")
            vx2 = parse_float_field(svg_p2.get("x"), default=0.0, field_name="svg_p2.x")
            vy2 = parse_float_field(svg_p2.get("y"), default=0.0, field_name="svg_p2.y")
            dsx, dsy = sx2 - sx1, sy2 - sy1
            dvx, dvy = vx2 - vx1, vy2 - vy1
            d_slam = math.hypot(dsx, dsy)
            d_svg = math.hypot(dvx, dvy)
            if d_slam < 0.3 or d_svg < 5.0:
                raise ValueError("两点间距过近（SLAM 至少 >= 0.3m，SVG 至少 >= 5px），无法求解比例与旋转")
            scale = d_svg / d_slam
            ang_slam = math.atan2(dsy, dsx)
            ang_world_up = math.atan2(-dvy, dvx)
            d_ang = math.atan2(math.sin(ang_world_up - ang_slam), math.cos(ang_world_up - ang_slam))
            rot_deg = math.degrees(d_ang)
        else:
            scale = parse_float_field(payload.get("scale"), default=18.0, field_name="scale")
            rot_deg = parse_float_field(payload.get("rotation_deg"), default=0.0, field_name="rotation_deg")
            if abs(scale) < 1e-3:
                raise ValueError("scale must be non-zero")

        cal_payload: Dict[str, Any] = {
            "calibrated": True,
            "origin_x": sx1,
            "origin_y": sy1,
            "svg_origin_x": vx1,
            "svg_origin_y": vy1,
            "scale_x": abs(scale),
            "scale_y": -abs(scale),
            "rotation_deg": rot_deg,
        }
        if payload.get("map_name"):
            cal_payload["map_name"] = str(payload.get("map_name"))
        if payload.get("overlay_opacity") is not None:
            cal_payload["overlay_opacity"] = payload.get("overlay_opacity")
        if payload.get("overlay_enabled") is not None:
            cal_payload["overlay_enabled"] = payload.get("overlay_enabled")
        cal_res = self.update_map_calibration(cal_payload)
        cal_res["message"] = (
            f"已完成 18F 布局图等比对齐（比例 {abs(scale):.2f} px/m，旋转 {rot_deg:+.1f}°）"
        )
        return cal_res

    def auto_align_floorplan_18f(self, map_name: str, payload: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
        """Automatically match SLAM 2D occupancy walls against 18F floor plan blueprint."""
        from .map_editor import auto_align_floorplan_18f

        body = dict(payload or {})
        init_cal = body.get("initial_calibration") if isinstance(body.get("initial_calibration"), dict) else None
        result = auto_align_floorplan_18f(self._active_maps_dir(), map_name, initial_cal=init_cal)
        if bool(body.get("save")):
            saved = self.update_map_calibration({**result["world_to_map"], "map_name": map_name})
            result["world_to_map"] = saved["world_to_map"]
            result["floor_plan_calibration"] = saved["floor_plan_calibration"]
        return result
