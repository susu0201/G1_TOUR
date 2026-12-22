"""Agent autonomy policy, task cancellation/trace, and 3D scene graph bridge mixin for TourConsoleBridge."""

from __future__ import annotations

import json
import math
import os
import re
import sys
import threading
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from .http_client import http_get_raw as _default_http_get_raw
from .http_client import http_post_json as _default_http_post_json


def _decode_raw_json_obj(raw: Any) -> Optional[Dict[str, Any]]:
    if isinstance(raw, dict):
        return raw
    if isinstance(raw, (bytes, bytearray)):
        raw = raw.decode("utf-8", errors="replace")
    if isinstance(raw, str) and raw.strip():
        try:
            parsed = json.loads(raw)
        except Exception:
            return None
        return parsed if isinstance(parsed, dict) else None
    return None


class AgentBridgeMixin:
    """Connects Web Console to Brain ReAct Agent policy/trace/cancel and SceneGraph3D."""

    def _init_agent_bridge_state(self) -> None:
        self._agent_lock = threading.RLock()
        self._agent_policy: Dict[str, Any] = {
            "autonomy_level": "L1_VISUAL_APPROACH",
            "require_confirm_for_nav": False,
            "updated_ts": time.time(),
            "last_reason": "init",
        }
        self._active_agent_task: Optional[Dict[str, Any]] = None
        self._scene_graph_3d_store: Any = None
        self._scene_graph_3d_fusion: Any = None
        self._scene_graph_3d_dir: str = ""
        self._od_hooked_id: int = 0

    def _ensure_agent_state(self) -> None:
        if not hasattr(self, "_agent_lock"):
            self._init_agent_bridge_state()

    def get_agent_policy(self) -> Dict[str, Any]:
        self._ensure_agent_state()
        url = str(getattr(self, "brain_server_url", "") or "").strip().rstrip("/")
        if url:
            try:
                status_code, raw = _default_http_get_raw(f"{url}/v1/agent/policy", timeout_s=1.5)
                if 200 <= status_code < 300 and raw:
                    data = _decode_raw_json_obj(raw)
                    if isinstance(data, dict) and data.get("autonomy_level"):
                        with self._agent_lock:
                            self._agent_policy = dict(data)
                        return dict(data)
            except Exception:
                pass
        with self._agent_lock:
            return dict(self._agent_policy)

    def set_agent_policy(
        self,
        *,
        autonomy_level: Optional[str] = None,
        require_confirm_for_nav: Optional[bool] = None,
        reason: str = "operator",
    ) -> Dict[str, Any]:
        self._ensure_agent_state()
        valid = {"L0_QA_ONLY", "L1_VISUAL_APPROACH", "L2_AUTONOMOUS_EXPLORE"}
        with self._agent_lock:
            nxt = dict(self._agent_policy)
            if autonomy_level is not None:
                lvl = str(autonomy_level).strip().upper()
                if lvl not in valid:
                    raise ValueError(f"Unsupported autonomy_level: {autonomy_level}")
                nxt["autonomy_level"] = lvl
            if require_confirm_for_nav is not None:
                nxt["require_confirm_for_nav"] = bool(require_confirm_for_nav)
            nxt["updated_ts"] = round(time.time(), 3)
            nxt["last_reason"] = str(reason or "operator")
            self._agent_policy = nxt

        url = str(getattr(self, "brain_server_url", "") or "").strip().rstrip("/")
        if url:
            try:
                resp = _default_http_post_json(
                    f"{url}/v1/agent/policy",
                    payload={
                        "autonomy_level": nxt["autonomy_level"],
                        "require_confirm_for_nav": nxt["require_confirm_for_nav"],
                        "reason": nxt["last_reason"],
                    },
                    timeout_s=2.0,
                )
                if isinstance(resp, dict) and resp.get("autonomy_level"):
                    with self._agent_lock:
                        self._agent_policy = dict(resp)
                    return dict(resp)
            except Exception:
                pass
        return dict(nxt)

    def cancel_agent_task(self, task_id: str = "", reason: str = "operator_takeover") -> Dict[str, Any]:
        self._ensure_agent_state()
        with self._agent_lock:
            self._active_agent_task = None
        try:
            self.execute_command("stop_motion")
        except Exception:
            pass
        try:
            self.execute_command("stop_speaking")
        except Exception:
            pass
        if hasattr(self, "hal") and hasattr(self.hal, "stop_gesture"):
            try:
                self.hal.stop_gesture(reason)
            except Exception:
                pass
        url = str(getattr(self, "brain_server_url", "") or "").strip().rstrip("/")
        brain_res: Dict[str, Any] = {}
        if url:
            try:
                brain_res = _default_http_post_json(
                    f"{url}/v1/agent/cancel",
                    payload={"task_id": str(task_id or ""), "reason": reason},
                    timeout_s=2.0,
                )
            except Exception:
                brain_res = {}
        return {"ok": True, "cancelled": True, "task_id": task_id, "brain": brain_res}

    def get_recent_agent_tasks(self, limit: int = 10) -> Dict[str, Any]:
        self._ensure_agent_state()
        url = str(getattr(self, "brain_server_url", "") or "").strip().rstrip("/")
        if url:
            try:
                status_code, raw = _default_http_get_raw(f"{url}/v1/agent/tasks/recent?limit={int(limit)}", timeout_s=2.0)
                if 200 <= status_code < 300 and raw:
                    data = _decode_raw_json_obj(raw)
                    if isinstance(data, dict):
                        return data
            except Exception:
                pass
        return {"ok": True, "tasks": [], "active_task": self._active_agent_task}

    def get_agent_tools(self) -> Dict[str, Any]:
        url = str(getattr(self, "brain_server_url", "") or "").strip().rstrip("/")
        if url:
            try:
                status_code, raw = _default_http_get_raw(f"{url}/v1/agent/tools", timeout_s=2.0)
                if 200 <= status_code < 300 and raw:
                    data = _decode_raw_json_obj(raw)
                    if isinstance(data, dict):
                        return data
            except Exception:
                pass
        return {"ok": True, "tools": []}

    def _on_estop_agent_guard(self) -> None:
        self._ensure_agent_state()
        try:
            self.set_agent_policy(autonomy_level="L0_QA_ONLY", reason="estop_downgrade")
        except Exception:
            pass
        url = str(getattr(self, "brain_server_url", "") or "").strip().rstrip("/")
        if url:
            try:
                _default_http_post_json(f"{url}/v1/agent/cancel", payload={"task_id": "", "reason": "estop"}, timeout_s=1.2)
            except Exception:
                pass

    # ------------------------------------------------------------------
    # M2 Open-Vocabulary 3D Scene Graph Bridge
    # ------------------------------------------------------------------

    @staticmethod
    def _import_scene_graph_3d() -> Tuple[Any, Any, Any, Any]:
        services_root = Path(__file__).resolve().parents[2]
        if services_root.is_dir() and str(services_root) not in sys.path:
            sys.path.insert(0, str(services_root))
        from scene_graph_3d import (  # type: ignore
            SceneGraph3DFusion,
            SceneGraph3DStore,
            SceneNode3D,
            compute_safe_standpoint,
        )

        return SceneGraph3DStore, SceneNode3D, SceneGraph3DFusion, compute_safe_standpoint

    def _resolve_scene_dir_3d(self) -> Path:
        scene_mgr = getattr(self, "scene_manager", None)
        if scene_mgr is not None:
            try:
                sid = scene_mgr.get_active_scene_id()
                spath = scene_mgr.get_active_scene_path()
                return Path(spath).parent
            except Exception:
                pass
        sg_path = getattr(self, "scene_graph_path", None)
        if sg_path is not None:
            return Path(sg_path).parent
        return Path.cwd() / "config" / "scenes" / "floor_18f"

    def _resolve_vision_detector_url(self) -> str:
        mon = getattr(self, "slam_monitor", None)
        od = getattr(mon, "object_discovery", None) if mon is not None else None
        if od is not None and getattr(od, "detector_url", ""):
            return str(od.detector_url).strip().rstrip("/")
        raw = str(os.environ.get("VISION_DETECTOR_URL", "") or "").strip().rstrip("/")
        if raw:
            return raw
        brain_url = str(getattr(self, "brain_server_url", "") or "").strip()
        if brain_url:
            try:
                from urllib.parse import urlparse

                p = urlparse(brain_url)
                if p.hostname:
                    return f"{p.scheme or 'http'}://{p.hostname}:8120"
            except Exception:
                pass
        return ""

    def _encode_clip_texts(self, texts: List[str]) -> Optional[List[List[float]]]:
        url = self._resolve_vision_detector_url()
        if not url or not texts:
            return None
        try:
            resp = _default_http_post_json(
                f"{url}/v1/encode_text",
                payload={"texts": list(texts)},
                timeout_s=1.8,
            )
            embs = resp.get("embeddings") if isinstance(resp, dict) else None
            if isinstance(embs, list) and embs:
                return embs
        except Exception:
            pass
        return None

    def _get_scene_context_meta(self) -> Tuple[str, str, str]:
        scene_id = ""
        scene_mgr = getattr(self, "scene_manager", None)
        if scene_mgr is not None:
            try:
                scene_id = str(scene_mgr.get_active_scene_id() or "").strip()
            except Exception:
                scene_id = ""
        mon = getattr(self, "slam_monitor", None)
        map_name = str(getattr(mon, "_active_map_name", "") or "").strip() if mon is not None else ""
        gmeta = getattr(mon, "_grid_meta", None) if mon is not None else None
        map_rev = str((gmeta or {}).get("map_revision") or (gmeta or {}).get("map_version") or "").strip()
        return scene_id, map_name, map_rev

    def _sync_od_items_into_store(self, store: Any, items: List[Dict[str, Any]]) -> None:
        if not items:
            return
        nav_grid = getattr(getattr(self, "slam_monitor", None), "nav_grid", None)
        sg = getattr(self, "scene_graph", None)
        _, _, SceneGraph3DFusion, _ = self._import_scene_graph_3d()
        scene_id, active_map_name, active_map_rev = self._get_scene_context_meta()

        with self._agent_lock:
            fusion = getattr(self, "_scene_graph_3d_fusion", None)
            if fusion is None:
                fusion = SceneGraph3DFusion()
                with store._lock:
                    fusion.hydrate(store.nodes.values(), store._features_by_id)
                self._scene_graph_3d_fusion = fusion

        deleted_ids = set(getattr(store, "_deleted_node_ids", set()) or set())
        ingested = 0
        for item in items:
            if not isinstance(item, dict):
                continue
            oid = str(item.get("id") or item.get("node_id") or "").strip()
            lbl = str(item.get("label") or "").strip()
            if not oid or not lbl or oid in deleted_ids:
                continue
            wx = float(item.get("world_x", 0.0) or 0.0)
            wy = float(item.get("world_y", 0.0) or 0.0)
            wz = float(item.get("world_z", 0.85) or 0.85)
            disp = (
                f"{item.get('color_cn') or ''}{lbl}"
                if item.get("color_cn") and str(item.get("color_cn")) not in lbl
                else lbl
            )
            obs_pose_raw = item.get("observation_pose") or item.get("robot_pose")
            obs_pose = [float(v) for v in obs_pose_raw[:4]] if isinstance(obs_pose_raw, (list, tuple)) else None
            fusion.ingest_observation(
                label=lbl,
                center_xyz=[wx, wy, wz],
                bbox_3d_min=[wx - 0.25, wy - 0.25, max(0.0, wz - 0.35)],
                bbox_3d_max=[wx + 0.25, wy + 0.25, wz + 0.35],
                aliases=[str(a) for a in (item.get("color_cn"), item.get("canonical_label")) if str(a or "").strip()],
                room_id=str(item.get("promoted_room_id") or item.get("room_id") or "").strip(),
                map_name=str(item.get("map_name") or active_map_name or "").strip(),
                confidence=float(item.get("confidence", 0.7) or 0.7),
                geometry_source=str(item.get("geometry_source") or "estimate"),
                nav_grid=nav_grid,
                scene_graph=sg,
                scene_id=str(item.get("scene_id") or scene_id or "").strip(),
                map_revision=str(item.get("map_revision") or active_map_rev or "").strip(),
                canonical_label=str(item.get("canonical_label") or "").strip(),
                source_camera=str(item.get("source_camera") or item.get("camera_id") or "").strip(),
                observation_pose=obs_pose,
                feature_encoder=str(item.get("feature_encoder") or "").strip(),
                feature_version=str(item.get("feature_version") or "").strip(),
                node_id_hint=oid,
                display_name=disp,
                promoted_poi_id=str(item.get("promoted_poi_id") or "").strip(),
                seen_count_override=int(item.get("seen_count", 1) or 1),
            )
            ingested += 1
        if ingested:
            store.sync_from_fusion(fusion, save=False)

    def get_scene_graph_3d_store(self) -> Any:
        self._ensure_agent_state()
        SceneGraph3DStore, _, SceneGraph3DFusion, _ = self._import_scene_graph_3d()
        scene_dir = self._resolve_scene_dir_3d()
        scene_dir_str = str(scene_dir)
        _, active_map_name, active_map_rev = self._get_scene_context_meta()

        with self._agent_lock:
            if self._scene_graph_3d_store is None or self._scene_graph_3d_dir != scene_dir_str:
                store = SceneGraph3DStore(scene_dir)
                fusion = SceneGraph3DFusion()
                with store._lock:
                    fusion.hydrate(store.nodes.values(), store._features_by_id)
                self._scene_graph_3d_store = store
                self._scene_graph_3d_fusion = fusion
                self._scene_graph_3d_dir = scene_dir_str
            store = self._scene_graph_3d_store
        if active_map_name:
            store.set_active_map(active_map_name, active_map_rev)

        mon = getattr(self, "slam_monitor", None)
        if mon is not None:
            mon._scene_graph_3d_store = store
        od = getattr(mon, "object_discovery", None) if mon is not None else None
        if od is not None:
            if id(od) != getattr(self, "_od_hooked_id", 0):
                self._od_hooked_id = id(od)
                try:
                    existing = od.list_objects(include_thumbnails=False)
                    if existing:
                        self._sync_od_items_into_store(store, existing)
                except Exception:
                    pass
                if hasattr(od, "add_ingest_listener"):
                    od.add_ingest_listener(self._on_od_ingested)
        return store

    def _on_od_ingested(self, items: List[Dict[str, Any]], **_kwargs: Any) -> None:
        try:
            store = self.get_scene_graph_3d_store()
            self._sync_od_items_into_store(store, items)
            store.save()
        except Exception:
            pass

    def _serialize_scene_node_3d(
        self,
        raw_node: Dict[str, Any],
        *,
        nav_grid: Any = None,
        od_thumbs: Optional[Dict[str, str]] = None,
    ) -> Dict[str, Any]:
        _, _, _, compute_safe_standpoint = self._import_scene_graph_3d()
        d = dict(raw_node)
        c = d.get("center_xyz") or [0.0, 0.0, 0.0]
        cx = float(d.get("world_x", c[0] if len(c) >= 1 else 0.0))
        cy = float(d.get("world_y", c[1] if len(c) >= 2 else 0.0))
        cz = float(d.get("world_z", c[2] if len(c) >= 3 else 0.5))
        bmin = list(d.get("bbox_3d_min") or [cx - 0.25, cy - 0.25, max(0.0, cz - 0.35)])
        bmax = list(d.get("bbox_3d_max") or [cx + 0.25, cy + 0.25, cz + 0.35])
        sp = d.get("safe_standpoint")
        if not isinstance(sp, dict) or ("x" not in sp and "y" not in sp):
            sp = compute_safe_standpoint([cx, cy], bbox_xy=[bmin[0], bmin[1], bmax[0], bmax[1]], nav_grid=nav_grid)
        d["world_x"] = round(cx, 4)
        d["world_y"] = round(cy, 4)
        d["world_z"] = round(cz, 4)
        d["yaw"] = round(float(sp.get("yaw", d.get("yaw", 0.0))), 4)
        d["safe_standpoint"] = dict(sp)
        d["bbox_3d"] = {
            "center": [round(cx, 4), round(cy, 4), round(cz, 4)],
            "min": [round(float(v), 4) for v in bmin[:3]],
            "max": [round(float(v), 4) for v in bmax[:3]],
            "size": [round(max(0.05, float(bmax[i]) - float(bmin[i])), 4) for i in range(min(len(bmin), len(bmax), 3))],
        }
        nid = str(d.get("node_id") or "")
        if not d.get("poi_id"):
            d["poi_id"] = str(d.get("promoted_poi_id") or (nid if d.get("node_kind") == "verified_poi" else ""))
        if od_thumbs and nid in od_thumbs and not d.get("thumbnail_url"):
            d["thumbnail_url"] = od_thumbs[nid]
        return d

    def _fallback_verified_poi_nodes(self, room_id: str = "", label: str = "") -> List[Dict[str, Any]]:
        sg = getattr(self, "scene_graph", None)
        if sg is None or not getattr(sg, "devices", None):
            return []
        room_f = str(room_id or "").strip()
        lbl_f = str(label or "").strip().lower()
        out: List[Dict[str, Any]] = []
        for pid, dev in sg.devices.items():
            droom = str(getattr(dev, "room_id", "") or "")
            if room_f and droom != room_f:
                continue
            dname = str(getattr(dev, "name", "") or pid)
            aliases = [str(a) for a in (getattr(dev, "aliases", ()) or ())]
            if lbl_f and lbl_f not in f"{pid} {dname} {' '.join(aliases)}".lower():
                continue
            pose = getattr(dev, "pose", None)
            px = float(getattr(pose, "x", 0.0)) if pose is not None else 0.0
            py = float(getattr(pose, "y", 0.0)) if pose is not None else 0.0
            pyaw = float(getattr(pose, "yaw", 0.0)) if pose is not None else 0.0
            out.append(
                {
                    "node_id": pid,
                    "node_kind": "verified_poi",
                    "poi_id": pid,
                    "label": dname,
                    "display_name": dname,
                    "aliases": aliases,
                    "room_id": droom,
                    "world_x": round(px, 4),
                    "world_y": round(py, 4),
                    "world_z": 0.5,
                    "yaw": round(pyaw, 4),
                    "center_xyz": [round(px, 4), round(py, 4), 0.5],
                    "safe_standpoint": {"x": px, "y": py, "yaw": pyaw, "clearance_m": 0.5},
                    "geometry_source": "verified_poi",
                    "confidence": 1.0,
                    "seen_count": 1,
                    "promoted_poi_id": pid,
                }
            )
        return out

    def get_scene_graph_nodes(
        self,
        *,
        room_id: str = "",
        node_kind: str = "all",
        label: str = "",
        limit: int = 200,
    ) -> Dict[str, Any]:
        sid = self.scene_manager.get_active_scene_id() if getattr(self, "scene_manager", None) else "floor_18f"
        try:
            store = self.get_scene_graph_3d_store()
        except Exception as exc:
            nodes = self._fallback_verified_poi_nodes(room_id=room_id, label=label)
            if str(node_kind or "all").strip().lower() == "open_vocab_3d":
                nodes = []
            if limit > 0:
                nodes = nodes[: int(limit)]
            return {"ok": True, "degraded": True, "warning": str(exc), "scene_id": sid, "nodes": nodes, "total": len(nodes)}
        mon = getattr(self, "slam_monitor", None)
        nav_grid = getattr(mon, "nav_grid", None) if mon is not None else None
        od = getattr(mon, "object_discovery", None) if mon is not None else None
        od_thumbs: Dict[str, str] = {}
        if od is not None:
            try:
                for obj in od.list_objects(include_thumbnails=False):
                    if obj.get("id") and obj.get("thumbnail_url"):
                        od_thumbs[str(obj["id"])] = str(obj["thumbnail_url"])
            except Exception:
                pass
        raw_nodes = store.list_nodes(
            room_id=str(room_id or "").strip(),
            node_kind=str(node_kind or "all").strip() or "all",
            verified_pois=getattr(self, "scene_graph", None),
        )
        lbl_q = str(label or "").strip().lower()
        out: List[Dict[str, Any]] = []
        for rn in raw_nodes:
            if lbl_q:
                hay = " ".join([
                    str(rn.get("node_id") or ""),
                    str(rn.get("label") or ""),
                    str(rn.get("display_name") or ""),
                    " ".join(str(a) for a in (rn.get("aliases") or [])),
                ]).lower()
                if lbl_q not in hay:
                    continue
            out.append(self._serialize_scene_node_3d(rn, nav_grid=nav_grid, od_thumbs=od_thumbs))
        if limit > 0:
            out = out[: int(limit)]
        sid = self.scene_manager.get_active_scene_id() if getattr(self, "scene_manager", None) else "floor_18f"
        return {"ok": True, "scene_id": sid, "nodes": out, "total": len(out)}

    def query_scene_graph(
        self,
        *,
        query: str,
        room_id: str = "",
        node_kind: str = "all",
        top_k: int = 5,
        min_score: float = 0.0,
    ) -> Dict[str, Any]:
        rx, ry = 0.0, 0.0
        pose = getattr(self, "robot_pose", None)
        if pose is None and hasattr(self, "hal"):
            try:
                pose = self.hal.get_pose()
            except Exception:
                pose = None
        if pose is not None:
            rx = float(getattr(pose, "x", 0.0))
            ry = float(getattr(pose, "y", 0.0))

        q_raw = str(query or "").strip()
        q_low = q_raw.lower()
        nk = str(node_kind or "all").strip() or "all"
        k = max(1, int(top_k or 5))
        try:
            store = self.get_scene_graph_3d_store()
        except Exception as exc:
            if nk == "open_vocab_3d":
                return {"ok": True, "degraded": True, "warning": str(exc), "query": str(query or ""), "hits": [], "total": 0}
            fallback_nodes = self._fallback_verified_poi_nodes(room_id=room_id)
            fb_hits: List[Dict[str, Any]] = []
            q_tokens = [tok for tok in q_low.replace("/", " ").replace("-", " ").split() if tok]
            for npayload in fallback_nodes:
                hay = " ".join(
                    [
                        str(npayload.get("node_id") or ""),
                        str(npayload.get("label") or ""),
                        str(npayload.get("display_name") or ""),
                        " ".join(str(a) for a in (npayload.get("aliases") or [])),
                    ]
                ).lower()
                if not q_low:
                    sc = 1.0
                elif q_low == str(npayload.get("display_name") or "").lower() or q_low == str(npayload.get("node_id") or "").lower():
                    sc = 1.0
                elif q_low in hay or hay in q_low:
                    sc = 0.85
                elif q_tokens and any(tok in hay for tok in q_tokens):
                    sc = 0.65
                else:
                    continue
                if sc < float(min_score or 0.0):
                    continue
                dist = math.hypot(float(npayload.get("world_x", 0.0)) - rx, float(npayload.get("world_y", 0.0)) - ry) if pose is not None else None
                fb_hits.append(
                    {
                        "node": npayload,
                        "score": round(sc, 4),
                        "clip_score": 0.0,
                        "lexical_score": round(sc, 4),
                        "distance_from_robot_m": round(dist, 2) if dist is not None else None,
                        "match_reason": "verified_poi_fallback",
                        **npayload,
                    }
                )
            fb_hits.sort(key=lambda item: float(item.get("score", 0.0)), reverse=True)
            fb_hits = fb_hits[:k]
            return {
                "ok": True,
                "degraded": True,
                "warning": str(exc),
                "query": str(query or ""),
                "hits": fb_hits,
                "total": len(fb_hits),
            }

        mon = getattr(self, "slam_monitor", None)
        nav_grid = getattr(mon, "nav_grid", None) if mon is not None else None
        raw_hits = store.query(
            str(query or ""),
            room_id=str(room_id or "").strip(),
            node_kind=nk,
            top_k=k,
            verified_pois=getattr(self, "scene_graph", None),
            text_encoder_fn=self._encode_clip_texts,
        )
        hits: List[Dict[str, Any]] = []
        for item in raw_hits:
            sc = float(item.get("score", 1.0 if not str(query or "").strip() else 0.0))
            if sc < float(min_score or 0.0):
                continue
            node_payload = self._serialize_scene_node_3d(item, nav_grid=nav_grid)
            dist = math.hypot(node_payload["world_x"] - rx, node_payload["world_y"] - ry) if pose is not None else None
            reason = "clip+lexical" if float(item.get("clip_score", 0.0)) > 0 else "lexical_or_alias"
            hits.append(
                {
                    "node": node_payload,
                    "score": round(sc, 4),
                    "clip_score": float(item.get("clip_score", 0.0)),
                    "lexical_score": float(item.get("lexical_score", sc)),
                    "distance_from_robot_m": round(dist, 2) if dist is not None else None,
                    "match_reason": reason,
                    **node_payload,
                }
            )
        return {"ok": True, "query": str(query or ""), "hits": hits, "total": len(hits)}

    def promote_scene_graph_node(
        self,
        node_id: str,
        *,
        name: str = "",
        room_id: str = "",
        poi_id: str = "",
        standoff_distance_m: float = 1.05,
        aliases: Optional[List[str]] = None,
        brief_script: str = "",
    ) -> Dict[str, Any]:
        nid = str(node_id or "").strip()
        if not nid:
            return {"success": False, "ok": False, "message": "node_id 不能为空"}
        store = self.get_scene_graph_3d_store()
        mon = getattr(self, "slam_monitor", None)
        nav_grid = getattr(mon, "nav_grid", None) if mon is not None else None
        with store._lock:
            node = store.nodes.get(nid)
        if node is None:
            return {"success": False, "ok": False, "message": f"未找到 3D 场景图节点: {nid}"}

        _, _, _, compute_safe_standpoint = self._import_scene_graph_3d()
        raw = self._load_raw_scene_yaml()
        rooms_map = raw.get("rooms")
        if not isinstance(rooms_map, dict) or not rooms_map:
            return {"success": False, "ok": False, "message": "当前场景没有可挂载 POI 的区域，请先创建区域。"}

        target_room_id = str(room_id or node.room_id or "").strip()
        if target_room_id not in rooms_map:
            target_room_id = next(iter(rooms_map.keys()))
        target_room = rooms_map.get(target_room_id) or {}

        sp = dict(node.safe_standpoint or {})
        if "x" not in sp or "y" not in sp or standoff_distance_m != 1.05:
            sp = compute_safe_standpoint(
                node.center_xyz[:2],
                bbox_xy=[node.bbox_3d_min[0], node.bbox_3d_min[1], node.bbox_3d_max[0], node.bbox_3d_max[1]],
                nav_grid=nav_grid,
                standoff_m=float(standoff_distance_m or 1.05),
            )
            node.safe_standpoint = sp

        display_name = str(name or node.display_name or node.label or nid).strip()
        slug = re.sub(r"[^a-zA-Z0-9_]+", "_", str(poi_id or "").strip() or f"poi_{nid}").strip("_").lower()
        devices_map = raw.get("devices")
        if not isinstance(devices_map, dict):
            devices_map = {}
            raw["devices"] = devices_map
        existing_ids = set(str(k) for k in devices_map.keys())
        final_poi_id = slug or f"poi_{nid}"
        if not str(poi_id or "").strip() and final_poi_id in existing_ids:
            idx = 2
            while f"{final_poi_id}_{idx}" in existing_ids:
                idx += 1
            final_poi_id = f"{final_poi_id}_{idx}"

        merged_aliases: List[str] = []
        for a in [*(aliases or []), *(node.aliases or []), node.label, display_name]:
            sa = str(a or "").strip()
            if sa and sa not in merged_aliases:
                merged_aliases.append(sa)

        dev_entry: Dict[str, Any] = {
            "name": display_name,
            "room_id": target_room_id,
            "aliases": merged_aliases,
            "pose": {
                "x": round(float(sp.get("x", node.center_xyz[0])), 3),
                "y": round(float(sp.get("y", node.center_xyz[1])), 3),
                "yaw": round(float(sp.get("yaw", 0.0)), 4),
            },
            "standoff_distance_m": round(float(standoff_distance_m or 1.05), 2),
            "calibrated": True,
            "brief_script": str(brief_script or f"这是在{target_room.get('name') or target_room_id}附近识别到的{display_name}。"),
            "footprint_bounds": [
                round(float(node.bbox_3d_min[0]), 3),
                round(float(node.bbox_3d_min[1]), 3),
                round(float(node.bbox_3d_max[0]), 3),
                round(float(node.bbox_3d_max[1]), 3),
            ],
        }
        devices_map[final_poi_id] = dev_entry
        raw["devices"] = devices_map

        promoted_node = store.promote_to_poi(nid, poi_id=final_poi_id)
        if promoted_node is not None:
            promoted_node.room_id = target_room_id
            promoted_node.display_name = display_name
            store.save()

        self._atomic_write_scene_yaml(raw)
        if getattr(mon, "object_discovery", None) is not None and hasattr(mon.object_discovery, "mark_promoted"):
            try:
                mon.object_discovery.mark_promoted(nid, final_poi_id, target_room_id)
            except Exception:
                pass
        serialized = self._serialize_scene_node_3d(promoted_node.to_dict(), nav_grid=nav_grid) if promoted_node else {}
        return {
            "success": True,
            "ok": True,
            "poi_id": final_poi_id,
            "room_id": target_room_id,
            "node": serialized,
            "scene_rev": getattr(self, "_scene_rev", ""),
            "message": f"已将 3D 节点 {display_name} 晋升为正式 POI ({final_poi_id}) 并同步至大脑",
        }

    def navigate_scene_graph_node(self, node_id: str, *, allow_detour: bool = True) -> Dict[str, Any]:
        nid = str(node_id or "").strip()
        if not nid:
            return {"success": False, "ok": False, "message": "node_id 不能为空"}
        estop_active = False
        hal = getattr(self, "hal", None)
        if hal is not None:
            if callable(getattr(hal, "is_estop_active", None)):
                estop_active = bool(hal.is_estop_active())
            elif callable(getattr(hal, "get_state", None)):
                try:
                    estop_active = bool(getattr(hal.get_state(), "estop_active", False))
                except Exception:
                    estop_active = bool(getattr(hal, "_estop_active", False))
            else:
                estop_active = bool(getattr(hal, "_estop_active", False))
        if estop_active:
            return {"success": False, "ok": False, "reason": "estop_active", "message": "estop_active: 当前处于急停状态，禁止发起导航。"}

        sg = getattr(self, "scene_graph", None)
        if sg is not None:
            if nid in getattr(sg, "devices", {}):
                dev = sg.devices[nid]
                return self.execute_command("navigate_to_room", room_id=str(dev.room_id), poi_id=nid)
            if nid in getattr(sg, "rooms", {}):
                return self.execute_command("navigate_to_room", room_id=nid)

        store = self.get_scene_graph_3d_store()
        with store._lock:
            node = store.nodes.get(nid)
        if node is None:
            return {"success": False, "ok": False, "message": f"未找到场景节点: {nid}"}

        if node.promoted_poi_id and sg is not None and node.promoted_poi_id in getattr(sg, "devices", {}):
            dev = sg.devices[node.promoted_poi_id]
            return self.execute_command("navigate_to_room", room_id=str(dev.room_id), poi_id=str(node.promoted_poi_id))

        mon = getattr(self, "slam_monitor", None)
        nav_grid = getattr(mon, "nav_grid", None) if mon is not None else None
        payload = self._serialize_scene_node_3d(node.to_dict(), nav_grid=nav_grid)
        sp = payload.get("safe_standpoint") or {}
        tx = float(sp.get("x", payload["world_x"]))
        ty = float(sp.get("y", payload["world_y"]))
        tyaw = float(sp.get("yaw", payload.get("yaw", 0.0)))
        label = str(payload.get("display_name") or payload.get("label") or nid)
        if hasattr(self, "navigate_to_pose"):
            return self.navigate_to_pose(x=tx, y=ty, yaw=tyaw, label=label)
        return {"success": False, "ok": False, "message": "当前运行态未启用自由坐标导航。"}

    def delete_scene_node_3d(self, node_id: str) -> Dict[str, Any]:
        nid = str(node_id or "").strip()
        if not nid:
            return {"success": False, "ok": False, "message": "node_id 不能为空"}
        store = self.get_scene_graph_3d_store()
        with store._lock:
            existing = store.nodes.get(nid)
            if existing is not None and (
                str(existing.node_kind).lower() == "verified_poi" or bool(existing.promoted_poi_id)
            ):
                return {"success": False, "ok": False, "message": "已验证正式 POI 节点不支持作为误检删除"}
        deleted_store = store.delete_node(nid, allow_verified=False, auto_save=True)
        fusion = getattr(self, "_scene_graph_3d_fusion", None)
        if fusion is not None and hasattr(fusion, "remove_node"):
            fusion.remove_node(nid)
        deleted_od = False
        mon = getattr(self, "slam_monitor", None)
        od = getattr(mon, "object_discovery", None) if mon is not None else None
        if od is not None and hasattr(od, "delete"):
            try:
                deleted_od = bool(od.delete(nid))
            except Exception:
                pass
        if not deleted_store and not deleted_od:
            return {"success": False, "ok": False, "message": f"未找到可删除的开放词汇节点: {nid}"}
        return {
            "success": True,
            "ok": True,
            "deleted": nid,
            "message": f"已删除误检节点 {nid}",
        }

    def clear_open_vocab_scene_nodes(self, room_id: str = "") -> Dict[str, Any]:
        room_filter = str(room_id or "").strip()
        store = self.get_scene_graph_3d_store()
        with store._lock:
            target_ids = [
                nid
                for nid, node in store.nodes.items()
                if str(node.node_kind).lower() == "open_vocab_3d"
                and not bool(node.promoted_poi_id)
                and (not room_filter or str(node.room_id) == room_filter)
            ]
        cleared_store = store.clear_open_vocab_nodes(room_id=room_filter, auto_save=True)
        fusion = getattr(self, "_scene_graph_3d_fusion", None)
        if fusion is not None and hasattr(fusion, "remove_node"):
            for nid in target_ids:
                fusion.remove_node(nid)
        cleared_od = 0
        mon = getattr(self, "slam_monitor", None)
        od = getattr(mon, "object_discovery", None) if mon is not None else None
        if od is not None:
            try:
                if not room_filter and hasattr(od, "clear"):
                    cleared_od = int(od.clear() or 0)
                elif hasattr(od, "delete"):
                    for nid in target_ids:
                        if od.delete(nid):
                            cleared_od += 1
            except Exception:
                pass
        cleared = max(int(cleared_store), int(cleared_od))
        return {
            "success": True,
            "ok": True,
            "cleared": cleared,
            "room_id": room_filter,
            "message": f"已清空 {cleared} 个开放词汇误检节点",
        }

    def detect_vision_yolo_boxes(
        self,
        source: str = "rgb_front",
        conf_thresh: float = 0.28,
    ) -> Dict[str, Any]:
        """Run on-demand YOLOE detection against the latest frame for camera overlay."""
        src = str(source or "rgb_front").strip() or "rgb_front"
        frame_fn = getattr(self, "get_latest_vision_frame", None)
        if not callable(frame_fn):
            return {"ok": False, "source": src, "reason": "no_camera_bridge", "detections": []}
        snap = frame_fn(source=src) or {}
        image_b64 = str(snap.get("image_b64") or "").strip()
        frame_id = str(snap.get("frame_id") or "")
        frame_ts = float(snap.get("timestamp_s") or 0.0)
        raw_age_s = snap.get("age_s")
        if raw_age_s is not None:
            frame_age_ms = round(max(0.0, float(raw_age_s) * 1000.0), 1)
        elif frame_ts > 0.0:
            frame_age_ms = round(max(0.0, (time.time() - frame_ts) * 1000.0), 1)
        else:
            frame_age_ms = None
        if not snap.get("available") or not image_b64:
            return {
                "ok": False, "source": src, "reason": "no_frame", "stale": True, "time_synced": False,
                "frame_id": frame_id, "frame_timestamp_s": round(frame_ts, 3) if frame_ts > 0.0 else None,
                "frame_age_ms": frame_age_ms, "detections": [],
            }
        if frame_age_ms is not None and frame_age_ms > 2500.0:
            return {
                "ok": False, "source": src, "reason": "camera_frame_stale", "stale": True, "time_synced": False,
                "frame_id": frame_id, "frame_timestamp_s": round(frame_ts, 3) if frame_ts > 0.0 else None,
                "frame_age_ms": frame_age_ms, "detections": [],
            }

        vision_url = (
            os.environ.get("VISION_DETECTOR_URL", "").strip().rstrip("/") or "http://127.0.0.1:8120"
        )
        try:
            from scene_graph_3d._lexicon import get_default_live_yolo_prompts, get_default_yolo_conf_thresh

            prompts = get_default_live_yolo_prompts()
            default_conf = get_default_yolo_conf_thresh()
        except Exception:
            prompts = [
                "person", "chair", "desk", "door", "cart", "robotic arm",
                "quadruped robot", "humanoid robot", "monitor", "drone", "box", "obstacle",
            ]
            default_conf = 0.28
        clamped_conf = max(0.10, min(0.90, float(conf_thresh or default_conf)))
        t0 = time.perf_counter()
        try:
            res = _default_http_post_json(
                f"{vision_url}/v1/detect",
                payload={
                    "image_b64": image_b64,
                    "prompts": prompts,
                    "conf_thresh": clamped_conf,
                    "max_detections": 15,
                    "return_polygon": False,
                },
                timeout_s=2.5,
            )
        except Exception as exc:
            return {
                "ok": False,
                "source": src,
                "reason": "vision_unreachable",
                "detail": str(exc),
                "stale": False,
                "frame_id": frame_id,
                "frame_timestamp_s": round(frame_ts, 3) if frame_ts > 0.0 else None,
                "frame_age_ms": frame_age_ms,
                "detections": [],
            }

        boxes = []
        for det in res.get("detections") or []:
            if not isinstance(det, dict):
                continue
            raw_box = det.get("bbox_xyxy") or []
            if not isinstance(raw_box, (list, tuple)) or len(raw_box) < 4:
                continue
            conf_val = det.get("conf")
            if conf_val is None:
                conf_val = det.get("confidence", 0.0)
            boxes.append(
                {
                    "label": str(det.get("label") or ""),
                    "canonical_label": str(det.get("canonical_label") or det.get("label") or ""),
                    "conf": round(float(conf_val or 0.0), 4),
                    "bbox_xyxy": [round(float(v), 1) for v in raw_box[:4]],
                }
            )
        latency_ms = round((time.perf_counter() - t0) * 1000.0, 1)
        return {
            "ok": True,
            "source": src,
            "frame_id": frame_id,
            "frame_timestamp_s": round(frame_ts, 3) if frame_ts > 0.0 else None,
            "frame_age_ms": frame_age_ms,
            "stale": False,
            "time_synced": True,
            "image_width": int(res.get("image_width") or snap.get("width") or 640),
            "image_height": int(res.get("image_height") or snap.get("height") or 480),
            "detections": boxes,
            "latency_ms": latency_ms,
            "ts": round(time.time(), 3),
        }
