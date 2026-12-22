"""Atomic JSON + NPZ persistence and unified hybrid query over 3D scene graph."""

from __future__ import annotations

import json
import os
from pathlib import Path
import threading
import time
from typing import Any, Callable, Dict, Iterable, List, Optional, Tuple

import numpy as np

from ._lexicon import label_similarity, normalize_text
from .models import RoomRegion3D, SceneNode3D


def _l2_normalize_vec(vec: Any) -> Optional[np.ndarray]:
    if vec is None:
        return None
    arr = np.asarray(vec, dtype=np.float32).reshape(-1)
    if arr.size == 0 or not np.all(np.isfinite(arr)):
        return None
    norm = float(np.linalg.norm(arr))
    if norm <= 1e-8:
        return None
    return (arr / norm).astype(np.float32)


def _device_to_scene_node(dev: Any) -> Optional[SceneNode3D]:
    """Convert a FloorSceneGraph DevicePOI (or dict) into a SceneNode3D(node_kind='verified_poi')."""
    if dev is None:
        return None
    if isinstance(dev, SceneNode3D):
        return dev
    if isinstance(dev, dict):
        poi_id = str(dev.get("poi_id") or dev.get("node_id") or "").strip()
        if not poi_id:
            return None
        name = str(dev.get("name") or dev.get("display_name") or dev.get("label") or poi_id)
        room_id = str(dev.get("room_id") or "")
        map_name = str(dev.get("map_name") or "")
        aliases = [str(a) for a in (dev.get("aliases") or []) if str(a or "").strip()]
        pose = dev.get("pose") or dev.get("safe_standpoint") or {}
        px = float(pose.get("x", 0.0)) if isinstance(pose, dict) else 0.0
        py = float(pose.get("y", 0.0)) if isinstance(pose, dict) else 0.0
        pyaw = float(pose.get("yaw", 0.0)) if isinstance(pose, dict) else 0.0
        bounds = dev.get("footprint_bounds") or []
    else:
        poi_id = str(getattr(dev, "poi_id", "") or "").strip()
        if not poi_id:
            return None
        name = str(getattr(dev, "name", poi_id) or poi_id)
        room_id = str(getattr(dev, "room_id", "") or "")
        map_name = str(getattr(dev, "map_name", "") or "")
        aliases = [str(a) for a in (getattr(dev, "aliases", None) or []) if str(a or "").strip()]
        pose = getattr(dev, "pose", None)
        px = float(getattr(pose, "x", 0.0)) if pose is not None else 0.0
        py = float(getattr(pose, "y", 0.0)) if pose is not None else 0.0
        pyaw = float(getattr(pose, "yaw", 0.0)) if pose is not None else 0.0
        bounds = getattr(dev, "footprint_bounds", None) or []

    if isinstance(bounds, (list, tuple)) and len(bounds) >= 4:
        x0, y0, x1, y1 = [float(v) for v in bounds[:4]]
        bmin = [min(x0, x1), min(y0, y1), 0.0]
        bmax = [max(x0, x1), max(y0, y1), 1.2]
        center = [0.5 * (bmin[0] + bmax[0]), 0.5 * (bmin[1] + bmax[1]), 0.6]
    else:
        center = [px, py, 0.5]
        bmin = [px - 0.25, py - 0.25, 0.0]
        bmax = [px + 0.25, py + 0.25, 1.0]

    return SceneNode3D(
        node_id=poi_id,
        node_kind="verified_poi",
        label=name,
        display_name=name,
        aliases=aliases,
        room_id=room_id,
        map_name=map_name,
        center_xyz=center,
        bbox_3d_min=bmin,
        bbox_3d_max=bmax,
        safe_standpoint={"x": px, "y": py, "yaw": pyaw, "clearance_m": 0.5},
        geometry_source="verified_poi",
        confidence=1.0,
        seen_count=1,
        feature_index=-1,
        thumbnail_path="",
        promoted_poi_id=poi_id,
        updated_at=0.0,
    )


def _iter_verified_pois(verified_pois: Any) -> List[SceneNode3D]:
    if not verified_pois:
        return []
    items: Iterable[Any]
    if hasattr(verified_pois, "devices") and isinstance(getattr(verified_pois, "devices"), dict):
        items = verified_pois.devices.values()
    elif isinstance(verified_pois, dict):
        items = verified_pois.values()
    elif isinstance(verified_pois, (list, tuple)):
        items = verified_pois
    else:
        return []
    out: List[SceneNode3D] = []
    for item in items:
        node = _device_to_scene_node(item)
        if node is not None:
            out.append(node)
    return out


class SceneGraph3DStore:
    """Thread-safe atomic JSON + NPZ store for 3D scene graph nodes and embeddings."""

    def __init__(self, scene_dir: Path | str) -> None:
        self.scene_dir = Path(scene_dir)
        self.json_path = self.scene_dir / "scene_graph_3d.json"
        self.feats_path = self.scene_dir / "scene_graph_3d_feats.npz"
        self._lock = threading.RLock()
        self.nodes: Dict[str, SceneNode3D] = {}
        self.rooms: Dict[str, RoomRegion3D] = {}
        self._features_by_id: Dict[str, np.ndarray] = {}
        self.features: Optional[np.ndarray] = None
        self.feature_node_ids: List[str] = []
        self._deleted_node_ids: set[str] = set()
        self.active_map_name: str = ""
        self.active_map_revision: str = ""
        if self.json_path.is_file():
            self.load()

    def set_active_map(self, map_name: str, map_revision: str = "") -> None:
        with self._lock:
            self.active_map_name = str(map_name or "").strip()
            self.active_map_revision = str(map_revision or "").strip()

    @staticmethod
    def _is_persistable(node: SceneNode3D) -> bool:
        lc = str(getattr(node, "lifecycle_state", "candidate") or "candidate").lower()
        if lc == "deleted":
            return False
        if lc == "tentative" and not node.promoted_poi_id and not getattr(node, "manual_locked", False) and int(node.seen_count) < 2:
            return False
        return True

    def _rebuild_feature_matrix_locked(self, node_ids: Optional[Iterable[str]] = None) -> None:
        valid_ids: List[str] = []
        vecs: List[np.ndarray] = []
        target_dim: Optional[int] = None
        items = [(nid, self.nodes[nid]) for nid in node_ids if nid in self.nodes] if node_ids is not None else list(self.nodes.items())
        for nid, node in items:
            vec = self._features_by_id.get(nid)
            if vec is None:
                node.feature_index = -1
                continue
            if target_dim is None:
                target_dim = int(vec.shape[0])
            if int(vec.shape[0]) != target_dim:
                node.feature_index = -1
                continue
            node.feature_index = len(valid_ids)
            valid_ids.append(nid)
            vecs.append(vec)
        if vecs:
            self.features = np.stack(vecs, axis=0).astype(np.float32)
            self.feature_node_ids = valid_ids
        else:
            self.features = np.zeros((0, 0), dtype=np.float32)
            self.feature_node_ids = []

    def load(self) -> None:
        with self._lock:
            self.nodes.clear()
            self.rooms.clear()
            self._features_by_id.clear()
            self._deleted_node_ids.clear()
            self.features = None
            self.feature_node_ids = []

            if not self.json_path.is_file():
                return

            raw = json.loads(self.json_path.read_text(encoding="utf-8"))
            self._deleted_node_ids = {str(x).strip() for x in (raw.get("deleted_node_ids") or []) if str(x or "").strip()}
            raw_rooms = raw.get("rooms") or {}
            if isinstance(raw_rooms, dict):
                for rid, rdata in raw_rooms.items():
                    if isinstance(rdata, dict):
                        rdata = dict(rdata)
                        rdata.setdefault("room_id", str(rid))
                        r = RoomRegion3D.from_dict(rdata)
                        if r.room_id:
                            self.rooms[r.room_id] = r
            elif isinstance(raw_rooms, list):
                for rdata in raw_rooms:
                    if isinstance(rdata, dict):
                        r = RoomRegion3D.from_dict(rdata)
                        if r.room_id:
                            self.rooms[r.room_id] = r

            raw_nodes = raw.get("nodes") or []
            if isinstance(raw_nodes, dict):
                raw_iter = [
                    {**ndata, "node_id": ndata.get("node_id") or nid}
                    for nid, ndata in raw_nodes.items()
                    if isinstance(ndata, dict)
                ]
            elif isinstance(raw_nodes, list):
                raw_iter = [ndata for ndata in raw_nodes if isinstance(ndata, dict)]
            else:
                raw_iter = []
            for ndata in raw_iter:
                node = SceneNode3D.from_dict(ndata)
                if node.node_id:
                    self.nodes[node.node_id] = node

            if self.feats_path.is_file():
                with np.load(self.feats_path, allow_pickle=False) as data:
                    feats = np.asarray(data["features"], dtype=np.float32)
                    nids = [str(x) for x in data["node_ids"].tolist()]
                self.features = feats
                self.feature_node_ids = nids
                for idx, nid in enumerate(nids):
                    if idx < feats.shape[0] and nid in self.nodes:
                        norm_v = _l2_normalize_vec(feats[idx])
                        if norm_v is not None:
                            self._features_by_id[nid] = norm_v
                            self.nodes[nid].feature_index = idx
            self._rebuild_feature_matrix_locked()

    def save(self) -> None:
        with self._lock:
            self.scene_dir.mkdir(parents=True, exist_ok=True)
            persist_nodes = [n for n in self.nodes.values() if self._is_persistable(n)]
            self._rebuild_feature_matrix_locked([n.node_id for n in persist_nodes])

            tmp_feats = self.scene_dir / f".scene_graph_3d_feats.{os.getpid()}.{threading.get_ident()}.tmp.npz"
            feats_arr = self.features if self.features is not None else np.zeros((0, 0), dtype=np.float32)
            nids_arr = np.asarray(self.feature_node_ids, dtype=np.str_)
            with tmp_feats.open("wb") as fh:
                np.savez(fh, features=feats_arr, node_ids=nids_arr)
                fh.flush()
                os.fsync(fh.fileno())
            os.replace(tmp_feats, self.feats_path)

            payload = {
                "version": 1,
                "updated_at": time.time(),
                "deleted_node_ids": sorted(self._deleted_node_ids),
                "rooms": {rid: r.to_dict() for rid, r in self.rooms.items()},
                "nodes": [n.to_dict() for n in persist_nodes],
            }
            tmp_json = self.scene_dir / f".scene_graph_3d.{os.getpid()}.{threading.get_ident()}.tmp.json"
            with tmp_json.open("w", encoding="utf-8") as fh:
                json.dump(payload, fh, ensure_ascii=False, indent=2)
                fh.flush()
                os.fsync(fh.fileno())
            os.replace(tmp_json, self.json_path)

    def upsert_node(
        self,
        node: SceneNode3D,
        feature_vec: Optional[Any] = None,
        *,
        auto_save: bool = False,
    ) -> SceneNode3D:
        with self._lock:
            self.nodes[node.node_id] = node
            norm_v = _l2_normalize_vec(feature_vec)
            if norm_v is not None:
                self._features_by_id[node.node_id] = norm_v
            self._rebuild_feature_matrix_locked()
            if auto_save:
                self.save()
            return node

    def sync_from_fusion(self, fusion: Any, *, save: bool = True) -> int:
        """Synchronize all global/local fused nodes and features from SceneGraph3DFusion."""
        with self._lock:
            merged: Dict[str, SceneNode3D] = {}
            merged.update(getattr(fusion, "global_nodes", {}) or {})
            merged.update(getattr(fusion, "local_working_nodes", {}) or {})
            synced = 0
            for nid, node in merged.items():
                if nid in self._deleted_node_ids:
                    continue
                self.nodes[nid] = node
                synced += 1
                if hasattr(fusion, "get_feature"):
                    vec = fusion.get_feature(nid)
                    norm_v = _l2_normalize_vec(vec)
                    if norm_v is not None:
                        self._features_by_id[nid] = norm_v
            self._rebuild_feature_matrix_locked()
            if save:
                self.save()
            return synced

    def get_feature(self, node_id: str) -> Optional[np.ndarray]:
        with self._lock:
            vec = self._features_by_id.get(str(node_id))
            return vec.copy() if vec is not None else None

    def promote_to_poi(self, node_id: str, *, poi_id: str = "") -> Optional[SceneNode3D]:
        with self._lock:
            node = self.nodes.get(str(node_id))
            if node is None:
                return None
            node.node_kind = "verified_poi"
            node.lifecycle_state = "promoted"
            node.manual_locked = True
            node.promoted_poi_id = str(poi_id or node.promoted_poi_id or node.node_id)
            node.updated_at = time.time()
            self.save()
            return node

    def update_node_manual_pose(
        self,
        node_id: str,
        center_xyz: List[float],
        *,
        bbox_3d_min: Optional[List[float]] = None,
        bbox_3d_max: Optional[List[float]] = None,
        auto_save: bool = True,
    ) -> Optional[SceneNode3D]:
        with self._lock:
            node = self.nodes.get(str(node_id))
            if node is None:
                return None
            node.center_xyz = [float(center_xyz[0]), float(center_xyz[1]), float(center_xyz[2])]
            if bbox_3d_min is not None:
                node.bbox_3d_min = [float(bbox_3d_min[0]), float(bbox_3d_min[1]), float(bbox_3d_min[2])]
            if bbox_3d_max is not None:
                node.bbox_3d_max = [float(bbox_3d_max[0]), float(bbox_3d_max[1]), float(bbox_3d_max[2])]
            node.manual_locked = True
            node.updated_at = time.time()
            if auto_save:
                self.save()
            return node

    def import_legacy_discovered_objects(
        self,
        items: List[Dict[str, Any]],
        *,
        fusion: Any = None,
        map_name: str = "",
        nav_grid: Any = None,
        scene_graph: Any = None,
        save: bool = False,
    ) -> int:
        """Read-only migration helper from legacy discovered_objects.json list."""
        count = 0
        for item in items or []:
            if not isinstance(item, dict):
                continue
            oid = str(item.get("id") or item.get("node_id") or "").strip()
            lbl = str(item.get("label") or "").strip()
            if not oid or not lbl or oid in self._deleted_node_ids:
                continue
            wx = float(item.get("world_x", 0.0) or 0.0)
            wy = float(item.get("world_y", 0.0) or 0.0)
            wz = float(item.get("world_z", 0.85) or 0.85)
            eff_map = str(item.get("map_name") or map_name or self.active_map_name or "").strip()
            if fusion is not None:
                fusion.ingest_observation(
                    label=lbl,
                    center_xyz=[wx, wy, wz],
                    bbox_3d_min=[wx - 0.25, wy - 0.25, max(0.0, wz - 0.35)],
                    bbox_3d_max=[wx + 0.25, wy + 0.25, wz + 0.35],
                    aliases=[str(a) for a in (item.get("color_cn"), item.get("canonical_label")) if str(a or "").strip()],
                    room_id=str(item.get("promoted_room_id") or item.get("room_id") or "").strip(),
                    map_name=eff_map,
                    confidence=float(item.get("confidence", 0.7) or 0.7),
                    geometry_source=str(item.get("geometry_source") or "estimate"),
                    nav_grid=nav_grid,
                    scene_graph=scene_graph,
                    node_id_hint=oid,
                    display_name=(
                        f"{item.get('color_cn') or ''}{lbl}"
                        if item.get("color_cn") and str(item.get("color_cn")) not in lbl
                        else lbl
                    ),
                    promoted_poi_id=str(item.get("promoted_poi_id") or ""),
                    seen_count_override=int(item.get("seen_count", 1) or 1),
                )
            count += 1
        if fusion is not None and count:
            self.sync_from_fusion(fusion, save=save)
        return count

    def _collect_nodes_locked(
        self,
        *,
        room_id: str = "",
        node_kind: str = "all",
        verified_pois: Any = None,
        map_name: str = "",
    ) -> List[SceneNode3D]:
        kind_filter = str(node_kind or "all").strip().lower()
        room_filter = str(room_id or "").strip()
        eff_map = str(map_name or self.active_map_name or "").strip()

        by_id: Dict[str, SceneNode3D] = {}
        promoted_poi_ids = set()
        for nid, node in self.nodes.items():
            if eff_map and node.map_name and node.map_name != eff_map and str(node.node_kind).lower() != "verified_poi":
                continue
            by_id[nid] = node
            if node.promoted_poi_id:
                promoted_poi_ids.add(node.promoted_poi_id)

        for vnode in _iter_verified_pois(verified_pois):
            if vnode.node_id in by_id or vnode.promoted_poi_id in promoted_poi_ids:
                continue
            by_id[vnode.node_id] = vnode

        out: List[SceneNode3D] = []
        for node in by_id.values():
            if room_filter and str(node.room_id) != room_filter:
                continue
            if kind_filter not in ("", "all") and str(node.node_kind).lower() != kind_filter:
                continue
            out.append(node)
        return out

    def list_nodes(
        self,
        room_id: str = "",
        node_kind: str = "all",
        verified_pois: Any = None,
    ) -> List[Dict[str, Any]]:
        with self._lock:
            nodes = self._collect_nodes_locked(
                room_id=room_id,
                node_kind=node_kind,
                verified_pois=verified_pois,
            )
            return [n.to_dict() for n in nodes]

    @staticmethod
    def _encode_query_vec(query_text: str, text_encoder_fn: Optional[Callable[..., Any]]) -> Optional[np.ndarray]:
        if text_encoder_fn is None or not str(query_text or "").strip():
            return None
        try:
            try:
                raw = text_encoder_fn([query_text])
            except TypeError:
                raw = text_encoder_fn(query_text)
            if isinstance(raw, dict):
                raw = raw.get("embeddings") or raw.get("embedding")
            if raw is None:
                return None
            arr = np.asarray(raw, dtype=np.float32)
            if arr.ndim == 2 and arr.shape[0] >= 1:
                arr = arr[0]
            return _l2_normalize_vec(arr)
        except Exception:
            return None

    def query(
        self,
        query_text: str,
        *,
        room_id: str = "",
        node_kind: str = "all",
        top_k: int = 5,
        verified_pois: Any = None,
        text_encoder_fn: Optional[Callable[..., Any]] = None,
    ) -> List[Dict[str, Any]]:
        """Hybrid MobileCLIP2 cosine + lexical/synonym/alias/room query over 3D & verified POI nodes."""
        q_clean = normalize_text(query_text)
        with self._lock:
            candidates = self._collect_nodes_locked(
                room_id=room_id,
                node_kind=node_kind,
                verified_pois=verified_pois,
            )
            if not candidates:
                return []

            if not q_clean:
                ranked = sorted(
                    candidates,
                    key=lambda n: (1 if n.node_kind == "verified_poi" else 0, n.confidence, n.seen_count),
                    reverse=True,
                )
                return [n.to_dict() for n in ranked[: max(1, int(top_k))]]

            q_vec = self._encode_query_vec(query_text, text_encoder_fn)

            # Check if query explicitly mentions a known room_id or room name
            mentioned_room_ids = set()
            for r in self.rooms.values():
                if r.room_id and r.room_id.lower() in q_clean:
                    mentioned_room_ids.add(r.room_id)
                elif r.name and r.name.lower() in q_clean:
                    mentioned_room_ids.add(r.room_id)
            for n in candidates:
                if n.room_id and n.room_id.lower() in q_clean:
                    mentioned_room_ids.add(n.room_id)

            scored: List[Tuple[float, float, int, Dict[str, Any]]] = []
            for node in candidates:
                lex_score = max(
                    label_similarity(q_clean, node.label, None, node.aliases),
                    label_similarity(q_clean, node.display_name, None, node.aliases),
                )
                if node.node_id and node.node_id.lower() == q_clean:
                    lex_score = 1.0
                if node.room_id and node.room_id in mentioned_room_ids and lex_score > 0.0:
                    lex_score = min(1.0, lex_score + 0.08)

                clip_score = 0.0
                has_clip = False
                feat = self._features_by_id.get(node.node_id)
                if q_vec is not None and feat is not None and q_vec.shape == feat.shape:
                    clip_score = max(0.0, float(np.dot(q_vec, feat)))
                    has_clip = True

                if has_clip:
                    score = 0.55 * clip_score + 0.45 * lex_score
                    if lex_score >= 0.80:
                        score = max(score, 0.75 * lex_score + 0.25 * clip_score)
                else:
                    score = lex_score

                if node.room_id and node.room_id in mentioned_room_ids and score > 0.0:
                    score = min(1.0, score + 0.06)

                if score <= 0.0 or (not lex_score and clip_score < 0.18):
                    continue

                item = node.to_dict()
                item["score"] = round(float(score), 4)
                item["clip_score"] = round(float(clip_score), 4)
                item["lexical_score"] = round(float(lex_score), 4)
                poi_tie = 1 if node.node_kind == "verified_poi" else 0
                scored.append((float(score), float(node.confidence), poi_tie, item))

            scored.sort(key=lambda x: (x[0], x[1], x[2]), reverse=True)
            return [entry[3] for entry in scored[: max(1, int(top_k))]]

    def delete_node(
        self,
        node_id: str,
        *,
        allow_verified: bool = False,
        auto_save: bool = True,
    ) -> bool:
        """Delete a stored 3D node (protects verified POIs unless allow_verified=True)."""
        nid = str(node_id or "").strip()
        if not nid:
            return False
        with self._lock:
            node = self.nodes.get(nid)
            if node is None:
                return False
            if not allow_verified and (
                str(node.node_kind).lower() == "verified_poi" or bool(node.promoted_poi_id)
            ):
                return False
            self.nodes.pop(nid, None)
            self._features_by_id.pop(nid, None)
            self._deleted_node_ids.add(nid)
            self._rebuild_feature_matrix_locked()
            if auto_save:
                self.save()
            return True

    def get_deleted_ids(self) -> set[str]:
        with self._lock:
            return set(self._deleted_node_ids)

    def record_tombstones(self, node_ids: Iterable[str], *, auto_save: bool = True) -> int:
        added = 0
        with self._lock:
            for raw in node_ids or ():
                nid = str(raw or "").strip()
                if not nid:
                    continue
                if nid not in self._deleted_node_ids:
                    self._deleted_node_ids.add(nid)
                    added += 1
                if nid in self.nodes and str(self.nodes[nid].node_kind).lower() != "verified_poi" and not self.nodes[nid].promoted_poi_id:
                    self.nodes.pop(nid, None)
                    self._features_by_id.pop(nid, None)
            if added:
                self._rebuild_feature_matrix_locked()
                if auto_save:
                    self.save()
        return added

    def export_discovered_objects(self, map_name: str = "") -> List[Dict[str, Any]]:
        """Export authoritative non-deleted open-vocab candidate nodes in legacy UI dict format."""
        eff_map = str(map_name or self.active_map_name or "").strip()
        out: List[Dict[str, Any]] = []
        with self._lock:
            for nid, node in self.nodes.items():
                if nid in self._deleted_node_ids:
                    continue
                if str(node.node_kind).lower() != "open_vocab_3d":
                    continue
                if eff_map and node.map_name and node.map_name != eff_map:
                    continue
                c = node.center_xyz if len(node.center_xyz) >= 3 else [0.0, 0.0, 0.85]
                out.append(
                    {
                        "id": node.node_id,
                        "label": node.label,
                        "display_name": node.display_name,
                        "room_id": node.room_id,
                        "map_name": node.map_name,
                        "world_x": float(c[0]),
                        "world_y": float(c[1]),
                        "world_z": float(c[2]),
                        "confidence": float(node.confidence),
                        "seen_count": int(node.seen_count),
                        "geometry_source": node.geometry_source,
                        "promoted_poi_id": node.promoted_poi_id,
                        "source_camera": node.source_camera,
                        "lifecycle_state": node.lifecycle_state,
                    }
                )
        return out

    def clear_open_vocab_nodes(
        self,
        *,
        room_id: str = "",
        auto_save: bool = True,
    ) -> int:
        """Remove unpromoted open-vocabulary 3D nodes while preserving verified POIs."""
        room_filter = str(room_id or "").strip()
        with self._lock:
            remove_ids = [
                nid
                for nid, node in self.nodes.items()
                if str(node.node_kind).lower() == "open_vocab_3d"
                and not bool(node.promoted_poi_id)
                and (not room_filter or str(node.room_id) == room_filter)
            ]
            if not remove_ids:
                return 0
            for nid in remove_ids:
                self.nodes.pop(nid, None)
                self._features_by_id.pop(nid, None)
                self._deleted_node_ids.add(nid)
            self._rebuild_feature_matrix_locked()
            if auto_save:
                self.save()
            return len(remove_ids)
