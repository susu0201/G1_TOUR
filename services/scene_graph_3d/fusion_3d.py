"""DualMap-inspired 3D open-vocabulary object fusion (global + local working nodes)."""

from __future__ import annotations

import math
import time
from typing import Any, Dict, Iterable, List, Optional, Set, Tuple
import uuid

import numpy as np

from ._lexicon import canonicalize_label, label_similarity, point_in_polygon
from .models import SceneNode3D
from .standpoint_planner import compute_safe_standpoint


def _l2_normalize(vec: Any) -> Optional[np.ndarray]:
    if vec is None:
        return None
    arr = np.asarray(vec, dtype=np.float32).reshape(-1)
    if arr.size == 0 or not np.all(np.isfinite(arr)):
        return None
    norm = float(np.linalg.norm(arr))
    if norm <= 1e-8:
        return None
    return (arr / norm).astype(np.float32)


def _aabb_iou_3d(
    min_a: List[float],
    max_a: List[float],
    min_b: List[float],
    max_b: List[float],
) -> float:
    ix0 = max(float(min_a[0]), float(min_b[0]))
    iy0 = max(float(min_a[1]), float(min_b[1]))
    iz0 = max(float(min_a[2]), float(min_b[2]))
    ix1 = min(float(max_a[0]), float(max_b[0]))
    iy1 = min(float(max_a[1]), float(max_b[1]))
    iz1 = min(float(max_a[2]), float(max_b[2]))
    if ix1 <= ix0 or iy1 <= iy0 or iz1 <= iz0:
        return 0.0
    inter = (ix1 - ix0) * (iy1 - iy0) * (iz1 - iz0)
    vol_a = max(0.0, float(max_a[0]) - float(min_a[0])) * max(0.0, float(max_a[1]) - float(min_a[1])) * max(
        0.0, float(max_a[2]) - float(min_a[2])
    )
    vol_b = max(0.0, float(max_b[0]) - float(min_b[0])) * max(0.0, float(max_b[1]) - float(min_b[1])) * max(
        0.0, float(max_b[2]) - float(min_b[2])
    )
    union = vol_a + vol_b - inter
    if union <= 1e-9:
        return 0.0
    return float(max(0.0, min(1.0, inter / union)))


def _resolve_room_id(cx: float, cy: float, scene_graph: Any) -> str:
    if scene_graph is None:
        return ""
    rooms_obj = getattr(scene_graph, "rooms", None)
    if rooms_obj is None and isinstance(scene_graph, dict):
        rooms_obj = scene_graph.get("rooms")
    if not rooms_obj:
        return ""

    room_items: Iterable[Tuple[str, Any]]
    if isinstance(rooms_obj, dict):
        room_items = rooms_obj.items()
    elif isinstance(rooms_obj, list):
        room_items = [(str(getattr(r, "room_id", None) or (r.get("room_id") if isinstance(r, dict) else "")), r) for r in rooms_obj]
    else:
        return ""

    # Pass 1: polygon containment
    rooms_list = list(room_items)
    for rid, rnode in rooms_list:
        poly = getattr(rnode, "polygon", None)
        if poly is None and isinstance(rnode, dict):
            poly = rnode.get("polygon")
        if isinstance(poly, list) and len(poly) >= 3 and point_in_polygon(cx, cy, poly):
            return str(rid)

    # Pass 2: nearest room entry_anchor or polygon centroid
    best_rid = ""
    best_dist = math.inf
    for rid, rnode in rooms_list:
        anc = getattr(rnode, "entry_anchor", None)
        if anc is None and isinstance(rnode, dict):
            anc = rnode.get("entry_anchor")
        ax: Optional[float] = None
        ay: Optional[float] = None
        if anc is not None and hasattr(anc, "x") and hasattr(anc, "y"):
            ax, ay = float(anc.x), float(anc.y)
        elif isinstance(anc, dict) and ("x" in anc or "y" in anc):
            ax, ay = float(anc.get("x", 0.0)), float(anc.get("y", 0.0))
        else:
            poly = getattr(rnode, "polygon", None)
            if poly is None and isinstance(rnode, dict):
                poly = rnode.get("polygon")
            if isinstance(poly, list) and poly:
                ax = sum(float(p[0]) for p in poly) / float(len(poly))
                ay = sum(float(p[1]) for p in poly) / float(len(poly))
        if ax is not None and ay is not None:
            d = math.hypot(cx - ax, cy - ay)
            if d < best_dist:
                best_dist = d
                best_rid = str(rid)
    return best_rid


def _merge_aliases(existing: List[str], new_items: List[str], primary_label: str) -> List[str]:
    seen: Set[str] = set()
    out: List[str] = []
    primary_norm = primary_label.strip().lower()
    for item in list(existing) + list(new_items):
        clean = str(item or "").strip()
        if not clean:
            continue
        key = clean.lower()
        if key == primary_norm or key in seen:
            continue
        seen.add(key)
        out.append(clean)
    return out


def _encoders_compatible(enc_a: str, ver_a: str, enc_b: str, ver_b: str) -> bool:
    ea, eb = str(enc_a or "").strip(), str(enc_b or "").strip()
    va, vb = str(ver_a or "").strip(), str(ver_b or "").strip()
    if ea and eb and ea != eb:
        return False
    if va and vb and va != vb:
        return False
    return True


def _map_compatible(node: SceneNode3D, *, map_name: str = "", map_id: str = "", map_revision: str = "") -> bool:
    mn, mi, mr = str(map_name or "").strip(), str(map_id or "").strip(), str(map_revision or "").strip()
    if mn and node.map_name and mn != node.map_name:
        return False
    if mi and node.map_id and mi != node.map_id:
        return False
    if mr and node.map_revision and mr != node.map_revision:
        return False
    return True


class SceneGraph3DFusion:
    """DualMap-style 3D semantic fusion over local working nodes and global map nodes."""

    def __init__(
        self,
        merge_dist_m: float = 1.4,
        iou_weight: float = 0.55,
        clip_weight: float = 0.45,
        merge_threshold: float = 0.48,
        max_update_step_m: float = 0.35,
    ) -> None:
        self.merge_dist_m = max(0.1, float(merge_dist_m))
        self.iou_weight = float(iou_weight)
        self.clip_weight = float(clip_weight)
        self.merge_threshold = float(merge_threshold)
        self.max_update_step_m = max(0.05, float(max_update_step_m))
        self.global_nodes: Dict[str, SceneNode3D] = {}
        self.local_working_nodes: Dict[str, SceneNode3D] = {}
        self._node_features: Dict[str, np.ndarray] = {}
        self._explicit_bbox_ids: Set[str] = set()

    def hydrate(
        self,
        nodes: Iterable[SceneNode3D],
        features_by_id: Optional[Dict[str, Any]] = None,
    ) -> None:
        """Load persisted global nodes and feature vectors into fusion state."""
        for node in nodes:
            if str(getattr(node, "lifecycle_state", "")) == "deleted":
                continue
            self.global_nodes[node.node_id] = node
            if any(abs(a - b) > 1e-4 for a, b in zip(node.bbox_3d_min, node.bbox_3d_max)):
                self._explicit_bbox_ids.add(node.node_id)
        if features_by_id:
            for nid, vec in features_by_id.items():
                norm_vec = _l2_normalize(vec)
                if norm_vec is not None:
                    self._node_features[str(nid)] = norm_vec

    def remove_node(self, node_id: str) -> bool:
        nid = str(node_id or "").strip()
        removed = (nid in self.global_nodes) or (nid in self.local_working_nodes)
        self.global_nodes.pop(nid, None)
        self.local_working_nodes.pop(nid, None)
        self._node_features.pop(nid, None)
        self._explicit_bbox_ids.discard(nid)
        return removed

    def get_feature(self, node_id: str) -> Optional[np.ndarray]:
        return self._node_features.get(str(node_id))

    def clear_local(self) -> None:
        self.local_working_nodes.clear()

    def _candidate_nodes(self) -> List[SceneNode3D]:
        merged: Dict[str, SceneNode3D] = dict(self.global_nodes)
        merged.update(self.local_working_nodes)
        return [n for n in merged.values() if str(getattr(n, "lifecycle_state", "")) != "deleted"]

    def _score_with_reason(
        self,
        *,
        label: str,
        aliases: List[str],
        center_xyz: List[float],
        obs_min: List[float],
        obs_max: List[float],
        obs_has_bbox: bool,
        obs_feat: Optional[np.ndarray],
        node: SceneNode3D,
        map_name: str = "",
        map_id: str = "",
        map_revision: str = "",
        feature_encoder: str = "",
        feature_version: str = "",
    ) -> Tuple[float, str]:
        if not _map_compatible(node, map_name=map_name, map_id=map_id, map_revision=map_revision):
            return 0.0, "map_mismatch"
        dist_3d = math.sqrt(
            (center_xyz[0] - node.center_xyz[0]) ** 2
            + (center_xyz[1] - node.center_xyz[1]) ** 2
            + (center_xyz[2] - node.center_xyz[2]) ** 2
        )
        if dist_3d > self.merge_dist_m:
            return 0.0, "too_far"

        node_has_bbox = node.node_id in self._explicit_bbox_ids
        iou_3d = _aabb_iou_3d(obs_min, obs_max, node.bbox_3d_min, node.bbox_3d_max) if (obs_has_bbox and node_has_bbox) else 0.0

        node_feat = self._node_features.get(node.node_id)
        cos_sim: Optional[float] = None
        if (
            obs_feat is not None
            and node_feat is not None
            and obs_feat.shape == node_feat.shape
            and _encoders_compatible(feature_encoder, feature_version, node.feature_encoder, node.feature_version)
        ):
            cos_sim = max(0.0, float(np.dot(obs_feat, node_feat)))

        lbl_sim = label_similarity(label, node.label, aliases, node.aliases)

        if obs_has_bbox and node_has_bbox:
            if cos_sim is not None:
                return self.iou_weight * iou_3d + self.clip_weight * cos_sim, "bbox_iou+clip"
            return self.iou_weight * iou_3d + self.clip_weight * lbl_sim, "bbox_iou+label"

        dist_sim = max(0.0, 1.0 - dist_3d / self.merge_dist_m)
        if cos_sim is not None:
            if cos_sim < 0.50 and lbl_sim < 0.70:
                return 0.0, "low_clip_and_label"
            return self.iou_weight * dist_sim + self.clip_weight * cos_sim, "dist+clip"

        if lbl_sim < 0.70:
            return 0.0, "low_label_sim"
        return self.iou_weight * dist_sim + self.clip_weight * lbl_sim, "dist+label"

    def _match_score(
        self,
        *,
        label: str,
        aliases: List[str],
        center_xyz: List[float],
        obs_min: List[float],
        obs_max: List[float],
        obs_has_bbox: bool,
        obs_feat: Optional[np.ndarray],
        node: SceneNode3D,
    ) -> float:
        return self._score_with_reason(
            label=label, aliases=aliases, center_xyz=center_xyz,
            obs_min=obs_min, obs_max=obs_max, obs_has_bbox=obs_has_bbox,
            obs_feat=obs_feat, node=node,
        )[0]

    def ingest_observation(
        self,
        label: str,
        center_xyz: List[float],
        bbox_3d_min: Optional[List[float]] = None,
        bbox_3d_max: Optional[List[float]] = None,
        feature_vec: Optional[Any] = None,
        aliases: Optional[List[str]] = None,
        room_id: str = "",
        map_name: str = "",
        confidence: float = 0.7,
        geometry_source: str = "rgbd_depth",
        thumbnail_path: str = "",
        nav_grid: Any = None,
        scene_graph: Any = None,
        *,
        scene_id: str = "",
        map_id: str = "",
        map_revision: str = "",
        canonical_label: str = "",
        source_camera: str = "",
        observation_pose: Optional[List[float]] = None,
        feature_encoder: str = "",
        feature_version: str = "",
        node_id_hint: str = "",
        display_name: str = "",
        promoted_poi_id: str = "",
        seen_count_override: Optional[int] = None,
        confidence_threshold: float = 0.55,
    ) -> SceneNode3D:
        """Fuse a 3D observation into an existing matching node or create a new SceneNode3D."""
        clean_label = str(label or "").strip() or "object"
        obs_center = [float(center_xyz[0]), float(center_xyz[1]), float(center_xyz[2])]
        obs_has_bbox = bbox_3d_min is not None and bbox_3d_max is not None
        if obs_has_bbox:
            raw_min = [float(bbox_3d_min[0]), float(bbox_3d_min[1]), float(bbox_3d_min[2])]  # type: ignore[index]
            raw_max = [float(bbox_3d_max[0]), float(bbox_3d_max[1]), float(bbox_3d_max[2])]  # type: ignore[index]
            obs_min = [min(a, b) for a, b in zip(raw_min, raw_max)]
            obs_max = [max(a, b) for a, b in zip(raw_min, raw_max)]
        else:
            obs_min = [obs_center[0] - 0.20, obs_center[1] - 0.20, obs_center[2] - 0.20]
            obs_max = [obs_center[0] + 0.20, obs_center[1] + 0.20, obs_center[2] + 0.20]

        obs_feat = _l2_normalize(feature_vec)
        obs_aliases = list(aliases or [])
        canon_lbl = str(canonical_label or "").strip() or canonicalize_label(clean_label)
        if canon_lbl and canon_lbl.lower() != clean_label.lower():
            obs_aliases.append(canon_lbl)

        best_node: Optional[SceneNode3D] = None
        best_score = -1.0
        best_reason = "new_node"
        hint_id = str(node_id_hint or "").strip()
        if hint_id:
            cand_by_id = self.local_working_nodes.get(hint_id) or self.global_nodes.get(hint_id)
            if cand_by_id is not None and _map_compatible(cand_by_id, map_name=map_name, map_id=map_id, map_revision=map_revision):
                best_node = cand_by_id
                best_reason = "id_hint"
        if best_node is None:
            for cand in self._candidate_nodes():
                score, rtag = self._score_with_reason(
                    label=clean_label,
                    aliases=obs_aliases,
                    center_xyz=obs_center,
                    obs_min=obs_min,
                    obs_max=obs_max,
                    obs_has_bbox=obs_has_bbox,
                    obs_feat=obs_feat,
                    node=cand,
                    map_name=map_name,
                    map_id=map_id,
                    map_revision=map_revision,
                    feature_encoder=feature_encoder,
                    feature_version=feature_version,
                )
                if score >= self.merge_threshold and score > best_score:
                    best_score = score
                    best_node = cand
                    best_reason = rtag

        now = time.time()
        eff_disp = str(display_name or "").strip() or clean_label
        if best_node is not None:
            node = best_node
            node.seen_count = max(int(node.seen_count) + 1, int(seen_count_override or 0))
            node.last_seen = now
            alpha = 1.0 / float(min(node.seen_count, 5))
            pose_locked = bool(
                getattr(node, "manual_locked", False)
                or str(node.node_kind).lower() == "verified_poi"
                or bool(node.promoted_poi_id)
            )
            if not pose_locked:
                raw_dx = [alpha * (float(new) - float(old)) for old, new in zip(node.center_xyz, obs_center)]
                dnorm = math.sqrt(sum(d * d for d in raw_dx))
                if node.seen_count >= 2 and dnorm > self.max_update_step_m:
                    scale = self.max_update_step_m / dnorm
                    raw_dx = [d * scale for d in raw_dx]
                node.center_xyz = [float(old) + d for old, d in zip(node.center_xyz, raw_dx)]
                if obs_has_bbox:
                    if node.node_id in self._explicit_bbox_ids:
                        new_min = [(1.0 - alpha) * float(old) + alpha * float(new) for old, new in zip(node.bbox_3d_min, obs_min)]
                        new_max = [(1.0 - alpha) * float(old) + alpha * float(new) for old, new in zip(node.bbox_3d_max, obs_max)]
                        node.bbox_3d_min = [min(lo, c) for lo, c in zip(new_min, node.center_xyz)]
                        node.bbox_3d_max = [max(hi, c) for hi, c in zip(new_max, node.center_xyz)]
                    else:
                        node.bbox_3d_min = list(obs_min)
                        node.bbox_3d_max = list(obs_max)
                        self._explicit_bbox_ids.add(node.node_id)

            if obs_feat is not None:
                prev_feat = self._node_features.get(node.node_id)
                if prev_feat is None:
                    self._node_features[node.node_id] = obs_feat
                    if feature_encoder:
                        node.feature_encoder = str(feature_encoder)
                    if feature_version:
                        node.feature_version = str(feature_version)
                elif prev_feat.shape == obs_feat.shape and _encoders_compatible(
                    feature_encoder, feature_version, node.feature_encoder, node.feature_version
                ):
                    blended = _l2_normalize((1.0 - alpha) * prev_feat + alpha * obs_feat)
                    if blended is not None:
                        self._node_features[node.node_id] = blended
                    if feature_encoder and not node.feature_encoder:
                        node.feature_encoder = str(feature_encoder)
                    if feature_version and not node.feature_version:
                        node.feature_version = str(feature_version)

            node.confidence = float((1.0 - alpha) * float(node.confidence) + alpha * float(confidence))
            node.aliases = _merge_aliases(node.aliases, [clean_label] + obs_aliases, node.label)
            if scene_id:
                node.scene_id = str(scene_id)
            if room_id:
                node.room_id = str(room_id)
            if map_name:
                node.map_name = str(map_name)
            if map_id:
                node.map_id = str(map_id)
            if map_revision:
                node.map_revision = str(map_revision)
            if canonical_label:
                node.canonical_label = str(canonical_label)
            if source_camera:
                node.source_camera = str(source_camera)
            if observation_pose:
                node.observation_pose = [float(v) for v in observation_pose[:4]]
            if not pose_locked and geometry_source:
                node.geometry_source = str(geometry_source)
            if thumbnail_path:
                node.thumbnail_path = str(thumbnail_path)
            if promoted_poi_id and not node.promoted_poi_id:
                node.promoted_poi_id = str(promoted_poi_id)
                node.node_kind = "verified_poi"
                node.lifecycle_state = "promoted"
            elif node.node_kind != "verified_poi" and not node.promoted_poi_id:
                if node.seen_count >= 2 or float(node.confidence) >= confidence_threshold:
                    node.lifecycle_state = "candidate"
            node.association_reason = best_reason
            node.updated_at = now
        else:
            node_id = hint_id or f"ov3d_{uuid.uuid4().hex[:10]}"
            init_seen = max(1, int(seen_count_override or 1))
            eff_prom = str(promoted_poi_id or "").strip()
            init_lc = "promoted" if eff_prom else ("candidate" if (init_seen >= 2 or float(confidence) >= confidence_threshold) else "tentative")
            node = SceneNode3D(
                node_id=node_id,
                node_kind="verified_poi" if eff_prom else "open_vocab_3d",
                label=clean_label,
                display_name=eff_disp,
                canonical_label=canon_lbl or clean_label,
                aliases=_merge_aliases([], obs_aliases, clean_label),
                scene_id=str(scene_id or ""),
                room_id=str(room_id or ""),
                map_name=str(map_name or ""),
                map_id=str(map_id or map_name or ""),
                map_revision=str(map_revision or ""),
                center_xyz=obs_center,
                bbox_3d_min=obs_min,
                bbox_3d_max=obs_max,
                safe_standpoint={},
                geometry_source=str(geometry_source or "rgbd_depth"),
                confidence=float(confidence),
                seen_count=init_seen,
                feature_index=-1,
                feature_encoder=str(feature_encoder or ""),
                feature_version=str(feature_version or ""),
                thumbnail_path=str(thumbnail_path or ""),
                promoted_poi_id=eff_prom,
                source_camera=str(source_camera or ""),
                observation_pose=[float(v) for v in (observation_pose or [])[:4]],
                association_reason="new_node",
                lifecycle_state=init_lc,
                first_seen=now,
                last_seen=now,
                updated_at=now,
            )
            if obs_has_bbox:
                self._explicit_bbox_ids.add(node_id)
            if obs_feat is not None:
                self._node_features[node_id] = obs_feat

        if not node.room_id and scene_graph is not None:
            node.room_id = _resolve_room_id(node.center_xyz[0], node.center_xyz[1], scene_graph)

        if not (getattr(node, "manual_locked", False) and node.safe_standpoint):
            bbox_xy = [node.bbox_3d_min[0], node.bbox_3d_min[1], node.bbox_3d_max[0], node.bbox_3d_max[1]]
            node.safe_standpoint = compute_safe_standpoint(
                node.center_xyz[:2],
                bbox_xy=bbox_xy,
                nav_grid=nav_grid,
            )

        self.local_working_nodes[node.node_id] = node
        self.global_nodes[node.node_id] = node
        return node
