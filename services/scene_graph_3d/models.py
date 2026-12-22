"""Data models for the persistent 3D open-vocabulary scene graph."""

from __future__ import annotations

from dataclasses import dataclass, field
import time
from typing import Any, Dict, List


def _to_vec3(raw: Any, default: Optional[List[float]] = None) -> List[float]:
    fallback = list(default) if default is not None else [0.0, 0.0, 0.0]
    if isinstance(raw, (list, tuple)) and len(raw) >= 3:
        return [float(raw[0]), float(raw[1]), float(raw[2])]
    if isinstance(raw, (list, tuple)) and len(raw) == 2:
        return [float(raw[0]), float(raw[1]), float(fallback[2])]
    return fallback


from typing import Optional  # noqa: E402


@dataclass
class SceneNode3D:
    """Persistent 3D semantic node (verified POI or open-vocabulary 3D observation)."""

    node_id: str
    node_kind: str = "open_vocab_3d"  # "verified_poi" | "open_vocab_3d"
    label: str = ""
    display_name: str = ""
    canonical_label: str = ""
    aliases: List[str] = field(default_factory=list)
    scene_id: str = ""
    room_id: str = ""
    map_name: str = ""
    map_id: str = ""
    map_revision: str = ""
    center_xyz: List[float] = field(default_factory=lambda: [0.0, 0.0, 0.0])
    bbox_3d_min: List[float] = field(default_factory=lambda: [0.0, 0.0, 0.0])
    bbox_3d_max: List[float] = field(default_factory=lambda: [0.0, 0.0, 0.0])
    safe_standpoint: Dict[str, Any] = field(default_factory=dict)
    geometry_source: str = "rgbd_depth"
    confidence: float = 0.7
    seen_count: int = 1
    feature_index: int = -1
    feature_encoder: str = ""
    feature_version: str = ""
    thumbnail_path: str = ""
    promoted_poi_id: str = ""
    source_camera: str = ""
    observation_pose: List[float] = field(default_factory=list)
    association_reason: str = ""
    lifecycle_state: str = "candidate"  # "tentative" | "candidate" | "promoted" | "deleted"
    manual_locked: bool = False
    first_seen: float = 0.0
    last_seen: float = 0.0
    updated_at: float = field(default_factory=time.time)

    def __post_init__(self) -> None:
        if self.first_seen <= 0.0:
            self.first_seen = float(self.updated_at or time.time())
        if self.last_seen <= 0.0:
            self.last_seen = float(self.updated_at or self.first_seen)
        if not self.canonical_label:
            self.canonical_label = str(self.label or "")

    def to_dict(self) -> Dict[str, Any]:
        return {
            "node_id": str(self.node_id),
            "node_kind": str(self.node_kind),
            "label": str(self.label),
            "display_name": str(self.display_name or self.label),
            "canonical_label": str(self.canonical_label or self.label),
            "aliases": [str(a) for a in self.aliases],
            "scene_id": str(self.scene_id),
            "room_id": str(self.room_id),
            "map_name": str(self.map_name),
            "map_id": str(self.map_id or self.map_name),
            "map_revision": str(self.map_revision),
            "center_xyz": [round(float(v), 4) for v in _to_vec3(self.center_xyz)],
            "bbox_3d_min": [round(float(v), 4) for v in _to_vec3(self.bbox_3d_min)],
            "bbox_3d_max": [round(float(v), 4) for v in _to_vec3(self.bbox_3d_max)],
            "safe_standpoint": dict(self.safe_standpoint or {}),
            "geometry_source": str(self.geometry_source),
            "confidence": round(float(self.confidence), 4),
            "seen_count": int(self.seen_count),
            "feature_index": int(self.feature_index),
            "feature_encoder": str(self.feature_encoder),
            "feature_version": str(self.feature_version),
            "thumbnail_path": str(self.thumbnail_path),
            "promoted_poi_id": str(self.promoted_poi_id),
            "source_camera": str(self.source_camera),
            "observation_pose": [round(float(v), 4) for v in (self.observation_pose or [])[:4]],
            "association_reason": str(self.association_reason),
            "lifecycle_state": str(self.lifecycle_state or "candidate"),
            "manual_locked": bool(self.manual_locked),
            "first_seen": float(self.first_seen),
            "last_seen": float(self.last_seen),
            "updated_at": float(self.updated_at),
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "SceneNode3D":
        raw_sp = data.get("safe_standpoint")
        safe_sp: Dict[str, Any] = {}
        if isinstance(raw_sp, dict) and ("x" in raw_sp or "y" in raw_sp):
            safe_sp = {
                "x": float(raw_sp.get("x", 0.0)),
                "y": float(raw_sp.get("y", 0.0)),
                "yaw": float(raw_sp.get("yaw", 0.0)),
                "clearance_m": float(raw_sp.get("clearance_m", 0.0)),
            }
        raw_aliases = data.get("aliases") or []
        aliases = [str(a) for a in raw_aliases if str(a or "").strip()]
        label = str(data.get("label") or "")
        display_name = str(data.get("display_name") or label)
        upd = float(data.get("updated_at", time.time()))
        raw_obs_pose = data.get("observation_pose") or []
        obs_pose = [float(v) for v in raw_obs_pose[:4]] if isinstance(raw_obs_pose, (list, tuple)) else []
        promoted = str(data.get("promoted_poi_id") or "")
        default_lc = "promoted" if (promoted or str(data.get("node_kind") or "") == "verified_poi") else "candidate"
        return cls(
            node_id=str(data.get("node_id") or ""),
            node_kind=str(data.get("node_kind") or "open_vocab_3d"),
            label=label,
            display_name=display_name,
            canonical_label=str(data.get("canonical_label") or label),
            aliases=aliases,
            scene_id=str(data.get("scene_id") or ""),
            room_id=str(data.get("room_id") or ""),
            map_name=str(data.get("map_name") or ""),
            map_id=str(data.get("map_id") or data.get("map_name") or ""),
            map_revision=str(data.get("map_revision") or ""),
            center_xyz=_to_vec3(data.get("center_xyz")),
            bbox_3d_min=_to_vec3(data.get("bbox_3d_min")),
            bbox_3d_max=_to_vec3(data.get("bbox_3d_max")),
            safe_standpoint=safe_sp,
            geometry_source=str(data.get("geometry_source") or "rgbd_depth"),
            confidence=float(data.get("confidence", 0.7)),
            seen_count=int(data.get("seen_count", 1)),
            feature_index=int(data.get("feature_index", -1)),
            feature_encoder=str(data.get("feature_encoder") or ""),
            feature_version=str(data.get("feature_version") or ""),
            thumbnail_path=str(data.get("thumbnail_path") or ""),
            promoted_poi_id=promoted,
            source_camera=str(data.get("source_camera") or ""),
            observation_pose=obs_pose,
            association_reason=str(data.get("association_reason") or ""),
            lifecycle_state=str(data.get("lifecycle_state") or default_lc),
            manual_locked=bool(data.get("manual_locked", False)),
            first_seen=float(data.get("first_seen") or upd),
            last_seen=float(data.get("last_seen") or upd),
            updated_at=upd,
        )


@dataclass
class RoomRegion3D:
    """Room boundary region used for spatial room assignment and query filtering."""

    room_id: str
    name: str = ""
    polygon: List[List[float]] = field(default_factory=list)
    entry_anchor: Dict[str, float] = field(default_factory=dict)
    summary: str = ""

    def to_dict(self) -> Dict[str, Any]:
        return {
            "room_id": str(self.room_id),
            "name": str(self.name),
            "polygon": [[float(pt[0]), float(pt[1])] for pt in self.polygon if len(pt) >= 2],
            "entry_anchor": {
                "x": float(self.entry_anchor.get("x", 0.0)),
                "y": float(self.entry_anchor.get("y", 0.0)),
                "yaw": float(self.entry_anchor.get("yaw", 0.0)),
            } if self.entry_anchor else {},
            "summary": str(self.summary),
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "RoomRegion3D":
        raw_poly = data.get("polygon") or []
        poly = [
            [float(pt[0]), float(pt[1])]
            for pt in raw_poly
            if isinstance(pt, (list, tuple)) and len(pt) >= 2
        ]
        raw_anc = data.get("entry_anchor")
        anchor: Dict[str, float] = {}
        if isinstance(raw_anc, dict) and raw_anc:
            anchor = {
                "x": float(raw_anc.get("x", 0.0)),
                "y": float(raw_anc.get("y", 0.0)),
                "yaw": float(raw_anc.get("yaw", 0.0)),
            }
        elif hasattr(raw_anc, "x") and hasattr(raw_anc, "y"):
            anchor = {
                "x": float(getattr(raw_anc, "x", 0.0)),
                "y": float(getattr(raw_anc, "y", 0.0)),
                "yaw": float(getattr(raw_anc, "yaw", 0.0)),
            }
        return cls(
            room_id=str(data.get("room_id") or ""),
            name=str(data.get("name") or data.get("room_id") or ""),
            polygon=poly,
            entry_anchor=anchor,
            summary=str(data.get("summary") or ""),
        )
