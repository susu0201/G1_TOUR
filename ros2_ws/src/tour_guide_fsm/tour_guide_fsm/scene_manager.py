"""Multi-scene configuration manager supporting portable export/import across venues."""

from __future__ import annotations

import io
import json
import os
import re
import shutil
import tempfile
import time
import zipfile
from pathlib import Path
from typing import Any, Dict, List, Optional

import yaml

from .scene_graph import DEFAULT_WORLD_TO_MAP, FloorSceneGraph

_SCENE_ID_RE = re.compile(r"^[a-z0-9][a-z0-9_-]{1,47}$")
BUILTIN_SCENE_ID = "floor_18f"


def _atomic_write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=".scene_", suffix=".tmp", dir=str(path.parent))
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            f.write(text)
        os.replace(tmp_name, path)
    except Exception:
        if os.path.exists(tmp_name):
            os.unlink(tmp_name)
        raise


def _atomic_write_yaml(path: Path, data: Dict[str, Any]) -> None:
    dumped = yaml.safe_dump(data, allow_unicode=True, sort_keys=False, default_flow_style=False)
    _atomic_write_text(path, dumped)


class SceneManager:
    """Manages portable tour scenes under config/scenes/<scene_id>/."""

    def __init__(self, project_root: Optional[Path] = None, legacy_scene_path: Optional[Path] = None) -> None:
        if project_root is not None:
            self.root = Path(project_root)
        else:
            env_root = (
                os.environ.get("AGIBOT_PROJECT_ROOT", "")
                or os.environ.get("AGIBOT_TOUR_GUIDE_ROOT", "")
            ).strip()
            self.root = Path(env_root) if env_root else Path(__file__).resolve().parents[4]
        self.config_dir = self.root / "config"
        self.legacy_floor_18f_path = legacy_scene_path or (self.config_dir / "floor_scene_graph.yaml")
        self.active_cfg_path = self.config_dir / "active_scene.yaml"
        self.scenes_dir = self.config_dir / "scenes"
        self.ensure_initialized()

    @staticmethod
    def validate_scene_id(scene_id: str) -> str:
        sid = str(scene_id or "").strip().lower()
        if not _SCENE_ID_RE.match(sid):
            raise ValueError(
                "scene_id must start with [a-z0-9] and contain 2-48 chars of [a-z0-9_-]"
            )
        return sid

    def get_scene_dir(self, scene_id: str) -> Path:
        sid = self.validate_scene_id(scene_id)
        return self.scenes_dir / sid

    def get_scene_path(self, scene_id: str) -> Path:
        return self.get_scene_dir(scene_id) / "scene.yaml"

    def get_scene_maps_dir(self, scene_id: Optional[str] = None) -> Path:
        sid = self.validate_scene_id(scene_id or self.get_active_scene_id())
        d = self.get_scene_dir(sid) / "maps"
        d.mkdir(parents=True, exist_ok=True)
        return d

    def ensure_initialized(self) -> None:
        self.scenes_dir.mkdir(parents=True, exist_ok=True)
        builtin_dir = self.scenes_dir / BUILTIN_SCENE_ID
        builtin_scene = builtin_dir / "scene.yaml"
        (builtin_dir / "maps").mkdir(parents=True, exist_ok=True)

        if not builtin_scene.exists() and self.legacy_floor_18f_path.exists():
            with self.legacy_floor_18f_path.open("r", encoding="utf-8") as f:
                raw = yaml.safe_load(f) or {}
            if isinstance(raw, dict):
                raw.setdefault("scene_id", BUILTIN_SCENE_ID)
                raw.setdefault("map_source", "svg_18f")
                raw.setdefault("routes", {})
                raw.setdefault("custom_routes", [])
                _atomic_write_yaml(builtin_scene, raw)

        if not self.active_cfg_path.exists():
            _atomic_write_yaml(
                self.active_cfg_path,
                {
                    "active_scene_id": BUILTIN_SCENE_ID,
                    "updated_ts": round(time.time(), 3),
                },
            )

    def get_active_scene_id(self) -> str:
        if self.active_cfg_path.exists():
            try:
                with self.active_cfg_path.open("r", encoding="utf-8") as f:
                    raw = yaml.safe_load(f) or {}
                sid = str(raw.get("active_scene_id") or "").strip().lower()
                if sid and self.get_scene_path(sid).exists():
                    return sid
            except Exception:
                pass
        return BUILTIN_SCENE_ID

    def get_active_scene_path(self) -> Path:
        sid = self.get_active_scene_id()
        p = self.get_scene_path(sid)
        if p.exists():
            return p
        return self.legacy_floor_18f_path

    def load_raw_scene(self, scene_id: Optional[str] = None) -> Dict[str, Any]:
        path = self.get_scene_path(scene_id) if scene_id else self.get_active_scene_path()
        if not path.exists():
            raise FileNotFoundError(f"Scene YAML not found: {path}")
        with path.open("r", encoding="utf-8") as f:
            raw = yaml.safe_load(f)
        if not isinstance(raw, dict):
            raise ValueError(f"Invalid scene YAML: {path}")
        return raw

    def load_scene_graph(self, scene_id: Optional[str] = None) -> FloorSceneGraph:
        path = self.get_scene_path(scene_id) if scene_id else self.get_active_scene_path()
        return FloorSceneGraph.from_yaml(path)

    def save_raw_scene(self, scene_id: str, raw: Dict[str, Any]) -> FloorSceneGraph:
        sid = self.validate_scene_id(scene_id)
        scene_path = self.get_scene_path(sid)
        (self.get_scene_dir(sid) / "maps").mkdir(parents=True, exist_ok=True)
        payload = dict(raw)
        payload["scene_id"] = sid
        # Validate in memory by writing to a temp path inside the scene dir first.
        fd, tmp_name = tempfile.mkstemp(prefix=".validate_", suffix=".yaml", dir=str(scene_path.parent))
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as f:
                yaml.safe_dump(payload, f, allow_unicode=True, sort_keys=False, default_flow_style=False)
            graph = FloorSceneGraph.from_yaml(Path(tmp_name))
            os.replace(tmp_name, scene_path)
        except Exception:
            if os.path.exists(tmp_name):
                os.unlink(tmp_name)
            raise

        if sid == BUILTIN_SCENE_ID and self.legacy_floor_18f_path.parent.exists():
            _atomic_write_yaml(self.legacy_floor_18f_path, payload)
        return graph

    def list_scenes(self) -> Dict[str, Any]:
        self.ensure_initialized()
        active_id = self.get_active_scene_id()
        items: List[Dict[str, Any]] = []
        for entry in sorted(self.scenes_dir.iterdir(), key=lambda p: (p.name != BUILTIN_SCENE_ID, p.name)):
            if not entry.is_dir():
                continue
            scene_yaml = entry / "scene.yaml"
            if not scene_yaml.exists():
                continue
            try:
                raw = self.load_raw_scene(entry.name)
            except Exception:
                continue
            rooms = raw.get("rooms") or {}
            devices = raw.get("devices") or {}
            routes = raw.get("custom_routes") or []
            maps_dir = entry / "maps"
            if maps_dir.exists():
                dir_maps = sum(
                    1
                    for m in maps_dir.iterdir()
                    if m.is_dir()
                    and any((m / fn).is_file() for fn in ("meta.json", "map.yaml", "map.pgm", "map.png", "cloud.npy"))
                )
                file_maps = sum(1 for m in maps_dir.iterdir() if m.is_file() and m.suffix in (".yaml", ".pgm"))
                map_count = dir_maps + file_maps
            else:
                map_count = 0
            items.append(
                {
                    "scene_id": entry.name,
                    "floor_name": str(raw.get("floor_name") or entry.name),
                    "description": str(raw.get("description") or ""),
                    "map_source": str(raw.get("map_source") or ("svg_18f" if entry.name == BUILTIN_SCENE_ID else "slam_grid")),
                    "active_map_name": str(raw.get("active_map_name") or ""),
                    "room_count": len(rooms) if isinstance(rooms, dict) else 0,
                    "device_count": len(devices) if isinstance(devices, dict) else 0,
                    "route_count": len(routes) if isinstance(routes, list) else 0,
                    "map_files": map_count,
                    "is_active": entry.name == active_id,
                    "is_builtin": entry.name == BUILTIN_SCENE_ID,
                }
            )
        return {"active_scene_id": active_id, "scenes": items}

    def activate_scene(self, scene_id: str) -> Dict[str, Any]:
        sid = self.validate_scene_id(scene_id)
        scene_path = self.get_scene_path(sid)
        if not scene_path.exists():
            raise KeyError(f"Unknown scene: {sid}")
        graph = FloorSceneGraph.from_yaml(scene_path)
        _atomic_write_yaml(
            self.active_cfg_path,
            {
                "active_scene_id": sid,
                "scene_yaml_path": str(scene_path),
                "updated_ts": round(time.time(), 3),
            },
        )
        return {
            "success": True,
            "active_scene_id": sid,
            "floor_name": graph.floor_name,
            "map_source": graph.map_source,
            "message": f"已切换至场景 {sid} ({graph.floor_name})",
        }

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
        sid = self.validate_scene_id(scene_id)
        scene_path = self.get_scene_path(sid)
        if scene_path.exists():
            raise ValueError(f"Scene '{sid}' already exists")

        src = str(map_source or "slam_grid").strip().lower()
        if src not in ("svg_18f", "slam_grid"):
            src = "slam_grid"

        if clone_from.strip():
            base_raw = self.load_raw_scene(clone_from.strip())
            raw = dict(base_raw)
            raw["scene_id"] = sid
            raw["floor_name"] = str(floor_name or f"{base_raw.get('floor_name', sid)}_copy").strip()
            raw["description"] = str(description or base_raw.get("description") or "").strip()
            raw["map_source"] = src
            raw.setdefault("allow_empty_rooms", True)
        else:
            raw = {
                "scene_id": sid,
                "floor_name": str(floor_name or sid).strip(),
                "description": str(description or "").strip(),
                "map_source": src,
                "active_map_name": "",
                "map_frame": "map",
                "allow_empty_rooms": True,
                "world_to_map": dict(DEFAULT_WORLD_TO_MAP),
                "standby_point": {"id": "standby_point", "name": "待机充电位", "x": 0.0, "y": 0.0, "yaw": 0.0},
                "welcome_point": {"id": "welcome_point", "name": "迎宾接待点", "x": 0.5, "y": 0.0, "yaw": 0.0},
                "corridor_waypoints": {},
                "rooms": {},
                "devices": {},
                "routes": {},
                "custom_routes": [],
            }
        self.save_raw_scene(sid, raw)
        if activate:
            self.activate_scene(sid)
        return {
            "success": True,
            "scene_id": sid,
            "floor_name": raw["floor_name"],
            "active_scene_id": self.get_active_scene_id(),
            "message": f"已创建场景 {sid} ({raw['floor_name']})",
        }

    def delete_scene(self, scene_id: str) -> Dict[str, Any]:
        sid = self.validate_scene_id(scene_id)
        if sid == BUILTIN_SCENE_ID:
            raise ValueError("不能删除内置默认场景 floor_18f")
        if sid == self.get_active_scene_id():
            raise ValueError("不能删除当前正在激活的场景，请先切换到其他场景")
        scene_dir = self.get_scene_dir(sid)
        if not scene_dir.exists():
            raise KeyError(f"Unknown scene: {sid}")
        shutil.rmtree(scene_dir)
        return {"success": True, "deleted": sid, "message": f"已删除场景 {sid}"}

    def export_scene_bundle(self, scene_id: Optional[str] = None) -> tuple[str, bytes]:
        sid = self.validate_scene_id(scene_id or self.get_active_scene_id())
        scene_dir = self.get_scene_dir(sid)
        scene_yaml = scene_dir / "scene.yaml"
        if not scene_yaml.exists():
            raise KeyError(f"Unknown scene: {sid}")

        buf = io.BytesIO()
        with zipfile.ZipFile(buf, "w", compression=zipfile.ZIP_DEFLATED) as zf:
            zf.write(scene_yaml, arcname="scene.yaml")
            manifest = {
                "scene_id": sid,
                "exported_at": round(time.time(), 3),
                "format": "agibot_x2_scene_v1",
            }
            zf.writestr("manifest.json", json.dumps(manifest, ensure_ascii=False, indent=2))
            maps_dir = scene_dir / "maps"
            if maps_dir.exists():
                for item in sorted(maps_dir.rglob("*")):
                    if item.is_file():
                        rel = item.relative_to(scene_dir)
                        zf.write(item, arcname=str(rel))
        return f"{sid}_scene_bundle.zip", buf.getvalue()

    def import_scene_bundle(
        self,
        bundle_bytes: bytes,
        *,
        new_scene_id: str = "",
        activate: bool = False,
    ) -> Dict[str, Any]:
        if not bundle_bytes:
            raise ValueError("Empty scene bundle")
        buf = io.BytesIO(bundle_bytes)
        with zipfile.ZipFile(buf, "r") as zf:
            names = zf.namelist()
            if "scene.yaml" not in names:
                raise ValueError("Invalid scene bundle: missing scene.yaml")
            raw_scene = yaml.safe_load(zf.read("scene.yaml").decode("utf-8"))
            if not isinstance(raw_scene, dict):
                raise ValueError("Invalid scene.yaml inside bundle")

            manifest: Dict[str, Any] = {}
            if "manifest.json" in names:
                try:
                    manifest = json.loads(zf.read("manifest.json").decode("utf-8"))
                except Exception:
                    manifest = {}

            target_sid = self.validate_scene_id(
                new_scene_id or str(raw_scene.get("scene_id") or manifest.get("scene_id") or "")
            )
            scene_dir = self.get_scene_dir(target_sid)
            maps_dir = scene_dir / "maps"
            maps_dir.mkdir(parents=True, exist_ok=True)

            # Extract maps safely (strict Zip Slip check)
            resolved_dir = scene_dir.resolve()
            for info in zf.infolist():
                if info.is_dir():
                    continue
                if not info.filename.startswith("maps/"):
                    continue
                dest = (scene_dir / info.filename).resolve()
                if resolved_dir not in dest.parents:
                    raise ValueError(f"Unsafe zip member path: {info.filename}")
                dest.parent.mkdir(parents=True, exist_ok=True)
                with zf.open(info, "r") as src, dest.open("wb") as out:
                    shutil.copyfileobj(src, out)

            raw_scene["scene_id"] = target_sid
            raw_scene.setdefault("allow_empty_rooms", True)
            graph = self.save_raw_scene(target_sid, raw_scene)

        if activate:
            self.activate_scene(target_sid)
        return {
            "success": True,
            "scene_id": target_sid,
            "floor_name": graph.floor_name,
            "active_scene_id": self.get_active_scene_id(),
            "message": f"已导入场景包 {target_sid} ({graph.floor_name})",
        }
