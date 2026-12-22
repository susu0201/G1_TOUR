"""Scene graph loader, validator, and route expander for rooms 1801-1814."""

from __future__ import annotations

import math
import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional

import yaml

from agibot_x2_hal.base_hal import Pose2D


def _resolve_project_root() -> Path:
    env_root = (os.environ.get("AGIBOT_PROJECT_ROOT", "") or os.environ.get("AGIBOT_TOUR_GUIDE_ROOT", "")).strip()
    if env_root:
        return Path(env_root)
    here = Path(__file__).resolve()
    for parent in here.parents:
        if (parent / "config" / "floor_scene_graph.yaml").exists():
            return parent
    return Path.cwd()


DEFAULT_PROJECT_ROOT = _resolve_project_root()
DEFAULT_SCENE_GRAPH_PATH = DEFAULT_PROJECT_ROOT / "config" / "floor_scene_graph.yaml"


@dataclass
class RoomNode:
    room_id: str
    name: str
    zone: str
    corridor_waypoint: str
    door_waypoint: Pose2D
    entry_anchor: Pose2D
    door_check_required: bool
    summary: str
    polygon: List[List[float]] = field(default_factory=list)


DEFAULT_DEVICE_ARRIVAL_TOLERANCE_M = 0.45


def _point_to_segment_distance(px: float, py: float, ax: float, ay: float, bx: float, by: float) -> float:
    dx, dy = bx - ax, by - ay
    denom = dx * dx + dy * dy
    if denom <= 1e-12:
        return math.hypot(px - ax, py - ay)
    t = max(0.0, min(1.0, ((px - ax) * dx + (py - ay) * dy) / denom))
    return math.hypot(px - (ax + t * dx), py - (ay + t * dy))


def _point_in_polygon(px: float, py: float, poly: List[List[float]]) -> bool:
    inside = False
    n = len(poly)
    j = n - 1
    for i in range(n):
        xi, yi = poly[i]
        xj, yj = poly[j]
        if ((yi > py) != (yj > py)) and (px < (xj - xi) * (py - yi) / ((yj - yi) or 1e-12) + xi):
            inside = not inside
        j = i
    return inside


def _point_to_polygon_distance(px: float, py: float, poly: List[List[float]]) -> float:
    if len(poly) < 3:
        return math.inf
    if _point_in_polygon(px, py, poly):
        return 0.0
    best = math.inf
    n = len(poly)
    for i in range(n):
        ax, ay = poly[i]
        bx, by = poly[(i + 1) % n]
        d = _point_to_segment_distance(px, py, ax, ay, bx, by)
        if d < best:
            best = d
    return best


def validate_device_footprint_polygon(raw: dict) -> List[List[float]]:
    """Return validated [[x, y], ...] footprint polygon vertices or [] when unused."""
    poly_raw = raw.get("footprint_polygon")
    if poly_raw is None or poly_raw == []:
        return []
    if not isinstance(poly_raw, (list, tuple)) or len(poly_raw) < 3:
        raise ValueError("自由框选设备占地至少需要 3 个有效顶点。")
    poly: List[List[float]] = []
    for pt in poly_raw:
        if not isinstance(pt, (list, tuple)) or len(pt) < 2:
            raise ValueError("自由框选顶点必须为 [x, y] 数值对。")
        x, y = pt[0], pt[1]
        if type(x) not in (int, float) or type(y) not in (int, float):
            raise ValueError("自由框选顶点必须为 [x, y] 数值对。")
        if not (math.isfinite(x) and math.isfinite(y)):
            raise ValueError("自由框选顶点必须为有效有限地图坐标。")
        poly.append([round(float(x), 4), round(float(y), 4)])
    xs = [p[0] for p in poly]
    ys = [p[1] for p in poly]
    if max(xs) - min(xs) < 0.05 or max(ys) - min(ys) < 0.05:
        raise ValueError("自由框选设备占地外接跨度至少 0.05 米。")
    return poly


def validate_device_calibration(raw: dict, pose: Pose2D) -> tuple[list[float], float]:
    """Return [min_x, min_y, max_x, max_y] and the admissible arrival radius."""
    poly = validate_device_footprint_polygon(raw)
    bounds = raw.get("footprint_bounds")
    if poly and (bounds is None or bounds == []):
        xs = [p[0] for p in poly]
        ys = [p[1] for p in poly]
        bounds = [min(xs), min(ys), max(xs), max(ys)]
    if not isinstance(bounds, (list, tuple)) or len(bounds) != 4 or any(type(v) not in (int, float) for v in bounds):
        raise ValueError("设备占地需为 [min_x, min_y, max_x, max_y] 矩形。")
    x0, y0, x1, y1 = bounds
    tol = raw.get("arrival_tolerance_m", DEFAULT_DEVICE_ARRIVAL_TOLERANCE_M)
    if (not all(math.isfinite(v) for v in (*bounds, pose.x, pose.y, pose.yaw))
            or x1 - x0 < 0.05 or y1 - y0 < 0.05):
        raise ValueError("设备占地和站位必须为有效地图坐标，占地边长至少 0.05 米。")
    if type(tol) not in (int, float) or not math.isfinite(tol) or not 0.10 <= tol <= 0.75:
        raise ValueError("到点容差必须在 0.10–0.75 米内。")
    if poly:
        distance = _point_to_polygon_distance(pose.x, pose.y, poly)
    else:
        distance = math.hypot(max(x0 - pose.x, 0, pose.x - x1), max(y0 - pose.y, 0, pose.y - y1))
    if distance <= tol:
        raise ValueError("站立位的到点容差圈不得与设备占地重叠。")
    return [float(v) for v in bounds], float(tol)


@dataclass
class DevicePOI:
    poi_id: str
    name: str
    room_id: str
    size_class: str
    pose: Pose2D
    standoff_distance_m: float
    movable: bool
    visual_align: Dict[str, Any]
    script_ids: Dict[str, str]
    gesture_cue: str
    expression_cue: str
    offline_audio_id: str
    footprint_bounds: List[float] = field(default_factory=list)
    footprint_polygon: List[List[float]] = field(default_factory=list)
    arrival_tolerance_m: float = DEFAULT_DEVICE_ARRIVAL_TOLERANCE_M
    aliases: List[str] = field(default_factory=list)
    map_version: str = ''
    map_name: str = ''
    visual_desc: str = ''
    reference_images: List[str] = field(default_factory=list)


DEFAULT_WORLD_TO_MAP: Dict[str, Any] = {
    "calibrated": False,
    "origin_x": 0.0,
    "origin_y": 0.0,
    "scale_x": 18.0,
    "scale_y": -18.0,
    "rotation_deg": 0.0,
    "svg_origin_x": 562.0,
    "svg_origin_y": 380.0,
    "view_width": 820,
    "view_height": 920,
}


@dataclass
class FloorSceneGraph:
    floor_name: str
    map_frame: str
    standby_point: Pose2D
    welcome_point: Pose2D
    corridor_waypoints: Dict[str, Pose2D] = field(default_factory=dict)
    rooms: Dict[str, RoomNode] = field(default_factory=dict)
    devices: Dict[str, DevicePOI] = field(default_factory=dict)
    routes: Dict[str, List[str]] = field(default_factory=dict)
    custom_routes: List[Dict[str, Any]] = field(default_factory=list)
    world_to_map: Dict[str, Any] = field(default_factory=lambda: dict(DEFAULT_WORLD_TO_MAP))
    scene_id: str = "floor_18f"
    description: str = ""
    map_source: str = "svg_18f"
    active_map_name: str = ""
    allow_empty_rooms: bool = False

    @classmethod
    def from_yaml(cls, path: Path = DEFAULT_SCENE_GRAPH_PATH) -> "FloorSceneGraph":
        with path.open("r", encoding="utf-8") as f:
            raw = yaml.safe_load(f)
        if not isinstance(raw, dict):
            raise ValueError(f"Invalid scene graph YAML: {path}")

        def to_pose(obj: Optional[Dict[str, Any]]) -> Pose2D:
            if not isinstance(obj, dict):
                return Pose2D(0.0, 0.0, 0.0)
            return Pose2D(float(obj.get("x", 0.0)), float(obj.get("y", 0.0)), float(obj.get("yaw", 0.0)))

        corridor_waypoints = {
            k: to_pose(v) for k, v in (raw.get("corridor_waypoints") or {}).items()
        }

        rooms: Dict[str, RoomNode] = {}
        for rid, rdata in (raw.get("rooms") or {}).items():
            rid_str = str(rid)
            rdata = rdata or {}
            raw_poly = rdata.get("polygon") or []
            poly: List[List[float]] = []
            if isinstance(raw_poly, list):
                for pt in raw_poly:
                    if isinstance(pt, (list, tuple)) and len(pt) >= 2:
                        poly.append([float(pt[0]), float(pt[1])])
            rooms[rid_str] = RoomNode(
                room_id=rid_str,
                name=str(rdata.get("name", rid_str)),
                zone=str(rdata.get("zone", "default")),
                corridor_waypoint=str(rdata.get("corridor_waypoint", "")),
                door_waypoint=to_pose(rdata.get("door_waypoint")),
                entry_anchor=to_pose(rdata.get("entry_anchor")),
                door_check_required=bool(rdata.get("door_check_required", True)),
                summary=str(rdata.get("summary", "")),
                polygon=poly,
            )

        devices: Dict[str, DevicePOI] = {}
        for pid, ddata in (raw.get("devices") or {}).items():
            pose = to_pose(ddata["pose"])
            has_calib = ("footprint_bounds" in ddata) or bool(ddata.get("footprint_polygon"))
            poly = validate_device_footprint_polygon(ddata) if has_calib else []
            bounds, tolerance = (validate_device_calibration(ddata, pose)
                                 if has_calib else ([], DEFAULT_DEVICE_ARRIVAL_TOLERANCE_M))
            devices[str(pid)] = DevicePOI(
                poi_id=str(pid),
                name=str(ddata["name"]),
                room_id=str(ddata["room_id"]),
                size_class=str(ddata.get("size_class", "medium")),
                pose=pose,
                footprint_bounds=bounds,
                footprint_polygon=poly,
                arrival_tolerance_m=tolerance,
                standoff_distance_m=float(ddata.get("standoff_distance_m", 1.1)),
                movable=bool(ddata.get("movable", False)),
                aliases=[str(a) for a in ddata.get('aliases', [])],
                map_version=str(ddata.get('map_version') or ''),
                map_name=str(ddata.get('map_name') or ''),
                visual_align=dict(ddata.get("visual_align") or {}),
                script_ids={str(k): str(v) for k, v in (ddata.get("script_ids") or {}).items()},
                gesture_cue=str(ddata.get("gesture_cue", "present_right_open")),
                expression_cue=str(ddata.get("expression_cue", "smile_welcome")),
                offline_audio_id=str(ddata.get("offline_audio_id", "")),
                visual_desc=str(ddata.get("visual_desc") or "").strip(),
                reference_images=[str(x).strip() for x in (ddata.get("reference_images") or []) if str(x).strip()],
            )

        routes = {
            str(k): [str(r) for r in (v or [])] for k, v in (raw.get("routes") or {}).items()
        }
        custom_routes: List[Dict[str, Any]] = []
        for idx, cr in enumerate(raw.get("custom_routes") or []):
            if not isinstance(cr, dict):
                continue
            rid = str(cr.get("route_id") or f"route_{idx + 1}").strip()
            norm_stops: List[Dict[str, Any]] = []
            for st in cr.get("stops") or []:
                if not isinstance(st, dict):
                    continue
                st_rid = str(st.get("room_id") or "").strip()
                if not st_rid:
                    continue
                raw_pids = st.get("poi_ids")
                if not raw_pids and st.get("poi_id"):
                    raw_pids = [st.get("poi_id")]
                poi_ids = [str(pid).strip() for pid in (raw_pids or []) if str(pid).strip()]
                default_intro = (str(st.get("kind") or "").strip().lower() == "room") if st.get("kind") else (not poi_ids)
                norm_stops.append(
                    {
                        "room_id": st_rid,
                        "poi_ids": poi_ids,
                        "include_room_intro": bool(st.get("include_room_intro", default_intro)),
                    }
                )
            rlist = [str(r) for r in (cr.get("room_ids") or []) if str(r).strip()]
            if not rlist and norm_stops:
                for st in norm_stops:
                    if not rlist or rlist[-1] != st["room_id"]:
                        rlist.append(st["room_id"])
            entry = {
                "route_id": rid,
                "name": str(cr.get("name") or rid),
                "description": str(cr.get("description") or ""),
                "room_ids": rlist,
                **({"stops": norm_stops} if norm_stops else {}),
                "return_to_standby": bool(cr.get("return_to_standby", True)),
            }
            custom_routes.append(entry)
            if rid and rid not in routes:
                routes[rid] = list(rlist)

        raw_wtm = raw.get("world_to_map") or {}
        world_to_map = {
            "calibrated": bool(raw_wtm.get("calibrated", DEFAULT_WORLD_TO_MAP["calibrated"])),
            "origin_x": float(raw_wtm.get("origin_x", DEFAULT_WORLD_TO_MAP["origin_x"])),
            "origin_y": float(raw_wtm.get("origin_y", DEFAULT_WORLD_TO_MAP["origin_y"])),
            "scale_x": float(raw_wtm.get("scale_x", DEFAULT_WORLD_TO_MAP["scale_x"])),
            "scale_y": float(raw_wtm.get("scale_y", DEFAULT_WORLD_TO_MAP["scale_y"])),
            "rotation_deg": float(raw_wtm.get("rotation_deg", DEFAULT_WORLD_TO_MAP["rotation_deg"])),
            "svg_origin_x": float(raw_wtm.get("svg_origin_x", DEFAULT_WORLD_TO_MAP["svg_origin_x"])),
            "svg_origin_y": float(raw_wtm.get("svg_origin_y", DEFAULT_WORLD_TO_MAP["svg_origin_y"])),
            "view_width": int(raw_wtm.get("view_width", DEFAULT_WORLD_TO_MAP["view_width"])),
            "view_height": int(raw_wtm.get("view_height", DEFAULT_WORLD_TO_MAP["view_height"])),
        }

        graph = cls(
            floor_name=str(raw.get("floor_name", "lab_floor")),
            map_frame=str(raw.get("map_frame", "map")),
            standby_point=to_pose(raw.get("standby_point")),
            welcome_point=to_pose(raw.get("welcome_point")),
            corridor_waypoints=corridor_waypoints,
            rooms=rooms,
            devices=devices,
            routes=routes,
            custom_routes=custom_routes,
            world_to_map=world_to_map,
            scene_id=str(raw.get("scene_id") or "floor_18f"),
            description=str(raw.get("description") or ""),
            map_source=str(raw.get("map_source") or "svg_18f"),
            active_map_name=str(raw.get("active_map_name") or ""),
            allow_empty_rooms=bool(raw.get("allow_empty_rooms", False)),
        )
        graph.validate()
        return graph

    def validate(self) -> None:
        if not self.allow_empty_rooms and not self.rooms:
            raise ValueError("Scene graph must define at least one room.")
        for pid, dev in self.devices.items():
            if dev.room_id not in self.rooms:
                raise ValueError(f"Device '{pid}' references unknown room '{dev.room_id}'.")
        for rname, rlist in self.routes.items():
            for rid in rlist:
                if rid not in self.rooms:
                    raise ValueError(f"Route '{rname}' references unknown room '{rid}'.")
        for cr in self.custom_routes:
            rname = str(cr.get("route_id") or cr.get("name") or "")
            for rid in cr.get("room_ids") or []:
                if rid not in self.rooms:
                    raise ValueError(f"Custom route '{rname}' references unknown room '{rid}'.")
            for st in cr.get("stops") or []:
                if not isinstance(st, dict):
                    continue
                st_rid = str(st.get("room_id") or "").strip()
                if st_rid and st_rid not in self.rooms:
                    raise ValueError(f"Custom route '{rname}' stop references unknown room '{st_rid}'.")
                for pid in st.get("poi_ids") or []:
                    if pid not in self.devices:
                        raise ValueError(f"Custom route '{rname}' stop references unknown device '{pid}'.")

    def get_room(self, room_id: str) -> Optional[RoomNode]:
        return self.rooms.get(str(room_id))

    def get_devices_in_room(self, room_id: str) -> List[DevicePOI]:
        rid = str(room_id)
        return [d for d in self.devices.values() if d.room_id == rid]

    def get_primary_device(self, room_id: str) -> Optional[DevicePOI]:
        devs = self.get_devices_in_room(room_id)
        return devs[0] if devs else None

    def get_target_pose_for_room(self, room_id: str) -> Pose2D:
        rid = str(room_id)
        dev = self.get_primary_device(rid)
        if dev is not None:
            return Pose2D(dev.pose.x, dev.pose.y, dev.pose.yaw)
        room = self.rooms[rid]
        return Pose2D(room.entry_anchor.x, room.entry_anchor.y, room.entry_anchor.yaw)

    def expand_route(self, route_name: str = "") -> List[str]:
        target = str(route_name or "").strip()
        if not target:
            return []
        if target in self.routes:
            return list(self.routes[target])
        for cr in self.custom_routes:
            if target in (str(cr.get("route_id", "")), str(cr.get("name", ""))):
                return list(cr.get("room_ids") or [])
        raise KeyError(f"Unknown route '{route_name}'")

    def find_custom_route(self, route_name: str = "") -> Optional[Dict[str, Any]]:
        target = str(route_name or "").strip()
        if not target:
            return None
        for cr in self.custom_routes:
            if target in (str(cr.get("route_id", "")), str(cr.get("name", ""))):
                return dict(cr)
        return None

    def route_returns_to_standby(self, route_name: str = "") -> bool:
        cr = self.find_custom_route(route_name)
        if cr is not None:
            return bool(cr.get("return_to_standby", True))
        return True

    def expand_stops_list(self, stops: Sequence[Dict[str, Any]]) -> List[Dict[str, Any]]:
        """Flatten hierarchical stops [{room_id, poi_ids?, include_room_intro?}] into atomic tour legs."""
        out: List[Dict[str, Any]] = []
        for st in stops or ():
            if not isinstance(st, dict):
                continue
            rid = str(st.get("room_id") or "").strip()
            room = self.rooms.get(rid)
            if room is None:
                continue
            raw_pids = st.get("poi_ids")
            if not raw_pids and st.get("poi_id"):
                raw_pids = [st.get("poi_id")]
            poi_ids = [str(pid).strip() for pid in (raw_pids or []) if str(pid).strip() in self.devices]
            default_intro = (str(st.get("kind") or "").strip().lower() == "room") if st.get("kind") else (not poi_ids)
            inc_intro = bool(st.get("include_room_intro", default_intro))
            if inc_intro or not poi_ids:
                anc = room.entry_anchor
                out.append(
                    {
                        "index": len(out),
                        "kind": "room",
                        "room_id": rid,
                        "poi_id": "",
                        "label": f"{rid} {room.name}".strip(),
                        "x": float(anc.x),
                        "y": float(anc.y),
                        "yaw": float(anc.yaw),
                        "status": "pending",
                    }
                )
            for pid in poi_ids:
                dev = self.devices[pid]
                out.append(
                    {
                        "index": len(out),
                        "kind": "device",
                        "room_id": dev.room_id or rid,
                        "poi_id": pid,
                        "label": f"{dev.room_id or rid} · {dev.name}".strip(),
                        "x": float(dev.pose.x),
                        "y": float(dev.pose.y),
                        "yaw": float(dev.pose.yaw),
                        "status": "pending",
                    }
                )
        return out

    def expand_route_stops(self, route_name: str = "") -> List[Dict[str, Any]]:
        """Expand a named route (or custom route) into atomic room/device tour stops."""
        target = str(route_name or "").strip()
        if not target:
            return []
        cr = self.find_custom_route(target)
        if cr is not None and isinstance(cr.get("stops"), list) and len(cr["stops"]) > 0:
            return self.expand_stops_list(cr["stops"])
        rids = self.expand_route(target)
        out: List[Dict[str, Any]] = []
        for rid in rids:
            room = self.rooms.get(rid)
            if room is None:
                continue
            dev = self.get_primary_device(rid)
            pose = self.get_target_pose_for_room(rid)
            out.append(
                {
                    "index": len(out),
                    "kind": "device" if dev is not None else "room",
                    "room_id": rid,
                    "poi_id": dev.poi_id if dev is not None else "",
                    "label": f"{rid} · {dev.name}" if dev is not None else f"{rid} {room.name}".strip(),
                    "x": float(pose.x),
                    "y": float(pose.y),
                    "yaw": float(pose.yaw),
                    "status": "pending",
                }
            )
        return out

    def to_context_summary(self, room_id: Optional[str] = None) -> str:
        if room_id and str(room_id) in self.rooms:
            room = self.rooms[str(room_id)]
            devs = self.get_devices_in_room(str(room_id))
            if devs:
                dev_parts = []
                for d in devs:
                    alias_txt = f"（别名：{'、'.join(d.aliases[:3])}）" if d.aliases else ""
                    dev_parts.append(f"{d.name}{alias_txt}")
                dev_names = "，".join(dev_parts)
            else:
                dev_names = "暂未标注独立设备POI"
            summary_txt = f" {room.summary}" if str(room.summary or "").strip() else ""
            return f"房间 {room.room_id}（{room.name}）：{summary_txt} 室内已标注设备：{dev_names}。".strip()
        return f"楼层 {self.floor_name} 共 {len(self.rooms)} 个房间，{len(self.devices)} 台已标注设备。"

    @staticmethod
    def device_center_xy(dev: DevicePOI) -> tuple[float, float]:
        """Return physical center (x, y) of device footprint when calibrated, else its pose."""
        if len(dev.footprint_bounds) == 4:
            x0, y0, x1, y1 = dev.footprint_bounds
            return (0.5 * (float(x0) + float(x1)), 0.5 * (float(y0) + float(y1)))
        if dev.footprint_polygon:
            n = float(len(dev.footprint_polygon))
            return (
                sum(float(p[0]) for p in dev.footprint_polygon) / n,
                sum(float(p[1]) for p in dev.footprint_polygon) / n,
            )
        return (float(dev.pose.x), float(dev.pose.y))

    @staticmethod
    def _relative_bearing(robot_pose: Pose2D, tx: float, ty: float) -> tuple[float, float, str]:
        dx = float(tx) - float(robot_pose.x)
        dy = float(ty) - float(robot_pose.y)
        dist = math.hypot(dx, dy)
        world_ang = math.atan2(dy, dx)
        rel_rad = (world_ang - float(robot_pose.yaw) + math.pi) % (2.0 * math.pi) - math.pi
        deg = math.degrees(rel_rad)  # +left, -right
        adeg = abs(deg)
        if adeg <= 28.0:
            sector = "正前方"
        elif adeg <= 68.0:
            sector = "左前方" if deg > 0 else "右前方"
        elif adeg <= 115.0:
            sector = "正左侧" if deg > 0 else "正右侧"
        elif adeg <= 152.0:
            sector = "左后方" if deg > 0 else "右后方"
        else:
            sector = "正后方"
        return round(dist, 2), round(deg, 1), sector

    def compute_spatial_device_context(
        self,
        robot_pose: Pose2D,
        *,
        max_distance_m: float = 15.0,
    ) -> Dict[str, Any]:
        """Compute body-frame distances, bearings, and direction sectors for nearby POIs & anchors."""
        nearby: List[Dict[str, Any]] = []
        for pid, dev in self.devices.items():
            cx, cy = self.device_center_xy(dev)
            dist, deg, sector = self._relative_bearing(robot_pose, cx, cy)
            if dist <= max_distance_m:
                nearby.append(
                    {
                        "poi_id": pid,
                        "name": dev.name,
                        "room_id": dev.room_id,
                        "distance_m": dist,
                        "bearing_deg": deg,
                        "sector": sector,
                        "visual_desc": dev.visual_desc,
                    }
                )
        nearby.sort(key=lambda item: float(item["distance_m"]))
        anchors: List[Dict[str, Any]] = []
        for aid, aname, apose in (
            ("standby_point", "大厅待机位", self.standby_point),
            ("welcome_point", "迎宾位", self.welcome_point),
        ):
            dist, deg, sector = self._relative_bearing(robot_pose, apose.x, apose.y)
            anchors.append({"id": aid, "name": aname, "distance_m": dist, "bearing_deg": deg, "sector": sector})
        return {"devices": nearby, "anchors": anchors}

    def format_spatial_context_text(self, robot_pose: Optional[Pose2D]) -> str:
        """Render robot-relative nearby devices + standby/welcome anchors as compact prompt lines."""
        if robot_pose is None:
            sp = self.standby_point
            wp = self.welcome_point
            return (
                f"- 关键锚点：大厅待机位 standby_point ({sp.x:.2f}, {sp.y:.2f})；"
                f"迎宾位 welcome_point ({wp.x:.2f}, {wp.y:.2f})"
            )
        ctx = self.compute_spatial_device_context(robot_pose, max_distance_m=15.0)
        lines: List[str] = []
        for item in ctx["devices"][:8]:
            vdesc = f"（外观：{item['visual_desc']}）" if item.get("visual_desc") else ""
            lines.append(
                f"- {item['sector']} 约{item['distance_m']}m [{item['poi_id']}] {item['name']}"
                f"（房间 {item['room_id']}）{vdesc}"
            )
        anchor_strs = [f"{a['name']} 在{a['sector']}约{a['distance_m']}m" for a in ctx["anchors"]]
        if anchor_strs:
            lines.append("- 关键锚点：" + "；".join(anchor_strs))
        return "\n".join(lines)

    def fuzzy_match_devices(
        self,
        query: str,
        *,
        room_id: str = "",
        robot_pose: Optional[Pose2D] = None,
        top_k: int = 3,
    ) -> List[Dict[str, Any]]:
        """Rank POIs using colloquial synonyms, char-bigram overlap, visual_desc, and spatial direction hints."""
        q_raw = str(query or "").strip()
        q_low = q_raw.lower()
        if not q_low or not self.devices:
            return []

        dir_prefs: tuple[str, ...] = ()
        if any(k in q_low for k in ("正前", "前面", "前方", "眼前", "面前")):
            dir_prefs = ("正前方", "左前方", "右前方")
        elif any(k in q_low for k in ("左前", "左边", "左侧", "左手边")):
            dir_prefs = ("正左侧", "左前方", "左后方")
        elif any(k in q_low for k in ("右前", "右边", "右侧", "右手边")):
            dir_prefs = ("正右侧", "右前方", "右后方")
        elif any(k in q_low for k in ("后面", "背后", "身后")):
            dir_prefs = ("正后方", "左后方", "右后方")
        near_hint = bool(dir_prefs) or any(k in q_low for k in ("这台", "这个设备", "那台", "那个设备", "旁边", "最近"))

        spatial_map: Dict[str, Dict[str, Any]] = {}
        if robot_pose is not None:
            for sitem in self.compute_spatial_device_context(robot_pose, max_distance_m=18.0)["devices"]:
                spatial_map[sitem["poi_id"]] = sitem

        has_dog_hint = any(tok in q_low for tok in ("机器狗", "四足", "小狗", "四条腿"))
        synonym_groups = [
            ("小车", "驾驶", "远程", "车", "5g"),
            ("机器狗", "四足", "狗", "巡检", "四条腿"),
            ("人形", "宇树", "g1", "双足", "两足", "人形机器人", "宇树机器人") + (() if has_dog_hint else ("机器人",)),
            ("机械臂", "机械手", "夹爪", "手臂", "臂"),
            ("无人机", "飞机", "飞行器", "航拍"),
            ("4d", "高斯", "文旅", "沉浸", "拍摄", "摄影"),
        ]
        q_core = q_low
        for noise in (
            "带我们去",
            "带我去",
            "带我到",
            "带过去",
            "去看看",
            "看一看",
            "看看",
            "走到",
            "前往",
            "过去",
            "带我",
            "实验室",
            "展厅",
            "房间",
            "请问",
            "介绍一下",
            "介绍",
            "讲讲",
            "一下",
            "功率",
            "是多少",
            "多少",
            "什么",
            "为什么",
            "怎么",
        ):
            q_core = q_core.replace(noise, " ")
        q_core = "".join(ch for ch in q_core if ("\u4e00" <= ch <= "\u9fff") or ch.isalnum())
        q_grams = {q_core[i : i + 2] for i in range(max(0, len(q_core) - 1))}
        scored: List[Dict[str, Any]] = []
        for pid, dev in self.devices.items():
            hay = " ".join([dev.name, *dev.aliases, dev.visual_desc]).lower()
            score = 0.0
            if dev.name.lower() in q_low:
                score = max(score, 0.92)
            for al in dev.aliases:
                al_l = al.strip().lower()
                if al_l and al_l in q_low:
                    score = max(score, 0.88)
            for grp in synonym_groups:
                if any(tok in q_low for tok in grp) and any(tok in hay for tok in grp):
                    score += 0.42
                    break
            d_grams = {hay[i : i + 2] for i in range(max(0, len(hay) - 1))}
            if q_grams and d_grams:
                overlap = len(q_grams & d_grams) / max(1, min(len(q_grams), 6))
                score += min(0.45, overlap * 0.65)
            sp = spatial_map.get(pid)
            if sp is not None:
                if dir_prefs and sp["sector"] in dir_prefs:
                    score += 0.42 if sp["sector"] == dir_prefs[0] else 0.30
                if near_hint and sp["distance_m"] <= 4.0:
                    score += max(0.05, 0.25 * (1.0 - sp["distance_m"] / 4.2))
            if room_id and dev.room_id == str(room_id) and score > 0.15:
                score += 0.08
            if score >= 0.28:
                scored.append(
                    {
                        "poi_id": pid,
                        "name": dev.name,
                        "room_id": dev.room_id,
                        "score": round(min(1.0, score), 3),
                        "sector": sp["sector"] if sp else "",
                        "distance_m": sp["distance_m"] if sp else None,
                        "visual_desc": dev.visual_desc,
                    }
                )
        scored.sort(key=lambda item: float(item["score"]), reverse=True)
        return scored[: max(1, int(top_k))]

    def to_device_catalog_text(self) -> str:
        """Return compact full-floor device POI directory for accurate tool argument grounding."""
        lines: List[str] = []
        for pid, dev in self.devices.items():
            room = self.rooms.get(str(dev.room_id))
            rname = f" {room.name}" if (room is not None and room.name and room.name != "待录入资料") else ""
            alias_txt = f" [别名: {', '.join(dev.aliases[:4])}]" if dev.aliases else ""
            vdesc_txt = f" [外观: {dev.visual_desc[:60]}]" if dev.visual_desc else ""
            lines.append(f"- {pid} (房间 {dev.room_id}{rname}): {dev.name}{alias_txt}{vdesc_txt}")
        lines.append(
            f"- standby_point (锚点): 大厅待机位 ({self.standby_point.x:.2f}, {self.standby_point.y:.2f})"
        )
        lines.append(
            f"- welcome_point (锚点): 迎宾位 ({self.welcome_point.x:.2f}, {self.welcome_point.y:.2f})"
        )
        return "\n".join(lines)
