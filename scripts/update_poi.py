#!/usr/bin/env python3
"""CLI utility to inspect, calibrate, and fine-tune scene graph poses in floor_scene_graph.yaml."""

from __future__ import annotations

import argparse
import math
import os
import sys
import tempfile
from pathlib import Path
from typing import Any, Dict, Tuple

import yaml

DEFAULT_SCENE_GRAPH = Path(__file__).resolve().parents[1] / "config" / "floor_scene_graph.yaml"


def load_yaml(path: Path) -> Dict[str, Any]:
    with path.open("r", encoding="utf-8") as f:
        data = yaml.safe_load(f)
    if not isinstance(data, dict) or "devices" not in data:
        raise ValueError(f"Invalid scene graph YAML: {path}")
    return data


def atomic_write_yaml(path: Path, data: Dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=".poi_tmp_", suffix=".yaml", dir=str(path.parent))
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            yaml.safe_dump(data, f, allow_unicode=True, sort_keys=False, default_flow_style=False)
        os.replace(tmp_name, path)
    except Exception:
        if os.path.exists(tmp_name):
            os.unlink(tmp_name)
        raise


def normalize_yaw(yaw: float) -> float:
    return round(math.atan2(math.sin(yaw), math.cos(yaw)), 4)


def quat_to_yaw(qx: float, qy: float, qz: float, qw: float) -> float:
    """Convert planar quaternion (x, y, z, w) into normalized yaw radians."""
    siny_cosp = 2.0 * (float(qw) * float(qz) + float(qx) * float(qy))
    cosy_cosp = 1.0 - 2.0 * (float(qy) * float(qy) + float(qz) * float(qz))
    return normalize_yaw(math.atan2(siny_cosp, cosy_cosp))


def resolve_pose_target(data: Dict[str, Any], target_id: str) -> Tuple[str, Dict[str, Any]]:
    """Resolve device POI, standby/welcome point, corridor waypoint, or <room>:door|entry."""
    devices = data.get("devices") or {}
    if target_id in devices:
        dev = devices[target_id]
        pose = dev.setdefault("pose", {"x": 0.0, "y": 0.0, "yaw": 0.0})
        return str(dev.get("name") or target_id), pose

    if target_id in ("standby_point", "welcome_point") and isinstance(data.get(target_id), dict):
        pt = data[target_id]
        pt.setdefault("x", 0.0)
        pt.setdefault("y", 0.0)
        pt.setdefault("yaw", 0.0)
        return str(pt.get("name") or target_id), pt

    corridors = data.get("corridor_waypoints") or {}
    if target_id in corridors and isinstance(corridors[target_id], dict):
        pt = corridors[target_id]
        pt.setdefault("x", 0.0)
        pt.setdefault("y", 0.0)
        pt.setdefault("yaw", 0.0)
        return f"走廊路标 {target_id}", pt

    if ":" in target_id:
        room_id, kind = target_id.split(":", 1)
        rooms = data.get("rooms") or {}
        if room_id in rooms and kind in ("door", "entry"):
            room = rooms[room_id]
            field = "door_waypoint" if kind == "door" else "entry_anchor"
            pt = room.setdefault(field, {"x": 0.0, "y": 0.0, "yaw": 0.0})
            label = "门口等待点" if kind == "door" else "进门讲解锚点"
            return f"{room_id} {room.get('name', '')} ({label})", pt

    raise KeyError(target_id)


def _fmt_pose(pose: Dict[str, Any]) -> str:
    x = float(pose.get("x", 0.0))
    y = float(pose.get("y", 0.0))
    yaw = float(pose.get("yaw", 0.0))
    deg = math.degrees(yaw)
    return f"x={x:.4f}, y={y:.4f}, yaw={yaw:.4f} rad ({deg:+.1f}°)"


def cmd_list(data: Dict[str, Any]) -> int:
    print("== 基础点位 ==")
    for key in ("standby_point", "welcome_point"):
        pt = data.get(key)
        if isinstance(pt, dict):
            print(f"- {key:26s} | {_fmt_pose(pt)} | {pt.get('name', key)}")

    devices = data.get("devices") or {}
    print(f"\n== 设备 POI ({len(devices)}) ==")
    for poi_id, dev in devices.items():
        pose = dev.get("pose", {})
        movable = "movable" if dev.get("movable") else "fixed"
        print(
            f"- {poi_id:26s} | room={dev.get('room_id')} | {movable:7s} | "
            f"{_fmt_pose(pose)} | {dev.get('name')}"
        )

    corridors = data.get("corridor_waypoints") or {}
    print(f"\n== 走廊路标 ({len(corridors)}) ==")
    for cid, pt in corridors.items():
        print(f"- {cid:26s} | {_fmt_pose(pt)}")

    rooms = data.get("rooms") or {}
    if rooms:
        keys = sorted(rooms.keys())
        print(f"\n== 房间门/锚点语法 ({keys[0]}..{keys[-1]}) ==")
        print(f"- <room_id>:door  (如 {keys[0]}:door)  | 房间门前等待点")
        print(f"- <room_id>:entry (如 {keys[0]}:entry) | 房间入口讲解锚点")
    return 0


def cmd_show(data: Dict[str, Any], poi_id: str) -> int:
    devices = data.get("devices") or {}
    if poi_id in devices:
        print(yaml.safe_dump({poi_id: devices[poi_id]}, allow_unicode=True, sort_keys=False))
        return 0
    try:
        label, pose = resolve_pose_target(data, poi_id)
    except KeyError:
        print(f"Error: POI '{poi_id}' not found.", file=sys.stderr)
        return 1
    print(yaml.safe_dump({poi_id: {"label": label, "pose": pose}}, allow_unicode=True, sort_keys=False))
    return 0


def cmd_update(
    path: Path,
    data: Dict[str, Any],
    poi_id: str,
    x: float | None,
    y: float | None,
    yaw: float | None,
    dx: float,
    dy: float,
    dyaw: float,
    dry_run: bool,
) -> int:
    try:
        label, pose = resolve_pose_target(data, poi_id)
    except KeyError:
        print(
            f"Error: Target '{poi_id}' not found. Run --list to see valid IDs "
            "(device POI, standby_point, welcome_point, corridor_*, or <room>:door|entry).",
            file=sys.stderr,
        )
        return 1

    old_pose = dict(pose)
    new_x = float(x) if x is not None else float(pose.get("x", 0.0))
    new_y = float(y) if y is not None else float(pose.get("y", 0.0))
    new_yaw = float(yaw) if yaw is not None else float(pose.get("yaw", 0.0))

    new_x = round(new_x + dx, 4)
    new_y = round(new_y + dy, 4)
    new_yaw = normalize_yaw(new_yaw + dyaw)

    if any(abs(v) > 200.0 for v in (new_x, new_y)):
        print("Error: Updated coordinates exceed floor sanity bounds (+/-200m).", file=sys.stderr)
        return 1

    pose["x"] = new_x
    pose["y"] = new_y
    pose["yaw"] = new_yaw

    print(f"POI '{poi_id}' ({label}):")
    print(f"  Before: {_fmt_pose(old_pose)}")
    print(f"  After : {_fmt_pose(pose)}")

    if dry_run:
        print("Dry-run enabled; file not modified.")
        return 0

    atomic_write_yaml(path, data)
    print(f"Updated {path}")
    return 0


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Inspect or update poses in floor_scene_graph.yaml")
    p.add_argument("--config", type=Path, default=DEFAULT_SCENE_GRAPH, help="Path to scene graph YAML")
    p.add_argument("--list", action="store_true", help="List all POIs, standby/welcome, corridor & room anchor IDs")
    p.add_argument("--show", type=str, help="Show YAML config for one target ID")
    p.add_argument("--poi", type=str, help="Target ID (device POI, standby_point, corridor_*, or <room>:door|entry)")
    p.add_argument("--validate-only", action="store_true", help="Verify target ID exists without modifying YAML")
    p.add_argument("--x", type=float, default=None, help="Set absolute X (meters)")
    p.add_argument("--y", type=float, default=None, help="Set absolute Y (meters)")
    p.add_argument("--yaw", type=float, default=None, help="Set absolute Yaw (radians)")
    p.add_argument("--dx", type=float, default=0.0, help="Incremental delta X (meters)")
    p.add_argument("--dy", type=float, default=0.0, help="Incremental delta Y (meters)")
    p.add_argument("--dyaw", type=float, default=0.0, help="Incremental delta Yaw (radians)")
    p.add_argument("--dry-run", action="store_true", help="Preview change without writing")
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    data = load_yaml(args.config)

    if args.list:
        return cmd_list(data)
    if args.show:
        return cmd_show(data, args.show)
    if args.validate_only:
        if not args.poi:
            print("Specify --poi <id> with --validate-only.", file=sys.stderr)
            return 2
        try:
            label, _ = resolve_pose_target(data, args.poi)
            print(f"Valid target: {args.poi} ({label})")
            return 0
        except KeyError:
            print(f"Error: Target '{args.poi}' not found.", file=sys.stderr)
            return 1
    if args.poi:
        return cmd_update(
            args.config,
            data,
            args.poi,
            args.x,
            args.y,
            args.yaw,
            args.dx,
            args.dy,
            args.dyaw,
            args.dry_run,
        )
    print("Specify --list, --show <poi_id>, or --poi <poi_id> with pose arguments.", file=sys.stderr)
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
