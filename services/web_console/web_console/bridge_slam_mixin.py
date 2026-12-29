"""SLAM, mapping, bag replay, open-vocab discovery, and map editor mixin for TourConsoleBridge."""

from __future__ import annotations

import json
import math
import os
import re
import time
import uuid
from pathlib import Path
from typing import Any, Dict, Iterator, List, Optional, Tuple


class SlamBridgeMixin:
    """SLAM runtime, map archive, open-vocabulary discovery, and ROS bag operations."""

    # --- SLAM Mapping, Multi-Cam MJPEG, Navigation & Teleop Workbench ---

    def _sync_standalone_pose_to_slam(self) -> None:
        if self._ros is not None:
            return
        with self._standalone_lock:
            p = getattr(self.hal, "pose", None)
            if p is not None and hasattr(p, "x") and hasattr(p, "y"):
                px, py, pyaw = float(p.x), float(p.y), float(getattr(p, "yaw", 0.0))
            else:
                rp = self.hal.get_telemetry().get("robot_pose") or {}
                if not isinstance(rp, dict) or "x" not in rp or "y" not in rp:
                    return
                px, py, pyaw = float(rp["x"]), float(rp["y"]), float(rp.get("yaw", 0.0))
        self.slam_monitor.record_pose(px, py, pyaw)

    def get_pointcloud_bin(
        self,
        *,
        mode: str = "map",
        epoch: int = -1,
        offset: int = 0,
        max_points: int = 50_000,
    ) -> bytes:
        self._sync_standalone_pose_to_slam()
        return self.slam_monitor.get_pointcloud_bin(
            mode=mode,
            client_epoch=epoch,
            offset=offset,
            max_points=max_points,
        )

    def clear_pointcloud(self) -> Dict[str, Any]:
        return self.slam_monitor.clear_pointcloud()

    def get_slam_grid_meta(self) -> Dict[str, Any]:
        self._sync_standalone_pose_to_slam()
        return self.slam_monitor.get_grid_meta()

    def get_slam_grid_png(self) -> bytes:
        return self.slam_monitor.get_grid_png()

    def get_slam_monitor_snapshot(self) -> Dict[str, Any]:
        self._sync_standalone_pose_to_slam()
        snap = self.slam_monitor.get_monitor_snapshot(bridge_mode=self.bridge_mode)
        snap["mapping"] = {"active": bool(snap.get("mapping_active", False)), "mode": "slam"}
        snap["scene_overlay"] = {
            "scene_id": getattr(self.scene_graph, "scene_id", self.scene_manager.get_active_scene_id()),
            "floor_name": self.scene_graph.floor_name,
            "map_source": getattr(self.scene_graph, "map_source", "svg_18f"),
            "active_map_name": getattr(self.scene_graph, "active_map_name", ""),
            "standby_point": {
                "x": self.scene_graph.standby_point.x,
                "y": self.scene_graph.standby_point.y,
                "yaw": self.scene_graph.standby_point.yaw,
            },
            "welcome_point": {
                "x": self.scene_graph.welcome_point.x,
                "y": self.scene_graph.welcome_point.y,
                "yaw": self.scene_graph.welcome_point.yaw,
            },
            "rooms": [
                {
                    "room_id": r.room_id,
                    "name": r.name,
                    "zone": r.zone,
                    "polygon": list(getattr(r, "polygon", []) or []),
                    "entry_anchor": {"x": r.entry_anchor.x, "y": r.entry_anchor.y, "yaw": r.entry_anchor.yaw},
                }
                for r in self.scene_graph.rooms.values()
            ],
            "devices": [
                {
                    "poi_id": d.poi_id,
                    "name": d.name,
                    "room_id": d.room_id,
                    "pose": {"x": d.pose.x, "y": d.pose.y, "yaw": d.pose.yaw},
                    "footprint_bounds": d.footprint_bounds,
                    "footprint_polygon": d.footprint_polygon,
                    "movable": d.movable,
                    "aliases": d.aliases,
                    "arrival_tolerance_m": d.arrival_tolerance_m,
                }
                for d in self.scene_graph.devices.values()
            ],
        }
        return snap

    def iter_vision_mjpeg(
        self,
        *,
        source: str = "rgb_front",
        fps: float = 8.0,
        max_frames: Optional[int] = None,
    ) -> Iterator[bytes]:
        return self.slam_monitor.iter_mjpeg_frames(source=source, fps=fps, max_frames=max_frames)

    def plan_device_path(
        self,
        poi_id: str,
        version: str,
        *,
        x: Optional[float] = None,
        y: Optional[float] = None,
    ) -> Dict[str, Any]:
        mon = self.slam_monitor
        if poi_id == "standby_point":
            sp = self.scene_graph.standby_point
            with mon._session_lock:
                if not mon._ros_attached:
                    return {"success": False, "reason": "ros_offline"}
                result = mon.plan_global_path(sp.x, sp.y)
                return {**result, "goal": [sp.x, sp.y, sp.yaw], "room_id": "standby"}
        if x is not None and y is not None:
            with mon._session_lock:
                if not mon._ros_attached:
                    return {"success": False, "reason": "ros_offline"}
                result = mon.plan_global_path(float(x), float(y))
                return {**result, "goal": [float(x), float(y), 0.0], "room_id": ""}
        dev = self.scene_graph.devices.get(poi_id)
        with mon._session_lock:
            if (not dev or not dev.footprint_bounds or not dev.map_name or not version
                    or dev.map_name != mon._active_map_name or not mon._saved_grid_active
                    or version != dev.map_version or version != (mon._grid_meta or {}).get('map_version')
                    or not mon._ros_attached):
                return {'success': False, 'reason': 'device_map_mismatch'}
            result = mon.plan_global_path(dev.pose.x, dev.pose.y)
            return {**result, 'goal': [dev.pose.x, dev.pose.y, dev.pose.yaw], 'room_id': dev.room_id}

    def navigate_to_pose(
        self,
        x: float,
        y: float,
        yaw: float = 0.0,
        label: str = "",
        *,
        nav_backend: str = "",
        nav_task_id: str = "",
    ) -> Dict[str, Any]:
        gx, gy, gyaw = round(float(x), 4), round(float(y), 4), round(float(yaw), 4)
        eff_backend = (str(nav_backend or "").strip().lower() or os.environ.get("X2_NAV_BACKEND", "nav2").strip().lower() or "nav2")
        eff_task_id = str(nav_task_id or "").strip() or f"nav_{uuid.uuid4().hex[:10]}"
        plan = self.slam_monitor.plan_global_path(gx, gy)
        path_points = plan.get("path") if plan.get("success") else []
        if self._ros is not None and eff_backend == "astar" and (not path_points or plan.get('reason') != 'ok'):
            r = str(plan.get("reason") or "unknown")
            reason_msg_map = {
                "map_localization_unavailable": "当前尚未完成地图重定位（请先在「03 定位与导航」加载带点云的地图并点击「启动定位」完成重定位）",
                "navigation_grid_unavailable": "当前未加载可用的 2D 可通行栅格地图",
                "start_blocked": "机器人当前定位点处于障碍或未知区域，请先校准初始位姿",
                "goal_blocked": "目标点位于障碍物或未知区域，请点击白色/蓝灰可通行空地",
                "no_path_found": "起点与目标点之间无连通可行路径",
            }
            return {
                'result': {'success': False, 'message': f"未规划出可用路径：{reason_msg_map.get(r, r)}",
                           'nav_task_id': eff_task_id, 'nav_backend': eff_backend},
                'planned_path': [],
                'nav_task_id': eff_task_id,
                'nav_backend': eff_backend,
            }
        payload_dict: Dict[str, Any] = {
            "x": gx,
            "y": gy,
            "yaw": gyaw,
            "label": label,
            "nav_backend": eff_backend,
            "nav_task_id": eff_task_id,
        }
        if path_points and eff_backend == "astar":
            payload_dict["path_points"] = path_points
        payload = json.dumps(payload_dict, ensure_ascii=False)
        res = self.execute_command("navigate_pose", poi_id=payload)
        if isinstance(res, dict):
            res["planned_path"] = path_points
            res["plan_reason"] = str(plan.get("reason") or "")
            res["nav_task_id"] = eff_task_id
            res["nav_backend"] = eff_backend
        return res

    def start_waypoint_mission(self, waypoints: List[Dict[str, Any]], action: str = "start") -> Dict[str, Any]:
        act = str(action or "start").strip().lower()
        wps = list(waypoints or [])
        if act == "stop":
            self.slam_monitor.clear_planned_path()
        elif wps:
            prev_xy: Optional[Tuple[float, float]] = None
            last_idx = len(wps) - 1
            for idx, wp in enumerate(wps):
                if isinstance(wp, dict) and wp.get("x") is not None and wp.get("y") is not None:
                    gx, gy = float(wp["x"]), float(wp["y"])
                    plan = self.slam_monitor.plan_global_path(gx, gy, start_pose=prev_xy)
                    upd = {**wp, "align_final_yaw": (idx == last_idx)}
                    if plan.get("success") and plan.get("path"):
                        upd["path_points"] = plan["path"]
                    wps[idx] = upd
                    prev_xy = (gx, gy)
        payload = json.dumps({"action": act, "waypoints": wps}, ensure_ascii=False)
        return self.execute_command("waypoint_mission", poi_id=payload)

    def cancel_navigation(self) -> Dict[str, Any]:
        self.slam_monitor.clear_planned_path()
        return self.execute_command("cancel_nav")

    def send_teleop_velocity(self, vx: float, vy: float, wz: float, timeout_s: float = 0.4) -> Dict[str, Any]:
        payload = json.dumps({"vx": float(vx), "vy": float(vy), "wz": float(wz), "timeout_s": float(timeout_s)})
        return self.execute_command("teleop_vel", poi_id=payload)

    def stop_teleop(self) -> Dict[str, Any]:
        return self.execute_command("teleop_stop")

    def control_bag_recording(
        self,
        action: str,
        prefix: str = "floor18_mapping",
        mode: str = "all",
        topics: Optional[List[str]] = None,
        include_cameras: bool = False,
    ) -> Dict[str, Any]:
        act = str(action or "status").strip().lower()
        if act == "start":
            return self.slam_monitor.bag_recorder.start(
                prefix=prefix,
                mode=mode,
                topics=topics,
                include_cameras=include_cameras,
            )
        if act == "stop":
            return self.slam_monitor.bag_recorder.stop()
        if act == "status":
            return self.slam_monitor.bag_recorder.status()
        raise ValueError(f"Unsupported bag action: {action}")

    def list_bag_topics(self) -> Dict[str, Any]:
        raw_topics = self.slam_monitor.list_bag_topics()
        topics: List[Dict[str, Any]] = []
        default_all: List[str] = []
        for item in raw_topics:
            def_sel = bool(item.get("default_selected", item.get("default_in_all", False)))
            enriched = {
                **item,
                "category": str(item.get("category") or item.get("group") or "slam"),
                "default_selected": def_sel,
            }
            topics.append(enriched)
            if def_sel:
                default_all.append(str(item["topic"]))
        return {"topics": topics, "default_all_topics": default_all}

    def get_slam_costmap_png(self, layer: str = "global") -> bytes:
        return self.slam_monitor.get_costmap_png(layer=layer)[1]

    def start_slam_mapping(
        self,
        *,
        slam_engine: str = "fast_lio",
        record_bag: bool = False,
        bag_mode: str = "all",
        bag_topics: Optional[List[str]] = None,
        include_cameras: bool = False,
        prefix: str = "mapping",
        enable_open_vocab: bool = False,
        open_vocab_prompts: Any = None,
        open_vocab_interval_s: Optional[float] = None,
    ) -> Dict[str, Any]:
        res = self.slam_monitor.start_mapping(
            slam_engine=slam_engine,
            record_bag=record_bag,
            bag_mode=bag_mode,
            bag_topics=bag_topics,
            include_cameras=include_cameras,
            bag_prefix=prefix,
            enable_open_vocab=enable_open_vocab,
            open_vocab_prompts=open_vocab_prompts,
            open_vocab_interval_s=open_vocab_interval_s,
        )
        return {**res, "active": bool(res.get("mapping_active", True))}

    def configure_mapping_open_vocab(
        self,
        *,
        enabled: Optional[bool] = None,
        prompts: Any = None,
        interval_s: Optional[float] = None,
        conf_thresh: Optional[float] = None,
        scan_now: bool = False,
    ) -> Dict[str, Any]:
        ov = self.slam_monitor.object_discovery.configure(
            enabled=enabled,
            prompts=prompts,
            interval_s=interval_s,
            conf_thresh=conf_thresh,
        )
        if ov.get("enabled"):
            self.slam_monitor._ensure_discovery_worker()
        scan_res = self.slam_monitor.scan_open_vocab_once() if scan_now else None
        return {
            "success": True,
            "open_vocab": self.slam_monitor.object_discovery.status(),
            "discovered_objects": self.slam_monitor.object_discovery.list_objects(include_thumbnails=False),
            "scan_result": scan_res,
            "message": (
                "已开启开放词汇视觉检测"
                if ov.get("enabled")
                else "已关闭开放词汇视觉检测"
            ),
        }

    def list_discovered_objects(self) -> Dict[str, Any]:
        return {
            "open_vocab": self.slam_monitor.object_discovery.status(),
            "objects": self.slam_monitor.object_discovery.list_objects(include_thumbnails=False),
        }

    def get_discovered_object_thumbnail(self, obj_id: str) -> Optional[bytes]:
        return self.slam_monitor.object_discovery.get_thumbnail_jpeg(obj_id)

    def delete_discovered_object(self, obj_id: str) -> Dict[str, Any]:
        ok = self.slam_monitor.object_discovery.delete(obj_id)
        deleted_store = False
        if hasattr(self, "get_scene_graph_3d_store"):
            try:
                store = self.get_scene_graph_3d_store()
                deleted_store = bool(store.delete_node(obj_id, allow_verified=False, auto_save=True))
                if ok and not deleted_store and hasattr(store, "record_tombstones"):
                    store.record_tombstones([obj_id], auto_save=True)
                    deleted_store = True
            except Exception:
                deleted_store = False
        fusion = getattr(self, "_scene_graph_3d_fusion", None)
        if fusion is not None and hasattr(fusion, "remove_node"):
            fusion.remove_node(obj_id)
        if not ok and not deleted_store:
            raise KeyError(f"Unknown discovered object: {obj_id}")
        return {
            "success": True,
            "deleted": obj_id,
            "objects": self.slam_monitor.object_discovery.list_objects(include_thumbnails=False),
            "message": f"已忽略候选物体 {obj_id}",
        }

    def clear_discovered_objects(self) -> Dict[str, Any]:
        legacy_ids = [
            str(o.get("id") or "").strip()
            for o in self.slam_monitor.object_discovery.list_objects(include_thumbnails=False)
            if str(o.get("id") or "").strip()
        ]
        n = self.slam_monitor.object_discovery.clear()
        n_store = 0
        if hasattr(self, "get_scene_graph_3d_store"):
            try:
                store = self.get_scene_graph_3d_store()
                with store._lock:
                    ov_ids = [
                        nid for nid, node in store.nodes.items()
                        if str(node.node_kind).lower() == "open_vocab_3d" and not bool(node.promoted_poi_id)
                    ]
                n_store = int(store.clear_open_vocab_nodes(auto_save=True))
                if legacy_ids and hasattr(store, "record_tombstones"):
                    store.record_tombstones(legacy_ids, auto_save=True)
                fusion = getattr(self, "_scene_graph_3d_fusion", None)
                if fusion is not None and hasattr(fusion, "remove_node"):
                    for nid in set(ov_ids) | set(legacy_ids):
                        fusion.remove_node(nid)
            except Exception:
                n_store = 0
        total = max(int(n), int(n_store))
        return {
            "success": True,
            "cleared": total,
            "objects": [],
            "message": f"已清空 {total} 个建图候选物体",
        }

    def promote_discovered_object_to_poi(
        self,
        obj_id: str,
        *,
        name: str = "",
        room_id: str = "",
        poi_id: str = "",
        standoff_distance_m: float = 1.0,
    ) -> Dict[str, Any]:
        obj = self.slam_monitor.object_discovery.get_object(obj_id)
        if obj is None:
            raise KeyError(f"Unknown discovered object: {obj_id}")
        if obj.get('geometry_source') != 'surveyed':
            raise ValueError('检测候选尚未实测，请在空间标注中确认设备占地及讲解站位')
        target_room = str(room_id or "").strip()
        if not target_room:
            # Pick nearest room entry_anchor if rooms exist
            best_rid = ""
            best_d = float("inf")
            wx, wy = float(obj["world_x"]), float(obj["world_y"])
            for rid, room in self.scene_graph.rooms.items():
                d = math.hypot(room.entry_anchor.x - wx, room.entry_anchor.y - wy)
                if d < best_d:
                    best_d = d
                    best_rid = rid
            target_room = best_rid
        if not target_room:
            raise ValueError("当前场景尚未创建任何房间，请先新建房间或选择所属房间后再标定入库")
        final_name = str(name or obj.get("label") or obj_id).strip()
        slug = re.sub(r"[^A-Za-z0-9_]", "_", final_name.lower())[:24].strip("_") or obj_id
        final_pid = str(poi_id or f"dev_{target_room}_{slug}_{obj_id[-4:]}").strip()
        res = self.upsert_scene_poi(
            {
                "poi_id": final_pid,
                "name": final_name,
                "room_id": target_room,
                "x": float(obj["world_x"]),
                "y": float(obj["world_y"]),
                "yaw": float(obj.get("yaw", 0.0)),
                "standoff_distance_m": float(standoff_distance_m or 1.0),
                "movable": False,
            }
        )
        self.slam_monitor.object_discovery.mark_promoted(obj_id, final_pid, target_room)
        if hasattr(self, "get_scene_graph_3d_store"):
            try:
                store = self.get_scene_graph_3d_store()
                prom_node = store.promote_to_poi(obj_id, poi_id=final_pid)
                if prom_node is not None:
                    prom_node.room_id = target_room
                    prom_node.display_name = final_name
                    store.save()
            except Exception:
                pass
        return {
            **res,
            "promoted_from": obj_id,
            "objects": self.slam_monitor.object_discovery.list_objects(),
            "message": f"已将「{final_name}」标定为 {target_room} 的设备点位 ({final_pid})",
        }

    def get_slam_engines(self) -> Dict[str, Any]:
        return self.slam_monitor.engine_manager.status(
            official_srv_online=bool(self.slam_monitor._official_mapping_available),
            ros_attached=bool(self.slam_monitor._ros_attached),
        )

    def select_slam_engine(self, engine: str, start_now: bool = False) -> Dict[str, Any]:
        if engine not in ('official', 'fast_lio', 'lightweight'):
            raise ValueError('无效 SLAM 引擎')
        if self.slam_monitor._ros_attached and self.slam_monitor._session_engine and self.slam_monitor._session_engine != engine:
            return {'success': False, 'message': '请先停止当前引擎', 'slam_engine': self.get_slam_engines()}
        norm = self.slam_monitor.engine_manager.select_engine(engine)
        launch_res: Optional[Dict[str, Any]] = None
        if start_now:
            launch_res = self.control_localization('start', slam_engine=norm)
        st = self.get_slam_engines()
        return {
            "success": bool(launch_res.get("success", True)) if launch_res is not None else True,
            "slam_engine": st,
            "message": str((launch_res or {}).get("message") or f"已选择 SLAM 算法：{norm}"),
        }

    def stop_slam_mapping(self) -> Dict[str, Any]:
        sid = self.scene_manager.get_active_scene_id()
        maps_dir = self.scene_manager.get_scene_maps_dir(sid)
        res = self.slam_monitor.stop_mapping(scene_maps_dir=maps_dir)
        return {**res, "active": bool(res.get("mapping_active", False))}

    def save_slam_map(self, map_name: str = "", *, set_as_default: bool = False) -> Dict[str, Any]:
        sid = self.scene_manager.get_active_scene_id()
        maps_dir = self.scene_manager.get_scene_maps_dir(sid)
        clean_name = str(map_name or "").strip() or f"{sid}_{time.strftime('%Y%m%d_%H%M%S')}"
        res = self.slam_monitor.save_current_map(map_name=clean_name, scene_maps_dir=maps_dir)
        saved_name = str((res.get("map") or {}).get("name") or clean_name).strip()
        res["map_name"] = saved_name
        if saved_name and set_as_default:
            raw = self._load_raw_scene_yaml()
            raw["active_map_name"] = saved_name
            if raw.get("scene_id") != "floor_18f" and not raw.get("map_source"):
                raw["map_source"] = "slam_grid"
            self._atomic_write_scene_yaml(raw)
        elif saved_name:
            res["message"] = (
                f"已归档保存地图「{saved_name}」（未设为开机默认地图；如需开机自动加载，请在地图管理点击「设为默认/用于导航」）"
            )
        res["active_map_name"] = str(getattr(self.scene_graph, "active_map_name", "") or "")
        res["scene_id"] = sid
        return res

    def deactivate_slam_map(self) -> Dict[str, Any]:
        sid = self.scene_manager.get_active_scene_id()
        unload_res = self.slam_monitor.unload_active_map()
        if not unload_res.get('success'):
            return unload_res
        raw = self._load_raw_scene_yaml()
        prev = str(raw.get("active_map_name") or "").strip()
        raw["active_map_name"] = ""
        self._atomic_write_scene_yaml(raw)
        return {
            **unload_res,
            "previous_map_name": prev,
            "active_map_name": "",
            "scene_id": sid,
            "message": f"已取消默认开机地图「{prev}」并卸载工作地图" if prev else "当前无默认开机地图（已清空加载）",
        }

    def list_slam_maps(self) -> Dict[str, Any]:
        sid = self.scene_manager.get_active_scene_id()
        maps_dir = self.scene_manager.get_scene_maps_dir(sid)
        res = self.slam_monitor.list_maps(scene_maps_dir=maps_dir)
        res["scene_id"] = sid
        res['default_map_name'] = str(getattr(self.scene_graph, 'active_map_name', '') or '')
        return res

    def get_slam_cloud_config(self) -> Dict[str, Any]:
        return self.slam_monitor.get_cloud_config()

    def update_slam_cloud_config(
        self,
        *,
        dynamic_filter: Optional[bool] = None,
        min_static_hits: Optional[int] = None,
        level_single_floor_z: Optional[bool] = None,
    ) -> Dict[str, Any]:
        return self.slam_monitor.update_cloud_config(
            dynamic_filter=dynamic_filter,
            min_static_hits=min_static_hits,
            level_single_floor_z=level_single_floor_z,
        )

    def stop_slam_engine(self) -> Dict[str, Any]:
        return self.slam_monitor.stop_engine()

    def activate_slam_map(self, map_name: str) -> Dict[str, Any]:
        sid = self.scene_manager.get_active_scene_id()
        maps_dir = self.scene_manager.get_scene_maps_dir(sid)
        sp = getattr(self.scene_graph, "standby_point", None)
        standby_pose = (float(sp.x), float(sp.y), float(sp.yaw)) if sp is not None else None
        sg_store = self.get_scene_graph_3d_store() if hasattr(self, "get_scene_graph_3d_store") else None
        res = self.slam_monitor.activate_map(
            map_name=map_name,
            scene_maps_dir=maps_dir,
            initial_pose=standby_pose,
            scene_graph_3d_store=sg_store,
        )
        act_name = str(res.get("active_map_name") or map_name)
        res["map_name"] = act_name
        gmeta = getattr(self.slam_monitor, "_grid_meta", None) or {}
        act_rev = str(gmeta.get("map_revision") or gmeta.get("map_version") or "").strip()
        if getattr(self, "_scene_graph_3d_store", None) is not None and hasattr(self._scene_graph_3d_store, "set_active_map"):
            self._scene_graph_3d_store.set_active_map(act_name, act_rev)
        raw = self._load_raw_scene_yaml()
        raw["active_map_name"] = act_name
        # Sync bound 18F uniform-scale floor plan alignment if saved in this map's meta.json
        map_meta_file = maps_dir / act_name / "meta.json"
        bound_cal = None
        if map_meta_file.exists():
            try:
                m_obj = json.loads(map_meta_file.read_text(encoding="utf-8"))
                if isinstance(m_obj, dict) and isinstance(m_obj.get("floor_plan_calibration"), dict):
                    bound_cal = dict(m_obj["floor_plan_calibration"])
            except Exception:
                bound_cal = None
        w2m = dict(raw.get("world_to_map") or {})
        if bound_cal is not None:
            w2m.update(bound_cal)
            raw["world_to_map"] = w2m
            res["floor_plan_calibration"] = bound_cal
        elif w2m:
            w2m["calibrated"] = False
            raw["world_to_map"] = w2m
        self._atomic_write_scene_yaml(raw)
        res["scene_id"] = sid
        return res

    def trigger_relocalization(
        self,
        *,
        mode: str = "global",
        x: Optional[float] = None,
        y: Optional[float] = None,
        yaw: Optional[float] = None,
    ) -> Dict[str, Any]:
        pose_dict = {"x": float(x), "y": float(y), "yaw": float(yaw or 0.0)} if (x is not None and y is not None) else None
        return self.slam_monitor.trigger_relocalization(mode=mode, pose=pose_dict)

    def control_localization(self, action: str = "status", map_name: str = "", slam_engine: str = 'fast_lio') -> Dict[str, Any]:
        act = str(action or "status").strip().lower()
        if act == "start":
            sp = getattr(self.scene_graph, "standby_point", None)
            standby_pose = (float(sp.x), float(sp.y), float(sp.yaw)) if sp is not None else None
            return self.slam_monitor.start_localization(
                slam_engine=slam_engine,
                map_name=str(map_name or "").strip(),
                scene_maps_dir=self._active_maps_dir(),
                initial_pose=standby_pose,
            )
        if act == "stop":
            return self.slam_monitor.stop_localization()
        if act == "status":
            eng = self.get_slam_engines()
            return {
                "success": True,
                "active": bool(eng.get("running", False) and not self.slam_monitor._mapping_active),
                "slam_engine": eng,
                "relocalization": dict(self.slam_monitor._reloc_status),
                "active_map_name": self.slam_monitor._active_map_name,
            }
        raise ValueError(f"Unsupported localization action: {action!r}")


    # --- PointCloud Accumulate Toggle, Recorded Bag Replay & AI KB Binding ---

    def set_slam_accumulate(self, enabled: bool) -> Dict[str, Any]:
        return self.slam_monitor.set_accumulate_enabled(enabled)

    def list_recorded_bags(self) -> Dict[str, Any]:
        return self.slam_monitor.list_recorded_bags()

    def get_bag_playback_status(self) -> Dict[str, Any]:
        return self.slam_monitor.bag_player.status()

    def start_bag_playback(
        self,
        bag_name: str,
        *,
        rate: float = 1.0,
        loop: bool = False,
        clear_cloud: bool = True,
    ) -> Dict[str, Any]:
        return self.slam_monitor.start_bag_playback(
            bag_name,
            rate=rate,
            loop=loop,
            clear_cloud=clear_cloud,
        )

    def toggle_bag_playback_pause(self) -> Dict[str, Any]:
        return self.slam_monitor.toggle_bag_playback_pause()

    def seek_bag_playback(self, position_s: float, rate: Optional[float] = None) -> Dict[str, Any]:
        return self.slam_monitor.seek_bag_playback(position_s, rate=rate)

    def stop_bag_playback(self) -> Dict[str, Any]:
        return self.slam_monitor.stop_bag_playback()


    def _active_maps_dir(self) -> Path:
        return self.scene_manager.get_scene_maps_dir(self.scene_manager.get_active_scene_id())

    def get_slam_costmap_with_meta(self, layer: str = "global") -> Tuple[Optional[Dict[str, Any]], bytes]:
        return self.slam_monitor.get_costmap_png(layer=layer)

    def get_map_detail(self, map_name: str) -> Dict[str, Any]:
        from .map_editor import get_map_detail

        return get_map_detail(self._active_maps_dir(), map_name)

    def get_map_grid_png(self, map_name: str) -> Tuple[Dict[str, Any], bytes]:
        from .map_editor import get_map_grid_png
        from .slam_monitor import encode_grayscale_png

        return get_map_grid_png(self._active_maps_dir(), map_name, encode_grayscale_png)

    def get_map_cloud_bin(self, map_name: str) -> bytes:
        from .map_editor import get_map_cloud_bin
        from .slam_monitor import encode_cloud_frame

        return get_map_cloud_bin(self._active_maps_dir(), map_name, encode_cloud_frame)

    def get_map_edit_grid(self, map_name: str) -> Tuple[bytes, int, int, float, List[float]]:
        from .map_editor import get_map_edit_grid

        return get_map_edit_grid(self._active_maps_dir(), map_name)

    def save_edited_map(
        self, source_name: str, new_name: str, body: bytes, *, overwrite: bool = False
    ) -> Dict[str, Any]:
        from .map_editor import decode_grayscale_png, save_edited_map
        from .slam_monitor import encode_grayscale_png

        maps_dir = self._active_maps_dir()
        res = save_edited_map(maps_dir, source_name, new_name, body, encode_grayscale_png, overwrite=overwrite)
        dst_name = str(res.get("name") or "")
        if res.get("success") and dst_name and getattr(self.slam_monitor, "_active_map_name", "") == dst_name:
            target_dir = maps_dir / dst_name
            try:
                if (target_dir / "map.png").is_file() and (target_dir / "meta.json").is_file():
                    png_bytes = (target_dir / "map.png").read_bytes()
                    meta = json.loads((target_dir / "meta.json").read_text(encoding="utf-8"))
                    meta["available"] = True
                    meta["source"] = f"saved_map:{dst_name}"
                    gray_arr = decode_grayscale_png(png_bytes)
                    with self.slam_monitor._lock:
                        self.slam_monitor._grid_meta = meta
                        self.slam_monitor._grid_png = png_bytes
                        self.slam_monitor._grid_gray = gray_arr
                        self.slam_monitor._grid_last_ts = time.monotonic()
                        self.slam_monitor._synth_costmap_cache.clear()
                        self.slam_monitor._costmaps.clear()
                        self.slam_monitor._nav_grid_synced_key = (-1, -1)
                    self.slam_monitor._sync_nav_grid()
            except Exception:
                pass
        return res

    def regrid_map(
        self,
        source_name: str,
        new_name: str,
        *,
        res: float = 0.12,
        obs_min: float = 0.15,
        obs_max: float = 2.1,
        ground_tol: float = 0.15,
        inflate_m: float = 0.0,
        min_points: int = 1,
    ) -> Dict[str, Any]:
        from .map_editor import regrid_saved_map
        from .slam_monitor import encode_grayscale_png, project_points_to_grid

        return regrid_saved_map(
            self._active_maps_dir(),
            source_name,
            new_name,
            res=res,
            obs_min=obs_min,
            obs_max=obs_max,
            ground_tol=ground_tol,
            inflate_m=inflate_m,
            min_points=min_points,
            project_fn=project_points_to_grid,
            encode_grayscale_png_fn=encode_grayscale_png,
        )

    def delete_map(self, map_name: str) -> Dict[str, Any]:
        from .map_editor import delete_saved_map, sanitize_map_name

        with self.slam_monitor._session_lock:
            if self.slam_monitor._ros_attached and sanitize_map_name(map_name) == self.slam_monitor._active_map_name:
                raise ValueError('请先卸载当前地图')
            res = delete_saved_map(self._active_maps_dir(), map_name)
        deleted = str(res.get("deleted") or "")
        cur_scene_default = str(getattr(self.scene_graph, "active_map_name", "") or "").strip()
        cur_mon_active = str(getattr(self.slam_monitor, "_active_map_name", "") or "").strip()
        if deleted and deleted == cur_scene_default:
            raw = self._load_raw_scene_yaml()
            raw["active_map_name"] = ""
            self._atomic_write_scene_yaml(raw)
        if deleted and deleted == cur_mon_active:
            self.slam_monitor.unload_active_map()
        return res

    def ensure_default_local_odom_async(self) -> None:
        """Boot-time helper: start local FAST-LIO2 odometry in background if idle so relative moves work by default."""
        import os
        import threading

        if self._ros is None:
            return
        if os.environ.get("ROBOT_TYPE", "").strip().lower() == "g1":
            # Unitree G1 uses g1_as2_localizer for boot-time localization; never auto-spawn FAST-LIO2 mapping.
            return
        if os.environ.get("X2_AUTO_START_ODOM", "1").strip().lower() in ("0", "false", "off", "no"):
            return
        mon = getattr(self, "slam_monitor", None)
        if mon is None or getattr(mon, "_mapping_active", False) or mon.bag_player.is_playing():
            return

        def _worker() -> None:
            try:
                if bool(self._ros.get_status().get("odom_valid")):
                    return
                if mon.engine_manager.status(ros_attached=True).get("active") != "none":
                    return
                if mon.engine_manager.ensure_started("fast_lio", ros_attached=True, fresh_mapping=False).get("success"):
                    with mon._lock:
                        if not mon._session_engine:
                            mon._reset_odom("fast_lio")
            except Exception:
                pass

        threading.Thread(target=_worker, daemon=True).start()
