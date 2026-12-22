"""Tests for v2 refactor: posture gate, 3-view cameras, mic mute/pause, bag topics, multi-scene, daily chat, parity."""

from __future__ import annotations

import importlib.util
import io
import json
import shutil
import sys
import tempfile
import time
import unittest
import zipfile
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
for p in (
    ROOT / "ros2_ws/src/agibot_x2_hal",
    ROOT / "ros2_ws/src/tour_guide_fsm",
    ROOT / "services/brain_server",
    ROOT / "services/web_console",
):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from agibot_x2_hal.aimdk_x2_hal import AimDKX2HAL, PRESET_EXPRESSIONS, PRESET_GESTURES
from agibot_x2_hal.mock_hal import MockX2HAL
from brain_server.adapters.local_omni import LocalOmniAdapter
from brain_server.schemas import BrainRequest, VisionFrame
from brain_server.vision_sampler import DynamicVisionSampler
from tour_guide_fsm.behavior_tree import TourGuideStateMachine
from tour_guide_fsm.scene_graph import DEFAULT_SCENE_GRAPH_PATH, FloorSceneGraph, Pose2D
from tour_guide_fsm.scene_manager import SceneManager
from tour_guide_fsm.x2_multimodal_bridge import X2MultimodalBridge
from web_console.dialogue_store import DailyDialogueStore
from web_console.slam_monitor import SafeBagRecorder, SlamMonitor
from web_console.state_bridge import TourConsoleBridge


class TestConsoleRefactorV2(unittest.TestCase):
    def _copy_minimal_scene_workspace(self, tmpdir: str) -> Path:
        root = Path(tmpdir)
        cfg = root / "config"
        cfg.mkdir(parents=True, exist_ok=True)
        shutil.copy2(ROOT / "tests/fixtures/sample_scene_graph.yaml", cfg / "floor_scene_graph.yaml")
        return cfg / "floor_scene_graph.yaml"

    def test_standing_posture_gate_mock_and_aimdk(self) -> None:
        sg = FloorSceneGraph.from_yaml(DEFAULT_SCENE_GRAPH_PATH)
        hal = MockX2HAL()
        hal.inject_mc_action("PASSIVE_DEFAULT", 0)
        ok, reason = hal.check_standing_posture()
        self.assertFalse(ok)
        self.assertIn("PASSIVE_DEFAULT", reason)
        self.assertFalse(hal.set_locomotion_enabled(True))
        self.assertFalse(hal.set_teleop_velocity(0.2, 0.0, 0.0)["success"])

        hal.inject_mc_action("STAND_DEFAULT", 200)
        ok2, _ = hal.check_standing_posture()
        self.assertTrue(ok2)
        self.assertTrue(hal.set_locomotion_enabled(True))
        self.assertTrue(hal.navigate_to_pose(Pose2D(1.0, 0.5, 0.0)))
        hal.cancel_navigation()
        self.assertIsNone(hal.get_telemetry()["target_pose"])

        # AimDK posture guard & cancel target clear
        aim = AimDKX2HAL()
        with aim._lock:
            aim._mc_action_desc = "DAMPING"
            aim._mc_action_value = 100
            aim._mc_action_ts = time.time()
            aim._target_pose = {"x": 1.0, "y": 2.0, "yaw": 0.0}
            aim._nav_status.active = True
            aim._nav_status.target_pose = {"x": 1.0, "y": 2.0, "yaw": 0.0}
            aim._nav_status.distance_remaining_m = 3.5

        self.assertFalse(aim.set_locomotion_enabled(True))
        aim.cancel_navigation()
        self.assertIsNone(aim._target_pose)
        self.assertIsNone(aim._nav_status.target_pose)
        self.assertEqual(aim._nav_status.distance_remaining_m, 0.0)

        # FSM empty route start_welcome stays valid
        fsm = TourGuideStateMachine(hal=hal, scene_graph=sg)
        res = fsm.start_welcome_tour("")
        self.assertTrue(res["success"])
        self.assertEqual(fsm.ctx.state, "WELCOMING")

    def test_three_view_camera_and_brain_multiview_labeling(self) -> None:
        sampler = DynamicVisionSampler()
        self.assertEqual(sampler.multiview_mode, "all_3")
        sampler.submit_frame(
            VisionFrame(frame_id="f1", image_b64="RFRONT", timestamp_s=100.0, camera_id="rgb_front", batch_id="b1")
        )
        sampler.submit_frame(
            VisionFrame(frame_id="f2", image_b64="RHEAD", timestamp_s=100.1, camera_id="rgbd_head", batch_id="b1")
        )
        sampler.submit_frame(
            VisionFrame(frame_id="f3", image_b64="RREAR", timestamp_s=100.2, camera_id="rgb_rear", batch_id="b1")
        )

        mv = sampler.get_multiview_keyframes(100.5)
        self.assertEqual([f.camera_id for f in mv], ["rgb_front", "rgbd_head", "rgb_rear"])
        self.assertEqual(sampler.get_latest_for_camera(100.5, "rgb_front").image_b64, "RFRONT")

        sampler.set_multiview_mode("front_only")
        mv_front = sampler.get_multiview_keyframes(100.5)
        self.assertEqual([f.camera_id for f in mv_front], ["rgb_front"])

        # Adapter labels viewpoints clearly before image parts
        mock_rag = mock.MagicMock()
        mock_rag.scene_graph = FloorSceneGraph.from_yaml(DEFAULT_SCENE_GRAPH_PATH)
        adapter = LocalOmniAdapter(
            {
                "active_profile": "modular_bonsai_27b_nothink",
                "profiles": {
                    "modular_bonsai_27b_nothink": {
                        "runtime": "llama_cpp_openai",
                        "endpoint_url": "http://127.0.0.1:9999/v1",
                    }
                },
            },
            rag_engine=mock_rag,
        )
        msgs = adapter._build_messages(
            BrainRequest(query_text="前面是什么", audience_level="standard"),
            mv,
            rag_hits=[],
            scene_ctx="",
        )
        user_parts = msgs[-1]["content"]
        joined_text = " | ".join(p.get("text", "") for p in user_parts if isinstance(p, dict) and p.get("type") == "text")
        self.assertIn("主前视平视视角", joined_text)
        self.assertIn("头部俯视RGB-D视角", joined_text)
        self.assertIn("头部后视视角", joined_text)
        img_parts = [p for p in user_parts if isinstance(p, dict) and p.get("type") == "image_url"]
        self.assertEqual(len(img_parts), 3)

        # SlamMonitor never spoofs missing rgb_front with rgbd_head
        mon = SlamMonitor(ROOT)
        mon._camera_frames["rgbd_head"] = (b"\xff\xd8\xffFAKE", time.time(), True, 320, 240)
        self.assertFalse(mon.get_camera_snapshot("rgb_front")["available"])
        self.assertTrue(mon.get_camera_snapshot("rgbd_head")["available"])

    def test_mute_and_pause_mic_gating(self) -> None:
        bridge_node = X2MultimodalBridge.__new__(X2MultimodalBridge)
        bridge_node._robot_muted = False
        bridge_node._robot_paused = False
        bridge_node.block_mic_when_paused = True
        self.assertFalse(bridge_node.should_block_mic_pickup()[0])

        bridge_node._robot_muted = True
        blocked, reason = bridge_node.should_block_mic_pickup()
        self.assertTrue(blocked)
        self.assertEqual(reason, "muted")

        bridge_node._robot_muted = False
        bridge_node._robot_paused = True
        blocked_p, reason_p = bridge_node.should_block_mic_pickup()
        self.assertTrue(blocked_p)
        self.assertEqual(reason_p, "paused")

        with tempfile.TemporaryDirectory() as tmpdir:
            sc_path = self._copy_minimal_scene_workspace(tmpdir)
            console_bridge = TourConsoleBridge(scene_graph_path=sc_path, bridge_mode="standalone")
            console_bridge.execute_command("pause")
            ignored_res = console_bridge.interact_audio(b"RIFF", audio_source="onboard_mic")
            self.assertTrue(ignored_res["ignored"])
            self.assertEqual(ignored_res["reason"], "paused_block_mic")

            console_bridge.execute_command("resume")
            console_bridge.execute_command("mute")
            ignored_m = console_bridge.interact_audio(b"RIFF", audio_source="onboard_mic")
            self.assertTrue(ignored_m["ignored"])
            self.assertEqual(ignored_m["reason"], "muted")

    def test_bag_topic_selection_mapping_reloc_and_presets(self) -> None:
        rec = SafeBagRecorder(ROOT)
        mode_all, all_topics = rec.resolve_topics(mode="all", include_cameras=False)
        self.assertEqual(mode_all, "all")
        self.assertIn("/aima/hal/sensor/lidar_chest_front/lidar_pointcloud_down_sampling", all_topics)
        self.assertNotIn("/aima/hal/sensor/rgb_head_front_center/rgb_image/compressed", all_topics)

        _mode_cam, all_cam = rec.resolve_topics(mode="all", include_cameras=True)
        self.assertIn("/aima/hal/sensor/rgb_head_front_center/rgb_image/compressed", all_cam)

        _mode_c, custom = rec.resolve_topics(
            mode="custom",
            topics=["/aima/hal/sensor/lidar_chest_front/lidar_pointcloud_down_sampling", "/tf"],
        )
        self.assertEqual(custom, ["/aima/hal/sensor/lidar_chest_front/lidar_pointcloud_down_sampling", "/tf"])

        with self.assertRaises(ValueError):
            rec.resolve_topics(mode="custom", topics=["/malicious/topic"])

        with tempfile.TemporaryDirectory() as tmpdir:
            sc_path = self._copy_minimal_scene_workspace(tmpdir)
            console_bridge = TourConsoleBridge(scene_graph_path=sc_path, bridge_mode="standalone")
            topics_resp = console_bridge.list_bag_topics()
            self.assertGreaterEqual(len(topics_resp["topics"]), 8)

            m_start = console_bridge.start_slam_mapping(record_bag=False)
            self.assertTrue(m_start["success"])
            self.assertTrue(m_start["active"])

            save_res = console_bridge.save_slam_map("hall_v1")
            self.assertTrue(save_res["success"])
            maps_list = console_bridge.list_slam_maps()
            self.assertTrue(any(m["name"] == "hall_v1" for m in maps_list["maps"]))
            with self.assertRaises(ValueError):
                console_bridge.activate_slam_map("hall_v1")
            m_stop = console_bridge.stop_slam_mapping()
            self.assertFalse(m_stop["active"])
            act_res = console_bridge.activate_slam_map("hall_v1")
            self.assertTrue(act_res["success"])

            reloc = console_bridge.trigger_relocalization(mode="pose", x=1.5, y=-0.4, yaw=0.2)
            self.assertTrue(reloc["success"])

            presets = console_bridge.list_action_presets()
            self.assertEqual(len(presets["expressions"]), len(PRESET_EXPRESSIONS))
            self.assertEqual(len(presets["gestures"]), len(PRESET_GESTURES))
            self.assertGreaterEqual(len(PRESET_EXPRESSIONS), 10)
            self.assertGreaterEqual(len(PRESET_GESTURES), 10)

            costmap_png = console_bridge.get_slam_costmap_png("global")
            self.assertTrue(costmap_png.startswith(b"\x89PNG"))

    def test_scene_manager_routes_annotations_export_import(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            sc_path = self._copy_minimal_scene_workspace(tmpdir)
            bridge = TourConsoleBridge(scene_graph_path=sc_path, bridge_mode="standalone")

            # Custom multi-routes CRUD
            r1 = bridge.save_custom_route(name="重点展厅A线", room_ids=["1801", "1803", "1807"])
            self.assertTrue(r1["success"])
            rid = r1["route"]["route_id"]
            self.assertEqual(len(bridge.list_custom_routes()["custom_routes"]), 1)
            bridge.delete_custom_route(rid)
            self.assertEqual(len(bridge.list_custom_routes()["custom_routes"]), 0)

            # Create blank SLAM scene, activate, add room polygon + item POI + standby
            c_res = bridge.create_scene(
                scene_id="expo_hall",
                floor_name="一楼展厅",
                map_source="slam_grid",
                activate=True,
            )
            self.assertTrue(c_res["success"])
            self.assertEqual(bridge.get_status()["active_scene_id"], "expo_hall")
            self.assertEqual(bridge.list_rooms_and_pois()["rooms"], [])

            up_rm = bridge.upsert_scene_room(
                {
                    "room_id": "E01",
                    "name": "迎宾前区",
                    "polygon": [[0.0, 0.0], [3.0, 0.0], [3.0, 2.5], [0.0, 2.5]],
                }
            )
            self.assertTrue(up_rm["success"])
            up_poi = bridge.upsert_scene_poi(
                {
                    "poi_id": "poi_robot_arm",
                    "name": "桌面机械臂",
                    "room_id": "E01",
                    "pose": {"x": 1.2, "y": 1.0, "yaw": 0.5},
                }
            )
            self.assertTrue(up_poi["success"])
            bridge.set_scene_anchor(target_id="standby_point", use_live=False, x=0.4, y=0.3, yaw=0.0)
            rooms_info = bridge.list_rooms_and_pois()
            self.assertEqual(len(rooms_info["rooms"]), 1)
            self.assertEqual(len(rooms_info["rooms"][0]["polygon"]), 4)
            self.assertEqual(rooms_info["standby_point"]["x"], 0.4)

            # Export zip & re-import under a second id
            fname, blob = bridge.export_scene_bundle("expo_hall")
            self.assertEqual(fname, "expo_hall_scene_bundle.zip")
            imp = bridge.import_scene_bundle(blob, new_scene_id="expo_hall_copy", activate=False)
            self.assertTrue(imp["success"])

            # Zip Slip path traversal bundle must be rejected
            bad_buf = io.BytesIO()
            with zipfile.ZipFile(bad_buf, "w") as zf:
                zf.writestr("scene.yaml", "floor_name: x\nallow_empty_rooms: true\n")
                zf.writestr("maps/../../evil.txt", "pwned")
            with self.assertRaises(ValueError):
                bridge.import_scene_bundle(bad_buf.getvalue(), new_scene_id="evil_scene")

            # Cannot delete active or builtin scene; can delete inactive custom scene
            with self.assertRaises(ValueError):
                bridge.delete_scene("floor_18f")
            with self.assertRaises(ValueError):
                bridge.delete_scene("expo_hall")
            bridge.delete_scene("expo_hall_copy")
            bridge.activate_scene("floor_18f")
            bridge.delete_scene("expo_hall")

    def test_daily_dialogue_store_persistence_and_delete(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            store = DailyDialogueStore(Path(tmpdir))
            today = store.today_str()
            store.append({"seq": 1, "role": "user", "text": "旧日志", "source": "chat"}, date_str="2026-11-01")
            store.append(
                {
                    "seq": 2,
                    "role": "assistant",
                    "text": "今日回答",
                    "source": "chat",
                    "image_b64": "SUPER_LARGE_BASE64_SHOULD_STRIP",
                },
                date_str=today,
            )
            dates = store.list_dates()
            self.assertEqual([d["date"] for d in dates], sorted([today, "2026-11-01"], reverse=True))
            today_items = store.load_items(today)
            self.assertEqual(len(today_items), 1)
            self.assertNotIn("image_b64", today_items[0])
            self.assertTrue(today_items[0].get("has_media"))

            with self.assertRaises(ValueError):
                store.load_items("../etc")

            self.assertTrue(store.delete_date("2026-11-01"))
            self.assertEqual(len(store.list_dates()), 1)
            self.assertEqual(store.delete_all(), 1)
            self.assertEqual(store.list_dates(), [])

    @unittest.skipUnless(
        bool(importlib.util.find_spec("flask")),
        "Flask installed inside containers",
    )
    def test_v2_flask_unified_routes(self) -> None:
        from web_console import flask_app as flask_mod

        cl = flask_mod.flask_app.test_client()
        for path in (
            "/api/dialogue/dates",
            "/api/actions/presets",
            "/api/routes",
            "/api/scenes",
            "/api/mapping/bag/topics",
            "/api/mapping/maps",
            "/api/vision/config",
        ):
            r = cl.get(path)
            self.assertEqual(r.status_code, 200, f"flask GET {path} failed with {r.status_code}")


if __name__ == "__main__":
    unittest.main()
