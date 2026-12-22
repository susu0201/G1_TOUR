"""Regression tests for field-test fixes v3:
1. AimDK non-zero McControlArea gestures + LLM gesture/compound command execution
2. Orin-native stereo front camera + zero-buffer lazy camera decoding
3. Historical 3D pointcloud accumulation + LightweightLidarOdometry (IMU+ICP) + accumulate toggle
4. Recorded ROS2 bag discovery & replay playback engine (SafeBagPlayer)
5. Stripped fabricated 1801-1814 data + AI Knowledge Binding & KB source management
6. Flask & FastAPI route parity for all new endpoints
"""

from __future__ import annotations

import asyncio
import importlib.util
import json
import math
import shutil
import sys
import tempfile
import time
import unittest
from pathlib import Path
from types import SimpleNamespace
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


class TestFieldFixesV3(unittest.TestCase):
    def test_all_gestures_have_nonzero_control_area_and_llm_tools_have_gesture_enum(self) -> None:
        from agibot_x2_hal.aimdk_x2_hal import GESTURE_PRESET_MAP, AimDKX2HAL
        from brain_server.adapters.local_omni import _build_openai_tools, _infer_tool_calls, format_robot_telemetry_context

        for gid, (area_val, motion_val) in GESTURE_PRESET_MAP.items():
            self.assertNotEqual(area_val, 0, f"Gesture '{gid}' must not use McControlArea.NONE(0)")
            self.assertIn(area_val, {1, 2, 3, 4, 8, 11, *range(21, 49)})
            self.assertGreater(motion_val, 0)

        hal = AimDKX2HAL(enable_gestures=True)
        hal._mc_action_desc = "STAND_DEFAULT"
        hal._mc_action_value = 200
        self.assertTrue(hal.play_gesture("salute"))
        self.assertTrue(hal.set_head_expression("excited"))
        telem = hal.get_telemetry()
        self.assertEqual(telem["last_gesture_id"], "salute")
        self.assertEqual(telem["last_expression_id"], "excited")
        ctx = format_robot_telemetry_context(telem)
        self.assertIn("salute", ctx)
        self.assertIn("excited", ctx)

        tools = _build_openai_tools()
        by_name = {t["function"]["name"]: t["function"] for t in tools}
        g_enum = by_name["play_gesture"]["parameters"]["properties"]["gesture_id"]["enum"]
        for expected in ("wave_welcome", "salute", "clap", "bow_farewell", "nod", "shake_head"):
            self.assertIn(expected, g_enum)

        inferred = _infer_tool_calls("换个手势表情")
        names = [tc.name for tc in inferred]
        self.assertIn("play_gesture", names)
        self.assertIn("set_expression", names)

    def test_orin_native_front_camera_and_zero_buffer_lazy_decode(self) -> None:
        from web_console.slam_monitor import CAMERA_SOURCE_TOPICS, SlamMonitor

        self.assertEqual(
            CAMERA_SOURCE_TOPICS["rgb_front"],
            "/aima/hal/sensor/stereo_head_front_left/rgb_image/compressed",
        )
        with tempfile.TemporaryDirectory() as tmpdir:
            mon = SlamMonitor(Path(tmpdir))
            fake_jpeg = b"\xff\xd8\xff\xe0" + b"\x00" * 32 + b"\xff\xd9"
            # ROS callback must store raw bytes without invoking cv2 decode
            with mock.patch.object(mon, "_normalize_camera_frame", wraps=mon._normalize_camera_frame) as spy_norm:
                mon._on_compressed_camera("rgb_front", SimpleNamespace(data=fake_jpeg))
                self.assertEqual(spy_norm.call_count, 0)
                snap1 = mon.get_camera_snapshot("rgb_front")
                self.assertTrue(snap1["available"])
                self.assertEqual(spy_norm.call_count, 1)
                # Second snapshot for same seq hits lazy cache without re-decoding
                snap2 = mon.get_camera_snapshot("rgb_front")
                self.assertTrue(snap2["available"])
                self.assertEqual(spy_norm.call_count, 1)

            # Stale frame older than 2.5s must not be returned as live
            raw_b, _ts, seq = mon._camera_raw["rgb_front"]
            mon._camera_raw["rgb_front"] = (raw_b, time.time() - 4.0, seq)
            mon._camera_frames.pop("rgb_front", None)
            stale = mon.get_camera_snapshot("rgb_front")
            self.assertFalse(stale["available"])

    @unittest.skipUnless(bool(importlib.util.find_spec("numpy")), "numpy required for IMU+ICP odometry")
    def test_lightweight_imu_icp_odometry_and_historical_accumulation(self) -> None:
        import numpy as np
        from web_console.slam_monitor import LightweightLidarOdometry, SlamMonitor

        odom = LightweightLidarOdometry(cell_size=0.14)
        # Simulate IMU mounted with gravity along -Z (or any axis) rotating at +0.5 rad/s around gravity
        t = 100.0
        for _ in range(25):
            odom.on_imu(0.0, 0.0, -9.81, 0.0, 0.0, 0.0, t)
            t += 0.01
        for _ in range(20):
            odom.on_imu(0.0, 0.0, -9.81, 0.0, 0.0, -0.5, t)
            t += 0.05
        # Gravity-projected yaw should integrate ~ +0.5 rad cleanly
        self.assertGreater(odom._imu_yaw_accum, 0.35)

        # Build synthetic rectangular room wall points in base frame (z=1.0m)
        xs_front = np.full(60, 4.0, dtype=np.float32)
        ys_front = np.linspace(-3.0, 3.0, 60, dtype=np.float32)
        xs_side = np.linspace(0.5, 4.0, 40, dtype=np.float32)
        ys_side = np.full(40, 3.0, dtype=np.float32)
        pts0 = np.column_stack(
            [
                np.concatenate([xs_front, xs_side]),
                np.concatenate([ys_front, ys_side]),
                np.full(100, 1.0, dtype=np.float32),
            ]
        )

        with tempfile.TemporaryDirectory() as tmpdir:
            mon = SlamMonitor(Path(tmpdir))
            mon.clouds.ingest_xyz(pts0, frame_id="lidar_chest_front", is_chest_lidar=False, accumulate_map=True)
            n_first = mon.clouds._map.n
            self.assertGreater(n_first, 20)
            # Second scan shifted forward by +1.0m should ACCUMULATE rather than wipe previous map
            pts1 = pts0.copy()
            pts1[:, 0] += 1.0
            mon.clouds.ingest_xyz(pts1, frame_id="lidar_chest_front", is_chest_lidar=False, accumulate_map=True)
            self.assertGreater(mon.clouds._map.n, n_first)

            res_off = mon.set_accumulate_enabled(False)
            self.assertFalse(res_off["accumulate_enabled"])
            res_on = mon.set_accumulate_enabled(True)
            self.assertTrue(res_on["accumulate_enabled"])

    def test_safe_bag_player_discovery_and_playback_lifecycle(self) -> None:
        from web_console.slam_monitor import SafeBagPlayer

        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            bag_dir = root / "logs" / "bags" / "mapping_20261205_152920"
            bag_dir.mkdir(parents=True)
            (bag_dir / "mapping_20261205_152920_0.db3").write_bytes(b"SQLite format 3\x00" + b"0" * 1024)
            (bag_dir / "metadata.yaml").write_text(
                "rosbag2_bagfile_information:\n"
                "  storage_identifier: sqlite3\n"
                "  duration:\n"
                "    nanoseconds: 120000000000\n"
                "  message_count: 500\n"
                "  topics_with_message_count:\n"
                "    - topic_metadata:\n"
                "        name: /aima/hal/sensor/lidar_chest_front/lidar_pointcloud\n"
                "        type: sensor_msgs/msg/PointCloud2\n"
                "      message_count: 500\n",
                encoding="utf-8",
            )
            player = SafeBagPlayer(root)
            with mock.patch.object(player, "_bag_roots", return_value=[root / "logs" / "bags"]):
                bags = player.list_bags()
                self.assertEqual(len(bags), 1)
                self.assertEqual(bags[0]["name"], "mapping_20261205_152920")
                self.assertEqual(bags[0]["duration_s"], 120.0)
                self.assertEqual(bags[0]["topic_count"], 1)

                with mock.patch("shutil.which", return_value=None):
                    st_start = player.start("mapping_20261205_152920", rate=2.0, loop=True)
                    self.assertTrue(st_start["success"])
                    self.assertTrue(st_start["playing"])
                    self.assertEqual(st_start["rate"], 2.0)

                    st_pause = player.toggle_pause()
                    self.assertTrue(st_pause["paused"])
                    st_resume = player.toggle_pause()
                    self.assertFalse(st_resume["paused"])

                    st_stop = player.stop()
                    self.assertFalse(st_stop["playing"])

                with self.assertRaises(FileNotFoundError):
                    player.start("../etc/passwd")

    def test_clean_18f_production_data_and_ai_kb_binder_pipeline(self) -> None:
        from tour_guide_fsm.kb_binder import (
            ai_parse_material,
            apply_kb_bindings,
            delete_kb_source,
            list_kb_sources,
            parse_material_deterministic,
        )
        from tour_guide_fsm.scene_graph import DEFAULT_SCENE_GRAPH_PATH, FloorSceneGraph

        # Read-only integrity check on active production config (never assume static room count)
        prod_sg = FloorSceneGraph.from_yaml(DEFAULT_SCENE_GRAPH_PATH)
        self.assertGreaterEqual(len(prod_sg.rooms), 1)
        for dev in prod_sg.devices.values():
            self.assertIn(dev.room_id, prod_sg.rooms)
            self.assertTrue(dev.name.strip())

        # Deterministic & AI fallback parser on authentic lab material using empty 14-room skeleton fixture
        skeleton_fixture = ROOT / "tests/fixtures/empty_14room_skeleton.yaml"
        skel_sg = FloorSceneGraph.from_yaml(skeleton_fixture)
        self.assertEqual(len(skel_sg.rooms), 14)
        self.assertEqual(len(skel_sg.devices), 0)
        for room in skel_sg.rooms.values():
            self.assertEqual(room.summary, "")

        # Deterministic & AI fallback parser on authentic lab material
        sample_real = (
            "# 1801 具身智能真实展厅：展示课题组最新真实原型机。\n"
            "- 灵犀实训台：用于人形机器人全身协调测试。\n"
            "# 1805 机器人视觉实验间：开展多目深度感知研究。\n"
            "- 双目校准平台：用于高精度标定。\n"
        )
        parsed = asyncio.run(ai_parse_material(sample_real, known_rooms=["1801", "1805"], llm_endpoint=""))
        self.assertEqual(parsed["parser_mode"], "deterministic_fallback")
        self.assertEqual({r["room_id"] for r in parsed["rooms"]}, {"1801", "1805"})
        self.assertEqual(len(parsed["devices"]), 2)

        # Apply binding to isolated temp workspace -> updates YAML + generates raw .md + chunks.jsonl
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            sg_copy = tmp / "floor_scene_graph.yaml"
            shutil.copy2(skeleton_fixture, sg_copy)
            kb_raw = tmp / "kb" / "raw"
            kb_parsed = tmp / "kb" / "parsed"
            res = apply_kb_bindings(
                parsed,
                scene_graph_path=sg_copy,
                kb_raw_dir=kb_raw,
                kb_parsed_dir=kb_parsed,
                source_name="official_18f",
            )
            self.assertTrue(res["success"])
            self.assertEqual(res["rooms_updated"], 2)
            self.assertEqual(res["devices_updated"], 2)
            self.assertGreater(res["total_chunks"], 0)

            updated = FloorSceneGraph.from_yaml(sg_copy)
            self.assertEqual(updated.rooms["1801"].name, "具身智能真实展厅")
            self.assertEqual(len(updated.devices), 2)

            listed = list_kb_sources(kb_raw, kb_parsed)
            self.assertEqual([f["name"] for f in listed["files"]], ["official_18f.md"])

            del_res = delete_kb_source("official_18f.md", kb_raw_dir=kb_raw, kb_parsed_dir=kb_parsed)
            self.assertTrue(del_res["success"])
            self.assertEqual(del_res["total_chunks"], 0)

    @unittest.skipUnless(
        bool(importlib.util.find_spec("flask")),
        "Flask installed inside containers",
    )
    def test_new_v3_routes_flask_unified(self) -> None:
        from web_console import flask_app as fl_mod

        fl_client = fl_mod.flask_app.test_client()
        r_bags = fl_client.get("/api/mapping/bags")
        self.assertEqual(r_bags.status_code, 200)
        r_play_st = fl_client.get("/api/mapping/bag/play/status")
        self.assertEqual(r_play_st.status_code, 200)
        r_acc = fl_client.post("/api/slam/accumulate", json={"enabled": True})
        self.assertEqual(r_acc.status_code, 200)
        r_kb_src = fl_client.get("/api/kb/sources")
        self.assertEqual(r_kb_src.status_code, 200)
        r_parse = fl_client.post("/api/kb/ai_parse", json={"raw_text": "# 1801 测试真实房间：真实介绍\n- 真实设备：说明"})
        self.assertEqual(r_parse.status_code, 200)
        body = r_parse.get_json()
        self.assertTrue(any(r["room_id"] == "1801" for r in body["rooms"]))


if __name__ == "__main__":
    unittest.main()
