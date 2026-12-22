"""Comprehensive tests for Platform Upgrade v4:
1. Speaker volume control end-to-end (HAL, FSM, Brain LLM tool, API)
2. Concurrent Q&A + motion execution (compound intent extraction + early stream tool dispatch + dedup)
3. RViz vivid Global & Local Costmap synthesis & binary PNG endpoint headers
4. 2D Map Editor (PGM/PNG trinary edit + immutable new version) & 3D->2D Regrid
5. Multi-task mode switching (tour / inspection / general) + FastAPI & Flask full parity
"""

from __future__ import annotations

import base64
import importlib.util
import json
import sys
import tempfile
import threading
import time
import unittest
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
for p in (
    ROOT / "ros2_ws/src/agibot_x2_hal",
    ROOT / "ros2_ws/src/tour_guide_fsm",
    ROOT / "ros2_ws/src/tour_guide_bringup",
    ROOT / "services/brain_server",
    ROOT / "services/web_console",
):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))


class TestSpeakerVolumeControl(unittest.TestCase):
    def test_hal_mock_and_aimdk_volume_clamp_and_telemetry(self) -> None:
        from agibot_x2_hal.aimdk_x2_hal import AimDKX2HAL
        from agibot_x2_hal.mock_hal import MockX2HAL
        from brain_server.adapters.local_omni import format_robot_telemetry_context

        hal = MockX2HAL()
        self.assertEqual(hal.get_speaker_volume(), 70)
        self.assertTrue(hal.set_speaker_volume(85))
        self.assertEqual(hal.get_speaker_volume(), 85)
        self.assertTrue(hal.set_speaker_volume(150))
        self.assertEqual(hal.get_speaker_volume(), 100)
        self.assertTrue(hal.set_speaker_volume(-20))
        self.assertEqual(hal.get_speaker_volume(), 0)
        telem = hal.get_telemetry()
        self.assertEqual(telem["speaker_volume"], 0)

        aimdk = AimDKX2HAL()
        self.assertTrue(aimdk.set_speaker_volume(45))
        self.assertEqual(aimdk.get_speaker_volume(), 45)
        telem_a = aimdk.get_telemetry()
        self.assertEqual(telem_a["speaker_volume"], 45)
        ctx = format_robot_telemetry_context(telem_a)
        self.assertIn("扬声器音量 45%", ctx)

    def test_fsm_and_brain_volume_tool(self) -> None:
        from agibot_x2_hal.mock_hal import MockX2HAL
        from brain_server.adapters.local_omni import _build_openai_tools, _infer_tool_calls
        from tour_guide_fsm.behavior_tree import TourGuideStateMachine
        from tour_guide_fsm.scene_graph import FloorSceneGraph

        tools = _build_openai_tools()
        names = {t["function"]["name"] for t in tools}
        self.assertIn("set_volume", names)

        tc_up = _infer_tool_calls("声音大一点")
        self.assertTrue(any(t.name == "set_volume" and t.arguments.get("delta") == 15 for t in tc_up))
        tc_down = _infer_tool_calls("声音小一点")
        self.assertTrue(any(t.name == "set_volume" and t.arguments.get("delta") == -15 for t in tc_down))
        tc_abs = _infer_tool_calls("把音量调到55")
        self.assertTrue(any(t.name == "set_volume" and t.arguments.get("volume") == 55 for t in tc_abs))

        sg = FloorSceneGraph.from_yaml(ROOT / "config/floor_scene_graph.yaml")
        fsm = TourGuideStateMachine(scene_graph=sg, hal=MockX2HAL())
        res1 = fsm.handle_tool_call("set_volume", {"volume": 80})
        self.assertTrue(res1["success"])
        self.assertEqual(fsm.hal.get_speaker_volume(), 80)
        res2 = fsm.handle_tool_call("set_volume", {"delta": -15})
        self.assertTrue(res2["success"])
        self.assertEqual(fsm.hal.get_speaker_volume(), 65)
        self.assertEqual(fsm.get_status_dict()["hal"]["speaker_volume"], 65)


class TestConcurrentQAAndMotion(unittest.TestCase):
    def test_compound_question_and_motion_intent_extraction(self) -> None:
        from brain_server.adapters.local_omni import (
            _extract_explicit_compound_actions,
            _has_question_intent,
        )

        self.assertTrue(_has_question_intent("你现在电量还有多少？顺便向前走0.5米"))
        self.assertTrue(_has_question_intent("介绍一下前面这个实验室，然后向右转30度"))
        self.assertFalse(_has_question_intent("向前走半米"))

        actions = _extract_explicit_compound_actions("你现在在哪个房间？顺便向右转30度并且声音大一点", [])
        by_name = {tc.name: tc.arguments for tc in actions}
        self.assertIn("turn_body", by_name)
        self.assertAlmostEqual(float(by_name["turn_body"]["angle_deg"]), -30.0, places=1)
        self.assertIn("set_volume", by_name)
        self.assertEqual(by_name["set_volume"].get("delta"), 15)

        actions_move = _extract_explicit_compound_actions("介绍一下这里，同时往前走0.6米", [])
        self.assertTrue(
            any(tc.name == "move_relative" and abs(float(tc.arguments["dx_m"]) - 0.6) < 0.05 for tc in actions_move)
        )

    def test_stream_early_tool_dispatch_runs_concurrently_and_deduplicates(self) -> None:
        from web_console.state_bridge import TourConsoleBridge

        bridge = TourConsoleBridge(bridge_mode="standalone", brain_server_url="http://127.0.0.1:18080")
        bridge.fsm.set_locomotion_enabled(True)
        dispatched: list[tuple[str, dict]] = []
        done_ev = threading.Event()
        orig_exec = bridge._dispatch_tool_calls

        def spy_exec(calls):
            for c in calls:
                dispatched.append((c.get("name", ""), dict(c.get("arguments") or {})))
            res = orig_exec(calls)
            done_ev.set()
            return res

        with mock.patch.object(bridge, "_dispatch_tool_calls", side_effect=spy_exec):
            stream_state: dict = {
                "streamed_audio_chunks": 0,
                "turn_action_cue_applied": False,
                "partial_text_parts": [],
            }
            bridge._handle_stream_robot_item(
                {
                    "type": "tool_calls",
                    "turn_id": "turn_test_1",
                    "tool_calls": [
                        {"name": "move_relative", "arguments": {"dx_m": 0.3}},
                        {"name": "set_volume", "arguments": {"volume": 75}},
                    ],
                },
                speak_on_robot=False,
                stream_state=stream_state,
            )
            self.assertTrue(done_ev.wait(timeout=3.0), "Concurrent tool dispatch did not run promptly")
            if stream_state.get("early_tool_thread") is not None:
                stream_state["early_tool_thread"].join(timeout=2.0)

            self.assertEqual(len(dispatched), 2)
            self.assertEqual(bridge.hal.get_speaker_volume(), 75)

            # Finalize turn with the exact same tool_calls -> MUST NOT re-execute them!
            ctx = bridge._prepare_interaction_context(
                attach_recent_frames=False,
                image_b64="",
                enable_tts=False,
                image_reason="test",
                audio_mode=False,
            )
            finalized = bridge._finalize_interaction_turn(
                brain_resp={
                    "reply_text": "我现在电量充足，正在为您向前移动0.3米并调整音量。",
                    "tool_calls": [
                        {"name": "move_relative", "arguments": {"dx_m": 0.3}},
                        {"name": "set_volume", "arguments": {"volume": 75}},
                    ],
                },
                ctx=ctx,
                user_text="你电量多少？顺便向前走0.3米，音量调到75",
                source="chat",
                has_image=False,
                streamed_audio_chunks=0,
                turn_action_cue_applied=False,
                stream_state=stream_state,
            )
            self.assertEqual(len(dispatched), 2, "Tools dispatched during streaming must not be executed twice")
            self.assertEqual(len(finalized["tool_executions"]), 2)


class TestRvizCostmapsAndMapEditor(unittest.TestCase):
    @unittest.skipUnless(bool(importlib.util.find_spec("numpy")), "numpy required for costmap/map editor tests")
    def test_rviz_costmap_synthesis_global_and_local(self) -> None:
        from web_console.slam_monitor import SlamMonitor

        with tempfile.TemporaryDirectory() as tmpdir:
            mon = SlamMonitor(Path(tmpdir))
            g_meta, g_png = mon.get_costmap_png("global")
            l_meta, l_png = mon.get_costmap_png("local")

            self.assertTrue(g_png.startswith(b"\x89PNG\r\n\x1a\n"))
            self.assertTrue(l_png.startswith(b"\x89PNG\r\n\x1a\n"))
            self.assertGreater(g_meta["width"], 10)
            self.assertGreater(g_meta["height"], 10)
            self.assertGreater(l_meta["width"], 10)
            self.assertGreater(l_meta["height"], 10)
            self.assertEqual(len(g_meta["origin"]), 3)
            self.assertEqual(len(l_meta["origin"]), 3)
            self.assertGreater(g_meta["resolution"], 0.0)
            self.assertGreater(l_meta["resolution"], 0.0)
            self.assertTrue(
                "openloong_persistent_costmap" in g_meta["source"] or "synthesized" in g_meta["source"],
                f"Unexpected global costmap source: {g_meta['source']}",
            )
            self.assertIn("synthesized", l_meta["source"])

    @unittest.skipUnless(bool(importlib.util.find_spec("numpy")), "numpy required for map editor tests")
    def test_2d_map_editor_immutable_save_and_3d_regrid(self) -> None:
        import numpy as np  # type: ignore
        from web_console import map_editor
        from web_console.slam_monitor import SlamMonitor, encode_grayscale_png, project_points_to_grid

        with self.assertRaises(ValueError):
            map_editor.sanitize_map_name("../escape")
        with self.assertRaises(ValueError):
            map_editor.sanitize_map_name("")

        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            maps_dir = root / "maps"
            mon = SlamMonitor(root)
            saved = mon.save_current_map("lab_raw", scene_maps_dir=maps_dir)
            self.assertTrue(saved["success"])
            self.assertFalse(mon._active_map_name)
            with self.assertRaises(ValueError):
                mon.save_current_map('lab_raw', scene_maps_dir=maps_dir)
            raw_dir = maps_dir / "lab_raw"
            self.assertTrue((raw_dir / "map.pgm").is_file())
            self.assertTrue((raw_dir / "map.yaml").is_file())
            self.assertTrue((raw_dir / "map.png").is_file())
            self.assertTrue((raw_dir / "cloud.npy").is_file())

            # Read trinary grid for editor
            raw_bytes, w, h, res, origin = map_editor.get_map_edit_grid(maps_dir, "lab_raw")
            self.assertEqual(len(raw_bytes), w * h)
            self.assertGreater(res, 0.0)
            self.assertEqual(len(origin), 3)
            arr = np.frombuffer(raw_bytes, dtype=np.uint8).copy()
            self.assertTrue(set(np.unique(arr).tolist()).issubset({0, 205, 254}))

            # Paint a 5x5 obstacle block (ensure changed cells even if already 0) & save as new immutable version
            grid2d = arr.reshape((h, w))
            grid2d[2:7, 2:7] = np.where(grid2d[2:7, 2:7] == 0, 254, 0)
            raw_pgm_before = (raw_dir / "map.pgm").read_bytes()
            save_res = map_editor.save_edited_map(
                maps_dir,
                "lab_raw",
                "lab_edited",
                grid2d.tobytes(),
                encode_grayscale_png,
            )
            self.assertTrue(save_res["success"])
            self.assertEqual(save_res["name"], "lab_edited")
            # Source map must remain untouched
            self.assertEqual((raw_dir / "map.pgm").read_bytes(), raw_pgm_before)
            edited_detail = map_editor.get_map_detail(maps_dir, "lab_edited")
            self.assertTrue(edited_detail["has_cloud"])
            self.assertGreaterEqual(len(edited_detail["edits"]), 1)

            # 3D -> 2D Regrid
            regrid_res = map_editor.regrid_saved_map(
                maps_dir,
                "lab_raw",
                "lab_fine",
                res=0.10,
                obs_min=0.15,
                obs_max=2.1,
                inflate_m=0.1,
                project_fn=project_points_to_grid,
                encode_grayscale_png_fn=encode_grayscale_png,
            )
            self.assertTrue(regrid_res["success"])
            versions = {item['map']['map_version'] for item in (saved, save_res, regrid_res)}
            self.assertEqual(len(versions), 3)
            self.assertNotIn('', versions)
            self.assertEqual(regrid_res["name"], "lab_fine")
            self.assertAlmostEqual(regrid_res["map"]["resolution"], 0.10, places=3)
            self.assertTrue((maps_dir / "lab_fine" / "map.pgm").is_file())
            self.assertTrue((maps_dir / "lab_fine" / "map.yaml").is_file())

            # Delete edited version cleanly
            del_res = map_editor.delete_saved_map(maps_dir, "lab_edited")
            self.assertTrue(del_res["success"])
            self.assertFalse((maps_dir / "lab_edited").exists())
            self.assertTrue(raw_dir.is_dir())


class TestPlatformV4WebApiParity(unittest.TestCase):
    def _exercise_api(self, name: str, getter, poster, poster_raw, deleter) -> None:
        # 1. Speaker Volume
        rv_get = getter("/api/audio/volume")
        self.assertEqual(rv_get.status_code, 200, name)
        rv_set = poster("/api/audio/volume", {"volume": 65})
        self.assertEqual(rv_set.status_code, 200, name)
        body_v = rv_set.get_json() if hasattr(rv_set, "get_json") else rv_set.json()
        self.assertEqual(body_v["volume"], 65, name)

        # 2. Multi-task mode
        for mode in ("inspection", "general", "tour"):
            rm = poster("/api/task/mode", {"mode": mode})
            self.assertEqual(rm.status_code, 200, f"{name}:{mode}")
            bm = rm.get_json() if hasattr(rm, "get_json") else rm.json()
            self.assertEqual(bm["task_mode"], mode, name)
        rm_bad = poster("/api/task/mode", {"mode": "unknown_mode"})
        self.assertEqual(rm_bad.status_code, 400, name)

        # 3. RViz Global & Local Costmaps PNG + Headers
        for layer in ("global", "local"):
            rc = getter(f"/api/slam/costmap.png?layer={layer}")
            self.assertEqual(rc.status_code, 200, f"{name}:{layer}")
            data = rc.data if hasattr(rc, "data") else rc.content
            self.assertTrue(data.startswith(b"\x89PNG\r\n\x1a\n"), f"{name}:{layer}")
            headers = rc.headers
            for hdr in ("X-Origin", "X-Resolution", "X-Size", "X-Version", "X-Source"):
                self.assertIn(hdr, headers, f"{name}:{layer}:{hdr}")

        # 4. Selectable SLAM Engines (official / fast_lio / lightweight)
        re_eng = getter("/api/mapping/engines")
        self.assertEqual(re_eng.status_code, 200, name)
        beng = re_eng.get_json() if hasattr(re_eng, "get_json") else re_eng.json()
        eids = {e["id"] for e in beng.get("engines") or []}
        self.assertEqual(eids, {"official", "fast_lio", "lightweight"}, name)

        for eng in ("fast_lio", "official", "lightweight"):
            rsel = poster("/api/mapping/engine", {"engine": eng, "start_now": False})
            self.assertEqual(rsel.status_code, 200, f"{name}:{eng}")
            rstart = poster("/api/mapping/start", {"slam_engine": eng, "record_bag": False})
            self.assertEqual(rstart.status_code, 200, f"{name}:start:{eng}")
            rstop = poster("/api/mapping/stop", {})
            self.assertEqual(rstop.status_code, 200, f"{name}:stop:{eng}")
        rbad = poster("/api/mapping/engine", {"engine": "invalid_algo"})
        self.assertEqual(rbad.status_code, 400, name)

        # 5. Save -> Detail -> Grid -> Cloud -> Edit -> Regrid -> Delete
        base_name = f"ut_v4_{name}_{int(time.time() * 1000) % 100000}"
        edited_name = f"{base_name}_ed"
        regrid_name = f"{base_name}_rg"
        try:
            rs = poster("/api/mapping/save_map", {"map_name": base_name})
            self.assertEqual(rs.status_code, 200, name)

            rd = getter(f"/api/maps/{base_name}")
            self.assertEqual(rd.status_code, 200, name)
            bd = rd.get_json() if hasattr(rd, "get_json") else rd.json()
            self.assertEqual(bd["name"], base_name, name)

            rg = getter(f"/api/maps/{base_name}/grid.png")
            self.assertEqual(rg.status_code, 200, name)
            g_bytes = rg.data if hasattr(rg, "data") else rg.content
            self.assertTrue(g_bytes.startswith(b"\x89PNG\r\n\x1a\n"), name)

            rc_bin = getter(f"/api/maps/{base_name}/cloud.bin")
            self.assertEqual(rc_bin.status_code, 200, name)

            re_get = getter(f"/api/maps/{base_name}/edit/grid")
            self.assertEqual(re_get.status_code, 200, name)
            raw_cells = bytearray(re_get.data if hasattr(re_get, "data") else re_get.content)
            self.assertGreater(len(raw_cells), 0, name)
            raw_cells[0] = 254 if raw_cells[0] == 0 else 0
            re_save = poster_raw(
                f"/api/maps/{base_name}/edit/save?new_name={edited_name}",
                bytes(raw_cells),
            )
            self.assertEqual(re_save.status_code, 200, name)

            rr = poster(
                f"/api/maps/{base_name}/regrid",
                {"new_name": regrid_name, "res": 0.14, "obs_min": 0.15, "obs_max": 2.0, "inflate_m": 0.05},
            )
            self.assertEqual(rr.status_code, 200, name)
        finally:
            for nm in (edited_name, regrid_name, base_name):
                try:
                    deleter(f"/api/maps/{nm}")
                except Exception:
                    pass

    @unittest.skipUnless(
        bool(importlib.util.find_spec("flask")) and bool(importlib.util.find_spec("numpy")),
        "Flask + numpy required",
    )
    def test_flask_v4_routes(self) -> None:
        import shutil
        from web_console import flask_app as fl_mod
        from web_console.state_bridge import TourConsoleBridge

        with tempfile.TemporaryDirectory() as tmpdir:
            tmp_cfg = Path(tmpdir) / "config"
            tmp_cfg.mkdir(parents=True, exist_ok=True)
            tmp_sg = tmp_cfg / "floor_scene_graph.yaml"
            shutil.copy2(ROOT / "config/floor_scene_graph.yaml", tmp_sg)
            iso_bridge = TourConsoleBridge(scene_graph_path=tmp_sg, bridge_mode="standalone")
            with mock.patch.object(fl_mod, "bridge", iso_bridge):
                client = fl_mod.flask_app.test_client()
                self._exercise_api(
                    "flask",
                    lambda u: client.get(u),
                    lambda u, j: client.post(u, json=j),
                    lambda u, b: client.post(u, data=b, content_type="application/octet-stream"),
                    lambda u: client.delete(u),
                )


class TestSlamEngineAndX2ImuPreprocessor(unittest.TestCase):
    def test_x2_imu_preprocessor_rotation_and_unit_scaling(self) -> None:
        from tour_guide_bringup.x2_imu_preprocessor_node import (
            X2_IMU_TO_BODY_R,
            ImuSample,
            ImuUnitDetector,
            rotate_vec3,
        )

        # Raw E1R IMU (+X=up) reading ~1.0g along +X should rotate to +Z (~+9.80665 m/s^2)
        det = ImuUnitDetector(mode="auto", window_size=5, g_norm=9.80665)
        emitted = []
        for i in range(6):
            ax, ay, az = rotate_vec3(X2_IMU_TO_BODY_R, 1.0, 0.0, 0.0)
            ready, _ = det.process(ImuSample(stamp_s=1.0 + i * 0.01, ax=ax, ay=ay, az=az, gx=0.0, gy=0.0, gz=0.0))
            emitted.extend(ready)
        self.assertTrue(det.is_locked)
        self.assertAlmostEqual(det.scale or 0.0, 9.80665, places=3)
        self.assertEqual(len(emitted), 6)
        self.assertGreater(emitted[-1].az, 9.7)
        self.assertLess(abs(emitted[-1].ax), 0.15)
        self.assertLess(abs(emitted[-1].ay), 0.15)

        # Non-increasing timestamp should be dropped cleanly
        ready_dup, _ = det.process(ImuSample(stamp_s=1.05, ax=0.0, ay=0.0, az=1.0, gx=0.0, gy=0.0, gz=0.0))
        self.assertEqual(ready_dup, [])
        self.assertEqual(det.dropped_non_monotonic, 1)

    def test_slam_engine_manager_selection_and_validation(self) -> None:
        from web_console.slam_monitor import SlamEngineManager

        with tempfile.TemporaryDirectory() as tmpdir:
            mgr = SlamEngineManager(Path(tmpdir))
            st0 = mgr.status(ros_attached=False)
            self.assertEqual(st0["selected"], "fast_lio")
            self.assertEqual({e["id"] for e in st0["engines"]}, {"official", "fast_lio", "lightweight"})

            res_fl = mgr.ensure_started("fast_lio", ros_attached=False)
            self.assertTrue(res_fl["success"])
            self.assertEqual(mgr.status(ros_attached=False)["active"], "fast_lio")

            res_off = mgr.ensure_started("official", ros_attached=False)
            self.assertTrue(res_off["success"])
            self.assertEqual(mgr.status(ros_attached=False)["active"], "official")

            with self.assertRaises(ValueError):
                mgr.select_engine("nonexistent_slam")


if __name__ == "__main__":
    unittest.main()
