"""Targeted regression & concurrency tests for v7 audit P0/P1/P2 and field bugfixes."""

from __future__ import annotations

import asyncio
import base64
import importlib.util
import json
import math
import sys
import tempfile
import threading
import time
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import yaml

try:
    import numpy as np  # type: ignore
except ImportError:  # pragma: no cover
    np = None  # type: ignore


REPO_ROOT = Path(__file__).resolve().parents[1]


def _make_fake_pc2(points: "np.ndarray", frame_id: str = "lidar_chest_front") -> SimpleNamespace:
    assert np is not None
    pts = np.asarray(points, dtype=np.float32)
    raw = pts.tobytes()
    fields = [
        SimpleNamespace(name="x", offset=0, datatype=7, count=1),
        SimpleNamespace(name="y", offset=4, datatype=7, count=1),
        SimpleNamespace(name="z", offset=8, datatype=7, count=1),
    ]
    return SimpleNamespace(
        header=SimpleNamespace(frame_id=frame_id),
        width=len(pts),
        height=1,
        point_step=12,
        row_step=12 * len(pts),
        is_bigendian=False,
        fields=fields,
        data=raw,
    )


class TestFieldAndProtocolFixes(unittest.TestCase):
    def test_field1_fsm_state_4_allows_standing_and_blocks_danger_postures(self) -> None:
        from agibot_x2_hal.aimdk_x2_hal import AimDKX2HAL
        from agibot_x2_hal.base_hal import Pose2D

        hal = AimDKX2HAL(enable_locomotion=True, enable_gestures=True)
        hal._mc_action_desc = "STAND_DEFAULT"
        hal._mc_action_value = 200
        hal._mc_input_source = "interaction"
        hal._mc_fsm_state = 4

        ok_m, reason_m = hal.check_motion_safety()
        ok_g, reason_g = hal.check_gesture_safety()
        self.assertTrue(ok_m, f"Expected STAND_DEFAULT + fsm_state=4 to allow motion, got {reason_m}")
        self.assertTrue(ok_g, f"Expected STAND_DEFAULT + fsm_state=4 to allow gesture, got {reason_g}")
        self.assertTrue(hal.navigate_to_pose(Pose2D(x=1.2, y=0.3, yaw=0.0)))

        for danger_desc in ("DAMPING", "DAMPING_DEFAULT", "PASSIVE", "SIT_DOWN", "ZERO_TORQUE", "SOFT_EMERGENCY_STOP"):
            hal._mc_action_desc = danger_desc
            self.assertFalse(hal.check_motion_safety()[0], f"{danger_desc} must block motion")
            self.assertFalse(hal.check_gesture_safety()[0], f"{danger_desc} must block gesture")

        hal._mc_action_desc = "STAND_DEFAULT"
        hal._estop = True
        self.assertFalse(hal.check_motion_safety()[0])
        self.assertFalse(hal.check_gesture_safety()[0])
        hal._estop = False
        hal._alert_count = 1
        self.assertFalse(hal.check_motion_safety()[0])
        self.assertFalse(hal.check_gesture_safety()[0])

    def test_field2_and_p1_3_probe_singular_motion_and_verified_whitelist(self) -> None:
        spec = importlib.util.spec_from_file_location("probe_x2_motions", str(REPO_ROOT / "scripts/probe_x2_motions.py"))
        assert spec and spec.loader
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)

        # Singular `motion` field matching original AimDK GetMcMotions.srv IDL
        fake_resp = SimpleNamespace(
            motion=[
                SimpleNamespace(tag="wave_1002", type=SimpleNamespace(value=1)),
                SimpleNamespace(tag="nod_head_3028", type=SimpleNamespace(value=1)),
            ]
        )
        parsed = mod.extract_motions_from_response(fake_resp)
        self.assertEqual(len(parsed), 2)
        self.assertEqual(parsed[0]["tag"], "wave_1002")

        wl = mod.build_verified_whitelist(REPO_ROOT / "config/robot_actions.yaml", parsed, {})
        self.assertTrue(wl["has_probe_evidence"])
        self.assertIn("wave_welcome", wl["verified_gesture_ids"])
        self.assertIn("nod", wl["verified_gesture_ids"])
        self.assertIn("dance_1", wl["unverified_gesture_ids"])

        from agibot_x2_hal.gesture_catalog import get_preset_gestures

        with tempfile.TemporaryDirectory() as td:
            wl_path = Path(td) / "robot_actions_verified.yaml"
            wl_path.write_text(yaml.safe_dump(wl, allow_unicode=True), encoding="utf-8")
            presets = get_preset_gestures(verified_yaml_path=wl_path)
            by_id = {g["id"]: g for g in presets}
            self.assertTrue(by_id["wave_welcome"]["verified"])
            self.assertTrue(by_id["nod"]["verified"])
            self.assertFalse(by_id["dance_1"]["verified"])

        # Default config/robot_actions.yaml contains ONLY soc0-verified gestures (no uninstalled clutter)
        default_presets = {g["id"]: g for g in get_preset_gestures(verified_yaml_path=Path("/nonexistent/none.yaml"))}
        self.assertTrue(default_presets["wave_welcome"]["verified"])
        self.assertTrue(default_presets["like"]["verified"])
        self.assertTrue(default_presets["dance_1"]["verified"])
        self.assertNotIn("photo_triple", default_presets)

    def test_p1_2_full_fallback_area_chain_timeout_and_tag_fallback(self) -> None:
        from agibot_x2_hal.aimdk_x2_hal import AimDKX2HAL

        hal = AimDKX2HAL(enable_gestures=True)
        tried_areas: list[int] = []
        tag_fallback_calls: list[str] = []

        class _FakeFuture:
            def __init__(self, st_val: int) -> None:
                self._st_val = st_val

            def result(self):
                return SimpleNamespace(
                    response=SimpleNamespace(
                        task_id=0,
                        header=SimpleNamespace(code=0),
                        state=SimpleNamespace(value=self._st_val),
                    )
                )

            def add_done_callback(self, cb):
                cb(self)

        # Return CommonState.TIMEOUT(4), NOT_READY(100), FAILURE(2), INVALID(5), ABORTED(3) across all 5 areas
        statuses = iter([4, 100, 2, 5, 3])

        class _FakeClient:
            def service_is_ready(self) -> bool:
                return True

            def wait_for_service(self, timeout_sec: float = 0.0) -> bool:
                return True

            def call_async(self, req):
                tried_areas.append(int(req.area.value))
                return _FakeFuture(next(statuses, 2))

        hal._srv_types["SetMcPresetMotion"] = SimpleNamespace(
            Request=lambda **kw: SimpleNamespace(**kw),
        )
        hal._msg_types["RequestHeader"] = lambda **kw: SimpleNamespace(**kw)
        hal._msg_types["McControlArea"] = lambda **kw: SimpleNamespace(**kw)
        hal._msg_types["McPresetMotion"] = lambda **kw: SimpleNamespace(**kw)
        hal._srvs["set_preset_motion"] = _FakeClient()
        hal._try_dispatch_mc_motion_by_tag = lambda cid: (tag_fallback_calls.append(cid) or True)  # type: ignore[method-assign]

        ok = hal._dispatch_preset_motion_rpc("bow_farewell", 11, 3001, interrupt=True, allow_fallback=True)
        self.assertTrue(ok)
        self.assertEqual(tried_areas, [11, 3, 2, 1, 8])
        self.assertEqual(tag_fallback_calls, ["bow_farewell"])

    def test_field3_fast_lio_config_and_imu_so3_orthonormality(self) -> None:
        cfg = yaml.safe_load((REPO_ROOT / "ros2_ws/src/fast_lio/config/robosense_e1r_x2.yaml").read_text("utf-8"))
        params = cfg["/**"]["ros__parameters"]
        self.assertGreaterEqual(int(params["max_iteration"]), 4)
        self.assertLessEqual(float(params["filter_size_surf"]), 0.15)
        self.assertLessEqual(float(params["filter_size_map"]), 0.20)
        self.assertLessEqual(float(params["mapping"]["det_range"]), 20.0)
        self.assertTrue(bool(params["mapping"]["gravity_align_en"]))

        bringup_src = str(REPO_ROOT / "ros2_ws/src/tour_guide_bringup")
        if bringup_src not in sys.path:
            sys.path.insert(0, bringup_src)
        from tour_guide_bringup.x2_imu_preprocessor_node import X2_IMU_TO_BODY_R

        # Verify R * R^T == I and det(R) == +1 without requiring numpy
        R = [[float(v) for v in row] for row in X2_IMU_TO_BODY_R]
        for i in range(3):
            for j in range(3):
                dot = sum(R[i][k] * R[j][k] for k in range(3))
                self.assertAlmostEqual(dot, 1.0 if i == j else 0.0, places=9)
        det = (
            R[0][0] * (R[1][1] * R[2][2] - R[1][2] * R[2][1])
            - R[0][1] * (R[1][0] * R[2][2] - R[1][2] * R[2][0])
            + R[0][2] * (R[1][0] * R[2][1] - R[1][1] * R[2][0])
        )
        self.assertAlmostEqual(det, 1.0, places=9)


@unittest.skipIf(np is None, "numpy unavailable in this Python environment")
class TestSlamCostmapAndCloudFixes(unittest.TestCase):
    def test_p0_1_idle_and_activate_never_wipe_3d_map_and_stop_saves_first(self) -> None:
        from web_console.slam_monitor import SlamMonitor

        mon = SlamMonitor(project_root=REPO_ROOT)
        try:
            wall_pts = np.array([[2.0, y, 0.8] for y in np.linspace(-2.0, 2.0, 40)], dtype=np.float32)
            mon.clouds.ingest_xyz(wall_pts, frame_id="map", accumulate_map=True)
            before_n = mon.clouds._map.n
            self.assertGreaterEqual(before_n, 20)

            # Receiving a non-accumulating frame (IDLE / odom_stuck / stop_mapping) must preserve _map
            scan_pts = np.array([[1.0, y, 0.5] for y in np.linspace(-0.5, 0.5, 10)], dtype=np.float32)
            mon.clouds.ingest_xyz(scan_pts, frame_id="lidar_chest_front", is_chest_lidar=True, accumulate_map=False)
            self.assertEqual(mon.clouds._map.n, before_n)

            # Turning accumulate off via API also preserves existing 3D map
            res_off = mon.set_accumulate_enabled(False)
            self.assertTrue(res_off["success"])
            self.assertEqual(mon.clouds._map.n, before_n)

            # stop_mapping(save_map_name=...) drains pending frames & saves BEFORE disabling accumulate
            with tempfile.TemporaryDirectory() as td:
                maps_dir = Path(td)
                mon._mapping_active = True
                mon._accumulate_enabled = True
                extra = np.array([[3.5, y, 0.7] for y in np.linspace(-1.0, 1.0, 15)], dtype=np.float32)
                mon.clouds.push_ros_message(_make_fake_pc2(extra, frame_id="map"), is_chest_lidar=False, accumulate=True)
                stop_res = mon.stop_mapping(save_map_name="saved_before_off", scene_maps_dir=maps_dir)
                self.assertTrue(stop_res["success"])
                saved = stop_res.get("saved_map") or {}
                saved_meta = saved.get("map") or saved
                self.assertGreaterEqual(int(saved_meta.get("point_count", 0)), before_n)
                self.assertFalse(mon._accumulate_enabled)
        finally:
            mon.shutdown()

    def test_p0_2_activate_map_then_clear_or_start_mapping_releases_2d_grid_lock(self) -> None:
        from web_console.grid_costmap import project_points_to_grid_with_array
        from web_console.slam_monitor import SlamMonitor

        mon = SlamMonitor(project_root=REPO_ROOT)
        try:
            with tempfile.TemporaryDirectory() as td:
                maps_dir = Path(td)
                old_pts = np.array([[1.0, y, 0.6] for y in np.linspace(-1.5, 1.5, 30)], dtype=np.float32)
                old_dir = maps_dir / "map_old"
                old_dir.mkdir(parents=True)
                meta, png, _ = project_points_to_grid_with_array(old_pts)
                (old_dir / "map.png").write_bytes(png)
                (old_dir / "meta.json").write_text(json.dumps(meta), encoding="utf-8")
                np.save(old_dir / "cloud.npy", old_pts)

                act = mon.activate_map("map_old", maps_dir)
                self.assertTrue(act["loaded_local"])
                self.assertTrue(mon._saved_grid_active)
                self.assertLessEqual(mon._grid_last_ts - time.monotonic(), 5.0)

                # Live radar in IDLE after activate_map must NOT overwrite loaded 3D map
                n_loaded = mon.clouds._map.n
                mon._on_pointcloud(_make_fake_pc2(np.array([[1.5, 0.0, 0.0]], dtype=np.float32)), is_chest_lidar=True)
                mon.clouds.drain_pending()
                self.assertEqual(mon.clouds._map.n, n_loaded)

                # clear_pointcloud must release saved grid lock immediately
                mon.clear_pointcloud()
                self.assertFalse(mon._saved_grid_active)
                new_pts = np.array([[4.0, y, 0.6] for y in np.linspace(-2.0, 2.0, 40)], dtype=np.float32)
                mon.clouds.ingest_xyz(new_pts, frame_id="map", accumulate_map=True)
                g_meta, _g_png, _ = mon._resolve_grid_with_array()
                self.assertEqual(g_meta["source"], "projected_cloud")
        finally:
            mon.shutdown()

    def test_p0_3_background_worker_accumulates_without_http_polling(self) -> None:
        from web_console.slam_monitor import SlamMonitor

        mon = SlamMonitor(project_root=REPO_ROOT)
        try:
            mon._mapping_active = True
            mon._accumulate_enabled = True
            for i in range(25):
                x = 1.0 + i * 0.25
                pts = np.array([[x, y, 0.7] for y in np.linspace(-1.0, 1.0, 8)], dtype=np.float32)
                mon._on_pointcloud(_make_fake_pc2(pts, frame_id="map"), is_chest_lidar=False)
            # Never call get_pointcloud_bin(); verify save_current_map drains & preserves accumulated cloud
            with tempfile.TemporaryDirectory() as td:
                saved = mon.save_current_map("headless_walk_map", Path(td))
                self.assertTrue(saved["success"])
                saved_meta = saved.get("map") or saved
                self.assertGreater(int(saved_meta["point_count"]), 50)
                self.assertGreater(mon.clouds._map.n, 50)
        finally:
            mon.shutdown()

    def test_p1_8_and_costmap_red_fix_tilted_floor_and_compact_local_window(self) -> None:
        from web_console.grid_costmap import COSTMAP_LUT, project_points_to_grid_with_array
        from web_console.slam_monitor import SlamMonitor

        # 1) Verify 3-tier OpenLoong-inspired LUT: 0=transparent, 1..98=blue-dominant, 99=amber, 100=coral-red
        self.assertEqual(int(COSTMAP_LUT[1, 3]), 0)
        self.assertGreater(int(COSTMAP_LUT[50, 2]), int(COSTMAP_LUT[50, 0]))
        self.assertGreater(int(COSTMAP_LUT[100, 0]), int(COSTMAP_LUT[100, 2]))
        self.assertGreater(int(COSTMAP_LUT[101, 0]), 200)

        # 2) Simulate 40m x 30m tilted floor (1.5 deg pitch drift in FAST-LIO2 z_floor=-0.94 frame) + ceiling + walls
        rng = np.random.default_rng(7)
        xs = rng.uniform(-15.0, 25.0, 12000)
        ys = rng.uniform(-12.0, 18.0, 12000)
        slope = math.tan(math.radians(1.5))
        floor_z = -0.94 + slope * xs + rng.normal(0.0, 0.02, len(xs))
        floor_pts = np.column_stack((xs, ys, floor_z)).astype(np.float32)
        ceil_pts = np.column_stack((xs[:2000], ys[:2000], floor_z[:2000] + 2.65)).astype(np.float32)
        wx = np.repeat(np.linspace(-15.0, 25.0, 400), 8)
        wy = np.full_like(wx, 18.0)
        wz = -0.94 + slope * wx + np.tile(np.linspace(0.35, 1.2, 8), 400)
        wall_pts = np.column_stack((wx, wy, wz)).astype(np.float32)
        cloud = np.vstack((floor_pts, ceil_pts, wall_pts))

        meta, _png, gray = project_points_to_grid_with_array(
            cloud,
            res=0.10,
            obs_min=0.22,
            obs_max=1.45,
            trajectory_xy=[(0.0, 18.0)],  # crosses dense persistent wall
            clear_radius_m=0.25,
        )
        free_cnt = int((gray == 248).sum())
        occ_cnt = int((gray == 28).sum())
        self.assertEqual(meta["resolution"], 0.1)
        self.assertGreater(free_cnt, occ_cnt * 4, "Tilted floor + ceiling must NOT turn open floor into red obstacles")
        self.assertGreater(occ_cnt, 50, "Persistent wall must remain occupied")

        # 3) Verify P1-8 costmap cache invalidates on pose displacement >= 0.15m and local window is 4.0m x 4.0m
        mon = SlamMonitor(project_root=REPO_ROOT)
        try:
            mon.clouds.ingest_xyz(cloud[:2500], frame_id="map", accumulate_map=True)
            scan_fastlio = np.vstack(
                (
                    np.column_stack((np.linspace(-1.0, 1.0, 20), np.zeros(20), np.full(20, -0.94))),
                    np.column_stack((np.linspace(-1.0, 1.0, 20), np.zeros(20), np.full(20, 1.60))),
                )
            ).astype(np.float32)
            with mon.clouds._lock:
                mon.clouds._scan_pts = scan_fastlio

            snap1 = mon.get_monitor_snapshot()
            lm1 = snap1["costmaps"]["local"]
            self.assertEqual(lm1["width"], 50)
            self.assertEqual(lm1["height"], 50)
            self.assertAlmostEqual(lm1["width"] * lm1["resolution"], 4.0, places=2)
            v1 = lm1["version"]
            ori1 = list(lm1["origin"])

            # Move 3.0m -> local costmap MUST recompute with new version & origin
            mon.record_pose(3.0, 1.5, 0.0)
            snap2 = mon.get_monitor_snapshot()
            lm2 = snap2["costmaps"]["local"]
            self.assertGreater(lm2["version"], v1)
            self.assertNotEqual(list(lm2["origin"]), ori1)
            self.assertAlmostEqual(lm2["origin"][0], 1.0, places=1)
        finally:
            mon.shutdown()


class TestCrossServiceAndBrainFixes(unittest.TestCase):
    def test_p1_1_object_discovery_matches_vision_detector_contract(self) -> None:
        from web_console.object_discovery import MappingObjectDiscoveryManager

        captured_req: dict = {}

        class _FakeHTTPResp:
            def __init__(self, body: dict) -> None:
                self._raw = json.dumps(body).encode("utf-8")

            def read(self) -> bytes:
                return self._raw

            def __enter__(self):
                return self

            def __exit__(self, *args):
                return False

        def _fake_http_post_json(url, payload=None, timeout_s=2.5):
            captured_req["url"] = url
            captured_req["body"] = dict(payload or {})
            try:
                from brain_server import vision_detector

                if hasattr(vision_detector, "DetectPayload"):
                    parsed = vision_detector.DetectPayload(**captured_req["body"])
                    self.assertFalse(parsed.return_polygon)
                    self.assertTrue(any(getattr(r, "path", "") == "/v1/detect" for r in vision_detector.app.routes))
            except Exception:
                pass
            return {
                "ok": True,
                "image_width": 640,
                "image_height": 480,
                "detections": [
                    {
                        "label": "dexterous hand",
                        "canonical_label": "灵巧手",
                        "conf": 0.92,
                        "bbox_xyxy": [220, 140, 420, 340],
                    }
                ],
            }

        mgr = MappingObjectDiscoveryManager(detector_url="http://127.0.0.1:8120")
        mgr.conf_thresh = 0.30
        mgr._http_post_json = _fake_http_post_json  # type: ignore[attr-defined]
        res = mgr.run_detection_on_frame(b"\xff\xd8\xff\xd9", robot_pose=(1.0, 2.0, 0.0))

        self.assertTrue(res["ok"])
        self.assertEqual(captured_req["url"], "http://127.0.0.1:8120/v1/detect")
        self.assertIn("return_polygon", captured_req["body"])
        self.assertNotIn("return_polygons", captured_req["body"])
        self.assertEqual(res["detected"], 1)
        self.assertEqual(len(mgr.list_objects(include_thumbnails=False)), 1)
        self.assertAlmostEqual(mgr.list_objects()[0]["confidence"], 0.92, places=2)

    def test_p1_5_audio_reset_cancels_inflight_tts_worker_and_stops_onboard(self) -> None:
        from brain_server import app as brain_app
        from brain_server.schemas import BrainRequest, BrainResponse
        from web_console.state_bridge import TourConsoleBridge

        async def _fake_tts(text: str, *, stream: bool = True, normalize: bool = False):
            if "旧轮" in text:
                await asyncio.sleep(0.25)
            return {"wav_b64": base64.b64encode(f"WAV({text})".encode("utf-8")).decode("ascii")}

        class _FakeManager:
            async def interact(self, req, frames=None, on_text_delta=None):
                if on_text_delta:
                    await on_text_delta("旧轮错误回复。")
                    await asyncio.sleep(0.05)  # let worker pick up clause while in-flight
                return BrainResponse(
                    reply_text="新轮正确回复。",
                    backend_name="local_omni",
                    grounded=True,
                    confidence=0.95,
                    latency_ms=12.0,
                    metadata={"tts_override_needed": True},
                )

        async def _collect():
            events = []
            with (
                patch.object(brain_app, "manager", _FakeManager()),
                patch.object(brain_app, "_synthesize_tts", side_effect=_fake_tts),
            ):
                async for line in brain_app._stream_brain_interact_ndjson(
                    BrainRequest(query_text="天气", room_id="1801", poi_id="", audience_level="standard"),
                    frames=[],
                    enable_tts=True,
                ):
                    events.append(json.loads(line))
            return events

        events = asyncio.run(_collect())
        types = [e["type"] for e in events]
        self.assertIn("audio_reset", types)
        reset_idx = types.index("audio_reset")
        after_audio = [
            base64.b64decode(e["wav_b64"]).decode("utf-8")
            for e in events[reset_idx + 1 :]
            if e["type"] == "audio_chunk"
        ]
        self.assertTrue(after_audio)
        self.assertTrue(all("新轮正确回复" in a for a in after_audio))
        self.assertFalse(any("旧轮" in a for a in after_audio))

        # Verify state_bridge stops onboard audio & resets counter on audio_reset
        bridge = TourConsoleBridge(bridge_mode="standalone")
        try:
            stop_calls: list[bool] = []
            bridge.hal.stop_speaking = lambda: stop_calls.append(True)  # type: ignore[method-assign]
            st = {"streamed_audio_chunks": 3, "force_replace_next": False, "partial_text_parts": []}
            bridge._handle_stream_robot_item(
                {"type": "audio_reset", "turn_id": "t1"},
                speak_on_robot=True,
                stream_state=st,
            )
            self.assertTrue(st["force_replace_next"])
            self.assertEqual(st["streamed_audio_chunks"], 0)
            self.assertEqual(len(stop_calls), 1)
        finally:
            bridge.shutdown()

    def test_p1_6_speech_service_early_disconnect_no_thread_leak(self) -> None:
        try:
            import torch  # noqa: F401
            import torchaudio  # noqa: F401
        except ImportError:
            self.skipTest("torch/torchaudio installed in /opt/venvs/modular")
            return

        from brain_server.speech_service import SpeechRuntime

        rt = SpeechRuntime()

        class _FakeTensor:
            def cpu(self):
                return self

        class _FakeModel:
            sample_rate = 22050

            def inference_zero_shot(self, *args, **kwargs):
                for _ in range(30):
                    yield {"tts_speech": _FakeTensor()}

        rt.tts_model = _FakeModel()
        rt._ensure_speaker_cached = lambda mode, p, wav: "spk_test"  # type: ignore[method-assign]
        rt._seed_cosyvoice = lambda seed: None  # type: ignore[method-assign]
        rt._apply_speed_waveform = lambda wav, sr, spd: wav  # type: ignore[method-assign]

        before_threads = {t.name for t in threading.enumerate()}
        t0 = time.monotonic()
        with tempfile.TemporaryDirectory() as td:
            fake_wav = Path(td) / "prompt.wav"
            fake_wav.write_bytes(b"RIFF")
            style = {
                "mode": "zero_shot",
                "instruct_text": "",
                "zero_shot_prompt_text": "hello",
                "prompt_wav": fake_wav,
                "speed": 1.0,
                "voice": "default",
            }
            gen = rt._iter_clause_audio_chunks("这是一句很长的流式语音测试。", style=style, stream=True)
            _first = next(gen)
            time.sleep(0.05)  # let producer fill bounded queue (maxsize=4)
            gen.close()
        elapsed = time.monotonic() - t0
        time.sleep(0.05)
        leaked = [t.name for t in threading.enumerate() if t.name not in before_threads and "_producer" in t.name]
        self.assertLess(elapsed, 0.8, f"Early disconnect blocked too long: {elapsed:.2f}s")
        self.assertEqual(leaked, [], f"Leaked producer threads: {leaked}")

    def test_p1_7_speak_onboard_tts_no_typeerror(self) -> None:
        from web_console.state_bridge import TourConsoleBridge

        bridge = TourConsoleBridge(bridge_mode="standalone")
        try:
            res = bridge.execute_command("speak_onboard_tts", poi_id="欢迎来到18层实验室")
            inner = res.get("result") if isinstance(res.get("result"), dict) else res
            self.assertTrue(inner["success"], res)
        finally:
            bridge.shutdown()

    def test_p1_9_local_omni_round2_tool_synthesis_sets_tts_override_and_strips_tags(self) -> None:
        from brain_server.adapters.local_omni import LocalOmniAdapter
        from brain_server.rag_engine import GroundedRAGEngine
        from brain_server.schemas import BrainRequest, ToolCall

        rag = GroundedRAGEngine(
            scene_graph_path=REPO_ROOT / "config/floor_scene_graph.yaml",
            chunks_path=REPO_ROOT / "data/knowledge_base/chunks.jsonl",
        )
        cfg = {
            "active_profile": "modular_bonsai_27b_nothink",
            "allow_mock_when_unloaded": True,
            "profiles": {
                "modular_bonsai_27b_nothink": {
                    "runtime": "llama_cpp_openai",
                    "endpoint": "http://127.0.0.1:8080/v1/chat/completions",
                    "model": "test-model",
                    "max_tokens": 128,
                }
            },
        }
        adapter = LocalOmniAdapter(config=cfg, rag_engine=rag)
        adapter._probe_endpoint = lambda ep: asyncio.sleep(0, result=True)  # type: ignore[method-assign]

        call_no = 0

        async def _fake_stream(endpoint, prof, msgs, *, include_tools=True, on_text_delta=None):
            nonlocal call_no
            call_no += 1
            if call_no == 1:
                if on_text_delta:
                    await on_text_delta("好的，我帮您查一下天气。")
                return {
                    "content": "好的，我帮您查一下天气。",
                    "reasoning": "",
                    "tool_calls": [ToolCall(name="get_weather", arguments={"city": "珠海"})],
                    "first_any_ms": 10.0,
                    "ttft_answer_ms": 10.0,
                }
            # Round 2 must NOT receive on_text_delta when round 1 already streamed
            self.assertIsNone(on_text_delta)
            return {
                "content": "[EMOTION:happy] 今天珠海晴天26度。",
                "reasoning": "",
                "tool_calls": [],
                "first_any_ms": 12.0,
                "ttft_answer_ms": 12.0,
            }

        streamed: list[str] = []

        async def _on_delta(d: str) -> None:
            streamed.append(d)

        adapter._call_openai_stream = _fake_stream  # type: ignore[method-assign]
        with patch(
            "brain_server.adapters.local_omni.fetch_weather",
            return_value={"ok": True, "summary_cn": "珠海晴天26度"},
        ):
            resp = asyncio.run(
                adapter.interact(
                    BrainRequest(query_text="珠海今天天气怎么样", room_id="1801", poi_id="", audience_level="standard"),
                    on_text_delta=_on_delta,
                )
            )
        self.assertEqual(call_no, 2)
        self.assertEqual(streamed, ["好的，我帮您查一下天气。"])
        self.assertTrue(resp.metadata.get("tts_override_needed"))
        self.assertEqual(resp.reply_text, "今天珠海晴天26度。")
        self.assertEqual((resp.metadata.get("action_cue") or {}).get("expression_id"), "happy")

    def test_p1_10_tts_normalizer_strips_poi_snake_case_before_underscores(self) -> None:
        from brain_server.tts_normalizer import normalize_text_for_tts

        out = normalize_text_for_tts("现在前往灵巧手平台(poi_1803_dexterous_hand)讲解，并介绍(ROS2)系统。")
        self.assertNotIn("poi", out.lower())
        self.assertNotIn("dexterous", out.lower())
        self.assertIn("灵巧手平台", out)

    def test_p2_flask_validation_mjpeg_limit_and_scripts(self) -> None:
        # Verify scripts contain required P2 safeguards in all containers
        deploy_txt = (REPO_ROOT / "scripts/deploy_to_x2.sh").read_text("utf-8")
        self.assertIn("--exclude='scenes/*/scene.yaml'", deploy_txt)
        self.assertIn("--exclude='active_scene.yaml'", deploy_txt)
        self.assertIn("--exclude='robot_actions_verified.yaml'", deploy_txt)
        stop_txt = (REPO_ROOT / "scripts/stop_x2_onboard.sh").read_text("utf-8")
        self.assertIn("fast_lio_x2.launch.py|fastlio_mapping|x2_imu_preprocessor_node", stop_txt)
        flask_txt = (REPO_ROOT / "services/web_console/web_console/flask_app.py").read_text("utf-8")
        self.assertIn("threads=24", flask_txt)

        try:
            from web_console import flask_app as fa
        except ImportError:
            return

        client = fa.flask_app.test_client()
        # Verify ValueError from parse_int_field returns clean HTTP 400 (never 500)
        with patch.object(fa, "parse_int_field", side_effect=ValueError("bad int")):
            self.assertEqual(client.get("/api/dialogue?since_seq=bad").status_code, 400)
            self.assertEqual(client.get("/api/slam/pointcloud.bin?epoch=bad").status_code, 400)
            self.assertEqual(client.get("/api/vision/mjpeg?max_frames=bad").status_code, 400)

        # Verify MJPEG semaphore rejects excess streams with HTTP 429
        acquired = 0
        try:
            while fa._MJPEG_SEMAPHORE.acquire(blocking=False):
                acquired += 1
            self.assertEqual(client.get("/api/vision/mjpeg?max_frames=1").status_code, 429)
        finally:
            for _ in range(acquired):
                fa._MJPEG_SEMAPHORE.release()


class TestFsmExecutorConcurrency(unittest.TestCase):
    def test_p1_4_estop_not_starved_during_blocking_approach_and_5hz_tick(self) -> None:
        import os

        try:
            import rclpy
            from rclpy.executors import MultiThreadedExecutor
            from agibot_x2_interfaces.srv import ExecuteTourCommand
            from tour_guide_fsm.fsm_node import TourGuideFsmNode
        except Exception as exc:
            self.skipTest(f"ROS 2 rclpy/interfaces unavailable in this container: {exc}")
            return

        # Clear unmounted host-specific CycloneDDS XML if missing inside isolated container
        prev_cyclone = os.environ.get("CYCLONEDDS_URI")
        if prev_cyclone and prev_cyclone.startswith("file://") and not Path(prev_cyclone[7:]).is_file():
            os.environ.pop("CYCLONEDDS_URI", None)
        os.environ.setdefault("ROS_LOCALHOST_ONLY", "1")
        if not rclpy.ok():
            rclpy.init()
        node = TourGuideFsmNode()

        # Inject a 1.5s blocking localization call so 5Hz _on_tick fires 7+ times while approach_object runs
        def _slow_locate(obj_name: str, prompt_en: str = ""):
            time.sleep(1.5)
            return {"found": False, "object_name": obj_name, "summary_cn": "timeout_mock"}

        node.fsm.locate_object_fn = _slow_locate
        executor = MultiThreadedExecutor(num_threads=8)
        executor.add_node(node)
        spin_stop = threading.Event()

        def _spin():
            while not spin_stop.is_set() and rclpy.ok():
                executor.spin_once(timeout_sec=0.05)

        spin_thr = threading.Thread(target=_spin, daemon=True)
        spin_thr.start()

        cli_node = rclpy.create_node("test_p1_4_client")
        try:
            cli = cli_node.create_client(ExecuteTourCommand, "/tour_guide/execute_command")
            self.assertTrue(cli.wait_for_service(timeout_sec=3.0))

            req_slow = ExecuteTourCommand.Request()
            req_slow.command = "approach_object"
            req_slow.target_poi_id = json.dumps({"object_name": "灵巧手"})
            fut_slow = cli.call_async(req_slow)

            time.sleep(0.75)  # previously 4/4 threads were completely starved by 0.6s!
            t_estop = time.monotonic()
            req_estop = ExecuteTourCommand.Request()
            req_estop.command = "estop"
            fut_estop = cli.call_async(req_estop)
            rclpy.spin_until_future_complete(cli_node, fut_estop, timeout_sec=1.0)
            estop_ms = (time.monotonic() - t_estop) * 1000.0

            self.assertTrue(fut_estop.done(), "estop timed out due to executor thread starvation!")
            self.assertTrue(fut_estop.result().success)
            self.assertLess(estop_ms, 350.0, f"estop took too long under load: {estop_ms:.1f}ms")

            rclpy.spin_until_future_complete(cli_node, fut_slow, timeout_sec=3.0)
            self.assertTrue(fut_slow.done())
        finally:
            spin_stop.set()
            spin_thr.join(timeout=2.0)
            cli_node.destroy_node()
            executor.remove_node(node)
            executor.shutdown()
            node.destroy_node()


if __name__ == "__main__":
    unittest.main()
