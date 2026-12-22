"""Unit tests for Phase 4A: YOLOE-26s detector helpers, RGB-D head-yaw compensation, action tags, and gesture guard."""

from __future__ import annotations

import base64
import importlib.util
import json
import math
import sys
import time
from types import SimpleNamespace
import unittest
from unittest import mock
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
for p in (
    ROOT / "ros2_ws/src/agibot_x2_hal",
    ROOT / "ros2_ws/src/tour_guide_fsm",
    ROOT / "services/brain_server",
    ROOT / "services/web_console",
):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from agibot_x2_hal.aimdk_x2_hal import AimDKX2HAL, GESTURE_PRESET_MAP
from brain_server.action_tags import StreamingActionTagFilter, extract_action_tags, strip_action_tags
from brain_server.tts_normalizer import normalize_text_for_tts
from brain_server.vision_detector import VisionDetectorRuntime, expand_object_prompts
from tour_guide_fsm.rgbd_locator import (
    CameraIntrinsics,
    RgbdObjectLocator,
    RgbdSyncCache,
    backproject_pixel_to_body,
    extract_head_yaw_from_joint_msg,
    extract_robust_depth_m,
    extract_yaw_from_tf_quat,
)


class _DummyFuture:
    def __init__(self, result_obj):
        self._res = result_obj

    def done(self) -> bool:
        return True

    def result(self):
        return self._res

    def add_done_callback(self, fn):
        fn(self)


class TestEmbodiedPhase4A(unittest.TestCase):
    def test_action_tag_extraction_and_streaming_char_by_char(self) -> None:
        raw = "[EMOTION:happy][GESTURE:wave_welcome]您好！请跟我来 1806 实验室 [1806]。[EMOTION:invalid_foo][GESTURE:bad_bar]"
        clean, cue = extract_action_tags(raw)
        self.assertEqual(cue, {"expression_id": "happy", "gesture_id": "wave_welcome"})
        self.assertNotIn("[EMOTION", clean)
        self.assertNotIn("[GESTURE", clean)
        self.assertIn("[1806]", clean)

        # Fullwidth colon support + TTS normalizer double safety
        clean_fw, cue_fw = extract_action_tags("[EMOTION：thinking][GESTURE：nod] 让我确认一下。")
        self.assertEqual(cue_fw, {"expression_id": "thinking", "gesture_id": "nod"})
        self.assertEqual(clean_fw, "让我确认一下。")
        self.assertEqual(normalize_text_for_tts("[EMOTION:happy]欢迎来到 1801。"), "欢迎来到幺八零一。")
        self.assertEqual(strip_action_tags("[EMOTION:smile]你好"), "你好")

        # 1-character-at-a-time streaming filter across both cue tags and non-cue brackets
        flt = StreamingActionTagFilter()
        collected_text = []
        collected_cues = []
        stream_src = "[EMOTION:warm_smile][GESTURE:present_right_open]请看前面[1]号设备！"
        for ch in stream_src:
            t, cues = flt.push(ch)
            if t:
                collected_text.append(t)
            collected_cues.extend(cues)
        rem_t, rem_c = flt.flush()
        if rem_t:
            collected_text.append(rem_t)
        collected_cues.extend(rem_c)

        joined = "".join(collected_text)
        self.assertEqual(joined, "请看前面[1]号设备！")
        self.assertEqual(collected_cues, [{"expression_id": "warm_smile"}, {"gesture_id": "present_right_open"}])

    def test_rgbd_backprojection_and_head_yaw_compensation(self) -> None:
        intr = CameraIntrinsics()  # 1280x720, cx=635.7537
        rot_intr = intr.rotate(180)
        self.assertAlmostEqual(rot_intr.cx, 1279.0 - intr.cx, places=3)
        self.assertAlmostEqual(rot_intr.cy, 719.0 - intr.cy, places=3)

        # 1) Head straight (head_yaw=0): center -> 0 deg; left pixel -> +bearing; right pixel -> -bearing
        center = backproject_pixel_to_body(intr.cx, intr.cy, depth_m=2.0, intrinsics=intr, head_yaw_rad=0.0)
        self.assertAlmostEqual(center["bearing_deg"], 0.0, places=1)
        self.assertAlmostEqual(center["distance_m"], 2.0, places=3)
        self.assertEqual(center["direction_cn"], "正前方")

        left = backproject_pixel_to_body(intr.cx - 300.0, intr.cy, depth_m=2.0, intrinsics=intr, head_yaw_rad=0.0)
        right = backproject_pixel_to_body(intr.cx + 300.0, intr.cy, depth_m=2.0, intrinsics=intr, head_yaw_rad=0.0)
        self.assertGreater(left["bearing_deg"], 15.0)
        self.assertLess(right["bearing_deg"], -15.0)

        # 2) Head turned left +30 deg (+pi/6), object at optical center -> body bearing = +30 deg
        turned_left = backproject_pixel_to_body(
            intr.cx,
            intr.cy,
            depth_m=2.0,
            intrinsics=intr,
            head_yaw_rad=math.radians(30.0),
        )
        self.assertAlmostEqual(turned_left["bearing_cam_deg"], 0.0, places=1)
        self.assertAlmostEqual(turned_left["bearing_deg"], 30.0, places=1)
        self.assertAlmostEqual(turned_left["x_base_m"], math.sqrt(3.0), places=2)
        self.assertAlmostEqual(turned_left["y_base_m"], 1.0, places=2)
        self.assertAlmostEqual(turned_left["distance_m"], 2.0, places=3)
        self.assertIn("左前方", turned_left["direction_cn"])

        # 3) Head turned right -30 deg, object +30 deg left in camera -> straight ahead of body (0 deg)
        u_left_30 = intr.cx - intr.fx * math.tan(math.radians(30.0))
        cancelled = backproject_pixel_to_body(
            u_left_30,
            intr.cy,
            depth_m=2.0,
            intrinsics=intr,
            head_yaw_rad=math.radians(-30.0),
        )
        self.assertAlmostEqual(cancelled["bearing_cam_deg"], 30.0, places=1)
        self.assertAlmostEqual(cancelled["bearing_deg"], 0.0, places=1)
        self.assertEqual(cancelled["direction_cn"], "正前方")

    def test_head_yaw_extraction_from_joints_and_tf_quat(self) -> None:
        # AimDK JointStateArray mock (ignores pitch, extracts yaw)
        aimdk_msg = SimpleNamespace(
            joints=[
                SimpleNamespace(name="head_pitch_joint", position=0.45),
                SimpleNamespace(name="head_yaw_joint", position=-0.52),
            ]
        )
        self.assertAlmostEqual(extract_head_yaw_from_joint_msg(aimdk_msg), -0.52, places=4)

        # Standard sensor_msgs/JointState mock
        ros_js = SimpleNamespace(name=["arm_joint", "neck_pan_joint"], position=[0.1, 0.35])
        self.assertAlmostEqual(extract_head_yaw_from_joint_msg(ros_js), 0.35, places=4)

        # TF quaternion for optical camera frame (+Z forward, +X right, +Y down) pitched down 20 deg & yawed +25 deg
        # First map optical (+Z fwd, +X right, +Y down) -> base at zero angles: forward=+X_base, left=-X_cam=+Y_base
        # Using scipy if present or analytical quaternion: R_yaw(+25deg) * R_optical_to_base * R_pitch_down(20deg)
        cy, sy = math.cos(math.radians(12.5)), math.sin(math.radians(12.5))
        # Optical zero-attitude quaternion mapping optical +Z -> +X_base, +X -> -Y_base, +Y -> -Z_base:
        # Rotation about axis (-1, 1, -1)/sqrt(3) by 120 deg = q(-0.5, 0.5, -0.5, 0.5)
        q_opt = (-0.5, 0.5, -0.5, 0.5)
        # Multiply q_yaw(0, 0, sy, cy) * q_opt
        w1, x1, y1, z1 = cy, 0.0, 0.0, sy
        x2, y2, z2, w2 = q_opt
        qx = w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2
        qy = w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2
        qz = w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2
        qw = w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2
        yaw_tf = extract_yaw_from_tf_quat(qx, qy, qz, qw, forward_axis="z")
        self.assertAlmostEqual(math.degrees(yaw_tf), 25.0, places=1)

    def test_depth_extraction_and_rgbd_sync_cache_and_locator(self) -> None:
        # Build synthetic 100x80 depth grid (compatible both with and without numpy)
        h, w = 80, 100
        depth_rows = [[0 for _ in range(w)] for _ in range(h)]
        for r in range(20, 60):
            for c in range(30, 70):
                depth_rows[r][c] = 1500
        # Inject outliers & invalid near/far pixels at center edges
        depth_rows[35][45] = 100  # below min 300mm -> ignored
        depth_rows[36][46] = 9500  # above max 6000mm -> ignored

        depth_input = depth_rows
        if importlib.util.find_spec("numpy"):
            import numpy as np  # type: ignore

            depth_input = np.asarray(depth_rows, dtype=np.uint16)

        depth_m, uv, n_px = extract_robust_depth_m(depth_input, bbox_xyxy=[30, 20, 70, 60])
        self.assertIsNotNone(depth_m)
        self.assertAlmostEqual(depth_m, 1.5, places=3)
        self.assertGreaterEqual(n_px, 100)
        self.assertAlmostEqual(uv[0], 50.0, places=1)

        # Sync cache tolerance check (<= 80ms accepted, > 80ms rejected)
        cache = RgbdSyncCache(maxlen=3, sync_tol_s=0.08, head_yaw_max_age_s=5.0)
        cache.push_rgb(10.00, b"fake_jpeg_1")
        cache.push_depth(10.12, depth_input)
        self.assertIsNone(cache.get_synced_pair(now_s=10.15))

        cache.push_depth(10.04, depth_input)
        pair = cache.get_synced_pair(now_s=10.10)
        self.assertIsNotNone(pair)
        self.assertAlmostEqual(pair["sync_dt_ms"], 40.0, places=1)

        # Head yaw priority: joint_state > tf
        now_mon = time.monotonic()
        cache.update_tf_head_yaw(math.radians(-10.0), ts_s=now_mon)
        self.assertEqual(cache.get_head_yaw(now_s=now_mon + 0.1)[1], "tf")
        cache.update_joint_head_yaw(math.radians(20.0), ts_s=now_mon + 0.05)
        yaw_rad, yaw_src = cache.get_head_yaw(now_s=now_mon + 0.1)
        self.assertEqual(yaw_src, "joint_state")
        self.assertAlmostEqual(math.degrees(yaw_rad), 20.0, places=1)

        # Mocked end-to-end RgbdObjectLocator (0 deg rotation here so raw fake JPEG passes without PIL decode)
        cache.set_intrinsics(CameraIntrinsics(width=100, height=80, fx=60.0, fy=60.0, cx=50.0, cy=40.0), True)

        def _fake_post(url: str, payload: dict, timeout_s: float) -> dict:
            return {
                "ok": True,
                "image_width": 100,
                "image_height": 80,
                "infer_ms": 9.4,
                "detections": [
                    {
                        "label": "fire extinguisher",
                        "canonical_label": "灭火器",
                        "conf": 0.91,
                        "bbox_xyxy": [30.0, 20.0, 70.0, 60.0],
                        "centroid_uv": [50.0, 40.0],
                        "polygon_uv": [],
                    }
                ],
            }

        locator = RgbdObjectLocator(cache=cache, image_rotate_deg=0, http_post_fn=_fake_post)
        res = locator.locate_object("灭火器")
        self.assertTrue(res["found"])
        self.assertTrue(res["depth_valid"])
        self.assertAlmostEqual(res["distance_m"], 1.5 * math.cos(0.6981), places=2)
        self.assertAlmostEqual(res["bearing_deg"], 20.0, places=1)  # head_yaw=+20 + cam=0
        self.assertIn("左前方", res["summary_cn"])
        self.assertIn("灭火器", res["summary_cn"])

    def test_aimdk_gesture_standing_safety_guard_and_cooldown(self) -> None:
        hal = AimDKX2HAL(enable_locomotion=False, enable_gestures=True, gesture_cooldown_s=2.5)
        hal._aimdk_bound = False

        # Initially UNKNOWN(0) -> rejected; expression & speech remain unaffected
        self.assertFalse(hal.play_gesture("wave_welcome"))
        self.assertIn("UNKNOWN", hal._last_gesture_reject_reason)
        self.assertTrue(hal.set_head_expression("happy"))

        # Test all dangerous / non-standing states MUST be blocked
        blocked_states = [
            ("PASSIVE_DEFAULT", 1),
            ("SOFT_EMERGENCY_STOP", 2),
            ("DAMPING_DEFAULT", 3),
            ("ZERO_TORQUE_DEFAULT", 4),
            ("JOINT_FREEZE", 101),
            ("RUN_DEFAULT", 301),
            ("LOCOMOTION_STEP", 302),
            ("VR_REMOTE_CONTROLLER", 400),
            ("SIT_DOWN_DEFAULT", 2000),
            ("CROUCH_DOWN_DEFAULT", 2002),
            ("LIE_DOWN_DEFAULT", 2004),
        ]
        for desc, val in blocked_states:
            hal._mc_action_desc = desc
            hal._mc_action_value = val
            self.assertFalse(hal.play_gesture("wave_welcome"), f"Expected {desc}({val}) to block gesture")

        # LOCOMOTION_DEFAULT(300) blocks gestures while actively walking, but allows upper-body gestures when stationary
        hal._mc_action_desc = "LOCOMOTION_DEFAULT"
        hal._mc_action_value = 300
        hal._motion_active = True
        self.assertFalse(hal.play_gesture("wave_welcome"), "Expected moving LOCOMOTION_DEFAULT(300) to block gesture")
        hal._motion_active = False
        hal._last_gesture_ts = -1e9
        self.assertTrue(hal.play_gesture("wave_welcome"), "Expected stationary LOCOMOTION_DEFAULT(300) to allow upper-body gesture")

        # Standing states allowed (including value=0 as observed on live X2 Ultra GetMcAction),
        # but blocked if alert > 0, IN_MANUAL(6), remote source, or estop
        for desc, val in [
            ("STAND_DEFAULT", 0),
            ("STAND_BODY_CONTROL", 0),
            ("JOINT_DEFAULT", 0),
            ("STAND_DEFAULT", 200),
            ("STAND_BODY_CONTROL", 201),
            ("JOINT_DEFAULT", 100),
        ]:
            hal._mc_action_desc = desc
            hal._mc_action_value = val
            hal._alert_count = 1
            self.assertFalse(hal.play_gesture("wave_welcome"))
            hal._alert_count = 0

            hal._last_gesture_ts = -1e9
            hal._mc_fsm_state = 4  # Live X2 Ultra STAND_DEFAULT reports fsm_state=4; must allow gestures
            self.assertTrue(hal.check_gesture_safety()[0])
            hal._mc_fsm_state = 6  # McFsmState.TEST is normal boot state and must allow gestures
            hal._last_gesture_ts = -1e9
            self.assertTrue(hal.check_gesture_safety()[0])
            hal._mc_fsm_state = 2  # STABLE

            # Idle 'rc' does not block discrete preset motions; only exclusive takeover ('vr'/'linkswarm') does
            hal._mc_input_source = "rc"
            hal._last_gesture_ts = -1e9
            self.assertTrue(hal.check_gesture_safety()[0])

            hal._mc_input_source = "vr"
            self.assertFalse(hal.play_gesture("wave_welcome"))
            hal._mc_input_source = "tour_guide"

            for _gid, (area_val, _motion_val) in GESTURE_PRESET_MAP.items():
                self.assertIn(area_val, {1, 2, 3, 4, 8, 11, *range(21, 49)})

            hal._last_gesture_ts = -1e9
            self.assertTrue(hal.play_gesture("wave_welcome"), f"Expected {desc}({val}) to allow gesture")

        # Bound PlayEmoji (priority=80, mode=1) and SetMcPresetMotion receipt logging
        hal._aimdk_bound = True
        logs_info: list[str] = []
        logs_warn: list[str] = []
        hal.node = SimpleNamespace(
            get_logger=lambda: SimpleNamespace(
                info=lambda m: logs_info.append(str(m)),
                warn=lambda m: logs_warn.append(str(m)),
            )
        )
        hal._now_time_msg = lambda: SimpleNamespace(sec=1, nanosec=0)
        hal._msg_types["RequestHeader"] = lambda **kw: SimpleNamespace(**kw)
        hal._msg_types["CommonRequest"] = lambda **kw: SimpleNamespace(**kw)
        hal._msg_types["McControlArea"] = lambda **kw: SimpleNamespace(**kw)
        hal._msg_types["McPresetMotion"] = lambda **kw: SimpleNamespace(**kw)

        emoji_reqs: list = []

        class _PlayEmojiClient:
            def service_is_ready(self) -> bool:
                return True

            def call_async(self, req):
                emoji_reqs.append(req)
                return _DummyFuture(
                    SimpleNamespace(
                        header=SimpleNamespace(header=SimpleNamespace(code=0)),
                        success=True,
                        message="ok",
                    )
                )

        hal._srv_types["PlayEmoji"] = SimpleNamespace(Request=lambda **kw: SimpleNamespace(**kw))
        hal._srvs["play_emoji"] = _PlayEmojiClient()
        self.assertTrue(hal.set_head_expression("thinking"))
        self.assertEqual(len(emoji_reqs), 1)
        self.assertEqual(emoji_reqs[0].emotion_id, 170)
        self.assertEqual(emoji_reqs[0].mode, 1)
        self.assertEqual(emoji_reqs[0].priority, 80)
        self.assertTrue(any("PlayEmoji('thinking'" in m and "priority=80" in m for m in logs_info))

        preset_reqs: list = []

        class _PresetClient:
            def service_is_ready(self) -> bool:
                return True

            def call_async(self, req):
                preset_reqs.append(req)
                return _DummyFuture(
                    SimpleNamespace(
                        response=SimpleNamespace(
                            header=SimpleNamespace(code=0),
                            task_id=88,
                            state=SimpleNamespace(value=1),
                        )
                    )
                )

        hal._srv_types["SetMcPresetMotion"] = SimpleNamespace(Request=lambda **kw: SimpleNamespace(**kw))
        hal._srvs["set_preset_motion"] = _PresetClient()
        hal._last_gesture_ts = -1e9
        hal._mc_action_desc = "STAND_DEFAULT"
        hal._mc_action_value = 0
        self.assertTrue(hal.play_gesture("nod"))
        self.assertEqual(hal._last_gesture_task_id, 88)
        self.assertTrue(any("SetMcPresetMotion('nod'" in m and "task_id=88" in m for m in logs_info))
        hal._srvs.pop("set_preset_motion", None)
        hal._aimdk_bound = False

        # Cooldown guard (2.5s): immediate second call rejected, after cooldown succeeds
        self.assertFalse(hal.play_gesture("present_right_open"))
        self.assertIn("cooldown", hal._last_gesture_reject_reason)
        hal._last_gesture_ts = time.monotonic() - 3.0
        self.assertTrue(hal.play_gesture("present_right_open"))

        # Bound GetMcPresetMotionState busy/IN_MANUAL check
        hal._aimdk_bound = True
        hal._last_gesture_ts = time.monotonic() - 5.0
        hal._last_gesture_task_id = 42
        hal._srv_types["GetMcPresetMotionState"] = SimpleNamespace(Request=lambda **kw: SimpleNamespace(**kw))

        class _FakeClient:
            def __init__(self, st_val: int):
                self._st_val = st_val

            def service_is_ready(self) -> bool:
                return True

            def wait_for_service(self, timeout_sec: float = 1.0) -> bool:
                return True

            def call_async(self, req):
                return _DummyFuture(SimpleNamespace(state=SimpleNamespace(value=self._st_val), task_id=42))

        hal._srvs["get_preset_motion_state"] = _FakeClient(400)  # RUNNING -> reject
        self.assertFalse(hal.play_gesture("wave_welcome"))
        self.assertIn("busy", hal._last_gesture_reject_reason)

        hal._srvs["get_preset_motion_state"] = _FakeClient(6)  # IN_MANUAL -> reject
        self.assertFalse(hal.play_gesture("wave_welcome"))
        self.assertIn("in_manual", hal._last_gesture_reject_reason)

    def test_vision_detector_bilingual_prompt_expansion(self) -> None:
        prompts, canonical = expand_object_prompts("帮我找一下前面那个红色灭火器在哪")
        self.assertIn("fire extinguisher", prompts)
        self.assertEqual(canonical["fire extinguisher"], "灭火器")
        self.assertNotIn(" ", prompts)

        custom_p, custom_map = expand_object_prompts("", explicit_prompts=["  person ", "chair", "person"])
        self.assertEqual(custom_p, ["person", "chair"])
        self.assertEqual(custom_map["person"], "person")

    @unittest.skipUnless(
        bool(importlib.util.find_spec("fastapi")) and bool(importlib.util.find_spec("httpx")),
        "FastAPI/httpx installed inside containers",
    )
    def test_fastapi_phase4a_routes_detect_locate_and_action_cue_stream(self) -> None:
        from fastapi.testclient import TestClient  # type: ignore
        import brain_server.app as brain_app  # type: ignore
        import brain_server.vision_detector as det_mod  # type: ignore

        # 1) /v1/interact/stream strips [EMOTION:...][GESTURE:...] and emits action_cue event
        client_brain = TestClient(brain_app.app)
        fake_wav = "UklGRiQAAABXQVZFZm10IBAAAAABAAEAESsAACJWAAACABAAZGF0YQAAAAA="

        async def _fake_interact(req, frames=None, on_text_delta=None):
            if on_text_delta is not None:
                for ch in "[EMOTION:happy][GESTURE:wave_welcome]您好，欢迎来访！":
                    await on_text_delta(ch)
            from brain_server.schemas import BrainResponse

            return BrainResponse(
                reply_text="您好，欢迎来访！",
                backend_name="local_omni",
                grounded=True,
                confidence=0.95,
                latency_ms=20.0,
                metadata={"action_cue": {"expression_id": "happy", "gesture_id": "wave_welcome"}},
            )

        async def _fake_tts(text: str, stream: bool = True, normalize: bool = True):
            return {"tts_audio_b64": fake_wav, "tts_ttfa_ms": 10.0, "total_tts_ms": 15.0, "sample_rate": 24000}

        with (
            mock.patch.object(brain_app.manager, "interact", side_effect=_fake_interact),
            mock.patch.object(brain_app, "_synthesize_tts", side_effect=_fake_tts),
        ):
            r_stream = client_brain.post("/v1/interact/stream", json={"query_text": "你好", "enable_tts": True})
        self.assertEqual(r_stream.status_code, 200)
        events = [json.loads(ln) for ln in r_stream.text.splitlines() if ln.strip()]
        cue_evs = [e for e in events if e.get("type") == "action_cue"]
        text_joined = "".join(e.get("delta", "") for e in events if e.get("type") == "text_delta")
        self.assertGreaterEqual(len(cue_evs), 1)
        self.assertEqual(text_joined, "您好，欢迎来访！")
        self.assertNotIn("[EMOTION", text_joined)

        # 2) YOLOE detector FastAPI routes
        if det_mod.app is not None:
            client_det = TestClient(det_mod.app)
            self.assertEqual(client_det.post("/v1/detect", json={"image_b64": "", "query": ""}).status_code, 400)
            self.assertEqual(client_det.post("/v1/detect", json={"image_b64": "!!!", "query": "椅子"}).status_code, 400)

            tiny_jpeg_b64 = base64.b64encode(
                b"\xff\xd8\xff\xe0\x00\x10JFIF\x00\x01\x01\x01\x00H\x00H\x00\x00\xff\xd9"
            ).decode("ascii")
            fake_runtime = mock.MagicMock(spec=VisionDetectorRuntime)
            fake_runtime.ready = True
            fake_runtime.device = "cpu"
            fake_runtime.model_path = Path("/ro/yoloe-26s-seg.pt")
            fake_runtime.text_encoder_path = Path("/ro/mobileclip2_b.ts")
            fake_runtime._active_prompts = ("chair",)
            fake_runtime._pe_cache = {}
            fake_runtime.error = ""
            fake_runtime._vram_stats_mb.return_value = {"vram_allocated_mb": 380.0, "vram_reserved_mb": 420.0}
            fake_runtime.detect_bgr.return_value = {
                "ok": True,
                "image_width": 1280,
                "image_height": 720,
                "prompts": ["chair"],
                "detections": [
                    {
                        "label": "chair",
                        "canonical_label": "椅子",
                        "conf": 0.88,
                        "bbox_xyxy": [500.0, 200.0, 780.0, 560.0],
                        "centroid_uv": [640.0, 380.0],
                        "polygon_uv": [],
                    }
                ],
                "infer_ms": 11.2,
                "device": "cuda:0",
                "vram_allocated_mb": 380.0,
                "vram_reserved_mb": 420.0,
            }
            with (
                mock.patch.object(det_mod, "runtime", fake_runtime),
                mock.patch.object(det_mod, "decode_image_b64", return_value="FAKE_IMG"),
            ):
                self.assertTrue(client_det.get("/health").json()["ready"])
                r_det = client_det.post("/v1/detect", json={"image_b64": tiny_jpeg_b64, "query": "椅子"})
                self.assertEqual(r_det.status_code, 200)
                self.assertEqual(r_det.json()["detections"][0]["canonical_label"], "椅子")

    def test_rgbd_2d_fallback_scales_bbox_to_camera_intrinsics(self) -> None:
        cache = RgbdSyncCache()
        # Camera intrinsics are 1280x720, while detector ran on 640x360 scaled image
        cache.set_intrinsics(CameraIntrinsics(fx=600.0, fy=600.0, cx=640.0, cy=360.0, width=1280, height=720))
        ts_now = time.time()
        cache.push_rgb(ts_now, b"\xff\xd8\xff\xd9")
        cache.push_depth(ts_now, [[0, 0], [0, 0]])

        def _fake_det_post(_url: str, _req: dict, _timeout_s: float) -> dict:
            return {
                "ok": True,
                "image_width": 640,
                "image_height": 360,
                "detections": [
                    {
                        "label": "chair",
                        "canonical_label": "椅子",
                        "conf": 0.9,
                        "bbox_xyxy": [160.0, 90.0, 320.0, 270.0],
                        "centroid_uv": [320.0, 180.0],
                        "polygon_uv": [],
                    }
                ],
                "infer_ms": 8.0,
            }

        locator = RgbdObjectLocator(
            cache=cache,
            detector_url="http://127.0.0.1:8120",
            image_rotate_deg=0,
            http_post_fn=_fake_det_post,
        )
        res = locator.locate_object(object_name="椅子")
        self.assertTrue(res["found"])
        # (320, 180) in 640x360 maps to center (640, 360) in 1280x720 -> bearing ~ 0 deg!
        self.assertAlmostEqual(res["bearing_deg"], 0.0, places=1)
        self.assertIsNone(res["distance_m"])


if __name__ == "__main__":
    unittest.main()
