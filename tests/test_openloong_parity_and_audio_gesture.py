"""Regression tests for OpenLoong-parity 3D/2D SLAM, audio stream_id + ASR AGC, and X2 gesture execution."""

from __future__ import annotations

import io
import json
import math
from pathlib import Path
import queue
import struct
import sys
import threading
import time
from types import SimpleNamespace
import unittest
from unittest import mock
import wave

REPO_ROOT = Path(__file__).resolve().parents[1]
for p in (
    REPO_ROOT / "services" / "web_console",
    REPO_ROOT / "services" / "brain_server",
    REPO_ROOT / "ros2_ws" / "src" / "agibot_x2_hal",
    REPO_ROOT / "ros2_ws" / "src" / "tour_guide_fsm",
):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

try:
    import numpy as np  # type: ignore
except ImportError:  # pragma: no cover
    np = None  # type: ignore

try:
    import fastapi as _fastapi  # type: ignore
except ImportError:  # pragma: no cover
    _fastapi = None  # type: ignore


def _make_fake_pc2(pts_xyz: "np.ndarray", frame_id: str = "map") -> SimpleNamespace:
    pts = np.asarray(pts_xyz, dtype="<f4").reshape(-1, 3)
    fields = [
        SimpleNamespace(name="x", offset=0, datatype=7),
        SimpleNamespace(name="y", offset=4, datatype=7),
        SimpleNamespace(name="z", offset=8, datatype=7),
    ]
    return SimpleNamespace(
        header=SimpleNamespace(frame_id=frame_id),
        width=int(len(pts)),
        height=1,
        point_step=12,
        row_step=12 * int(len(pts)),
        is_bigendian=False,
        fields=fields,
        data=pts.tobytes(),
    )


def _encode_wav_pcm16(samples: "np.ndarray", sr: int = 16000) -> bytes:
    pcm = np.clip(np.rint(samples * 32767.0), -32768, 32767).astype("<i2").tobytes()
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes(pcm)
    return buf.getvalue()


def _decode_wav_float(wav_bytes: bytes) -> tuple["np.ndarray", int]:
    with wave.open(io.BytesIO(wav_bytes), "rb") as wf:
        sr = int(wf.getframerate())
        raw = wf.readframes(wf.getnframes())
    arr = np.frombuffer(raw, dtype="<i2").astype(np.float32) / 32768.0
    return arr, sr


class TestPillar1OpenLoongSlamParity(unittest.TestCase):
    @unittest.skipIf(np is None, "numpy required")
    def test_3d_static_confirmation_ceiling_strip_and_ray_carving(self) -> None:
        from web_console.cloud_store import VoxelPointCloudManager

        mgr = VoxelPointCloudManager(
            map_voxel=0.10,
            scan_voxel=0.05,
            max_map_points=50_000,
            live_max_range_m=12.0,
            dynamic_filter=True,
            min_static_hits=3,
            live_z_ceiling_above_sensor=1.45,
        )
        # FAST-LIO2 frame: sensor at z=0 (~0.94m above floor -> floor z=-0.94, ceiling z=+1.75)
        fx, fy = np.meshgrid(np.linspace(-2.0, 4.0, 10), np.linspace(-2.0, 2.0, 8))
        floor = np.column_stack((fx.ravel(), fy.ravel(), np.full(fx.size, -0.94, dtype=np.float32)))
        wall = np.column_stack((np.full(25, 5.0), np.linspace(-1.2, 1.2, 25), np.full(25, 0.20, dtype=np.float32)))
        ceiling = np.column_stack((np.linspace(0.0, 4.0, 20), np.zeros(20), np.full(20, 1.80, dtype=np.float32)))
        far_noise = np.column_stack((np.full(10, 25.0), np.linspace(-1.0, 1.0, 10), np.full(10, 0.0, dtype=np.float32)))
        passerby = np.column_stack((np.full(10, 2.0), np.linspace(-0.2, 0.2, 10), np.full(10, 0.15, dtype=np.float32)))

        # Frame 1: floor + wall + ceiling + far_noise + temporary passerby at x=2.0m
        f1 = np.vstack((floor, wall, ceiling, far_noise, passerby)).astype(np.float32)
        mgr.ingest_xyz(f1, frame_id="map", pose=(0.0, 0.0, 0.0), pose_z=0.0, accumulate_map=True, from_live_stream=True)
        pts1 = mgr.map_points_copy()
        # Floor confirmed immediately; ceiling (>1.45m) and >12m far_noise stripped; passerby & wall still candidates
        self.assertGreater(mgr._map.n, 20)
        self.assertLessEqual(float(pts1[:, 2].max()), 1.46)
        self.assertLessEqual(float(np.hypot(pts1[:, 0], pts1[:, 1]).max()), 12.2)
        self.assertFalse(np.any((pts1[:, 0] > 1.8) & (pts1[:, 0] < 2.2) & (pts1[:, 2] > -0.2)))

        # Frames 2, 3, 4: passerby gone, wall stays static -> wall promotes on frame 3, passerby carved on frame 4!
        static_frame = np.vstack((floor, wall)).astype(np.float32)
        for _ in range(3):
            mgr.ingest_xyz(
                static_frame,
                frame_id="map",
                pose=(0.0, 0.0, 0.0),
                pose_z=0.0,
                accumulate_map=True,
                from_live_stream=True,
            )
        pts4 = mgr._map.data[: mgr._map.n]
        wall_confirmed = pts4[(pts4[:, 0] > 4.8) & (pts4[:, 0] < 5.2) & (pts4[:, 2] > 0.0)]
        self.assertGreater(len(wall_confirmed), 5, "Static wall must confirm after 3 frames")
        # Passerby candidate at x=2.0m directly in front of x=5.0m wall must have been ray-carved
        passerby_cands = [p for p in mgr._cand_voxels.values() if 1.8 <= p[0] <= 2.2 and abs(p[1]) <= 0.3]
        self.assertEqual(len(passerby_cands), 0, "Transient passerby candidate must be evicted by 3D polar ray-carving")

    @unittest.skipIf(np is None, "numpy required")
    def test_2d_polar_raytrace_continuous_floor_and_lidar_hz_separation(self) -> None:
        from web_console.slam_monitor import SlamMonitor

        mon = SlamMonitor(project_root=REPO_ROOT)
        try:
            mon._mapping_active = True
            mon._accumulate_enabled = True

            # Build a dense room scan in FAST-LIO2 frame: sparse floor points + 4 walls around (0, 0)
            angles = np.linspace(-math.pi, math.pi, 180, endpoint=False)
            wall_x = np.cos(angles) * 4.0
            wall_y = np.sin(angles) * 4.0
            walls = np.vstack(
                [
                    np.column_stack((wall_x, wall_y, np.full_like(wall_x, z)))
                    for z in (-0.50, -0.20, 0.15, 0.45)
                ]
            )
            # Only sparse floor points near robot; polar raytrace must clear the full interior smoothly
            fx = np.linspace(-1.0, 1.0, 8)
            fy = np.linspace(-1.0, 1.0, 8)
            gxx, gyy = np.meshgrid(fx, fy)
            floor = np.column_stack((gxx.ravel(), gyy.ravel(), np.full(gxx.size, -0.94)))
            scan = np.vstack((floor, walls)).astype(np.float32)

            # Simulate 3 world SLAM frames + 3 raw chest LiDAR frames
            for _ in range(3):
                mon._on_pointcloud(_make_fake_pc2(scan, frame_id="map"), is_chest_lidar=False)
                mon._on_pointcloud(_make_fake_pc2(scan[:40], frame_id="lidar_chest_front"), is_chest_lidar=True)
                time.sleep(0.02)

            # Verify LiDAR & SLAM cloud topics are counted independently (no double counting!)
            self.assertIn("slam_cloud", mon._topics)
            self.assertEqual(len(mon._topics["lidar"].stamps), 3)
            self.assertEqual(len(mon._topics["slam_cloud"].stamps), 3)

            meta, png_bytes, gray = mon._resolve_grid_with_array()
            self.assertEqual(meta["source"], "live_raytrace_grid")
            self.assertGreater(len(png_bytes), 100)
            self.assertIsNotNone(gray)
            free_cnt = int((gray == 248).sum())
            occ_cnt = int((gray == 28).sum())
            # Continuous raytraced free interior (~pi * 3.8^2 / 0.01 = ~4500 cells) should be huge & unbroken
            self.assertGreater(free_cnt, 2500, "2D polar raytrace must produce continuous free floor without holes")
            self.assertGreater(occ_cnt, 100, "Room perimeter walls must be crisp occupied cells")

            # clear_pointcloud must reset live raytrace grid version & clear terrain
            mon.clear_pointcloud()
            self.assertEqual(mon._live_grid_version, 0)
            self.assertFalse(mon._live_grid_map.has_data())
        finally:
            mon.shutdown()


class TestPillar2AudioStreamIdAndAsrAgc(unittest.TestCase):
    def test_vqe_per_stream_id_isolation_and_json_heartbeat_parsing(self) -> None:
        from agibot_x2_hal.aimdk_x2_hal import AimDKX2HAL
        from tour_guide_fsm.x2_multimodal_bridge import CaptureAudioVad, PlayStateEchoGate, X2MultimodalBridge

        try:
            from tour_guide_fsm.fsm_node import TourGuideFsmNode
        except ImportError:
            TourGuideFsmNode = None  # type: ignore

        node = X2MultimodalBridge.__new__(X2MultimodalBridge)
        node._state_lock = threading.Lock()
        node.console_url = "http://127.0.0.1:8090"
        node.allow_barge_in = True
        node.suppress_vqe_during_playback = False
        node.barge_in_min_bytes = 6400
        node.barge_in_min_rms = 340.0
        node.min_speech_bytes = int(16000 * 2 * 0.30)
        node.max_speech_bytes = int(16000 * 2 * 12.0)
        node.vqe_min_rms = 35.0
        node.capture_vqe_idle_sec = 10.0
        node._play_state_gate = PlayStateEchoGate()
        node._capture_vad = CaptureAudioVad()
        node._vqe_streams = {}
        node._last_vqe_stream_id = 0
        node._pcm_buf = bytearray()
        node._pcm_sq_sum = 0.0
        node._pcm_sample_count = 0
        node._in_speech = False
        node._barge_in_sent = False
        node._vqe_started_during_playback = False
        node._audio_worker_busy = False
        node._audio_worker_cooldown_until = 0.0
        node._boost_until = 0.0
        node._last_vqe_hb_ts = 0.0
        node._last_vqe_rx_ts = 0.0
        node._last_ref_active_ts = -1e9
        node._vqe_rx_count = 0
        node._last_capture_layout = (6, 4, 2)
        node._robot_muted = False
        node._robot_paused = False
        node.block_mic_when_paused = True
        node._audio_q = queue.Queue(maxsize=4)
        hb_msgs: list[str] = []
        node.vqe_hb_pub = SimpleNamespace(publish=lambda m: hb_msgs.append(str(m.data)))
        node.get_logger = lambda: SimpleNamespace(info=lambda *_a: None, warn=lambda *_a: None)

        # Soft far-field speech chunk (~55 RMS, > new vqe_min_rms=35.0)
        soft_chunk = struct.pack("<3200h", *([78, -78, 0, 0] * 800))
        quiet_chunk = struct.pack("<3200h", *([2, -2] * 1600))

        with mock.patch("tour_guide_fsm.x2_multimodal_bridge.String", side_effect=lambda data="": SimpleNamespace(data=data)):
            # Stream 1 begins speech
            node._on_processed_audio(
                SimpleNamespace(stream_id=1, audio_vad_state=SimpleNamespace(value=1), audio_data=soft_chunk)
            )
            # Interleaved stream 2 emits END on silence -> MUST NOT corrupt stream 1!
            node._on_processed_audio(
                SimpleNamespace(stream_id=2, audio_vad_state=SimpleNamespace(value=3), audio_data=quiet_chunk)
            )
            self.assertEqual(node._audio_q.qsize(), 0)
            self.assertTrue(node._vqe_streams[1]["in_speech"])
            self.assertGreater(len(node._vqe_streams[1]["pcm_buf"]), 0)

            # Stream 1 continues & ends -> soft speech (>= 0.30s, rms=55 >= 35) must dispatch cleanly!
            node._on_processed_audio(
                SimpleNamespace(stream_id=1, audio_vad_state=SimpleNamespace(value=2), audio_data=soft_chunk)
            )
            node._on_processed_audio(
                SimpleNamespace(stream_id=1, audio_vad_state=SimpleNamespace(value=3), audio_data=soft_chunk)
            )
            self.assertEqual(node._audio_q.qsize(), 1)
            self.assertGreaterEqual(len(hb_msgs), 1)
            hb_data = json.loads(hb_msgs[0])
            self.assertEqual(hb_data["source"], "vqe_primary")
            self.assertEqual(hb_data["stream_id"], 1)
            self.assertEqual(hb_data["capture_layout"], "6ch(4m+2r)")

            # Verify TourGuideFsmNode._on_vqe_heartbeat (or direct HAL call when rclpy absent) propagates JSON diagnostics
            hal = AimDKX2HAL()
            if TourGuideFsmNode is not None:
                fsm_stub = TourGuideFsmNode.__new__(TourGuideFsmNode)
                fsm_stub.hal = hal
                fsm_stub._on_vqe_heartbeat(SimpleNamespace(data=hb_msgs[0]))
            else:
                hal.mark_local_vqe_active(
                    True,
                    source=hb_data["source"],
                    stream_id=hb_data["stream_id"],
                    vqe_rx_count=hb_data["vqe_rx_count"],
                    capture_layout=hb_data["capture_layout"],
                    noise_floor=hb_data["noise_floor"],
                )
            telem = hal.get_telemetry()
            self.assertTrue(telem["local_vqe_active"])
            self.assertEqual(telem["audio_frontend_source"], "vqe_primary")
            self.assertEqual(telem["audio_vqe_stream_id"], 1)
            self.assertEqual(telem["audio_capture_layout"], "6ch(4m+2r)")

            # Fallback capture_vad heartbeat sets local_vqe_active=False and source='capture_vad'
            if TourGuideFsmNode is not None:
                fsm_stub._on_vqe_heartbeat(
                    SimpleNamespace(data=json.dumps({"source": "capture_vad", "stream_id": 0, "noise_floor": 42.5}))
                )
            else:
                hal.mark_local_vqe_active(False, source="capture_vad", stream_id=0, noise_floor=42.5)
            telem2 = hal.get_telemetry()
            self.assertFalse(telem2["local_vqe_active"])
            self.assertEqual(telem2["audio_frontend_source"], "capture_vad")
            self.assertAlmostEqual(telem2["audio_noise_floor"], 42.5, places=1)

    @unittest.skipIf(np is None or _fastapi is None, "numpy and fastapi required for speech_service")
    def test_speech_service_asr_agc_trim_and_silence_gate(self) -> None:
        from brain_server.speech_service import preprocess_asr_audio

        sr = 16000
        # 1) Quiet -35 dBFS far-field 440Hz voice burst surrounded by 0.8s leading & trailing silence + DC offset
        t_voice = np.arange(int(sr * 0.8), dtype=np.float32) / sr
        voice = 0.025 * np.sin(2.0 * math.pi * 440.0 * t_voice)  # ~ -35 dBFS RMS
        silence = np.zeros(int(sr * 0.8), dtype=np.float32)
        sig = np.concatenate([silence, voice, silence]) + 0.05  # add DC bias
        wav_in = _encode_wav_pcm16(sig, sr=sr)

        wav_out, stats = preprocess_asr_audio(wav_in, suffix=".wav")
        self.assertTrue(stats["applied"])
        self.assertGreater(stats["gain_db"], 8.0, "Quiet far-field speech should receive positive AGC boost")
        self.assertGreater(stats["trimmed_ms"], 800, "Leading/trailing silence should be trimmed")
        arr_out, sr_out = _decode_wav_float(wav_out)
        self.assertEqual(sr_out, sr)
        self.assertLess(abs(float(np.mean(arr_out))), 0.01, "DC offset must be removed")
        self.assertLessEqual(float(np.max(np.abs(arr_out))), 0.96, "Peak ceiling must prevent hard clipping")
        out_rms = float(np.sqrt(np.mean(arr_out * arr_out)))
        self.assertGreater(out_rms, 0.06, "Output RMS should be lifted into SenseVoice sweet spot")

        # 2) Pure digital silence must NOT be amplified
        silent_wav = _encode_wav_pcm16(np.zeros(sr, dtype=np.float32), sr=sr)
        silent_out, s_stats = preprocess_asr_audio(silent_wav, suffix=".wav")
        self.assertFalse(s_stats["applied"])
        self.assertEqual(silent_out, silent_wav)


class TestPillar3GestureExecutionAndTelemetry(unittest.TestCase):
    def test_verified_area_masks_auto_settle_and_async_rpc_telemetry(self) -> None:
        from agibot_x2_hal.aimdk_x2_hal import AimDKX2HAL
        from agibot_x2_hal.gesture_catalog import GESTURE_FALLBACK_AREAS, GESTURE_PRESET_MAP

        # 1) soc0/mc.log-verified X2 Ultra (lx2501_3_t2d5) (area, motion) mappings
        self.assertEqual(GESTURE_PRESET_MAP["bow_farewell"], (11, 3001))
        self.assertEqual(GESTURE_PRESET_MAP["clap"], (11, 3017))
        self.assertEqual(GESTURE_PRESET_MAP["cheer"], (11, 3011))
        self.assertEqual(GESTURE_PRESET_MAP["high_five"], (3, 1008))
        self.assertEqual(GESTURE_PRESET_MAP["nod"], (11, 3028))
        self.assertEqual(GESTURE_PRESET_MAP["shake_head"], (11, 3038))
        self.assertEqual(GESTURE_PRESET_MAP["like"], (2, 1005))
        self.assertEqual(GESTURE_PRESET_MAP["ye"], (2, 1006))
        self.assertEqual(GESTURE_PRESET_MAP["heart"], (2, 1007))
        self.assertEqual(GESTURE_FALLBACK_AREAS[11][0], 3)
        self.assertIn(11, GESTURE_FALLBACK_AREAS[3])

        # 2) Explicit gesture while stationary in LOCOMOTION_DEFAULT(300) settles -> STAND_DEFAULT(200) first
        hal = AimDKX2HAL(enable_gestures=True, enable_locomotion=True)
        hal._aimdk_bound = True
        hal._mc_action_desc = "LOCOMOTION_DEFAULT"
        hal._mc_action_value = 300
        hal._mc_input_source = "interaction"
        hal._last_external_vel_mono = -1e9
        hal._motion_input_warm = False

        calls: list[str] = []
        rpc_reqs: list[tuple[int, int]] = []
        done_cbs: list[Any] = []

        class _FakeFuture:
            def __init__(self, result_obj: Any = None) -> None:
                self._res = result_obj

            def result(self) -> Any:
                return self._res

            def add_done_callback(self, cb: Any) -> None:
                done_cbs.append((cb, self))

        def _fake_set_mc_action_sync(key: str, req: Any, timeout_s: float = 0.6, spin_node: bool = False) -> Any:
            calls.append(f"set_mc_action:{req.command.action.value}:{req.command.action_desc}")
            # Simulate firmware settling to STAND_DEFAULT(200)
            hal._mc_action_desc = "STAND_DEFAULT"
            hal._mc_action_value = 200
            return SimpleNamespace(header=SimpleNamespace(code=0))

        class _FakePresetClient:
            def service_is_ready(self) -> bool:
                return True

            def wait_for_service(self, timeout_sec: float = 0.5) -> bool:
                return True

            def call_async(self, req: Any) -> _FakeFuture:
                calls.append(f"preset:{req.area.value}:{req.motion.value}")
                rpc_reqs.append((int(req.area.value), int(req.motion.value)))
                # First call (area=3) returns firmware error; fallback (area=11) succeeds!
                if len(rpc_reqs) == 1:
                    res = SimpleNamespace(
                        response=SimpleNamespace(
                            task_id=0,
                            header=SimpleNamespace(code=500, message="area_unsupported"),
                            state=SimpleNamespace(value=2),
                        )
                    )
                else:
                    res = SimpleNamespace(
                        response=SimpleNamespace(
                            task_id=42,
                            header=SimpleNamespace(code=0, message=""),
                            state=SimpleNamespace(value=1000),
                        )
                    )
                return _FakeFuture(res)

        hal._now_time_msg = lambda: SimpleNamespace(sec=1, nanosec=0)
        hal._publish_velocity_zero_burst = lambda n=2: calls.append(f"zero_vel:{n}")
        hal._call_service_sync = _fake_set_mc_action_sync
        hal._msg_types["RequestHeader"] = lambda **kw: SimpleNamespace(**kw)
        hal._msg_types["McAction"] = lambda **kw: SimpleNamespace(**kw)
        hal._msg_types["McActionCommand"] = lambda **kw: SimpleNamespace(**kw)
        hal._msg_types["McControlArea"] = lambda **kw: SimpleNamespace(**kw)
        hal._msg_types["McPresetMotion"] = lambda **kw: SimpleNamespace(**kw)
        hal._srv_types["SetMcAction"] = SimpleNamespace(Request=lambda **kw: SimpleNamespace(**kw))
        hal._srv_types["SetMcPresetMotion"] = SimpleNamespace(Request=lambda **kw: SimpleNamespace(**kw))
        hal._srvs["set_mc_action"] = object()
        hal._srvs["set_preset_motion"] = _FakePresetClient()

        ok = hal.play_gesture("clap", explicit=True)
        self.assertTrue(ok)
        self.assertEqual(calls[0], "zero_vel:2")
        self.assertEqual(calls[1], "set_mc_action:200:STAND_DEFAULT")
        self.assertEqual(calls[2], "preset:11:3017")

        # Fire async callback #1 (error on area=11 -> triggers retry on area=3 and records telemetry)
        cb1, f1 = done_cbs.pop(0)
        cb1(f1)
        t_mid = hal.get_telemetry()
        self.assertEqual(t_mid["last_gesture_rpc_status"]["area"], 11)
        self.assertFalse(t_mid["last_gesture_rpc_status"]["ok"])
        self.assertTrue(t_mid["last_gesture_rpc_status"]["retrying"])
        self.assertEqual(rpc_reqs[1], (3, 3017))

        # Fire async callback #2 (success on area=3 -> clears reject reason & updates telemetry)
        cb2, f2 = done_cbs.pop(0)
        cb2(f2)
        t_ok = hal.get_telemetry()
        self.assertTrue(t_ok["last_gesture_rpc_status"]["ok"])
        self.assertEqual(t_ok["last_gesture_rpc_status"]["area"], 3)
        self.assertEqual(t_ok["last_gesture_rpc_status"]["task_id"], 42)
        self.assertEqual(t_ok["last_gesture_reject_reason"], "")


if __name__ == "__main__":
    unittest.main()
