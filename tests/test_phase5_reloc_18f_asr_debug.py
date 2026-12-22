"""Phase 5 regression tests: 360 global relocalization, live scan map->odom transform,
explicit default map policy, 18F 2-point calibration, ASR debug WAV capture, and VQE RMS reset."""

from __future__ import annotations

import importlib.util
import io
import json
import math
import os
import queue
import shutil
import sys
import tempfile
import unittest
import wave
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
for p in (
    ROOT,
    ROOT / "ros2_ws/src/agibot_x2_hal",
    ROOT / "ros2_ws/src/tour_guide_fsm",
    ROOT / "ros2_ws/src/tour_guide_bringup",
    ROOT / "services/brain_server",
    ROOT / "services/web_console",
):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

HAS_NUMPY = importlib.util.find_spec("numpy") is not None
HAS_SCIPY = importlib.util.find_spec("scipy") is not None
HAS_FLASK = importlib.util.find_spec("flask") is not None
SAMPLE_SG_PATH = ROOT / "tests/fixtures/sample_scene_graph.yaml"


def _make_wav_pcm16(n_samples: int = 16000, freq_hz: float = 440.0, amp: float = 0.25, sr: int = 16000) -> bytes:
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        frames = bytearray()
        for i in range(n_samples):
            val = int(max(-1.0, min(1.0, amp * math.sin(2.0 * math.pi * freq_hz * (i / float(sr))))) * 32767.0)
            frames.extend(int(val).to_bytes(2, "little", signed=True))
        wf.writeframes(bytes(frames))
    return buf.getvalue()


class TestPhase5Reloc18FAsrDebug(unittest.TestCase):
    def _copy_sample_scene(self, tmpdir: str) -> Path:
        root = Path(tmpdir)
        cfg = root / "config"
        cfg.mkdir(parents=True, exist_ok=True)
        shutil.copy2(SAMPLE_SG_PATH, cfg / "floor_scene_graph.yaml")
        return cfg / "floor_scene_graph.yaml"

    @unittest.skipIf(not (HAS_NUMPY and HAS_SCIPY), "numpy/scipy required")
    def test_global_reloc_360_large_yaw_and_kidnapped_recovery(self) -> None:
        import numpy as np
        from tour_guide_bringup.prior_reloc import (
            GlobalRelocIndex,
            make_se3_xy_yaw,
            relocalize_global_2d_3d,
            se3_to_xyzyaw,
        )

        # Asymmetric L-shaped room + distinct table obstacle so yaw & position are unambiguous
        pts = []
        for t in np.linspace(0.0, 9.0, 90):
            pts.append((t, 0.0, 0.8))
            pts.append((t, 0.0, 1.3))
        for t in np.linspace(0.0, 6.0, 60):
            pts.append((0.0, t, 0.8))
            pts.append((0.0, t, 1.3))
        for t in np.linspace(0.0, 4.5, 45):
            pts.append((t, 6.0, 0.8))
            pts.append((9.0, t * 0.8, 0.8))
        # Asymmetric diagonal Partition + island inside lab
        for t in np.linspace(3.5, 6.0, 30):
            pts.append((4.5, t, 0.9))
            pts.append((t, 2.2, 0.7))
        map_pts = np.asarray(pts, dtype=np.float64)

        g_idx = GlobalRelocIndex(map_pts)
        # True map<-odom transform: +2.2m, -1.6m, +135 deg (way beyond +-30 deg!)
        true_yaw = math.radians(135.0)
        T_true = make_se3_xy_yaw(2.2, -1.6, 0.0, true_yaw)
        T_inv = np.linalg.inv(T_true)
        sub = map_pts[::2]
        scan_odom = sub @ T_inv[:3, :3].T + T_inv[:3, 3]

        res = relocalize_global_2d_3d(
            scan_odom,
            map_pts,
            (0.0, 0.0, 0.0, 0.0),
            global_index=g_idx,
            local_xy_radius_m=2.5,
        )
        self.assertTrue(res.converged)
        self.assertGreater(res.inlier_ratio, 0.85)
        self.assertLess(res.rmse_m, 0.08)
        ex, ey, _ez, eyaw = se3_to_xyzyaw(res.T_map_from_odom)
        self.assertAlmostEqual(ex, 2.2, delta=0.12)
        self.assertAlmostEqual(ey, -1.6, delta=0.12)
        yaw_diff = math.atan2(math.sin(eyaw - true_yaw), math.cos(eyaw - true_yaw))
        self.assertLess(abs(math.degrees(yaw_diff)), 4.0)

        # Kidnapped full-map recovery: guess is 5.5m away at wrong angle
        T_kid = make_se3_xy_yaw(5.4, 3.8, 0.0, math.radians(-110.0))
        scan_kid = sub @ np.linalg.inv(T_kid)[:3, :3].T + np.linalg.inv(T_kid)[:3, 3]
        res_kid = relocalize_global_2d_3d(
            scan_kid,
            map_pts,
            (0.0, 0.0, 0.0, 0.0),
            global_index=g_idx,
            local_xy_radius_m=1.2,
            full_map_fallback=True,
        )
        self.assertTrue(res_kid.converged)
        self.assertGreater(res_kid.inlier_ratio, 0.80)

    @unittest.skipIf(not HAS_NUMPY, "numpy required")
    def test_slam_monitor_transforms_live_scan_with_map_to_odom(self) -> None:
        import numpy as np
        from web_console.slam_monitor import SlamMonitor

        with tempfile.TemporaryDirectory() as tmpdir:
            mon = SlamMonitor(Path(tmpdir))
            try:
                mon.clouds._scan_pts = np.array([[1.0, 0.0, 0.5], [0.0, 1.0, 0.5]], dtype=np.float32)
                with mon._lock:
                    mon._external_odom_source = "prior_reloc"
                    mon._last_localized_odom_mono = 1e12
                    mon._map_to_odom = (3.0, -2.0, 0.0, math.pi / 2.0)
                snap = mon.get_monitor_snapshot(bridge_mode="standalone")
                pts = snap["live_scan_2d"]
                self.assertEqual(len(pts), 2)
                # (1, 0) rotated +90deg + (3, -2) => (3.0, -1.0)
                self.assertAlmostEqual(pts[0][0], 3.0, places=2)
                self.assertAlmostEqual(pts[0][1], -1.0, places=2)
            finally:
                mon.shutdown()

    def test_explicit_default_map_save_deactivate_and_delete_policy(self) -> None:
        from web_console.state_bridge import TourConsoleBridge

        with tempfile.TemporaryDirectory() as tmpdir:
            sc_path = self._copy_sample_scene(tmpdir)
            bridge = TourConsoleBridge(scene_graph_path=sc_path, bridge_mode="standalone")
            try:
                # Save without set_as_default -> MUST NOT auto-activate as startup default
                s1 = bridge.save_slam_map("test_draft_map")
                self.assertTrue(s1["success"])
                self.assertEqual(s1["map_name"], "test_draft_map")
                self.assertEqual(getattr(bridge.scene_graph, "active_map_name", ""), "")

                # Explicit activation -> sets startup default
                act = bridge.activate_slam_map("test_draft_map")
                self.assertTrue(act["success"])
                self.assertEqual(getattr(bridge.scene_graph, "active_map_name", ""), "test_draft_map")

                # Explicit deactivate -> clears startup default and unloads runtime map
                deact = bridge.deactivate_slam_map()
                self.assertTrue(deact["success"])
                self.assertEqual(getattr(bridge.scene_graph, "active_map_name", ""), "")

                # Re-activate then delete -> deleting the default map clears active_map_name
                bridge.activate_slam_map("test_draft_map")
                dres = bridge.delete_map("test_draft_map")
                self.assertEqual(dres["deleted"], "test_draft_map")
                self.assertEqual(getattr(bridge.scene_graph, "active_map_name", ""), "")
            finally:
                bridge.shutdown()

    def test_two_point_18f_calibration_math_and_flask(self) -> None:
        from web_console.state_bridge import TourConsoleBridge

        with tempfile.TemporaryDirectory() as tmpdir:
            sc_path = self._copy_sample_scene(tmpdir)
            bridge = TourConsoleBridge(scene_graph_path=sc_path, bridge_mode="standalone")
            try:
                # Known transform: P1(1,2)->(520,664), P2(6,2)->(520,564)
                res = bridge.calibrate_map_two_point(
                    {
                        "slam_p1": {"x": 1.0, "y": 2.0},
                        "svg_p1": {"x": 520.0, "y": 664.0},
                        "slam_p2": {"x": 6.0, "y": 2.0},
                        "svg_p2": {"x": 520.0, "y": 564.0},  # moving +5m SLAM-X -> straight UP 100px in SVG (+90 deg)
                    }
                )
                self.assertTrue(res["success"])
                w2m = res["world_to_map"]
                self.assertTrue(w2m["calibrated"])
                self.assertAlmostEqual(w2m["scale_x"], 20.0, places=2)
                self.assertAlmostEqual(w2m["scale_y"], -20.0, places=2)
                self.assertAlmostEqual(w2m["rotation_deg"], 90.0, places=2)

                if HAS_FLASK:
                    from web_console.flask_app import create_app

                    app = create_app(custom_bridge=bridge)
                    client = app.test_client()
                    r = client.post(
                        "/api/map/calibrate/two_point",
                        data=json.dumps(
                            {
                                "slam_p1": {"x": 0.0, "y": 0.0},
                                "svg_p1": {"x": 500.0, "y": 600.0},
                                "scale": 18.0,
                                "rotation_deg": -15.0,
                            }
                        ),
                        content_type="application/json",
                    )
                    self.assertEqual(r.status_code, 200)
                    self.assertAlmostEqual(r.get_json()["world_to_map"]["rotation_deg"], -15.0, places=2)
            finally:
                bridge.shutdown()

    @unittest.skipIf(not HAS_NUMPY, "numpy required")
    def test_asr_debug_wav_capture_and_traversal_guard(self) -> None:
        from brain_server import speech_service as ss

        with tempfile.TemporaryDirectory() as tmpdir:
            with mock.patch.dict(os.environ, {"ASR_DEBUG_DUMP": "1", "ASR_DEBUG_DIR": tmpdir, "ASR_DEBUG_MAX_FILES": "10"}):
                rt = ss.SpeechRuntime()
                rt.asr_ready = True
                rt.asr_engine = "sensevoice"
                rt.asr_model = mock.MagicMock()
                rt.asr_model.generate.return_value = [{"text": "<|zh|><|NEUTRAL|>你好灵犀"}]

                wav_in = _make_wav_pcm16(n_samples=16000, amp=0.05)
                out = rt.transcribe(wav_in, suffix=".wav")
                self.assertIn("你好灵犀", out["text"])
                self.assertTrue(out.get("debug_clip"))

                listed = ss.list_asr_debug_clips(limit=10)
                self.assertTrue(listed["enabled"])
                self.assertEqual(len(listed["clips"]), 1)
                clip = listed["clips"][0]
                self.assertTrue((Path(tmpdir) / clip["raw_wav"]).is_file())
                self.assertTrue((Path(tmpdir) / clip["proc_wav"]).is_file())

                # Path traversal must be rejected
                self.assertIsNone(ss.resolve_asr_debug_file("../etc/passwd"))
                self.assertIsNone(ss.resolve_asr_debug_file("evil.py"))
                self.assertIsNotNone(ss.resolve_asr_debug_file(clip["raw_wav"]))

    def test_vqe_stitch_flush_resets_rms(self) -> None:
        from tour_guide_fsm.x2_multimodal_bridge import X2MultimodalBridge

        dummy = mock.MagicMock()
        dummy._vqe_stitch_buf = bytearray(b"\x10\x00" * 3200)
        dummy._vqe_stitch_stream_id = 1
        dummy._vqe_stitch_rms = 425.5
        dummy._vqe_stitch_timer = None
        dummy._vqe_stitch_lock = None
        dummy.should_block_mic_pickup.return_value = (False, "")
        dummy.console_url = "http://127.0.0.1:8090"
        dummy._audio_q = queue.Queue(maxsize=4)

        X2MultimodalBridge._flush_stitched_vqe_utterance(dummy)
        self.assertEqual(dummy._vqe_stitch_rms, 0.0)
        self.assertEqual(len(dummy._vqe_stitch_buf), 0)
        self.assertEqual(dummy._audio_q.qsize(), 1)


if __name__ == "__main__":
    unittest.main()
