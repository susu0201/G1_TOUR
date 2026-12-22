"""Unit tests for MockX2HAL, InterruptGate, BrainLinkMonitor, and TourGuideStateMachine."""

from __future__ import annotations

import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
for p in (ROOT / "ros2_ws/src/agibot_x2_hal", ROOT / "ros2_ws/src/tour_guide_fsm"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from agibot_x2_hal.aimdk_x2_hal import EXPRESSION_EMOJI_MAP, GESTURE_PRESET_MAP, AimDKX2HAL, wav_bytes_to_pcm16k
from agibot_x2_hal.base_hal import Pose2D
from agibot_x2_hal.mock_hal import MockX2HAL
from tour_guide_fsm.behavior_tree import TourGuideStateMachine
from tour_guide_fsm.brain_link_monitor import BrainLinkMonitor, BrainLinkState
from tour_guide_fsm.interrupt_gate import InterruptCandidate, InterruptGate, InterruptMode
from tour_guide_fsm.scene_graph import DEFAULT_SCENE_GRAPH_PATH, FloorSceneGraph


class TestHalAndFsm(unittest.TestCase):
    def test_command_receipt_wire(self):
        try:
            from rclpy.serialization import deserialize_message, serialize_message
        except ImportError:
            self.skipTest('requires ROS2')
        from tour_guide_fsm.fsm_node import _command_receipt, ExecuteTourCommand
        for status in ('rejected', 'accepted', 'completed'):
            reason = 'lidar_unavailable' if status == 'rejected' else ''
            msg = _command_receipt(ExecuteTourCommand.Response(), {
                'status': status, 'success': not reason, 'state': 'WELCOMING', 'task_id': 17, 'reason': reason})
            read = deserialize_message(serialize_message(msg), ExecuteTourCommand.Response)
            self.assertEqual((read.status, read.task_id, read.reason, read.success), (status, 17, reason, not reason))

    def setUp(self) -> None:
        self.sg = FloorSceneGraph.from_yaml(ROOT / "tests/fixtures/sample_scene_graph.yaml")
        self.hal = MockX2HAL()
        self.fsm = TourGuideStateMachine(hal=self.hal, scene_graph=self.sg)

    def test_navigate_door_crowd_and_explain(self) -> None:
        self.sg.devices['poi_1803_dexterous_hand'].movable = False
        res = self.fsm.navigate_to_room("1803")
        self.assertTrue(res["success"])
        self.assertEqual(res["state"], "NAVIGATING")

        # Simulate closed door polite prompt and automatic resume
        self.hal.inject_door_closed(True)
        self.fsm.tick(0.2)
        self.assertEqual(self.fsm.ctx.state, "WAITING_DOOR")
        self.assertTrue(any("门暂时关闭" in s.text for s in self.hal.speech_history))

        self.hal.inject_door_closed(False)
        self.hal.inject_crowd_blocked(True)
        self.fsm.tick(0.2)
        self.assertEqual(self.fsm.ctx.state, "YIELDING_CROWD")
        self.assertTrue(any("借过一下" in s.text for s in self.hal.speech_history))

        self.hal.inject_crowd_blocked(False)
        for _ in range(120):
            self.fsm.tick(0.5)
            if self.fsm.ctx.state == "EXPLAINING":
                break
        self.assertEqual(self.fsm.ctx.state, "EXPLAINING")
        self.assertEqual(self.fsm.ctx.current_room_id, "1803")
        self.assertEqual(self.fsm.ctx.current_poi_id, "poi_1803_dexterous_hand")
        self.assertTrue(len(self.hal.gesture_history) >= 1)
        self.assertTrue(len(self.hal.expression_history) >= 1)

    def test_movable_needs_confirmation(self):
        import time
        from types import SimpleNamespace
        from unittest.mock import patch
        dev = self.sg.devices['poi_1803_dexterous_hand']
        dev.movable = True
        dev.footprint_bounds = [1, -1, 2, 1]
        dev.pose = Pose2D(0, 0, 0)
        self.fsm.ctx.target_poi_id = dev.poi_id
        self.fsm.ctx.target_room_id = dev.room_id
        self.fsm._on_arrived_at_room()
        self.assertEqual(self.fsm.ctx.state, 'ALIGNING')
        self.fsm.tick()
        self.assertEqual(self.fsm.ctx.state, 'QA')
        self.fsm.locate_object_fn = lambda _: dict(found=True, depth_valid=True, intrinsics_live=True,
            range_source='rgbd_depth', head_yaw_source='tf', sync_dt_ms=5, confidence=.8,
            rgb_stamp_s=time.time(), depth_stamp_s=time.time(), position_base_m=[1.2, 0])
        self.fsm._begin_alignment(dev)
        self.fsm.tick()
        self.fsm._alignment['future'].result(timeout=1)
        with patch.object(self.hal, 'step_navigation', return_value=SimpleNamespace(state='ARRIVED', current_pose=dev.pose)):
            self.fsm.tick()
        self.assertEqual(self.fsm.ctx.state, 'EXPLAINING')
        self.fsm._begin_alignment(dev)
        self.fsm._alignment['deadline'] = 0
        self.fsm.tick()
        self.assertEqual(self.fsm.ctx.state, 'QA')

    def test_tool_calls_pause_resume_and_standby(self) -> None:
        self.fsm.handle_tool_call("switch_audience_level", {"audience_level": "expert"})
        self.assertEqual(self.fsm.ctx.audience_level, "expert")
        self.fsm.handle_tool_call("navigate_to_room", {"room_id": "1806"})
        self.fsm.handle_tool_call("pause_tour", {})
        self.fsm.tick(0.2)
        self.assertEqual(self.fsm.ctx.state, "PAUSED")
        self.fsm.handle_tool_call("resume_tour", {})
        self.assertEqual(self.fsm.ctx.state, "NAVIGATING")
        self.fsm.handle_tool_call("return_to_standby", {})
        self.assertEqual(self.fsm.ctx.state, "RETURNING")

    def test_stop_discards_pending_alignment_and_navigation(self):
        self.assertTrue(self.fsm.navigate_to_room('1803')['success'])
        self.fsm._begin_alignment(self.sg.devices['poi_1803_dexterous_hand'])
        self.fsm.ctx.tour_auto_advance = True
        self.assertTrue(self.fsm.stop_motion()['success'])
        self.fsm.tick()
        self.assertEqual(self.hal.step_navigation(0.).state, 'IDLE')
        self.assertIsNone(self.fsm._alignment)
        self.assertFalse(self.fsm.ctx.tour_auto_advance or self.hal.speech_history)

    def test_real_planner_disallows_injected_estimate(self):
        self.fsm.device_path_fn = mock.Mock()
        with mock.patch.object(self.hal, 'approach_relative', create=True) as drive:
            res = self.fsm.approach_object('device', locate_result=dict(found=True, depth_valid=True, distance_m=3))
            self.assertFalse(res['success'])
            drive.assert_not_called()

    def test_failed_navigation_aborts_following_steps(self):
        with mock.patch.object(self.fsm, 'navigate_to_room', return_value={'success': True}):
            self.fsm.start_action_sequence([{'name': 'navigate_to_room', 'arguments': {'room_id': '1803'}},
                                            {'name': 'play_gesture', 'arguments': {'gesture_id': 'wave'}}], blocking=True)
        self.assertEqual(self.fsm.get_sequence_status()['reason'], 'step_failed:navigate_to_room')
        self.assertFalse(self.hal.gesture_history)

    def test_interrupt_gate_modes(self) -> None:
        gate = InterruptGate(mode=InterruptMode.GROUP_ANTI_FALSE_TRIGGER)
        side_chatter = InterruptCandidate(source="mic", doa_deg=75.0, distance_m=2.8, snr_db=6.0, transcript="随便聊聊")
        self.assertFalse(gate.evaluate(side_chatter, robot_speaking=True).accepted)

        wake_req = InterruptCandidate(source="mic", doa_deg=75.0, distance_m=2.8, snr_db=9.0, transcript="你好灵犀，请问这是什么")
        self.assertTrue(gate.evaluate(wake_req, robot_speaking=True).accepted)

        frontal_near = InterruptCandidate(source="mic", doa_deg=10.0, distance_m=1.1, snr_db=14.0, transcript="请讲一下原理")
        self.assertTrue(gate.evaluate(frontal_near, robot_speaking=True).accepted)

        gate.set_mode(InterruptMode.ONE_ON_ONE_FREE)
        self.assertTrue(gate.evaluate(side_chatter, robot_speaking=True).accepted)

    def test_brain_link_roaming_degradation_and_recovery(self) -> None:
        mon = BrainLinkMonitor(degraded_timeout_s=2.5, offline_timeout_s=5.0, healthy_recovery_count=3)
        self.assertEqual(mon.record_heartbeat(10.0, True, rtt_ms=15.0), BrainLinkState.ONLINE)
        self.assertEqual(mon.check_timeout(13.0), BrainLinkState.DEGRADED)
        self.assertEqual(mon.check_timeout(16.0), BrainLinkState.OFFLINE_FALLBACK)
        self.assertEqual(mon.record_heartbeat(17.0, True, rtt_ms=12.0), BrainLinkState.OFFLINE_FALLBACK)
        self.assertEqual(mon.record_heartbeat(18.0, True, rtt_ms=11.0), BrainLinkState.OFFLINE_FALLBACK)
        self.assertEqual(mon.record_heartbeat(19.0, True, rtt_ms=10.0), BrainLinkState.ONLINE)

    def test_aimdk_skeleton_guards(self) -> None:
        skeleton = AimDKX2HAL()
        audio_status = skeleton.get_audio_frontend_status()
        self.assertTrue(audio_status.builtin_cloud_disabled)
        self.assertFalse(audio_status.local_vqe_active)
        self.assertEqual(EXPRESSION_EMOJI_MAP["happy"], 90)
        self.assertEqual(GESTURE_PRESET_MAP["wave_welcome"], (2, 1002))

        self.assertFalse(skeleton.navigate_to_pose(Pose2D(1.0, 2.0, 0.0)))
        self.assertEqual(skeleton.step_navigation(0.0).state, "IDLE")
        self.assertIn("locomotion_locked_safe_mode", skeleton.step_navigation(0.0).reason)

        self.assertTrue(skeleton.play_gesture("wave_welcome"))
        self.assertEqual(skeleton.gesture_history[-1], "wave_welcome")

        skeleton.emergency_stop()
        self.assertEqual(skeleton.step_navigation(0.0).state, "ESTOP")
        self.assertEqual(skeleton.step_navigation(0.0).reason, "estop_active")
        self.assertFalse(skeleton.navigate_to_pose(Pose2D(1.0, 2.0, 0.0)))
        self.assertFalse(skeleton.play_gesture("wave_welcome"))

    def test_wav_bytes_to_pcm16k_resample(self) -> None:
        import io
        import math
        import struct
        import wave

        sr = 24000
        dur_s = 0.25
        n_samples = int(sr * dur_s)
        stereo_samples = []
        for i in range(n_samples):
            val = int(0.4 * 32767.0 * math.sin(2.0 * math.pi * 440.0 * (i / sr)))
            stereo_samples.extend((val, val))
        buf = io.BytesIO()
        with wave.open(buf, "wb") as wf:
            wf.setnchannels(2)
            wf.setsampwidth(2)
            wf.setframerate(sr)
            wf.writeframes(struct.pack(f"<{len(stereo_samples)}h", *stereo_samples))

        pcm16k = wav_bytes_to_pcm16k(buf.getvalue())
        expected_bytes = int(16000 * dur_s) * 2
        self.assertAlmostEqual(len(pcm16k), expected_bytes, delta=16)
        self.assertGreater(len(pcm16k), 0)

    def test_aimdk_audio_playback_keeps_constant_token_id_per_turn(self) -> None:
        import io
        import struct
        import threading
        import time
        import wave

        hal = AimDKX2HAL()
        published = []

        class _FakePub:
            def publish(self, msg):
                published.append(msg)

        class _FakeMsg:
            def __init__(self, **kwargs):
                self.__dict__.update(kwargs)

        hal._pubs["audio_playback"] = _FakePub()
        hal._msg_types.update(
            {
                "AudioPlayback": _FakeMsg,
                "AudioInfo": _FakeMsg,
                "AudioData": _FakeMsg,
            }
        )
        hal._aimdk_bound = True
        hal.BURST_SLEEP_S = 0.0
        hal.PREBUFFER_LEAD_S = 10.0

        def _make_wav(dur_s: float = 0.6) -> bytes:
            n = int(16000 * dur_s)
            buf = io.BytesIO()
            with wave.open(buf, "wb") as wf:
                wf.setnchannels(1)
                wf.setsampwidth(2)
                wf.setframerate(16000)
                wf.writeframes(struct.pack(f"<{n}h", *([1000] * n)))
            return buf.getvalue()

        w = _make_wav(0.6)  # 19200 bytes > PCM_CHUNK_BYTES (14400)
        self.assertTrue(hal.enqueue_wav_bytes(w, turn_id="t1", replace=True))
        self.assertTrue(hal.enqueue_wav_bytes(w, turn_id="t1", replace=False))
        # Stale turn_id must be rejected without interrupting active turn
        self.assertFalse(hal.enqueue_wav_bytes(w, turn_id="stale", replace=False))

        deadline = time.monotonic() + 2.0
        while len(published) < 4 and time.monotonic() < deadline:
            time.sleep(0.02)

        self.assertGreaterEqual(len(published), 4)
        token_ids_turn1 = {m.token_id for m in published}
        self.assertEqual(len(token_ids_turn1), 1, f"token_id drifted within same turn: {token_ids_turn1}")
        self.assertEqual(published[0].info.size, hal.PCM_CHUNK_BYTES)

        # Replacing with new turn or barge-in must change token_id
        before_count = len(published)
        self.assertTrue(hal.enqueue_wav_bytes(w, turn_id="t2", replace=True))
        deadline = time.monotonic() + 2.0
        while len(published) < before_count + 2 and time.monotonic() < deadline:
            time.sleep(0.02)
        new_tokens = {m.token_id for m in published[before_count:]}
        self.assertTrue(new_tokens.isdisjoint(token_ids_turn1))

    def test_agent_voice_ctl_status_and_idempotent_reload(self) -> None:
        import json
        from http.server import BaseHTTPRequestHandler, HTTPServer
        import threading
        from agibot_x2_hal.agent_voice_ctl import read_builtin_voice_status, set_builtin_voice

        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            agent_cfg = tmp / "agent_config.yaml"
            omnis_cfg = tmp / "omnis_sdk_config.json"
            agent_cfg.write_text(json.dumps({"run_mode": "normal"}), encoding="utf-8")
            omnis_cfg.write_text(json.dumps({"run_mode": 1}), encoding="utf-8")

            calls = []
            state = {"pid": 1001, "status": "Running(1001)"}

            class _Handler(BaseHTTPRequestHandler):
                def log_message(self, fmt, *args):
                    return

                def do_GET(self):
                    calls.append(("GET", self.path))
                    self.send_response(200)
                    self.send_header("Content-Type", "application/json")
                    self.end_headers()
                    self.wfile.write(json.dumps({"data": state, "status": "success"}).encode("utf-8"))

                def do_POST(self):
                    calls.append(("POST", self.path))
                    if self.path == "/json/stop_app":
                        state["pid"] = -1
                        state["status"] = "Exited"
                        self.send_response(200)
                        self.end_headers()
                        self.wfile.write(json.dumps({"status": "success"}).encode("utf-8"))
                    elif self.path == "/json/start_app":
                        state["pid"] = 2002
                        state["status"] = "Running(2002)"
                        # Simulate em-server auto-respawned already running
                        self.send_response(500)
                        self.end_headers()
                        self.wfile.write('启动应用失败: Process "agent" already running, pid is 2002'.encode("utf-8"))
                        new_int = 2 if json.loads(agent_cfg.read_text(encoding="utf-8")).get("run_mode") == "only_voice" else 1
                        omnis_cfg.write_text(json.dumps({"run_mode": new_int}), encoding="utf-8")

            srv = HTTPServer(("127.0.0.1", 0), _Handler)
            t = threading.Thread(target=srv.serve_forever, daemon=True)
            t.start()
            em_url = f"http://127.0.0.1:{srv.server_port}"
            try:
                st = read_builtin_voice_status(em_url=em_url, agent_cfg_path=agent_cfg, omnis_cfg_path=omnis_cfg)
                self.assertTrue(st["enabled"])
                self.assertEqual(st["agent_pid"], 1001)

                # Idempotent when already normal
                no_op = set_builtin_voice(True, em_url=em_url, agent_cfg_path=agent_cfg, omnis_cfg_path=omnis_cfg)
                self.assertTrue(no_op["success"])
                self.assertFalse(no_op["reloaded"])

                # Switch off -> only_voice + reload
                res_off = set_builtin_voice(
                    False,
                    set_property_fn=lambda m: bool(agent_cfg.write_text(json.dumps({"run_mode": m}), encoding="utf-8")),
                    em_url=em_url,
                    agent_cfg_path=agent_cfg,
                    omnis_cfg_path=omnis_cfg,
                    poll_interval_s=0.05,
                    wait_ready_s=2.0,
                )
                self.assertTrue(res_off["success"])
                self.assertTrue(res_off["reloaded"])
                self.assertFalse(res_off["enabled"])
                self.assertEqual(res_off["effective_mode"], "only_voice")
                self.assertEqual(res_off["omnis_run_mode"], 2)
                self.assertEqual(res_off["agent_pid"], 2002)
            finally:
                srv.shutdown()
                srv.server_close()

    def test_fsm_get_robot_status_tool_call(self) -> None:
        out = self.fsm.handle_tool_call("get_robot_status", {})
        self.assertTrue(out["success"])
        self.assertIn("telemetry", out)
        self.assertEqual(out["telemetry"]["backend"], "mock_x2_hal")

    def test_welcoming_state_clear_estop_and_no_virtual_arrival(self) -> None:
        # 1) start_welcome_tour enters canonical WELCOMING state when route queue is empty
        with mock.patch.object(self.sg, "expand_route", return_value=[]):
            welcome_res = self.fsm.start_welcome_tour()
        self.assertTrue(welcome_res["success"])
        self.assertEqual(welcome_res["state"], "WELCOMING")

        # 2) clear_emergency_stop restores IDLE cleanly
        self.hal.emergency_stop("unit_test_estop")
        self.fsm.tick(0.1)
        self.assertEqual(self.fsm.ctx.state, "ESTOP")
        cleared = self.fsm.clear_emergency_stop()
        self.assertTrue(cleared["success"])
        self.assertEqual(self.fsm.ctx.state, "IDLE")

        # 3) A locked real chassis cannot report arrival or start a room explanation.
        real_hal_ro = AimDKX2HAL(enable_locomotion=False, enable_gestures=False)
        fsm_ro = TourGuideStateMachine(hal=real_hal_ro, scene_graph=self.sg)
        nav = fsm_ro.navigate_to_room("1803")
        self.assertFalse(nav["success"])
        self.assertNotEqual(fsm_ro.ctx.state, "NAVIGATING")
        fsm_ro.tick(0.6)
        self.assertNotEqual(fsm_ro.ctx.state, "EXPLAINING")
        self.assertNotEqual(fsm_ro.ctx.current_room_id, "1803")

    def test_agent_voice_ctl_refuses_corrupt_yaml_and_hal_safety_telemetry(self) -> None:
        from agibot_x2_hal.agent_voice_ctl import _write_agent_config_run_mode

        with tempfile.TemporaryDirectory() as tmpdir:
            corrupt_cfg = Path(tmpdir) / "agent_config.yaml"
            corrupt_cfg.write_text(":::\n  [unclosed", encoding="utf-8")
            self.assertFalse(_write_agent_config_run_mode(corrupt_cfg, "only_voice"))
            self.assertEqual(corrupt_cfg.read_text(encoding="utf-8"), ":::\n  [unclosed")

        hal = AimDKX2HAL(enable_locomotion=True, enable_gestures=True)
        hal._mc_action_desc = "STAND_DEFAULT"
        hal._mc_action_value = 0
        self.assertTrue(hal.check_motion_safety()[0])
        hal._mc_input_source = "rc"
        self.assertTrue(hal.check_gesture_safety()[0])
        hal._mc_input_source = "vr"
        self.assertFalse(hal.check_gesture_safety()[0])
        hal._mc_input_source = "interaction"
        tel = hal.get_telemetry()
        self.assertIn("speaking", tel)

        hal.emergency_stop("unit_estop")
        self.assertTrue(hal.get_telemetry()["estop_active"])
        hal.clear_emergency_stop()
        self.assertFalse(hal.get_telemetry()["estop_active"])


if __name__ == "__main__":
    unittest.main()
