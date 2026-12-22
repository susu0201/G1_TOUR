"""Regression tests for Field-13 stabilization fixes (P0-1 through P2-7)."""

from __future__ import annotations

import io
import json
import struct
import sys
import threading
import time
import wave
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import numpy as np
import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
WEB_CONSOLE_ROOT = REPO_ROOT / "services" / "web_console"
HAL_ROOT = REPO_ROOT / "ros2_ws" / "src" / "agibot_x2_hal"
FSM_ROOT = REPO_ROOT / "ros2_ws" / "src" / "tour_guide_fsm"
BRAIN_ROOT = REPO_ROOT / "services" / "brain_server"
for _p in (WEB_CONSOLE_ROOT, HAL_ROOT, FSM_ROOT, BRAIN_ROOT):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))


def _make_wav_pcm16(samples: list[int], sr: int = 16000) -> bytes:
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes(struct.pack("<" + "h" * len(samples), *samples))
    return buf.getvalue()


# ---------------------------------------------------------------------------
# P0-1: No-store HTML headers & console_build_id version beacon
# ---------------------------------------------------------------------------


def test_p0_1_flask_no_store_headers_and_build_id() -> None:
    pytest.importorskip("flask")
    from web_console import flask_app as fa

    build_id = fa._get_console_build_id()
    assert isinstance(build_id, str) and len(build_id) >= 3

    client = fa.flask_app.test_client()
    r_index = client.get("/")
    assert r_index.status_code == 200
    cc = str(r_index.headers.get("Cache-Control", ""))
    assert "no-store" in cc and "no-cache" in cc and "max-age=0" in cc
    assert r_index.headers.get("Pragma") == "no-cache"
    assert r_index.headers.get("Expires") == "0"

    r_status = client.get("/api/status")
    assert r_status.status_code == 200
    payload = r_status.get_json()
    assert payload["console_build_id"] == build_id


# ---------------------------------------------------------------------------
# P0-2: ROS2ConsoleClient.get_latest_telemetry & relative-motion odom recovery
# ---------------------------------------------------------------------------


def test_p0_2_relative_motion_odom_recovery_uses_valid_client_api() -> None:
    from web_console.ros2_console_client import _Ros2ConsoleClient
    from web_console.state_bridge import TourConsoleBridge

    cli = _Ros2ConsoleClient.__new__(_Ros2ConsoleClient)
    cli._lock = threading.Lock()
    cli._latest_status = {"odom_valid": True, "source": "fast_lio"}
    assert cli.get_latest_telemetry() == {"odom_valid": True, "source": "fast_lio"}

    bridge = TourConsoleBridge.__new__(TourConsoleBridge)
    status_seq = [{"odom_valid": False}, {"odom_valid": False}, {"odom_valid": True}]
    bridge._ros = SimpleNamespace(
        get_status=mock.Mock(side_effect=lambda: status_seq.pop(0) if status_seq else {"odom_valid": True}),
    )
    mon = SimpleNamespace(
        _mapping_active=False,
        bag_player=SimpleNamespace(is_playing=lambda: False),
        _lock=threading.RLock(),
        _session_engine="",
        engine_manager=SimpleNamespace(
            status=mock.Mock(return_value={"active": "none"}),
            ensure_started=mock.Mock(return_value={"success": True}),
        ),
        _reset_odom=mock.Mock(),
    )
    bridge.slam_monitor = mon

    with mock.patch("web_console.state_bridge.time.sleep", return_value=None):
        TourConsoleBridge._ensure_local_odom_for_relative_motion(bridge)

    mon.engine_manager.ensure_started.assert_called_once_with("fast_lio", ros_attached=True, fresh_mapping=False)
    mon._reset_odom.assert_called_once_with("fast_lio")
    assert bridge._ros.get_status.call_count >= 2


# ---------------------------------------------------------------------------
# P0-3 & P0-4: Official Localization Lifecycle + plan_global_path Gates
# ---------------------------------------------------------------------------


def test_p0_3_official_localization_map_db_and_odom_freshness(tmp_path: Path) -> None:
    from web_console.slam_monitor import SlamMonitor

    mon = SlamMonitor(tmp_path)
    mon.engine_manager.ensure_localization_running = mock.Mock(
        return_value={"success": True, "launched": False, "mode": "official"}
    )

    with mock.patch.object(mon, "_ros_attached", True):
        # Case 1: Empty official map catalog -> must fail honestly instead of silent pending
        with (
            mock.patch.object(
                mon,
                "_call_official_http_rpc_json",
                side_effect=[
                    (True, {"map_name": ""}, "ok"),
                    (True, {"map_names": []}, "ok"),
                ],
            ),
            mock.patch("web_console.slam_monitor.Path.is_file", return_value=False),
        ):
            fail_res = mon.start_localization(slam_engine="official")
        assert fail_res["success"] is False
        assert "官方地图库尚无已保存工作地图" in fail_res["message"]
        assert mon._reloc_status["state"] == "failed"

        # Case 2: Official catalog has a map -> SetCurrentWorkingMap + StartGlobalRelocalization -> localized via odom
        with (
            mock.patch.object(
                mon,
                "_call_official_http_rpc_json",
                side_effect=[
                    (True, {"map_name": ""}, "ok"),
                    (True, {"map_names": ["18f_official"]}, "ok"),
                ],
            ),
            mock.patch.object(
                mon,
                "_call_official_mapping_rpc",
                side_effect=[(True, "ok"), (True, "ok")],
            ) as rpc_mock,
        ):
            ok_res = mon.start_localization(slam_engine="official")
        assert ok_res["success"] is True
        assert rpc_mock.call_count == 2

        now_ns = time.time_ns()
        odom_msg = SimpleNamespace(
            header=SimpleNamespace(stamp=SimpleNamespace(sec=now_ns // 10**9, nanosec=now_ns % 10**9)),
            pose=SimpleNamespace(
                pose=SimpleNamespace(
                    position=SimpleNamespace(x=1.25, y=-0.40, z=0.0),
                    orientation=SimpleNamespace(x=0.0, y=0.0, z=0.0, w=1.0),
                )
            ),
        )
        mon._on_slam_odom(odom_msg, source="official_localization")
        assert mon._external_odom_source == "official_localization"
        assert mon._reloc_status["relocalized"] is True
        assert mon._reloc_status["mode"] == "official"
        assert mon._last_localized_odom_mono > 0.0


def test_p0_4_plan_global_path_modes_and_start_escape(tmp_path: Path) -> None:
    from web_console.slam_monitor import SlamMonitor

    mon = SlamMonitor(tmp_path)
    if mon.nav_grid is None:
        pytest.skip("NumPy required")

    # 30x30 free grid (0.1m resolution -> 3.0m x 3.0m), with one obstacle column at col 18 (except gap)
    gray = np.full((30, 30), 248, dtype=np.uint8)
    # Place an inflated cell right around start (0.35, 0.35 -> row=26, col=3 in top-down grid)
    gray[26, 3] = 196
    mon.nav_grid.allow_unknown = False
    mon.nav_grid.load_from_grayscale_grid(gray, resolution=0.1, origin_x=0.0, origin_y=0.0)

    with (
        mock.patch.object(mon, "_ros_attached", True),
        mock.patch.object(mon, "_sync_nav_grid", return_value=mon.nav_grid),
    ):
        # Official SLAM converged -> start_escape rescues inflated start cell within 0.45m
        mon._reset_odom("official")
        mon._external_odom_source = "official_localization"
        mon._reloc_status = {"relocalized": True}
        mon._last_localized_odom_mono = time.monotonic()
        mon._pose = (0.35, 0.35, 0.0)
        res_off = mon.plan_global_path(1.55, 0.55)
        assert res_off["success"] is True

        # Goal on occupied/inflated cell still strictly rejected
        gray_goal = gray.copy()
        gray_goal[10, 15] = 28
        mon.nav_grid.load_from_grayscale_grid(gray_goal, resolution=0.1, origin_x=0.0, origin_y=0.0)
        res_blk = mon.plan_global_path(1.55, 1.95)
        assert res_blk["success"] is False
        assert res_blk["reason"] == "goal_blocked"

        # FAST-LIO2 live continuous mode (no active prior file) also allowed
        mon._reset_odom("fast_lio")
        mon._active_prior_map_path = ""
        mon._saved_grid_active = False
        mon._external_odom_source = "fast_lio"
        mon._last_external_odom_mono = time.monotonic()
        res_live = mon.plan_global_path(1.55, 0.55)
        assert res_live["success"] is True


# ---------------------------------------------------------------------------
# P1-5: Adaptive 3D Voxel Coarsening, Floor Z Leveling & 2D-Consistent Prune
# ---------------------------------------------------------------------------


def test_p1_5_adaptive_coarsening_floor_level_and_ghost_prune() -> None:
    from web_console.cloud_store import (
        VoxelPointCloudManager,
        normalize_fastlio_floor_z,
        prune_ghost_points_against_2d_grid,
    )

    seen_cb_pose_z: list[float] = []
    mgr = VoxelPointCloudManager(
        map_voxel=0.08,
        scan_voxel=0.05,
        max_map_points=1000,
        adaptive_coarsening=True,
        dynamic_filter=False,
        level_single_floor_z=True,
    )
    mgr._frame_callback = lambda _pts, _pose, pz: seen_cb_pose_z.append(float(pz))

    # Frame 1: FAST-LIO2 points with Z drift pose_z=0.35 -> leveled to sensor frame eff_pose_z=0.0 (floor -1.04)
    gx1, gy1 = np.meshgrid(np.linspace(0.2, 6.0, 40), np.linspace(0.0, 2.0, 15))
    f1_floor = np.column_stack([gx1.ravel(), gy1.ravel(), np.full(gx1.size, -1.04 + 0.35)]).astype(np.float32)
    f1_wall = np.column_stack([gx1.ravel()[:120], np.full(120, 1.0), np.full(120, -0.20 + 0.35)]).astype(np.float32)
    mgr.ingest_xyz(
        np.vstack([f1_floor, f1_wall]),
        frame_id="camera_init",
        pose=(0.0, 0.0, 0.0),
        pose_z=0.35,
        accumulate_map=True,
        from_live_stream=True,
    )
    assert len(seen_cb_pose_z) == 1
    assert abs(seen_cb_pose_z[0]) < 1e-4

    # Frame 2: far room x=10..16m pushing voxel count well past 1000 -> triggers adaptive coarsening
    gx2, gy2 = np.meshgrid(np.linspace(10.0, 16.0, 45), np.linspace(0.0, 3.0, 20))
    f2_floor = np.column_stack([gx2.ravel(), gy2.ravel(), np.full(gx2.size, -1.04)]).astype(np.float32)
    mgr.ingest_xyz(
        f2_floor,
        frame_id="camera_init",
        pose=(10.0, 0.0, 0.0),
        pose_z=0.0,
        accumulate_map=True,
        from_live_stream=True,
    )
    pts = mgr.map_points_copy()
    assert mgr.map_voxel > 0.08
    assert float(pts[:, 0].max()) > 12.0  # Late room is NOT frozen out
    pts_leveled = normalize_fastlio_floor_z(pts)
    p05_z = float(np.percentile(pts_leveled[:, 2], 5))
    assert abs(p05_z) < 0.08  # Saved cloud floor shifted cleanly to ~0.0 m

    # Top-down grayscale grid: 40x40, res=0.1, origin=(0,0) -> world Y in [0, 4.0)
    # Row 5 => y in [3.4, 3.5); Row 25 => y in [1.4, 1.5)
    gray = np.full((40, 40), 248, dtype=np.uint8)
    gray[5, 10:25] = 28  # Confirmed north wall around y=3.45m
    ghost_pts = np.array([[1.5, 1.45, 0.85] for _ in range(80)], dtype=np.float32)  # In confirmed free corridor
    wall_pts = np.array([[1.5, 3.45, 0.85] for _ in range(80)], dtype=np.float32)  # Real wall
    floor_pts = np.array([[1.5, 1.45, 0.02] for _ in range(80)], dtype=np.float32)  # Valid floor
    combined = np.vstack([ghost_pts, wall_pts, floor_pts])

    pruned = prune_ghost_points_against_2d_grid(
        combined,
        gray,
        resolution=0.1,
        origin_x=0.0,
        origin_y=0.0,
        floor_z=0.0,
    )
    assert len(pruned) == 160  # All 80 free-space ghosts stripped; wall + floor kept intact


# ---------------------------------------------------------------------------
# P1-6 & P2-7: Paraformer Silence-Gated Passthrough + HAL/Bridge Audio Gating
# ---------------------------------------------------------------------------


def test_p1_6_paraformer_passthrough_and_speech_runtime() -> None:
    pytest.importorskip("fastapi")
    from brain_server.speech_service import SpeechRuntime, preprocess_asr_audio

    quiet_speech = [int(450 * np.sin(2.0 * np.pi * 440.0 * i / 16000.0)) for i in range(8000)]
    quiet_wav = _make_wav_pcm16(quiet_speech, sr=16000)
    out_bytes, stats = preprocess_asr_audio(quiet_wav, suffix=".wav", passthrough_if_speech=True)
    assert stats["is_silence"] is False
    assert stats["passthrough"] is True
    assert out_bytes == quiet_wav

    silence_wav = _make_wav_pcm16([12, -12] * 4000, sr=16000)
    _, sil_stats = preprocess_asr_audio(silence_wav, suffix=".wav", passthrough_if_speech=True)
    assert sil_stats["is_silence"] is True

    # Paraformer runtime passes original bytes to generate(); SenseVoice runs AGC
    seen_inputs: list[tuple[str, int]] = []
    for engine in ("paraformer", "sensevoice"):
        rt = SpeechRuntime()
        rt.asr_ready = True
        rt.asr_engine = engine
        rt.asr_model = SimpleNamespace(
            generate=lambda **kw: (seen_inputs.append((engine, Path(kw["input"]).stat().st_size)), [{"text": "测试"}])[1]
        )
        res = rt.transcribe(quiet_wav, suffix=".wav")
        assert res["text"] == "测试"
        if engine == "paraformer":
            assert res["audio_prep"]["passthrough"] is True
            assert seen_inputs[-1] == ("paraformer", len(quiet_wav))
        else:
            assert res["audio_prep"]["applied"] is True


def test_p1_6_hal_external_vel_and_bridge_non_sticky_fallback() -> None:
    pytest.importorskip("rclpy")
    from agibot_x2_hal.aimdk_x2_hal import AimDKX2HAL
    from tour_guide_fsm.x2_multimodal_bridge import X2MultimodalBridge

    hal = AimDKX2HAL()
    hal._on_external_velocity(SimpleNamespace(source="nav_ctrl", forward_velocity=0.25, lateral_velocity=0.0, angular_velocity=0.0))
    assert hal.get_telemetry()["external_vel_active"] is True
    hal._last_external_vel_mono = time.monotonic() - 10.0
    assert hal.get_telemetry()["external_vel_active"] is False

    bridge = X2MultimodalBridge.__new__(X2MultimodalBridge)
    bridge._state_lock = threading.Lock()
    bridge._vqe_lock = threading.Lock()
    bridge._robot_moving = False
    bridge._robot_moving_until = -1e9
    bridge._on_hal_telemetry_motion(SimpleNamespace(data=json.dumps({"external_vel_active": True})))
    assert bridge._robot_moving is True
    assert bridge._robot_moving_until > time.monotonic() + 2.0

    # When LocalVQE has been seen (_vqe_rx_count > 0), quiet capture_vad auto-clears sticky fallback after >= 5s
    bridge._robot_moving = False
    bridge._robot_moving_until = -1e9
    bridge._play_state_gate = SimpleNamespace(
        is_speaker_playing=lambda _now, _ref, use_ref_auto_heal=True: (False, False)
    )
    bridge._last_ref_active_ts = -1e9
    bridge._audio_worker_busy = False
    bridge._audio_worker_cooldown_until = -1e9
    bridge.allow_barge_in = True
    bridge.prefer_vqe_when_publisher_alive = True
    bridge._force_capture_vad = False
    bridge._has_active_vqe_publisher = lambda _now: True
    bridge._vqe_rx_count = 5
    bridge._vqe_streams = {}
    bridge._capture_first_rx_ts = 0.0
    bridge._last_vqe_rx_ts = 0.0
    bridge.vqe_stale_fallback_sec = 12.0
    bridge.capture_vqe_idle_sec = 10.0
    bridge.enable_capture_fallback = True
    bridge._vqe_stale_warned = True
    bridge._capture_fallback_last_active_ts = 10.0
    bridge._capture_pkts_rx = 0
    bridge._capture_locked_mic_idx = 0
    bridge._last_capture_layout = (4, 2, 2)
    bridge._layout_changed_ts = 0.0
    bridge._layout_early_diag_logged = 2
    bridge._last_capture_diag_ts = 100.0
    bridge._diag_max_mic_rms = 0.0
    bridge._diag_max_ref_rms = 0.0
    bridge._diag_max_ch0_rms = 0.0
    bridge._diag_max_ch1_rms = 0.0
    bridge._last_vqe_hb_ts = 100.0
    bridge._last_vqe_stream_id = 0
    bridge._publish_audio_heartbeat = mock.Mock()
    bridge._dispatch_audio = mock.Mock()
    bridge._capture_vad = SimpleNamespace(
        feed=lambda *_a, **_kw: None,
        is_speaking=False,
        reset_speech=mock.Mock(),
        configure_profile=mock.Mock(),
        noise_floor=10.0,
    )
    bridge.get_logger = lambda: SimpleNamespace(info=lambda *_a: None, warn=lambda *_a: None)

    pcm_quiet = struct.pack("<" + "h" * (480 * 4), *([5] * (480 * 4)))
    msg = SimpleNamespace(
        data=SimpleNamespace(data=pcm_quiet),
        info=SimpleNamespace(channels=4, sample_rate=16000),
        mic_channels=2,
        ref_channels=2,
    )
    with (
        mock.patch("tour_guide_fsm.x2_multimodal_bridge.time.monotonic", return_value=100.0),
        mock.patch.object(bridge, "should_block_mic_pickup", return_value=(False, "")),
    ):
        bridge._on_audio_capture(msg)

    assert bridge._vqe_stale_warned is False
    bridge._capture_vad.reset_speech.assert_called()
