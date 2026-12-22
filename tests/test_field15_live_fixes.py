"""Field-15 regressions covering live-log fixes: gateway agent endpoints, SceneGraph3D fallback,
HAL waist settle & obstacle detour, FSM suspend/resume & A* approach, ASR quiet AGC & hotwords,
and multi-turn humanized prompts.
"""

from __future__ import annotations

import io
import math
import time
import types
import wave
from pathlib import Path
from typing import Any, Dict, List
from unittest.mock import MagicMock, patch

import numpy as np
import pytest
import yaml


ROOT = Path(__file__).resolve().parent.parent


def _has_module(name: str) -> bool:
    try:
        __import__(name)
        return True
    except ImportError:
        return False


def _make_wav_bytes(samples: np.ndarray, sample_rate: int = 16000) -> bytes:
    buf = io.BytesIO()
    clipped = np.clip(samples, -32768, 32767).astype(np.int16)
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        wf.writeframes(clipped.tobytes())
    return buf.getvalue()


# ---------------------------------------------------------------------------
# 1. Gateway fixes: /api/agent/policy (500), /api/agent/cancel (500), /api/agent/tasks (404)
# ---------------------------------------------------------------------------


def test_gateway_agent_policy_cancel_and_tasks_routes(monkeypatch: Any) -> None:
    if not _has_module("web_console.server_gateway"):
        pytest.skip("web_console.server_gateway not available")

    from web_console import server_gateway

    recorded: List[Dict[str, Any]] = []

    class _FakeResp:
        def __init__(self, status_code: int, payload: Dict[str, Any]) -> None:
            import json

            self.status_code = status_code
            self.content = json.dumps(payload).encode("utf-8")
            self.headers = {"Content-Type": "application/json"}

    app = server_gateway.create_gateway_app(
        robot_url="",
        brain_url="http://127.0.0.1:8100",
        speech_url="http://127.0.0.1:8115",
        enable_auto_discover=False,
    )

    def _fake_session_request(method: str, url: str, **kwargs: Any) -> _FakeResp:
        recorded.append({"method": method, "url": url, "data": kwargs.get("data")})
        return _FakeResp(200, {"ok": True, "url": url, "method": method})

    # Replace requests.Session.request globally for the app's internal session
    import requests

    monkeypatch.setattr(requests.Session, "request", lambda self, method, url, **kw: _fake_session_request(method, url, **kw))

    client = app.test_client()

    # Robot offline -> POST /api/agent/policy & /api/agent/cancel must forward to Brain (no state.get_robot_url crash)
    r_pol_off = client.post("/api/agent/policy", json={"autonomy_level": "L2_AUTONOMOUS_EXPLORE"})
    assert r_pol_off.status_code == 200
    assert recorded[-1]["url"] == "http://127.0.0.1:8100/v1/agent/policy"

    r_can_off = client.post("/api/agent/cancel", json={"reason": "test"})
    assert r_can_off.status_code == 200
    assert recorded[-1]["url"] == "http://127.0.0.1:8100/v1/agent/cancel"

    # GET /api/agent/tasks?limit=10 must route to /v1/agent/tasks/recent?limit=10 (was 404)
    r_tasks = client.get("/api/agent/tasks?limit=10")
    assert r_tasks.status_code == 200
    assert recorded[-1]["url"] == "http://127.0.0.1:8100/v1/agent/tasks/recent?limit=10"

    # Robot online -> POST /api/agent/policy & /api/agent/cancel must forward to discovered Orin URL
    # Update internal gateway state via direct _discover_candidates/probe or test via a new app with robot_url
    app_on = server_gateway.create_gateway_app(
        robot_url="http://192.168.1.200:8080",
        brain_url="http://127.0.0.1:8100",
        speech_url="http://127.0.0.1:8115",
        enable_auto_discover=False,
    )
    # Mark probe online by letting _probe_robot succeed during client call
    monkeypatch.setattr(
        requests.Session,
        "get",
        lambda self, url, **kw: types.SimpleNamespace(
            status_code=200,
            json=lambda: {"robot_name": "x2_ultra", "scene_id": "floor_18f"},
            headers={"Content-Type": "application/json"},
            content=b'{"robot_name":"x2_ultra"}',
        ),
    )
    on_client = app_on.test_client()
    r_pol_on = on_client.post("/api/agent/policy", json={"autonomy_level": "L1_VISUAL_APPROACH"})
    assert r_pol_on.status_code == 200
    assert recorded[-1]["url"] == "http://192.168.1.200:8080/api/agent/policy"

    r_can_on = on_client.post("/api/agent/cancel", json={"reason": "operator"})
    assert r_can_on.status_code == 200
    assert recorded[-1]["url"] == "http://192.168.1.200:8080/api/agent/cancel"


# ---------------------------------------------------------------------------
# 2. SceneGraph3D graceful fallback when scene_graph_3d import is missing
# ---------------------------------------------------------------------------


def test_bridge_scene_graph_3d_graceful_fallback() -> None:
    if not _has_module("web_console.bridge_agent_mixin"):
        pytest.skip("web_console.bridge_agent_mixin not available")

    from web_console.bridge_agent_mixin import AgentBridgeMixin

    class _DummyBridge(AgentBridgeMixin):
        def __init__(self) -> None:
            dev = types.SimpleNamespace(
                room_id="1801",
                name="机械臂工位",
                aliases=["机械臂", "1801设备"],
                pose=types.SimpleNamespace(x=2.5, y=1.2, yaw=0.4),
            )
            self.scene_graph = types.SimpleNamespace(devices={"arm_1801": dev})
            self.scene_manager = types.SimpleNamespace(get_active_scene_id=lambda: "floor_18f")
            self.robot_pose = types.SimpleNamespace(x=0.0, y=0.0, yaw=0.0)

        def get_scene_graph_3d_store(self) -> Any:
            raise ModuleNotFoundError("No module named 'scene_graph_3d'")

    b = _DummyBridge()
    nodes_res = b.get_scene_graph_nodes()
    assert nodes_res["ok"] is True
    assert nodes_res["degraded"] is True
    assert nodes_res["total"] == 1
    assert nodes_res["nodes"][0]["node_id"] == "arm_1801"

    q_res = b.query_scene_graph(query="机械臂")
    assert q_res["ok"] is True
    assert q_res["degraded"] is True
    assert q_res["total"] == 1
    assert q_res["hits"][0]["node_id"] == "arm_1801"
    assert q_res["hits"][0]["distance_from_robot_m"] is not None

    q_ov = b.query_scene_graph(query="机械臂", node_kind="open_vocab_3d")
    assert q_ov["ok"] is True
    assert q_ov["degraded"] is True
    assert q_ov["total"] == 0


# ---------------------------------------------------------------------------
# 3. HAL pre-locomotion waist settle & obstacle detour rotation
# ---------------------------------------------------------------------------


def test_hal_prepare_for_locomotion_stops_gesture_and_expires_stale_wait() -> None:
    if not _has_module("agibot_x2_hal.aimdk_x2_hal"):
        pytest.skip("agibot_x2_hal not available")

    from agibot_x2_hal.aimdk_x2_hal import AimDKX2HAL

    hal = AimDKX2HAL(enable_locomotion=True, enable_gestures=True)
    hal._aimdk_bound = True
    hal._mc_action_value = 300
    hal._mc_action_desc = "LOCOMOTION_DEFAULT"
    hal._mc_motion_player_state = 2
    hal._auto_owner = {"epoch": 1, "area": 21, "task_id": 7, "in_flight": False}
    hal._gesture_finish = {"waiting_idle": True, "ts": time.time() - 2.0, "task_id": 7, "area": 21}

    stop_calls: List[str] = []

    def _fake_stop_gesture(reason: str = "") -> Dict[str, Any]:
        stop_calls.append(reason)
        hal._mc_motion_player_state = 0
        hal._auto_owner = None
        hal._last_mc_ts = time.time()
        return {"success": True}

    hal.stop_gesture = _fake_stop_gesture  # type: ignore[method-assign]
    hal._enable_motion_input_source = lambda: True  # type: ignore[method-assign]

    ok, reason = hal._prepare_for_locomotion(timeout_s=0.6)
    assert ok is True, reason
    assert "pre_locomotion" in stop_calls
    assert hal._gesture_finish["waiting_idle"] is False


def test_hal_follow_path_rotates_toward_detour_when_blocked_ahead() -> None:
    if not _has_module("agibot_x2_hal.aimdk_x2_hal"):
        pytest.skip("agibot_x2_hal not available")

    from agibot_x2_hal.aimdk_x2_hal import AimDKX2HAL
    from agibot_x2_hal.base_hal import Pose2D

    hal = AimDKX2HAL(enable_locomotion=True, enable_gestures=False)
    hal._aimdk_bound = True
    hal._current_pose = Pose2D(0.0, 0.0, 0.0)
    hal._odom_source = "prior_reloc"
    hal._last_odom_ts = time.time()
    hal._nav_epoch = 1

    # Front blocked (0.45m), goal/detour is at +30 deg (+y left)
    mono_now = time.monotonic()
    lidar = hal._sensors["lidar"]
    lidar.valid_mono = mono_now
    lidar.valid_at = time.time()
    lidar.received = time.time()
    lidar.stamp = time.time()
    lidar.error = "ok"
    lidar.distance = 0.45
    lidar.left = 1.6
    lidar.right = 1.5

    safety_calls: List[Dict[str, Any]] = []
    vel_cmds: List[tuple[float, float, float]] = []

    def _fake_safety(*, require_forward_clear: bool = True, require_live_lidar: bool = True, **_kw: Any) -> tuple[bool, str]:
        safety_calls.append({"require_forward_clear": require_forward_clear, "require_live_lidar": require_live_lidar})
        if require_forward_clear:
            return False, "front_obstacle_0.45m"
        return True, "ok"

    def _fake_pub(vx: float, vy: float, wz: float, seq: int = 0) -> None:
        vel_cmds.append((vx, vy, wz))
        hal._nav_cancel.set()  # stop immediately after verifying rotation command

    hal._prepare_for_locomotion = lambda timeout_s=4.5: (True, "ok")  # type: ignore[method-assign]
    hal.check_motion_safety = _fake_safety  # type: ignore[method-assign]
    hal._publish_velocity_cmd = _fake_pub  # type: ignore[method-assign]
    hal._publish_velocity_zero_burst = lambda n=1: None  # type: ignore[method-assign]
    hal._disable_motion_input_source = lambda: None  # type: ignore[method-assign]

    # Target point 2m ahead, 1.15m left -> ~30 deg heading error (>= 14 deg, < 38 deg)
    with patch("agibot_x2_hal.hal_motion_mixin._hal_sleep", return_value=None):
        hal._run_path_follower(
            my_nav_epoch=1,
            target=Pose2D(2.0, 1.15, 0.0),
            path_points=[(0.0, 0.0), (2.0, 1.15)],
            max_speed_mps=0.30,
            align_final_yaw=False,
        )

    assert any(c["require_forward_clear"] is False for c in safety_calls)
    assert len(vel_cmds) == 1
    vx, vy, wz = vel_cmds[0]
    assert vx == 0.0 and vy == 0.0 and wz > 0.0


# ---------------------------------------------------------------------------
# 4. FSM interrupted navigation resume, A* approach_object & standby replan
# ---------------------------------------------------------------------------


def _build_fsm_with_mock() -> tuple[Any, Any]:
    from agibot_x2_hal.mock_hal import MockX2HAL
    from tour_guide_fsm.behavior_tree import TourGuideStateMachine
    from tour_guide_fsm.scene_graph import FloorSceneGraph

    hal = MockX2HAL()
    orig_nav_pose = hal.navigate_to_pose

    def _flex_nav_pose(
        target: Any,
        max_speed_mps: float = 0.5,
        *,
        arrival_tolerance_m: Any = None,
        require_planner: bool = False,
        align_final_yaw: bool = True,
        path_points: Any = None,
        replan_fn: Any = None,
    ) -> bool:
        return orig_nav_pose(
            target,
            max_speed_mps=max_speed_mps,
            arrival_tolerance_m=arrival_tolerance_m,
            require_planner=require_planner,
            align_final_yaw=align_final_yaw,
        )

    hal.navigate_to_pose = _flex_nav_pose  # type: ignore[method-assign]
    sg = FloorSceneGraph.from_yaml(ROOT / "config/floor_scene_graph.yaml")
    # Pick any available room/device or ensure deterministic test room
    path_calls: List[str] = []

    def _pose_path(pose: Any, label: str = "") -> List[List[float]]:
        path_calls.append(label)
        cur = hal.get_telemetry()["pose"]
        return [[float(cur["x"]), float(cur["y"])], [float(pose.x), float(pose.y)]]

    fsm = TourGuideStateMachine(
        hal=hal,
        scene_graph=sg,
        device_path_fn=lambda dev: _pose_path(dev.pose, str(getattr(dev, "device_id", "") or getattr(dev, "name", ""))),
        pose_path_fn=_pose_path,
    )
    return fsm, path_calls


def test_fsm_suspended_nav_saves_and_resumes_across_interrupts() -> None:
    if not _has_module("tour_guide_fsm.behavior_tree"):
        pytest.skip("tour_guide_fsm.behavior_tree not available")

    from tour_guide_fsm.behavior_tree import InterruptCandidate
    from agibot_x2_hal.base_hal import NavStatus

    fsm, _ = _build_fsm_with_mock()
    room_id = next(iter(fsm.scene_graph.rooms.keys()))

    # Pause mid-navigation -> saves suspended room nav -> resume restarts NAVIGATING
    r_nav = fsm.navigate_to_room(room_id)
    assert r_nav["success"] is True
    assert fsm.ctx.state == "NAVIGATING"

    fsm.pause_tour()
    assert fsm.ctx.can_resume_nav is True
    assert fsm.ctx.suspended_nav_label

    r_res = fsm.resume_tour()
    assert r_res["success"] is True
    assert fsm.ctx.state == "NAVIGATING"
    assert fsm.ctx.can_resume_nav is False

    # Voice/tool stop_motion mid-pose navigation -> saves suspended pose -> resume restarts NAVIGATING
    r_pose = fsm.navigate_to_pose(2.0, 1.5, 0.5, label="演示点位")
    assert r_pose["success"] is True
    fsm.stop_motion("llm_tool_stop")
    assert fsm.ctx.can_resume_nav is True
    assert fsm.ctx.suspended_nav_label == "演示点位"

    r_res_pose = fsm.resume_tour()
    assert r_res_pose["success"] is True
    assert fsm.ctx.state == "NAVIGATING"

    # Interrupt mid-nav -> saves suspended nav -> resume works
    fsm.process_interrupt(InterruptCandidate(source="web_console", transcript="等一下"))
    assert fsm.ctx.can_resume_nav is True
    assert fsm.resume_tour()["state"] == "NAVIGATING"

    # Mid-nav FAILED on HAL -> tick preserves _suspended_nav -> resume recovers
    fsm.hal.step_navigation = lambda dt_s=0.2: NavStatus(state="FAILED", reason="blocked_temp")  # type: ignore[method-assign]
    fsm.tick()
    assert fsm.ctx.state == "IDLE"
    assert fsm.ctx.can_resume_nav is True
    # Restore MockX2HAL.step_navigation and resume
    from agibot_x2_hal.mock_hal import MockX2HAL

    fsm.hal.step_navigation = MockX2HAL.step_navigation.__get__(fsm.hal, MockX2HAL)  # type: ignore[method-assign]
    assert fsm.resume_tour()["state"] == "NAVIGATING"


def test_fsm_waypoint_resume_and_approach_object_astar_and_standby_replan() -> None:
    if not _has_module("tour_guide_fsm.behavior_tree"):
        pytest.skip("tour_guide_fsm.behavior_tree not available")

    fsm, path_calls = _build_fsm_with_mock()

    # Waypoints: pause midway -> resume starts remaining waypoints
    wps = [
        {"x": 1.0, "y": 0.0, "yaw": 0.0, "label": "WP1"},
        {"x": 2.0, "y": 1.0, "yaw": 0.5, "label": "WP2"},
    ]
    fsm.start_waypoint_mission(wps)
    assert len(fsm.ctx.waypoint_queue) >= 1
    fsm.pause_tour()
    assert fsm.ctx.can_resume_nav is True
    r_wp = fsm.resume_tour()
    assert r_wp["success"] is True
    assert fsm.ctx.state == "NAVIGATING"

    # approach_object with range >= 0.65m uses pose_path_fn + navigate_to_pose (detour_capable=True)
    res_app = fsm.approach_object(
        "机械臂",
        stop_distance_m=0.8,
        locate_result={
            "found": True,
            "canonical_label": "机械臂",
            "distance_m": 2.2,
            "bearing_deg": 10.0,
            "depth_valid": True,
            "camera_source": "rgbd_head_front",
            "range_source": "rgbd_depth",
        },
    )
    assert res_app["success"] is True
    assert res_app.get("detour_capable") is True
    assert "机械臂" in path_calls

    # return_to_standby wires replan_fn into hal.navigate_to_pose
    captured_replan: List[Any] = []
    orig_nav_pose = fsm.hal.navigate_to_pose

    def _spy_nav_pose(target: Any, max_speed_mps: float = 0.5, **kwargs: Any) -> bool:
        captured_replan.append(kwargs.get("replan_fn"))
        return orig_nav_pose(target, max_speed_mps=max_speed_mps)

    replan_stub = lambda cur, tgt: []
    fsm.replan_fn = replan_stub  # type: ignore[assignment]
    fsm.hal.navigate_to_pose = _spy_nav_pose  # type: ignore[method-assign]
    fsm.return_to_standby()
    assert captured_replan == [replan_stub]


# ---------------------------------------------------------------------------
# 5. ASR quiet-audio AGC, domain normalization, and hotwords
# ---------------------------------------------------------------------------


def test_asr_quiet_audio_agc_domain_normalization_and_hotwords() -> None:
    if not _has_module("brain_server.speech_service"):
        pytest.skip("brain_server.speech_service not available")

    from brain_server.asr_hotwords import CONTROL_HOTWORDS
    from brain_server.speech_service import _normalize_asr_domain_text, preprocess_asr_audio

    sr = 16000
    t = np.linspace(0, 1.0, sr, endpoint=False)
    # Ultra-quiet speech (~ -50.7 dBFS, < -44 dBFS) -> must NOT passthrough even with passthrough_if_speech=True
    quiet_wave = 140.0 * np.sin(2 * np.pi * 440.0 * t)
    quiet_wav = _make_wav_bytes(quiet_wave, sr)
    _, q_stats = preprocess_asr_audio(quiet_wav, passthrough_if_speech=True)
    assert q_stats["orig_rms_dbfs"] < -44.0
    assert not bool(q_stats.get("passthrough", False))
    assert q_stats["out_rms_dbfs"] > q_stats["orig_rms_dbfs"] + 10.0

    # Normal loudness speech (~ -25 dBFS, >= -44 dBFS) -> still passes through untouched
    norm_wave = 2600.0 * np.sin(2 * np.pi * 440.0 * t)
    norm_wav = _make_wav_bytes(norm_wave, sr)
    _, n_stats = preprocess_asr_audio(norm_wav, passthrough_if_speech=True)
    assert n_stats["orig_rms_dbfs"] >= -44.0
    assert n_stats.get("passthrough") is True

    # Domain homophone cleanup
    assert _normalize_asr_domain_text("带我看一下机械笔和机器哥") == "带我看一下机械臂和机器狗"
    assert _normalize_asr_domain_text("前面那台宇树鸡一能共行中的一颗心吗") == "前面那台宇树G1能比个心吗"

    # Expanded universal control/gesture/nav hotwords (scene exhibits stay scoped to active scene.yaml)
    for hw in ("比心", "点赞", "恢复导航", "继续导航", "绕开"):
        assert hw in CONTROL_HOTWORDS


# ---------------------------------------------------------------------------
# 6. Prompt multi-turn history, pronoun guard, humanized replies & YAML check
# ---------------------------------------------------------------------------


def test_prompt_multiturn_pronoun_guard_and_yaml_preserved() -> None:
    cfg = yaml.safe_load((ROOT / "config/system_prompt_config.yaml").read_text(encoding="utf-8"))
    assert "{scene_scope}" in cfg["persona"]
    assert "智元灵犀 X2 Ultra" in cfg["persona"]
    assert "{audience_level}" in cfg["tour_rules"]

    if not _has_module("brain_server.adapters.prompt_builder"):
        pytest.skip("brain_server.adapters.prompt_builder not available")

    from brain_server.adapters.local_omni import LocalOmniAdapter
    from brain_server.adapters.prompt_builder import _clean_object_nav_candidate, build_llm_messages
    from brain_server.schemas import BrainRequest, ToolCall

    assert _clean_object_nav_candidate("看他") == ""
    assert _clean_object_nav_candidate("它") == ""
    assert _clean_object_nav_candidate("机械臂") == "机械臂"

    req = BrainRequest(
        query_text="再讲详细点",
        conversation_history=[
            {"role": "user", "content": "介绍一下1801"},
            {"role": "assistant", "content": "1801是具身智能工作站。"},
        ],
    )
    msgs = build_llm_messages(request=req, frames=[], rag_hits=[], scene_ctx="")
    assert len(msgs) >= 4
    assert msgs[-3] == {"role": "user", "content": "介绍一下1801"}
    assert msgs[-2] == {"role": "assistant", "content": "1801是具身智能工作站。"}
    assert msgs[-1]["role"] == "user"

    # Clean integer formatting in _fallback_tool_reply
    dummy_adapter = LocalOmniAdapter.__new__(LocalOmniAdapter)
    dummy_adapter.rag_engine = types.SimpleNamespace(scene_graph=None)
    reply = dummy_adapter._fallback_tool_reply(
        ToolCall(name="turn_body", arguments={"angle_deg": 180.0}),
        req,
        locate_res=None,
        weather_res=None,
        web_res=None,
    )
    assert "180 度" in reply
    assert "180.0" not in reply
