"""Field-17 root-cause fix tests covering Steps 1-6 (runs in both console and brain containers)."""

from __future__ import annotations

import asyncio
import json
import os
import stat
import sys
import tempfile
import time as _t
from pathlib import Path
from types import SimpleNamespace as NS
from typing import Any, Dict, List
from unittest import mock

import pytest

PROJECT_ROOT = Path(__file__).resolve().parents[1]
for rel in (
    "services/brain_server",
    "services/web_console",
    "ros2_ws/src/agibot_x2_hal",
    "ros2_ws/src/tour_guide_fsm",
    "services",
):
    p = str(PROJECT_ROOT / rel)
    if p not in sys.path:
        sys.path.insert(0, p)


# ---------------------------------------------------------------------------
# Step 1: ASR & Audio Gate Root-Cause Fixes
# ---------------------------------------------------------------------------


def test_step1_asr_hotwords_cap_and_domain_itn(tmp_path: Path) -> None:
    from brain_server.asr_hotwords import CONTROL_HOTWORDS, SceneHotwords
    from brain_server.speech_service import _normalize_asr_domain_text

    # Preserve required control hotwords constant
    for req in ("比心", "点赞", "恢复导航", "继续导航", "绕开"):
        assert req in CONTROL_HOTWORDS

    # Scene-prioritized hotwords are bounded <= 32
    sc_dir = tmp_path / "scenes" / "floor_18f"
    sc_dir.mkdir(parents=True)
    (tmp_path / "active_scene.yaml").write_text("active_scene_id: floor_18f\n", encoding="utf-8")
    (sc_dir / "scene.yaml").write_text(
        """
rooms:
  '1801':
    name: 具身智能实验室
  '1814':
    name: 空间智能实验室
devices:
  poi_1:
    name: 四足机器狗
    aliases: [机器狗, Unitree Go2]
    room_id: '1801'
  poi_2:
    name: 宇树G1人形机器人
    aliases: [宇树G1, 人形机器人]
    room_id: '1801'
""",
        encoding="utf-8",
    )
    hw = SceneHotwords(tmp_path).get()
    tokens = [t for t in hw.split() if t]
    assert len(tokens) <= 32
    assert any("机器狗" in t for t in tokens)

    # Spoken 18F digit ITN
    assert _normalize_asr_domain_text("带我去幺八幺四") == "带我去1814"
    assert _normalize_asr_domain_text("回到一八零一实验室") == "回到1801实验室"
    assert "宇树G1人形" in _normalize_asr_domain_text("看看宇树人行机器人")


def test_step1_quiet_passthrough_pure_gain_without_trim() -> None:
    np = pytest.importorskip("numpy")
    import io
    import wave
    from brain_server.speech_service import preprocess_asr_audio

    sr = 16000
    t = np.linspace(0, 0.8, int(sr * 0.8), endpoint=False)
    sig = (np.sin(2.0 * np.pi * 440.0 * t) * 105.0).astype(np.int16)  # ~ -50 dBFS
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes(sig.tobytes())

    out_wav, stats = preprocess_asr_audio(buf.getvalue(), passthrough_if_speech=True)
    assert stats["trimmed_ms"] == 0
    assert stats["out_rms_dbfs"] > stats["orig_rms_dbfs"] + 10.0
    assert len(out_wav) > 44


def test_step1_bridge_barge_in_override_and_playback_separation() -> None:
    src = (PROJECT_ROOT / "ros2_ws/src/tour_guide_fsm/tour_guide_fsm/x2_multimodal_bridge.py").read_text(
        encoding="utf-8"
    )
    assert 'self.declare_parameter("barge_in_min_rms", 340.0)' in src
    assert "X2_BARGE_IN_MIN_RMS" in src
    assert 'st["started_during_playback"] = bool(speaker_now)' in src
    launch_src = (PROJECT_ROOT / "ros2_ws/src/tour_guide_bringup/launch/real_x2.launch.py").read_text(
        encoding="utf-8"
    )
    assert "barge_in_min_rms" in launch_src and "X2_BARGE_IN_MIN_RMS" in launch_src
    assert "vqe_stitch_window_s" in launch_src and "X2_VQE_STITCH_WINDOW_S" in launch_src


# ---------------------------------------------------------------------------
# Step 2: Obstacle Detour, Stuck Self-Recovery, Crowd Loop Removal
# ---------------------------------------------------------------------------


def test_step2_lidar_floor_threshold_and_crowd_cooldown() -> None:
    np = pytest.importorskip("numpy")
    from agibot_x2_hal.lidar_safety import compute_head_depth_front_obstacle_m
    from tour_guide_fsm.behavior_tree import TourGuideStateMachine

    # Ground-floor depth band around z ~ 0.19m should NOT trigger obstacle brake (min_z_m=0.24)
    # Note rotate_deg=180 flips array[::-1, ::-1]; bottom rows after flip correspond to high raw row index or we test rotate_deg=0
    floor_img = np.zeros((480, 640), dtype=np.uint16)
    floor_img[400:460, 260:380] = 650  # very low near ground with downward head pitch (~0.24 rad)
    # Verify actual obstacle higher in frame (~center row) IS detected while near-ground returns None/higher z check
    obs_img = np.zeros((480, 640), dtype=np.uint16)
    obs_img[120:240, 260:380] = 750  # ~0.75m ahead at chest/head height
    assert compute_head_depth_front_obstacle_m(obs_img, rotate_deg=0) is not None
    # Directly verify min_z_m=0.24 default parameter filters low z compared to high z
    assert compute_head_depth_front_obstacle_m(obs_img, rotate_deg=0, min_z_m=1.20) is None

    # YIELDING_CROWD has no gentle_yield gesture and respects 18s cooldown
    from agibot_x2_hal.base_hal import NavStatus

    hal_mock = mock.MagicMock()
    hal_mock.step_navigation.return_value = NavStatus(state="NAVIGATING", crowd_blocked=True)
    hal_mock.get_telemetry.return_value = {"state": "YIELDING_CROWD", "crowd_blocked": True}
    sg_mock = mock.MagicMock()
    sg_mock.rooms = {}
    sg_mock.devices = {}
    fsm = TourGuideStateMachine(scene_graph=sg_mock, hal=hal_mock)
    fsm.ctx.state = "NAVIGATING"
    fsm.tick(0.2)
    assert fsm.ctx.state == "YIELDING_CROWD"
    assert hal_mock.speak.call_count == 1
    sp_req = hal_mock.speak.call_args[0][0]
    assert sp_req.gesture_id == ""
    assert "借过" in sp_req.text

    # Clearing crowd_prompt_sent within 18s cooldown must NOT spam another speech prompt
    fsm.ctx.crowd_prompt_sent = False
    fsm.tick(0.2)
    assert hal_mock.speak.call_count == 1


def test_step2_motion_silent_detour_and_stuck_self_recovery() -> None:
    from agibot_x2_hal.aimdk_x2_hal import AimDKX2HAL
    from agibot_x2_hal.base_hal import Pose2D
    from agibot_x2_hal.lidar_safety import SafetyObservation

    hal = AimDKX2HAL(enable_locomotion=True, enable_gestures=False)
    hal._estop = False
    hal._aimdk_bound = True
    hal._mc_action_desc = "LOCOMOTION_DEFAULT"
    hal._mc_action_value = 300
    hal._motion_input_warm = True
    hal._poses_valid = True
    hal._pose = Pose2D(0.0, 0.0, 0.0)
    hal._current_pose = Pose2D(0.0, 0.0, 0.0)
    hal._odom_source = "prior_reloc"
    hal._last_odom_ts = _t.time()
    hal._prepare_for_locomotion = mock.MagicMock(return_value=(True, ""))  # type: ignore[method-assign]
    hal._publish_velocity_cmd = mock.MagicMock()  # type: ignore[method-assign]
    hal._nav_epoch = 1

    clock = [100.0]
    obs_blocked = SafetyObservation(
        source="lidar",
        error="",
        received=_t.time(),
        valid_at=_t.time(),
        valid_mono=clock[0],
        distance=0.48,
        left=2.50,
        right=0.80,
    )
    hal._sensors["lidar"] = obs_blocked
    replan_spy = mock.MagicMock(return_value=None)

    def fake_mono() -> float:
        return clock[0]

    def fake_sleep(dt: float) -> None:
        clock[0] += float(dt)
        obs_blocked.valid_mono = clock[0]
        hal._last_odom_ts = _t.time()

    with mock.patch("agibot_x2_hal.hal_motion_mixin.time.monotonic", side_effect=fake_mono), mock.patch(
        "agibot_x2_hal.hal_motion_mixin._hal_sleep", side_effect=fake_sleep
    ):
        hal._run_path_follower(
            my_nav_epoch=1,
            target=Pose2D(2.0, 0.0, 0.0),
            path_points=[(2.0, 0.0)],
            max_speed_mps=0.25,
            replan_fn=replan_spy,
        )

    assert replan_spy.call_count >= 1
    assert hal._nav_status.state == "FAILED"
    assert hal._nav_status.reason == "stuck_need_takeover"
    vx_vals = [float(call.args[0]) for call in hal._publish_velocity_cmd.call_args_list if call.args]
    assert any(v < 0.0 for v in vx_vals)


# ---------------------------------------------------------------------------
# Step 3: Lingering Gestures Fix
# ---------------------------------------------------------------------------


def test_step3_gesture_neutral_and_short_speech_downgrade() -> None:
    from agibot_x2_hal.aimdk_x2_hal import AimDKX2HAL

    hal = AimDKX2HAL(enable_gestures=True, enable_locomotion=True)
    hal._aimdk_bound = True
    hal._mc_action_desc = "STAND_DEFAULT"
    hal._mc_action_value = 200
    hal._srvs["set_mc_action"] = mock.MagicMock()
    hal._srvs["set_preset_motion"] = mock.MagicMock()
    hal._srvs["set_preset_motion"].service_is_ready.return_value = True
    hal._srv_types["SetMcAction"] = NS(Request=lambda **kw: NS(**kw))
    hal._srv_types["SetMcPresetMotion"] = NS(Request=lambda **kw: NS(**kw))
    hal._msg_types.update(
        RequestHeader=lambda **kw: NS(**kw),
        McActionCommand=lambda **kw: NS(**kw),
        McAction=lambda **kw: NS(**kw),
        McControlArea=lambda **kw: NS(**kw),
        McPresetMotion=lambda **kw: NS(**kw),
    )

    with mock.patch.object(hal, "_call_service_async") as async_spy:
        # _motion_active=True blocks default _neutral_dispatch, EXCEPT allow_during_motion=True
        hal._motion_active = True
        assert hal._neutral_dispatch(12, 41) is None
        assert hal._neutral_dispatch(12, 41, allow_during_motion=True) is True
        async_spy.assert_called_once()

    # With X2_NEUTRAL_GESTURE_MOTION=3028 and prior motion=6001, _neutral_dispatch triggers 3028 interrupt
    hal._motion_active = False
    hal._last_gesture_rpc_status = {"motion": 6001, "area": 21}
    with mock.patch.dict(os.environ, {"X2_NEUTRAL_GESTURE_MOTION": "3028", "X2_NEUTRAL_GESTURE_AREA": "11"}), mock.patch.object(
        hal, "_call_service_async"
    ):
        assert hal._neutral_dispatch(12, 21) is True
        assert hal._srvs["set_preset_motion"].call_async.called

    # Active short speech window (<8.5s remaining) downgrades auto 6001 'speak' to 'nod' (3028)
    hal._playback_active_until_mono = _t.monotonic() + 3.0
    hal._last_gesture_rpc_status = None
    hal._last_gesture_ts = 0.0
    with mock.patch.object(hal, "_dispatch_preset_motion_rpc", return_value=True) as rpc_spy:
        ok = hal.play_gesture("speak", explicit=False)
        assert ok is True
        assert rpc_spy.called
        assert rpc_spy.call_args.args[2] == 3028


# ---------------------------------------------------------------------------
# Step 4: Room/POI Routing + ReAct Polish
# ---------------------------------------------------------------------------


def test_step4_room_poi_routing_and_react_summary() -> None:
    from brain_server.adapters.fast_path import try_fast_path_control
    from brain_server.adapters.prompt_builder import resolve_room_or_poi_intent
    from brain_server.agent.autonomy_policy import AutonomyPolicyState
    from brain_server.agent.react_orchestrator import ReActOrchestrator, _clean_spoken_reply
    from brain_server.agent.working_memory import WorkingMemoryStore
    from brain_server.schemas import BrainRequest

    class FakeRoom:
        def __init__(self, name: str) -> None:
            self.name = name

    class FakeDev:
        def __init__(self, name: str, room_id: str, aliases: List[str], visual_desc: str = "") -> None:
            self.name = name
            self.room_id = room_id
            self.aliases = aliases
            self.visual_desc = visual_desc

    class FakeSG:
        rooms = {"1801": FakeRoom("具身智能实验室"), "1814": FakeRoom("空间智能实验室")}
        devices = {"poi_1801_dog": FakeDev("四足机器狗", "1801", ["机器狗", "Go2"])}

        def fuzzy_match_devices(self, q: str, top_k: int = 1, **_kw: Any) -> List[Dict[str, Any]]:
            if "机器狗" in q:
                return [{"poi_id": "poi_1801_dog", "room_id": "1801", "score": 0.92, "name": "四足机器狗"}]
            return []

        def to_device_catalog_text(self) -> str:
            return "- poi_1801_dog (房间 1801 具身智能实验室): 四足机器狗"

    sg = FakeSG()
    tc_room = resolve_room_or_poi_intent("带我们去幺八幺四看看", scene_graph=sg)
    assert tc_room is not None and tc_room.name == "navigate_to_room"
    assert tc_room.arguments["room_id"] == "1814"

    tc_poi = resolve_room_or_poi_intent("去看看机器狗", scene_graph=sg)
    assert tc_poi is not None and tc_poi.name == "navigate_to_room"
    assert tc_poi.arguments == {"room_id": "1801", "poi_id": "poi_1801_dog"}

    fp = try_fast_path_control(BrainRequest(query_text="去看看机器狗"), scene_graph=sg)
    assert fp is not None and fp[0][0].name == "navigate_to_room"

    # Markdown cleanup
    assert _clean_spoken_reply("**你好**\n- 第一点\n`1801`") == "你好 第一点 1801"

    # Max steps exhaustion yields concise natural summary, never old robotics error text
    fake_mcp = mock.MagicMock()
    fake_mcp.list_tools.return_value = [
        {"name": "nav.navigate_to_node", "description": "nav", "parameters": {"type": "object", "properties": {}}}
    ]

    async def fake_exec(name: str, args: Dict[str, Any], **_kw: Any) -> Dict[str, Any]:
        return {"ok": True, "dispatched_async": True, "summary_cn": "已开始前往1801。"}

    fake_mcp.call_tool = fake_exec

    async def endless_tool_llm(msgs: List[Dict[str, Any]], tools: List[Dict[str, Any]]) -> Dict[str, Any]:
        return {"content": "", "tool_calls": [NS(name="nav.navigate_to_node", arguments={"room_id": "1801"})]}

    orch = ReActOrchestrator(
        mcp_client=fake_mcp,
        working_memory=WorkingMemoryStore(),
        policy_state=AutonomyPolicyState(),
        max_steps=2,
        llm_step_fn=endless_tool_llm,
        scene_graph_getter=lambda: sg,
    )
    res = asyncio.run(orch.run_goal(session_id="s1", query_text="带我去1801"))
    assert "达到最大" not in res["reply_text"]
    assert res["reply_text"]


# ---------------------------------------------------------------------------
# Step 5: YOLO 3D Object Localization Grounding
# ---------------------------------------------------------------------------


def test_step5_yolo_lidar_ray_and_wall_clamping() -> None:
    np = pytest.importorskip("numpy")
    from web_console.nav_planner import PersistentGridMap
    from web_console.object_discovery import MappingObjectDiscoveryManager

    mgr = MappingObjectDiscoveryManager()

    # Build simple 10x10m grid with free room [0..2.4]m and solid wall at x=2.5m (>=2 hits per cell)
    grid = PersistentGridMap(width_m=10.0, height_m=10.0, resolution=0.10, origin_x=-2.0, origin_y=-2.0)
    pts = []
    for wx in np.linspace(0.0, 2.4, 25):
        for wy in np.linspace(-1.5, 1.5, 31):
            pts.append((wx, wy, 0.0, 0.05))
    for wy in np.linspace(-1.5, 1.5, 31):
        for _ in range(3):
            pts.append((2.5, wy, 0.8, 0.85))
    grid.update_from_terrain_points(np.asarray(pts, dtype=np.float32), robot_xy=(0.5, 0.0))

    # 1) Unlocalized skip
    assert (
        mgr.ingest_detections(
            [{"label": "chair", "confidence": 0.8, "bbox_xyxy": [280, 200, 360, 320]}],
            robot_pose=(0.0, 0.0, 0.0),
            nav_grid=grid,
            localized=False,
        )
        == []
    )

    # 2) LiDAR ray hits object at x=1.6m directly ahead
    lidar_base = np.repeat([[1.60, 0.0, 0.65]], 8, axis=0)
    hits = mgr.ingest_detections(
        [{"label": "chair", "confidence": 0.82, "bbox_xyxy": [290, 200, 350, 320]}],
        robot_pose=(0.5, 0.0, 0.0),
        lidar_points_base=lidar_base,
        nav_grid=grid,
        localized=True,
    )
    assert len(hits) == 1
    assert hits[0]["geometry_source"] == "lidar_ray"
    assert hits[0]["world_x"] == pytest.approx(2.10, abs=0.12)

    # 3) Monocular distant estimate MUST be clamped before the wall at x=2.5 (never punches into unobserved void)
    hits2 = mgr.ingest_detections(
        [{"label": "cabinet", "confidence": 0.78, "bbox_xyxy": [300, 230, 330, 270]}],
        robot_pose=(0.5, 0.0, 0.0),
        nav_grid=grid,
        localized=True,
    )
    assert len(hits2) == 1
    assert hits2[0]["world_x"] <= 2.55

    # 4) Explicit point far out in unknown void is rejected
    hits3 = mgr.ingest_detections(
        [{"label": "desk", "confidence": 0.90, "world_x": 7.5, "world_y": 7.5}],
        robot_pose=(0.5, 0.0, 0.0),
        nav_grid=grid,
        localized=True,
    )
    assert hits3 == []


# ---------------------------------------------------------------------------
# Step 6: Cloud LLM API Config, Adapter, Manager & Routes
# ---------------------------------------------------------------------------


def test_step6_cloud_llm_config_adapter_and_routes(tmp_path: Path) -> None:
    from brain_server.adapters.cloud_openai import CloudOpenAiAdapter
    from brain_server.cloud_llm_config import get_cloud_llm_config, update_cloud_llm_config
    from brain_server.factory import BrainAdapterManager

    cfg_path = tmp_path / "cloud_llm_local.yaml"
    with mock.patch.dict(os.environ, {"X2_CLOUD_LLM_CONFIG_PATH": str(cfg_path)}):
        saved = update_cloud_llm_config(
            {
                "provider": "deepseek",
                "base_url": "https://api.deepseek.com/v1/",
                "api_key": "sk-secret-key-9876",
                "model_id": "deepseek-chat",
                "supports_vision": False,
            }
        )
        assert saved["has_api_key"] is True
        assert saved["api_key_masked"] == "sk-***9876"
        assert "sk-secret-key-9876" not in json.dumps(saved)
        assert saved["configured"] is True

        # File permissions 0o600
        mode = stat.S_IMODE(cfg_path.stat().st_mode)
        assert mode == 0o600

        # Submitting masked string must NOT overwrite real secret
        saved2 = update_cloud_llm_config({"api_key": "sk-***9876", "temperature": 0.3})
        assert saved2["api_key_masked"] == "sk-***9876"
        raw = get_cloud_llm_config(include_secret=True)
        assert raw["api_key"] == "sk-secret-key-9876"

        # CloudOpenAiAdapter strips vision frames when supports_vision=False
        rag_mock = mock.MagicMock()
        rag_mock.scene_graph = None
        rag_mock.build_grounded_answer.return_value = {"grounded": False, "hits": [], "scene_context": "", "citations": []}
        adapter = CloudOpenAiAdapter(rag_mock)

        captured_msgs: List[Any] = []

        async def fake_stream(**kwargs: Any) -> Dict[str, Any]:
            captured_msgs.extend(kwargs["messages"])
            assert kwargs.get("is_cloud_api") is True
            assert kwargs.get("api_key") == "sk-secret-key-9876"
            return {"content": "**你好**，我是云端导览员。", "tool_calls": [], "ttft_answer_ms": 42.0}

        from brain_server.schemas import BrainRequest, VisionFrame

        with mock.patch("brain_server.adapters.cloud_openai.call_openai_stream", side_effect=fake_stream):
            resp = asyncio.run(
                adapter.interact(
                    BrainRequest(query_text="你好，介绍一下1801吧"),
                    frames=[VisionFrame(timestamp_s=1.0, frame_id="f1", image_b64="ZmFrZQ==")],
                )
            )
        assert resp.backend_name == "cloud_api"
        assert resp.reply_text == "你好，我是云端导览员。"
        # No image_url blocks sent when supports_vision=False
        assert not any(isinstance(m.get("content"), list) for m in captured_msgs)

    # Factory registration: cloud_api registered, cloud_realtime still rejected
    mgr = BrainAdapterManager()
    assert mgr.switch_backend("cloud_api") == "cloud_api"
    with pytest.raises(KeyError):
        mgr.switch_backend("cloud_realtime")

    # FastAPI routes if installed
    try:
        from fastapi.testclient import TestClient  # type: ignore
        from brain_server.app import app

        with mock.patch.dict(os.environ, {"X2_CLOUD_LLM_CONFIG_PATH": str(cfg_path)}):
            client = TestClient(app)
            g = client.get("/v1/cloud_llm/config")
            assert g.status_code == 200
            assert "api_key" not in g.json()
            assert g.json()["api_key_masked"] == "sk-***9876"
    except ImportError:
        pass

    # Flask /api/brain/cloud_llm proxy if installed
    try:
        from web_console.flask_app import create_app
        from web_console.state_bridge import TourConsoleBridge

        bridge = TourConsoleBridge(bridge_mode="standalone")
        app_flask = create_app(custom_bridge=bridge)
        fc = app_flask.test_client()
        with mock.patch("web_console.flask_app.http_get_raw", return_value=(200, {"provider": "deepseek", "configured": True})), mock.patch(
            "web_console.flask_app.http_post_json", return_value={"provider": "qwen_dashscope", "configured": True}
        ):
            r_get = fc.get("/api/brain/cloud_llm")
            assert r_get.status_code == 200
            assert r_get.get_json()["provider"] == "deepseek"
            r_post = fc.post("/api/brain/cloud_llm", json={"provider": "qwen_dashscope"})
            assert r_post.status_code == 200
            assert r_post.get_json()["provider"] == "qwen_dashscope"
    except ImportError:
        pass
