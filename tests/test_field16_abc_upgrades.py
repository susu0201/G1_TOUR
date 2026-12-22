"""Regressions for Modules A, B, and C:
- Module A: short-reply gesture guard, full standby/welcome recognition, on-demand frames & fast-path control
- Module B: robot-relative spatial bearing context, colloquial fuzzy device matching & RAG augmentation
- Module C: POI reference photo storage, MobileCLIP2 visual index matching, Flask routes, scene sync & preserve-poi
"""

from __future__ import annotations

import asyncio
import base64
import io
import json
import shutil
import tempfile
import time
from pathlib import Path
from typing import Any, Dict, List
from unittest.mock import patch

import pytest


ROOT = Path(__file__).resolve().parent.parent


def _has_module(name: str) -> bool:
    try:
        __import__(name)
        return True
    except ImportError:
        return False


def _make_jpeg_bytes(color: tuple[int, int, int] = (20, 120, 220), size: tuple[int, int] = (64, 48)) -> bytes:
    from PIL import Image  # type: ignore

    buf = io.BytesIO()
    im = Image.new("RGB", size, color)
    im.save(buf, format="JPEG", quality=90)
    return buf.getvalue()


# ---------------------------------------------------------------------------
# Module A: Short-reply speaking gesture guard + standby/welcome + fast latency
# ---------------------------------------------------------------------------


def test_module_a_short_reply_uses_short_gesture_only() -> None:
    if not _has_module("agibot_x2_hal.aimdk_x2_hal"):
        pytest.skip("agibot_x2_hal not available")

    from agibot_x2_hal.aimdk_x2_hal import AimDKX2HAL

    hal = AimDKX2HAL(enable_locomotion=True, enable_gestures=True)
    called_gids: List[str] = []
    hal.play_gesture = lambda gid, **kw: (called_gids.append(str(gid)), True)[1]  # type: ignore[method-assign]

    hal._playback_epoch = 3
    # Too short (< 3.2s remaining): no gesture
    hal._playback_active_until_mono = time.monotonic() + 2.0
    assert hal._maybe_trigger_speaking_gesture(3) is False
    assert called_gids == []

    # Medium-short (3.2s <= rem < 6.5s): ONLY short non-6001 gesture (nod / gentle_yield), never speak(6001)
    hal._playback_active_until_mono = time.monotonic() + 4.5
    hal._last_gesture_ts = -1e9
    assert hal._maybe_trigger_speaking_gesture(3) is True
    assert called_gids[-1] in ("nod", "gentle_yield")

    # Long (>= 6.5s): full SPEAKING_ACCOMPANIMENT_GESTURES permitted
    hal._speaking_gesture_idx = 0
    hal._playback_active_until_mono = time.monotonic() + 10.0
    hal._last_gesture_ts = -1e9
    assert hal._maybe_trigger_speaking_gesture(3) is True
    assert called_gids[-1] == "speak"


def test_module_a_standby_welcome_intent_asr_and_mcp() -> None:
    if _has_module("brain_server.adapters.prompt_builder"):
        from brain_server.adapters.prompt_builder import (
            _extract_explicit_compound_actions,
            is_return_to_standby_intent,
        )

        for ok_phrase in ("回到待机位", "返回待机位", "去待机位", "带我去大厅待机位", "结束参观", "走回待机点"):
            assert is_return_to_standby_intent(ok_phrase) is True, ok_phrase
        for no_phrase in ("待机位在哪里", "别回待机位", "不要回待机", "待机点多远"):
            assert is_return_to_standby_intent(no_phrase) is False, no_phrase

        tcs = _extract_explicit_compound_actions("请带我们回到待机位", [])
        assert any(tc.name == "return_to_standby" for tc in tcs)

    if _has_module("brain_server.speech_service"):
        from brain_server.asr_hotwords import CONTROL_HOTWORDS
        from brain_server.speech_service import _normalize_asr_domain_text

        assert _normalize_asr_domain_text("带我去带机位") == "带我去待机位"
        assert _normalize_asr_domain_text("去大机位看看") == "去待机位看看"
        assert _normalize_asr_domain_text("先回银宾位") == "先回迎宾位"
        for hw in ("待机位", "大厅待机位", "迎宾位", "回待机位", "返回待机位"):
            assert hw in CONTROL_HOTWORDS

    if _has_module("robot_mcp.adapters.x2_adapter") and _has_module("tour_guide_fsm.scene_graph"):
        from robot_mcp.adapters.x2_adapter import AgiBotX2Adapter
        from tour_guide_fsm.scene_graph import FloorSceneGraph

        sg = FloorSceneGraph.from_yaml(ROOT / "tests/fixtures/sample_scene_graph.yaml")
        cmds: List[tuple[str, Dict[str, Any]]] = []

        class _BridgeStub:
            scene_graph = sg

            def execute_command(self, command: str = "", **kw: Any) -> Dict[str, Any]:
                cmds.append((command, kw))
                return {"result": {"success": True, "message": f"executed:{command}"}}

        adapter = AgiBotX2Adapter(bridge=_BridgeStub())
        qres = adapter.query_scene_graph("待机位")
        assert qres.ok is True
        assert any(h.get("node_id") == "standby_point" for h in qres.data.get("hits", []))

        nres = adapter.navigate_to_node(node_id="standby_point")
        assert nres.ok is True
        assert any(c[0] == "return_standby" for c in cmds)


def test_module_a_on_demand_frames_and_fast_path_control() -> None:
    if not _has_module("brain_server.app"):
        pytest.skip("brain_server.app not available")

    from brain_server import app as brain_app
    from brain_server.adapters.fast_path import try_fast_path_control
    from brain_server.adapters.local_omni import LocalOmniAdapter
    from brain_server.schemas import BrainRequest, VisionFrame

    now_ts = time.time()
    sampler = brain_app.vision_sampler
    orig_ring = list(sampler.ring_buffer)
    orig_latest = dict(sampler.latest_by_camera)
    orig_mv_mode = sampler.multiview_mode
    try:
        sampler.multiview_mode = "all_3"
        sampler.ring_buffer.clear()
        sampler.latest_by_camera.clear()
        for cid in ("rgb_front", "rgbd_head", "rgb_rear"):
            fr = VisionFrame(timestamp_s=now_ts, frame_id=f"f_{cid}", width=640, height=480, is_hd=False, faces_blurred=False, image_b64="ZmFrZQ==", camera_id=cid)
            sampler.ring_buffer.append(fr)
            sampler.latest_by_camera[cid] = fr

        # Non-visual command in auto mode (None) -> 0 frames attached!
        f_ctrl, attach_ctrl = brain_app._resolve_interaction_frames(now_ts, None, "左转90度", "audio")
        assert f_ctrl == [] and attach_ctrl is False

        # Single-view spatial/visual query -> 1 frame
        f_vis1, attach_vis1 = brain_app._resolve_interaction_frames(now_ts, None, "前面这是什么设备", "audio")
        assert len(f_vis1) == 1 and attach_vis1 is True

        # Multi-view query ("左右两边") -> up to 3 frames
        f_vis3, attach_vis3 = brain_app._resolve_interaction_frames(now_ts, None, "左右两边有什么设备", "audio")
        assert len(f_vis3) >= 2 and attach_vis3 is True

        # Explicit attach=True override preserved
        f_exp, attach_exp = brain_app._resolve_interaction_frames(now_ts, True, "左转90度", "audio")
        assert len(f_exp) >= 1 and attach_exp is True
    finally:
        sampler.multiview_mode = orig_mv_mode
        sampler.ring_buffer.clear()
        sampler.ring_buffer.extend(orig_ring)
        sampler.latest_by_camera.clear()
        sampler.latest_by_camera.update(orig_latest)

    # Fast-Path hits vs misses
    for q_fast, expected_tool in (
        ("回到待机位", "return_to_standby"),
        ("暂停导航", "pause_tour"),
        ("恢复导航", "resume_tour"),
        ("停下", "stop_motion"),
        ("左转90度", "turn_body"),
        ("比个心", "play_gesture"),
    ):
        fp = try_fast_path_control(BrainRequest(query_text=q_fast))
        assert fp is not None, q_fast
        assert fp[0][0].name == expected_tool

    for q_slow in ("1801有什么设备", "前面这个设备是什么", "不要左转90度", "介绍一下机械臂"):
        assert try_fast_path_control(BrainRequest(query_text=q_slow)) is None, q_slow

    # LocalOmniAdapter.interact uses Fast-Path cleanly without calling _call_openai_stream
    adapter = LocalOmniAdapter.__new__(LocalOmniAdapter)
    adapter.profiles = {"mock": {"endpoint_url": "http://127.0.0.1:1/v1"}}
    adapter.active_profile = "mock"
    adapter._probe_cache = {}
    adapter.allow_mock = True

    deltas: List[str] = []

    async def _collect_delta(d: str) -> None:
        deltas.append(d)

    async def _fail_stream(*a: Any, **kw: Any) -> Any:
        raise AssertionError("_call_openai_stream must not be invoked on fast-path control command")

    adapter._call_openai_stream = _fail_stream  # type: ignore[method-assign]
    resp = asyncio.run(adapter.interact(BrainRequest(query_text="回到待机位"), frames=[], on_text_delta=_collect_delta))
    assert resp.metadata.get("fast_path") is True
    assert resp.tool_calls[0].name == "return_to_standby"
    assert deltas


# ---------------------------------------------------------------------------
# Module B: Spatial device bearings + fuzzy colloquial matching + RAG/prompt
# ---------------------------------------------------------------------------


def test_module_b_spatial_bearing_fuzzy_matching_and_prompt_injection() -> None:
    if not _has_module("tour_guide_fsm.scene_graph"):
        pytest.skip("tour_guide_fsm.scene_graph not available")

    from agibot_x2_hal.base_hal import Pose2D
    from tour_guide_fsm.scene_graph import DevicePOI, FloorSceneGraph, RoomNode

    sg = FloorSceneGraph(
        floor_name="18F",
        map_frame="map",
        standby_point=Pose2D(5.0, 0.0, 0.0),
        welcome_point=Pose2D(-2.0, 0.0, 0.0),
        rooms={"1801": RoomNode("1801", "实验室", "custom", "", Pose2D(0, 0, 0), Pose2D(0, 0, 0), False, "")},
        devices={
            "poi_car": DevicePOI(
                poi_id="poi_car",
                name="5g远程驾驶小车",
                room_id="1801",
                size_class="medium",
                pose=Pose2D(1.5, 0.0, 0.0),
                standoff_distance_m=1.1,
                movable=False,
                visual_align={},
                script_ids={},
                gesture_cue="present_right_open",
                expression_cue="smile_welcome",
                offline_audio_id="a1",
                footprint_bounds=[2.2, -0.3, 2.8, 0.3],
                visual_desc="白色四轮远程驾驶仿真小车带方向盘座椅",
            ),
            "poi_dog": DevicePOI(
                poi_id="poi_dog",
                name="四足巡检机器狗",
                room_id="1801",
                size_class="medium",
                pose=Pose2D(0.0, 1.5, 1.57),
                standoff_distance_m=1.1,
                movable=False,
                visual_align={},
                script_ids={},
                gesture_cue="present_right_open",
                expression_cue="smile_welcome",
                offline_audio_id="a2",
                footprint_bounds=[-0.4, 1.8, 0.4, 2.4],
                visual_desc="银灰色四条腿机器狗",
            ),
            "poi_arm": DevicePOI(
                poi_id="poi_arm",
                name="机械臂",
                room_id="1801",
                size_class="medium",
                pose=Pose2D(0.0, -1.5, -1.57),
                standoff_distance_m=1.1,
                movable=False,
                visual_align={},
                script_ids={},
                gesture_cue="present_right_open",
                expression_cue="smile_welcome",
                offline_audio_id="a3",
                footprint_bounds=[-0.3, -2.5, 0.3, -1.9],
            ),
        },
    )

    robot_pose = Pose2D(0.0, 0.0, 0.0)
    sp_ctx = sg.compute_spatial_device_context(robot_pose)
    sectors = {item["poi_id"]: item["sector"] for item in sp_ctx["devices"]}
    assert sectors["poi_car"] == "正前方"
    assert sectors["poi_dog"] == "正左侧"
    assert sectors["poi_arm"] == "正右侧"

    sp_txt = sg.format_spatial_context_text(robot_pose)
    assert "正前方" in sp_txt and "大厅待机位" in sp_txt and "迎宾位" in sp_txt

    # Colloquial / directional fuzzy matching
    hits_front_car = sg.fuzzy_match_devices("前面那个小车是干嘛的", robot_pose=robot_pose)
    assert hits_front_car and hits_front_car[0]["poi_id"] == "poi_car"

    hits_left_dog = sg.fuzzy_match_devices("左边四条腿的这个是什么", robot_pose=robot_pose)
    assert hits_left_dog and hits_left_dog[0]["poi_id"] == "poi_dog"

    if _has_module("brain_server.adapters.prompt_builder"):
        from brain_server.adapters.prompt_builder import build_llm_messages
        from brain_server.schemas import BrainRequest

        req = BrainRequest(
            query_text="前面这个小车介绍下",
            robot_telemetry={"pose": {"x": 0.0, "y": 0.0, "yaw": 0.0}},
        )
        msgs = build_llm_messages(
            request=req,
            frames=[],
            rag_hits=[],
            scene_ctx="",
            scene_graph=sg,
            visual_poi_hints=[{"poi_id": "poi_car", "name": "5g远程驾驶小车", "score": 0.87}],
        )
        sys_txt = msgs[0]["content"]
        assert "【机器人当前周边设备实时方位与待机位】" in sys_txt
        assert "【模糊/方位候选设备提示】" in sys_txt
        assert "【设备参考照视觉匹配候选】" in sys_txt
        assert "standby_point" in sys_txt


# ---------------------------------------------------------------------------
# Module C: POI reference photos, CLIP matching, Flask routes, scene sync & deploy guard
# ---------------------------------------------------------------------------


def test_module_c_poi_photo_store_clip_match_and_flask_routes() -> None:
    if not _has_module("web_console.poi_photo_store"):
        pytest.skip("web_console.poi_photo_store not available")

    from web_console import poi_photo_store

    jpg = _make_jpeg_bytes((10, 90, 200))
    with tempfile.TemporaryDirectory() as td:
        scene_dir = Path(td) / "floor_18f"
        scene_dir.mkdir(parents=True)

        # Mock HTTP POST to :8120/v1/encode_crops
        def _fake_post(url: str, payload: Dict[str, Any], timeout_s: float = 3.5) -> Dict[str, Any]:
            assert url.endswith("/v1/encode_crops")
            return {"embeddings": [[1.0, 0.0, 0.0, 0.0]], "encoder": "open_clip_mobileclip2"}

        with patch.object(poi_photo_store, "_http_post_json", side_effect=_fake_post):
            res = poi_photo_store.save_poi_photo(
                scene_dir,
                "poi_1801_arm",
                jpg,
                poi_name="机械臂",
                vision_url="http://127.0.0.1:8120",
                auto_describe=False,
            )
            assert res["embedding_ok"] is True
            assert (scene_dir / "poi_photos" / res["filename"]).is_file()
            idx = poi_photo_store.load_visual_index(scene_dir)
            assert idx["pois"]["poi_1801_arm"]["embedding"][0] == pytest.approx(1.0, abs=1e-5)

            frame_b64 = base64.b64encode(jpg).decode("ascii")
            hits = poi_photo_store.match_frame_against_poi_index(
                scene_dir,
                frame_b64,
                direction_hint="left",
                vision_url="http://127.0.0.1:8120",
            )
            assert hits and hits[0]["poi_id"] == "poi_1801_arm" and hits[0]["score"] > 0.9

        # Path traversal rejected
        with pytest.raises(ValueError):
            poi_photo_store.poi_photo_path(scene_dir, "../bad", "a.jpg")
        with pytest.raises(ValueError):
            poi_photo_store.poi_photo_path(scene_dir, "poi_ok", "../evil.jpg")

        assert poi_photo_store.delete_poi_photo(scene_dir, "poi_1801_arm", res["filename"]) is True
        assert poi_photo_store.load_visual_index(scene_dir)["pois"] == {}

    # Flask end-to-end upload, capture_live, GET & DELETE on temp scene
    if _has_module("web_console.flask_app"):
        from web_console import flask_app as flask_mod
        from web_console.state_bridge import TourConsoleBridge

        with tempfile.TemporaryDirectory() as td:
            tmp_yaml = Path(td) / "floor_scene_graph.yaml"
            shutil.copy2(ROOT / "tests/fixtures/sample_scene_graph.yaml", tmp_yaml)
            vision_calls: List[Dict[str, Any]] = []

            def _fake_vision_post(url: str, payload: Any = None, timeout_s: float = 5.0) -> Dict[str, Any]:
                vision_calls.append({"url": url, "payload": payload, "timeout_s": timeout_s})
                return {"ok": True, "ring_buffer_len": 1}

            test_bridge = TourConsoleBridge(
                scene_graph_path=tmp_yaml,
                http_post_json=_fake_vision_post,
            )
            first_poi = next(iter(test_bridge.scene_graph.devices.keys()))

            orig_bridge = flask_mod.bridge
            flask_mod.bridge = test_bridge
            try:
                client = flask_mod.flask_app.test_client()
                up = client.post(
                    f"/api/scene/pois/{first_poi}/photos",
                    data={"file": (io.BytesIO(jpg), "sample.jpg"), "auto_describe": "false"},
                    content_type="multipart/form-data",
                )
                assert up.status_code == 200
                up_json = up.get_json()
                assert up_json["success"] is True
                fn = up_json["filename"]

                # GET serves JPEG
                got = client.get(f"/api/scene/pois/{first_poi}/photos/{fn}")
                assert got.status_code == 200
                assert got.data.startswith(b"\xff\xd8")

                # capture_live pulls latest cached camera frame without requiring live :8100
                vf_res = test_bridge.submit_vision_frame(base64.b64encode(jpg).decode("ascii"), is_hd=True, reason="test")
                assert vf_res.get("ok") is True
                assert any(c["url"].endswith("/v1/vision/frame") for c in vision_calls)
                cap = client.post(
                    f"/api/scene/pois/{first_poi}/photos",
                    json={"capture_live": True, "auto_describe": False},
                )
                assert cap.status_code == 200
                assert len(cap.get_json()["reference_images"]) == 2

                # DELETE cleans up photo and updates scene.yaml
                d_resp = client.delete(f"/api/scene/pois/{first_poi}/photos/{fn}")
                assert d_resp.status_code == 200
                assert fn not in d_resp.get_json()["reference_images"]
            finally:
                flask_mod.bridge = orig_bridge


def test_module_c_brain_scene_sync_and_deploy_preserve_poi() -> None:
    deploy_txt = (ROOT / "scripts/deploy_to_x2.sh").read_text(encoding="utf-8")
    assert "scenes/*/poi_photos" in deploy_txt
    assert "scenes/*/poi_visual_index.json" in deploy_txt

    if _has_module("brain_server.app"):
        from fastapi.testclient import TestClient
        from brain_server import app as brain_app

        client = TestClient(brain_app.app)
        rag = brain_app.manager.rag_engine
        orig_sg = rag.scene_graph
        orig_sg_path = rag.scene_graph_path
        orig_exp = getattr(rag, "_explicit_scene_path", False)
        orig_meta = dict(brain_app._scene_sync_meta)
        try:
            with tempfile.TemporaryDirectory() as td:
                fake_root = Path(td)
                sample_yaml = (ROOT / "tests/fixtures/sample_scene_graph.yaml").read_text(encoding="utf-8")
                idx_payload = {"version": 1, "pois": {"poi_1": {"embedding": [1.0, 0.0], "photos": {}}}}
                with patch.object(brain_app, "PROJECT_ROOT", fake_root):
                    r = client.post(
                        "/v1/scene/sync",
                        json={
                            "scene_id": "test_scene",
                            "active_scene_id": "test_scene",
                            "scene_yaml_text": sample_yaml,
                            "poi_visual_index_json": json.dumps(idx_payload),
                        },
                    )
                    assert r.status_code == 200
                    saved_idx = fake_root / "config" / "scenes" / "test_scene" / "poi_visual_index.json"
                    assert saved_idx.is_file()
                    assert json.loads(saved_idx.read_text(encoding="utf-8"))["pois"]["poi_1"]["embedding"] == [1.0, 0.0]
        finally:
            rag.scene_graph = orig_sg
            rag.scene_graph_path = orig_sg_path
            rag._explicit_scene_path = orig_exp
            brain_app._scene_sync_meta.clear()
            brain_app._scene_sync_meta.update(orig_meta)
