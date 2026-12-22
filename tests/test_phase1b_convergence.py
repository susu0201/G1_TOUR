"""Phase 1B regression tests: navigation convergence, 3D scene graph single-source fusion, vision truthfulness, & 3-cam freshness."""
from __future__ import annotations

import json
import os
from pathlib import Path
import sys
import threading
import time
from types import SimpleNamespace
from unittest import mock

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
for p in (
    ROOT,
    ROOT / "ros2_ws/src/agibot_x2_hal",
    ROOT / "ros2_ws/src/tour_guide_fsm",
    ROOT / "ros2_ws/src/tour_guide_bringup",
    ROOT / "services",
    ROOT / "services/brain_server",
    ROOT / "services/web_console",
):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))


def test_hal_nav_backend_no_silent_fallback_and_lifecycle_stale_callback_guard(monkeypatch: pytest.MonkeyPatch) -> None:
    from agibot_x2_hal.aimdk_x2_hal import AimDKX2HAL
    from agibot_x2_hal.base_hal import Pose2D

    monkeypatch.setenv("X2_NAV_BACKEND", "nav2")
    monkeypatch.setenv("X2_NAV_ALLOW_ASTAR_FALLBACK", "0")
    hal = AimDKX2HAL(enable_locomotion=True)
    hal._aimdk_bound = True
    hal._mc_action_desc = "STAND_DEFAULT"
    hal._mc_action_value = 200
    hal._last_odom_ts = time.time()
    hal._odom_source = "prior_reloc"

    # Nav2 offline -> refuses silent fallback to A* even if path_points supplied
    ok = hal.navigate_to_pose(Pose2D(2.0, 0.0, 0.0), path_points=[[0.0, 0.0], [2.0, 0.0]])
    assert ok is False
    st = hal.step_navigation()
    assert st.state == "FAILED"
    assert st.lifecycle_state == "Failed"
    assert st.nav_backend == "nav2"
    assert st.reason == "nav2_unavailable_no_silent_fallback"

    # Mock Nav2 action client to verify lifecycle + stale callback guard after cancel
    callbacks = {}

    class _FakeGoalHandle:
        accepted = True

        def __init__(self) -> None:
            self.cancelled = False

        def cancel_goal_async(self):
            self.cancelled = True

        def get_result_async(self):
            class _ResFut:
                def add_done_callback(self, fn):
                    callbacks["result"] = fn
            return _ResFut()

    class _FakeSendFut:
        def add_done_callback(self, fn):
            callbacks["goal_resp"] = fn

    class _FakeNav2Client:
        def server_is_ready(self) -> bool:
            return True

        def send_goal_async(self, goal, feedback_callback=None):
            callbacks["feedback"] = feedback_callback
            return _FakeSendFut()

    class _FakeNav2Msg:
        class Goal:
            def __init__(self) -> None:
                self.pose = SimpleNamespace(
                    header=SimpleNamespace(stamp=None, frame_id=""),
                    pose=SimpleNamespace(
                        position=SimpleNamespace(x=0.0, y=0.0),
                        orientation=SimpleNamespace(z=0.0, w=1.0),
                    ),
                )

    hal.node = SimpleNamespace(get_clock=lambda: SimpleNamespace(now=lambda: SimpleNamespace(to_msg=lambda: 0)))
    hal._msg_types["NavigateToPose"] = _FakeNav2Msg
    hal._nav2_client = _FakeNav2Client()

    assert hal.navigate_to_pose(Pose2D(3.0, 1.0, 0.0), nav_task_id="task_alpha") is True
    st1 = hal.step_navigation()
    assert st1.nav_task_id == "task_alpha"
    assert st1.nav_backend == "nav2"
    # Must stay Pending until Nav2 action server explicitly accepts goal handle.
    assert st1.lifecycle_state == "Pending"

    gh = _FakeGoalHandle()
    callbacks["goal_resp"](SimpleNamespace(result=lambda: gh))
    assert hal.step_navigation().lifecycle_state == "Accepted"

    callbacks["feedback"](SimpleNamespace(feedback=SimpleNamespace(distance_remaining=2.1)))
    assert hal.step_navigation().lifecycle_state == "Running"

    # Cancel -> late result callback from task_alpha must NOT overwrite Cancelled/IDLE state
    assert hal.cancel_navigation() is True
    assert gh.cancelled is True
    st_c = hal.step_navigation()
    assert st_c.lifecycle_state == "Cancelled"
    assert st_c.state == "IDLE"

    callbacks["result"](SimpleNamespace(result=lambda: SimpleNamespace(status=4)))
    st_after = hal.step_navigation()
    assert st_after.state == "IDLE"
    assert st_after.lifecycle_state == "Cancelled"


def test_bridge_navigate_decouples_nav2_from_astar_and_x2_adapter_fixes(monkeypatch: pytest.MonkeyPatch) -> None:
    from robot_mcp.adapters.nav_backends import ConsoleProxyNavBackend, create_navigation_backend
    from robot_mcp.adapters.x2_adapter import AgiBotX2Adapter
    from web_console.bridge_slam_mixin import SlamBridgeMixin
    from web_console.nav_planner import PersistentGridMap, X2_FOOTPRINT_RADIUS_M

    assert PersistentGridMap().inflation_radius_m >= X2_FOOTPRINT_RADIUS_M

    monkeypatch.setenv("X2_NAV_BACKEND", "nav2")
    backend = create_navigation_backend()
    assert isinstance(backend, ConsoleProxyNavBackend)
    assert backend.backend_name == "nav2"

    # explore_room_for_object calls get_telemetry() cleanly (no AttributeError: _get_console_status)
    adapter = AgiBotX2Adapter(console_url="http://127.0.0.1:18090")
    with mock.patch.object(adapter, "get_telemetry", return_value={"current_room_id": "1801"}) as tel_mock, \
         mock.patch.object(adapter, "navigate_to_node") as nav_mock:
        from robot_mcp.schemas import McpToolResult
        nav_mock.return_value = McpToolResult(ok=True, code="OK", data={"dispatched": True}, human_summary="going")
        res = adapter.explore_room_for_object("1814", "robotic arm")
        assert res.ok is True
        tel_mock.assert_called_once()
        nav_mock.assert_called_once()

    # bridge_slam_mixin.navigate_to_pose under nav2 does NOT fail when A* grid fails and omits A* path_points
    captured = {}

    class _FakeBridge(SlamBridgeMixin):
        _ros = object()
        slam_monitor = SimpleNamespace(plan_global_path=lambda x, y: {"success": False, "reason": "navigation_grid_unavailable"})

        def execute_command(self, cmd, poi_id=""):
            captured["cmd"] = cmd
            captured["payload"] = json.loads(poi_id)
            return {"result": {"success": True}}

    b = _FakeBridge()
    out = b.navigate_to_pose(1.5, 2.5, 0.2, label="bench")
    assert out["result"]["success"] is True
    assert captured["cmd"] == "navigate_pose"
    assert captured["payload"]["nav_backend"] == "nav2"
    assert captured["payload"]["nav_task_id"].startswith("nav_")
    assert "path_points" not in captured["payload"]


def test_scene_graph_3d_convergence_invariants(tmp_path: Path) -> None:
    from scene_graph_3d import SceneGraph3DFusion, SceneGraph3DStore

    store = SceneGraph3DStore(tmp_path / "sg_test")
    fusion = SceneGraph3DFusion()

    # 1. Single-frame low-conf detection is tentative and NOT persisted to JSON
    low_node = fusion.ingest_observation(
        label="chair",
        center_xyz=[1.0, 1.0, 0.5],
        map_name="map_a",
        confidence=0.35,
    )
    assert low_node.lifecycle_state == "tentative"
    store.sync_from_fusion(fusion, save=True)
    reloaded_1 = SceneGraph3DStore(tmp_path / "sg_test")
    assert low_node.node_id not in reloaded_1.nodes

    # Second observation promotes tentative -> candidate and persists
    confirmed = fusion.ingest_observation(
        label="chair",
        center_xyz=[1.05, 1.02, 0.5],
        map_name="map_a",
        confidence=0.45,
    )
    assert confirmed.node_id == low_node.node_id
    assert confirmed.lifecycle_state == "candidate"
    store.sync_from_fusion(fusion, save=True)
    assert confirmed.node_id in SceneGraph3DStore(tmp_path / "sg_test").nodes

    # 2. Encoder isolation: different encoder vectors are NOT blended
    v_a = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32)
    v_b = np.array([0.0, 1.0, 0.0, 0.0], dtype=np.float32)
    n_enc = fusion.ingest_observation(
        label="monitor",
        center_xyz=[3.0, 0.0, 0.8],
        map_name="map_a",
        feature_vec=v_a,
        feature_encoder="open_clip_mobileclip2",
        feature_version="v1",
        confidence=0.85,
    )
    n_enc2 = fusion.ingest_observation(
        label="monitor",
        center_xyz=[3.02, 0.0, 0.8],
        map_name="map_a",
        feature_vec=v_b,
        feature_encoder="hsv_descriptor",
        feature_version="v1",
        confidence=0.80,
    )
    assert n_enc2.node_id == n_enc.node_id
    assert np.allclose(fusion.get_feature(n_enc.node_id), v_a)

    # 3. Map isolation: same label on map_b does NOT merge with map_a node and list_nodes filters by active map
    n_map_b = fusion.ingest_observation(
        label="chair",
        center_xyz=[1.0, 1.0, 0.5],
        map_name="map_b",
        confidence=0.85,
    )
    assert n_map_b.node_id != confirmed.node_id
    store.sync_from_fusion(fusion, save=True)
    store.set_active_map("map_a")
    ids_a = {n["node_id"] for n in store.list_nodes()}
    assert confirmed.node_id in ids_a and n_map_b.node_id not in ids_a

    # 4. Manual pose lock prevents visual detection overwrite
    store.update_node_manual_pose(confirmed.node_id, [9.0, 9.0, 0.5])
    locked_after = fusion.ingest_observation(
        label="chair",
        center_xyz=[9.2, 9.2, 0.5],
        map_name="map_a",
        confidence=0.95,
        node_id_hint=confirmed.node_id,
    )
    assert locked_after.center_xyz == pytest.approx([9.0, 9.0, 0.5])

    # 5. Deletion records tombstone -> legacy import / fusion sync does NOT resurrect it
    assert store.delete_node(n_map_b.node_id, allow_verified=False, auto_save=True) is True
    store.sync_from_fusion(fusion, save=True)
    reloaded_2 = SceneGraph3DStore(tmp_path / "sg_test")
    assert n_map_b.node_id not in reloaded_2.nodes
    assert n_map_b.node_id in reloaded_2._deleted_node_ids

    # 6. Verified POI cannot be deleted with allow_verified=False
    store.promote_to_poi(confirmed.node_id, poi_id="dev_chair_1")
    assert store.delete_node(confirmed.node_id, allow_verified=False, auto_save=True) is False
    assert confirmed.node_id in store.nodes


def test_vision_encoder_truthfulness_and_thread_safety(monkeypatch: pytest.MonkeyPatch) -> None:
    from fastapi.testclient import TestClient
    from brain_server import vision_detector

    rt = vision_detector.VisionDetectorRuntime()
    monkeypatch.setitem(sys.modules, "open_clip", None)
    monkeypatch.setenv("HF_HUB_OFFLINE", "0")

    img = np.full((64, 64, 3), 120, dtype=np.uint8)
    results = []
    errors = []

    def _worker() -> None:
        try:
            results.append(rt.encode_crops(img, [[4, 4, 40, 40]], labels=["chair"]))
        except Exception as exc:
            errors.append(exc)

    threads = [threading.Thread(target=_worker) for _ in range(4)]
    for t in threads:
        t.start()
    for t in threads:
        t.join(timeout=5.0)

    assert not errors
    assert len(results) == 4
    assert os.environ.get("HF_HUB_OFFLINE") == "0"
    for r in results:
        assert r["ok"] is True
        assert r["image_encoder_real"] is False
        assert r["instance_matching_reliable"] is False
        assert r["encoder"] in ("hsv_descriptor", "text_pe+hsv_fusion")
        assert r["degraded_reason"]

    # /health exposes truthful image encoder metadata
    orig_rt = vision_detector.runtime
    vision_detector.runtime = rt
    try:
        client = TestClient(vision_detector.app)
        h = client.get("/health").json()
        assert h["image_encoder_real"] is False
        assert h["instance_matching_reliable"] is False
        assert "degraded_reason" in h
    finally:
        vision_detector.runtime = orig_rt


def test_three_cam_yolo_boxes_frame_id_and_stale_rejection() -> None:
    from web_console import bridge_agent_mixin as bam

    class _DummyBridge(bam.AgentBridgeMixin):
        def __init__(self, snap):
            self._snap = snap

        def get_latest_vision_frame(self, source: str = "rgb_front"):
            return self._snap

    # Fresh frame binds frame_id / frame_timestamp_s / frame_age_ms / stale=False
    now = time.time()
    fresh_bridge = _DummyBridge(
        {
            "available": True,
            "image_b64": "ZmFrZQ==",
            "frame_id": "rgb_front_101",
            "timestamp_s": now - 0.12,
            "age_s": 0.12,
            "width": 640,
            "height": 480,
        }
    )
    with mock.patch.object(
        bam,
        "_default_http_post_json",
        return_value={"image_width": 640, "image_height": 480, "detections": [{"label": "chair", "conf": 0.9, "bbox_xyxy": [1, 2, 30, 40]}]},
    ):
        res_ok = fresh_bridge.detect_vision_yolo_boxes(source="rgb_front")
        assert res_ok["ok"] is True
        assert res_ok["stale"] is False
        assert res_ok["time_synced"] is True
        assert res_ok["frame_id"] == "rgb_front_101"
        assert res_ok["frame_age_ms"] < 2500.0
        assert len(res_ok["detections"]) == 1

    # Stale frame (>2.5s) clears detections and reports stale=True
    stale_bridge = _DummyBridge(
        {
            "available": True,
            "image_b64": "ZmFrZQ==",
            "frame_id": "rgb_rear_005",
            "timestamp_s": now - 4.0,
            "age_s": 4.0,
        }
    )
    res_stale = stale_bridge.detect_vision_yolo_boxes(source="rgb_rear")
    assert res_stale["ok"] is False
    assert res_stale["stale"] is True
    assert res_stale["reason"] == "camera_frame_stale"
    assert res_stale["detections"] == []


def test_r2_tombstone_survives_reload_and_pgm_activate_map(tmp_path: Path) -> None:
    import json
    import numpy as np
    from scene_graph_3d.graph_store import SceneGraph3DStore
    from scene_graph_3d.models import SceneNode3D
    from web_console.map_editor import write_pgm_l
    from web_console.slam_monitor import SlamMonitor

    scene_dir = tmp_path / "scene_r2"
    maps_dir = scene_dir / "maps"
    m_dir = maps_dir / "pgm_map"
    m_dir.mkdir(parents=True)
    # Create PGM-only map (no map.png) + legacy discovered_objects.json containing obj_1 and obj_2
    write_pgm_l(m_dir / "map.pgm", np.full((32, 32), 254, dtype=np.uint8))
    (m_dir / "map.yaml").write_text("image: map.pgm\nresolution: 0.1\norigin: [0.0, 0.0, 0.0]\n", encoding="utf-8")
    (m_dir / "discovered_objects.json").write_text(
        json.dumps(
            [
                {"id": "obj_1", "label": "chair", "world_x": 1.0, "world_y": 1.0, "confidence": 0.9},
                {"id": "obj_2", "label": "desk", "world_x": 2.0, "world_y": 1.0, "confidence": 0.8},
            ],
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )

    store = SceneGraph3DStore(scene_dir)
    store.upsert_node(
        SceneNode3D(node_id="obj_1", node_kind="open_vocab_3d", label="chair", map_name="pgm_map", center_xyz=[1.0, 1.0, 0.5]),
        auto_save=True,
    )
    assert store.delete_node("obj_1", allow_verified=False, auto_save=True) is True

    mon = SlamMonitor(tmp_path)
    try:
        res = mon.activate_map("pgm_map", maps_dir, scene_graph_3d_store=store)
        assert res["success"] is True and res["loaded_local"] is True
        ids = {o["id"] for o in mon.object_discovery.list_objects(include_thumbnails=False)}
        assert "obj_1" not in ids  # Tombstone prevents resurrection from legacy JSON
        assert "obj_2" in ids
    finally:
        mon.shutdown()
