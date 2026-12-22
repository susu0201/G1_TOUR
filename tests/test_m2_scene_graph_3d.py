"""M2 tests: YOLOE/MobileCLIP2 encoders, SceneGraph3D fusion & storage, standpoint planner, and Web Console APIs."""

from __future__ import annotations

import base64
import importlib
import json
from pathlib import Path
from typing import Any, Dict, List
from unittest.mock import MagicMock

import numpy as np
import pytest


def _has_module(name: str) -> bool:
    try:
        __import__(name)
        return True
    except ImportError:
        return False


def test_m2_1_vision_detector_encode_text_and_crops(monkeypatch: Any) -> None:
    if not _has_module("brain_server"):
        pytest.skip("brain_server not available in console-only container")

    from fastapi.testclient import TestClient
    from brain_server import vision_detector

    client = TestClient(vision_detector.app)
    orig_runtime = vision_detector.runtime
    try:
        mock_rt = MagicMock()
        mock_rt.ready = False
        mock_rt.error = "detector not loaded"
        vision_detector.runtime = mock_rt

        # Unready text encoder -> 503
        r_503 = client.post("/v1/encode_text", json={"texts": ["blue robotic arm"]})
        assert r_503.status_code == 503

        # Ready text encoder -> normalized unit vector
        vec = np.asarray([[3.0, 4.0, 0.0]], dtype=np.float32)
        vec = vec / np.linalg.norm(vec, axis=1, keepdims=True)
        mock_rt.ready = True
        mock_rt.encode_text.return_value = {
            "embeddings": vec.tolist(),
            "dim": 3,
            "model": "mock-clip",
        }
        r_200 = client.post("/v1/encode_text", json={"texts": ["blue robotic arm"]})
        assert r_200.status_code == 200
        data = r_200.json()
        assert data["dim"] == 3
        assert abs(float(np.linalg.norm(data["embeddings"][0])) - 1.0) < 1e-4

        # Crops endpoint fallback / runtime (monkeypatch decode_image_b64 so test needs no cv2 in brain venv)
        monkeypatch.setattr(
            vision_detector,
            "decode_image_b64",
            lambda _b64: np.full((100, 100, 3), 128, dtype=np.uint8),
        )
        b64 = base64.b64encode(b"mock-image").decode("ascii")
        mock_rt.encode_crops.return_value = {
            "embeddings": [[0.6, 0.8]],
            "dim": 2,
            "backend": "hsv_fallback",
        }
        r_crop = client.post(
            "/v1/encode_crops",
            json={"image_b64": b64, "bboxes_xyxy": [[10, 10, 80, 80]], "labels": ["arm"]},
        )
        assert r_crop.status_code == 200
        assert r_crop.json()["dim"] == 2
    finally:
        vision_detector.runtime = orig_runtime


def test_m2_2_scene_graph_3d_fusion_dedup_and_separate() -> None:
    from scene_graph_3d import SceneGraph3DFusion

    fusion = SceneGraph3DFusion(merge_threshold=0.45)
    v1 = np.asarray([1.0, 0.0, 0.0, 0.0], dtype=np.float32)
    v1_near = np.asarray([0.98, 0.1, 0.0, 0.0], dtype=np.float32)
    v2_diff = np.asarray([0.0, 0.0, 1.0, 0.0], dtype=np.float32)

    n1 = fusion.ingest_observation(
        label="blue robotic arm",
        center_xyz=[5.0, 2.0, 0.9],
        bbox_3d_min=[4.7, 1.7, 0.4],
        bbox_3d_max=[5.3, 2.3, 1.4],
        feature_vec=v1,
        confidence=0.72,
    )
    # Multi-view observation of same arm (overlapping 3D box + similar CLIP vector) -> merges!
    n1_again = fusion.ingest_observation(
        label="robot arm",
        center_xyz=[5.05, 2.02, 0.92],
        bbox_3d_min=[4.75, 1.72, 0.42],
        bbox_3d_max=[5.35, 2.32, 1.42],
        feature_vec=v1_near,
        confidence=0.88,
    )
    assert n1_again.node_id == n1.node_id
    assert n1_again.seen_count == 2
    assert len(fusion.global_nodes) == 1

    # Far away / distinct feature -> separate node
    n2 = fusion.ingest_observation(
        label="red fire extinguisher",
        center_xyz=[12.0, -3.0, 0.6],
        bbox_3d_min=[11.8, -3.2, 0.1],
        bbox_3d_max=[12.2, -2.8, 1.1],
        feature_vec=v2_diff,
        confidence=0.81,
    )
    assert n2.node_id != n1.node_id
    assert len(fusion.global_nodes) == 2


def test_m2_3_standpoint_planner_avoids_obstacles() -> None:
    if not _has_module("web_console"):
        pytest.skip("web_console not available in brain-only container")

    from web_console.nav_planner import PersistentGridMap
    from scene_graph_3d import compute_safe_standpoint

    grid = PersistentGridMap(
        width_m=20.0,
        height_m=20.0,
        resolution=0.2,
        origin_x=-10.0,
        origin_y=-10.0,
        inflation_radius_m=0.35,
        soft_inflation_radius_m=0.70,
    )
    # Paint free floor in [-5, 5] x [-5, 5], with a wall blocking +x / -x / +y around object at (0, 0)
    pts_free: List[List[float]] = []
    pts_obs: List[List[float]] = []
    for x in np.arange(-5.0, 5.0, 0.2):
        for y in np.arange(-5.0, 5.0, 0.2):
            pts_free.append([float(x), float(y), 0.02, 0.02])
    # Block +x, +y, -x within y in [-0.2, 2.6] so only -y has high clearance
    for x in np.arange(-2.5, 2.6, 0.2):
        for y in np.arange(-0.2, 2.6, 0.2):
            pts_obs.append([float(x), float(y), 0.60, 0.60])
    # Repeat obstacle points to ensure >= min_obs_points_per_cell
    grid.update_from_terrain_points(np.asarray(pts_free + pts_obs * 4, dtype=np.float32))
    grid.recompute_costmap()

    sp = compute_safe_standpoint(
        center_xy=[0.0, 0.0],
        bbox_xy=[-0.25, -0.25, 0.25, 0.25],
        nav_grid=grid,
        standoff_m=1.05,
        min_clearance_m=0.45,
    )
    gx, gy = grid.world_to_grid(sp["x"], sp["y"])
    assert grid.in_bounds(gx, gy)
    assert not bool(grid.raw_occ[gy, gx])
    assert not bool(grid.lethal[gy, gx])
    assert sp["y"] < -0.5  # Placed in free -y half-space facing +y towards object
    assert float(sp["clearance_m"]) >= 0.35


def test_m2_4_scene_graph_3d_store_hybrid_query_and_reload(tmp_path: Path) -> None:
    from scene_graph_3d import SceneGraph3DStore, SceneNode3D

    scene_dir = tmp_path / "floor_18f"
    store = SceneGraph3DStore(scene_dir)
    arm_vec = np.asarray([1.0, 0.0, 0.0, 0.0], dtype=np.float32)
    ext_vec = np.asarray([0.0, 1.0, 0.0, 0.0], dtype=np.float32)

    store.upsert_node(
        SceneNode3D(
            node_id="ov_0001",
            node_kind="open_vocab_3d",
            label="robotic arm",
            display_name="蓝色机械臂",
            aliases=["机械臂", "blue robotic arm"],
            room_id="1801",
            center_xyz=[4.0, 2.0, 0.9],
            bbox_3d_min=[3.7, 1.7, 0.4],
            bbox_3d_max=[4.3, 2.3, 1.4],
            safe_standpoint={"x": 4.0, "y": 0.9, "yaw": 1.57, "clearance_m": 0.65},
            confidence=0.9,
        ),
        feature_vec=arm_vec,
    )
    store.upsert_node(
        SceneNode3D(
            node_id="ov_0002",
            node_kind="open_vocab_3d",
            label="fire extinguisher",
            display_name="红色灭火器",
            aliases=["灭火器"],
            room_id="corridor",
            center_xyz=[1.0, -1.0, 0.5],
            confidence=0.82,
        ),
        feature_vec=ext_vec,
    )
    store.save()

    # Reload from atomic JSON + NPZ
    reloaded = SceneGraph3DStore(scene_dir)
    assert set(reloaded.nodes.keys()) == {"ov_0001", "ov_0002"}
    assert reloaded.features is not None and reloaded.features.shape == (2, 4)

    verified = {
        "dev_welder": {
            "poi_id": "dev_welder",
            "name": "焊接工作站",
            "room_id": "1801",
            "aliases": ["welder", "焊接工位"],
            "pose": {"x": 6.0, "y": 2.0, "yaw": 0.0},
        }
    }

    # Hybrid query with CLIP text encoder
    hits_arm = reloaded.query(
        "mechanical manipulator",
        verified_pois=verified,
        text_encoder_fn=lambda texts: [[0.99, 0.01, 0.0, 0.0]],
        top_k=3,
    )
    assert hits_arm and hits_arm[0]["node_id"] == "ov_0001"
    assert hits_arm[0]["clip_score"] > 0.9

    # Hybrid query hits verified POI via alias/name too
    hits_poi = reloaded.query("焊接", verified_pois=verified, top_k=3)
    assert hits_poi and hits_poi[0]["node_id"] == "dev_welder"
    assert hits_poi[0]["node_kind"] == "verified_poi"


def test_m2_5_flask_scene_graph_3d_routes_promote_and_mcp(tmp_path: Path, monkeypatch: Any) -> None:
    if not (_has_module("web_console") and _has_module("flask")):
        pytest.skip("web_console/flask not available in brain-only container")

    import shutil
    from tour_guide_fsm.scene_manager import SceneManager
    from web_console import flask_app as fa
    from web_console.state_bridge import TourConsoleBridge
    from robot_mcp.adapters.x2_adapter import AgiBotX2Adapter

    cfg_dir = tmp_path / "config"
    f18 = cfg_dir / "scenes" / "floor_18f"
    f18.mkdir(parents=True)
    shutil.copy2(Path("config/scenes/floor_18f/scene.yaml"), f18 / "scene.yaml")
    active_yaml = cfg_dir / "active_scene.yaml"
    active_yaml.write_text("active_scene_id: floor_18f\n", encoding="utf-8")

    synced_payloads: List[Dict[str, Any]] = []

    def _fake_post(url: str, payload: Dict[str, Any], timeout_s: float = 2.0) -> Dict[str, Any]:
        if url.endswith("/v1/scene/sync"):
            synced_payloads.append(dict(payload))
        return {"ok": True}

    monkeypatch.setattr("web_console.state_bridge._http_post_json", _fake_post)
    monkeypatch.setattr("web_console.bridge_scene_kb_mixin._http_post_json", _fake_post)

    bridge = TourConsoleBridge(brain_server_url="http://127.0.0.1:18100")
    bridge.scene_manager = SceneManager(project_root=tmp_path)
    bridge._reload_active_scene_in_runtime()

    # Ingest a live detection through MappingObjectDiscoveryManager -> auto-synced into SceneGraph3DStore
    bridge.slam_monitor.object_discovery.ingest_detections(
        [{"label": "robotic arm", "confidence": 0.92, "bbox_xyxy": [200, 120, 380, 340], "world_x": 5.2, "world_y": 1.8, "world_z": 0.9}],
        robot_pose=(3.5, 1.8, 0.0),
        image_size=(640, 480),
    )

    monkeypatch.setattr(fa, "bridge", bridge)
    client = fa.flask_app.test_client()

    r_list = client.get("/api/scene_graph_3d/nodes")
    assert r_list.status_code == 200
    nodes_data = r_list.get_json()
    ov_nodes = [n for n in nodes_data["nodes"] if n["node_kind"] == "open_vocab_3d"]
    assert ov_nodes, "expected discovered open_vocab_3d node in /api/scene_graph_3d/nodes"
    ov_id = ov_nodes[0]["node_id"]

    r_query = client.post("/api/scene_graph_3d/query", json={"query": "机械臂", "top_k": 5})
    assert r_query.status_code == 200
    hits = r_query.get_json()["hits"]
    assert any(h["node"]["node_id"] == ov_id for h in hits)

    # MCP adapter query & navigate resolves open_vocab_3d node via SceneGraph3D
    adapter = AgiBotX2Adapter(bridge=bridge)
    mcp_q = adapter.query_scene_graph("机械臂", top_k=5)
    assert mcp_q.ok is True
    assert any(item["node_id"] == ov_id for item in mcp_q.data["hits"])

    # E-STOP active -> navigate blocked safely
    bridge.hal.emergency_stop("test_m2")
    r_nav_blocked = client.post(f"/api/scene_graph_3d/nodes/{ov_id}/navigate", json={})
    assert r_nav_blocked.status_code == 200
    assert r_nav_blocked.get_json()["success"] is False

    mcp_nav_blocked = adapter.navigate_to_node(node_id=ov_id)
    assert mcp_nav_blocked.ok is False and mcp_nav_blocked.code == "SAFETY_BLOCKED"

    # Promote to verified POI -> writes scene.yaml and pushes /v1/scene/sync
    prev_syncs = len(synced_payloads)
    r_prom = client.post(
        f"/api/scene_graph_3d/nodes/{ov_id}/promote",
        json={"name": "蓝色演示机械臂", "room_id": "1801"},
    )
    assert r_prom.status_code == 200
    prom_json = r_prom.get_json()
    assert prom_json["success"] is True
    poi_id = prom_json["poi_id"]
    assert poi_id in bridge.scene_graph.devices
    assert len(synced_payloads) > prev_syncs
    assert "scene_graph_3d_json" in synced_payloads[-1]


def test_m2_6_brain_scene_sync_persists_scene_graph_3d(tmp_path: Path, monkeypatch: Any) -> None:
    if not _has_module("brain_server"):
        pytest.skip("brain_server not available in console-only container")

    from fastapi.testclient import TestClient
    from brain_server import app as brain_app

    orig_root = brain_app.PROJECT_ROOT
    scenes_root = tmp_path / "config" / "scenes" / "floor_test"
    scenes_root.mkdir(parents=True)
    monkeypatch.setattr(brain_app, "PROJECT_ROOT", tmp_path)

    client = TestClient(brain_app.app)
    yaml_text = Path("config/scenes/floor_18f/scene.yaml").read_text(encoding="utf-8")
    sg3d_text = json.dumps({"version": 1, "rooms": {}, "nodes": [{"node_id": "ov_test", "label": "arm"}]}, ensure_ascii=False)
    try:
        r = client.post(
            "/v1/scene/sync",
            json={
                "scene_id": "floor_test",
                "active_scene_id": "floor_test",
                "scene_yaml_text": yaml_text,
                "scene_graph_3d_json": sg3d_text,
            },
        )
        assert r.status_code == 200
        assert (tmp_path / "config" / "scenes" / "floor_test" / "scene_graph_3d.json").is_file()
    finally:
        monkeypatch.setattr(brain_app, "PROJECT_ROOT", orig_root)
