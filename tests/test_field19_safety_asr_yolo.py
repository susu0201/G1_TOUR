"""Field-19 regression tests covering fall prevention, Nav2 fixes, humanoid/door routing, ASR normalization, and YOLO UI/3D cleanup."""
from __future__ import annotations

import base64
import io
import json
from pathlib import Path
from unittest.mock import patch

import pytest
import yaml


def _make_tilted_floor_depth_mm(
    *,
    width: int = 640,
    height: int = 480,
    head_pitch_rad: float = 0.7887,
    head_height_m: float = 1.183,
    head_x_offset_m: float = 0.06,
    floor_slope_x: float = 0.091,
    floor_z0: float = 0.02,
    obstacle_box: tuple[float, float, float, float, float] | None = None,
):
    """Render a synthetic 16-bit depth map (mm, rotate_deg=0) with tilted floor and optional low obstacle.

    obstacle_box: (x_min, x_max, y_min, y_max, height_above_floor_m)
    """
    import math
    import numpy as np
    from agibot_x2_hal.sensor_geometry import HEAD_DEPTH_INTRINSICS

    fx0, fy0, cx0, cy0, iw0, ih0 = HEAD_DEPTH_INTRINSICS
    fx = fx0 * (width / iw0)
    fy = fy0 * (height / ih0)
    cx = cx0 * (width / iw0)
    cy = cy0 * (height / ih0)
    us, vs = np.meshgrid(np.arange(width, dtype=np.float32), np.arange(height, dtype=np.float32))
    xn = (us - cx) / fx
    yn = (vs - cy) / fy

    cp, sp = math.cos(head_pitch_rad), math.sin(head_pitch_rad)
    rx = cp * 1.0 - sp * yn
    ry = -xn
    rz = -sp * 1.0 - cp * yn

    denom = rz - floor_slope_x * rx
    numer = floor_slope_x * head_x_offset_m + floor_z0 - head_height_m
    valid_floor = denom < -0.05
    z_opt = np.where(valid_floor, numer / np.where(valid_floor, denom, -1.0), 0.0)

    if obstacle_box is not None:
        ox0, ox1, oy0, oy1, obs_h = obstacle_box
        # Intersect rays with horizontal box top plane z_top = floor(x_mid) + obs_h
        x_mid = 0.5 * (ox0 + ox1)
        z_top = floor_slope_x * x_mid + floor_z0 + obs_h
        num_top = z_top - head_height_m
        valid_top = rz < -0.05
        z_top_opt = np.where(valid_top, num_top / np.where(valid_top, rz, -1.0), 99.0)
        xb_top = head_x_offset_m + z_top_opt * rx
        yb_top = z_top_opt * ry
        hit = valid_top & (xb_top >= ox0) & (xb_top <= ox1) & (yb_top >= oy0) & (yb_top <= oy1) & (z_top_opt > 0.20)
        z_opt = np.where(hit & ((z_top_opt < z_opt) | (z_opt <= 0.1)), z_top_opt, z_opt)

    z_opt = np.where((z_opt >= 0.20) & (z_opt <= 3.4), z_opt, 0.0)
    return np.clip(np.round(z_opt * 1000.0), 0, 65000).astype(np.uint16)


def test_head_depth_floor_plane_catches_20cm_cart_and_35mm_latch() -> None:
    np = pytest.importorskip("numpy")
    from agibot_x2_hal.lidar_safety import compute_head_depth_front_obstacle_m, evaluate_lidar_safety

    assert callable(evaluate_lidar_safety)

    # 1. Bare +5.2 deg tilted floor must NOT trigger false braking
    floor_only = _make_tilted_floor_depth_mm()
    assert compute_head_depth_front_obstacle_m(floor_only, rotate_deg=0, stride=2) is None

    # 2. ~20cm low cart at 0.85m ahead must trigger brake
    cart_depth = _make_tilted_floor_depth_mm(obstacle_box=(0.75, 1.05, -0.22, 0.22, 0.20))
    cart_d = compute_head_depth_front_obstacle_m(cart_depth, rotate_deg=0, stride=2)
    assert cart_d is not None and 0.65 <= cart_d <= 1.10

    # 3. ~3.6cm near-foot doorstop latch at 0.68m ahead must also trigger compact protrusion guard
    latch_depth = _make_tilted_floor_depth_mm(obstacle_box=(0.60, 0.78, -0.15, 0.15, 0.036))
    latch_d = compute_head_depth_front_obstacle_m(latch_depth, rotate_deg=0, stride=2)
    assert latch_d is not None and 0.55 <= latch_d <= 0.85


def test_nav2_params_and_launch_use_fused_cloud_and_lifecycle() -> None:
    root = Path(__file__).resolve().parents[1]
    params_cfg = yaml.safe_load(
        (root / "ros2_ws/src/tour_guide_bringup/config/nav2_x2_params.yaml").read_text(encoding="utf-8")
    )
    local_voxel = params_cfg["local_costmap"]["local_costmap"]["ros__parameters"]["voxel_layer"]
    global_obs = params_cfg["global_costmap"]["global_costmap"]["ros__parameters"]["obstacle_layer"]
    assert local_voxel["fused_safety_cloud"]["topic"] == "/x2/safety_obstacles_cloud"
    assert float(local_voxel["fused_safety_cloud"]["min_obstacle_height"]) <= 0.05
    assert global_obs["fused_safety_cloud"]["topic"] == "/x2/safety_obstacles_cloud"

    launch_src = (root / "ros2_ws/src/tour_guide_bringup/launch/nav2_x2.launch.py").read_text(encoding="utf-8")
    assert "lifecycle_manager_map" in launch_src
    assert "lifecycle_manager_map_keepout" in launch_src


def test_humanoid_vs_cart_fuzzy_match_and_contextual_door_walk() -> None:
    from tour_guide_fsm.scene_graph import DevicePOI, FloorSceneGraph, Pose2D, RoomNode
    from brain_server.adapters.prompt_builder import build_contextual_walk_hint

    def _poi(poi_id: str, name: str, x: float, aliases: list[str]) -> DevicePOI:
        return DevicePOI(
            poi_id=poi_id,
            name=name,
            room_id="1801",
            size_class="medium",
            pose=Pose2D(x, 0.0, 0.0),
            standoff_distance_m=1.0,
            movable=False,
            visual_align={},
            script_ids={},
            gesture_cue="",
            expression_cue="",
            offline_audio_id="",
            aliases=aliases,
        )

    sg = FloorSceneGraph(
        floor_name="18F",
        map_frame="map",
        standby_point=Pose2D(0.0, 0.0, 0.0),
        welcome_point=Pose2D(0.0, 0.0, 0.0),
        scene_id="floor_18f",
        rooms={
            "1801": RoomNode(
                room_id="1801",
                name="具身智能实验室",
                zone="1801",
                corridor_waypoint="cw_1801",
                door_waypoint=Pose2D(0.0, 0.0, 0.0),
                entry_anchor=Pose2D(0.0, 0.0, 0.0),
                door_check_required=False,
                summary="具身智能实验室",
            )
        },
        devices={
            "poi_cart": _poi("poi_cart", "5g远程驾驶小车", 1.0, ["5g远程驾驶小车", "小车"]),
            "poi_g1": _poi("poi_g1", "宇树G1人形机器人", 2.0, ["宇树G1人形机器人", "宇树机器人"]),
            "poi_dog": _poi("poi_dog", "四足巡检机器狗", 3.0, ["机器狗"]),
        },
    )

    hits_robot = sg.fuzzy_match_devices("去看看机器人", top_k=3)
    assert hits_robot and hits_robot[0]["poi_id"] == "poi_g1"

    hits_dog = sg.fuzzy_match_devices("带我去看看机器狗", top_k=3)
    assert hits_dog and hits_dog[0]["poi_id"] == "poi_dog"

    door_hint = build_contextual_walk_hint("走过去", history=[{"role": "assistant", "content": "看到了，左边那扇棕色门应该就是大门"}])
    assert "door" in door_hint
    assert "move_relative(0.35)" in door_hint

    door_direct = build_contextual_walk_hint("去门口")
    assert "door" in door_direct


def test_scene_graph_3d_delete_clear_preserves_verified_pois(tmp_path: Path) -> None:
    pytest.importorskip("numpy")
    from scene_graph_3d.graph_store import SceneGraph3DStore
    from scene_graph_3d.models import SceneNode3D

    store = SceneGraph3DStore(tmp_path)
    store.upsert_node(
        SceneNode3D(node_id="poi_verified_1", node_kind="verified_poi", label="宇树G1人形机器人", promoted_poi_id="poi_verified_1"),
        auto_save=False,
    )
    store.upsert_node(SceneNode3D(node_id="ov_bad_1", node_kind="open_vocab_3d", label="chair"), auto_save=False)
    store.upsert_node(SceneNode3D(node_id="ov_bad_2", node_kind="open_vocab_3d", label="desk"), auto_save=True)

    # Verified POI cannot be deleted via misdetection removal
    assert store.delete_node("poi_verified_1", allow_verified=False) is False
    assert store.delete_node("ov_bad_1") is True
    assert "ov_bad_1" not in store.nodes
    assert "poi_verified_1" in store.nodes

    cleared = store.clear_open_vocab_nodes()
    assert cleared == 1
    assert list(store.nodes.keys()) == ["poi_verified_1"]


def test_flask_and_gateway_yolo_boxes_and_scene_delete_routes(tmp_path: Path) -> None:
    pytest.importorskip("flask")
    PIL_Image = pytest.importorskip("PIL.Image")
    buf = io.BytesIO()
    PIL_Image.new("RGB", (64, 48), (120, 140, 160)).save(buf, format="JPEG")
    tiny_b64 = base64.b64encode(buf.getvalue()).decode("ascii")

    from web_console import flask_app as flask_mod
    from web_console.server_gateway import create_gateway_app

    # Test flask_app routes directly with isolated tmp_path store + mocked detector
    from scene_graph_3d.graph_store import SceneGraph3DStore
    from scene_graph_3d.models import SceneNode3D

    with patch.object(flask_mod.bridge, "_resolve_scene_dir_3d", return_value=tmp_path):
        iso_store = flask_mod.bridge.get_scene_graph_3d_store()
        assert isinstance(iso_store, SceneGraph3DStore)
        iso_store.upsert_node(SceneNode3D(node_id="ov_test_x", node_kind="open_vocab_3d", label="cart"), auto_save=True)

        with flask_mod.flask_app.test_client() as client:
            r_del = client.delete("/api/scene_graph_3d/nodes/ov_test_x")
            assert r_del.status_code == 200
            assert r_del.get_json()["deleted"] == "ov_test_x"

            iso_store.upsert_node(SceneNode3D(node_id="ov_test_y", node_kind="open_vocab_3d", label="chair"), auto_save=True)
            r_clr = client.post("/api/scene_graph_3d/clear", json={})
            assert r_clr.status_code == 200
            assert r_clr.get_json()["cleared"] >= 1

            with patch.object(flask_mod.bridge, "get_latest_vision_frame", return_value={"available": True, "image_b64": tiny_b64, "width": 64, "height": 48}), \
                 patch("web_console.bridge_agent_mixin._default_http_post_json", return_value={
                     "ok": True,
                     "image_width": 64,
                     "image_height": 48,
                     "detections": [{"label": "chair", "canonical_label": "chair", "conf": 0.88, "bbox_xyxy": [4, 5, 40, 44]}],
                 }):
                r_yolo = client.get("/api/vision/yolo_boxes?source=rgb_front")
                assert r_yolo.status_code == 200
                data = r_yolo.get_json()
                assert data["ok"] is True
                assert len(data["detections"]) == 1
                assert data["detections"][0]["bbox_xyxy"] == [4.0, 5.0, 40.0, 44.0]

    # Test gateway /api/vision/yolo_boxes caching & response
    gw = create_gateway_app(robot_url="", vision_url="http://127.0.0.1:8120", enable_auto_discover=False)

    class _FakeResp:
        def __init__(self, status_code: int, payload: dict):
            self.status_code = status_code
            self._payload = payload

        def json(self) -> dict:
            return dict(self._payload)

    with gw.test_client() as client:
        with patch("web_console.server_gateway.requests.Session.post", return_value=_FakeResp(200, {
            "ok": True,
            "image_width": 640,
            "image_height": 480,
            "detections": [{"label": "door", "canonical_label": "door", "conf": 0.77, "bbox_xyxy": [100, 50, 220, 420]}],
        })), patch("web_console.bridge_agent_mixin._default_http_post_json"):
            # Even without a live robot frame, gateway handles missing frame gracefully
            r0 = client.get("/api/vision/yolo_boxes?source=rgbd_head")
            assert r0.status_code == 200
            assert "detections" in r0.get_json()


def test_sensevoice_asr_domain_normalization() -> None:
    from brain_server.speech_service import _normalize_asr_domain_text

    assert _normalize_asr_domain_text("😊 你好07，带我们到幺八幺室看看") == "你好灵犀，带我们到1814看看"
    assert _normalize_asr_domain_text("看看宇树人行机器人") == "看看宇树G1人形机器人"
