"""M0 regression & integration tests: dual-host 1801 scene sync, speech-bound gesture stop, quadruped map leveling & dynamic obstacle detour."""

from __future__ import annotations

from concurrent.futures import Future
import io
import json
import math
import time
import zipfile
from pathlib import Path
from types import SimpleNamespace as NS
from unittest.mock import MagicMock, patch

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]


def _has_module(name: str) -> bool:
    try:
        __import__(name)
        return True
    except ImportError:
        return False


def test_m0_1_scene_sync_hot_reload_and_1801_device_grounding(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    if not (_has_module("fastapi") and _has_module("httpx")):
        pytest.skip("fastapi/httpx required")
    from fastapi.testclient import TestClient

    # Isolate config & KB inside tmp_path so real repo config/scenes/floor_18f is never mutated
    cfg_dir = tmp_path / "config"
    scenes_dir = cfg_dir / "scenes" / "floor_18f"
    scenes_dir.mkdir(parents=True)
    kb_parsed = tmp_path / "data" / "knowledge_base" / "parsed"
    kb_parsed.mkdir(parents=True)
    (kb_parsed / "chunks.jsonl").write_text("", encoding="utf-8")

    initial_yaml = """\
floor_name: "18F_Research_Lab"
scene_id: "floor_18f"
rooms:
  "1801":
    name: "具身智能实验室"
    zone: "east_wing"
    door_waypoint: { x: 1.0, y: 0.0, yaw: 0.0 }
    entry_anchor: { x: 1.5, y: 0.0, yaw: 0.0 }
    summary: "具身智能测试区"
devices: {}
routes: {}
"""
    (scenes_dir / "scene.yaml").write_text(initial_yaml, encoding="utf-8")
    (cfg_dir / "floor_scene_graph.yaml").write_text(initial_yaml, encoding="utf-8")
    (cfg_dir / "active_scene.yaml").write_text("active_scene_id: floor_18f\n", encoding="utf-8")

    from brain_server import app as brain_app
    from brain_server.rag_engine import GroundedRAGEngine

    rag = GroundedRAGEngine(
        chunks_path=kb_parsed / "chunks.jsonl",
        scene_graph_path=scenes_dir / "scene.yaml",
    )
    monkeypatch.setattr(brain_app, "PROJECT_ROOT", tmp_path)
    monkeypatch.setattr(brain_app.manager, "rag_engine", rag)
    for ad in brain_app.manager.adapters.values():
        monkeypatch.setattr(ad, "rag_engine", rag)

    # Before sync: 1801 has no devices -> grounded=False
    before = rag.build_grounded_answer("1801有什么设备？")
    assert before["grounded"] is False

    # Simulate Orin pushing updated 1801 box-annotated device via POST /v1/scene/sync (with 0 KB chunks!)
    updated_yaml = """\
floor_name: "18F_Research_Lab"
scene_id: "floor_18f"
rooms:
  "1801":
    name: "具身智能实验室"
    zone: "east_wing"
    door_waypoint: { x: 1.0, y: 0.0, yaw: 0.0 }
    entry_anchor: { x: 1.5, y: 0.0, yaw: 0.0 }
    summary: "具身智能测试区"
devices:
  dev_arm_1801:
    name: "蓝色六轴机械臂"
    room_id: "1801"
    aliases: ["机械臂", "blue arm"]
    pose: { x: 2.0, y: 0.5, yaw: 0.0 }
    footprint_bounds: [2.8, 0.2, 3.4, 0.8]
    arrival_tolerance_m: 0.45
routes: {}
"""
    client = TestClient(brain_app.app)
    res = client.post(
        "/v1/scene/sync",
        json={
            "scene_id": "floor_18f",
            "active_scene_id": "floor_18f",
            "scene_rev": "rev_1801_ok",
            "scene_yaml_text": updated_yaml,
        },
    )
    assert res.status_code == 200
    body = res.json()
    assert body["ok"] is True
    assert body["devices_count"] == 1

    # Query from corridor (room_id="") -> grounded=True and includes 蓝色六轴机械臂!
    after = rag.build_grounded_answer("1801有什么设备？", room_id="")
    assert after["grounded"] is True
    assert "蓝色六轴机械臂" in after["answer"]
    assert "蓝色六轴机械臂" in after["scene_context"]
    assert "blue arm" in rag.scene_graph.to_device_catalog_text()

    # Also test maybe_hot_reload detects scene.yaml modification directly on disk
    time.sleep(0.02)
    (scenes_dir / "scene.yaml").write_text(updated_yaml.replace("蓝色六轴机械臂", "灵巧手实验台"), encoding="utf-8")
    assert rag.maybe_hot_reload() is True
    after2 = rag.build_grounded_answer("1801有什么设备？")
    assert "灵巧手实验台" in after2["answer"]

    # Check deploy_to_x2.sh --preserve-poi skips deleting remote knowledge_base
    deploy_src = (ROOT / "scripts/deploy_to_x2.sh").read_text(encoding="utf-8")
    assert "keeping remote knowledge_base untouched" in deploy_src


def test_m0_2_speech_bound_gestures_stop_cleanly_without_nod() -> None:
    from agibot_x2_hal.aimdk_x2_hal import AimDKX2HAL

    hal = AimDKX2HAL(enable_gestures=True, enable_locomotion=True)
    hal._aimdk_bound = True
    hal._last_mc_ts = time.time()
    hal._mc_action_desc = "STAND_DEFAULT"
    hal._mc_motion_area = 3  # Physical area differs from requested 21..48!
    hal._mc_motion_player_state = 2
    hal._playback_active_until_mono = time.monotonic() + 6.0

    preset_cli = MagicMock()
    preset_cli.service_is_ready.return_value = True
    preset_fut: Future = Future()
    preset_cli.call_async.return_value = preset_fut
    hal._srvs["set_preset_motion"] = preset_cli
    hal._srvs["set_mc_action"] = MagicMock()
    hal._srv_types.update(SetMcAction=NS(Request=lambda **kw: NS(**kw)), SetMcPresetMotion=NS(Request=lambda **kw: NS(**kw)))
    hal._msg_types.update(
        RequestHeader=lambda **kw: NS(**kw),
        McActionCommand=lambda **kw: NS(**kw),
        McAction=lambda **kw: NS(**kw),
        McControlArea=lambda **kw: NS(**kw),
        McPresetMotion=lambda **kw: NS(**kw),
    )

    with patch.object(hal, "_call_service_async") as async_spy:
        # 1) Brain action_cue 'present_right_open' played as speech_bound=True (even if explicit=False)
        assert hal.play_gesture("present_right_open", force_interrupt=True, explicit=False, speech_bound=True) is True
        assert hal._auto_owner is not None
        assert hal._auto_owner["in_flight"] is True

        # 2) Speech ends BEFORE RPC callback populates task_id, then late RPC returns accepted:
        hal.stop_speaking()
        assert hal._auto_owner is None
        preset_fut.set_result(NS(state=NS(value=0), task_id=42))
        # _neutral_dispatch must have been called ONCE with STAND_DEFAULT(200), and NOT nod(3028)!
        async_spy.assert_called_once()
        assert preset_cli.call_async.call_count == 1

    # 3) Explicit manual gesture 'heart' remains unowned and untouched by stop_speaking()
    hal._last_gesture_ts = -1e9
    hal._srvs["set_preset_motion"] = preset_cli
    with patch.object(hal, "_settle_to_stand_for_gesture"), patch.object(hal, "_dispatch_preset_motion_rpc", return_value=True):
        assert hal.play_gesture("heart", explicit=True, speech_bound=False) is True
    with patch.object(hal, "_neutral_dispatch") as neu_spy:
        hal.stop_speaking()
        neu_spy.assert_not_called()


def test_m0_3_quadruped_leveling_tilted_reloc_and_dynamic_detour(tmp_path: Path) -> None:
    if not _has_module("PIL"):
        pytest.skip("PIL required")
    from agibot_x2_hal.aimdk_x2_hal import AimDKX2HAL
    from agibot_x2_hal.base_hal import Pose2D
    from tour_guide_bringup.prior_reloc import GlobalRelocIndex, relocalize_global_2d_3d
    from web_console.external_map_importer import import_external_map_archive
    from web_console.nav_planner import PersistentGridMap, plan_path_world

    # 1) Build tilted (1.8 deg) quadruped map + occ.npz with overhang obstacle at z=1.1m missed by dog's occ.npz
    xs = np.linspace(-6.0, 14.0, 41)
    ys = np.linspace(-4.0, 4.0, 17)
    floor_pts = np.array([[x, y, 0.032 * x - 0.55] for x in xs for y in ys], dtype=np.float32)
    wall_pts = np.array([[x, 3.8, 0.032 * x - 0.55 + z] for x in xs for z in (0.4, 0.9, 1.4)], dtype=np.float32)
    overhang_pts = np.array([[4.0, y, 0.032 * 4.0 - 0.55 + z] for y in np.linspace(-0.5, 0.5, 6) for z in (1.0, 1.2)], dtype=np.float32)
    cloud = np.vstack([floor_pts, wall_pts, overhang_pts])

    rows = [f"{p[0]:.3f} {p[1]:.3f} {p[2]:.3f}" for p in cloud]
    pcd_txt = (
        "# .PCD v0.7\nVERSION 0.7\nFIELDS x y z\nSIZE 4 4 4\nTYPE F F F\nCOUNT 1 1 1\n"
        f"WIDTH {len(rows)}\nHEIGHT 1\nPOINTS {len(rows)}\nDATA ascii\n" + "\n".join(rows) + "\n"
    )
    cells = np.zeros((40, 100), dtype=np.uint8)  # quadruped thinks center is 100% free!
    npz_buf = io.BytesIO()
    np.savez(npz_buf, cells=cells, origin=np.array([-6.0, -4.0]), res=np.array(0.20), plane=np.array([0.032, 0.0, -0.55]))

    zbuf = io.BytesIO()
    with zipfile.ZipFile(zbuf, "w") as zf:
        zf.writestr("dog/18f_dog.pcd", pcd_txt.encode("utf-8"))
        zf.writestr("dog/18f_dog.occ.npz", npz_buf.getvalue())

    maps_dir = tmp_path / "maps"
    imp = import_external_map_archive(zbuf.getvalue(), "dog.zip", maps_dir, humanoid_regrid=True, resolution=0.20)
    assert imp["success"] is True
    assert imp["reprojected_2d"] is True
    map_dir = maps_dir / imp["map_name"]
    meta = json.loads((map_dir / "meta.json").read_text(encoding="utf-8"))
    assert meta["leveled"] is True
    assert abs(meta["floor_z_m"]) < 0.05
    leveled_cloud = np.load(map_dir / "cloud.npy")
    assert abs(float(np.median(leveled_cloud[:, 2])) - 0.0) < 0.25

    # 2) Tilted GlobalRelocIndex handles unleveled tilted cloud too
    idx = GlobalRelocIndex(cloud, resolution=0.25)
    assert math.hypot(idx.ground_plane[0] - 0.032, idx.ground_plane[1]) < 0.01
    assert abs(idx.ground_z_at(10.0, 0.0) - (0.032 * 10.0 - 0.55)) < 0.08
    # Horizontal X2-style scan at x=2.0 should align onto tilted map via pre-tilt rotation
    scan = np.vstack([
        np.array([[x, y, -0.98] for x in np.linspace(-1.0, 4.0, 11) for y in np.linspace(-2.0, 2.0, 9)], dtype=np.float32),
        np.array([[x, 3.8, -0.98 + z] for x in np.linspace(-1.0, 4.0, 11) for z in (0.4, 0.9, 1.4)], dtype=np.float32),
    ])
    reloc_res = relocalize_global_2d_3d(
        scan, cloud, (2.0, 0.0, 0.43, 0.0), global_index=idx, full_map_fallback=False, local_xy_radius_m=1.2
    )
    assert reloc_res.inlier_ratio >= 0.55

    # 3) Dynamic obstacle injection + path follower replan detour
    gmap = PersistentGridMap(width_m=10.0, height_m=10.0, resolution=0.20, origin_x=-2.0, origin_y=-5.0, inflation_radius_m=0.40)
    gmap.observed.fill(True)
    p0 = plan_path_world(gmap, (0.0, 0.0), (5.0, 0.0))
    assert p0.success is True

    # Inject dynamic obstacle directly in front at (2.0, 0.0)
    obs_pts = np.array([[2.0, y] for y in np.linspace(-0.4, 0.4, 5)], dtype=np.float64)
    gmap.update_dynamic_obstacles(obs_pts, now_mono=time.monotonic(), ttl_s=5.0, robot_xy=(0.0, 0.0))
    p_detour = plan_path_world(gmap, (0.0, 0.0), (5.0, 0.0))
    assert p_detour.success is True
    assert any(abs(pt[1]) > 0.45 for pt in p_detour.path_world)  # Detours around (2.0, 0.0)!

    # Verify _run_path_follower triggers replan_fn when front obstacle blocks >1s
    hal = AimDKX2HAL(enable_locomotion=True, enable_gestures=False)
    hal._aimdk_bound = True
    hal._odom_source = "prior_reloc"
    hal._last_odom_ts = time.time()
    hal._current_pose = Pose2D(0.0, 0.0, 0.0)
    hal._mc_action_desc = "LOCOMOTION_DEFAULT"
    hal._mc_action_value = 300
    hal._last_mc_ts = time.time()
    hal._prepare_for_locomotion = lambda timeout_s=4.5: (True, "ok")  # type: ignore[method-assign]
    hal._disable_motion_input_source = lambda: None  # type: ignore[method-assign]
    hal._publish_velocity_cmd = lambda vx, vy, wz, seq=0: None  # type: ignore[method-assign]
    hal._publish_velocity_zero_burst = lambda n=1: None  # type: ignore[method-assign]

    replan_calls = []

    def fake_replan(cur_pose: Pose2D, target_pose: Pose2D, ctx: dict) -> list:
        replan_calls.append(ctx)
        # Move robot near goal in mock after detour accepted so follower finishes cleanly
        hal._current_pose = Pose2D(target_pose.x, target_pose.y, target_pose.yaw)
        return [[cur_pose.x, cur_pose.y], [1.0, 1.0], [target_pose.x, target_pose.y]]

    call_n = {"i": 0}

    def fake_safety(**kwargs):
        call_n["i"] += 1
        if call_n["i"] <= 10:
            return False, "front_obstacle_0.55m"
        return True, "ok"

    hal.check_motion_safety = fake_safety  # type: ignore[method-assign]
    with patch("agibot_x2_hal.hal_motion_mixin._hal_sleep", side_effect=lambda s: None):
        # Advance monotonic slightly across iterations so blocked_elapsed >= 1.0s triggers quickly
        mono_t = {"t": 100.0}

        def fake_mono():
            mono_t["t"] += 0.25
            return mono_t["t"]

        with patch("agibot_x2_hal.hal_motion_mixin.time.monotonic", side_effect=fake_mono):
            hal._run_path_follower(
                my_nav_epoch=hal._nav_epoch,
                target=Pose2D(5.0, 0.0, 0.0),
                path_points=[(0.0, 0.0), (5.0, 0.0)],
                max_speed_mps=0.3,
                align_final_yaw=False,
                replan_fn=fake_replan,
            )
    assert len(replan_calls) >= 1
    assert hal._nav_status.detour_count >= 1
    assert hal._nav_status.state == "ARRIVED"
