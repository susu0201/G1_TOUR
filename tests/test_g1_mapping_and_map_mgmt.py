"""Regression & offline end-to-end tests for Unitree G1 Online 3D Mapping & Map Management."""

from __future__ import annotations

import os
from pathlib import Path
import struct
import time

import numpy as np
import pytest

from web_console.g1_map_assets import (
    build_as2_planes,
    ensure_g1_map_assets,
    inspect_g1_map_assets,
    write_pcd_xyz,
)
from web_console.grid_costmap import encode_grayscale_png, project_points_to_grid
from web_console.map_editor import (
    FREE,
    OCCUPIED,
    get_map_detail,
    get_map_edit_grid,
    regrid_saved_map,
    save_edited_map,
)
from web_console.external_map_importer import import_external_map_archive
from web_console.slam_engines import (
    BAG_TOPIC_CATALOG,
    G1_BAG_TOPIC_CATALOG,
    SafeBagPlayer,
    SafeBagRecorder,
    SlamEngineManager,
    get_bag_topic_catalog,
)
from web_console.slam_monitor import G1_LIDAR_SPECS, LIDAR_SPECS, SlamMonitor


REAL_G1_BAG_ARCHIVE = Path("/home/swf/ROBOT/from_4090/robot_console_data/rosbags")
REAL_G1_BAG_DIR = REAL_G1_BAG_ARCHIVE / "2026-12-14" / "e4ce370703bb49e8ad90a77e3f4680f7" / "bag"


def _make_synthetic_room_cloud(n_wall: int = 800, n_floor: int = 600) -> np.ndarray:
    rng = np.random.default_rng(42)
    pts = []
    # Floor z=0
    pts.append(np.column_stack([rng.uniform(-4.0, 4.0, n_floor), rng.uniform(-3.0, 3.0, n_floor), rng.normal(0.0, 0.01, n_floor)]))
    # Four walls at x=+-4, y=+-3
    for x0 in (-4.0, 4.0):
        pts.append(np.column_stack([np.full(n_wall // 4, x0), rng.uniform(-3.0, 3.0, n_wall // 4), rng.uniform(0.05, 2.2, n_wall // 4)]))
    for y0 in (-3.0, 3.0):
        pts.append(np.column_stack([rng.uniform(-4.0, 4.0, n_wall // 4), np.full(n_wall // 4, y0), rng.uniform(0.05, 2.2, n_wall // 4)]))
    return np.vstack(pts).astype(np.float32)


def test_g1_slam_engine_and_topic_catalog(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.setenv("ROBOT_TYPE", "g1")
    cat = get_bag_topic_catalog()
    assert cat == G1_BAG_TOPIC_CATALOG
    topics = {item["topic"] for item in cat}
    assert "/utlidar/cloud_livox_mid360" in topics
    assert "/utlidar/imu_livox_mid360" in topics
    assert "/g1/imu_livox_mps2" in topics
    assert "/Odometry" in topics
    assert "/cloud_registered" in topics

    mode, resolved = SafeBagRecorder.resolve_topics(mode="all")
    assert mode == "all"
    assert "/utlidar/cloud_livox_mid360" in resolved

    mgr = SlamEngineManager(tmp_path)
    st = mgr.status(ros_attached=False)
    by_id = {e["id"]: e for e in st["engines"]}
    assert "MID-360" in by_id["fast_lio"]["label"]
    assert by_id["official"]["available"] is False

    mon = SlamMonitor(tmp_path)
    snap = mon.get_monitor_snapshot(bridge_mode="standalone")
    assert snap["lidar_specs"]["model"] == G1_LIDAR_SPECS["model"]
    mon.shutdown()

    # Verify X2 backward compatibility when ROBOT_TYPE is cleared
    monkeypatch.delenv("ROBOT_TYPE", raising=False)
    assert get_bag_topic_catalog() == BAG_TOPIC_CATALOG
    mon_x2 = SlamMonitor(tmp_path)
    assert mon_x2.get_monitor_snapshot()["lidar_specs"]["model"] == LIDAR_SPECS["model"]
    mon_x2.shutdown()


def test_g1_map_assets_pcd_planes_editor_regrid_import(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.setenv("ROBOT_TYPE", "g1")
    maps_dir = tmp_path / "maps"
    maps_dir.mkdir()

    # 1. Build a map via SlamMonitor.save_current_map
    mon = SlamMonitor(tmp_path)
    cloud = _make_synthetic_room_cloud()
    mon.clouds.ingest_xyz(cloud, frame_id="map", pose=(0.0, 0.0, 0.0), accumulate_map=True)
    res = mon.save_current_map("g1_unit_test_map", maps_dir)
    mon.shutdown()

    assert res["success"] is True
    m_dir = maps_dir / "g1_unit_test_map"
    assert (m_dir / "map.pcd").is_file()
    assert (m_dir / "planes").is_file()
    assert (m_dir / "map.pgm").is_file()
    assert (m_dir / "map.yaml").is_file()
    assert (m_dir / "cloud.npy").is_file()

    # Verify AS2 binary planes format: 28 bytes (<7f4) per point, unit normals, planarity in [0, 1]
    raw_planes = (m_dir / "planes").read_bytes()
    assert len(raw_planes) > 0 and len(raw_planes) % 28 == 0
    arr_planes = np.frombuffer(raw_planes, dtype="<f4").reshape(-1, 7)
    normals_norm = np.linalg.norm(arr_planes[:, 3:6], axis=1)
    assert np.allclose(normals_norm, 1.0, atol=1e-3)
    assert np.all((arr_planes[:, 6] >= -1e-5) & (arr_planes[:, 6] <= 1.0 + 1e-5))

    detail = get_map_detail(maps_dir, "g1_unit_test_map")
    assert detail["as2_ready"] is True
    assert detail["has_pcd"] is True
    assert detail["has_planes"] is True
    assert detail["planes_point_count"] == len(arr_planes)

    # 2. Edit 2D grid -> new version must inherit map.pcd + planes without touching source
    orig_bytes, w, h, _res_m, _ori = get_map_edit_grid(maps_dir, "g1_unit_test_map")
    edited = bytearray(orig_bytes)
    edited[0] = OCCUPIED if edited[0] != OCCUPIED else FREE
    edit_res = save_edited_map(
        maps_dir,
        "g1_unit_test_map",
        "g1_unit_test_map_ed",
        bytes(edited),
        encode_grayscale_png_fn=encode_grayscale_png,
    )
    assert edit_res["success"] is True
    ed_assets = inspect_g1_map_assets(maps_dir / "g1_unit_test_map_ed")
    assert ed_assets["as2_ready"] is True
    assert ed_assets["planes_point_count"] == len(arr_planes)

    # 3. 3D -> 2D Regrid -> new version must keep/rebuild map.pcd + planes
    regrid_res = regrid_saved_map(
        maps_dir,
        "g1_unit_test_map",
        "g1_unit_test_map_rg",
        res=0.10,
        obs_min=0.15,
        obs_max=1.85,
        project_fn=project_points_to_grid,
        encode_grayscale_png_fn=encode_grayscale_png,
    )
    assert regrid_res["success"] is True
    rg_assets = inspect_g1_map_assets(maps_dir / "g1_unit_test_map_rg")
    assert rg_assets["as2_ready"] is True

    # 4. External .pcd import -> must generate map.pcd + planes + 2D grid
    ext_pcd = tmp_path / "ext_room.pcd"
    write_pcd_xyz(ext_pcd, cloud)
    imp_res = import_external_map_archive(
        ext_pcd.read_bytes(),
        "ext_room.pcd",
        maps_dir,
        map_name="g1_ext_imported",
        humanoid_regrid=True,
    )
    assert imp_res["success"] is True
    imp_assets = inspect_g1_map_assets(maps_dir / "g1_ext_imported")
    assert imp_assets["as2_ready"] is True


@pytest.mark.skipif(not REAL_G1_BAG_DIR.is_dir(), reason="Archived real G1 rosbag not present")
def test_real_g1_rosbag_discovery_replay_and_save(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.setenv("ROBOT_TYPE", "g1")
    monkeypatch.setenv("G1_EXTRA_BAG_DIRS", str(REAL_G1_BAG_ARCHIVE))

    mon = SlamMonitor(tmp_path)
    try:
        bags = mon.bag_player.list_bags()
        assert any("2026-12-14_e4ce3707" == b["name"] for b in bags), f"Bags found: {[b['name'] for b in bags]}"

        start_res = mon.start_bag_playback("2026-12-14_e4ce3707", rate=8.0, loop=False, clear_cloud=True)
        assert start_res["success"] is True
        assert start_res["lidar_topic"] == "/unitree/slam_mapping/points"
        assert start_res["odom_topic"] == "/unitree/slam_mapping/odom"

        # Let isolated replay ingest real G1 MID-360 frames
        deadline = time.monotonic() + 5.0
        while time.monotonic() < deadline and mon.clouds._map.n < 800:
            time.sleep(0.1)
        mon.stop_bag_playback()

        assert mon.clouds._map.n >= 500, f"Expected real G1 points from replay, got {mon.clouds._map.n}"
        maps_dir = tmp_path / "maps"
        maps_dir.mkdir()
        save_res = mon.save_current_map("g1_real_bag_test", maps_dir)
        assert save_res["success"] is True
        assert save_res["map"]["as2_ready"] is True
        assert save_res["map"]["planes_point_count"] > 100
    finally:
        mon.shutdown()


def test_g1_sensor_bridge_helpers() -> None:
    try:
        from g1_tour_bridge.g1_sensor_bridge_node import make_velodyne_cloud2, normalize_imu_accel_mps2
        from builtin_interfaces.msg import Time as RosTime
    except ImportError as exc:
        pytest.skip(f"g1_tour_bridge/rclpy not available: {exc}")

    ax, ay, az = normalize_imu_accel_mps2(0.0, 0.0, 1.0)
    assert abs(az - 9.80665) < 1e-4
    ax2, ay2, az2 = normalize_imu_accel_mps2(0.0, 0.0, 9.81)
    assert abs(az2 - 9.81) < 1e-4

    pts = np.array([[1.0, 2.0, 0.5, -0.05], [1.5, 2.0, 0.5, 0.05]], dtype=np.float32)
    st = RosTime(sec=10, nanosec=500)
    msg = make_velodyne_cloud2(st, "livox_frame", pts)
    assert msg.width == 2
    assert msg.header.frame_id == "livox_frame"
    assert [f.name for f in msg.fields] == ["x", "y", "z", "intensity", "time", "ring"]
    # Second point time offset should be ~1e8 ns (0.1s)
    t0 = struct.unpack_from("<f", msg.data, 16)[0]
    t1 = struct.unpack_from("<f", msg.data, msg.point_step + 16)[0]
    assert t0 == pytest.approx(0.0, abs=1.0)
    assert t1 == pytest.approx(1e8, rel=1e-3)
