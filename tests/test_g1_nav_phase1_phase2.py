"""Regression tests for G1 Navigation Phase 1 (MotionArbiter, safety synergy) & Phase 2 (zero-hardcode AS2, 2-layer TF)."""

from __future__ import annotations

import json
import math
from pathlib import Path
import sys

import numpy as np
import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
G1_BRIDGE_SRC = REPO_ROOT / "ros2_ws" / "src" / "g1_tour_bridge"
AS2_DIR = REPO_ROOT / "pc2_g1" / "as2"
if str(G1_BRIDGE_SRC) not in sys.path:
    sys.path.insert(0, str(G1_BRIDGE_SRC))

from g1_tour_bridge.g1_kinematics import (
    compute_rear_obstacle_m,
    map_livox_from_2d_pose,
    map_pelvis_from_map_livox,
)
from g1_tour_bridge.motion_arbiter import MotionArbiter
from web_console.g1_map_assets import (
    ensure_g1_map_assets,
    fit_ground_plane_from_points,
    inspect_g1_map_assets,
    write_pcd_xyz,
)


def test_motion_arbiter_exclusive_ownership_and_pause() -> None:
    arb = MotionArbiter()
    assert arb.current_kind() == "IDLE"
    assert not arb.is_any_active()

    # Goal 1 claims Stage-0 prealign
    t1 = arb.claim("NAV_PREALIGN", "goal_1")
    assert arb.is_active(t1)
    assert arb.is_nav_active()
    assert arb.is_micro_active()

    # Fast retarget: Goal 2 preempts Goal 1 atomically
    t2 = arb.claim("NAV_PREALIGN", "goal_2")
    assert t1.cancelled
    assert not arb.is_active(t1)
    # Preempted Goal 1 MUST NOT release Goal 2's ownership!
    assert arb.release(t1) is False
    assert arb.is_active(t2)

    # Transition Goal 2 from prealign -> Nav2 follow -> final align
    assert arb.transition(t2, "NAV_FOLLOW") is True
    assert arb.current_kind() == "NAV_FOLLOW"
    assert not arb.is_micro_active()
    assert arb.transition(t1, "NAV_FOLLOW") is False

    # Pause cancels current active motion immediately
    cancelled = arb.cancel_current("pause")
    assert cancelled is t2
    assert t2.cancelled
    assert not arb.is_active(t2)
    assert arb.current_kind() == "IDLE"
    assert arb.transition(t2, "NAV_FINAL_ALIGN") is False


def test_explicit_align_yaw_handles_zero_radians() -> None:
    try:
        from g1_tour_bridge.tour_bridge_node import G1TourBridgeNode
    except ImportError as exc:
        pytest.skip(f"rclpy not available in host python: {exc}")

    # Explicit align_yaw=True with yaw=0.0 MUST align to 0.0
    yaw, align = G1TourBridgeNode._resolve_pose_yaw({"yaw": 0.0, "align_yaw": True}, (0.0, 0.0), (2.0, 2.0))
    assert yaw == pytest.approx(0.0)
    assert align is True

    # Explicit align_yaw=False suppresses alignment even with nonzero yaw
    yaw2, align2 = G1TourBridgeNode._resolve_pose_yaw({"yaw": 1.5, "align_yaw": False}, (0.0, 0.0), (2.0, 2.0))
    assert yaw2 == pytest.approx(1.5)
    assert align2 is False

    # Legacy map-click without align_yaw key and yaw=0.0 defaults to travel heading without final spin
    yaw3, align3 = G1TourBridgeNode._resolve_pose_yaw({"yaw": 0.0}, (0.0, 0.0), (0.0, 3.0))
    assert yaw3 == pytest.approx(math.pi / 2.0, abs=1e-4)
    assert align3 is False


def test_two_layer_tf_composition_exact() -> None:
    try:
        from g1_tour_bridge.as2_localizer_node import _compute_map_to_odom_2d
    except ImportError as exc:
        pytest.skip(f"rclpy not available in host python: {exc}")

    # Arbitrary map pose after an atlas global snap vs smooth local odom pose
    mx, my, myaw = 5.25, -3.40, 1.82
    ox, oy, oyaw = 4.70, -2.95, 1.65
    tx, ty, dyaw = _compute_map_to_odom_2d(mx, my, myaw, ox, oy, oyaw)

    # Verify T_map_odom @ T_odom_base == T_map_base
    c, s = math.cos(dyaw), math.sin(dyaw)
    rx = tx + c * ox - s * oy
    ry = ty + s * ox + c * oy
    ryaw = math.atan2(math.sin(dyaw + oyaw), math.cos(dyaw + oyaw))
    assert rx == pytest.approx(mx, abs=1e-6)
    assert ry == pytest.approx(my, abs=1e-6)
    assert math.remainder(ryaw - myaw, math.tau) == pytest.approx(0.0, abs=1e-6)


def test_rear_obstacle_and_custom_ground_plane_kinematics() -> None:
    # Rear obstacle at x=-0.52m, y=0.05m, z=0.80m -> detected
    pts = np.array(
        [
            [-0.50, 0.00, 0.70],
            [-0.52, 0.05, 0.80],
            [-0.53, -0.05, 0.90],
            [-0.55, 0.10, 1.00],
            [-0.58, -0.10, 1.10],
            [-0.60, 0.00, 1.20],
            [0.50, 0.00, 0.80],  # front point, ignored
            [-0.50, 0.90, 0.80],  # side point, ignored
        ],
        dtype=np.float32,
    )
    rear_m = compute_rear_obstacle_m(pts)
    assert rear_m is not None
    assert 0.49 <= rear_m <= 0.56

    # Custom tilted ground plane: z = 0.02*x - 0.01*y + 0.30
    gp = (0.02, -0.01, 0.30)
    m = map_livox_from_2d_pose(10.0, -5.0, 0.5, ground_plane=gp)
    bx, by, bz, br, bp, byaw = map_pelvis_from_map_livox(m)
    expected_floor = gp[0] * 10.0 + gp[1] * (-5.0) + gp[2]
    assert bx == pytest.approx(10.0, abs=1e-4)
    assert by == pytest.approx(-5.0, abs=1e-4)
    assert bz == pytest.approx(expected_floor + 0.78, abs=1e-4)
    assert abs(br) < 1e-4 and abs(bp) < 1e-4
    assert byaw == pytest.approx(0.5, abs=1e-4)


def test_zero_hardcode_as2_meta_and_registration_on_new_map(tmp_path: Path) -> None:
    rng = np.random.default_rng(7)
    # Synthetic room shifted to arbitrary coordinates (x in [25, 35], y in [10, 18]) with custom tilted floor
    a_true, b_true, c_true = 0.015, -0.010, 0.40
    fx = rng.uniform(25.0, 35.0, 900)
    fy = rng.uniform(10.0, 18.0, 900)
    fz = a_true * fx + b_true * fy + c_true + rng.normal(0.0, 0.008, 900)
    floor = np.column_stack([fx, fy, fz])

    walls = []
    for x0 in (25.0, 35.0):
        wy = rng.uniform(10.0, 18.0, 400)
        wz = a_true * x0 + b_true * wy + c_true + rng.uniform(0.15, 2.3, 400)
        walls.append(np.column_stack([np.full(400, x0), wy, wz]))
    for y0 in (10.0, 18.0):
        wx = rng.uniform(25.0, 35.0, 400)
        wz = a_true * wx + b_true * y0 + c_true + rng.uniform(0.15, 2.3, 400)
        walls.append(np.column_stack([wx, np.full(400, y0), wz]))
    cloud = np.vstack([floor, *walls]).astype(np.float32)

    pa, pb, pc = fit_ground_plane_from_points(cloud)
    assert pa == pytest.approx(a_true, abs=0.005)
    assert pb == pytest.approx(b_true, abs=0.005)
    assert pc == pytest.approx(c_true, abs=0.05)

    map_dir = tmp_path / "custom_new_map"
    map_dir.mkdir()
    np.save(map_dir / "cloud.npy", cloud)
    (map_dir / "map.yaml").write_text("image: map.pgm\nresolution: 0.1\norigin: [24.0, 9.0, 0.0]\n", encoding="utf-8")
    (map_dir / "map.pgm").write_bytes(b"P5\n4 4\n255\n" + bytes([254] * 16))

    assets = ensure_g1_map_assets(map_dir, cloud)
    assert assets["as2_ready"] is True
    assert assets["has_as2_meta"] is True
    assert assets["planes_point_count"] > 500

    meta = json.loads((map_dir / "as2_meta.json").read_text(encoding="utf-8"))
    assert len(meta["ground_plane"]) == 3
    assert meta["bounds_min"][0] < 25.0 and meta["bounds_max"][0] > 35.0

    # Verify registration.prepare() works cleanly on this brand-new map without explore_1201_0551 SHA files!
    if str(AS2_DIR) not in sys.path:
        sys.path.insert(0, str(AS2_DIR))
    import registration as reg  # type: ignore

    reg.root = map_dir
    reg.prepare((map_dir / "map.pcd").read_bytes())
    assert reg.T is not None and reg.T.ndim == 3
    assert reg.N >= max(reg.size[0], reg.size[1]) + 140
