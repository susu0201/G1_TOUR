"""Unit tests for MID-360 front blind-cone NaN mask, D435i Z16 depth fusion, and 5090 gateway resilience."""
from __future__ import annotations

import math
from pathlib import Path
import sys
from unittest.mock import MagicMock

import numpy as np
import pytest
import requests
from scipy.spatial.transform import Rotation

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "ros2_ws" / "src" / "g1_tour_bridge"))
sys.path.insert(0, str(ROOT / "pc2_g1"))
sys.path.insert(0, str(ROOT / "services" / "web_console"))

from g1_d435i_depth import (  # noqa: E402
    depth_z16_to_d435_points,
    nominal_d435_intrinsics,
    pack_depth_udp,
    unpack_depth_udp,
)
from g1_tour_bridge.g1_kinematics import (  # noqa: E402
    PELVIS_GROUND_Z_M,
    T_LIVOX_D435_NOMINAL,
    T_PELVIS_D435_NOMINAL,
    T_PELVIS_LIVOX_NOMINAL,
    compute_front_obstacle_m,
    d435_points_to_base_obstacles_and_clear,
    obstacles_to_laserscan_ranges,
)
from web_console.server_gateway import create_gateway_app  # noqa: E402


def _synth_d435_depth_image(
    width: int = 424,
    height: int = 240,
    *,
    body_roll_deg: float = 0.0,
    body_pitch_deg: float = 0.0,
    box_obstacle: tuple[float, float, float, float, float] | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Synthesize a realistic Z16 depth image (mm) for G1 standing on z=0 floor with optional front obstacle.

    box_obstacle = (x_front, y_center, half_width_y, z_min, z_max) in gravity-leveled base_link (z=0 floor).
    Returns (depth_mm_u16, map_livox_4x4).
    """
    fx, fy, cx, cy = nominal_d435_intrinsics(width, height)
    # Construct 6-DoF tilted pelvis pose in map frame (z_floor = 0)
    t_map_pelvis = np.eye(4, dtype=np.float64)
    t_map_pelvis[:3, :3] = Rotation.from_euler(
        "xyz", (math.radians(body_roll_deg), math.radians(body_pitch_deg), 0.0)
    ).as_matrix()
    t_map_pelvis[:3, 3] = (0.0, 0.0, PELVIS_GROUND_Z_M)
    t_map_livox = t_map_pelvis @ T_PELVIS_LIVOX_NOMINAL
    t_map_d435 = t_map_livox @ T_LIVOX_D435_NOMINAL
    r_md = t_map_d435[:3, :3]
    p_md = t_map_d435[:3, 3]

    uu, vv = np.meshgrid(np.arange(width, dtype=np.float64), np.arange(height, dtype=np.float64))
    # Ray directions in ROS d435_link (+x fwd, +y left, +z up) per unit optical depth
    dx = np.ones_like(uu)
    dy = -(uu - cx) / fx
    dz = -(vv - cy) / fy
    dirs_d435 = np.stack([dx, dy, dz], axis=-1)  # (H, W, 3)
    dirs_map = np.einsum("ij,hwj->hwi", r_md, dirs_d435)

    # Intersect with floor z = 0: p_md[2] + t * dirs_map[..., 2] = 0
    z_opt = np.zeros((height, width), dtype=np.float64)
    down = dirs_map[..., 2] < -1e-4
    t_floor = np.where(down, -p_md[2] / np.where(down, dirs_map[..., 2], -1.0), 0.0)
    valid_floor = down & (t_floor >= 0.30) & (t_floor <= 4.10)
    z_opt[valid_floor] = t_floor[valid_floor]

    # Intersect with front vertical obstacle plane x = x_front if requested
    if box_obstacle is not None:
        ox, oy, hy, zmin, zmax = box_obstacle
        fwd = dirs_map[..., 0] > 1e-4
        t_box = np.where(fwd, (ox - p_md[0]) / np.where(fwd, dirs_map[..., 0], 1.0), 0.0)
        hit_y = p_md[1] + t_box * dirs_map[..., 1]
        hit_z = p_md[2] + t_box * dirs_map[..., 2]
        hit_box = (
            fwd
            & (t_box >= 0.30)
            & (t_box <= 4.00)
            & (np.abs(hit_y - oy) <= hy)
            & (hit_z >= zmin)
            & (hit_z <= zmax)
            & ((z_opt <= 0.0) | (t_box < z_opt))
        )
        z_opt[hit_box] = t_box[hit_box]

    depth_mm = np.clip(np.rint(z_opt * 1000.0), 0, 65535).astype(np.uint16)
    return depth_mm, t_map_livox


def test_blind_cone_nan_mask_prevents_self_erasure_and_allows_obstacle_overwrite():
    # Empty scan with +/-48 deg blind cone: front beams MUST be NaN (never +inf), side/rear MUST be +inf
    ranges = obstacles_to_laserscan_ranges(
        np.empty((0, 3), dtype=np.float32),
        num_beams=720,
        blind_front_half_angle_deg=48.0,
    )
    assert math.isnan(float(ranges[360]))  # 0 deg straight ahead
    assert math.isnan(float(ranges[360 + 80]))  # +40 deg inside blind cone
    assert math.isnan(float(ranges[360 - 80]))  # -40 deg inside blind cone
    assert math.isinf(float(ranges[180]))  # -90 deg side -> +inf clearing preserved
    assert math.isinf(float(ranges[540]))  # +90 deg side -> +inf clearing preserved
    assert math.isinf(float(ranges[0]))    # -180 deg rear -> +inf clearing preserved

    # Real obstacle cluster at (x=1.40, y=0.0) MUST overwrite NaN via np.fmin.at!
    obs = np.array(
        [[1.40, -0.02, 0.6], [1.40, 0.0, 0.6], [1.40, 0.02, 0.6], [1.41, 0.0, 0.8]],
        dtype=np.float32,
    )
    ranges_hit = obstacles_to_laserscan_ranges(
        obs,
        num_beams=720,
        min_support_pts=3,
        blind_front_half_angle_deg=48.0,
    )
    assert np.isfinite(ranges_hit[360])
    assert abs(float(ranges_hit[360]) - 1.40) < 0.03
    # Adjacent unoccupied beam still inside blind cone stays NaN
    assert math.isnan(float(ranges_hit[360 + 60]))


def test_d435i_empty_floor_with_walking_sway_produces_zero_false_obstacles_and_valid_clear():
    # Simulate strong +6 deg pitch / -4 deg roll torso sway while walking over empty flat floor
    depth_mm, map_livox = _synth_d435_depth_image(body_roll_deg=-4.0, body_pitch_deg=6.0, box_obstacle=None)
    # Inject an isolated 1-pixel flying-pixel spike at 0.8m to verify 2x2 filter rejects it
    depth_mm[100, 212] = 800

    pts_d435 = depth_z16_to_d435_points(depth_mm)
    assert len(pts_d435) > 200
    obs_d435, clear_ranges = d435_points_to_base_obstacles_and_clear(pts_d435, map_livox=map_livox)
    assert len(obs_d435) == 0, f"Floor leaked {len(obs_d435)} false obstacles under 6deg walking pitch sway!"
    assert compute_front_obstacle_m(obs_d435) is None
    # Front center beam must have verified clear floor range > 1.5m
    assert float(clear_ranges[360]) >= 1.5
    scan = obstacles_to_laserscan_ranges(
        obs_d435,
        num_beams=720,
        min_support_pts=3,
        blind_front_half_angle_deg=48.0,
        clear_ranges_override=clear_ranges,
    )
    # Center front beam is no longer NaN (verified clear space allows Nav2 to clear departed people)
    assert not math.isnan(float(scan[360]))
    assert float(scan[360]) >= 1.5


def test_d435i_detects_robot_straight_ahead_in_blind_cone_and_udp_roundtrip():
    # Another robot standing straight ahead at x=1.40m, width=0.60m, height=0.25..1.20m
    depth_mm, map_livox = _synth_d435_depth_image(
        body_roll_deg=2.0,
        body_pitch_deg=-3.0,
        box_obstacle=(1.40, 0.0, 0.30, 0.25, 1.20),
    )
    pts_d435 = depth_z16_to_d435_points(depth_mm)
    # Round-trip through UDP binary packet codec
    pkt = pack_depth_udp(pts_d435, 1234.5)
    assert len(pkt) < 20000
    unpacked = unpack_depth_udp(pkt)
    assert unpacked is not None
    stamp_s, pts_rt = unpacked
    assert abs(stamp_s - 1234.5) < 1e-6
    assert np.max(np.abs(pts_rt - pts_d435)) <= 0.0011

    obs_d435, clear_ranges = d435_points_to_base_obstacles_and_clear(pts_rt, map_livox=map_livox)
    assert len(obs_d435) >= 20
    front_m = compute_front_obstacle_m(obs_d435)
    assert front_m is not None
    assert abs(front_m - 1.40) < 0.06

    scan = obstacles_to_laserscan_ranges(
        obs_d435,
        num_beams=720,
        min_support_pts=3,
        blind_front_half_angle_deg=48.0,
        clear_ranges_override=clear_ranges,
    )
    assert np.isfinite(scan[360])
    assert abs(float(scan[360]) - 1.40) < 0.06


def test_gateway_survives_transient_timeouts_and_passes_control_commands_through(monkeypatch):
    app = create_gateway_app(
        robot_url="http://192.168.1.50:8090",
        enable_auto_discover=False,
    )
    # Patch the internal requests.Session used by the gateway via requests.Session.get / request
    call_state = {"status_mode": "ok", "cmd_calls": 0}

    def _fake_resp(code: int, payload: bytes, ctype: str = "application/json") -> MagicMock:
        r = MagicMock()
        r.status_code = code
        r.content = payload
        r.headers = {"Content-Type": ctype}
        r.json.return_value = {} if not payload.startswith(b"{") else __import__("json").loads(payload.decode())
        return r

    def _fake_get(self, url, *args, **kwargs):
        if url.endswith("/health"):
            return _fake_resp(200, b'{"healthy":true,"mode":"live_gpu_inference"}')
        if "192.168.1.50:8090" in url:
            if call_state["status_mode"] == "timeout":
                raise requests.ReadTimeout("simulated corridor jitter")
            return _fake_resp(200, b'{"state":"IDLE","localization_valid":true}')
        return _fake_resp(404, b"{}")

    def _fake_request(self, method, url, *args, **kwargs):
        if "192.168.1.50:8090/api/command" in url:
            call_state["cmd_calls"] += 1
            return _fake_resp(200, b'{"ok":true,"action":"pause"}')
        return _fake_get(self, url, *args, **kwargs)

    monkeypatch.setattr(requests.Session, "get", _fake_get)
    monkeypatch.setattr(requests.Session, "request", _fake_request)

    with app.test_client() as client:
        # 1. Warm online state & cache
        r0 = client.get("/api/status")
        assert r0.status_code == 200
        assert r0.get_json()["robot_online"] is True

        # 2. Simulate 1 transient timeout after TTL expiry -> must serve stale cache and STAY ONLINE!
        call_state["status_mode"] = "timeout"
        # Force cache expiry by waiting > 0.45s
        import time
        time.sleep(0.45)
        r1 = client.get("/api/status")
        assert r1.status_code == 200
        assert r1.get_json()["robot_online"] is True

        # 3. Simulate 3 consecutive timeouts (exceed threshold) -> offline, BUT control POST STILL passes through!
        for _ in range(3):
            time.sleep(0.45)
            client.get("/api/status")

        r_cmd = client.post("/api/command", json={"action": "pause"})
        assert call_state["cmd_calls"] == 1
        assert r_cmd.status_code == 200
        assert r_cmd.get_json()["ok"] is True
