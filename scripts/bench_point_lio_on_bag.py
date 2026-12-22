#!/usr/bin/env python3
"""Offline IMU calibration, footstep-shock FFT, and Point-LIO vs FAST-LIO bag benchmark.

Works on both Agibot X2 Ultra bags and Unitree G1 / arbitrary humanoid rosbag2 recordings
without requiring a live robot.
"""
from __future__ import annotations

import argparse
import json
import math
import struct
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
from rclpy.serialization import deserialize_message
from rosidl_runtime_py.utilities import get_message
import rosbag2_py
from scipy.spatial.transform import Rotation


_STD_GRAVITY = 9.80665
_PREFERRED_IMU_TOPICS = (
    "/aima/hal/imu/chest/state",
    "/imu/data",
    "/livox/imu",
    "/utlidar/imu",
)
_PREFERRED_CLOUD_TOPICS = (
    "/cloud_registered",
    "/iv_points",
    "/rslidar_points",
    "/livox/lidar",
    "/utlidar/cloud",
    "/points_raw",
)
_PREFERRED_ODOM_TOPICS = (
    "/Odometry",
    "/aft_mapped_to_init",
    "/point_lio/odom",
)


def _open_bag(bag_path: Path) -> Tuple[rosbag2_py.SequentialReader, Dict[str, str]]:
    reader = rosbag2_py.SequentialReader()
    storage_opts = rosbag2_py.StorageOptions(uri=str(bag_path), storage_id="sqlite3")
    conv_opts = rosbag2_py.ConverterOptions(
        input_serialization_format="cdr",
        output_serialization_format="cdr",
    )
    reader.open(storage_opts, conv_opts)
    topic_types = {t.name: t.type for t in reader.get_all_topics_and_types()}
    return reader, topic_types


def _pick_topic(
    topic_types: Dict[str, str],
    explicit: Optional[str],
    preferred: Sequence[str],
    expected_msg_type: str,
) -> Optional[str]:
    if explicit:
        return explicit if explicit in topic_types else None
    for candidate in preferred:
        if candidate in topic_types and topic_types[candidate] == expected_msg_type:
            return candidate
    for name, msg_type in sorted(topic_types.items()):
        if msg_type == expected_msg_type:
            return name
    return None


def _extract_xyz_points(msg: Any, max_points: int = 80000) -> np.ndarray:
    offsets = {f.name: (int(f.offset), int(f.datatype)) for f in msg.fields}
    if not {"x", "y", "z"}.issubset(offsets):
        return np.empty((0, 3), dtype=np.float32)
    step = int(msg.point_step)
    raw = bytes(msg.data)
    total = min(int(msg.width) * max(1, int(msg.height)), len(raw) // max(1, step))
    stride = max(1, total // max_points) if total > max_points else 1
    ox, oy, oz = offsets["x"][0], offsets["y"][0], offsets["z"][0]
    pts: List[Tuple[float, float, float]] = []
    for idx in range(0, total, stride):
        base = idx * step
        x = struct.unpack_from("<f", raw, base + ox)[0]
        y = struct.unpack_from("<f", raw, base + oy)[0]
        z = struct.unpack_from("<f", raw, base + oz)[0]
        if math.isfinite(x) and math.isfinite(y) and math.isfinite(z):
            pts.append((x, y, z))
    return np.asarray(pts, dtype=np.float64) if pts else np.empty((0, 3), dtype=np.float64)


def _fit_ground_plane_normal(points: np.ndarray) -> Optional[Tuple[np.ndarray, float, int]]:
    """Estimate lowest walkable ground plane normal via RANSAC + SVD refinement."""
    if len(points) < 200:
        return None
    dist_xy = np.hypot(points[:, 0], points[:, 1])
    mask = (dist_xy >= 1.2) & (dist_xy <= 14.0) & (points[:, 2] >= -2.5) & (points[:, 2] <= 0.6)
    cand = points[mask]
    if len(cand) < 120:
        return None
    z_low = np.percentile(cand[:, 2], 4)
    z_high = np.percentile(cand[:, 2], 42)
    band = cand[(cand[:, 2] >= z_low - 0.08) & (cand[:, 2] <= min(z_high + 0.12, z_low + 0.45))]
    if len(band) < 80:
        band = cand
    rng = np.random.default_rng(42)
    best_inliers = np.zeros(len(band), dtype=bool)
    n_pts = len(band)
    for _ in range(180):
        idx = rng.choice(n_pts, size=3, replace=False)
        p0, p1, p2 = band[idx[0]], band[idx[1]], band[idx[2]]
        normal = np.cross(p1 - p0, p2 - p0)
        norm = float(np.linalg.norm(normal))
        if norm < 1e-6:
            continue
        normal /= norm
        if abs(normal[2]) < 0.8:
            continue
        if normal[2] < 0.0:
            normal = -normal
        dists = np.abs((band - p0) @ normal)
        inliers = dists < 0.04
        if int(inliers.sum()) > int(best_inliers.sum()):
            best_inliers = inliers
    if int(best_inliers.sum()) < 50:
        return None
    inlier_pts = band[best_inliers]
    centroid = inlier_pts.mean(axis=0)
    _, _, vt = np.linalg.svd(inlier_pts - centroid, full_matrices=False)
    normal = vt[-1]
    if normal[2] < 0.0:
        normal = -normal
    normal /= max(1e-9, float(np.linalg.norm(normal)))
    resid_std = float(np.std((inlier_pts - centroid) @ normal))
    return normal, resid_std, int(best_inliers.sum())


def analyze_bag_calibration(
    bag_path: Path,
    imu_topic: Optional[str] = None,
    lidar_topic: Optional[str] = None,
    odom_topic: Optional[str] = None,
) -> Dict[str, Any]:
    reader, topic_types = _open_bag(bag_path)
    imu_name = _pick_topic(topic_types, imu_topic, _PREFERRED_IMU_TOPICS, "sensor_msgs/msg/Imu")
    cloud_name = _pick_topic(topic_types, lidar_topic, _PREFERRED_CLOUD_TOPICS, "sensor_msgs/msg/PointCloud2")
    odom_name = _pick_topic(topic_types, odom_topic, _PREFERRED_ODOM_TOPICS, "nav_msgs/msg/Odometry")

    wanted = {t for t in (imu_name, cloud_name, odom_name) if t}
    if not wanted:
        raise RuntimeError(f"No IMU/PointCloud2/Odometry topics found in {bag_path}")

    imu_cls = get_message("sensor_msgs/msg/Imu") if imu_name else None
    cloud_cls = get_message("sensor_msgs/msg/PointCloud2") if cloud_name else None
    odom_cls = get_message("nav_msgs/msg/Odometry") if odom_name else None

    imu_ts: List[float] = []
    imu_acc: List[List[float]] = []
    imu_gyr: List[List[float]] = []
    early_cloud_pts: List[np.ndarray] = []
    odom_ts: List[float] = []
    odom_xyz: List[List[float]] = []
    odom_quats: List[List[float]] = []

    while reader.has_next():
        topic, data, stamp_ns = reader.read_next()
        if topic not in wanted:
            continue
        t_sec = float(stamp_ns) * 1e-9
        if topic == imu_name and imu_cls is not None:
            msg = deserialize_message(data, imu_cls)
            imu_ts.append(t_sec)
            imu_acc.append([msg.linear_acceleration.x, msg.linear_acceleration.y, msg.linear_acceleration.z])
            imu_gyr.append([msg.angular_velocity.x, msg.angular_velocity.y, msg.angular_velocity.z])
        elif topic == cloud_name and cloud_cls is not None and len(early_cloud_pts) < 6:
            msg = deserialize_message(data, cloud_cls)
            pts = _extract_xyz_points(msg, max_points=30000)
            if len(pts):
                early_cloud_pts.append(pts)
        elif topic == odom_name and odom_cls is not None:
            msg = deserialize_message(data, odom_cls)
            p = msg.pose.pose.position
            q = msg.pose.pose.orientation
            odom_ts.append(t_sec)
            odom_xyz.append([p.x, p.y, p.z])
            odom_quats.append([q.x, q.y, q.z, q.w])

    result: Dict[str, Any] = {
        "bag": str(bag_path),
        "topics": {
            "imu": imu_name,
            "cloud": cloud_name,
            "odom": odom_name,
        },
    }

    g_vec_norm: Optional[np.ndarray] = None
    if len(imu_ts) >= 20:
        ts_arr = np.asarray(imu_ts, dtype=np.float64)
        acc_arr = np.asarray(imu_acc, dtype=np.float64)
        gyr_arr = np.asarray(imu_gyr, dtype=np.float64)
        dt = np.diff(ts_arr)
        valid_dt = dt[(dt > 1e-4) & (dt < 0.5)]
        sample_hz = float(1.0 / np.median(valid_dt)) if len(valid_dt) else 0.0

        # Find quietest 1-second windows using gyro norm.
        gyr_norm = np.linalg.norm(gyr_arr, axis=1)
        acc_norm = np.linalg.norm(acc_arr, axis=1)
        win = max(10, min(len(gyr_norm) // 5, int(round(max(20.0, sample_hz)))))
        kernel = np.ones(win, dtype=np.float64) / float(win)
        smooth_gyr = np.convolve(gyr_norm, kernel, mode="same")
        static_thresh = min(0.08, float(np.percentile(smooth_gyr, 10)) + 0.025)
        static_mask = smooth_gyr <= static_thresh
        if int(static_mask.sum()) < max(10, win // 2):
            order = np.argsort(smooth_gyr)
            static_mask = np.zeros_like(smooth_gyr, dtype=bool)
            static_mask[order[: max(20, min(len(order), win * 3))]] = True

        static_acc = acc_arr[static_mask]
        static_gyr = gyr_arr[static_mask]
        g_mean = static_acc.mean(axis=0)
        g_mag = float(np.linalg.norm(g_mean))
        g_vec_norm = g_mean / max(1e-9, g_mag)
        gyr_bias = static_gyr.mean(axis=0)

        # Walking vertical-acceleration FFT on uniformly resampled series.
        t0, t1 = float(ts_arr[0]), float(ts_arr[-1])
        uniform_hz = min(200.0, max(50.0, round(sample_hz)))
        t_grid = np.arange(t0, t1, 1.0 / uniform_hz)
        a_vert = acc_arr @ g_vec_norm
        a_vert_grid = np.interp(t_grid, ts_arr, a_vert) - g_mag
        n_fft = len(a_vert_grid)
        fft_mag = np.abs(np.fft.rfft(a_vert_grid * np.hanning(max(1, n_fft))))
        freqs = np.fft.rfftfreq(max(1, n_fft), d=1.0 / uniform_hz)

        walk_band = (freqs >= 1.5) & (freqs <= 4.0)
        harm_band = (freqs > 4.0) & (freqs <= 7.0)
        high_band = freqs > 15.0
        total_power = float(np.sum(fft_mag ** 2)) + 1e-12
        walk_peak_hz = float(freqs[walk_band][np.argmax(fft_mag[walk_band])]) if np.any(walk_band) else 0.0
        harm_peak_hz = float(freqs[harm_band][np.argmax(fft_mag[harm_band])]) if np.any(harm_band) else 0.0
        high_energy_pct = 100.0 * float(np.sum(fft_mag[high_band] ** 2)) / total_power if np.any(high_band) else 0.0

        imu_tilt_from_z_deg = float(math.degrees(math.acos(max(-1.0, min(1.0, float(g_vec_norm[2]))))))
        result["imu"] = {
            "samples": int(len(ts_arr)),
            "duration_s": round(t1 - t0, 2),
            "sample_hz": round(sample_hz, 2),
            "static_samples": int(static_mask.sum()),
            "static_gravity_mean": [round(float(v), 5) for v in g_mean],
            "static_gravity_mag_mps2": round(g_mag, 5),
            "gravity_scale_err_pct": round(100.0 * (g_mag - _STD_GRAVITY) / _STD_GRAVITY, 3),
            "imu_tilt_vs_z_deg": round(imu_tilt_from_z_deg, 3),
            "static_gyro_bias_rad_s": [round(float(v), 5) for v in gyr_bias],
            "static_gyro_bias_deg_s": [round(float(math.degrees(v)), 3) for v in gyr_bias],
            "max_accel_mps2": round(float(np.max(acc_norm)), 3),
            "p99_accel_mps2": round(float(np.percentile(acc_norm, 99)), 3),
            "max_gyro_rad_s": round(float(np.max(gyr_norm)), 3),
            "walking_fft": {
                "stride_peak_hz": round(walk_peak_hz, 3),
                "harmonic_peak_hz": round(harm_peak_hz, 3),
                "above_15hz_energy_pct": round(high_energy_pct, 2),
            },
        }

    if early_cloud_pts:
        merged = np.vstack(early_cloud_pts)
        ground = _fit_ground_plane_normal(merged)
        if ground is not None:
            normal, resid_std, inliers = ground
            lidar_tilt_deg = float(math.degrees(math.acos(max(-1.0, min(1.0, float(normal[2]))))))
            misalign_deg: Optional[float] = None
            extrinsic_tag: Optional[str] = None
            if g_vec_norm is not None:
                g_cmp = g_vec_norm
                imu_tilt_deg = float(result.get("imu", {}).get("imu_tilt_vs_z_deg", 0.0))
                if imu_name and "lidar_chest" in imu_name and lidar_tilt_deg < 5.0 and imu_tilt_deg > 60.0:
                    # X2 chest E1R IMU +X points upward while /cloud_registered is already in Z-up base frame.
                    g_cmp = Rotation.from_euler("y", -1.5229, degrees=False).apply(g_vec_norm)
                    extrinsic_tag = "x2_chest_lidar_pitch_-1.5229rad"
                cos_val = float(np.clip(np.dot(normal, g_cmp), -1.0, 1.0))
                misalign_deg = float(math.degrees(math.acos(cos_val)))
            result["lidar_floor"] = {
                "frames_used": len(early_cloud_pts),
                "inliers": inliers,
                "normal": [round(float(v), 5) for v in normal],
                "plane_residual_std_m": round(resid_std, 4),
                "lidar_tilt_vs_z_deg": round(lidar_tilt_deg, 3),
                "imu_extrinsic_applied": extrinsic_tag,
                "imu_gravity_vs_lidar_floor_deg": round(misalign_deg, 3) if misalign_deg is not None else None,
            }

    if len(odom_xyz) >= 2:
        pts = np.asarray(odom_xyz, dtype=np.float64)
        diffs = np.diff(pts, axis=0)
        path_len = float(np.sum(np.linalg.norm(diffs, axis=1)))
        rots = Rotation.from_quat(np.asarray(odom_quats, dtype=np.float64))
        yaws = np.unwrap(rots.as_euler("xyz", degrees=False)[:, 2])
        cum_yaw_deg = float(math.degrees(np.sum(np.abs(np.diff(yaws)))))
        result["odom"] = {
            "samples": int(len(pts)),
            "path_length_m": round(path_len, 2),
            "z_span_m": round(float(np.max(pts[:, 2]) - np.min(pts[:, 2])), 4),
            "end_to_start_xyz_m": [round(float(v), 4) for v in (pts[-1] - pts[0])],
            "cumulative_abs_yaw_deg": round(cum_yaw_deg, 2),
            "full_rotations": round(cum_yaw_deg / 360.0, 2),
        }

    # Diagnosis summary
    recs: List[str] = []
    imu_info = result.get("imu", {})
    if imu_info:
        bias_max_deg = max(abs(x) for x in imu_info.get("static_gyro_bias_deg_s", [0.0]))
        if bias_max_deg > 0.35:
            recs.append(
                f"Gyro static bias peak={bias_max_deg:.2f} deg/s -> keep IMU static >=3s before walking; enable online bias estimation & set gyr_cov >= 0.35."
            )
        if imu_info.get("max_accel_mps2", 0.0) > 22.0 or imu_info.get("walking_fft", {}).get("above_15hz_energy_pct", 0.0) > 10.0:
            recs.append(
                "Strong footstep shock (>2.2g & high >15Hz energy) -> raise FAST-LIO acc_cov=1.0 / Point-LIO point-wise IMU update & acc_cov=1.2; run post-mapping Submap+Open3D PGO."
            )
    floor_info = result.get("lidar_floor", {})
    if floor_info and (floor_info.get("imu_gravity_vs_lidar_floor_deg") or 0.0) < 1.0:
        recs.append(
            f"IMU gravity vs LiDAR floor misalignment is small ({floor_info['imu_gravity_vs_lidar_floor_deg']:.3f} deg) -> extrinsic rotation calibration is accurate; Z drift is dynamic footstep vibration + pitch/roll coupling."
        )
    result["recommendations"] = recs
    return result


def _load_odom_series(bag_path: Path, odom_topic: Optional[str]) -> Tuple[np.ndarray, np.ndarray, np.ndarray, str]:
    reader, topic_types = _open_bag(bag_path)
    topic = _pick_topic(topic_types, odom_topic, _PREFERRED_ODOM_TOPICS, "nav_msgs/msg/Odometry")
    if not topic:
        raise RuntimeError(f"No Odometry topic found in {bag_path}")
    cls = get_message("nav_msgs/msg/Odometry")
    ts: List[float] = []
    xyz: List[List[float]] = []
    quats: List[List[float]] = []
    while reader.has_next():
        t_name, data, stamp_ns = reader.read_next()
        if t_name != topic:
            continue
        msg = deserialize_message(data, cls)
        p = msg.pose.pose.position
        q = msg.pose.pose.orientation
        ts.append(float(stamp_ns) * 1e-9)
        xyz.append([p.x, p.y, p.z])
        quats.append([q.x, q.y, q.z, q.w])
    return np.asarray(ts), np.asarray(xyz), np.asarray(quats), topic


def compare_odom_bags(
    bag_a: Path,
    bag_b: Path,
    odom_a: Optional[str] = None,
    odom_b: Optional[str] = None,
) -> Dict[str, Any]:
    ts_a, xyz_a, quat_a, topic_a = _load_odom_series(bag_a, odom_a)
    ts_b, xyz_b, quat_b, topic_b = _load_odom_series(bag_b, odom_b)

    def _stats(ts: np.ndarray, xyz: np.ndarray, quat: np.ndarray, label: str) -> Dict[str, Any]:
        diffs = np.diff(xyz, axis=0)
        yaws = np.unwrap(Rotation.from_quat(quat).as_euler("xyz", degrees=False)[:, 2])
        return {
            "topic": label,
            "samples": int(len(ts)),
            "duration_s": round(float(ts[-1] - ts[0]), 2),
            "path_length_m": round(float(np.sum(np.linalg.norm(diffs, axis=1))), 2),
            "z_span_m": round(float(np.max(xyz[:, 2]) - np.min(xyz[:, 2])), 4),
            "loop_closure_err_m": round(float(np.linalg.norm(xyz[-1] - xyz[0])), 4),
            "cum_abs_yaw_deg": round(float(math.degrees(np.sum(np.abs(np.diff(yaws))))), 2),
        }

    out: Dict[str, Any] = {
        "bag_a": _stats(ts_a, xyz_a, quat_a, topic_a),
        "bag_b": _stats(ts_b, xyz_b, quat_b, topic_b),
    }

    # Timestamp-aligned trajectory difference if time ranges overlap.
    t_start = max(float(ts_a[0]), float(ts_b[0]))
    t_end = min(float(ts_a[-1]), float(ts_b[-1]))
    if t_end - t_start > 2.0:
        t_grid = np.linspace(t_start, t_end, num=min(2000, max(50, int((t_end - t_start) * 10))))
        pa = np.column_stack([np.interp(t_grid, ts_a, xyz_a[:, i]) for i in range(3)])
        pb = np.column_stack([np.interp(t_grid, ts_b, xyz_b[:, i]) for i in range(3)])
        delta = np.linalg.norm(pa - pb, axis=1)
        out["aligned_diff"] = {
            "overlap_s": round(t_end - t_start, 2),
            "rmse_m": round(float(np.sqrt(np.mean(delta ** 2))), 4),
            "p95_m": round(float(np.percentile(delta, 95)), 4),
            "max_m": round(float(np.max(delta)), 4),
        }
    return out


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        description="Analyze humanoid bag IMU/LiDAR calibration & compare FAST-LIO vs Point-LIO odometry."
    )
    parser.add_argument("--check-calib", type=Path, help="Bag directory to audit IMU calibration & walking vibration")
    parser.add_argument("--compare-odoms", nargs=2, type=Path, metavar=("BAG_A", "BAG_B"), help="Compare two odom bags")
    parser.add_argument("--imu-topic", default=None)
    parser.add_argument("--lidar-topic", default=None)
    parser.add_argument("--odom-topic", default=None)
    parser.add_argument("--odom-a", default=None)
    parser.add_argument("--odom-b", default=None)
    args = parser.parse_args(argv)

    if not args.check_calib and not args.compare_odoms:
        parser.print_help()
        return 2

    output: Dict[str, Any] = {}
    if args.check_calib:
        output["calib_report"] = analyze_bag_calibration(
            args.check_calib,
            imu_topic=args.imu_topic,
            lidar_topic=args.lidar_topic,
            odom_topic=args.odom_topic,
        )
    if args.compare_odoms:
        output["odom_comparison"] = compare_odom_bags(
            args.compare_odoms[0],
            args.compare_odoms[1],
            odom_a=args.odom_a,
            odom_b=args.odom_b,
        )
    print(json.dumps(output, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
