#!/usr/bin/env python3
"""Offline 4090-only FAST-LIO scan/keyframe loop refinement. Never plays a bag on the robot."""
from __future__ import annotations

import argparse
from dataclasses import dataclass
import json
import math
import os
from pathlib import Path
import shutil
import signal
import subprocess
import tempfile
import time

import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.linalg import lsqr
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation, Slerp

from tour_guide_bringup.prior_reloc import trimmed_icp_se3, voxel_downsample
from web_console.cloud_store import (
    CHEST_LIDAR_GROUND_Z_M,
    cloud_xyz,
    normalize_fastlio_floor_z,
    prune_ghost_points_against_2d_grid,
    transform_chest_lidar_to_base,
)
from web_console.grid_costmap import project_points_to_grid_with_array
from web_console.map_editor import classify_grayscale_to_trinary, write_map_yaml, write_pgm_l

SCAN = "/cloud_registered"
ODOM = "/Odometry"
OFFICIAL_ODOM = "/slam/mapping/odometry"
LIDAR = "/aima/hal/sensor/lidar_chest_front/lidar_pointcloud"
IMU = "/aima/hal/sensor/lidar_chest_front/imu"


@dataclass
class Keyframe:
    stamp: float
    pose: np.ndarray
    local_points: np.ndarray


def transform(points: np.ndarray, pose: np.ndarray) -> np.ndarray:
    return points @ pose[:3, :3].T + pose[:3, 3]


def pose_msg_to_matrix(pose) -> np.ndarray:
    p, q = pose.position, pose.orientation
    result = np.eye(4)
    result[:3, :3] = Rotation.from_quat([q.x, q.y, q.z, q.w]).as_matrix()
    result[:3, 3] = [p.x, p.y, p.z]
    return result


def read_bag(bag: Path, topics: tuple[str, ...]):
    import rosbag2_py
    from rclpy.serialization import deserialize_message
    from rosidl_runtime_py.utilities import get_message
    import yaml

    metadata = yaml.safe_load((bag / "metadata.yaml").read_text())["rosbag2_bagfile_information"]
    reader = rosbag2_py.SequentialReader()
    reader.open(rosbag2_py.StorageOptions(uri=str(bag), storage_id=metadata["storage_identifier"]),
                rosbag2_py.ConverterOptions("", ""))
    available = {t.name: t.type for t in reader.get_all_topics_and_types()}
    if not set(topics) <= available.keys():
        raise ValueError(f"Required ROS 2 topics not in {bag}: {sorted(set(topics) - available.keys())}")
    classes = {t: get_message(available[t]) for t in topics}
    reader.set_filter(rosbag2_py.StorageFilter(topics=list(topics)))
    while reader.has_next():
        topic, data, received = reader.read_next()
        msg = deserialize_message(data, classes[topic])
        stamp = msg.header.stamp.sec + msg.header.stamp.nanosec * 1e-9
        yield topic, stamp or received * 1e-9, msg


def detect_bag_mode(
    bag_or_topics: Path | set[str],
    *,
    scan_topic: str = SCAN,
    odom_topic: str = ODOM,
) -> tuple[str, str, str, bool]:
    """Detect whether a ROS2 bag contains FAST-LIO2, Official SLAM, or raw LiDAR+IMU replay inputs."""
    if isinstance(bag_or_topics, set):
        topics = bag_or_topics
    else:
        import yaml

        bag = Path(bag_or_topics)
        metadata = yaml.safe_load((bag / "metadata.yaml").read_text())["rosbag2_bagfile_information"]
        topics = {
            t["topic_metadata"]["name"]
            for t in metadata["topics_with_message_count"]
            if t["message_count"]
        }
    if {scan_topic, odom_topic} <= topics:
        if scan_topic == LIDAR or odom_topic == OFFICIAL_ODOM:
            return ("official_slam", scan_topic, odom_topic, False)
        return ("fast_lio", scan_topic, odom_topic, False)
    if {SCAN, ODOM} <= topics:
        return ("fast_lio", SCAN, ODOM, False)
    if {LIDAR, OFFICIAL_ODOM} <= topics:
        return ("official_slam", LIDAR, OFFICIAL_ODOM, False)
    if {LIDAR, IMU} <= topics:
        return ("fast_lio_replay", SCAN, ODOM, True)
    raise ValueError(
        "Bag lacks synchronized registered scans/odometry, Official SLAM (/slam/mapping/odometry + chest LiDAR), and raw E1R + IMU replay inputs"
    )


def read_keyframes(bag: Path, scan_topic: str, odom_topic: str) -> list[Keyframe]:
    odometry = {stamp: pose_msg_to_matrix(msg.pose.pose) for _, stamp, msg in read_bag(bag, (odom_topic,))}
    if len(odometry) < 3:
        raise ValueError(f"Insufficient odometry on {odom_topic} to synchronize scans")
    stamps = np.array(sorted(odometry))
    poses = np.stack([odometry[t] for t in stamps])
    slerp = Slerp(stamps, Rotation.from_matrix(poses[:, :3, :3]))
    output: list[Keyframe] = []
    frames: list[np.ndarray] = []
    anchor = None
    for _, stamp, msg in read_bag(bag, (scan_topic,)):
        i = int(np.searchsorted(stamps, stamp))
        if stamp < stamps[0] or stamp > stamps[-1]:
            continue
        i = max(1, min(i, len(stamps) - 1))
        gap = stamps[i] - stamps[i - 1]
        nearest = min((i - 1, i), key=lambda k: abs(stamp - stamps[k]))
        if gap > 0.24 and abs(stamps[nearest] - stamp) > 0.03:
            continue
        xyz = cloud_xyz(msg)
        if xyz is None or len(xyz) < 50:
            continue
        if gap > 0.24:
            pose = poses[nearest]
        else:
            pose = np.eye(4)
            pose[:3, :3] = slerp(stamp).as_matrix()
            pose[:3, 3] = [np.interp(stamp, stamps[i - 1:i + 1], poses[i - 1:i + 1, j, 3]) for j in range(3)]
        frame_norm = msg.header.frame_id.lstrip("/")
        if frame_norm not in ("odom", "map", "camera_init", "world"):
            if scan_topic != LIDAR and "lidar_chest" not in frame_norm:
                raise ValueError(f"{scan_topic} is neither a registered world-frame cloud nor chest LiDAR ({msg.header.frame_id})")
            base_sensor = transform_chest_lidar_to_base(xyz).astype(np.float32, copy=False)
            base_sensor[:, 2] -= float(CHEST_LIDAR_GROUND_Z_M)
            xyz = transform(base_sensor, pose)
        delta_pts = xyz - pose[:3, 3]
        radius2 = np.sum(delta_pts[:, :2] ** 2, axis=1)
        xyz = xyz[(radius2 > 0.38 ** 2) & (radius2 < 12.0 ** 2)]
        if len(xyz) < 50:
            continue
        delta = None if anchor is None else np.linalg.inv(anchor[1]) @ pose
        if delta is not None and (np.linalg.norm(delta[:2, 3]) > 0.55 or
                                  abs(math.atan2(delta[1, 0], delta[0, 0])) > math.radians(22) or
                                  stamp - anchor[0] > 4.0):
            output.append(Keyframe(*anchor, voxel_downsample(np.vstack(frames), 0.06)))
            frames.clear()
            anchor = None
        if anchor is None:
            anchor = (stamp, pose)
        frames.append(transform(voxel_downsample(xyz, 0.08), np.linalg.inv(anchor[1])))
    if anchor and frames:
        output.append(Keyframe(*anchor, voxel_downsample(np.vstack(frames), 0.06)))
    if len(output) < 5:
        raise ValueError(f"Only {len(output)} valid scan/odom keyframes; check frame IDs, replay, and clock sync")
    return output


def build_submap_at(
    frames: list[Keyframe],
    cum: np.ndarray,
    idx: int,
    *,
    window_m: float = 3.0,
    voxel_m: float = 0.12,
) -> np.ndarray:
    """Build one local 360-deg submap around `idx` lazily (downsampling dense neighbors)."""
    inv_pose = np.linalg.inv(frames[idx].pose)
    lo = int(np.searchsorted(cum, cum[idx] - window_m, side="left"))
    hi = int(np.searchsorted(cum, cum[idx] + window_m, side="right"))
    lo = max(0, lo)
    hi = min(len(frames), hi)
    step = 2 if (hi - lo) > 6 else 1
    parts: list[np.ndarray] = []
    for k in range(lo, hi, step):
        rel = inv_pose @ frames[k].pose
        parts.append(transform(frames[k].local_points, rel))
    if (idx - lo) % step != 0:
        parts.append(frames[idx].local_points)
    merged = np.vstack(parts) if len(parts) > 1 else parts[0]
    return voxel_downsample(merged, voxel_m)


def build_submaps(frames: list[Keyframe], *, window_m: float = 3.0, voxel_m: float = 0.06) -> list[np.ndarray]:
    """Aggregate nearby keyframes into local 360-deg submaps for 120-deg E1R reverse-revisit overlap."""
    if not frames:
        return []
    centers = np.stack([f.pose[:3, 3] for f in frames])
    cum = np.r_[0.0, np.cumsum(np.linalg.norm(np.diff(centers[:, :2], axis=0), axis=1))]
    return [build_submap_at(frames, cum, k, window_m=window_m, voxel_m=voxel_m) for k in range(len(frames))]


def _open3d_register_pair(
    src_world: np.ndarray,
    dst_world: np.ndarray,
    current_pose: np.ndarray,
    *,
    src_pcd: Any = None,
    dst_pcd: Any = None,
    src_coarse: Any = None,
    src_fpfh: Any = None,
    dst_coarse: Any = None,
    dst_fpfh: Any = None,
    allow_fgr: bool = True,
) -> tuple[bool, np.ndarray, float, float, float]:
    """Align src_world -> dst_world using Open3D multi-scale ICP (with optional cached FGR coarse init)."""
    import open3d as o3d  # type: ignore

    if src_pcd is None:
        src_pcd = o3d.geometry.PointCloud()
        src_pcd.points = o3d.utility.Vector3dVector(src_world.astype(np.float64))
        src_pcd.estimate_normals(o3d.geometry.KDTreeSearchParamHybrid(radius=0.35, max_nn=30))
    if dst_pcd is None:
        dst_pcd = o3d.geometry.PointCloud()
        dst_pcd.points = o3d.utility.Vector3dVector(dst_world.astype(np.float64))
        dst_pcd.estimate_normals(o3d.geometry.KDTreeSearchParamHybrid(radius=0.35, max_nn=30))

    reg = o3d.pipelines.registration
    best_T = np.eye(4)
    best_fit = 0.0
    best_rmse = 9.9

    # Direct coarse-to-fine ICP (covers moderate drift <= 1.2m fast)
    for max_c in (1.2, 0.48, 0.22):
        res = reg.registration_icp(
            src_pcd,
            dst_pcd,
            max_c,
            best_T,
            reg.TransformationEstimationPointToPlane(),
            reg.ICPConvergenceCriteria(max_iteration=35),
        )
        best_T = np.asarray(res.transformation, dtype=float)
        best_fit = float(res.fitness)
        best_rmse = float(res.inlier_rmse)

    # If initial overlap was poor (<0.36), run FGR global alignment using cached coarse/FPFH
    if allow_fgr and best_fit < 0.36:
        if src_coarse is None or src_fpfh is None:
            src_coarse = src_pcd.voxel_down_sample(0.22)
            src_coarse.estimate_normals(o3d.geometry.KDTreeSearchParamHybrid(radius=0.55, max_nn=30))
            src_fpfh = reg.compute_fpfh_feature(
                src_coarse, o3d.geometry.KDTreeSearchParamHybrid(radius=0.90, max_nn=64)
            )
        if dst_coarse is None or dst_fpfh is None:
            dst_coarse = dst_pcd.voxel_down_sample(0.22)
            dst_coarse.estimate_normals(o3d.geometry.KDTreeSearchParamHybrid(radius=0.55, max_nn=30))
            dst_fpfh = reg.compute_fpfh_feature(
                dst_coarse, o3d.geometry.KDTreeSearchParamHybrid(radius=0.90, max_nn=64)
            )
        fgr = reg.registration_fgr_based_on_feature_matching(
            src_coarse,
            dst_coarse,
            src_fpfh,
            dst_fpfh,
            reg.FastGlobalRegistrationOption(maximum_correspondence_distance=0.45),
        )
        cand_T = np.asarray(fgr.transformation, dtype=float)
        # Reject wild FGR hypotheses (> 5m jump or > 4 deg tilt) before refinement
        c_pt = current_pose[:3, 3]
        moved = float(np.linalg.norm((cand_T[:3, :3] @ c_pt + cand_T[:3, 3]) - c_pt))
        rp_norm = float(np.linalg.norm(Rotation.from_matrix(cand_T[:3, :3]).as_rotvec()[:2]))
        if moved <= 5.0 and rp_norm < math.radians(4.0):
            cand_res = None
            for max_c in (0.65, 0.24):
                cand_res = reg.registration_icp(
                    src_pcd,
                    dst_pcd,
                    max_c,
                    cand_T,
                    reg.TransformationEstimationPointToPlane(),
                    reg.ICPConvergenceCriteria(max_iteration=35),
                )
                cand_T = np.asarray(cand_res.transformation, dtype=float)
            if cand_res is not None and float(cand_res.fitness) > best_fit:
                best_T = cand_T
                best_fit = float(cand_res.fitness)
                best_rmse = float(cand_res.inlier_rmse)

    if best_fit < 0.34:
        return False, best_T, best_rmse, best_fit, 0.0

    # Final GICP polish only on promising candidates
    gicp = reg.registration_generalized_icp(
        src_pcd,
        dst_pcd,
        0.22,
        best_T,
        reg.TransformationEstimationForGeneralizedICP(),
        reg.ICPConvergenceCriteria(max_iteration=30),
    )
    correction = np.asarray(gicp.transformation, dtype=float)
    aligned = transform(src_world, correction)
    rev, _ = cKDTree(aligned).query(dst_world, distance_upper_bound=0.24)
    rev_inliers = float(np.isfinite(rev).mean())
    near = np.isfinite(rev)
    eigen = np.linalg.eigvalsh(np.cov(dst_world[near, :2].T)) if np.count_nonzero(near) >= 20 else [0.0, 0.0]
    ok = (
        float(gicp.fitness) >= 0.34
        and rev_inliers >= 0.34
        and float(gicp.inlier_rmse) <= 0.12
        and float(eigen[0]) >= 0.16
    )
    return ok, correction, float(gicp.inlier_rmse), float(gicp.fitness), rev_inliers


def register_loops(frames: list[Keyframe]) -> list[tuple[int, int, np.ndarray, dict]]:
    if len(frames) < 4:
        return []
    centers = np.stack([f.pose[:2, 3] for f in frames])
    traveled = np.r_[0.0, np.cumsum(np.linalg.norm(np.diff(centers, axis=0), axis=1))]
    total_len = float(traveled[-1])
    total_dur = float(frames[-1].stamp - frames[0].stamp)
    min_traveled = min(14.0, max(5.0, total_len * 0.45))
    min_dt = min(18.0, max(6.0, total_dur * 0.45))
    search_radius_m = 6.2 if total_len >= 40.0 else 3.2
    max_shift_m = 4.8 if total_len >= 40.0 else 1.8

    submap_voxel = 0.12 if len(frames) >= 80 else 0.06
    window_m = 3.0 if total_len >= 30.0 else 0.8
    try:
        import open3d as o3d  # type: ignore
        use_o3d = True
    except ImportError:
        o3d = None  # type: ignore
        use_o3d = False

    submap_cache: dict[int, np.ndarray] = {}
    world_cache: dict[int, np.ndarray] = {}
    pcd_cache: dict[int, Any] = {}
    fpfh_cache: dict[int, tuple[Any, Any]] = {}

    def _get_world(idx: int) -> np.ndarray:
        arr = world_cache.get(idx)
        if arr is None:
            sm = submap_cache.get(idx)
            if sm is None:
                sm = build_submap_at(frames, traveled, idx, window_m=window_m, voxel_m=submap_voxel)
                submap_cache[idx] = sm
            arr = transform(sm, frames[idx].pose)
            world_cache[idx] = arr
        return arr

    def _get_pcd(idx: int) -> Any:
        pcd = pcd_cache.get(idx)
        if pcd is None:
            pcd = o3d.geometry.PointCloud()
            pcd.points = o3d.utility.Vector3dVector(_get_world(idx).astype(np.float64))
            pcd.estimate_normals(o3d.geometry.KDTreeSearchParamHybrid(radius=0.35, max_nn=20))
            pcd_cache[idx] = pcd
        return pcd

    def _get_coarse_fpfh(idx: int) -> tuple[Any, Any]:
        cached = fpfh_cache.get(idx)
        if cached is None:
            reg = o3d.pipelines.registration
            coarse = _get_pcd(idx).voxel_down_sample(0.22)
            coarse.estimate_normals(o3d.geometry.KDTreeSearchParamHybrid(radius=0.55, max_nn=20))
            fpfh = reg.compute_fpfh_feature(coarse, o3d.geometry.KDTreeSearchParamHybrid(radius=0.90, max_nn=48))
            cached = (coarse, fpfh)
            fpfh_cache[idx] = cached
        return cached

    j_stride = 4 if len(frames) > 300 else (2 if len(frames) > 120 else 1)
    tree = cKDTree(centers)
    loops = []
    # Register actual revisits with lazy 360-deg aggregated submaps, cached pcd/FPFH, & tilt guard.
    for j in range(0, len(frames), j_stride):
        current = frames[j]
        if loops and j - loops[-1][1] < max(3, j_stride + 1):
            continue
        raw_matches = [
            i
            for i in tree.query_ball_point(centers[j], search_radius_m)
            if i < j and (traveled[j] - traveled[i]) >= min_traveled and (current.stamp - frames[i].stamp) >= min_dt
        ]
        raw_matches.sort(key=lambda i: np.linalg.norm(centers[j] - centers[i]))
        matches: list[int] = []
        for cand_i in raw_matches:
            if all(abs(cand_i - kept_i) >= 4 for kept_i in matches):
                matches.append(cand_i)
            if len(matches) >= 2:
                break
        for cand_rank, i in enumerate(matches):
            previous = frames[i]
            src = _get_world(j)
            dst = _get_world(i)
            if use_o3d and len(src) >= 120 and len(dst) >= 120:
                src_pcd = _get_pcd(j)
                dst_pcd = _get_pcd(i)
                src_coarse, src_fpfh = _get_coarse_fpfh(j) if cand_rank == 0 else (None, None)
                dst_coarse, dst_fpfh = _get_coarse_fpfh(i) if cand_rank == 0 else (None, None)
                ok_o3d, correction, rmse_m, fwd_in, rev_in = _open3d_register_pair(
                    src,
                    dst,
                    current.pose,
                    src_pcd=src_pcd,
                    dst_pcd=dst_pcd,
                    src_coarse=src_coarse,
                    src_fpfh=src_fpfh,
                    dst_coarse=dst_coarse,
                    dst_fpfh=dst_fpfh,
                    allow_fgr=(cand_rank == 0),
                )
                center = current.pose[None, :3, 3]
                trans_shift = float(np.linalg.norm(transform(center, correction) - center))
                yaw_shift = abs(math.atan2(correction[1, 0], correction[0, 0]))
                rp_deg = math.degrees(float(np.linalg.norm(Rotation.from_matrix(correction[:3, :3]).as_rotvec()[:2])))
                if not ok_o3d or trans_shift > max_shift_m or yaw_shift > math.radians(28) or rp_deg > 4.0:
                    continue
                target = np.linalg.inv(previous.pose) @ correction @ current.pose
                loops.append(
                    (
                        i,
                        j,
                        target,
                        {
                            "i": i,
                            "j": j,
                            "rmse_m": rmse_m,
                            "inliers_forward": fwd_in,
                            "inliers_reverse": rev_in,
                            "backend": "open3d_submap_gicp",
                        },
                    )
                )
                break
            dst_tree = cKDTree(dst)
            coarse = trimmed_icp_se3(src, dst, np.eye(4), map_tree=dst_tree, max_iter=30, max_corr_dist=1.2)
            fine = trimmed_icp_se3(
                src, dst, coarse.T_map_from_odom, map_tree=dst_tree, max_iter=35, max_corr_dist=0.24, trim_ratio=0.9
            )
            correction = fine.T_map_from_odom
            aligned = transform(src, correction)
            rev, _ = cKDTree(aligned).query(dst, distance_upper_bound=0.24)
            reverse_inliers = float(np.isfinite(rev).mean())
            near = np.isfinite(rev)
            eigen = np.linalg.eigvalsh(np.cov(dst[near, :2].T)) if np.count_nonzero(near) >= 20 else [0.0, 0.0]
            center = current.pose[None, :3, 3]
            translation_at_sensor = float(np.linalg.norm(transform(center, correction) - center))
            if (
                not fine.converged
                or min(fine.inlier_ratio, reverse_inliers) < 0.33
                or fine.rmse_m > 0.12
                or float(eigen[0]) < 0.16
                or translation_at_sensor > max_shift_m
                or abs(math.atan2(correction[1, 0], correction[0, 0])) > math.radians(28)
            ):
                continue
            target = np.linalg.inv(previous.pose) @ correction @ current.pose
            loops.append(
                (
                    i,
                    j,
                    target,
                    {
                        "i": i,
                        "j": j,
                        "rmse_m": fine.rmse_m,
                        "inliers_forward": fine.inlier_ratio,
                        "inliers_reverse": reverse_inliers,
                        "backend": "trimmed_icp_submap",
                    },
                )
            )
            break
    return loops


def _optimize_poses_scipy(
    frames: list[Keyframe], loops: list[tuple[int, int, np.ndarray, dict]]
) -> list[np.ndarray]:
    """Sparse SE(3) Levenberg-Marquardt/TRF pose-graph solver when gtsam is unavailable."""
    from scipy.optimize import least_squares
    from scipy.sparse import lil_matrix

    n = len(frames)
    base_R = np.stack([f.pose[:3, :3] for f in frames])
    base_t = np.stack([f.pose[:3, 3] for f in frames])

    prior_sig = np.full(6, 0.0001)
    odom_sig = np.array([0.007, 0.007, 0.015, 0.055, 0.055, 0.045])
    closure_sig = np.array([0.03, 0.03, 0.015, 0.035, 0.035, 0.025])

    edges: list[tuple[int, int, np.ndarray, np.ndarray, bool]] = []
    for i in range(1, n):
        delta = np.linalg.inv(frames[i - 1].pose) @ frames[i].pose
        edges.append((i - 1, i, np.linalg.inv(delta), odom_sig, False))
    for i, j, relative, _ in loops:
        edges.append((i, j, np.linalg.inv(relative), closure_sig, True))

    n_rows = 6 + 6 * len(edges)
    sparsity = lil_matrix((n_rows, 6 * n), dtype=int)
    sparsity[:6, :6] = 1
    for e_idx, (i, j, _, _, _) in enumerate(edges):
        r0 = 6 + 6 * e_idx
        sparsity[r0 : r0 + 6, 6 * i : 6 * i + 6] = 1
        sparsity[r0 : r0 + 6, 6 * j : 6 * j + 6] = 1
    sparsity_csr = sparsity.tocsr()

    edges_i = np.array([e[0] for e in edges], dtype=int)
    edges_j = np.array([e[1] for e in edges], dtype=int)
    inv_meas = np.stack([e[2] for e in edges])
    inv_sig = np.stack([1.0 / e[3] for e in edges])
    is_loop = np.array([e[4] for e in edges], dtype=bool)
    loop_weights = np.ones(len(edges), dtype=float)

    def _poses_from_x(x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        dx = x.reshape(n, 6)
        dR = Rotation.from_rotvec(dx[:, :3]).as_matrix()
        R = np.einsum("nij,njk->nik", base_R, dR)
        t = base_t + np.einsum("nij,nj->ni", base_R, dx[:, 3:])
        return R, t

    def _residuals(x: np.ndarray) -> np.ndarray:
        R, t = _poses_from_x(x)
        out = np.empty(n_rows, dtype=float)
        # Prior on pose 0
        err0_R = base_R[0].T @ R[0]
        out[:3] = Rotation.from_matrix(err0_R).as_rotvec() / prior_sig[:3]
        out[3:6] = (base_R[0].T @ (t[0] - base_t[0])) / prior_sig[3:]
        if not edges:
            return out
        # Relative transforms T_rel = inv(T_i) @ T_j
        Ra = R[edges_i]
        ta = t[edges_i]
        Rb = R[edges_j]
        tb = t[edges_j]
        R_rel = np.einsum("nji,njk->nik", Ra, Rb)
        t_rel = np.einsum("nji,nj->ni", Ra, tb - ta)
        # T_err = inv_meas @ T_rel
        R_err = np.einsum("nij,njk->nik", inv_meas[:, :3, :3], R_rel)
        t_err = np.einsum("nij,nj->ni", inv_meas[:, :3, :3], t_rel) + inv_meas[:, :3, 3]
        rot_err = Rotation.from_matrix(R_err).as_rotvec()
        err6 = np.hstack([rot_err, t_err]) * inv_sig * loop_weights[:, None]
        out[6:] = err6.ravel()
        return out

    x0 = np.zeros(6 * n, dtype=float)
    res = least_squares(_residuals, x0, method="trf", jac_sparsity=sparsity_csr, max_nfev=25, ftol=1e-4, xtol=1e-4)
    if np.any(is_loop):
        # One Huber IRLS pass (k = 2.0) to down-weight outlier loop edges consistently with GTSAM Huber(2.0).
        raw_edges = _residuals(res.x)[6:].reshape(len(edges), 6)
        norms = np.linalg.norm(raw_edges, axis=1)
        for idx in np.where(is_loop)[0]:
            if norms[idx] > 2.0:
                loop_weights[idx] = math.sqrt(2.0 / norms[idx])
        res = least_squares(
            _residuals, res.x, method="trf", jac_sparsity=sparsity_csr, max_nfev=25, ftol=1e-4, xtol=1e-4
        )

    R_opt, t_opt = _poses_from_x(res.x)
    poses = []
    for k in range(n):
        mat = np.eye(4)
        mat[:3, :3] = R_opt[k]
        mat[:3, 3] = t_opt[k]
        poses.append(mat)
    return poses


def _optimize_poses_open3d(frames: list[Keyframe], loops: list[tuple[int, int, np.ndarray, dict]]) -> list[np.ndarray]:
    """Open3D LM SE(3) PoseGraph global optimization with automatic robust loop edge pruning."""
    import open3d as o3d  # type: ignore

    reg = o3d.pipelines.registration
    pg = reg.PoseGraph()
    for f in frames:
        pg.nodes.append(reg.PoseGraphNode(f.pose))

    # Exact Open3D 6D info order is [rx, ry, rz, tx, ty, tz] matching GTSAM/SciPy inverse-variance.
    odom_sig = np.array([0.007, 0.007, 0.015, 0.055, 0.055, 0.045])
    loop_sig = np.array([0.03, 0.03, 0.015, 0.035, 0.035, 0.025])
    odom_info = np.diag(1.0 / (odom_sig ** 2))
    loop_info = np.diag(1.0 / (loop_sig ** 2))
    for i in range(1, len(frames)):
        delta = np.linalg.inv(frames[i - 1].pose) @ frames[i].pose
        pg.edges.append(reg.PoseGraphEdge(i - 1, i, np.linalg.inv(delta), odom_info, uncertain=False))
    for i, j, relative, _ in loops:
        pg.edges.append(reg.PoseGraphEdge(i, j, np.linalg.inv(relative), loop_info, uncertain=True))

    max_loop_err = 0.28
    if loops:
        max_loop_err = max(
            float(np.linalg.norm((np.linalg.inv(frames[i].pose) @ frames[j].pose @ np.linalg.inv(relative))[:3, 3]))
            for i, j, relative, _ in loops
        )
    option = reg.GlobalOptimizationOption(
        max_correspondence_distance=max(3.0, min(6.0, max_loop_err * 2.0)),
        edge_prune_threshold=0.25,
        preference_loop_closure=1.5,
        reference_node=0,
    )
    reg.global_optimization(
        pg,
        reg.GlobalOptimizationLevenbergMarquardt(),
        reg.GlobalOptimizationConvergenceCriteria(),
        option,
    )
    return [np.asarray(n.pose, dtype=float) for n in pg.nodes]


def optimize_poses(frames: list[Keyframe], loops: list[tuple[int, int, np.ndarray, dict]]) -> list[np.ndarray]:
    try:
        import open3d  # type: ignore # noqa: F401
        return _optimize_poses_open3d(frames, loops)
    except ImportError:
        pass
    try:
        import gtsam
    except ImportError:
        return _optimize_poses_scipy(frames, loops)

    graph, values = gtsam.NonlinearFactorGraph(), gtsam.Values()
    prior = gtsam.noiseModel.Diagonal.Sigmas(np.full(6, 0.0001))
    odom = gtsam.noiseModel.Diagonal.Sigmas(np.array([0.007, 0.007, 0.015, 0.055, 0.055, 0.045]))
    closure = gtsam.noiseModel.Diagonal.Sigmas(np.array([0.03, 0.03, 0.015, 0.035, 0.035, 0.025]))
    robust = gtsam.noiseModel.Robust.Create(gtsam.noiseModel.mEstimator.Huber.Create(2.0), closure)
    for i, f in enumerate(frames):
        values.insert(i, gtsam.Pose3(f.pose))
        if i == 0:
            graph.add(gtsam.PriorFactorPose3(i, gtsam.Pose3(f.pose), prior))
        else:
            delta = np.linalg.inv(frames[i - 1].pose) @ f.pose
            graph.add(gtsam.BetweenFactorPose3(i - 1, i, gtsam.Pose3(delta), odom))
    for i, j, relative, _ in loops:
        graph.add(gtsam.BetweenFactorPose3(i, j, gtsam.Pose3(relative), robust))
    result = gtsam.LevenbergMarquardtOptimizer(graph, values).optimize()
    return [result.atPose3(i).matrix() for i in range(len(frames))]


def level_floor(frames: list[Keyframe], poses: list[np.ndarray], loops: list) -> tuple[list[np.ndarray], dict]:
    """Measure horizontal floor patches; smooth only Z, preserving the graph's XY and heading."""
    observations: list[tuple[int, float]] = []
    for i, (f, pose) in enumerate(zip(frames, poses)):
        rel = f.local_points @ pose[:3, :3].T
        xy = rel[:, :2]
        radius = np.linalg.norm(xy, axis=1)
        near = rel[(radius >= 0.55) & (radius <= 4.0) & (rel[:, 2] >= -1.34) & (rel[:, 2] <= -0.82)]
        if len(near) < 45:
            continue
        bins = np.arange(-1.34, -0.78, 0.025)
        hist, _ = np.histogram(near[:, 2], bins)
        k = int(np.argmax(np.convolve(hist, [1, 2, 1], mode="same")))
        seed = (bins[k] + bins[k + 1]) * 0.5
        sel = near[np.abs(near[:, 2] - seed) <= 0.055]
        if len(sel) < 40 or np.min(np.linalg.eigvalsh(np.cov(sel[:, :2].T))) < 0.10:
            continue
        A = np.column_stack((sel[:, :2], np.ones(len(sel))))
        plane = np.linalg.lstsq(A, sel[:, 2], rcond=None)[0]
        if np.linalg.norm(plane[:2]) > 0.075 or np.median(np.abs(A @ plane - sel[:, 2])) > 0.035:
            continue
        observations.append((i, float(pose[2, 3] + plane[2])))
    # A sparse observation set does not justify treating a multilevel or no-floor bag as flat.
    if len(observations) < max(5, len(frames) // 3):
        return poses, {"applied": False, "floor_observations": len(observations)}

    n = len(frames)
    ids = np.array([i for i, _ in observations])
    floor = np.array([z for _, z in observations])
    anchor = float(np.median(floor[:max(1, min(20, len(floor) // 5))]))
    correction = np.zeros(n)
    for _ in range(4):
        rows, cols, vals, rhs = [], [], [], []

        def factor(coeffs, target, weight):
            row = len(rhs)
            for col, value in coeffs:
                rows.append(row)
                cols.append(col)
                vals.append(weight * value)
            rhs.append(weight * target)

        for i, z in observations:
            err = abs(z + correction[i] - anchor)
            weight = 1.0 if err < 0.10 else (0.10 / err) ** 0.5
            factor([(i, 1)], anchor - z, weight)
        for i in range(1, n):
            factor([(i - 1, -1), (i, 1)], 0.0, 4.5)
        for i in range(1, n - 1):
            factor([(i - 1, 1), (i, -2), (i + 1, 1)], 0.0, 12.0)
        for i, j, _, _ in loops:
            factor([(i, -1), (j, 1)], 0.0, 3.0)
        factor([(0, 1)], 0.0, 8.0)
        mat = coo_matrix((vals, (rows, cols)), shape=(len(rhs), n)).tocsr()
        correction = lsqr(mat, rhs, atol=1e-8, btol=1e-8)[0]
    correction = correction.clip(-2.5, 2.5)
    out = [p.copy() for p in poses]
    for p, dz in zip(out, correction):
        p[2, 3] += dz
    return out, {
        "applied": True, "floor_observations": len(floor), "anchor_floor_z_m": anchor,
        "floor_observed_z_p95_minus_p05_before_m": float(np.ptp(np.percentile(floor, [5, 95]))),
        "floor_observed_z_p95_minus_p05_after_m": float(np.ptp(np.percentile(floor + correction[ids], [5, 95]))),
        "keyframe_z_correction_min_max_m": [float(correction.min()), float(correction.max())],
    }


def voxel_map(frames: list[Keyframe], poses: list[np.ndarray], resolution: float) -> np.ndarray:
    cloud = np.empty((0, 3), dtype=np.float32)
    # Bound peak allocation without reducing the output's spatial resolution.
    for start in range(0, len(frames), 16):
        block = [transform(f.local_points, pose) for f, pose in zip(frames[start:start+16], poses[start:start+16])]
        cloud = voxel_downsample(np.vstack([cloud, *block]), resolution)
    return cloud


def cloud_metrics(cloud: np.ndarray) -> dict:
    floor_z = float(np.percentile(cloud[:, 2], 5))
    low = cloud[cloud[:, 2] <= floor_z + 0.35]
    ids = np.floor(low[:, :2]).astype(int)
    _, cells, counts = np.unique(ids, axis=0, return_inverse=True, return_counts=True)
    medians = [np.median(z) for i, z in enumerate(np.split(low[np.argsort(cells), 2], np.cumsum(counts)[:-1]))
               if counts[i] >= 5]
    return {"points": len(cloud), "floor_p05_z_m": floor_z, "floor_tile_count": len(medians),
            "floor_tile_z_p95_minus_p05_m": float(np.ptp(np.percentile(medians, [5, 95]))) if medians else None,
            "xy_extent_m": np.ptp(cloud[:, :2], axis=0).tolist()}


def revisit_metrics(frames: list[Keyframe], poses: list[np.ndarray], loops: list) -> dict:
    separations, z_gaps = [], []
    for i, j, relative, _ in loops:
        residual = np.linalg.inv(relative) @ np.linalg.inv(poses[i]) @ poses[j]
        z_gaps.append(float(residual[2, 3]))
        a, b = (transform(frames[k].local_points, poses[k]) for k in (i, j))
        low = np.percentile(np.r_[a[:, 2], b[:, 2]], 5)
        a, b = (c[(c[:, 2] > low + 0.25) & (c[:, 2] < low + 1.85)] for c in (a, b))
        if len(a) and len(b):
            # Restrict the symmetric nearest-neighbor metric to overlapping wall returns (<= 0.8m).
            distances = np.r_[cKDTree(a).query(b, distance_upper_bound=0.8)[0],
                              cKDTree(b).query(a, distance_upper_bound=0.8)[0]]
            separations.extend(distances[np.isfinite(distances)])
    return {"wall_band_overlap_nn_p50_m": float(np.percentile(separations, 50)) if separations else None,
            "wall_band_overlap_nn_p90_m": float(np.percentile(separations, 90)) if separations else None,
            "wall_band_overlap_samples": len(separations), "loop_signed_z_residuals_m": z_gaps,
            "loop_abs_z_residual_p95_m": float(np.percentile(np.abs(z_gaps), 95)) if z_gaps else None}


def replay_fastlio(bag: Path, scratch: Path, rate: float) -> Path:
    """Reconstruct registered scans from raw E1R+IMU inside the explicitly loopback-only ROS graph."""
    env = dict(os.environ, ROS_LOCALHOST_ONLY="1", ROS_DOMAIN_ID="79", ROS_LOG_DIR=str(scratch / "ros_logs"),
               RMW_IMPLEMENTATION="rmw_fastrtps_cpp", ROS2CLI_NO_DAEMON="1")
    # Ignore robot and desktop DDS profiles inherited from the developer image.
    for key in ("CYCLONEDDS_URI", "FASTRTPS_DEFAULT_PROFILES_FILE", "FASTDDS_DEFAULT_PROFILES_FILE",
                "FASTDDS_ENVIRONMENT_FILE", "ROS_DISCOVERY_SERVER", "ROS_SECURITY_ENABLE"):
        env.pop(key, None)
    procs = []

    def start(cmd: list[str], logfile):
        proc = subprocess.Popen(cmd, env=env, cwd=scratch, stdin=subprocess.DEVNULL,
                                stdout=logfile, stderr=subprocess.STDOUT, start_new_session=True)
        procs.append(proc)
        return proc

    recorded = scratch / "registered"
    with (scratch / "replay.log").open("wb") as log:
        try:
            launch = start(["ros2", "launch", "tour_guide_bringup", "fast_lio_x2.launch.py",
                            "use_sim_time:=true", "enable_terrain_analysis:=false"], log)
            record = start(["ros2", "bag", "record", "-o", str(recorded), SCAN, ODOM], log)
            time.sleep(3)
            if launch.poll() is not None or record.poll() is not None:
                raise RuntimeError(f"FAST-LIO replay failed to start; see {scratch / 'replay.log'}")
            player = start(["ros2", "bag", "play", str(bag), "--clock", "--rate", str(rate),
                            "--disable-keyboard-controls", "--topics", LIDAR, IMU], log)
            if player.wait() != 0:
                raise RuntimeError(f"Bag replay failed; see {scratch / 'replay.log'}")
            time.sleep(2)
        finally:
            for proc in reversed(procs):
                if proc.poll() is None:
                    try:
                        os.killpg(proc.pid, signal.SIGINT)
                    except ProcessLookupError:
                        continue
                    try:
                        proc.wait(timeout=12)
                    except subprocess.TimeoutExpired:
                        try:
                            os.killpg(proc.pid, signal.SIGKILL)
                        except ProcessLookupError:
                            pass
                        proc.wait()
    return recorded


def refine_bag_to_map(
    bag: Path,
    output: Path,
    *,
    reference: Path | None = None,
    scan_topic: str = SCAN,
    odom_topic: str = ODOM,
    replay_rate: float = 1.0,
    map_name: str = "",
) -> dict:
    """Offline ICP + GTSAM pose-graph loop closure + floor leveling for FAST-LIO2 and Official SLAM bags."""
    bag, output = Path(bag).resolve(), Path(output).resolve()
    if not (bag / "metadata.yaml").is_file():
        raise ValueError(f"ROS2 Bag missing: {bag / 'metadata.yaml'}")
    if output.exists():
        raise ValueError(f"Output directory already exists: {output}")
    if not 0 < float(replay_rate) <= 2:
        raise ValueError("Replay rate must be in (0, 2]")

    mode, eff_scan, eff_odom, replay = detect_bag_mode(bag, scan_topic=scan_topic, odom_topic=odom_topic)
    with tempfile.TemporaryDirectory(prefix="x2-map-refine-") as scratch:
        if replay:
            try:
                registered = replay_fastlio(bag, Path(scratch), float(replay_rate))
                frames = read_keyframes(registered, eff_scan, eff_odom)
            except Exception as exc:
                log = Path(scratch) / "replay.log"
                if log.exists():
                    print(log.read_text(errors="replace")[-12000:])
                raise RuntimeError(f"Local FAST-LIO replay failed for {bag}") from exc
        else:
            frames = read_keyframes(bag, eff_scan, eff_odom)
        loops = register_loops(frames)
        if not loops:
            raise ValueError("No geometrically verified revisit; refusing to label an uncorrected cloud a refined map")
        before = [f.pose for f in frames]
        graph_poses = optimize_poses(frames, loops)
        after, ground = level_floor(frames, graph_poses, loops)
        raw, refined = (voxel_map(frames, poses, 0.08) for poses in (before, after))
        metrics = {
            "bag": str(bag),
            "bag_mode": mode,
            "scan_topic": eff_scan,
            "odom_topic": eff_odom,
            "reconstructed_fastlio": replay,
            "keyframes": len(frames),
            "loop_constraints": [info for _, _, _, info in loops],
            "ground_leveling": ground,
            "before": {**cloud_metrics(raw), **revisit_metrics(frames, before, loops)},
            "after": {**cloud_metrics(refined), **revisit_metrics(frames, after, loops)},
        }
        if reference:
            metrics["reference"] = {"path": str(reference), **cloud_metrics(np.load(reference))}
        trajectory = np.stack([pose[:3, 3] for pose in after])
        meta, png, grid = project_points_to_grid_with_array(
            refined,
            res=0.08,
            robot_z=float(np.median(trajectory[:, 2])),
            trajectory_xy=trajectory[:, :2].tolist(),
        )
        normalized_cloud = normalize_fastlio_floor_z(refined)
        pruned_cloud = prune_ghost_points_against_2d_grid(
            normalized_cloud,
            grid,
            resolution=float(meta["resolution"]),
            origin_x=float(meta["origin"][0]),
            origin_y=float(meta["origin"][1]),
        )
        metrics["point_count_before_prune"] = int(len(normalized_cloud))
        metrics["point_count_after_prune"] = int(len(pruned_cloud))

        effective_name = map_name.strip() or output.name
        output.parent.mkdir(parents=True, exist_ok=True)
        staging = Path(tempfile.mkdtemp(prefix=f".{output.name}-", dir=output.parent))
        try:
            np.save(staging / "cloud.npy", pruned_cloud)
            np.savez_compressed(staging / "keyframes.npz", stamps=[f.stamp for f in frames], before=before, graph=graph_poses, after=after)
            (staging / "map.png").write_bytes(png)
            write_pgm_l(staging / "map.pgm", classify_grayscale_to_trinary(grid))
            write_map_yaml(staging / "map.yaml", resolution=float(meta["resolution"]), origin=meta["origin"])
            (staging / "meta.json").write_text(json.dumps({
                **meta,
                "name": effective_name,
                "point_count": len(pruned_cloud),
                "has_cloud": True,
                "source": f"offline_loop_refined:{mode}",
            }, indent=2))
            (staging / "metrics.json").write_text(json.dumps(metrics, indent=2))
            staging.rename(output)
        finally:
            if staging.exists():
                shutil.rmtree(staging)
        return metrics


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("bag", type=Path)
    parser.add_argument("output", type=Path, help="New map directory; existing directories are not overwritten")
    parser.add_argument("--reference", type=Path, help="Comparison cloud.npy (read-only)")
    parser.add_argument("--scan-topic", default=SCAN)
    parser.add_argument("--odom-topic", default=ODOM)
    parser.add_argument("--replay-rate", type=float, default=1.0)
    args = parser.parse_args()
    try:
        metrics = refine_bag_to_map(
            args.bag,
            args.output,
            reference=args.reference,
            scan_topic=args.scan_topic,
            odom_topic=args.odom_topic,
            replay_rate=args.replay_rate,
        )
    except ValueError as exc:
        parser.error(str(exc))
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
