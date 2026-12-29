"""Unified SLAM monitor coordinator: 3D pointcloud streaming, 2D grid/costmap, multi-cam MJPEG, TF/Hz & bag control.

Subsystems are split into cohesive modules and re-exported here for import compatibility:
- `grid_costmap.py`: pure-stdlib PNG encoders, ground-quantile 3D->2D projection & RViz costmap synthesis
- `cloud_store.py`: PointBuffer, PointCloud2 decoder, E1R transform, VoxelPointCloudManager, LightweightLidarOdometry, Synthetic18FEnvironment
- `slam_engines.py`: SafeBagRecorder (RLock + file stderr), SafeBagPlayer, SlamEngineManager (5s probe cache)
- `object_discovery.py`: MappingObjectDiscoveryManager (on-demand thumbnail endpoint)
"""

from __future__ import annotations

import base64
from contextlib import closing
from functools import wraps
import hashlib
import sqlite3
from collections import deque
import json
import math
import os
from pathlib import Path
import threading
import time
from typing import Any, Dict, Iterator, List, Optional, Tuple

try:
    import numpy as np  # type: ignore
except ImportError:  # pragma: no cover - fallback when host Python lacks numpy
    np = None  # type: ignore

from .cloud_store import (
    KEY_MAX,
    KEY_OFF,
    LightweightLidarOdometry,
    PointBuffer,
    Synthetic18FEnvironment,
    VoxelPointCloudManager,
    clean_outliers_for_save,
    cloud_xyz,
    cloud_xyzi,
    encode_cloud_frame,
    normalize_fastlio_floor_z,
    prune_ghost_points_against_2d_grid,
    rpy_from_quaternion,
    transform_chest_lidar_to_base,
    voxel_keys,
)
from .grid_costmap import (
    COSTMAP_LUT,
    _build_rviz_costmap_lut,
    _chamfer_distance_m,
    _dilate3,
    _erode3,
    _png_chunk,
    encode_grayscale_png,
    encode_rgba_png,
    estimate_ground,
    fit_ground_plane,
    project_points_to_grid,
    project_points_to_grid_with_array,
    synthesize_rviz_costmap_rgba,
)
from .nav_planner import (
    X2_FOOTPRINT_RADIUS_M,
    PersistentGridMap,
    compute_terrain_elevation_xyzi,
    plan_path_world,
    snap_start_cell,
)
from .object_discovery import (
    DEFAULT_OPEN_VOCAB_PROMPTS,
    MappingObjectDiscoveryManager,
)
from .slam_engines import (
    ALLOWED_BAG_TOPICS,
    BAG_ID_TO_TOPIC,
    BAG_PREFIX_RE,
    BAG_TOPIC_CATALOG,
    CAMERA_BAG_TOPICS,
    DEFAULT_RECORD_BAG_TOPICS,
    G1_BAG_TOPIC_CATALOG,
    OFFICIAL_ENV_SCRIPT,
    OFFICIAL_MAP_MANAGER_SCRIPT,
    OFFICIAL_MM_PGREP,
    OFFICIAL_SLAM_BIN,
    OFFICIAL_SLAM_PGREP,
    OFFICIAL_SLAM_SCRIPT,
    VALID_SLAM_ENGINES,
    SafeBagPlayer,
    SafeBagRecorder,
    SlamEngineManager,
    get_bag_topic_catalog,
    is_g1_robot,
)
from .g1_map_assets import ensure_g1_map_assets, inspect_g1_map_assets

HZ_WINDOW_S = 2.0
TRAJ_MAX_POINTS = 1500

CAMERA_SOURCE_TOPICS: Dict[str, str] = {
    "rgb_front": "/aima/hal/sensor/stereo_head_front_left/rgb_image/compressed",
    "rgbd_head": "/aima/hal/sensor/rgbd_head_front/rgb_image/compressed",
    "rgb_rear": "/aima/hal/sensor/rgb_head_rear/rgb_image/compressed",
}

LIDAR_SPECS: Dict[str, Any] = {
    "model": "RoboSense E1R (胸部前向固态)",
    "fov_h_deg": 120,
    "fov_v_deg": 90,
    "range_min_m": 0.1,
    "range_max_m": 35.0,
    "note": "前向 120°×90° 固态雷达，有效探测 0.1–35m（室内常见 15–20m），需旋转/移动配合位姿累计拼接完整房间",
}

G1_LIDAR_SPECS: Dict[str, Any] = {
    "model": "Livox MID-360 (宇树 G1 头部 3D 混合固态)",
    "fov_h_deg": 360,
    "fov_v_deg": 59,
    "range_min_m": 0.1,
    "range_max_m": 40.0,
    "note": "360°×59° 全向 3D 激光雷达，10Hz 点云 + 200Hz 内置 IMU，支持 FAST-LIO2 在线建图与 AS2 全局定位",
}


class TopicStat:
    """Thread-safe sliding-window topic Hz & last-seen tracker."""

    def __init__(self, key: str, name: str, expected_hz: float, qos: Optional[str] = None) -> None:
        self.key = key
        self.name = name
        self.expected_hz = float(expected_hz)
        self.qos = qos
        self.type: Optional[str] = None
        self.sub: Any = None
        self.publishers: int = 0
        self._lock = threading.Lock()
        self.stamps: "deque[float]" = deque(maxlen=1000)

    def record(self, now: Optional[float] = None) -> None:
        ts = time.monotonic() if now is None else float(now)
        with self._lock:
            self.stamps.append(ts)

    def hz(self, now: float) -> float:
        with self._lock:
            snap = list(self.stamps)
        recent = [t for t in snap if now - t <= HZ_WINDOW_S]
        if len(recent) < 2:
            return 0.0
        dt = recent[-1] - recent[0]
        return (len(recent) - 1) / dt if dt > 1e-4 else 0.0

    def to_dict(self, now: float) -> Dict[str, Any]:
        with self._lock:
            snap = list(self.stamps)
        last = snap[-1] if snap else None
        recent = [t for t in snap if now - t <= HZ_WINDOW_S]
        if len(recent) >= 2:
            dt = recent[-1] - recent[0]
            hz_val = (len(recent) - 1) / dt if dt > 1e-4 else 0.0
        else:
            hz_val = 0.0
        hz = round(hz_val, 1)
        age = None if last is None else round(max(0.0, now - last), 1)
        return {
            "key": self.key,
            "name": self.name,
            "expected_hz": self.expected_hz,
            "publishers": self.publishers,
            "hz": hz,
            "age_s": age,
            "healthy": age is not None and age <= 3.0,
        }


def choose_ros_qos(stat: TopicStat, pubs: List[Any]) -> Any:
    """Match publisher reliability to prevent DDS fragment drop on large clouds."""
    from rclpy.qos import DurabilityPolicy, HistoryPolicy, QoSProfile, ReliabilityPolicy  # type: ignore

    if stat.qos == "reliable":
        rel = ReliabilityPolicy.RELIABLE
    elif stat.qos == "best_effort":
        rel = ReliabilityPolicy.BEST_EFFORT
    elif pubs and all(p.qos_profile.reliability == ReliabilityPolicy.RELIABLE for p in pubs):
        rel = ReliabilityPolicy.RELIABLE
    else:
        rel = ReliabilityPolicy.BEST_EFFORT
    return QoSProfile(
        depth=10,
        history=HistoryPolicy.KEEP_LAST,
        reliability=rel,
        durability=DurabilityPolicy.VOLATILE,
    )


def _serialized_session(fn):
    @wraps(fn)
    def run(self, *args, **kwargs):
        with self._session_lock:
            return fn(self, *args, **kwargs)
    return run


def _official_result(raw: str) -> Tuple[bool, str]:
    try:
        data = json.loads(raw)
    except (ValueError, TypeError):
        return False, 'invalid_rpc_response'
    if not isinstance(data, dict):
        return False, 'invalid_rpc_response'
    header = data.get('header')
    fields = [data] + ([header] if isinstance(header, dict) else [])
    codes = [obj['code'] for obj in fields if 'code' in obj]
    flags = [obj['success'] for obj in fields if 'success' in obj]
    if not (codes or flags) or any(str(c) != '0' for c in codes) or any(v is not True for v in flags):
        return False, f'unconfirmed_rpc:code={codes},success={flags}'
    return True, 'accepted'


class SlamMonitor:
    """Aggregates 3D pointcloud, 2D occupancy grid, MJPEG cameras, topic Hz/TF & safe bag recording."""

    def __init__(
        self,
        project_root: Path,
        *,
        onboard_locator_url: str = "",
        lidar_topic: str = "",
        grid_topic: str = "",
        vision_rotate_deg: int = 180,
    ) -> None:
        self.project_root = project_root
        self.onboard_locator_url = onboard_locator_url.strip().rstrip("/")
        g1_mode = is_g1_robot()
        default_lidar = "/utlidar/cloud_livox_mid360" if g1_mode else "/aima/hal/sensor/lidar_chest_front/lidar_pointcloud"
        default_grid = "/map" if g1_mode else "/dbg_static_map"
        self.lidar_topic = lidar_topic.strip() or os.environ.get("SLAM_LIDAR_TOPIC", default_lidar)
        self.grid_topic = grid_topic.strip() or os.environ.get("SLAM_GRID_TOPIC", default_grid)
        self.vision_rotate_deg = int(vision_rotate_deg) % 360

        self.clouds = VoxelPointCloudManager(max_map_points=5_000_000, adaptive_coarsening=False)
        self.light_odom = LightweightLidarOdometry()
        # Quarantine lightweight odometry when IDLE so unmapped walking never smears empty centers
        self.light_odom.set_enabled(False)
        self.clouds.set_pose_estimator(self.light_odom)
        self.synthetic = Synthetic18FEnvironment()
        self._allow_synthetic: bool = os.environ.get("X2_ENABLE_SYNTHETIC_SLAM", "1").strip().lower() not in (
            "0",
            "false",
            "off",
            "no",
        )
        self.bag_recorder = SafeBagRecorder(project_root)
        self.bag_player = SafeBagPlayer(project_root, on_frame=self.ingest_replay_frame)
        self.engine_manager = SlamEngineManager(project_root)
        self._replay_isolated: bool = False
        self.nav_grid: Optional[PersistentGridMap] = (
            PersistentGridMap(
                width_m=76.0,
                height_m=76.0,
                resolution=0.10,
                origin_x=-38.0,
                origin_y=-38.0,
                obstacle_height_thre=0.22,
                inflation_radius_m=0.42,
                soft_inflation_radius_m=0.78,
                min_obs_points_per_cell=2,
            )
            if np is not None
            else None
        )
        # Dedicated incremental OpenLoong-style Bayesian log-odds + 2D polar raytrace grid (2-frame confirm occ_thresh=0.90)
        self._live_grid_map: Optional[PersistentGridMap] = (
            PersistentGridMap(
                width_m=76.0,
                height_m=76.0,
                resolution=0.10,
                origin_x=-38.0,
                origin_y=-38.0,
                obstacle_height_thre=0.22,
                inflation_radius_m=0.42,
                soft_inflation_radius_m=0.78,
                min_obs_points_per_cell=2,
                l_free=-0.55,
                l_ray_free=-0.40,
                occ_thresh=0.90,
                raytrace_max_range_m=10.0,
            )
            if np is not None
            else None
        )
        self._live_grid_lock = threading.Lock()
        self._live_grid_version: int = 0
        self.clouds.set_frame_callback(self._on_live_cloud_frame)
        self.object_discovery = MappingObjectDiscoveryManager()
        self._discovery_stop = threading.Event()
        self._discovery_thread: Optional[threading.Thread] = None

        self._lock = threading.Lock()
        self._node: Any = None
        self._ros_attached = False
        self._imu_sub: Any = None
        self._imu_qos: Any = None
        self._imu_msg_cls: Any = None
        self._pose: Tuple[float, float, float] = (0.0, 0.0, 0.0)
        self._pose_z: float = 0.0
        self._head_yaw_rad: float = 0.0
        self._last_costmap_pose: Tuple[float, float] = (0.0, 0.0)
        self._trajectory: "deque[Tuple[float, float, float]]" = deque(maxlen=TRAJ_MAX_POINTS)
        # Default False when IDLE; auto-enabled on start_mapping() or start_bag_playback()
        self._accumulate_enabled: bool = False
        self._saved_cloud_loaded: bool = False
        self._saved_grid_active: bool = False
        self._last_full_lidar_mono: float = 0.0
        self._last_lidar_ingest_mono: float = 0.0
        self._last_world_cloud_mono: float = 0.0
        self._last_external_odom_mono: float = 0.0
        self._external_odom_source: str = ""
        self._session_lock = threading.RLock()
        self._session_engine = ""
        self._grid_engine = ""
        self._odom_stamp_ns = 0
        self._unchanged_since = 0.0
        self._map_locked_to_slam: bool = False
        self._ext_odom_zero_since: Optional[float] = None
        self._imu_motion_seen_mono: float = 0.0
        self._odom_stuck_warning: str = ""
        self._nav_grid_synced_key: Tuple[Any, ...] = (-1, -1)

        # Official OccupancyGrid cache (with raw gray array to avoid PNG encode->decode round-trip)
        self._grid_meta: Optional[Dict[str, Any]] = None
        self._grid_png: Optional[bytes] = None
        self._grid_gray: Optional[Any] = None
        self._grid_last_ts: float = 0.0
        self._proj_cache_key: Tuple[int, int, int] = (-1, -1, -1)
        self._proj_meta: Optional[Dict[str, Any]] = None
        self._proj_png: Optional[bytes] = None
        self._proj_gray: Optional[Any] = None

        # Zero-buffer multi-camera raw storage + lazy on-demand JPEG cache
        self._camera_raw: Dict[str, Tuple[bytes, float, int]] = {}
        self._camera_encoded: Dict[str, Tuple[int, bytes, float, int, int]] = {}
        self._camera_seq: int = 0
        self._camera_frames: Dict[str, Tuple[bytes, float, bool, int, int]] = {}
        self._camera_subs: Dict[str, Tuple[str, Any, str]] = {}
        self._fallback_frame: Optional[Tuple[bytes, float]] = None
        self._cv2_checked = False
        self._cv2_mod: Any = None

        # RViz Paths, Costmaps, Mapping & Relocalization state
        self._global_path: List[List[float]] = []
        self._local_path: List[List[float]] = []
        self._costmaps: Dict[str, Tuple[Dict[str, Any], bytes, int, float]] = {}
        self._synth_costmap_cache: Dict[str, Tuple[Any, Dict[str, Any], bytes, int]] = {}
        self._costmap_seq: int = 0
        self._initialpose_pub: Any = None
        self._load_prior_map_pub: Any = None
        self._trigger_reloc_pub: Any = None
        self._mapping_mode_pub: Any = None
        self._nav2_load_map_cli: Any = None
        self._mapping_active: bool = False
        self._active_map_name: str = ""
        self._active_prior_map_path: str = ""
        self._last_terrain_map_mono: float = 0.0
        self._last_dyn_obs_mono: float = 0.0
        self._latest_terrain_xyzi: Any = None
        self._last_localized_odom_mono: float = 0.0
        self._map_to_odom: Tuple[float, float, float, float] = (0.0, 0.0, 0.0, 0.0)
        self._reloc_status: Dict[str, Any] = {"state": "idle", "mode": "", "message": "", "ts": None}
        self._srv_clients: Dict[str, Any] = {}

        # Topic Hz & TF monitor
        if is_g1_robot():
            self._topics: Dict[str, TopicStat] = {
                "lidar": TopicStat("lidar", self.lidar_topic, 10.0),
                "slam_cloud": TopicStat("slam_cloud", "/cloud_registered", 10.0),
                "lidar_imu": TopicStat("lidar_imu", "/utlidar/imu_livox_mid360", 200.0),
                "slam_odom": TopicStat("slam_odom", "/slam/localized_odom", 10.0),
                "fast_lio_odom": TopicStat("fast_lio_odom", "/Odometry", 10.0),
            }
            self._tf_expected: Tuple[Tuple[str, str], ...] = (
                ("map", "odom"),
                ("odom", "base_link"),
            )
        else:
            self._topics = {
                "lidar": TopicStat("lidar", self.lidar_topic, 10.0),
                "slam_cloud": TopicStat("slam_cloud", "/cloud_registered", 10.0),
                "lidar_imu": TopicStat("lidar_imu", "/aima/hal/sensor/lidar_chest_front/imu", 200.0),
                "cam_front": TopicStat("cam_front", CAMERA_SOURCE_TOPICS["rgb_front"], 10.0),
                "cam_rgbd": TopicStat("cam_rgbd", CAMERA_SOURCE_TOPICS["rgbd_head"], 10.0),
                "cam_rear": TopicStat("cam_rear", CAMERA_SOURCE_TOPICS["rgb_rear"], 10.0),
                "slam_odom": TopicStat("slam_odom", "/slam/localization/odometry", 10.0),
                "mc_state": TopicStat("mc_state", "/aima/mc/common/state", 10.0),
                "pnc_response": TopicStat("pnc_response", "/aima/pnc/pnc_task_response", 1.0),
            }
            self._tf_expected = (
                ("map", "odom"),
                ("odom", "base_link"),
                ("base_link", "rgbd_head_front"),
            )
        self._tf_edges: Dict[Tuple[str, str], Dict[str, Any]] = {}
        self._ros_nodes: List[str] = []
        self._official_mapping_available = False
        self._official_reloc_available = False

    def shutdown(self) -> None:
        self._discovery_stop.set()
        if self._discovery_thread is not None and self._discovery_thread.is_alive():
            self._discovery_thread.join(timeout=1.5)
        try:
            self.clouds.stop_worker()
        except Exception:
            pass
        try:
            self.bag_recorder.stop()
        except Exception:
            pass
        try:
            self.bag_player.stop()
        except Exception:
            pass
        try:
            self.engine_manager.shutdown_all()
        except Exception:
            pass

    def has_active_slam_odom(self, max_age_s: float = 3.0) -> bool:
        now = time.monotonic()
        with self._lock:
            if (now - self._last_external_odom_mono) <= max_age_s and bool(self._external_odom_source):
                return True
        return self.light_odom.odom_source == "imu_icp"

    def attach_ros_node(self, node: Any) -> None:
        if self._ros_attached or node is None:
            return
        try:
            from nav_msgs.msg import OccupancyGrid, Odometry  # type: ignore
            from rclpy.qos import (  # type: ignore
                DurabilityPolicy,
                HistoryPolicy,
                QoSProfile,
                ReliabilityPolicy,
            )
            from sensor_msgs.msg import CompressedImage, PointCloud2  # type: ignore
            from tf2_msgs.msg import TFMessage  # type: ignore
        except Exception:
            return

        self._node = node
        self._ros_attached = True
        if self.nav_grid is not None:
            self.nav_grid.allow_unknown = False
            self.nav_grid.recompute_costmap()
        # BEST_EFFORT + VOLATILE matches BOTH RELIABLE and BEST_EFFORT publishers in DDS (zero duplicates!)
        be_latest_qos = QoSProfile(
            depth=1,
            history=HistoryPolicy.KEEP_LAST,
            reliability=ReliabilityPolicy.BEST_EFFORT,
            durability=DurabilityPolicy.VOLATILE,
        )
        be_stream_qos = QoSProfile(
            depth=5,
            history=HistoryPolicy.KEEP_LAST,
            reliability=ReliabilityPolicy.BEST_EFFORT,
            durability=DurabilityPolicy.VOLATILE,
        )
        imu_qos = QoSProfile(
            depth=10,
            history=HistoryPolicy.KEEP_LAST,
            reliability=ReliabilityPolicy.BEST_EFFORT,
            durability=DurabilityPolicy.VOLATILE,
        )
        grid_qos = QoSProfile(
            depth=1,
            history=HistoryPolicy.KEEP_LAST,
            reliability=ReliabilityPolicy.RELIABLE,
            durability=DurabilityPolicy.TRANSIENT_LOCAL,
        )
        static_tf_qos = QoSProfile(
            depth=50,
            history=HistoryPolicy.KEEP_LAST,
            reliability=ReliabilityPolicy.RELIABLE,
            durability=DurabilityPolicy.TRANSIENT_LOCAL,
        )

        # Chest LiDAR (X2) and MID-360 LiDAR (Unitree G1)
        full_topic = "/aima/hal/sensor/lidar_chest_front/lidar_pointcloud"
        down_topic = "/aima/hal/sensor/lidar_chest_front/lidar_pointcloud_down_sampling"
        g1_lidar_topic = "/utlidar/cloud_livox_mid360"
        if is_g1_robot():
            node.create_subscription(
                PointCloud2,
                g1_lidar_topic,
                lambda msg: self._on_pointcloud(msg, is_chest_lidar=False, is_full_lidar=True),
                be_latest_qos,
            )
            if self.lidar_topic != g1_lidar_topic:
                node.create_subscription(
                    PointCloud2,
                    self.lidar_topic,
                    lambda msg: self._on_pointcloud(msg, is_chest_lidar=False, is_full_lidar=True),
                    be_latest_qos,
                )
        else:
            node.create_subscription(
                PointCloud2,
                full_topic,
                lambda msg: self._on_pointcloud(msg, is_chest_lidar=True, is_full_lidar=True),
                be_latest_qos,
            )
            node.create_subscription(
                PointCloud2,
                down_topic,
                lambda msg: self._on_pointcloud(msg, is_chest_lidar=True, is_full_lidar=False),
                be_latest_qos,
            )
            if self.lidar_topic not in (full_topic, down_topic):
                node.create_subscription(
                    PointCloud2,
                    self.lidar_topic,
                    lambda msg: self._on_pointcloud(msg, is_chest_lidar=True, is_full_lidar=True),
                    be_latest_qos,
                )

        # World-aligned SLAM clouds + C++ terrain_analysis (/terrain_map)
        for world_cloud_topic in ("/cloud_registered", "/registered_scan", "/Laser_map", "/loc/pcd_world", "/unitree/slam_mapping/points"):
            node.create_subscription(
                PointCloud2,
                world_cloud_topic,
                lambda msg, topic=world_cloud_topic: self._on_world_cloud(msg, topic),
                be_stream_qos,
            )
        node.create_subscription(PointCloud2, "/terrain_map", self._on_terrain_map, be_stream_qos)
        try:
            from sensor_msgs.msg import Imu  # type: ignore

            self._imu_qos = imu_qos
            self._imu_msg_cls = Imu
            self._sync_imu_subscription()
        except Exception:
            pass

        # OccupancyGrid (TRANSIENT_LOCAL for latched /map & /dbg_static_map)
        for g_name in dict.fromkeys((self.grid_topic, "/map", "/dbg_static_map")):
            node.create_subscription(OccupancyGrid, g_name, self._on_grid, grid_qos)

        # Multi-camera compressed images (adaptive QoS upgraded once in _refresh_ros_graph if needed)
        for src_key, cam_topic in CAMERA_SOURCE_TOPICS.items():
            sub = node.create_subscription(
                CompressedImage,
                cam_topic,
                lambda m, k=src_key: self._on_compressed_camera(k, m),
                be_latest_qos,
            )
            self._camera_subs[src_key] = (cam_topic, sub, "best_effort")

        # Optional RViz paths, costmaps, prior-map reloc & /initialpose publisher
        try:
            from geometry_msgs.msg import PoseWithCovarianceStamped, TransformStamped  # type: ignore
            from nav_msgs.msg import Path as RosPath  # type: ignore
            from std_msgs.msg import String as RosString  # type: ignore

            self._initialpose_pub = node.create_publisher(PoseWithCovarianceStamped, "/initialpose", 5)
            self._load_prior_map_pub = node.create_publisher(RosString, "/slam/load_prior_map", 5)
            self._trigger_reloc_pub = node.create_publisher(RosString, "/slam/trigger_global_reloc", 5)
            self._mapping_mode_pub = node.create_publisher(RosString, "/slam/mapping_mode", 5)
            try:
                from nav2_msgs.srv import LoadMap as Nav2LoadMap  # type: ignore

                self._nav2_load_map_cli = node.create_client(Nav2LoadMap, "/map_server/load_map")
            except Exception:
                self._nav2_load_map_cli = None
            node.create_subscription(TransformStamped, "/slam/map_to_odom", self._on_map_to_odom, be_latest_qos)
            node.create_subscription(RosString, "/slam/reloc_status", self._on_reloc_status, be_latest_qos)
            for p_name in ("/plan", "/global_plan", "/global_path", "/path"):
                node.create_subscription(RosPath, p_name, lambda m: self._on_path("global", m), be_latest_qos)
            node.create_subscription(RosPath, "/local_plan", lambda m: self._on_path("local", m), be_latest_qos)
        except Exception:
            pass
        for layer_key, c_topic, qos_prof in (
            ("global", "/global_costmap/costmap", grid_qos),
            ("global", "/global_costmap", grid_qos),
            ("local", "/local_costmap/costmap", be_latest_qos),
            ("local", "/costmap_update_map", be_latest_qos),
        ):
            try:
                node.create_subscription(
                    OccupancyGrid, c_topic, lambda m, lk=layer_key: self._on_costmap(lk, m), qos_prof
                )
            except Exception:
                pass

        # Odometry (single BEST_EFFORT subscription per topic — matches RELIABLE & BEST_EFFORT publishers!)
        for odom_topic, src_tag in (
            ("/slam/localized_odom", "prior_reloc"),
            ("/Odometry", "fast_lio"),
            ("/slam/localization/odometry", "official_localization"),
            ("/slam/mapping/odometry", "official_mapping"),
        ):
            node.create_subscription(
                Odometry,
                odom_topic,
                lambda m, st=src_tag: self._on_slam_odom(m, source=st),
                be_stream_qos,
            )

        try:
            from ros2_plugin_proto.msg import RosMsgWrapper  # type: ignore

            node.create_subscription(
                RosMsgWrapper,
                "/mapping_tele/realtime_2d_map/pb_3Aaimdk_2Eprotocol_2EMap2DRealtimeMapData",
                self._on_official_realtime_2d_map,
                be_latest_qos,
            )
        except Exception:
            pass

        node.create_subscription(TFMessage, "/tf", lambda m: self._on_tf(m, False), 50)
        node.create_subscription(TFMessage, "/tf_static", lambda m: self._on_tf(m, True), static_tf_qos)
        node.create_timer(2.0, self._refresh_ros_graph)

    def _sync_imu_subscription(self) -> None:
        node = getattr(self, "_node", None)
        qos = getattr(self, "_imu_qos", None)
        imu_cls = getattr(self, "_imu_msg_cls", None)
        if node is None or qos is None or imu_cls is None:
            return
        with self._lock:
            need_imu = bool(
                self._mapping_active
                or getattr(self, "_session_engine", "") == "lightweight"
                or self.bag_player.is_playing()
            )
        if need_imu and self._imu_sub is None:
            imu_topic = "/utlidar/imu_livox_mid360" if is_g1_robot() else "/aima/hal/sensor/lidar_chest_front/imu"
            try:
                self._imu_sub = node.create_subscription(
                    imu_cls, imu_topic, self._on_lidar_imu, qos
                )
            except Exception:
                self._imu_sub = None
        elif not need_imu and self._imu_sub is not None:
            try:
                node.destroy_subscription(self._imu_sub)
            except Exception:
                pass
            self._imu_sub = None

    def _on_lidar_imu(self, msg: Any) -> None:
        self._topics["lidar_imu"].record()
        try:
            la = msg.linear_acceleration
            av = msg.angular_velocity
            gyro_mag = math.sqrt(float(av.x) ** 2 + float(av.y) ** 2 + float(av.z) ** 2)
            if gyro_mag > 0.14:
                self._imu_motion_seen_mono = time.monotonic()
            if not self.light_odom._enabled:
                return
            st = msg.header.stamp
            stamp_s = float(st.sec) + float(st.nanosec) * 1e-9
            if stamp_s <= 0.0:
                stamp_s = time.monotonic()
            self.light_odom.on_imu(
                float(la.x),
                float(la.y),
                float(la.z),
                float(av.x),
                float(av.y),
                float(av.z),
                stamp_s,
            )
        except Exception:
            pass

    def _is_lightweight_allowed(self) -> bool:
        """Lightweight IMU+2D ICP odometry is quarantined to explicit 'lightweight' mode or bag replay."""
        if self.bag_player.is_playing():
            return True
        with self._lock:
            return bool(self._mapping_active and self.engine_manager._selected == "lightweight")

    def _on_live_cloud_frame(
        self,
        pts_world: Any,
        pose: Tuple[float, float, float],
        pose_z: float,
    ) -> None:
        """Feed each live world-aligned scan into Bayesian log-odds 2D grid (yields to C++ /terrain_map when online)."""
        if self._live_grid_map is None or np is None or pts_world is None or len(pts_world) < 20:
            return
        if (time.monotonic() - self._last_terrain_map_mono) <= 2.5:
            return
        try:
            xyzi = compute_terrain_elevation_xyzi(
                pts_world,
                robot_z=float(pose_z),
                sensor_height_m=0.94,
                max_rel_z=1.45,
            )
            if len(xyzi) == 0:
                return
            with self._live_grid_lock:
                changed = self._live_grid_map.update_from_terrain_points(
                    xyzi,
                    robot_xy=(float(pose[0]), float(pose[1])),
                )
            if changed:
                with self._lock:
                    self._live_grid_version += 1
        except Exception:
            pass

    def _on_terrain_map(self, msg: Any) -> None:
        """Ingest C++ terrainAnalysis `/terrain_map` (x, y, z, intensity=elev_above_ground)."""
        if np is None or self._replay_isolated:
            return
        try:
            xyzi = cloud_xyzi(msg)
            if xyzi is None or len(xyzi) == 0:
                return
            now = time.monotonic()
            with self._lock:
                self._last_terrain_map_mono = now
                self._latest_terrain_xyzi = xyzi
                acc_ok = bool(self._accumulate_enabled or self._mapping_active or self.bag_player.is_playing())
                saved_locked = self._saved_cloud_loaded and (not self._mapping_active) and (not self.bag_player.is_playing())
                pose = self._pose
                reloc_ok = bool(self._reloc_status.get("relocalized"))
                should_dyn = bool(
                    saved_locked
                    and reloc_ok
                    and self.nav_grid is not None
                    and (now - self._last_dyn_obs_mono) >= 0.35
                )
                if should_dyn:
                    self._last_dyn_obs_mono = now
            if should_dyn and self.nav_grid is not None:
                obs_pts = xyzi[xyzi[:, 3] > 0.22][:, :3]
                if len(obs_pts) > 0:
                    obs_map = self._transform_scan_points_to_map(obs_pts)
                    self.nav_grid.update_dynamic_obstacles(
                        obs_map[:, :2],
                        now_mono=now,
                        ttl_s=4.5,
                        robot_xy=(float(pose[0]), float(pose[1])),
                        min_points_per_cell=2 if len(obs_map) >= 30 else 1,
                    )
            if not acc_ok or saved_locked or self._live_grid_map is None:
                return
            with self._live_grid_lock:
                changed = self._live_grid_map.update_from_terrain_points(
                    xyzi,
                    robot_xy=(float(pose[0]), float(pose[1])),
                )
            if changed:
                with self._lock:
                    self._live_grid_version += 1
        except Exception:
            pass

    def _transform_scan_points_to_map(
        self,
        pts: Any,
        *,
        map_to_odom: Optional[Tuple[float, float, float, float]] = None,
        odom_source: Optional[str] = None,
        loc_age_s: Optional[float] = None,
    ) -> Any:
        """Transform odom-frame /cloud_registered scan points into map frame using prior_reloc map->odom TF."""
        if np is None or pts is None or len(pts) == 0:
            return pts
        if map_to_odom is None or odom_source is None or loc_age_s is None:
            with self._lock:
                tx, ty, tz, tyaw = self._map_to_odom
                odom_src = self._external_odom_source
                loc_age = time.monotonic() - self._last_localized_odom_mono
        else:
            tx, ty, tz, tyaw = map_to_odom
            odom_src = odom_source
            loc_age = loc_age_s
        if odom_src != "prior_reloc" and loc_age > 5.0:
            return pts
        if abs(tx) < 1e-4 and abs(ty) < 1e-4 and abs(tz) < 1e-4 and abs(tyaw) < 1e-4:
            return pts
        arr = np.asarray(pts, dtype=np.float32)
        c, s = math.cos(tyaw), math.sin(tyaw)
        out = arr.copy()
        x = arr[:, 0]
        y = arr[:, 1]
        out[:, 0] = np.float32(tx) + np.float32(c) * x - np.float32(s) * y
        out[:, 1] = np.float32(ty) + np.float32(s) * x + np.float32(c) * y
        if out.shape[1] >= 3:
            out[:, 2] = arr[:, 2] + np.float32(tz)
        return out

    @_serialized_session
    def set_synthetic_enabled(self, enabled: bool) -> None:
        want = bool(enabled)
        clear_empty = False
        with self._lock:
            self._allow_synthetic = want
            if (
                not want
                and not self._saved_grid_active
                and not self._saved_cloud_loaded
                and not self.clouds.has_recent_live(max_age_s=4.0)
            ):
                clear_empty = True
                self._grid_meta = None
                self._grid_png = None
                self._grid_gray = None
                self._grid_last_ts = 0.0
                self._proj_cache_key = (-1, -1, -1)
                self._proj_meta = None
                self._proj_png = None
                self._proj_gray = None
                self._synth_costmap_cache.clear()
        if clear_empty:
            self.clouds.clear()

    def unload_active_map(self) -> Dict[str, Any]:
        """Never leave a live localization session pointing at an unloaded map."""
        if self._mapping_active:
            return {'success': False, 'message': '请先停止建图'}
        if self._session_engine:
            stopped = self.stop_localization()
            if not stopped['success']:
                return stopped
        with self._lock:
            prev = self._active_map_name
            self._reset_odom('')
            self._grid_engine = ''
            self._active_map_name = ""
            self._active_prior_map_path = ""
            self._saved_grid_active = False
            self._saved_cloud_loaded = False
            self._grid_meta = None
            self._grid_png = None
            self._grid_gray = None
            self._grid_last_ts = 0.0
            self._proj_cache_key = (-1, -1, -1)
            self._proj_meta = None
            self._proj_png = None
            self._proj_gray = None
            self._live_grid_version = 0
            self._nav_grid_synced_key = (-1, -1)
            self._synth_costmap_cache.clear()
            self._costmaps.clear()
        if self._live_grid_map is not None:
            with self._live_grid_lock:
                self._live_grid_map.clear_terrain()
        self.clouds.clear()
        self._sync_nav_grid()
        return {"success": True, "unloaded": prev, "active_map_name": "", "message": "已卸载当前工作地图"}

    def _on_map_to_odom(self, msg: Any) -> None:
        try:
            tr = msg.transform.translation
            q = msg.transform.rotation
            yaw = math.atan2(2.0 * (q.w * q.z + q.x * q.y), 1.0 - 2.0 * (q.y * q.y + q.z * q.z))
            with self._lock:
                if self._expected_odom() != 'prior_reloc':
                    return
                self._map_to_odom = (float(tr.x), float(tr.y), float(tr.z), float(yaw))
        except Exception:
            pass

    def _on_reloc_status(self, msg: Any) -> None:
        try:
            data = json.loads(str(getattr(msg, "data", "") or "{}"))
            if not isinstance(data, dict):
                return
            reloc = data.get('relocalized') is True
            inlier = float(data.get("inlier_ratio", 0.0) or 0.0)
            rmse = float(data.get("rmse_m", 99.0) or 99.0)
            matched = int(data.get("matched", 0) or 0)
            with self._lock:
                if self._expected_odom() != 'prior_reloc':
                    return
                if data.get('map_path') != self._active_prior_map_path:
                    self._last_localized_odom_mono = 0.
                    self._reloc_status = {'state': 'unavailable', 'mode': 'prior_reloc', 'relocalized': False,
                                          'message': '先验地图不匹配', 'ts': time.time()}
                    return
                self._reloc_status = {
                    "state": "localized" if reloc else "relocalizing",
                    "mode": "prior_reloc",
                    "relocalized": reloc,
                    "inlier_ratio": round(inlier, 3),
                    "rmse_m": round(rmse, 4),
                    "matched": matched,
                    "message": (
                        f"prior_reloc 已收敛（内点 {inlier * 100:.0f}%, RMSE={rmse:.3f}m）"
                        if reloc
                        else f"prior_reloc 正在配准中（内点 {inlier * 100:.0f}%, RMSE={rmse:.3f}m）"
                    ),
                    "ts": time.time(),
                }
        except Exception:
            pass

    def _on_world_cloud(self, msg: Any, topic: str) -> None:
        if self._replay_isolated:
            return
        if not self.bag_player.is_playing():
            if not self._session_engine or self._session_engine == 'lightweight':
                return
            if (topic == '/cloud_registered') != (self._session_engine == 'fast_lio'):
                return
            if time.monotonic() - self._last_external_odom_mono > 1.:
                return
        self._on_pointcloud(msg, is_chest_lidar=False, is_full_lidar=True)

    def _on_pointcloud(self, msg: Any, *, is_chest_lidar: bool = True, is_full_lidar: bool = True) -> None:
        if self._replay_isolated:
            return
        now = time.monotonic()
        if not is_chest_lidar:
            self._last_world_cloud_mono = now
            self._topics["slam_cloud"].record(now)
            with self._lock:
                self._map_locked_to_slam = True
        else:
            if is_full_lidar:
                self._last_full_lidar_mono = now
                self._topics["lidar"].record(now)
            elif (now - self._last_full_lidar_mono) <= 1.5:
                return
            else:
                self._topics["lidar"].record(now)
            if (now - self._last_world_cloud_mono) <= 3.0:
                return
            if is_full_lidar and (now - self._last_lidar_ingest_mono) < 0.18:
                return
            self._last_lidar_ingest_mono = now
        slam_odom_active = bool(self._external_odom_source) and now - self._last_external_odom_mono <= 1.0
        lightweight_ok = self._is_lightweight_allowed()
        self.light_odom.set_external_active(slam_odom_active)
        self.light_odom.set_enabled(lightweight_ok and not slam_odom_active)

        with self._lock:
            acc_enabled = self._accumulate_enabled
            map_locked = self._map_locked_to_slam
            mapping_active = self._mapping_active
            saved_cloud_loaded = self._saved_cloud_loaded
            sel_eng = self.engine_manager._selected
            odom_stuck = bool(self._odom_stuck_warning)
            pose_snap = self._pose
            pose_z_snap = self._pose_z

        bag_playing = self.bag_player.is_playing()
        # P0-1: Protect loaded historical map from live radar overwrite when not actively mapping/replaying
        saved_locked = saved_cloud_loaded and (not mapping_active) and (not bag_playing)

        # Strict anti-smear rules for raw chest LiDAR & world clouds:
        # 1. Never accumulate when IDLE (acc_enabled=False -> live scan preview only, preserving _map)
        # 2. Never overwrite a loaded saved map with live radar while IDLE/navigating
        # 3. Never smear raw scans on top of a world-cloud SLAM map or while waiting for FAST-LIO2
        # 4. Never accumulate when official odom is stuck at (0,0,0)
        eff_slam_odom = slam_odom_active
        eff_fallback_acc = False
        eff_accumulate: Optional[bool] = None
        if is_chest_lidar:
            if map_locked and not slam_odom_active:
                return
            if odom_stuck or not acc_enabled or saved_locked:
                eff_slam_odom = False
                eff_fallback_acc = False
                eff_accumulate = False
            elif slam_odom_active:
                eff_slam_odom = True
                eff_fallback_acc = False
                eff_accumulate = True
            elif lightweight_ok:
                eff_slam_odom = False
                eff_fallback_acc = True
                eff_accumulate = True
            else:
                # Mapping active with official/fast_lio but no external odom yet -> live preview only, no smear!
                eff_slam_odom = False
                eff_fallback_acc = False
                eff_accumulate = False
        else:
            # World-aligned SLAM cloud (/cloud_registered etc.): accumulate only when mapping/replaying or enabled
            eff_accumulate = bool((acc_enabled or mapping_active or bag_playing) and not saved_locked and not odom_stuck)

        self.clouds.push_ros_message(
            msg,
            is_chest_lidar=is_chest_lidar,
            slam_odom_active=eff_slam_odom,
            allow_fallback_accumulate=eff_fallback_acc,
            pose=pose_snap,
            pose_z=pose_z_snap,
            accumulate=eff_accumulate,
        )

    def _on_grid(self, msg: Any) -> None:
        if self._replay_isolated:
            return
        try:
            info = msg.info
            w = int(info.width)
            h = int(info.height)
            res = float(info.resolution)
            if w <= 0 or h <= 0 or res <= 0:
                return
            arr = np.asarray(msg.data, dtype=np.int16).reshape((h, w))
            gray = np.full((h, w), 196, dtype=np.uint8)
            gray[arr == 0] = 248
            free_mask = (arr > 0) & (arr < 50)
            gray[free_mask] = 225
            occ_mask = arr >= 50
            gray[occ_mask] = 28
            flipped = np.ascontiguousarray(np.flipud(gray))
            png_bytes = encode_grayscale_png(w, h, flipped)
            pos = info.origin.position
            q = info.origin.orientation
            yaw = math.atan2(2.0 * (q.w * q.z + q.x * q.y), 1.0 - 2.0 * (q.y * q.y + q.z * q.z))
            meta = {
                "available": True,
                "source": "ros_occupancy_grid",
                "resolution": round(res, 4),
                "width": w,
                "height": h,
                "origin": [round(float(pos.x), 3), round(float(pos.y), 3), round(float(yaw), 4)],
            }
            with self._lock:
                if self._saved_grid_active or self._session_engine == 'fast_lio':
                    return
                self._grid_meta = meta
                self._grid_png = png_bytes
                self._grid_gray = flipped
                self._grid_last_ts = time.monotonic()
                self._saved_grid_active = False
                self._synth_costmap_cache.clear()
                self._nav_grid_synced_key = (-1, -1)
        except Exception:
            pass

    def _on_official_realtime_2d_map(self, msg: Any) -> None:
        """Consume Official MapManager Map2DRealtimeMapData directly (no open-loop local rebuild)."""
        if self._replay_isolated or np is None:
            return
        try:
            raw = bytes(getattr(msg, "data", b"") or b"")
            if not raw:
                return
            from .official_slam_proto import decode_realtime_2d_map
            from .map_editor import decode_grayscale_png

            parsed = decode_realtime_2d_map(raw)
            info = parsed["map_info"]
            map_data = parsed["map_data"]
            res = float(info.get("resolution") or 0.05)
            w = int(info.get("width") or 0)
            h = int(info.get("height") or 0)
            if not map_data or res <= 0:
                return

            if map_data[:8] == b"\x89PNG\r\n\x1a\n":
                gray_img = decode_grayscale_png(map_data)
                h, w = int(gray_img.shape[0]), int(gray_img.shape[1])
                png_bytes = map_data
            elif w > 0 and h > 0 and len(map_data) == w * h:
                raw_arr = np.frombuffer(map_data, dtype=np.int8).reshape((h, w))
                if int(raw_arr.min()) < 0 or int(raw_arr.max()) <= 100:
                    gray = np.full((h, w), 196, dtype=np.uint8)
                    gray[raw_arr == 0] = 248
                    gray[(raw_arr > 0) & (raw_arr < 50)] = 225
                    gray[raw_arr >= 50] = 28
                    gray_img = np.ascontiguousarray(np.flipud(gray))
                else:
                    gray_img = np.ascontiguousarray(np.frombuffer(map_data, dtype=np.uint8).reshape((h, w)))
                png_bytes = encode_grayscale_png(w, h, gray_img)
            else:
                return

            ou = int(info.get("origin_u") or 0)
            ov = int(info.get("origin_v") or 0)
            oang = float(info.get("origin_angle") or 0.0)
            meta = {
                "available": True,
                "source": "official_realtime_2d_map",
                "resolution": round(res, 4),
                "width": w,
                "height": h,
                "origin": [round(-ou * res, 3), round(-(h - ov) * res if ov > 0 else -ov * res, 3), round(oang, 4)],
            }
            with self._lock:
                if self._saved_grid_active or self._session_engine == "fast_lio":
                    return
                self._grid_meta = meta
                self._grid_png = png_bytes
                self._grid_gray = gray_img
                self._grid_last_ts = time.monotonic()
                self._saved_grid_active = False
                self._synth_costmap_cache.clear()
                self._nav_grid_synced_key = (-1, -1)
        except Exception:
            pass

    def list_official_maps(self) -> List[Dict[str, Any]]:
        """List saved Official SLAM maps from /agibot/data/var/MapManagerModule/map.db (+ HTTP RPC)."""
        from .official_slam_proto import list_official_db_maps

        items = list_official_db_maps()
        by_id = {str(m["map_id"]): m for m in items}
        if self._ros_attached:
            ok, data, _ = self._call_official_http_rpc_json(
                "aimdk.protocol.MappingService/GetStoredMapNames",
                payload={"command": 7},
            )
            if ok and isinstance(data, dict):
                mlist = (data.get("data") or {}).get("map_lists") or data.get("map_lists") or []
                for entry in mlist:
                    mid = str(entry.get("map_id") or "").strip()
                    mname = str(entry.get("map_name") or mid).strip()
                    if mid and mid not in by_id:
                        items.append(
                            {
                                "map_id": mid,
                                "map_version": "",
                                "map_name": mname,
                                "is_current": False,
                                "info": {},
                                "dir": "",
                                "has_pcd": False,
                                "has_occupancy_png": False,
                                "has_occupancy_yaml": False,
                            }
                        )
        return items

    def import_official_map(
        self,
        map_id_or_name: str,
        scene_maps_dir: Path,
        *,
        save_name: str = "",
    ) -> Dict[str, Any]:
        """Import Official SLAM's saved occupancy_map.png/yaml and map.pcd directly into scene_maps_dir."""
        import base64
        from .map_editor import classify_grayscale_to_trinary, decode_grayscale_png, write_map_yaml, write_pgm_l
        from .official_slam_proto import load_pcd_xyz

        query = str(map_id_or_name or "").strip()
        if not query:
            raise ValueError("map_id_or_name is required")
        candidates = self.list_official_maps()
        match = None
        for m in candidates:
            if query in (str(m.get("map_id") or ""), str(m.get("map_name") or "")):
                match = m
                break
        if match is None:
            raise FileNotFoundError(f"官方地图库中未找到 '{query}'")

        mid = str(match.get("map_id") or "")
        mdir = Path(match["dir"]) if match.get("dir") else None
        png_bytes = b""
        res = 0.05
        origin = [0.0, 0.0, 0.0]

        if mdir is not None and (mdir / "occupancy_map.png").is_file():
            png_bytes = (mdir / "occupancy_map.png").read_bytes()
        if mdir is not None and (mdir / "occupancy_map.yaml").is_file():
            try:
                import yaml

                ydata = yaml.safe_load((mdir / "occupancy_map.yaml").read_text(encoding="utf-8")) or {}
                res = float(ydata.get("resolution") or res)
                ori = ydata.get("origin")
                if isinstance(ori, (list, tuple)) and len(ori) >= 2:
                    origin = [float(ori[0]), float(ori[1]), float(ori[2]) if len(ori) >= 3 else 0.0]
            except Exception:
                pass

        if not png_bytes and mid.isdigit():
            ok, data, _ = self._call_official_http_rpc_json(
                "aimdk.protocol.MappingService/Get2DWholeMap",
                payload={"command": 5, "map_id": int(mid), "is_map_meta": False},
            )
            if ok and isinstance(data, dict):
                wdata = data.get("data") or data
                res = float(wdata.get("resolution") or res)
                ox = float(wdata.get("origin_x") or 0.0)
                oy = float(wdata.get("origin_y") or 0.0)
                rot = float(wdata.get("rotate_angle") or 0.0)
                origin = [-ox * res, -oy * res, rot]
                raw_md = wdata.get("map_data")
                if isinstance(raw_md, str) and raw_md:
                    try:
                        png_bytes = base64.b64decode(raw_md)
                    except Exception:
                        png_bytes = b""

        if not png_bytes:
            raise FileNotFoundError(f"官方地图 '{query}' 缺少 2D 栅格图 (occupancy_map.png)")

        gray_arr = decode_grayscale_png(png_bytes)
        h_img, w_img = int(gray_arr.shape[0]), int(gray_arr.shape[1])

        base_clean = self._sanitize_map_name(save_name or match.get("map_name") or f"official_{mid}")
        clean = base_clean
        target_dir = scene_maps_dir / clean
        if target_dir.exists():
            clean = self._sanitize_map_name(f"{base_clean}_{time.strftime('%H%M%S')}")
            target_dir = scene_maps_dir / clean
        target_dir.mkdir(parents=True, exist_ok=False)

        (target_dir / "map.png").write_bytes(png_bytes)
        try:
            write_pgm_l(target_dir / "map.pgm", classify_grayscale_to_trinary(gray_arr))
        except Exception:
            pass
        write_map_yaml(
            target_dir / "map.yaml",
            resolution=res,
            origin=origin,
            image="map.pgm" if (target_dir / "map.pgm").is_file() else "map.png",
        )

        pts_count = 0
        has_cloud = False
        if mdir is not None and (mdir / "map.pcd").is_file() and np is not None:
            pts = load_pcd_xyz(mdir / "map.pcd")
            if len(pts) > 0:
                np.save(target_dir / "cloud.npy", pts)
                pts_count = int(len(pts))
                has_cloud = True

        meta = {
            "name": clean,
            "official_map_id": mid,
            "official_map_name": str(match.get("map_name") or ""),
            "map_version": hashlib.sha256(png_bytes).hexdigest()[:12],
            "source": "official_slam_import",
            "resolution": res,
            "width": w_img,
            "height": h_img,
            "origin": origin,
            "has_cloud": has_cloud,
            "point_count": pts_count,
        }
        (target_dir / "meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
        return {
            "success": True,
            "name": clean,
            "point_count": pts_count,
            "has_cloud": has_cloud,
            "message": f"已导入官方建图成果「{clean}」（{w_img}×{h_img}，{pts_count:,} 点）",
        }

    def _on_path(self, kind: str, msg: Any) -> None:
        try:
            pts: List[List[float]] = []
            poses = list(getattr(msg, "poses", ()) or ())
            stride = max(1, len(poses) // 250)
            for ps in poses[::stride]:
                p = ps.pose.position
                pts.append([round(float(p.x), 3), round(float(p.y), 3)])
            with self._lock:
                if kind == "global":
                    self._global_path = pts
                else:
                    self._local_path = pts
        except Exception:
            pass

    def _on_costmap(self, layer: str, msg: Any) -> None:
        if np is None or COSTMAP_LUT is None:
            return
        try:
            info = msg.info
            w = int(info.width)
            h = int(info.height)
            res = float(info.resolution)
            if w <= 0 or h <= 0 or res <= 0:
                return
            arr = np.asarray(msg.data, dtype=np.int16).reshape((h, w))
            rgba = COSTMAP_LUT[np.clip(arr, -1, 100) + 1]
            png_bytes = encode_rgba_png(w, h, np.flipud(rgba))
            pos = info.origin.position
            q = info.origin.orientation
            yaw = math.atan2(2.0 * (q.w * q.z + q.x * q.y), 1.0 - 2.0 * (q.y * q.y + q.z * q.z))
            meta = {
                "available": True,
                "layer": layer,
                "source": "ros_costmap",
                "resolution": round(res, 4),
                "width": w,
                "height": h,
                "origin": [round(float(pos.x), 3), round(float(pos.y), 3), round(float(yaw), 4)],
            }
            with self._lock:
                self._costmap_seq += 1
                self._costmaps[layer] = (meta, png_bytes, self._costmap_seq, time.monotonic())
        except Exception:
            pass

    def _normalize_camera_frame(
        self,
        raw_bytes: bytes,
        source: str,
        *,
        max_width: int = 768,
        quality: int = 72,
    ) -> Tuple[bytes, int, int, bool]:
        rot_deg = self.vision_rotate_deg if source == "rgbd_head" else 0
        cv2 = self._get_cv2()
        if cv2 is None or np is None or not raw_bytes:
            return raw_bytes, 0, 0, (rot_deg == 0)
        try:
            arr = np.frombuffer(raw_bytes, dtype=np.uint8)
            img = cv2.imdecode(arr, cv2.IMREAD_COLOR)
            if img is None:
                return raw_bytes, 0, 0, False
            if rot_deg == 180:
                img = cv2.rotate(img, cv2.ROTATE_180)
            elif rot_deg == 90:
                img = cv2.rotate(img, cv2.ROTATE_90_CLOCKWISE)
            elif rot_deg == 270:
                img = cv2.rotate(img, cv2.ROTATE_90_COUNTERCLOCKWISE)
            h, w = img.shape[:2]
            if max_width > 0 and w > max_width:
                nh = max(1, int(round(h * (max_width / float(w)))))
                img = cv2.resize(img, (max_width, nh), interpolation=cv2.INTER_AREA)
                h, w = img.shape[:2]
            is_jpeg = len(raw_bytes) >= 2 and raw_bytes[0] == 0xFF and raw_bytes[1] == 0xD8
            if is_jpeg and rot_deg == 0 and len(raw_bytes) <= 90_000 and w <= max_width:
                return raw_bytes, int(w), int(h), True
            ok, enc = cv2.imencode(".jpg", img, [int(cv2.IMWRITE_JPEG_QUALITY), int(quality)])
            return (bytes(enc), int(w), int(h), True) if ok else (raw_bytes, int(w), int(h), True)
        except Exception:
            return raw_bytes, 0, 0, (rot_deg == 0)

    def _on_compressed_camera(self, source: str, msg: Any) -> None:
        stat_key = {
            "rgb_front": "cam_front",
            "rgbd_head": "cam_rgbd",
            "rgb_rear": "cam_rear",
        }.get(source)
        if stat_key and stat_key in self._topics:
            self._topics[stat_key].record()
        data = bytes(getattr(msg, "data", b"") or b"")
        if not data:
            return
        now_wall = time.time()
        with self._lock:
            self._camera_seq += 1
            self._camera_raw[source] = (data, now_wall, self._camera_seq)

    def _expected_odom(self) -> str:
        if self._session_engine == 'official':
            return 'official_mapping' if self._mapping_active else 'official_localization'
        if self._session_engine == 'fast_lio':
            return 'prior_reloc' if self._active_prior_map_path and not self._mapping_active else 'fast_lio'
        return ''

    def _reset_odom(self, engine: str) -> None:
        # Called under _lock. A previous session cannot confirm a new map.
        self._session_engine = engine
        self._last_external_odom_mono = self._last_localized_odom_mono = 0.
        self._external_odom_source = self._odom_stuck_warning = ''
        self._odom_stamp_ns = 0
        self._unchanged_since = 0.
        self._map_to_odom = (0., 0., 0., 0.)
        self._reloc_status = {'state': 'idle', 'mode': '', 'message': '', 'ts': None}

    def _on_slam_odom(self, msg: Any, *, source: str) -> None:
        if self._replay_isolated:
            return
        now = time.monotonic()
        try:
            stamp = msg.header.stamp
            ns = stamp.sec * 10**9 + stamp.nanosec
            if abs(time.time_ns() - ns) > 10**9:
                return
            p = msg.pose.pose.position
            q = msg.pose.pose.orientation
            px, py, pz = float(p.x), float(p.y), float(getattr(p, "z", 0.0) or 0.0)
            roll, pitch, yaw = rpy_from_quaternion(float(q.x), float(q.y), float(q.z), float(q.w))
            if not all(map(math.isfinite, (px, py, pz, roll, pitch, yaw))) or not .9 < math.hypot(q.x,q.y,q.z,q.w) < 1.1:
                return
            with self._lock:
                if source != self._expected_odom() or ns <= self._odom_stamp_ns:
                    return
                self._odom_stamp_ns = ns
                if not self._unchanged_since or (px, py, yaw) != self._pose:
                    self._unchanged_since = now
                    self._odom_stuck_warning = ""
                elif self._odom_stuck_warning or (now - self._imu_motion_seen_mono < 1. and now - self._unchanged_since >= 3.):
                    self._odom_stuck_warning = f"{source} 运动时位姿冻结，已暂停累积"
                    self._last_external_odom_mono = self._last_localized_odom_mono = 0.
                    return
                if source == 'prior_reloc':
                    self._last_localized_odom_mono = now
                elif source == 'official_localization':
                    self._last_localized_odom_mono = now
                    if not self._reloc_status.get('relocalized') or self._reloc_status.get('mode') != 'official':
                        self._reloc_status = {
                            'state': 'localized',
                            'mode': 'official',
                            'relocalized': True,
                            'message': '官方 SLAM 定位已收敛 (/slam/localization/odometry)',
                            'ts': time.time(),
                        }
                self._last_external_odom_mono = now
                self._external_odom_source = source
                self._pose_z = pz
            self._topics["slam_odom"].record(now)
            self.clouds.record_pose_6dof(ns, px, py, pz, roll, pitch, yaw)
            self.light_odom.set_external_slam_pose(px, py, yaw)
            self.record_pose(px, py, yaw)
        except Exception:
            pass

    def _on_tf(self, msg: Any, static: bool) -> None:
        now = time.monotonic()
        with self._lock:
            for tr in getattr(msg, "transforms", ()):
                parent = str(tr.header.frame_id or "").strip().lstrip("/")
                child = str(tr.child_frame_id or "").strip().lstrip("/")
                key = (parent, child)
                edge = self._tf_edges.setdefault(key, {"static": static, "last": now, "stamps": deque(maxlen=250)})
                edge["static"] = static
                edge["last"] = now
                edge["stamps"].append(now)

    def _refresh_ros_graph(self) -> None:
        node = self._node
        if node is None:
            return
        try:
            names = [ns.rstrip("/") + "/" + n for n, ns in node.get_node_names_and_namespaces()]
            srvs = dict(node.get_service_names_and_types())
            has_mapping_srv = any("MappingService" in s for s in srvs)
            has_reloc_srv = any("RelocalizationService" in s for s in srvs)
            topics_types = dict(node.get_topic_names_and_types())
            for stat in self._topics.values():
                if stat.name in topics_types:
                    pubs = node.get_publishers_info_by_topic(stat.name)
                    stat.publishers = len(pubs)
                    if stat.sub is None and stat.key in ("mc_state", "pnc_response"):
                        try:
                            from rosidl_runtime_py.utilities import get_message  # type: ignore

                            msg_cls = get_message(topics_types[stat.name][0])
                            stat.sub = node.create_subscription(
                                msg_cls,
                                stat.name,
                                lambda _raw, s=stat: s.record(),
                                choose_ros_qos(stat, pubs),
                                raw=True,
                            )
                        except Exception:
                            stat.sub = False
            try:
                from rclpy.qos import DurabilityPolicy, HistoryPolicy, QoSProfile, ReliabilityPolicy  # type: ignore
                from sensor_msgs.msg import CompressedImage  # type: ignore

                for src_key, (cam_topic, cam_sub, cur_mode) in list(self._camera_subs.items()):
                    if cur_mode == "reliable" or cam_topic not in topics_types:
                        continue
                    pubs = node.get_publishers_info_by_topic(cam_topic)
                    if pubs and all(p.qos_profile.reliability == ReliabilityPolicy.RELIABLE for p in pubs):
                        with self._lock:
                            has_rx = (src_key in self._camera_raw) or (src_key in self._camera_frames)
                        if not has_rx:
                            try:
                                node.destroy_subscription(cam_sub)
                            except Exception:
                                pass
                            rel_qos = QoSProfile(
                                depth=1,
                                history=HistoryPolicy.KEEP_LAST,
                                reliability=ReliabilityPolicy.RELIABLE,
                                durability=DurabilityPolicy.VOLATILE,
                            )
                            new_sub = node.create_subscription(
                                CompressedImage,
                                cam_topic,
                                lambda m, k=src_key: self._on_compressed_camera(k, m),
                                rel_qos,
                            )
                            self._camera_subs[src_key] = (cam_topic, new_sub, "reliable")
            except Exception:
                pass
            with self._lock:
                self._ros_nodes = sorted(names)
                self._official_mapping_available = has_mapping_srv
                self._official_reloc_available = has_reloc_srv
        except Exception:
            pass

    def record_pose(self, x: float, y: float, yaw: float) -> None:
        with self._lock:
            self._pose = (float(x), float(y), float(yaw))
            # P1-8: Invalidate cached synthesized local costmap once robot moves >= 0.15m
            if math.hypot(float(x) - self._last_costmap_pose[0], float(y) - self._last_costmap_pose[1]) >= 0.15:
                self._synth_costmap_cache.pop("local", None)
                self._last_costmap_pose = (float(x), float(y))
            if not self._trajectory:
                self._trajectory.append((round(x, 3), round(y, 3), round(yaw, 3)))
                return
            lx, ly, lyaw = self._trajectory[-1]
            if math.hypot(x - lx, y - ly) >= 0.08 or abs(math.atan2(math.sin(yaw - lyaw), math.cos(yaw - lyaw))) >= 0.15:
                self._trajectory.append((round(x, 3), round(y, 3), round(yaw, 3)))

    def record_head_yaw(self, yaw_rad: float) -> None:
        with self._lock:
            self._head_yaw_rad = float(yaw_rad)

    def record_topic_event(self, key: str) -> None:
        stat = self._topics.get(key)
        if stat is not None:
            stat.record()

    def set_fallback_camera_b64(self, image_b64: str) -> None:
        raw_str = str(image_b64 or "").strip()
        if not raw_str:
            return
        if raw_str.startswith("data:") and "," in raw_str:
            raw_str = raw_str.split(",", 1)[1]
        try:
            raw = base64.b64decode(raw_str, validate=False)
        except Exception:
            return
        if raw:
            with self._lock:
                self._fallback_frame = (raw, time.time())

    # -----------------------------------------------------------------------
    # PointCloud, Grid & Trajectory Queries
    # -----------------------------------------------------------------------

    def set_accumulate_enabled(self, enabled: bool) -> Dict[str, Any]:
        want = bool(enabled)
        with self._lock:
            self._accumulate_enabled = want
            if want:
                self._saved_cloud_loaded = False
        # P0-1: Turning accumulation off preserves existing 3D map (use clear_pointcloud() to wipe)
        return {
            "success": True,
            "accumulate_enabled": want,
            "message": "已开启历史点云累计建图模式" if want else "已暂停历史点云累计（保留已有 3D 地图，仅更新实时雷达）",
        }

    def get_pointcloud_bin(
        self,
        *,
        mode: str = "map",
        client_epoch: int = -1,
        offset: int = 0,
        max_points: int = 50_000,
    ) -> bytes:
        with self._lock:
            pose = self._pose
            ros_attached = self._ros_attached
            saved_loaded = self._saved_cloud_loaded or self._saved_grid_active
            allow_synth = self._allow_synthetic
            map_to_odom_snap = self._map_to_odom
            odom_src_snap = self._external_odom_source
            loc_age_snap = time.monotonic() - self._last_localized_odom_mono
        # Guard synthetic 18F injection strictly to explicit simulation mode when no saved map is loaded!
        synthetic = allow_synth and (not ros_attached) and (not saved_loaded) and (not self.clouds.has_recent_live(max_age_s=4.0))
        if synthetic:
            scan = self.synthetic.scan_around(pose[0], pose[1], radius_m=10.5)
            self.clouds.ingest_xyz(scan, frame_id="map", pose=pose, accumulate_map=True)
        elif self.clouds.has_recent_live(max_age_s=4.0):
            self.clouds._drain_pending(pose)
            with self._lock:
                locked_slam = self._map_locked_to_slam
                ext_odom_recent = (time.monotonic() - self._last_external_odom_mono) <= 3.0
            if self.light_odom.odom_source == "imu_icp" and not locked_slam and not ext_odom_recent:
                est_pose = self.light_odom.pose
                self.record_pose(est_pose[0], est_pose[1], est_pose[2])
                pose = est_pose
        live_tx = None
        if str(mode).strip().lower() == "live":
            live_tx = lambda pts: self._transform_scan_points_to_map(
                pts,
                map_to_odom=map_to_odom_snap,
                odom_source=odom_src_snap,
                loc_age_s=loc_age_snap,
            )
        return self.clouds.pull_binary(
            mode=mode,
            client_epoch=client_epoch,
            offset=offset,
            max_points=max_points,
            pose=pose,
            synthetic=synthetic,
            transform_live_fn=live_tx,
        )

    @_serialized_session
    def clear_pointcloud(self) -> Dict[str, Any]:
        if self._ros_attached and self._expected_odom() == 'prior_reloc':
            return {'success': False, 'message': '请先停止先验定位再清空地图'}
        epoch = self.clouds.clear()
        self.light_odom.reset()
        if self.nav_grid is not None:
            self.nav_grid.clear_terrain()
        if self._live_grid_map is not None:
            with self._live_grid_lock:
                self._live_grid_map.clear_terrain()
        with self._lock:
            self._live_grid_version = 0
            self._trajectory.clear()
            self._global_path.clear()
            self._local_path.clear()
            self._proj_cache_key = (-1, -1, -1)
            self._nav_grid_synced_key = (-1, -1)
            self._proj_meta = None
            self._proj_png = None
            self._proj_gray = None
            # P0-2 / P1-8: Fully reset saved grid, ROS grid cache, and costmap caches
            self._saved_grid_active = False
            self._saved_cloud_loaded = False
            self._active_map_name = self._active_prior_map_path = ''
            if not self._mapping_active:
                self._grid_engine = ''
            self._grid_meta = None
            self._grid_png = None
            self._grid_gray = None
            self._grid_last_ts = 0.0
            self._synth_costmap_cache.clear()
            self._costmaps.clear()
            self._map_locked_to_slam = False
            self._last_world_cloud_mono = 0.0
            self._ext_odom_zero_since = None
            self._odom_stuck_warning = ""
        return {"success": True, "epoch": epoch, "message": "已清空累计 3D 点云、2D 栅格、代价图与历史轨迹"}

    def _resolve_grid_with_array(self) -> Tuple[Dict[str, Any], bytes, Optional[Any]]:
        with self._lock:
            pose = self._pose
            pose_z = self._pose_z
            ros_attached = self._ros_attached
            saved_grid_active = self._saved_grid_active
            if self._grid_meta is not None and self._grid_png is not None and (
                saved_grid_active or (time.monotonic() - self._grid_last_ts) <= 30.0
            ):
                return dict(self._grid_meta), self._grid_png, self._grid_gray
            traj_xy = [(p[0], p[1]) for p in self._trajectory] if self._trajectory else None
        # P0-3: Explicitly drain any queued ROS PointCloud2 frames before projecting 2D grid
        if self.clouds.has_recent_live(max_age_s=6.0):
            self.clouds.drain_pending(pose=pose)

        # Prefer OpenLoong-style live Bayesian log-odds + 2D polar raytrace grid when actively updated
        with self._lock:
            live_ver = self._live_grid_version
            cloud_epoch = self.clouds._epoch
        if self._live_grid_map is not None and live_ver > 0:
            live_cache_key = (cloud_epoch, live_ver, -2)
            with self._lock:
                if self._proj_cache_key == live_cache_key and self._proj_meta is not None and self._proj_png is not None:
                    return dict(self._proj_meta), self._proj_png, self._proj_gray
            with self._live_grid_lock:
                live_meta, live_gray = self._live_grid_map.to_cropped_grayscale_grid(margin_m=0.8)
            if live_meta is not None and live_gray is not None:
                live_png = encode_grayscale_png(int(live_meta["width"]), int(live_meta["height"]), live_gray)
                live_meta["pose"] = {"x": round(pose[0], 3), "y": round(pose[1], 3), "yaw": round(pose[2], 3)}
                with self._lock:
                    self._proj_cache_key = live_cache_key
                    self._proj_meta = dict(live_meta)
                    self._proj_png = live_png
                    self._proj_gray = live_gray
                    self._synth_costmap_cache.clear()
                return live_meta, live_png, live_gray

        pts = self.clouds.map_points_copy()
        if self._allow_synthetic and (not ros_attached) and (not self.clouds.has_recent_live(max_age_s=4.0)) and len(pts) == 0:
            return self.synthetic.get_grid_with_array()
        traj_len = len(traj_xy) if traj_xy else 0
        with self._lock:
            cache_key = (self.clouds._epoch, len(pts), traj_len)
            if self._proj_cache_key == cache_key and self._proj_meta is not None and self._proj_png is not None:
                return dict(self._proj_meta), self._proj_png, self._proj_gray
        meta, png_bytes, gray_arr = project_points_to_grid_with_array(
            pts,
            res=0.10,
            obs_min=0.22,
            obs_max=1.45,
            ground_tol=0.18,
            robot_z=pose_z,
            trajectory_xy=traj_xy,
            clear_radius_m=0.25,
        )
        meta["pose"] = {"x": round(pose[0], 3), "y": round(pose[1], 3), "yaw": round(pose[2], 3)}
        with self._lock:
            self._proj_cache_key = cache_key
            self._proj_meta = dict(meta)
            self._proj_png = png_bytes
            self._proj_gray = gray_arr
            # P1-8: Invalidate synthesized costmap cache whenever 2D projected grid updates
            self._synth_costmap_cache.clear()
        return meta, png_bytes, gray_arr

    def _resolve_grid(self) -> Tuple[Dict[str, Any], bytes]:
        meta, png_bytes, _gray = self._resolve_grid_with_array()
        return meta, png_bytes

    def _sync_nav_grid(self) -> Optional[PersistentGridMap]:
        """Synchronize persistent A* & RViz costmap grid directly from uint8 gray array (zero PNG decode)."""
        if self.nav_grid is None or np is None:
            return None
        grid_meta, grid_png, grid_gray = self._resolve_grid_with_array()
        if not grid_meta.get("available"):
            return None if self._ros_attached else self.nav_grid
        with self._lock:
            key = (
                str(grid_meta.get("source") or ""),
                grid_meta.get('map_version'),
                len(grid_png),
                grid_meta.get("width"),
                grid_meta.get("height"),
                self._live_grid_version,
            )
            if self._nav_grid_synced_key == key and self.nav_grid.has_data():
                return self.nav_grid
        try:
            if grid_gray is None:
                from .map_editor import decode_grayscale_png

                grid_gray = decode_grayscale_png(grid_png)
            ori = list(grid_meta.get("origin", [0.0, 0.0, 0.0]))
            if self._ros_attached and (abs(float(ori[2])) > 1e-5 or grid_gray is None or min(grid_gray.shape) < 4):
                return None
            res = max(0.05, float(grid_meta.get("resolution", 0.15)))
            self.nav_grid.load_from_grayscale_grid(
                grid_gray,
                resolution=res,
                origin_x=float(ori[0]) if len(ori) > 0 else 0.0,
                origin_y=float(ori[1]) if len(ori) > 1 else 0.0,
            )
            with self._lock:
                self._nav_grid_synced_key = key
        except Exception:
            return None
        return self.nav_grid

    @_serialized_session
    def plan_global_path(
        self,
        goal_x: float,
        goal_y: float,
        *,
        start_pose: Optional[Tuple[float, float]] = None,
    ) -> Dict[str, Any]:
        with self._lock:
            now_mono = time.monotonic()
            sx, sy = start_pose if start_pose is not None else (self._pose[0], self._pose[1])
            fastlio_prior_ok = (
                self._session_engine == 'fast_lio'
                and bool(self._active_prior_map_path)
                and self._external_odom_source == 'prior_reloc'
                and bool(self._reloc_status.get('relocalized'))
                and (now_mono - self._last_localized_odom_mono <= 1.5)
            )
            official_loc_ok = (
                self._session_engine == 'official'
                and not self._saved_grid_active
                and self._external_odom_source == 'official_localization'
                and bool(self._reloc_status.get('relocalized'))
                and (now_mono - self._last_localized_odom_mono <= 1.5)
            )
            fastlio_live_ok = (
                self._session_engine == 'fast_lio'
                and not self._saved_grid_active
                and not self._active_prior_map_path
                and self._external_odom_source == 'fast_lio'
                and (now_mono - self._last_external_odom_mono <= 1.5)
            )
            ready_for_real_nav = (
                not self._mapping_active
                and not self._odom_stuck_warning
                and not self.bag_player.is_playing()
                and (fastlio_prior_ok or official_loc_ok or fastlio_live_ok)
            )
            if self._ros_attached and not ready_for_real_nav:
                return {'success': False, 'path': [], 'reason': 'map_localization_unavailable'}
        gx, gy = float(goal_x), float(goal_y)
        grid = self._sync_nav_grid()
        if grid is None or not grid.has_data():
            if self._ros_attached:
                return {'success': False, 'path': [], 'reason': 'navigation_grid_unavailable'}
            straight = [[round(sx, 3), round(sy, 3)], [round(gx, 3), round(gy, 3)]]
            with self._lock:
                self._global_path = straight
            return {
                "success": True,
                "path": straight,
                "reason": "no_grid_straight_line",
                "snapped_goal": [round(gx, 3), round(gy, 3)],
            }
        grid.expire_dynamic_obstacles(now_mono)
        if self._ros_attached:
            six, siy = grid.world_to_grid(sx, sy)
            if not grid.in_bounds(six, siy):
                return {'success': False, 'path': [], 'reason': 'start_blocked'}
            start_escaped = snap_start_cell(grid, (six, siy), escape_radius_m=0.68)
            if start_escaped is None or not grid.observed[start_escaped[1], start_escaped[0]]:
                return {'success': False, 'path': [], 'reason': 'start_blocked'}
            gix, giy = grid.world_to_grid(gx, gy)
            if not grid.in_bounds(gix, giy) or grid.raw_occ[giy, gix] or not grid.observed[giy, gix]:
                return {'success': False, 'path': [], 'reason': 'goal_blocked'}
            res = plan_path_world(
                grid,
                (sx, sy),
                (gx, gy),
                escape_radius_m=0.68,
                snap_radius_m=0.40 if grid.lethal[giy, gix] else 0.0,
            )
        else:
            res = plan_path_world(grid, (sx, sy), (gx, gy))
        if not res.success or not res.path_world:
            return {
                "success": False,
                "path": [],
                "reason": res.reason,
                "snapped_goal": [round(res.snapped_goal[0], 3), round(res.snapped_goal[1], 3)],
            }
        pts = [[round(p[0], 3), round(p[1], 3)] for p in res.path_world]
        with self._lock:
            self._global_path = pts
        return {
            "success": True,
            "path": pts,
            "reason": "ok",
            "snapped_goal": [round(res.snapped_goal[0], 3), round(res.snapped_goal[1], 3)],
        }

    def replan_path_with_obstacle(
        self,
        goal_x: float,
        goal_y: float,
        *,
        start_pose: Optional[Tuple[float, float]] = None,
        obstacle_points_xy: Optional[List[Tuple[float, float]]] = None,
        ttl_s: float = 10.0,
    ) -> Dict[str, Any]:
        """Inject fresh obstacle block(s) into dynamic costmap and recompute detour path."""
        grid = self._sync_nav_grid()
        if grid is not None and obstacle_points_xy and np is not None:
            with self._lock:
                pose = self._pose
            grid.update_dynamic_obstacles(
                np.asarray(obstacle_points_xy, dtype=np.float64),
                now_mono=time.monotonic(),
                ttl_s=ttl_s,
                robot_xy=(float(pose[0]), float(pose[1])),
                min_points_per_cell=1,
            )
        return self.plan_global_path(goal_x, goal_y, start_pose=start_pose)

    def clear_planned_path(self) -> None:
        with self._lock:
            self._global_path.clear()
            self._local_path.clear()

    def _ensure_discovery_worker(self) -> None:
        if self._discovery_thread is not None and self._discovery_thread.is_alive():
            return
        self._discovery_stop.clear()
        t = threading.Thread(target=self._discovery_loop, daemon=True)
        self._discovery_thread = t
        t.start()

    def _discovery_loop(self) -> None:
        while not self._discovery_stop.is_set():
            with self._lock:
                pose = self._pose
            st = self.object_discovery.status()
            if not st.get("enabled"):
                self._discovery_stop.wait(0.6)
                continue
            self.scan_open_vocab_once(pose=pose)
            self._discovery_stop.wait(max(0.8, float(st.get("interval_s") or 2.0)))

    def scan_open_vocab_once(
        self,
        *,
        pose: Optional[Tuple[float, float, float]] = None,
        source: str = "rgb_front",
    ) -> Dict[str, Any]:
        with self._lock:
            eff_pose = pose if pose is not None else self._pose
            eff_z = float(self._pose_z)
            head_yaw = float(getattr(self, "_head_yaw_rad", 0.0) or 0.0)
            unlocalized_block = bool(
                self._ros_attached
                and self._saved_cloud_loaded
                and not self._mapping_active
                and not self._reloc_status.get("relocalized")
            )
        if unlocalized_block:
            return {
                "ok": True,
                "detected": 0,
                "skipped": "unlocalized",
                "objects": self.object_discovery.list_objects(include_thumbnails=False),
            }
        used_src = source
        fresh = self._get_lazy_camera_frame(source, max_age_s=2.5)
        if fresh is None:
            used_src = "rgbd_head"
            fresh = self._get_lazy_camera_frame("rgbd_head", max_age_s=2.5)
        if fresh is None:
            snap = self.get_camera_snapshot(source)
            if not snap.get("available") or not snap.get("image_b64"):
                snap = self.get_camera_snapshot("rgbd_head")
            if not snap.get("available") or not snap.get("image_b64"):
                return {"ok": False, "detected": 0, "error": "no_camera_frame"}
            try:
                jpeg_bytes = base64.b64decode(str(snap["image_b64"]))
                used_src = str(snap.get("camera_id") or source)
            except Exception as exc:
                return {"ok": False, "detected": 0, "error": str(exc)}
        else:
            jpeg_bytes = fresh[0]

        base_pts = None
        if np is not None:
            try:
                with self.clouds._lock:
                    scan_copy = (
                        self.clouds._scan_pts.copy()
                        if self.clouds._scan_pts is not None and len(self.clouds._scan_pts) > 0
                        else None
                    )
                if scan_copy is not None and len(scan_copy) > 0:
                    map_pts = self._transform_scan_points_to_map(scan_copy)
                    rx, ry, ryaw = float(eff_pose[0]), float(eff_pose[1]), float(eff_pose[2])
                    dx = map_pts[:, 0] - np.float32(rx)
                    dy = map_pts[:, 1] - np.float32(ry)
                    dz = map_pts[:, 2] - np.float32(eff_z)
                    c = float(math.cos(-ryaw))
                    s = float(math.sin(-ryaw))
                    bx = c * dx - s * dy
                    by = s * dx + c * dy
                    base_pts = np.column_stack((bx, by, dz)).astype(np.float32, copy=False)
            except Exception:
                base_pts = None

        grid = self._sync_nav_grid()
        return self.object_discovery.run_detection_on_frame(
            jpeg_bytes,
            robot_pose=eff_pose,
            camera_id=used_src,
            head_yaw_rad=head_yaw,
            lidar_points_base=base_pts,
            nav_grid=grid,
            localized=True,
        )

    def get_grid_meta(self) -> Dict[str, Any]:
        meta, _ = self._resolve_grid()
        return meta

    def get_robot_pose(self) -> Tuple[float, float, float]:
        with self._lock:
            return (float(self._pose[0]), float(self._pose[1]), float(self._pose[2]))

    def get_grid_png(self) -> bytes:
        _, png_bytes = self._resolve_grid()
        return png_bytes

    # -----------------------------------------------------------------------
    # Multi-Camera & MJPEG Stream (zero base64 round-trip on MJPEG path)
    # -----------------------------------------------------------------------

    def _get_cv2(self) -> Any:
        if not self._cv2_checked:
            self._cv2_checked = True
            try:
                import cv2  # type: ignore

                self._cv2_mod = cv2
            except Exception:
                self._cv2_mod = None
        return self._cv2_mod

    def _synthetic_camera_jpeg(self, source: str, *, offline: bool = False) -> bytes:
        cv2 = self._get_cv2()
        if cv2 is not None:
            with self._lock:
                rx, ry, ryaw = self._pose
            canvas = np.zeros((270, 480, 3), dtype=np.uint8)
            canvas[:, :] = (24, 30, 46)
            if offline:
                cv2.putText(canvas, f"Camera Offline [{source}]", (18, 46), cv2.FONT_HERSHEY_SIMPLEX, 0.72, (248, 113, 113), 2)
                cv2.putText(canvas, "Waiting for ROS compressed stream...", (18, 86), cv2.FONT_HERSHEY_SIMPLEX, 0.52, (148, 163, 184), 1)
            else:
                cv2.putText(canvas, f"X2 Sim Cam [{source}]", (18, 42), cv2.FONT_HERSHEY_SIMPLEX, 0.75, (56, 189, 248), 2)
                cv2.putText(
                    canvas,
                    f"Pose x={rx:.2f}m y={ry:.2f}m yaw={math.degrees(ryaw):+.1f}deg",
                    (18, 86),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.55,
                    (203, 213, 225),
                    1,
                )
                cx = int(240 + max(-180, min(180, rx * 8)))
                cy = int(175 - max(-65, min(65, ry * 6)))
                cv2.circle(canvas, (cx, cy), 12, (34, 211, 238), 2)
                cv2.line(canvas, (cx, cy), (int(cx + 22 * math.cos(ryaw)), int(cy - 22 * math.sin(ryaw))), (34, 211, 238), 2)
            ok, enc = cv2.imencode(".jpg", canvas, [int(cv2.IMWRITE_JPEG_QUALITY), 72])
            if ok:
                return bytes(enc)
        return (
            b"\xff\xd8\xff\xe0\x00\x10JFIF\x00\x01\x01\x00\x00\x01\x00\x01\x00\x00"
            b"\xff\xdb\x00C\x00\x08\x06\x06\x07\x06\x05\x08\x07\x07\x07\t\t\x08\n\x0c"
            b"\x14\r\x0c\x0b\x0b\x0c\x19\x12\x13\x0f\x14\x1d\x1a\x1f\x1e\x1d\x1a\x1c"
            b"\x1c $.' \",#\x1c\x1c(7),01444\x1f'9=82<.342\xff\xc0\x00\x0b\x08\x00"
            b"\x01\x00\x01\x01\x01\x11\x00\xff\xc4\x00\x14\x00\x01\x00\x00\x00\x00"
            b"\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\t\xff\xc4\x00\x14\x10\x01"
            b"\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\xff"
            b"\xda\x00\x08\x01\x01\x00\x00?\x00T\xdf\xff\xd9"
        )

    def _get_lazy_camera_frame(self, src: str, max_age_s: float = 2.5) -> Optional[Tuple[bytes, float, int, int, int]]:
        now_wall = time.time()
        with self._lock:
            raw_entry = self._camera_raw.get(src)
            enc_entry = self._camera_encoded.get(src)
            legacy_entry = self._camera_frames.get(src)

        if raw_entry is not None:
            raw_bytes, ts, seq = raw_entry
            if (now_wall - ts) > max_age_s:
                return None
            if enc_entry is not None and enc_entry[0] == seq:
                return enc_entry[1], enc_entry[2], enc_entry[3], enc_entry[4], seq
            norm_bytes, w, h, _ = self._normalize_camera_frame(raw_bytes, src, max_width=640, quality=68)
            with self._lock:
                self._camera_encoded[src] = (seq, norm_bytes, ts, w, h)
                self._camera_frames[src] = (norm_bytes, ts, True, w, h)
            return norm_bytes, ts, w, h, seq

        if legacy_entry is not None and (now_wall - legacy_entry[1]) <= max_age_s:
            raw, ts, rotated, w, h = legacy_entry
            if src == "rgbd_head" and not rotated and self.vision_rotate_deg != 0:
                raw, w, h, _ = self._normalize_camera_frame(raw, src, max_width=640, quality=68)
                with self._lock:
                    self._camera_frames[src] = (raw, ts, True, w, h)
            return raw, ts, w, h, 0
        return None

    def get_camera_snapshot(self, source: str = "rgb_front") -> Dict[str, Any]:
        src = source if source in CAMERA_SOURCE_TOPICS else "rgb_front"
        now_wall = time.time()
        with self._lock:
            ros_attached = self._ros_attached
        fresh = self._get_lazy_camera_frame(src, max_age_s=2.5)
        if fresh is not None:
            raw, ts, w, h, _seq = fresh
            return {
                "available": True,
                "image_b64": base64.b64encode(raw).decode("ascii"),
                "frame_id": f"{src}_{int(ts * 1000)}",
                "timestamp_s": round(ts, 3),
                "age_s": round(max(0.0, now_wall - ts), 2),
                "width": w,
                "height": h,
                "camera_id": src,
                "source": f"ros_{src}",
            }

        if self.onboard_locator_url:
            try:
                from .http_client import http_get_raw

                status_code, payload = http_get_raw(
                    f"{self.onboard_locator_url}/latest_frame?source={src}",
                    timeout_s=0.9,
                )
                if status_code != 200 or not isinstance(payload, dict):
                    payload = {}
                b64 = str(payload.get("image_b64") or "")
                ts_val = float(payload.get("timestamp_s") or now_wall)
                if payload.get("available") and b64 and (now_wall - ts_val) <= 2.5:
                    raw = base64.b64decode(b64)
                    with self._lock:
                        self._camera_frames[src] = (
                            raw,
                            ts_val,
                            True,
                            int(payload.get("width") or 0),
                            int(payload.get("height") or 0),
                        )
                    return {
                        "available": True,
                        "image_b64": b64,
                        "frame_id": f"{src}_{int(ts_val * 1000)}",
                        "timestamp_s": round(ts_val, 3),
                        "age_s": round(max(0.0, now_wall - ts_val), 2),
                        "camera_id": src,
                        "source": str(payload.get("source") or f"onboard_{src}"),
                    }
            except Exception:
                pass

        return {
            "available": False,
            "image_b64": "",
            "frame_id": "",
            "timestamp_s": None,
            "age_s": None,
            "camera_id": src,
            "source": "offline" if ros_attached else "none",
        }

    def get_camera_jpeg(self, source: str = "rgb_front") -> bytes:
        """Direct raw JPEG bytes path (avoids base64 encode->decode round-trip on live MJPEG streams)."""
        src = source if source in CAMERA_SOURCE_TOPICS else "rgb_front"
        fresh = self._get_lazy_camera_frame(src, max_age_s=2.5)
        if fresh is not None:
            return fresh[0]
        if self.onboard_locator_url:
            snap = self.get_camera_snapshot(src)
            if snap.get("available") and snap.get("image_b64"):
                try:
                    return base64.b64decode(str(snap["image_b64"]))
                except Exception:
                    pass
        with self._lock:
            fb = self._fallback_frame
            ros_attached = self._ros_attached
        if not ros_attached and fb is not None and (time.time() - fb[1]) <= 10.0:
            return fb[0]
        return self._synthetic_camera_jpeg(src, offline=(ros_attached or not self._allow_synthetic))

    def iter_mjpeg_frames(
        self,
        *,
        source: str = "rgb_front",
        fps: float = 6.0,
        max_frames: Optional[int] = None,
    ) -> Iterator[bytes]:
        period = 1.0 / max(1.0, min(10.0, float(fps)))
        count = 0
        last_seq = -1
        last_emit_mono = 0.0
        while True:
            t0 = time.monotonic()
            src = source if source in CAMERA_SOURCE_TOPICS else "rgb_front"
            with self._lock:
                raw_entry = self._camera_raw.get(src)
                cur_seq = raw_entry[2] if raw_entry is not None else -1
            if max_frames is None and cur_seq > 0 and cur_seq == last_seq and (t0 - last_emit_mono) < 1.0:
                time.sleep(min(0.05, period))
                continue
            frame = self.get_camera_jpeg(src)
            last_seq = cur_seq
            last_emit_mono = time.monotonic()
            header = (
                b"--frame\r\n"
                b"Content-Type: image/jpeg\r\n"
                + f"Content-Length: {len(frame)}\r\n\r\n".encode("ascii")
            )
            yield header + frame + b"\r\n"
            count += 1
            if max_frames is not None and count >= max_frames:
                break
            elapsed = time.monotonic() - t0
            if elapsed < period:
                time.sleep(period - elapsed)

    # -----------------------------------------------------------------------
    # Recorded Bag Library & Playback Helpers
    # -----------------------------------------------------------------------

    def list_recorded_bags(self) -> Dict[str, Any]:
        return {
            "bags": self.bag_player.list_bags(),
            "playback": self.bag_player.status(),
        }

    def ingest_replay_frame(
        self,
        stamp_ns: int,
        pose_6dof: Optional[Tuple[float, float, float, float, float, float]],
        roll_pitch_ref: Tuple[float, float],
        xyz: Any,
        frame_id: str,
        is_chest_lidar: bool,
    ) -> None:
        """Ingest one isolated historical bag scan + synchronized 6-DoF pose into CloudStore & 2D grid."""
        if xyz is None or len(xyz) == 0:
            return
        pose2d = self._pose
        pose_z = self._pose_z
        if pose_6dof is not None:
            px, py, pz, roll, pitch, yaw = pose_6dof
            pose2d = (float(px), float(py), float(yaw))
            pose_z = float(pz)
            with self._lock:
                self._pose_z = pose_z
                self._external_odom_source = "bag_replay"
                self._last_external_odom_mono = time.monotonic()
                if self._grid_engine in ("", "replay") and not is_chest_lidar:
                    self._grid_engine = "fast_lio"
            self.clouds.record_pose_6dof(stamp_ns, px, py, pz, roll, pitch, yaw)
            self.light_odom.set_external_slam_pose(px, py, yaw)
            self.record_pose(px, py, yaw)
        else:
            self.light_odom.set_external_active(False)
            self.light_odom.set_enabled(True)

        self.clouds.ingest_xyz(
            xyz,
            frame_id=frame_id or ("lidar_chest_front" if is_chest_lidar else "camera_init"),
            pose=pose2d,
            pose_z=pose_z,
            pose_6dof=pose_6dof,
            roll_pitch_ref=roll_pitch_ref,
            is_chest_lidar=is_chest_lidar,
            accumulate_map=True,
            from_live_stream=True,
        )

    @_serialized_session
    def start_bag_playback(
        self,
        bag_name: str,
        *,
        rate: float = 1.0,
        loop: bool = False,
        clear_cloud: bool = True,
    ) -> Dict[str, Any]:
        if self._mapping_active:
            return {'success': False, 'message': '请先停止当前建图会话，再回放数据包'}
        if self._ros_attached and self._session_engine:
            stopped = self.stop_localization()
            if not stopped.get('success', True):
                return {'success': False, 'message': '请先停止定位引擎'}
        if self.bag_recorder.status().get("recording"):
            self.bag_recorder.stop()
        if clear_cloud:
            self.clear_pointcloud()
        with self._lock:
            self._replay_isolated = True
            self._accumulate_enabled = True
            self._saved_grid_active = False
            self._saved_cloud_loaded = False
            self._active_map_name = self._active_prior_map_path = ''
            self._grid_engine = 'replay'
        self.light_odom.set_enabled(False)
        res = self.bag_player.start(bag_name, rate=rate, loop=loop)
        if not res.get("success", True):
            with self._lock:
                self._replay_isolated = False
        self._sync_imu_subscription()
        return res

    def toggle_bag_playback_pause(self) -> Dict[str, Any]:
        return self.bag_player.toggle_pause()

    def seek_bag_playback(self, position_s: float, rate: Optional[float] = None) -> Dict[str, Any]:
        return self.bag_player.seek(position_s, rate=rate)

    def stop_bag_playback(self) -> Dict[str, Any]:
        res = self.bag_player.stop()
        with self._lock:
            self._replay_isolated = False
            if not self._mapping_active:
                self._accumulate_enabled = False
        self.light_odom.set_enabled(False)
        self._sync_imu_subscription()
        return res

    # -----------------------------------------------------------------------
    # Costmap, Mapping Lifecycle, Map Library & Relocalization
    # -----------------------------------------------------------------------

    def _synthesize_costmap(self, lk: str) -> Tuple[Optional[Dict[str, Any]], bytes, int]:
        if np is None or COSTMAP_LUT is None:
            return None, encode_rgba_png(4, 4, bytes(4 * 4 * 4)), 0

        grid_meta, grid_png, grid_gray = self._resolve_grid_with_array()
        if not grid_meta.get("available"):
            return None, encode_rgba_png(4, 4, bytes(4 * 4 * 4)), 0
        g_res = max(0.05, float(grid_meta.get("resolution", 0.18)))
        g_w = int(grid_meta.get("width", 0))
        g_h = int(grid_meta.get("height", 0))
        g_ori = list(grid_meta.get("origin", [0.0, 0.0, 0.0]))
        if g_w <= 0 or g_h <= 0:
            return None, encode_rgba_png(4, 4, bytes(4 * 4 * 4)), 0

        if lk == "global":
            with self._lock:
                cache_key = (
                    grid_meta.get("source"),
                    g_w,
                    g_h,
                    round(g_res, 4),
                    len(grid_png),
                    self._active_map_name,
                    self._live_grid_version,
                )
                cached = self._synth_costmap_cache.get("global")
            if cached is not None and cached[0] == cache_key:
                return dict(cached[1]), cached[2], cached[3]
            nav_grid = self._sync_nav_grid()
            if nav_grid is not None and nav_grid.has_data():
                int8_2d = nav_grid.to_occupancy_grid_int8_2d()
                rgba = COSTMAP_LUT[np.clip(int8_2d.astype(np.int16), -1, 100) + 1]
                png_bytes = encode_rgba_png(int(nav_grid.nx), int(nav_grid.ny), np.flipud(rgba))
                out_res = float(nav_grid.resolution)
                out_w = int(nav_grid.nx)
                out_h = int(nav_grid.ny)
                out_ori = [round(float(nav_grid.origin_x), 3), round(float(nav_grid.origin_y), 3), 0.0]
                out_src = "openloong_persistent_costmap"
            else:
                if grid_gray is None:
                    from .map_editor import decode_grayscale_png

                    grid_gray = decode_grayscale_png(grid_png)
                occ = grid_gray < 90
                png_bytes = synthesize_rviz_costmap_rgba(
                    occ,
                    res=g_res,
                    inscribed_r=0.30,
                    inflation_r=0.60,
                    decay_factor=3.8,
                )
                out_res = g_res
                out_w = g_w
                out_h = g_h
                out_ori = [round(float(g_ori[0]), 3), round(float(g_ori[1]), 3), round(float(g_ori[2]), 4)]
                out_src = "synthesized_inflation"
            with self._lock:
                self._costmap_seq += 1
                ver = self._costmap_seq
                meta = {
                    "available": True,
                    "layer": "global",
                    "source": out_src,
                    "resolution": round(out_res, 4),
                    "width": out_w,
                    "height": out_h,
                    "origin": out_ori,
                    "version": ver,
                }
                self._synth_costmap_cache["global"] = (cache_key, meta, png_bytes, ver)
            return dict(meta), png_bytes, ver

        with self._lock:
            rx, ry, _ryaw = self._pose
            rz = self._pose_z
            terrain_stamp = self._last_terrain_map_mono
            terrain_xyzi = (
                self._latest_terrain_xyzi if time.monotonic() - terrain_stamp <= 2.5 else None
            )
            scan_stamp = max(self._last_world_cloud_mono, self._last_lidar_ingest_mono)
        with self.clouds._lock:
            scan_pts = (
                self.clouds._scan_pts.copy()
                if hasattr(self.clouds._scan_pts, "copy")
                else np.empty((0, 3), dtype=np.float32)
            )
        # Compact 4.0m x 4.0m local costmap around robot (50x50 @ 0.08m/cell)
        loc_res = 0.08
        half_m = 2.0
        lw = int(round((2.0 * half_m) / loc_res))
        lh = lw
        ox = round(rx - half_m, 2)
        oy = round(ry - half_m, 2)
        cache_key = (
            rx, ry, rz, scan_stamp, terrain_stamp if terrain_xyzi is not None else None,
            grid_meta.get("source"), grid_png,
        )
        with self._lock:
            cached = self._synth_costmap_cache.get("local")
        if cached is not None and cached[0] == cache_key:
            return dict(cached[1]), cached[2], cached[3]

        occ_loc = np.zeros((lh, lw), dtype=bool)
        try:
            if grid_gray is None:
                from .map_editor import decode_grayscale_png

                grid_gray = decode_grayscale_png(grid_png)
            ys_occ, xs_occ = np.where(grid_gray < 90)
            if len(xs_occ) > 0:
                wx = float(g_ori[0]) + (xs_occ.astype(np.float32) + 0.5) * g_res
                wy = float(g_ori[1]) + (float(g_h - 1) - ys_occ.astype(np.float32) + 0.5) * g_res
                lx = np.floor((wx - ox) / loc_res).astype(np.int32)
                ly_bottom = np.floor((wy - oy) / loc_res).astype(np.int32)
                valid = (lx >= 0) & (lx < lw) & (ly_bottom >= 0) & (ly_bottom < lh)
                if np.any(valid):
                    occ_loc[lh - 1 - ly_bottom[valid], lx[valid]] = True
        except Exception:
            pass
        if terrain_xyzi is not None and len(terrain_xyzi) > 0:
            obs_pts = terrain_xyzi[terrain_xyzi[:, 3] > 0.22]
            if len(obs_pts) > 0:
                obs_map = self._transform_scan_points_to_map(obs_pts[:, :3])
                lx = np.floor((obs_map[:, 0] - ox) / loc_res).astype(np.int32)
                ly_bottom = np.floor((obs_map[:, 1] - oy) / loc_res).astype(np.int32)
                valid = (lx >= 0) & (lx < lw) & (ly_bottom >= 0) & (ly_bottom < lh)
                if np.any(valid):
                    cnts = np.zeros((lh, lw), dtype=np.int32)
                    np.add.at(cnts, (lh - 1 - ly_bottom[valid], lx[valid]), 1)
                    occ_loc |= cnts >= 2
        elif len(scan_pts) > 0:
            scan_pts = self._transform_scan_points_to_map(scan_pts)
            xyzi = compute_terrain_elevation_xyzi(
                scan_pts,
                robot_z=float(rz),
                sensor_height_m=0.94,
                max_rel_z=1.45,
            )
            if len(xyzi) > 0:
                obs_pts = xyzi[xyzi[:, 3] > 0.22]
                if len(obs_pts) > 0:
                    lx = np.floor((obs_pts[:, 0] - ox) / loc_res).astype(np.int32)
                    ly_bottom = np.floor((obs_pts[:, 1] - oy) / loc_res).astype(np.int32)
                    valid = (lx >= 0) & (lx < lw) & (ly_bottom >= 0) & (ly_bottom < lh)
                    if np.any(valid):
                        min_cnt = 2 if len(scan_pts) >= 40 else 1
                        cnts = np.zeros((lh, lw), dtype=np.int32)
                        np.add.at(cnts, (lh - 1 - ly_bottom[valid], lx[valid]), 1)
                        occ_loc |= cnts >= min_cnt

        dx = ox + (np.arange(lw) + 0.5) * loc_res - rx
        dy = oy + (lh - np.arange(lh) - 0.5) * loc_res - ry
        footprint = dx[None, :] ** 2 + dy[:, None] ** 2 <= X2_FOOTPRINT_RADIUS_M ** 2
        occ_loc[footprint] = False
        png_bytes = synthesize_rviz_costmap_rgba(
            occ_loc,
            clear_mask=footprint,
            res=loc_res,
            inscribed_r=0.26,
            inflation_r=0.52,
            decay_factor=4.0,
        )
        with self._lock:
            self._costmap_seq += 1
            ver = self._costmap_seq
            meta = {
                "available": True,
                "layer": "local",
                "source": "synthesized_local_window",
                "resolution": round(loc_res, 4),
                "width": lw,
                "height": lh,
                "origin": [round(ox, 3), round(oy, 3), 0.0],
                "version": ver,
            }
            self._synth_costmap_cache["local"] = (cache_key, meta, png_bytes, ver)
        return dict(meta), png_bytes, ver

    def get_costmap_png(self, layer: str = "local") -> Tuple[Optional[Dict[str, Any]], bytes]:
        lk = "global" if str(layer).strip().lower() == "global" else "local"
        now = time.monotonic()
        with self._lock:
            entry = self._costmaps.get(lk)
        if entry is not None and (now - entry[3]) <= 15.0:
            return {**entry[0], "version": entry[2]}, entry[1]
        meta, png_bytes, _ver = self._synthesize_costmap(lk)
        return meta, png_bytes

    def list_bag_topics(self) -> List[Dict[str, Any]]:
        now = time.monotonic()
        topic_stats_by_name = {s.name: s.to_dict(now) for s in self._topics.values()}
        out: List[Dict[str, Any]] = []
        for item in get_bag_topic_catalog():
            st = topic_stats_by_name.get(item["topic"])
            out.append(
                {
                    **item,
                    "hz": st["hz"] if st else 0.0,
                    "publishers": st["publishers"] if st else 0,
                    "healthy": st["healthy"] if st else False,
                }
            )
        return out

    def _call_dynamic_ros_service(self, srv_suffix: str, req_fields: Optional[Dict[str, Any]] = None) -> Tuple[bool, str]:
        node = self._node
        if node is None:
            return False, "ros_not_attached"
        try:
            srvs = dict(node.get_service_names_and_types())
            matched = [s for s in srvs if srv_suffix in s]
            if not matched:
                return False, f"service_not_found:{srv_suffix}"
            srv_name = matched[0]
            srv_type_str = srvs[srv_name][0]
            from rosidl_runtime_py.utilities import get_service  # type: ignore

            srv_cls = get_service(srv_type_str)
            client = self._srv_clients.get(srv_name)
            if client is None:
                client = node.create_client(srv_cls, srv_name)
                self._srv_clients[srv_name] = client
            if not client.wait_for_service(timeout_sec=1.0):
                return False, f"service_timeout:{srv_name}"
            req = srv_cls.Request()
            if "RosRpcWrapper" in srv_type_str and hasattr(req, "serialization_type") and hasattr(req, "data"):
                req.serialization_type = "json"
                raw_json = json.dumps(req_fields or {}, ensure_ascii=False).encode("utf-8")
                req.data = list(raw_json)
            else:
                for k, v in (req_fields or {}).items():
                    if hasattr(req, k):
                        setattr(req, k, v)
            fut = client.call_async(req)
            deadline = time.monotonic() + 2.5
            while not fut.done() and time.monotonic() < deadline:
                time.sleep(0.02)
            if not fut.done():
                return False, f"rpc_timeout:{srv_name}"
            resp = fut.result()
            code = getattr(resp, "code", None)
            if code is None or int(code) != 0:
                return False, f"rpc_code_{code}:{srv_name}"
            if 'RosRpcWrapper' in srv_type_str:
                return _official_result(bytes(resp.data).decode('utf-8'))
            return True, f"called:{srv_name}"
        except Exception as exc:
            return False, str(exc)

    def _call_official_http_rpc_json(
        self, service_path: str, payload: Optional[Dict[str, Any]] = None
    ) -> Tuple[bool, Optional[Dict[str, Any]], str]:
        from .http_client import http_post_raw

        url = f"http://127.0.0.1:50000/rpc/{service_path.lstrip('/')}"
        try:
            status, raw_text = http_post_raw(
                url,
                payload=payload if payload is not None else {},
                timeout_s=3.5,
                headers={"Content-Type": "application/json", "timeout": "8000"},
            )
            raw_text = raw_text.strip()
            if status == 404:
                return False, None, "http_unavailable"
            if not (200 <= status < 300):
                return False, None, f"http_{status}"
            ok, detail = _official_result(raw_text)
            try:
                parsed = json.loads(raw_text)
                data = parsed if isinstance(parsed, dict) else None
            except Exception:
                data = None
            return ok, data, detail
        except (ConnectionRefusedError, ConnectionError):
            return False, None, "http_unavailable"
        except Exception as exc:
            msg = str(exc)
            if "ConnectionRefused" in msg or "ConnectError" in type(exc).__name__ or "refused" in msg.lower():
                return False, None, "http_unavailable"
            return False, None, f"http_err:{exc}"

    def _call_official_http_rpc(self, service_path: str, payload: Optional[Dict[str, Any]] = None) -> Tuple[bool, str]:
        ok, _data, detail = self._call_official_http_rpc_json(service_path, payload=payload)
        return ok, detail

    def _call_official_mapping_rpc(self, method: str, payload: Optional[Dict[str, Any]] = None) -> Tuple[bool, str]:
        http_ok, http_detail = self._call_official_http_rpc(f"aimdk.protocol.{method}", payload=payload)
        if http_ok or http_detail != 'http_unavailable':
            return http_ok, http_detail
        ros_ok, ros_detail = self._call_dynamic_ros_service(method, req_fields=payload)
        if ros_ok:
            return True, ros_detail
        return False, f"{http_detail} | {ros_detail}"

    @_serialized_session
    def start_mapping(
        self,
        *,
        slam_engine: str = "fast_lio",
        clear_previous: bool = True,
        record_bag: bool = False,
        bag_mode: str = "all",
        bag_topics: Optional[List[str]] = None,
        include_cameras: bool = False,
        bag_prefix: str = "mapping",
        enable_open_vocab: bool = False,
        open_vocab_prompts: Any = None,
        open_vocab_interval_s: Optional[float] = None,
        force_reset_idle: bool = True,
    ) -> Dict[str, Any]:
        if self._mapping_active or self.bag_player.is_playing():
            return {'success': False, 'mapping_active': self._mapping_active, 'message': '请先停止建图或回放'}
        if self._ros_attached and self._expected_odom() == 'prior_reloc':
            if not force_reset_idle:
                return {'success': False, 'mapping_active': False, 'message': '请先停止先验定位'}
            unloaded = self.unload_active_map()
            if not unloaded.get('success', True):
                return {'success': False, 'mapping_active': False, 'message': unloaded.get('message') or '请先停止先验定位'}
        elif self._ros_attached and force_reset_idle and self.engine_manager._active not in ('none', slam_engine):
            stopped = self.stop_localization()
            if not stopped.get('success', True):
                return {'success': False, 'mapping_active': False, 'message': stopped.get('message') or '请先停止当前引擎'}
        norm_engine = slam_engine
        if is_g1_robot() and self._ros_attached:
            self._publish_mapping_mode("mapping")
        eng_res = self.engine_manager.ensure_started(
            norm_engine, ros_attached=self._ros_attached, fresh_mapping=clear_previous,
        )
        if not eng_res.get('success'):
            if is_g1_robot() and self._ros_attached:
                self._publish_mapping_mode("localization")
            return {**eng_res, 'mapping_active': False}
        srv_ok, srv_detail = False, 'skipped'
        if norm_engine == 'official' and self._ros_attached:
            deadline = time.monotonic() + (4. if eng_res.get('launched') else 0.)
            while True:
                srv_ok, srv_detail = self._call_official_mapping_rpc(
                    'MappingService/StartMapping',
                    payload={"command": 0},
                )
                if srv_ok or time.monotonic() >= deadline or 'service_not_found:' not in srv_detail:
                    break
                time.sleep(.25)
            if not srv_ok:
                return {'success': False, 'mapping_active': False, 'official_detail': srv_detail,
                        'message': f'官方建图未确认：{srv_detail}'}
        if clear_previous:
            self.clear_pointcloud()
        else:
            # P0-2: Even when resuming without wiping cloud, release any saved-map grid lock
            with self._lock:
                self._saved_grid_active = False
                self._saved_cloud_loaded = False
                self._grid_meta = None
                self._grid_png = None
                self._grid_gray = None
                self._grid_last_ts = 0.0
                self._synth_costmap_cache.clear()
                self._costmaps.clear()
                self._nav_grid_synced_key = (-1, -1)
        with self._lock:
            self._active_map_name = self._active_prior_map_path = ''
            self._reset_odom(norm_engine)
            self._grid_engine = norm_engine if self._ros_attached else 'simulation'
            self._mapping_active = True
            self._accumulate_enabled = True
        self.light_odom.set_enabled(norm_engine == "lightweight")
        self._sync_imu_subscription()
        ov_status = self.object_discovery.configure(
            enabled=bool(enable_open_vocab),
            prompts=open_vocab_prompts,
            interval_s=open_vocab_interval_s,
        )
        if ov_status.get("enabled"):
            self._ensure_discovery_worker()
        bag_res: Optional[Dict[str, Any]] = None
        if record_bag:
            bag_res = self.bag_recorder.start(
                prefix=bag_prefix or "mapping",
                mode=bag_mode,
                topics=bag_topics,
                include_cameras=include_cameras,
            )
        msg_parts = [f"建图会话已启动（引擎：{norm_engine}）"]
        if eng_res.get("message"):
            msg_parts.append(str(eng_res["message"]))
        if norm_engine == "official":
            if srv_ok:
                msg_parts.append("已触发官方 StartMapping")
            elif self._ros_attached:
                msg_parts.append("官方 StartMapping 服务等待中（已开启实时点云/2D投影采集）")
        if ov_status.get("enabled"):
            msg_parts.append(f"已同步开启开放词汇视觉检测（{len(ov_status.get('prompts') or [])} 类目标）")
        if bag_res is not None:
            msg_parts.append(str(bag_res.get("message") or "已启动录包"))
        return {
            "success": True,
            "mapping_active": True,
            "official_called": srv_ok,
            "official_detail": srv_detail,
            "slam_engine": self.engine_manager.status(
                official_srv_online=self._official_mapping_available or srv_ok,
                ros_attached=self._ros_attached,
            ),
            "open_vocab": ov_status,
            "bag": bag_res or self.bag_recorder.status(),
            "message": "；".join(msg_parts),
        }

    @_serialized_session
    def stop_mapping(
        self,
        *,
        save_map_name: str = "",
        scene_maps_dir: Optional[Path] = None,
        stop_bag: bool = True,
    ) -> Dict[str, Any]:
        eng_st = self.engine_manager.status(
            official_srv_online=self._official_mapping_available,
            ros_attached=self._ros_attached,
        )
        srv_ok, srv_detail = False, "skipped"
        want_save = save_map_name.strip()
        official_was_active = bool(self._mapping_active and self._session_engine == "official" and self._ros_attached)
        if official_was_active:
            official_save_name = want_save or f"official_{time.strftime('%Y%m%d_%H%M%S')}"
            stop_payload = {"command": 2, "map_name": official_save_name}
            srv_ok, srv_detail = self._call_official_mapping_rpc("MappingService/StopMapping", payload=stop_payload)
            if not srv_ok:
                srv_ok, srv_detail = self._call_official_mapping_rpc(
                    "MappingService/StopMapping",
                    payload={"command": 1},
                )
            if not srv_ok:
                return {'success': False, 'mapping_active': True, 'message': f'官方停止未确认：{srv_detail}'}
            want_save = want_save or official_save_name
        g1_mode = is_g1_robot()
        self.engine_manager.stop_mapping_engine(
            keep_official_warm=not g1_mode,
            keep_fast_lio_warm=not g1_mode,
        )
        if g1_mode and self._ros_attached:
            self._publish_mapping_mode("localization")
        # P0-1 / P0-3: Drain pending cloud frames & save map BEFORE disabling _accumulate_enabled!
        with self._lock:
            pose_snap = self._pose
        self.clouds.drain_pending(pose=pose_snap)
        saved_info: Optional[Dict[str, Any]] = None
        if want_save and scene_maps_dir is not None:
            if official_was_active:
                for _ in range(8):
                    omaps = self.list_official_maps()
                    if any(want_save in (str(m.get("map_name") or ""), str(m.get("map_id") or "")) for m in omaps):
                        try:
                            saved_info = self.import_official_map(want_save, scene_maps_dir, save_name=want_save)
                        except Exception:
                            saved_info = None
                        break
                    time.sleep(0.25)
            if saved_info is None:
                saved_info = self.save_current_map(want_save, scene_maps_dir)
        with self._lock:
            self._mapping_active = False
            self._reset_odom(self._session_engine)
            if not self.bag_player.is_playing():
                self._accumulate_enabled = False
        self.light_odom.set_enabled(self.bag_player.is_playing())
        self._sync_imu_subscription()
        bag_res = (
            self.bag_recorder.stop()
            if (stop_bag and self.bag_recorder.status().get("recording"))
            else self.bag_recorder.status()
        )
        msg_parts = ["已停止建图会话"]
        if srv_ok:
            msg_parts.append("已调用官方 StopMapping")
        elif eng_st.get("active") == "fast_lio":
            msg_parts.append("FAST-LIO2 仍在输出里程计，加载地图或切换引擎前请停止定位")
        elif eng_st.get('active') == 'official':
            msg_parts.append('官方引擎仍在运行，切换引擎前请停止定位')
        if saved_info and saved_info.get("success"):
            msg_parts.append(str(saved_info.get("message") or ""))
        return {
            "success": True,
            "mapping_active": False,
            "official_called": srv_ok,
            "official_detail": srv_detail,
            "slam_engine": self.engine_manager.status(
                official_srv_online=self._official_mapping_available,
                ros_attached=self._ros_attached,
            ),
            "saved_map": saved_info,
            "bag": bag_res,
            "message": "；".join(msg_parts),
        }

    @staticmethod
    def _sanitize_map_name(name: str) -> str:
        from .map_editor import sanitize_map_name
        return sanitize_map_name(name)

    @_serialized_session
    def save_current_map(self, map_name: str, scene_maps_dir: Path) -> Dict[str, Any]:
        from .map_editor import classify_grayscale_to_trinary, decode_grayscale_png, write_map_yaml, write_pgm_l

        # P0-3: Explicitly drain pending PointCloud2 frames before saving map artifacts
        with self._lock:
            pose_snap = self._pose
        self.clouds.drain_pending(pose=pose_snap)

        clean = self._sanitize_map_name(map_name)
        target_dir = scene_maps_dir / clean
        meta, png_bytes, gray_arr = self._resolve_grid_with_array()
        try:
            target_dir.mkdir(parents=True, exist_ok=False)
        except FileExistsError as exc:
            raise ValueError(f'地图「{clean}」已存在，请使用新名称') from exc
        (target_dir / "map.png").write_bytes(png_bytes)
        if np is not None:
            try:
                if gray_arr is None:
                    gray_arr = decode_grayscale_png(png_bytes)
                trinary = classify_grayscale_to_trinary(gray_arr)
                write_pgm_l(target_dir / "map.pgm", trinary)
            except Exception:
                pass
        write_map_yaml(
            target_dir / "map.yaml",
            resolution=float(meta.get("resolution", 0.10)),
            origin=list(meta.get("origin", [0.0, 0.0, 0.0])),
            image="map.pgm" if (target_dir / "map.pgm").is_file() else "map.png",
        )
        pts_count = 0
        has_cloud = False
        floor_z_m = 0.0
        if np is not None:
            pts = self.clouds.map_points_copy()
            if len(pts) == 0 and self._allow_synthetic and not self._ros_attached and self.synthetic is not None:
                pts = np.asarray(self.synthetic._cloud, dtype=np.float32)
            if len(pts) > 0:
                pts_clean = normalize_fastlio_floor_z(clean_outliers_for_save(pts))
                if gray_arr is not None and len(pts_clean) >= 200:
                    est_floor = float(np.percentile(pts_clean[:, 2], 5))
                    meta_ori = list(meta.get("origin", [0.0, 0.0, 0.0]))
                    pts_clean = prune_ghost_points_against_2d_grid(
                        pts_clean,
                        gray_arr,
                        resolution=float(meta.get("resolution", 0.10)),
                        origin_x=float(meta_ori[0]) if len(meta_ori) >= 1 else 0.0,
                        origin_y=float(meta_ori[1]) if len(meta_ori) >= 2 else 0.0,
                        floor_z=est_floor,
                    )
                np.save(target_dir / "cloud.npy", pts_clean)
                pts_count = int(len(pts_clean))
                has_cloud = True
                if pts_count >= 20:
                    floor_z_m = round(float(np.percentile(pts_clean[:, 2], 5)), 3)
        g1_assets: Dict[str, Any] = {}
        if has_cloud and np is not None and (is_g1_robot() or os.environ.get("G1_BUILD_AS2_ASSETS", "0") == "1"):
            try:
                g1_assets = ensure_g1_map_assets(target_dir, pts=pts_clean, build_planes=True)
            except Exception:
                g1_assets = inspect_g1_map_assets(target_dir)
        else:
            g1_assets = inspect_g1_map_assets(target_dir)
        discovered_items = self.object_discovery.export_list()
        if discovered_items:
            (target_dir / "discovered_objects.json").write_text(
                json.dumps(discovered_items, ensure_ascii=False, indent=2),
                encoding="utf-8",
            )
        self._active_map_dir = target_dir
        save_engine = self._grid_engine or 'unknown'
        if save_engine == 'replay':
            replay_odom = str(self.bag_player.status().get('odom_topic') or '')
            if replay_odom in ('/Odometry', '/odometry', '/tf'):
                save_engine = 'fast_lio'
            elif 'mapping' in replay_odom or 'lidar_loc' in replay_odom:
                save_engine = 'official'
        map_meta = {
            "name": clean,
            "map_version": str(time.time_ns()),
            "engine": save_engine,
            "storage_type": "local_scene",
            "saved_at": time.strftime("%Y-%m-%d %H:%M:%S"),
            "resolution": float(meta.get("resolution", 0.10)),
            "width": int(meta.get("width", 0)),
            "height": int(meta.get("height", 0)),
            "origin": list(meta.get("origin", [0.0, 0.0, 0.0])),
            "floor_z_m": floor_z_m,
            "point_count": pts_count,
            "has_cloud": has_cloud,
            "has_pcd": bool(g1_assets.get("has_pcd", False)),
            "has_planes": bool(g1_assets.get("has_planes", False)),
            "planes_point_count": int(g1_assets.get("planes_point_count", 0)),
            "as2_ready": bool(g1_assets.get("as2_ready", False)),
            "discovered_object_count": len(discovered_items),
            "source": str(meta.get("source") or "projected_cloud"),
        }
        (target_dir / "meta.json").write_text(json.dumps(map_meta, ensure_ascii=False, indent=2), encoding="utf-8")
        return {
            "success": True,
            "map": map_meta,
            "message": f"已保存地图「{clean}」（{pts_count} 个 3D 点，{len(discovered_items)} 个候选设备）",
        }

    def list_maps(self, scene_maps_dir: Path) -> Dict[str, Any]:
        items: List[Dict[str, Any]] = []
        if scene_maps_dir.exists():
            for d in sorted(scene_maps_dir.iterdir()):
                if not d.is_dir():
                    continue
                meta_file = d / "meta.json"
                if meta_file.exists():
                    try:
                        m = json.loads(meta_file.read_text(encoding="utf-8"))
                        m.setdefault("name", d.name)
                        m["storage_type"] = "local_scene"
                        assets = inspect_g1_map_assets(d)
                        m["has_pcd"] = assets["has_pcd"]
                        m["has_planes"] = assets["has_planes"]
                        m["planes_point_count"] = assets["planes_point_count"]
                        m["as2_ready"] = assets["as2_ready"]
                        items.append(m)
                        continue
                    except Exception:
                        pass
                if any((d / fn).exists() for fn in ("map.png", "map.pgm", "map.yaml", "cloud.npy")):
                    try:
                        from tour_guide_bringup.map_metadata import load_map_metadata

                        syn = load_map_metadata(d).to_dict()
                    except Exception:
                        syn = {"name": d.name, "has_cloud": (d / "cloud.npy").exists()}
                    syn["name"] = d.name
                    syn["storage_type"] = "local_scene"
                    assets = inspect_g1_map_assets(d)
                    syn["has_pcd"] = assets["has_pcd"]
                    syn["has_planes"] = assets["has_planes"]
                    syn["planes_point_count"] = assets["planes_point_count"]
                    syn["as2_ready"] = assets["as2_ready"]
                    items.append(syn)
        db = Path('/agibot/data/var/MapManagerModule/map.db')
        db_error = ''
        official_maps = []
        if db.is_file():
            try:
                with closing(sqlite3.connect(db.as_uri() + '?mode=ro', uri=True, timeout=.25)) as conn:
                    for mid, version, name in conn.execute('SELECT map_id,map_version,map_name FROM map'):
                        official_maps.append({'name': name, 'map_id': str(mid), 'map_version': version,
                                      'engine': 'official', 'storage_type': 'official_orin', 'has_cloud': False})
            except sqlite3.Error as exc:
                db_error = str(exc)
        with self._lock:
            active_name = self._active_map_name
        return {"maps": items, "active_map_name": active_name, "official_maps": official_maps, "official_db_error": db_error}

    def get_cloud_config(self) -> Dict[str, Any]:
        return self.clouds.get_cloud_config()

    def update_cloud_config(
        self,
        *,
        dynamic_filter: Optional[bool] = None,
        min_static_hits: Optional[int] = None,
        level_single_floor_z: Optional[bool] = None,
    ) -> Dict[str, Any]:
        cfg = self.clouds.set_cloud_config(
            dynamic_filter=dynamic_filter,
            min_static_hits=min_static_hits,
            level_single_floor_z=level_single_floor_z,
        )
        return {"success": True, "cloud_config": cfg}

    def _publish_mapping_mode(self, mode: str) -> bool:
        if not self._ros_attached or self._mapping_mode_pub is None:
            return False
        try:
            from std_msgs.msg import String as RosString  # type: ignore

            self._mapping_mode_pub.publish(RosString(data=str(mode)))
            return True
        except Exception:
            return False

    def _call_nav2_load_map(self, map_yaml_path: Path, timeout_s: float = 2.5) -> Tuple[bool, str]:
        if not self._ros_attached or self._nav2_load_map_cli is None:
            return False, "nav2_load_map_client_unavailable"
        if not map_yaml_path.is_file():
            return False, "map_yaml_missing"
        try:
            from nav2_msgs.srv import LoadMap as Nav2LoadMap  # type: ignore

            if not self._nav2_load_map_cli.wait_for_service(timeout_sec=min(1.0, timeout_s)):
                return False, "map_server_service_unavailable"
            req = Nav2LoadMap.Request()
            req.map_url = str(map_yaml_path.resolve())
            fut = self._nav2_load_map_cli.call_async(req)
            deadline = time.monotonic() + timeout_s
            while not fut.done() and time.monotonic() < deadline:
                time.sleep(0.03)
            if not fut.done():
                return False, "map_server_timeout"
            resp = fut.result()
            code = int(getattr(resp, "result", -1)) if resp is not None else -1
            if code == 0:
                return True, "ok"
            return False, f"map_server_error_code={code}"
        except Exception as exc:
            return False, f"nav2_load_map_exc:{exc}"

    def _publish_prior_map_path(self, map_path: str) -> bool:
        if not map_path or not self._ros_attached or self._load_prior_map_pub is None:
            return False
        try:
            from std_msgs.msg import String as RosString  # type: ignore

            msg = RosString()
            msg.data = str(map_path)
            self._load_prior_map_pub.publish(msg)
            return True
        except Exception:
            return False

    @_serialized_session
    def activate_map(
        self,
        map_name: str,
        scene_maps_dir: Path,
        *,
        initial_pose: Optional[Tuple[float, float, float]] = None,
        auto_start_reloc: bool = False,
        scene_graph_3d_store: Any = None,
    ) -> Dict[str, Any]:
        clean = self._sanitize_map_name(map_name)
        target_dir = scene_maps_dir / clean
        loaded_local = False
        if self._mapping_active or (self._session_engine and self._ros_attached):
            raise ValueError('请先停止建图或定位再切换地图')
        if (target_dir / "map.png").exists() or (target_dir / "map.pgm").exists():
            if (target_dir / "meta.json").exists():
                meta = json.loads((target_dir / "meta.json").read_text(encoding="utf-8"))
            else:
                try:
                    from tour_guide_bringup.map_metadata import load_map_metadata

                    meta = load_map_metadata(target_dir).to_dict()
                except Exception:
                    meta = {"name": clean, "resolution": 0.08, "origin": [0.0, 0.0, 0.0]}
            if (target_dir / "map.png").exists():
                png_bytes = (target_dir / "map.png").read_bytes()
            else:
                from .grid_costmap import encode_grayscale_png
                from .map_editor import read_pgm_l

                gray_tmp = read_pgm_l(target_dir / "map.pgm")
                png_bytes = encode_grayscale_png(int(gray_tmp.shape[1]), int(gray_tmp.shape[0]), gray_tmp)
            meta["available"] = True
            meta["source"] = f"saved_map:{clean}"
            gray_arr = None
            try:
                from .map_editor import decode_grayscale_png

                gray_arr = decode_grayscale_png(png_bytes)
            except Exception:
                gray_arr = None
            with self._lock:
                self._grid_meta = meta
                self._grid_engine = str(meta.get('engine') or 'unknown')
                self._active_prior_map_path = ''
                self._saved_cloud_loaded = False
                self._reset_odom('')
                self._grid_png = png_bytes
                self._grid_gray = gray_arr
                # P0-2: Explicit saved-grid flag (replaces fragile +3600s timestamp lock)
                self._saved_grid_active = True
                self._live_grid_version = 0
                self._grid_last_ts = time.monotonic()
                self._active_map_name = clean
                self._synth_costmap_cache.clear()
                self._costmaps.clear()
            if self._live_grid_map is not None:
                with self._live_grid_lock:
                    self._live_grid_map.clear_terrain()
            cloud_npy = target_dir / "cloud.npy"
            self.clouds.clear()
            self.object_discovery.load_list([])
            if cloud_npy.exists() and meta.get('has_cloud', True):
                if meta.get('map_version') or cloud_npy.stat().st_size > 128:
                    self._active_prior_map_path = str(cloud_npy)
                if np is not None:
                    pts = np.load(cloud_npy)
                    self.clouds.clear()
                    self.clouds.ingest_xyz(pts, frame_id="map", pose=self._pose, accumulate_map=True)
                    with self._lock:
                        # P0-1: Protect loaded historical 3D map from live radar overwrite while IDLE
                        self._saved_cloud_loaded = True
            # SceneGraph3DStore is the authoritative persistence source; legacy discovered_objects.json is read-only fallback filtered by tombstones.
            store = scene_graph_3d_store if scene_graph_3d_store is not None else getattr(self, "_scene_graph_3d_store", None)
            deleted_ids: set[str] = set()
            store_items: Dict[str, Dict[str, Any]] = {}
            if store is not None:
                if hasattr(store, "get_deleted_ids"):
                    deleted_ids.update(store.get_deleted_ids())
                elif hasattr(store, "_deleted_node_ids"):
                    deleted_ids.update(str(x).strip() for x in (getattr(store, "_deleted_node_ids") or set()) if str(x or "").strip())
                if hasattr(store, "export_discovered_objects"):
                    for s_item in store.export_discovered_objects(map_name=clean):
                        sid_k = str(s_item.get("id") or "").strip()
                        if sid_k and sid_k not in deleted_ids:
                            store_items[sid_k] = s_item
            sg_json = scene_maps_dir.parent / "scene_graph_3d.json"
            if sg_json.is_file():
                try:
                    raw_sg = json.loads(sg_json.read_text(encoding="utf-8"))
                    deleted_ids.update(
                        str(x).strip() for x in (raw_sg.get("deleted_node_ids") or []) if str(x or "").strip()
                    )
                    if store is None:
                        for n in (raw_sg.get("nodes") or []):
                            if not isinstance(n, dict):
                                continue
                            nid = str(n.get("node_id") or "").strip()
                            nmap = str(n.get("map_name") or "").strip()
                            if (
                                nid
                                and nid not in deleted_ids
                                and str(n.get("node_kind") or "").lower() == "open_vocab_3d"
                                and (not nmap or nmap == clean)
                            ):
                                c = n.get("center_xyz") or [0.0, 0.0, 0.85]
                                store_items[nid] = {
                                    "id": nid,
                                    "label": n.get("label", ""),
                                    "display_name": n.get("display_name", ""),
                                    "room_id": n.get("room_id", ""),
                                    "map_name": nmap,
                                    "world_x": float(c[0]) if len(c) >= 1 else 0.0,
                                    "world_y": float(c[1]) if len(c) >= 2 else 0.0,
                                    "world_z": float(c[2]) if len(c) >= 3 else 0.85,
                                    "confidence": float(n.get("confidence", 0.7)),
                                    "seen_count": int(n.get("seen_count", 1)),
                                    "geometry_source": n.get("geometry_source", "estimate"),
                                    "promoted_poi_id": n.get("promoted_poi_id", ""),
                                }
                except Exception:
                    pass
            merged_items: Dict[str, Dict[str, Any]] = {}
            disc_file = target_dir / "discovered_objects.json"
            if disc_file.is_file():
                try:
                    raw_disc = json.loads(disc_file.read_text(encoding="utf-8"))
                    if isinstance(raw_disc, list):
                        for item in raw_disc:
                            if not isinstance(item, dict):
                                continue
                            oid = str(item.get("id") or item.get("node_id") or "").strip()
                            if not oid or oid in deleted_ids:
                                continue
                            merged_items[oid] = item
                except Exception:
                    pass
            merged_items.update(store_items)
            self.object_discovery.load_list([v for k, v in merged_items.items() if k not in deleted_ids])
            with self._lock:
                self._nav_grid_synced_key = (-1, -1)
            self._sync_nav_grid()
            loaded_local = True
        if not loaded_local:
            raise FileNotFoundError(f"Saved map '{clean}' not found in {scene_maps_dir}")
        with self._lock:
            self._active_map_name = clean
            self._active_map_dir = target_dir
            prior_path = self._active_prior_map_path

        reloc_res: Optional[Dict[str, Any]] = None
        prior_published = False
        nav2_map_reloaded = False
        nav2_reload_detail = "skipped"
        as2_notified = False
        if self._ros_attached and is_g1_robot():
            map_yaml_file = target_dir / "map.yaml"
            nav2_map_reloaded, nav2_reload_detail = self._call_nav2_load_map(map_yaml_file)
            g1_payload = json.dumps(
                {
                    "map_name": clean,
                    "map_dir": str(target_dir.resolve()),
                    "map_yaml": str(map_yaml_file.resolve()) if map_yaml_file.is_file() else "",
                    "map_path": str(prior_path or ""),
                    "map_pcd": str((target_dir / "map.pcd").resolve()) if (target_dir / "map.pcd").is_file() else "",
                    "planes": str((target_dir / "planes").resolve()) if (target_dir / "planes").is_file() else "",
                },
                ensure_ascii=False,
            )
            as2_notified = self._publish_prior_map_path(g1_payload)
            prior_published = as2_notified
        if self._ros_attached and prior_path and auto_start_reloc and not is_g1_robot():
            reloc_res = self.start_localization(slam_engine='fast_lio', initial_pose=initial_pose)
            prior_published = bool(reloc_res.get('prior_published'))
        assets_info = inspect_g1_map_assets(target_dir)
        msg_suffix = ""
        if not prior_path:
            msg_suffix = "（仅预览，无已验证的先验地图）"
        elif nav2_map_reloaded:
            msg_suffix = "（已热更新 Nav2 2D 地图并通知 AS2 定位）"
        return {
            "success": True,
            "active_map_name": clean,
            "loaded_local": loaded_local,
            "prior_map_path": prior_path,
            "prior_published": prior_published,
            "nav2_map_reloaded": nav2_map_reloaded,
            "nav2_reload_detail": nav2_reload_detail,
            "as2_notified": as2_notified,
            **assets_info,
            "localization": reloc_res,
            "official_called": False,
            "message": f"已加载本地地图「{clean}」{msg_suffix}",
        }

    @_serialized_session
    def start_localization(
        self,
        *,
        slam_engine: str = 'fast_lio',
        map_name: str = "",
        scene_maps_dir: Optional[Path] = None,
        initial_pose: Optional[Tuple[float, float, float]] = None,
    ) -> Dict[str, Any]:
        """Explicit engine selection. A local export is never a vendor working map."""
        if self._mapping_active or self.bag_player.is_playing():
            return {'success': False, 'message': '请先停止建图或回放'}
        if slam_engine not in ('official', 'fast_lio'):
            raise ValueError('请选择定位引擎')
        req_map = str(map_name or "").strip()
        if slam_engine == 'official' and req_map:
            raise ValueError('官方引擎不接受本地先验地图')
        if self._ros_attached and slam_engine == 'official' and self._saved_grid_active:
            return {'success': False, 'message': '请先卸载本地地图，官方定位仅使用官方工作地图'}
        if req_map and req_map != self._active_map_name and scene_maps_dir is None:
            return {'success': False, 'message': '找不到请求的工作地图'}
        with self._lock:
            self._mapping_active = False
            self._accumulate_enabled = False
            cur_map = self._active_map_name
        if req_map and scene_maps_dir is not None and req_map != cur_map:
            act_res = self.activate_map(
                map_name=req_map,
                scene_maps_dir=scene_maps_dir,
                initial_pose=initial_pose,
                auto_start_reloc=False,
            )
            prior_path = str(act_res.get("prior_map_path") or "")
            active_name = str(act_res.get("active_map_name") or req_map)
        else:
            with self._lock:
                prior_path = self._active_prior_map_path
                active_name = self._active_map_name
        if slam_engine == 'official':
            prior_path = ''
        elif active_name and not prior_path and self._ros_attached:
            return {'success': False, 'message': '该地图缺少 3D 点云，仅可预览'}
        loc_res = self.engine_manager.ensure_localization_running(prior_path, ros_attached=self._ros_attached, engine=slam_engine)
        if not loc_res.get('success'):
            return loc_res
        with self._lock:
            self._reset_odom(slam_engine)
        self._sync_imu_subscription()
        prior_published = False
        if self._ros_attached and prior_path:
            prior_published = self._publish_prior_map_path(prior_path)
            if initial_pose is not None:
                self.trigger_relocalization(
                    mode="pose",
                    pose={"x": float(initial_pose[0]), "y": float(initial_pose[1]), "yaw": float(initial_pose[2])},
                )
        official_reloc_state = None
        if self._ros_attached and slam_engine == 'official':
            official_reloc_state = self._activate_official_localization_session(
                launched=bool(loc_res.get("launched")),
            )
            if not official_reloc_state.get("success", False):
                with self._lock:
                    self._reloc_status = {
                        "state": "failed",
                        "mode": "official",
                        "relocalized": False,
                        "message": str(official_reloc_state.get("message") or "官方定位启动失败"),
                        "ts": time.time(),
                    }
                    reloc_snap = dict(self._reloc_status)
                eng_st = self.engine_manager.status(
                    official_srv_online=self._official_mapping_available,
                    ros_attached=self._ros_attached,
                )
                return {
                    "success": False,
                    "prior_published": False,
                    "active": bool(eng_st.get("running", False)),
                    "active_map_name": active_name,
                    "localization": loc_res,
                    "slam_engine": eng_st,
                    "relocalization": reloc_snap,
                    "message": reloc_snap["message"],
                }
        with self._lock:
            if official_reloc_state is not None:
                self._reloc_status = {
                    "state": "relocalizing",
                    "mode": "official",
                    "relocalized": False,
                    "message": str(official_reloc_state.get("message") or "官方 SLAM 已加载工作地图并触发重定位"),
                    "ts": time.time(),
                }
            elif loc_res.get("success", True):
                self._reloc_status = {
                    "state": "relocalizing" if prior_path else "pending",
                    "mode": str(loc_res.get("mode") or ("prior_reloc" if prior_path else "localization")),
                    "message": str(loc_res.get("message") or "纯定位已启动"),
                    "ts": time.time(),
                }
            reloc_snap = dict(self._reloc_status)
        self._sync_imu_subscription()
        eng_st = self.engine_manager.status(
            official_srv_online=self._official_mapping_available,
            ros_attached=self._ros_attached,
        )
        return {
            "success": bool(loc_res.get("success", True)),
            "prior_published": prior_published,
            "active": bool(loc_res.get("success", True) and eng_st.get("running", False)),
            "active_map_name": active_name,
            "localization": loc_res,
            "slam_engine": eng_st,
            "relocalization": reloc_snap,
            "message": str(reloc_snap.get("message") or loc_res.get("message") or "已启动纯定位"),
        }

    def _activate_official_localization_session(self, *, launched: bool = False) -> Dict[str, Any]:
        """Verify an official working map is selected in MapManager and trigger global relocalization."""
        deadline = time.monotonic() + (4.0 if launched else 0.0)
        cur_ok = False
        cur_data: Optional[Dict[str, Any]] = None
        cur_detail = "http_unavailable"
        while True:
            cur_ok, cur_data, cur_detail = self._call_official_http_rpc_json(
                "aimdk.protocol.MappingService/GetCurrentWorkingMap", {}
            )
            if cur_detail != "http_unavailable" or time.monotonic() >= deadline:
                break
            time.sleep(0.25)

        if not cur_ok and cur_detail == "http_unavailable":
            return {"success": False, "message": "官方 MapManager HTTP RPC (:50000) 不可达，无法启动官方定位"}

        def _extract_map_name(obj: Optional[Dict[str, Any]]) -> str:
            if not isinstance(obj, dict):
                return ""
            for key in ("map_name", "current_map_name", "name"):
                v = str(obj.get(key) or "").strip()
                if v:
                    return v
            sub = obj.get("data")
            if isinstance(sub, dict):
                for key in ("map_name", "current_map_name", "name"):
                    v = str(sub.get(key) or "").strip()
                    if v:
                        return v
            return ""

        working_name = _extract_map_name(cur_data) if cur_ok else ""
        if not working_name:
            stored_ok, stored_data, _ = self._call_official_http_rpc_json(
                "aimdk.protocol.MappingService/GetStoredMapNames", {"command": 7}
            )
            candidates: List[str] = []
            if stored_ok and isinstance(stored_data, dict):
                search_dicts = [stored_data]
                if isinstance(stored_data.get("data"), dict):
                    search_dicts.insert(0, stored_data["data"])
                for sd in search_dicts:
                    for key in ("map_lists", "map_names", "names", "maps", "data"):
                        raw_list = sd.get(key)
                        if isinstance(raw_list, list):
                            for item in raw_list:
                                if isinstance(item, str) and item.strip():
                                    candidates.append(item.strip())
                                elif isinstance(item, dict):
                                    nm = _extract_map_name(item)
                                    if nm:
                                        candidates.append(nm)
                            if candidates:
                                break
                    if candidates:
                        break
            if not candidates:
                db = Path("/agibot/data/var/MapManagerModule/map.db")
                if db.is_file():
                    try:
                        with closing(sqlite3.connect(db.as_uri() + "?mode=ro", uri=True, timeout=0.25)) as conn:
                            for (nm,) in conn.execute("SELECT map_name FROM map"):
                                if str(nm or "").strip():
                                    candidates.append(str(nm).strip())
                    except Exception:
                        pass
            if not candidates:
                return {
                    "success": False,
                    "message": "官方地图库尚无已保存工作地图：请先使用官方 SLAM 建图并入库，或切换 FAST-LIO2 加载本地地图",
                }
            working_name = candidates[-1]
            set_ok, set_detail = self._call_official_mapping_rpc(
                "MappingService/SetCurrentWorkingMap", {"map_name": working_name}
            )
            if not set_ok:
                return {"success": False, "message": f"官方切换工作地图「{working_name}」失败：{set_detail}"}

        reloc_ok, reloc_detail = self._call_official_mapping_rpc(
            "RelocalizationService/StartGlobalRelocalization", {"map_name": working_name}
        )
        if not reloc_ok:
            return {"success": False, "message": f"官方 SLAM 全局重定位未确认 ({working_name})：{reloc_detail}"}
        return {"success": True, "message": f"官方 SLAM 已加载工作地图「{working_name}」并启动全局重定位"}

    @_serialized_session
    def stop_localization(self) -> Dict[str, Any]:
        """Stop pure localization process while keeping any loaded 2D/3D reference map visible."""
        if self._mapping_active:
            return {'success': False, 'message': '请先结束建图会话'}
        res = self.engine_manager.stop_localization(ros_attached=self._ros_attached)
        with self._lock:
            self._reset_odom('')
            self._mapping_active = False
            self._accumulate_enabled = False
            self._reloc_status = {
                "state": "idle",
                "mode": "",
                "message": str(res.get('message') or '已停止纯定位'),
                "ts": time.time(),
            }
            reloc_snap = dict(self._reloc_status)
        self._sync_imu_subscription()
        eng_st = self.engine_manager.status(
            official_srv_online=self._official_mapping_available,
            ros_attached=self._ros_attached,
        )
        return {
            "success": bool(res.get("success", True)),
            "active": bool(eng_st.get('running')),
            "slam_engine": eng_st,
            "relocalization": reloc_snap,
            "message": str(res.get("message") or "已停止纯定位"),
        }

    @_serialized_session
    def stop_engine(self) -> Dict[str, Any]:
        """Stop active SLAM mapping or idle/localization engine cleanly so user can switch or rebuild maps."""
        if self.bag_player.is_playing():
            self.stop_bag_playback()
        if self._mapping_active:
            self.stop_mapping()
        return self.stop_localization()

    @_serialized_session
    def trigger_relocalization(
        self,
        *,
        mode: str = "global",
        pose: Optional[Dict[str, float]] = None,
        map_name: str = "",
    ) -> Dict[str, Any]:
        norm_mode = "pose" if str(mode or "").strip().lower() == "pose" else "global"
        official = self._session_engine == 'official'
        has_live_localizer = bool(
            self._ros_attached
            and (
                (self._trigger_reloc_pub is not None and self._trigger_reloc_pub.get_subscription_count() > 0)
                or (self._initialpose_pub is not None and self._initialpose_pub.get_subscription_count() > 0)
            )
        )
        if self._ros_attached and not official and not has_live_localizer and self._expected_odom() != 'prior_reloc':
            return {'success': False, 'message': '请先选择引擎、加载地图并启动定位'}
        if self._ros_attached and (self._mapping_active or (official and norm_mode == 'pose')):
            return {'success': False, 'message': '当前模式不支持此重定位请求'}
        if norm_mode == "pose":
            if not pose or "x" not in pose or "y" not in pose:
                raise ValueError("pose relocalization requires x, y, yaw")
            px = float(pose["x"])
            py = float(pose["y"])
            pyaw = float(pose.get("yaw", 0.0))
            published = False
            if self._ros_attached and self._initialpose_pub is not None:
                try:
                    from geometry_msgs.msg import PoseWithCovarianceStamped  # type: ignore

                    msg = PoseWithCovarianceStamped()
                    if self._node is not None:
                        msg.header.stamp = self._node.get_clock().now().to_msg()
                    msg.header.frame_id = "map"
                    msg.pose.pose.position.x = px
                    msg.pose.pose.position.y = py
                    msg.pose.pose.orientation.z = math.sin(pyaw * 0.5)
                    msg.pose.pose.orientation.w = math.cos(pyaw * 0.5)
                    cov = [0.0] * 36
                    cov[0] = 0.25
                    cov[7] = 0.25
                    cov[35] = 0.068
                    msg.pose.covariance = cov
                    self._initialpose_pub.publish(msg)
                    published = True
                except Exception:
                    published = False
            if not self._ros_attached:
                self.record_pose(px, py, pyaw)
            detail = (
                f"已下发手动重定位初始位姿 ({px:.2f}, {py:.2f}, yaw={math.degrees(pyaw):+.0f}°)"
                + (" -> /initialpose，等待匹配验证" if published else "（仅本地预览）")
            )
            if self._ros_attached and not published:
                detail = '初始位姿发布失败，未重定位'
            ok = published or not self._ros_attached
            with self._lock:
                self._reloc_status = {"state": "pending" if published else ("preview" if ok else "failed"), "mode": "pose", "message": detail, "ts": time.time()}
            return {"success": ok, "mode": "pose", "published": published, "relocalization": dict(self._reloc_status), "message": detail}

        srv_ok, srv_detail = (
            self._call_official_mapping_rpc(
                "RelocalizationService/StartGlobalRelocalization",
                {"map_name": map_name} if map_name else {},
            )
            if self._ros_attached and official
            else (False, "ros_not_attached")
        )
        prior_triggered = False
        prior_error = ""
        with self._lock:
            prior_path = self._active_prior_map_path
        if not official and (prior_path or has_live_localizer) and self._ros_attached:
            pub = self._trigger_reloc_pub
            if pub is not None:
                try:
                    # FAST-LIO-only mapping/odom does not subscribe to this topic. Discover the
                    # actual prior_reloc subscription, not just the parent launch process.
                    if pub.get_subscription_count() == 0 and prior_path:
                        started = self.engine_manager.ensure_started(
                            "fast_lio", ros_attached=True, enable_prior_reloc=True, prior_map_path=prior_path,
                        )
                        if not started.get("success"):
                            raise RuntimeError(str(started.get("message") or "无法启动 prior_reloc"))
                        deadline = time.monotonic() + 3.0
                        while pub.get_subscription_count() == 0 and time.monotonic() < deadline:
                            time.sleep(0.05)
                    if pub.get_subscription_count() == 0:
                        raise RuntimeError("prior_reloc 节点尚未就绪，请稍后重试")
                    from std_msgs.msg import String as RosString  # type: ignore

                    if prior_path:
                        self._publish_prior_map_path(prior_path)
                    pub.publish(RosString(data="global"))
                    prior_triggered = True
                except Exception as exc:
                    prior_error = str(exc)
            else:
                prior_error = "prior_reloc ROS 发布器尚未就绪"
        detail = (
            "已触发官方全局重定位（StartGlobalRelocalization）"
            if srv_ok
            else (
                "已触发轻量 prior_reloc 粗到细全局重定位（FAST-LIO2 + ICP）"
                if prior_triggered
                else (prior_error or "全局重定位未下发：请加载先验地图并确认定位节点在线")
            )
        )
        with self._lock:
            self._reloc_status = {
                "state": "relocalizing" if (srv_ok or prior_triggered) else "unavailable",
                "mode": "prior_reloc" if prior_triggered else "global",
                "message": detail,
                "ts": time.time(),
            }
        return {
            "success": bool(srv_ok or prior_triggered or not self._ros_attached),
            "mode": "prior_reloc" if prior_triggered else "global",
            "official_called": srv_ok,
            "official_detail": srv_detail,
            "prior_triggered": prior_triggered,
            "relocalization": dict(self._reloc_status),
            "message": detail,
        }

    # -----------------------------------------------------------------------
    # System Health Monitor Snapshot
    # -----------------------------------------------------------------------

    def get_monitor_snapshot(self, bridge_mode: str = "standalone") -> Dict[str, Any]:
        now = time.monotonic()
        now_wall = time.time()
        with self._lock:
            topics = [s.to_dict(now) for s in self._topics.values()]
            if not self._ros_attached and self._allow_synthetic:
                tf_edges = [
                    {"parent": p, "child": c, "present": True, "static": p == "base_link", "age_s": 0.0, "hz": 10.0, "simulated": True}
                    for p, c in self._tf_expected
                ]
            else:
                tf_edges = []
                for p, c in self._tf_expected:
                    e = self._tf_edges.get((p, c))
                    if e is None:
                        tf_edges.append({"parent": p, "child": c, "present": False, "static": False, "age_s": None, "hz": 0.0})
                    else:
                        recent = [t for t in e["stamps"] if now - t <= HZ_WINDOW_S]
                        hz = round((len(recent) - 1) / (recent[-1] - recent[0]), 1) if len(recent) >= 2 and (recent[-1] - recent[0]) > 1e-4 else 0.0
                        tf_edges.append(
                            {
                                "parent": p,
                                "child": c,
                                "present": True,
                                "static": bool(e["static"]),
                                "age_s": round(max(0.0, now - e["last"]), 1),
                                "hz": hz,
                            }
                        )
            trajectory = [[x, y, yaw] for x, y, yaw in self._trajectory]
            nodes = list(self._ros_nodes)
            official_map_srv = bool(self._official_mapping_available)
            official_reloc_srv = bool(self._official_reloc_available)
            pose = {"x": round(self._pose[0], 3), "y": round(self._pose[1], 3), "yaw": round(self._pose[2], 3)}
            global_path = list(self._global_path)
            local_path = list(self._local_path)
            costmaps = {
                lk: {**entry[0], "version": entry[2]}
                for lk, entry in self._costmaps.items()
                if (now - entry[3]) <= 15.0
            }
            cameras: Dict[str, Any] = {}
            for src in CAMERA_SOURCE_TOPICS:
                raw_e = self._camera_raw.get(src)
                leg_e = self._camera_frames.get(src)
                ts_cam = raw_e[1] if raw_e is not None else (leg_e[1] if leg_e is not None else None)
                cameras[src] = {
                    "online": (now_wall - ts_cam) <= 2.5 if ts_cam is not None else False,
                    "age_s": round(max(0.0, now_wall - ts_cam), 1) if ts_cam is not None else None,
                    "topic": CAMERA_SOURCE_TOPICS[src],
                }
            mapping_active = self._mapping_active
            active_map_name = self._active_map_name
            reloc_status = dict(self._reloc_status)
            accumulate_enabled = self._accumulate_enabled
            map_to_odom_snap = self._map_to_odom
            odom_src_snap = self._external_odom_source
            loc_age_snap = now - self._last_localized_odom_mono
            if reloc_status.get('state') == 'localized' and loc_age_snap > 1.:
                reloc_status.update(state='stale', relocalized=False, message='等待有效地图位姿')
            pose_z_snap = self._pose_z

            scan_2d: List[List[float]] = []
            with self.clouds._lock:
                if np is not None and hasattr(self.clouds._scan_pts, "__len__") and len(self.clouds._scan_pts) > 0:
                    s_pts_raw = self.clouds._scan_pts.copy()
                else:
                    s_pts_raw = None
            if s_pts_raw is not None and len(s_pts_raw) > 0:
                s_pts = self._transform_scan_points_to_map(
                    s_pts_raw,
                    map_to_odom=map_to_odom_snap,
                    odom_source=odom_src_snap,
                    loc_age_s=loc_age_snap,
                )
                if len(s_pts) >= 20:
                    z_p10 = float(np.percentile(s_pts[:, 2], 10))
                    floor_z = (pose_z_snap - 0.94) if z_p10 < -0.35 else 0.0
                    keep = (s_pts[:, 2] >= floor_z + 0.18) & (s_pts[:, 2] <= floor_z + 1.45)
                    if int(keep.sum()) >= 20:
                        s_pts = s_pts[keep]
                stride = max(1, len(s_pts) // 600)
                scan_2d = [[round(float(p[0]), 2), round(float(p[1]), 2)] for p in s_pts[::stride]]

        eng_st = self.engine_manager.status(
            official_srv_online=official_map_srv,
            ros_attached=self._ros_attached,
        )
        if (
            mapping_active
            and self._ros_attached
            and eng_st.get("selected") == "fast_lio"
            and not eng_st.get("fast_lio_running")
            and eng_st.get("last_error")
        ):
            with self._lock:
                self._mapping_active = False
                self._accumulate_enabled = False
                mapping_active = False
                accumulate_enabled = False

        # P1-8: Always consult _synthesize_costmap(lk) when ROS costmap isn't live so
        # invalidated caches recompute on demand with updated version & origin.
        for lk in ("global", "local"):
            if lk not in costmaps:
                s_meta, _s_png, _s_ver = self._synthesize_costmap(lk)
                if s_meta is not None:
                    costmaps[lk] = s_meta

        return {
            "bridge_mode": bridge_mode,
            "pose": pose,
            "trajectory": trajectory,
            "global_path": global_path,
            "local_path": local_path,
            "live_scan_2d": scan_2d,
            "costmaps": costmaps,
            "topics": topics,
            "tf_edges": tf_edges,
            "ros_nodes": nodes[:40],
            "official_mapping_available": official_map_srv,
            "official_reloc_available": official_reloc_srv,
            "mapping_active": mapping_active,
            "active_map_name": active_map_name,
            "slam_engine": eng_st,
            "relocalization": reloc_status,
            "bag": self.bag_recorder.status(),
            "bag_playback": self.bag_player.status(),
            "accumulate_enabled": accumulate_enabled,
            "odom_source": (
                self._external_odom_source
                if (now - self._last_external_odom_mono) <= 3.0 and self._external_odom_source
                else (self.light_odom.odom_source if (self._ros_attached or self._allow_synthetic or self.light_odom.odom_source != "none") else "none")
            ),
            "lidar_specs": dict(G1_LIDAR_SPECS if is_g1_robot() else LIDAR_SPECS),
            "camera_sources": list(CAMERA_SOURCE_TOPICS.keys()),
            "cameras": cameras,
            "map_point_count": int(self.clouds._map.n),
            "map_voxel_m": round(float(self.clouds.map_voxel), 3),
            "map_max_points": int(self.clouds.max_map_points),
            "terrain_analysis_active": (now - self._last_terrain_map_mono) <= 3.0,
            "cloud_config": self.clouds.get_cloud_config(),
            "active_prior_map_path": self._active_prior_map_path,
            "odom_stuck_warning": self._odom_stuck_warning,
            "open_vocab": self.object_discovery.status(),
            # Omit heavy base64 thumbnails from 1.5s monitor poll; fetch on demand via thumbnail_url!
            "discovered_objects": self.object_discovery.list_objects(include_thumbnails=False),
        }

    def persist_discovered_objects(self, scene_maps_dir: Optional[Path] = None) -> bool:
        """Persist current discovered_objects list back to active map directory (unlink when empty)."""
        with self._lock:
            active_name = str(getattr(self, "_active_map_name", "") or "").strip()
            active_dir = getattr(self, "_active_map_dir", None)
            prior_path = str(getattr(self, "_active_prior_map_path", "") or "").strip()
        target_dir: Optional[Path] = None
        if scene_maps_dir is not None and active_name:
            target_dir = Path(scene_maps_dir) / active_name
        elif isinstance(active_dir, Path):
            target_dir = active_dir
        elif prior_path:
            target_dir = Path(prior_path).parent
        if target_dir is None or not target_dir.is_dir():
            return False
        disc_file = target_dir / "discovered_objects.json"
        items = self.object_discovery.export_list()
        try:
            if items:
                tmp = target_dir / f".discovered_objects.{os.getpid()}.tmp.json"
                tmp.write_text(json.dumps(items, ensure_ascii=False, indent=2), encoding="utf-8")
                os.replace(tmp, disc_file)
            elif disc_file.is_file():
                disc_file.unlink()
            return True
        except Exception:
            return False
