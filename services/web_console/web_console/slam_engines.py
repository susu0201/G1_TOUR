"""SLAM engine lifecycle manager, safe ROS bag recorder/player, and topic catalog.

Fixes:
- SafeBagRecorder uses threading.RLock() (eliminates start()/stop()->status() deadlock)
  and writes stderr to a log file instead of an undrained OS PIPE.
- SlamEngineManager caches pgrep & ros2 pkg prefix probes for 5.0s instead of forking
  4 subprocesses on every 1.5s /api/slam/monitor poll.
"""

from __future__ import annotations

import glob
import os
from pathlib import Path
import re
import shlex
import shutil
import signal
import subprocess
import threading
import time
from typing import Any, Dict, List, Optional, Tuple

BAG_PREFIX_RE = re.compile(r"^[A-Za-z0-9_-]{1,32}$")

BAG_TOPIC_CATALOG: Tuple[Dict[str, Any], ...] = (
    {
        "id": "lidar_down",
        "group": "LiDAR",
        "label": "胸部雷达降采样点云 (2Hz)",
        "topic": "/aima/hal/sensor/lidar_chest_front/lidar_pointcloud_down_sampling",
        "default_in_all": True,
        "bandwidth_note": "低带宽",
    },
    {
        "id": "lidar_raw",
        "group": "LiDAR",
        "label": "胸部雷达完整点云",
        "topic": "/aima/hal/sensor/lidar_chest_front/lidar_pointcloud",
        "default_in_all": True,
        "bandwidth_note": "中高带宽",
    },
    {
        "id": "lidar_imu",
        "group": "IMU",
        "label": "胸部雷达内置 IMU",
        "topic": "/aima/hal/sensor/lidar_chest_front/imu",
        "default_in_all": True,
        "bandwidth_note": "低带宽",
    },
    {
        "id": "lidar_packets",
        "group": "LiDAR",
        "label": "胸部雷达原始包 (Raw)",
        "topic": "/aima/hal/sensor/lidar_chest_front/lidar_raw_data",
        "default_in_all": True,
        "bandwidth_note": "高带宽",
    },
    {
        "id": "mc_state",
        "group": "运控与里程计",
        "label": "运控通用状态",
        "topic": "/aima/mc/common/state",
        "default_in_all": True,
        "bandwidth_note": "低带宽",
    },
    {
        "id": "odom",
        "group": "运控与里程计",
        "label": "底盘里程计 (/odom)",
        "topic": "/odom",
        "default_in_all": True,
        "bandwidth_note": "低带宽",
    },
    {
        "id": "slam_odom",
        "group": "运控与里程计",
        "label": "SLAM 定位里程计",
        "topic": "/slam/localization/odometry",
        "default_in_all": True,
        "bandwidth_note": "低带宽",
    },
    {
        "id": "slam_map_odom",
        "group": "运控与里程计",
        "label": "SLAM 建图里程计",
        "topic": "/slam/mapping/odometry",
        "default_in_all": True,
        "bandwidth_note": "低带宽",
    },
    {
        "id": "slam_lidar_odom",
        "group": "运控与里程计",
        "label": "官方激光里程计 (/slam/lidar_odom)",
        "topic": "/slam/lidar_odom",
        "default_in_all": True,
        "bandwidth_note": "低带宽",
    },
    {
        "id": "fast_lio_odom",
        "group": "运控与里程计",
        "label": "FAST-LIO2 里程计 (/Odometry)",
        "topic": "/Odometry",
        "default_in_all": True,
        "bandwidth_note": "低带宽",
    },
    {
        "id": "fast_lio_registered",
        "group": "LiDAR",
        "label": "FAST-LIO2 配准点云 (/cloud_registered)",
        "topic": "/cloud_registered",
        "default_in_all": True,
        "bandwidth_note": "高带宽（与 /Odometry 配对用于离线回放与精修）",
    },
    {
        "id": "tf",
        "group": "TF",
        "label": "动态坐标变换 (/tf)",
        "topic": "/tf",
        "default_in_all": True,
        "bandwidth_note": "低带宽",
    },
    {
        "id": "tf_static",
        "group": "TF",
        "label": "静态坐标变换 (/tf_static)",
        "topic": "/tf_static",
        "default_in_all": True,
        "bandwidth_note": "极低带宽",
    },
    {
        "id": "cam_front",
        "group": "压缩图像",
        "label": "主前视平视 RGB (Orin原生双目左 · 10Hz)",
        "topic": "/aima/hal/sensor/stereo_head_front_left/rgb_image/compressed",
        "default_in_all": False,
        "bandwidth_note": "约 2.0MB/s · 稳定 10Hz",
    },
    {
        "id": "cam_front_center",
        "group": "压缩图像",
        "label": "头部中置交互 RGB (跨SoC低频)",
        "topic": "/aima/hal/sensor/rgb_head_front_center/rgb_image/compressed",
        "default_in_all": False,
        "bandwidth_note": "低频备选",
    },
    {
        "id": "cam_rgbd",
        "group": "压缩图像",
        "label": "俯视 RGB-D 彩色 (压缩)",
        "topic": "/aima/hal/sensor/rgbd_head_front/rgb_image/compressed",
        "default_in_all": False,
        "bandwidth_note": "约 0.8MB/s",
    },
    {
        "id": "cam_rear",
        "group": "压缩图像",
        "label": "头部后视 RGB (压缩)",
        "topic": "/aima/hal/sensor/rgb_head_rear/rgb_image/compressed",
        "default_in_all": False,
        "bandwidth_note": "约 0.8MB/s",
    },
)

def is_g1_robot() -> bool:
    return os.environ.get("ROBOT_TYPE", "").strip().lower() == "g1"


G1_BAG_TOPIC_CATALOG: Tuple[Dict[str, Any], ...] = (
    {
        "id": "g1_lidar_mid360",
        "group": "LiDAR",
        "label": "Livox MID-360 原始点云 (10Hz)",
        "topic": "/utlidar/cloud_livox_mid360",
        "default_in_all": True,
        "bandwidth_note": "中高带宽 · 建图核心",
    },
    {
        "id": "g1_imu_mid360",
        "group": "IMU",
        "label": "Livox MID-360 内置 IMU (200Hz)",
        "topic": "/utlidar/imu_livox_mid360",
        "default_in_all": True,
        "bandwidth_note": "低带宽",
    },
    {
        "id": "g1_imu_mps2",
        "group": "IMU",
        "label": "G1 归一化 IMU (m/s²)",
        "topic": "/g1/imu_livox_mps2",
        "default_in_all": True,
        "bandwidth_note": "低带宽 · FAST-LIO2 输入",
    },
    {
        "id": "fast_lio_odom",
        "group": "运控与里程计",
        "label": "FAST-LIO2 里程计 (/Odometry)",
        "topic": "/Odometry",
        "default_in_all": True,
        "bandwidth_note": "低带宽",
    },
    {
        "id": "fast_lio_registered",
        "group": "LiDAR",
        "label": "FAST-LIO2 配准点云 (/cloud_registered)",
        "topic": "/cloud_registered",
        "default_in_all": True,
        "bandwidth_note": "高带宽（与 /Odometry 配对用于离线回放）",
    },
    {
        "id": "g1_as2_odom",
        "group": "运控与里程计",
        "label": "AS2 定位里程计 (/slam/localized_odom)",
        "topic": "/slam/localized_odom",
        "default_in_all": True,
        "bandwidth_note": "低带宽",
    },
    {
        "id": "g1_obstacles_cloud",
        "group": "LiDAR",
        "label": "去地面障碍点云 (/g1/obstacles_cloud)",
        "topic": "/g1/obstacles_cloud",
        "default_in_all": False,
        "bandwidth_note": "低带宽",
    },
    {
        "id": "unitree_slam_odom",
        "group": "运控与里程计",
        "label": "宇树建图里程计 (/unitree/slam_mapping/odom)",
        "topic": "/unitree/slam_mapping/odom",
        "default_in_all": False,
        "bandwidth_note": "低带宽 · 兼容历史包",
    },
    {
        "id": "unitree_slam_points",
        "group": "LiDAR",
        "label": "宇树建图点云 (/unitree/slam_mapping/points)",
        "topic": "/unitree/slam_mapping/points",
        "default_in_all": False,
        "bandwidth_note": "中高带宽 · 兼容历史包",
    },
    {
        "id": "tf",
        "group": "TF",
        "label": "动态坐标变换 (/tf)",
        "topic": "/tf",
        "default_in_all": True,
        "bandwidth_note": "低带宽",
    },
    {
        "id": "tf_static",
        "group": "TF",
        "label": "静态坐标变换 (/tf_static)",
        "topic": "/tf_static",
        "default_in_all": True,
        "bandwidth_note": "极低带宽",
    },
)


def get_bag_topic_catalog() -> Tuple[Dict[str, Any], ...]:
    return G1_BAG_TOPIC_CATALOG if is_g1_robot() else BAG_TOPIC_CATALOG


DEFAULT_RECORD_BAG_TOPICS = tuple(item["topic"] for item in BAG_TOPIC_CATALOG if item.get("default_in_all"))
G1_DEFAULT_RECORD_BAG_TOPICS = tuple(item["topic"] for item in G1_BAG_TOPIC_CATALOG if item.get("default_in_all"))
ALLOWED_BAG_TOPICS = frozenset(
    item["topic"] for item in (*BAG_TOPIC_CATALOG, *G1_BAG_TOPIC_CATALOG)
)
BAG_ID_TO_TOPIC = {item["id"]: item["topic"] for item in (*BAG_TOPIC_CATALOG, *G1_BAG_TOPIC_CATALOG)}
CAMERA_BAG_TOPICS = tuple(item["topic"] for item in BAG_TOPIC_CATALOG if item.get("group") == "压缩图像")

VALID_SLAM_ENGINES = ("official", "fast_lio", "lightweight")
OFFICIAL_SLAM_SCRIPT = Path("/agibot/software/nav/scripts/slam/start_slam.sh")
OFFICIAL_MAP_MANAGER_SCRIPT = Path("/agibot/software/nav/scripts/map_manager/start_map_manager.sh")
OFFICIAL_SLAM_BIN = Path("/agibot/software/nav/bin/slam")
OFFICIAL_ENV_SCRIPT = Path("/agibot/software/entry/cfg/env.sh")

OFFICIAL_SLAM_PGREP = r"slam_config\.yaml|/agibot/software/nav/bin/slam|start_slam\.sh"
OFFICIAL_MM_PGREP = r"map_manager_config\.yaml|bin/map_manager|start_map_manager\.sh"


def _tail_file_text(path: Optional[Path], max_chars: int = 240) -> str:
    if path is None or not path.is_file():
        return ""
    try:
        raw = path.read_bytes()
        return raw[-2048:].decode("utf-8", errors="replace").strip()[-max_chars:]
    except Exception:
        return ""


def _close_err_log_on(owner: Any) -> None:
    err_f = getattr(owner, "_err_log_file", None)
    if err_f is not None:
        try:
            err_f.close()
        except Exception:
            pass
        owner._err_log_file = None


class SafeBagRecorder:
    """Whitelist-only MCAP/SQLite3 rosbag2 recorder matching 18F mapping guide topics."""

    def __init__(self, project_root: Path) -> None:
        self.project_root = project_root
        self._lock = threading.RLock()
        self._proc: Optional[subprocess.Popen[bytes]] = None
        self._err_log_file: Optional[Any] = None
        self._err_log_path: Optional[Path] = None
        self._bag_path: str = ""
        self._started_mono: float = 0.0
        self._last_error: str = ""
        self._active_mode: str = "all"
        self._active_topics: List[str] = list(DEFAULT_RECORD_BAG_TOPICS)

    def _close_err_log_locked(self) -> None:
        _close_err_log_on(self)

    def _resolve_bag_root(self) -> Path:
        primary = self.project_root / "data" / "bags"
        try:
            primary.mkdir(parents=True, exist_ok=True)
            if os.access(primary, os.W_OK):
                return primary
        except OSError:
            pass
        fallback = self.project_root / "logs" / "bags"
        fallback.mkdir(parents=True, exist_ok=True)
        return fallback

    def _dir_size_mb(self, path_str: str) -> float:
        if not path_str:
            return 0.0
        p = Path(path_str)
        if not p.exists():
            return 0.0
        total = 0
        try:
            for item in p.rglob("*"):
                if item.is_file():
                    total += item.stat().st_size
        except OSError:
            pass
        return round(total / (1024.0 * 1024.0), 2)

    @staticmethod
    def sanitize_prefix(prefix: str) -> str:
        clean = str(prefix or "floor18_mapping").strip()
        if not BAG_PREFIX_RE.fullmatch(clean):
            raise ValueError("Bag prefix must match ^[A-Za-z0-9_-]{1,32}$")
        return clean

    @staticmethod
    def detect_storage_id(search_globs: Optional[List[str]] = None) -> str:
        patterns = search_globs or [
            "/opt/ros/*/lib/*rosbag2_storage_mcap*",
            "/usr/lib/*/*rosbag2_storage_mcap*",
        ]
        for pat in patterns:
            if glob.glob(pat):
                return "mcap"
        return "sqlite3"

    def disk_free_gb(self) -> Dict[str, Any]:
        preferred = Path("/agibot/data")
        target = preferred if preferred.exists() else self.project_root
        try:
            usage = shutil.disk_usage(target)
            return {
                "path": str(target),
                "free_gb": round(usage.free / (1024.0**3), 2),
                "total_gb": round(usage.total / (1024.0**3), 2),
            }
        except OSError:
            return {"path": str(target), "free_gb": None, "total_gb": None}

    @staticmethod
    def resolve_topics(
        *,
        mode: str = "all",
        topics: Optional[List[str]] = None,
        include_cameras: bool = False,
    ) -> Tuple[str, List[str]]:
        norm_mode = str(mode or "all").strip().lower()
        if norm_mode not in ("all", "custom"):
            raise ValueError(f"Bag recording mode must be 'all' or 'custom', got {mode!r}")
        if norm_mode == "all":
            chosen = list(G1_DEFAULT_RECORD_BAG_TOPICS if is_g1_robot() else DEFAULT_RECORD_BAG_TOPICS)
            if include_cameras and not is_g1_robot():
                chosen.extend(CAMERA_BAG_TOPICS)
            return norm_mode, list(dict.fromkeys(chosen))
        resolved: List[str] = []
        for raw_item in topics or []:
            tok = str(raw_item or "").strip()
            if not tok:
                continue
            mapped = BAG_ID_TO_TOPIC.get(tok, tok)
            if mapped not in ALLOWED_BAG_TOPICS:
                raise ValueError(f"Topic not in hardware whitelist: {tok}")
            resolved.append(mapped)
        deduped = list(dict.fromkeys(resolved))
        if not deduped:
            raise ValueError("自定义录包模式至少需要勾选 1 个话题")
        return norm_mode, deduped

    def start(
        self,
        prefix: str = "floor18_mapping",
        *,
        mode: str = "all",
        topics: Optional[List[str]] = None,
        include_cameras: bool = False,
    ) -> Dict[str, Any]:
        clean = self.sanitize_prefix(prefix)
        norm_mode, chosen_topics = self.resolve_topics(
            mode=mode,
            topics=topics,
            include_cameras=include_cameras,
        )
        with self._lock:
            if self._proc is not None and self._proc.poll() is None:
                return self.status()
            if shutil.which("ros2") is None:
                self._last_error = "当前环境未找到 ros2 CLI，无法直接录包（仿真模式正常）"
                self._active_mode = norm_mode
                self._active_topics = list(chosen_topics)
                return {**self.status(), "success": False, "message": self._last_error}

            storage_id = self.detect_storage_id()
            bag_root = self._resolve_bag_root()
            out_dir = bag_root / f"{clean}_{time.strftime('%Y%m%d_%H%M%S')}"
            cmd = ["ros2", "bag", "record", "-s", storage_id, "-o", str(out_dir), *chosen_topics]
            self._close_err_log_locked()
            log_dir = self.project_root / "logs"
            log_dir.mkdir(parents=True, exist_ok=True)
            self._err_log_path = log_dir / "rosbag_record.log"
            try:
                self._err_log_file = self._err_log_path.open("wb")
                self._proc = subprocess.Popen(
                    cmd,
                    stdin=subprocess.DEVNULL,
                    stdout=subprocess.DEVNULL,
                    stderr=self._err_log_file,
                )
                self._bag_path = str(out_dir)
                self._started_mono = time.monotonic()
                self._last_error = ""
                self._active_mode = norm_mode
                self._active_topics = list(chosen_topics)
                time.sleep(0.25)
                if self._proc.poll() is not None and self._proc.returncode not in (0, -signal.SIGINT):
                    rc_val = self._proc.returncode
                    self._close_err_log_locked()
                    err_txt = _tail_file_text(self._err_log_path)
                    self._proc = None
                    self._last_error = err_txt or f"ros2 bag record exited immediately (rc={rc_val})"
                    return {**self.status(), "success": False, "message": f"录包启动失败：{self._last_error}"}
            except OSError as exc:
                self._close_err_log_locked()
                self._proc = None
                self._last_error = f"启动 ros2 bag record 失败: {exc}"
                return {**self.status(), "success": False, "message": self._last_error}
        return {
            **self.status(),
            "success": True,
            "message": f"已开始 {storage_id.upper()} 录包（{norm_mode} · {len(chosen_topics)} 个话题）-> {out_dir}",
        }

    def stop(self) -> Dict[str, Any]:
        with self._lock:
            proc = self._proc
            path_str = self._bag_path
            if proc is None or proc.poll() is not None:
                self._proc = None
                self._close_err_log_locked()
                return {**self.status(), "success": True, "message": "当前未在录包"}
        try:
            proc.send_signal(signal.SIGINT)
            proc.wait(timeout=5.0)
        except subprocess.TimeoutExpired:
            proc.terminate()
            try:
                proc.wait(timeout=2.0)
            except subprocess.TimeoutExpired:
                proc.kill()
        with self._lock:
            self._proc = None
            self._close_err_log_locked()
        return {**self.status(), "success": True, "message": f"已停止并封尾保存数据包：{path_str}"}

    def status(self) -> Dict[str, Any]:
        with self._lock:
            running = self._proc is not None and self._proc.poll() is None
            if self._proc is not None and not running and self._proc.returncode not in (0, None, -signal.SIGINT):
                self._close_err_log_locked()
                err = _tail_file_text(self._err_log_path)
                if err:
                    self._last_error = err
                self._proc = None
            duration_s = round(time.monotonic() - self._started_mono, 1) if running and self._started_mono > 0 else 0.0
            return {
                "recording": running,
                "storage": self.detect_storage_id(),
                "mode": self._active_mode,
                "topics": list(self._active_topics),
                "topic_count": len(self._active_topics),
                "bag_path": self._bag_path,
                "duration_s": duration_s,
                "size_mb": self._dir_size_mb(self._bag_path),
                "last_error": self._last_error,
                **self.disk_free_gb(),
            }


from .bag_replay_engine import IsolatedBagReplayEngine, has_valid_sqlite_bag


class SafeBagPlayer:
    """Discover recorded ROS 2 bags (sqlite3/mcap) and replay them via in-process isolated engine."""

    def __init__(self, project_root: Path, on_frame: Any = None) -> None:
        self.project_root = project_root
        self._lock = threading.RLock()
        self._isolated = IsolatedBagReplayEngine(on_frame=on_frame)
        self._use_isolated = False
        self._proc: Optional[subprocess.Popen[bytes]] = None
        self._err_log_file: Optional[Any] = None
        self._err_log_path: Optional[Path] = None
        self._bag_name: str = ""
        self._bag_path: str = ""
        self._rate: float = 1.0
        self._loop: bool = False
        self._paused: bool = False
        self._duration_s: float = 0.0
        self._started_mono: float = 0.0
        self._paused_at_mono: float = 0.0
        self._paused_total_s: float = 0.0
        self._simulated: bool = False
        self._last_error: str = ""

    def set_frame_callback(self, cb: Any) -> None:
        self._isolated.set_callback(cb)

    def _close_err_log_locked(self) -> None:
        _close_err_log_on(self)

    def is_playing(self) -> bool:
        with self._lock:
            return self._is_running_locked()

    def _bag_roots(self) -> List[Path]:
        roots: List[Path] = []
        candidates: List[Path] = [
            self.project_root / "data" / "bags",
            self.project_root / "logs" / "bags",
            Path("/agibot/data/bag"),
        ]
        extra_env = os.environ.get("G1_EXTRA_BAG_DIRS", "").strip()
        if extra_env:
            for part in extra_env.split(os.pathsep):
                p = part.strip()
                if p:
                    candidates.append(Path(p))
        elif is_g1_robot():
            candidates.append(Path("/home/swf/ROBOT/from_4090/robot_console_data/rosbags"))
        for cand in candidates:
            if cand.exists() and cand.is_dir() and cand not in roots:
                roots.append(cand)
        return roots

    @staticmethod
    def _parse_bag_metadata(bag_dir: Path) -> Dict[str, Any]:
        meta_path = bag_dir / "metadata.yaml"
        duration_s = 0.0
        message_count = 0
        storage = "sqlite3"
        topics: List[Dict[str, Any]] = []
        if meta_path.exists():
            try:
                import yaml  # type: ignore

                raw = yaml.safe_load(meta_path.read_text(encoding="utf-8")) or {}
                info = raw.get("rosbag2_bagfile_information") or {}
                storage = str(info.get("storage_identifier") or "sqlite3")
                dur_ns = int((info.get("duration") or {}).get("nanoseconds") or 0)
                duration_s = round(max(0.0, dur_ns / 1e9), 1)
                message_count = int(info.get("message_count") or 0)
                for entry in info.get("topics_with_message_count") or []:
                    tm = (entry or {}).get("topic_metadata") or {}
                    t_name = str(tm.get("name") or "").strip()
                    if t_name:
                        topics.append(
                            {
                                "name": t_name,
                                "type": str(tm.get("type") or ""),
                                "count": int((entry or {}).get("message_count") or 0),
                            }
                        )
            except Exception:
                pass
        size_bytes = 0
        try:
            for item in bag_dir.rglob("*"):
                if item.is_file():
                    size_bytes += item.stat().st_size
                    if item.suffix == ".mcap":
                        storage = "mcap"
        except OSError:
            pass
        try:
            mtime = bag_dir.stat().st_mtime
        except OSError:
            mtime = 0.0
        return {
            "name": bag_dir.name,
            "path": str(bag_dir),
            "storage": storage,
            "duration_s": duration_s,
            "message_count": message_count,
            "topic_count": len(topics),
            "topics": topics,
            "size_mb": round(size_bytes / (1024.0 * 1024.0), 2),
            "mtime": round(mtime, 1),
            "modified_at": time.strftime("%Y-%m-%d %H:%M:%S", time.localtime(mtime)) if mtime > 0 else "",
        }

    def list_bags(self) -> List[Dict[str, Any]]:
        found: Dict[str, Dict[str, Any]] = {}

        def _try_register(bag_dir: Path, display_name: Optional[str] = None) -> None:
            has_meta = (bag_dir / "metadata.yaml").exists()
            has_data = any(bag_dir.glob("*.db3")) or any(bag_dir.glob("*.mcap"))
            if not (has_meta or has_data):
                return
            name = display_name or bag_dir.name
            if name not in found:
                entry = self._parse_bag_metadata(bag_dir)
                entry["name"] = name
                found[name] = entry

        for root in self._bag_roots():
            try:
                for d in root.iterdir():
                    if not d.is_dir():
                        continue
                    has_direct = (d / "metadata.yaml").exists() or any(d.glob("*.db3")) or any(d.glob("*.mcap"))
                    if has_direct:
                        _try_register(d)
                        continue
                    # Support archived G1 nested layouts: <root>/<date>/<session>/bag/
                    for sub in d.iterdir():
                        if not sub.is_dir():
                            continue
                        if (sub / "metadata.yaml").exists() or any(sub.glob("*.db3")) or any(sub.glob("*.mcap")):
                            _try_register(sub, display_name=f"{d.name}_{sub.name[:8]}")
                        elif (sub / "bag").is_dir():
                            _try_register(sub / "bag", display_name=f"{d.name}_{sub.name[:8]}")
            except OSError:
                continue
        return sorted(found.values(), key=lambda x: float(x.get("mtime") or 0.0), reverse=True)

    def _find_bag(self, bag_name: str) -> Optional[Dict[str, Any]]:
        clean = str(bag_name or "").strip()
        if not clean or "/" in clean or "\\" in clean or ".." in clean:
            return None
        for item in self.list_bags():
            if item["name"] == clean:
                return item
        return None

    def start(self, bag_name: str, *, rate: float = 1.0, loop: bool = False) -> Dict[str, Any]:
        bag = self._find_bag(bag_name)
        if bag is None:
            raise FileNotFoundError(f"未找到数据包 '{bag_name}'")
        eff_rate = max(0.25, min(8.0, float(rate or 1.0)))
        self.stop()
        bag_path = Path(bag["path"])
        storage = str(bag.get("storage") or "sqlite3")
        with self._lock:
            self._bag_name = bag["name"]
            self._bag_path = str(bag_path)
            self._rate = eff_rate
            self._loop = bool(loop)
            self._paused = False
            self._duration_s = float(bag.get("duration_s") or 0.0)
            self._started_mono = time.monotonic()
            self._paused_at_mono = 0.0
            self._paused_total_s = 0.0
            self._last_error = ""
            if has_valid_sqlite_bag(bag_path):
                self._use_isolated = True
                self._simulated = False
                return self._isolated.start(bag["name"], bag_path, rate=eff_rate, loop=loop)
            self._use_isolated = False
            if shutil.which("ros2") is None:
                self._proc = None
                self._simulated = True
                return {
                    **self._status_locked(),
                    "success": True,
                    "message": f"已启动数据包回放（无 ROS2 CLI 预览模式）：{bag['name']} ({eff_rate}x)",
                }
            cmd = ["ros2", "bag", "play", str(bag_path), f"--storage={storage}", "--rate", f"{eff_rate:g}"]
            if loop:
                cmd.append("--loop")
            self._close_err_log_locked()
            log_dir = self.project_root / "logs"
            log_dir.mkdir(parents=True, exist_ok=True)
            self._err_log_path = log_dir / "rosbag_play.log"
            try:
                self._err_log_file = self._err_log_path.open("wb")
                self._proc = subprocess.Popen(
                    cmd,
                    stdin=subprocess.DEVNULL,
                    stdout=subprocess.DEVNULL,
                    stderr=self._err_log_file,
                )
                self._simulated = False
            except OSError as exc:
                self._close_err_log_locked()
                self._proc = None
                self._simulated = False
                self._last_error = f"启动 ros2 bag play 失败: {exc}"
                return {**self._status_locked(), "success": False, "message": self._last_error}
            return {
                **self._status_locked(),
                "success": True,
                "message": f"正在回放数据包 {bag['name']}（{eff_rate:g}x{' · 循环' if loop else ''}），自动累计 3D 点云与 2D 栅格",
            }

    def seek(self, position_s: float, rate: Optional[float] = None) -> Dict[str, Any]:
        with self._lock:
            if self._use_isolated:
                return self._isolated.seek(position_s, rate=rate)
            if rate is not None:
                self._rate = max(0.25, min(8.0, float(rate)))
            return {**self._status_locked(), "success": True, "message": "已更新回放倍率"}

    def toggle_pause(self) -> Dict[str, Any]:
        with self._lock:
            if self._use_isolated:
                return self._isolated.toggle_pause()
            playing = self._is_running_locked()
            if not playing:
                return {**self._status_locked(), "success": False, "message": "当前没有正在回放的数据包"}
            now = time.monotonic()
            if not self._paused:
                if self._proc is not None and self._proc.poll() is None:
                    try:
                        self._proc.send_signal(signal.SIGSTOP)
                    except OSError:
                        pass
                self._paused = True
                self._paused_at_mono = now
                msg = f"已暂停回放 {self._bag_name}"
            else:
                if self._proc is not None and self._proc.poll() is None:
                    try:
                        self._proc.send_signal(signal.SIGCONT)
                    except OSError:
                        pass
                if self._paused_at_mono > 0:
                    self._paused_total_s += max(0.0, now - self._paused_at_mono)
                self._paused = False
                self._paused_at_mono = 0.0
                msg = f"已恢复回放 {self._bag_name}"
            return {**self._status_locked(), "success": True, "message": msg}

    def stop(self) -> Dict[str, Any]:
        with self._lock:
            use_iso = self._use_isolated
            self._use_isolated = False
        if use_iso:
            return self._isolated.stop()
        with self._lock:
            proc = self._proc
            was_active = self._is_running_locked()
            prev_name = self._bag_name
            self._proc = None
            self._paused = False
            self._simulated = False
            self._close_err_log_locked()
        if proc is not None and proc.poll() is None:
            try:
                proc.send_signal(signal.SIGCONT)
            except OSError:
                pass
            try:
                proc.send_signal(signal.SIGINT)
                proc.wait(timeout=3.0)
            except subprocess.TimeoutExpired:
                proc.terminate()
                try:
                    proc.wait(timeout=1.5)
                except subprocess.TimeoutExpired:
                    proc.kill()
        with self._lock:
            return {
                **self._status_locked(),
                "success": True,
                "message": f"已停止回放 {prev_name}" if was_active else "当前未在回放数据包",
            }

    def _is_running_locked(self) -> bool:
        if self._use_isolated:
            return self._isolated.is_playing()
        if self._simulated:
            if self._duration_s > 0 and not self._loop:
                elapsed = self._elapsed_locked()
                if elapsed >= self._duration_s:
                    self._simulated = False
                    return False
            return True
        if self._proc is None:
            return False
        if self._proc.poll() is None:
            return True
        if self._proc.returncode not in (0, None, -signal.SIGINT, -signal.SIGTERM):
            self._close_err_log_locked()
            err = _tail_file_text(self._err_log_path)
            if err:
                self._last_error = err
        else:
            self._close_err_log_locked()
        self._proc = None
        self._paused = False
        return False

    def _elapsed_locked(self) -> float:
        if self._started_mono <= 0:
            return 0.0
        ref = self._paused_at_mono if (self._paused and self._paused_at_mono > 0) else time.monotonic()
        active_wall = max(0.0, ref - self._started_mono - self._paused_total_s)
        scaled = active_wall * self._rate
        if self._duration_s > 0:
            if self._loop:
                return scaled % self._duration_s
            return min(self._duration_s, scaled)
        return scaled

    def _status_locked(self) -> Dict[str, Any]:
        if self._use_isolated:
            return self._isolated.status()
        playing = self._is_running_locked()
        elapsed = round(self._elapsed_locked(), 1) if playing else 0.0
        pct = round(min(100.0, (elapsed / self._duration_s) * 100.0), 1) if (playing and self._duration_s > 0) else 0.0
        return {
            "playing": playing,
            "paused": bool(playing and self._paused),
            "bag_name": self._bag_name if playing else "",
            "bag_path": self._bag_path if playing else "",
            "rate": self._rate,
            "loop": self._loop,
            "elapsed_s": elapsed,
            "duration_s": self._duration_s,
            "progress_pct": pct,
            "progress": round(pct / 100.0, 4),
            "isolated": False,
            "simulated": self._simulated,
            "last_error": self._last_error,
        }

    def status(self) -> Dict[str, Any]:
        with self._lock:
            return self._status_locked()


class SlamEngineManager:
    """Manages selectable SLAM backends on Orin NX and local 4090 simulation.

    Caches external `pgrep` / `ros2 pkg prefix` probes for 5.0s to prevent fork storms.
    """

    _PROBE_CACHE_TTL_S = 5.0

    def __init__(self, project_root: Path) -> None:
        self.project_root = Path(project_root)
        self._lock = threading.Lock()
        self._selected: str = "fast_lio"
        self._active: str = "none"
        self._fast_lio_mode: str = "mapping"
        self._prior_map_path: str = ""
        self._procs: Dict[str, subprocess.Popen] = {}
        self._log_files: Dict[str, Any] = {}
        self._last_error: str = ""
        self._simulated: bool = False
        self._probe_cache_ts: float = 0.0
        self._cached_off_up: bool = False
        self._cached_mm_up: bool = False
        self._cached_fl_up: bool = False
        self._cached_fl_avail: Optional[bool] = None

    def _invalidate_probe_cache_locked(self) -> None:
        self._probe_cache_ts = 0.0

    @staticmethod
    def _safe_signal_pid(pid: int, sig: int) -> None:
        if pid <= 1 or pid == os.getpid():
            return
        try:
            my_pgid = os.getpgid(os.getpid())
            target_pgid = os.getpgid(pid)
            if target_pgid > 1 and target_pgid != my_pgid:
                os.killpg(target_pgid, sig)
            else:
                os.kill(pid, sig)
        except ProcessLookupError:
            return
        except Exception:
            try:
                os.kill(pid, sig)
            except Exception:
                pass

    @staticmethod
    def _pgrep_running(pattern: str) -> bool:
        try:
            res = subprocess.run(
                ["pgrep", "-f", pattern],
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                timeout=1.5,
                check=False,
            )
            return res.returncode == 0
        except Exception:
            return False

    def _official_scripts_exist(self) -> bool:
        return OFFICIAL_SLAM_SCRIPT.is_file() and OFFICIAL_SLAM_BIN.is_file()

    def _terrain_analysis_available(self) -> bool:
        install_bin = (
            self.project_root / "ros2_ws" / "install" / "terrain_analysis" / "lib" / "terrain_analysis" / "terrainAnalysis"
        )
        return install_bin.is_file()

    def _fast_lio_available(self) -> bool:
        install_bin = self.project_root / "ros2_ws" / "install" / "fast_lio" / "lib" / "fast_lio" / "fastlio_mapping"
        if install_bin.is_file():
            return True
        if self._cached_fl_avail is not None:
            return self._cached_fl_avail
        if shutil.which("ros2") is None:
            self._cached_fl_avail = False
            return False
        try:
            res = subprocess.run(
                ["ros2", "pkg", "prefix", "fast_lio"],
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                timeout=2.0,
                check=False,
            )
            self._cached_fl_avail = res.returncode == 0
            return self._cached_fl_avail
        except Exception:
            self._cached_fl_avail = False
            return False

    def _is_managed_proc_alive(self, key: str) -> bool:
        p = self._procs.get(key)
        return p is not None and p.poll() is None

    def _stop_proc_keys(self, keys: Tuple[str, ...]) -> None:
        for k in keys:
            proc = self._procs.pop(k, None)
            lf = self._log_files.pop(k, None)
            if proc is not None and proc.poll() is None:
                self._safe_signal_pid(proc.pid, signal.SIGINT)
                try:
                    proc.wait(timeout=3.0)
                except subprocess.TimeoutExpired:
                    self._safe_signal_pid(proc.pid, signal.SIGTERM)
                    try:
                        proc.wait(timeout=2.0)
                    except subprocess.TimeoutExpired:
                        self._safe_signal_pid(proc.pid, signal.SIGKILL)
            if lf is not None:
                try:
                    lf.close()
                except Exception:
                    pass

    def _spawn_bg(self, key: str, bash_cmd: str, log_name: str) -> subprocess.Popen:
        log_dir = self.project_root / "logs"
        log_dir.mkdir(parents=True, exist_ok=True)
        lf = (log_dir / log_name).open("a", encoding="utf-8")
        lf.write(f"\n--- [{time.strftime('%Y-%m-%d %H:%M:%S')}] launch {key} ---\n")
        lf.flush()
        proc = subprocess.Popen(
            ["bash", "-lc", bash_cmd],
            stdout=lf,
            stderr=subprocess.STDOUT,
            start_new_session=True,
        )
        self._procs[key] = proc
        self._log_files[key] = lf
        return proc

    def select_engine(self, engine: str) -> str:
        norm = str(engine or "official").strip().lower()
        if norm not in VALID_SLAM_ENGINES:
            raise ValueError(f"Unsupported slam_engine: {engine!r} (expected one of {VALID_SLAM_ENGINES})")
        with self._lock:
            self._selected = norm
        return norm

    def ensure_started(
        self,
        engine: str,
        *,
        ros_attached: bool = False,
        enable_prior_reloc: bool = False,
        prior_map_path: str = "",
        mode_label: str = "",
        fresh_mapping: bool = False,
    ) -> Dict[str, Any]:
        norm = str(engine).strip().lower()
        if norm not in VALID_SLAM_ENGINES:
            raise ValueError(f"Unsupported slam_engine: {engine!r}")
        target_fl_mode = "prior_reloc" if enable_prior_reloc else (str(mode_label or "").strip() or "mapping")
        with self._lock:
            self._invalidate_probe_cache_locked()
            self._last_error = ""
            if ros_attached:
                for key, pattern in (("official_slam", OFFICIAL_SLAM_PGREP),
                                     ("fast_lio", "fastlio_mapping|[p]rior_reloc_node|fast_lio_x2.launch.py|fast_lio_g1.launch.py")):
                    if not self._is_managed_proc_alive(key) and self._pgrep_running(pattern):
                        self._last_error = f"外部托管 {key} 正在运行，请由原启动方停止后再试"
                        return {"success": False, "message": self._last_error}
                if self._active not in ("none", norm):
                    return {"success": False, "message": "请先停止当前引擎，再切换定位或建图"}
            self._selected = norm
            if norm == "lightweight":
                self._stop_proc_keys(("fast_lio", "official_slam"))
                self._active = "lightweight"
                self._simulated = not ros_attached
                return {
                    "success": True,
                    "engine": "lightweight",
                    "launched": False,
                    "message": "已切换为轻量预览里程计 (IMU + 2D 扫描匹配)",
                }

            if norm == "official":
                self._stop_proc_keys(("fast_lio",))
                if not ros_attached:
                    self._active = "official"
                    self._simulated = True
                    return {
                        "success": True,
                        "engine": "official",
                        "launched": False,
                        "simulated": True,
                        "message": "本地仿真模式：已选择官方 SLAM 流程",
                    }
                if not self._official_scripts_exist():
                    self._active = "none"
                    self._simulated = False
                    self._last_error = "未检测到 /agibot/software/nav/scripts/slam/start_slam.sh"
                    return {
                        "success": False,
                        "engine": "official",
                        "launched": False,
                        "message": self._last_error,
                    }
                launched_parts: List[str] = []
                env_prefix = (
                    "set +u; "
                    "[ -f /agibot/etc/basic_env ] && source /agibot/etc/basic_env; "
                    "[ -f /opt/ros/humble/setup.bash ] && source /opt/ros/humble/setup.bash; "
                    "[ -f /agibot/software/entry/cfg/env.sh ] && source /agibot/software/entry/cfg/env.sh; "
                    "export AGIBOT_MQTT_BROKER_IP=${AGIBOT_MQTT_BROKER_IP:-10.0.1.40}; "
                )
                if not self._is_managed_proc_alive("official_slam") and not self._pgrep_running(OFFICIAL_SLAM_PGREP):
                    self._spawn_bg("official_slam", f"{env_prefix} exec {OFFICIAL_SLAM_SCRIPT}", "official_slam.log")
                    launched_parts.append("slam")
                if (
                    OFFICIAL_MAP_MANAGER_SCRIPT.is_file()
                    and not self._is_managed_proc_alive("official_map_manager")
                    and not self._pgrep_running(OFFICIAL_MM_PGREP)
                ):
                    self._spawn_bg(
                        "official_map_manager", f"{env_prefix} exec {OFFICIAL_MAP_MANAGER_SCRIPT}", "official_map_manager.log"
                    )
                    launched_parts.append("map_manager")
                self._active = "official"
                self._simulated = False
                if launched_parts:
                    return {
                        "success": True,
                        "engine": "official",
                        "launched": True,
                        "message": f"已自动拉起智元官方建图进程 ({' + '.join(launched_parts)})",
                    }
                return {
                    "success": True,
                    "engine": "official",
                    "launched": False,
                    "message": "智元官方 SLAM + MapManager 已在线运行（复用已有实例）",
                }

            # norm == "fast_lio"
            self._stop_proc_keys(("official_slam",))
            if not ros_attached:
                self._active = "fast_lio"
                self._fast_lio_mode = target_fl_mode
                self._prior_map_path = str(prior_map_path or "")
                self._simulated = True
                return {
                    "success": True,
                    "engine": "fast_lio",
                    "mode": target_fl_mode,
                    "launched": False,
                    "simulated": True,
                    "message": f"本地仿真模式：已切换至自研 FAST-LIO2 ({target_fl_mode})",
                }
            if not self._fast_lio_available():
                self._last_error = "fast_lio ROS 2 包尚未编译安装（请运行 colcon build --packages-select fast_lio tour_guide_bringup）"
                return {
                    "success": False,
                    "engine": "fast_lio",
                    "launched": False,
                    "message": self._last_error,
                }
            fl_alive = self._is_managed_proc_alive("fast_lio") or self._pgrep_running("fastlio_mapping")
            prior_missing = enable_prior_reloc and not self._pgrep_running("[p]rior_reloc_node")
            # A fresh map must not reuse a warm tree or a pending IMU start window.
            if fl_alive and (self._fast_lio_mode != target_fl_mode or prior_missing or prior_map_path != self._prior_map_path
                             or (fresh_mapping and target_fl_mode == "mapping")):
                self._stop_proc_keys(("fast_lio",))
                if self._pgrep_running("fastlio_mapping|[p]rior_reloc_node"):
                    return {"success": False, "message": "旧 FAST-LIO 进程尚未退出"}
                fl_alive = False
            if not fl_alive:
                setup_ws = self.project_root / "ros2_ws" / "install" / "setup.bash"
                clean_map_path = str(prior_map_path or "").strip()
                if is_g1_robot():
                    pc2_host = os.environ.get("PC2_HOST", "192.168.1.50").strip() or "192.168.1.50"
                    src_mode = os.environ.get("G1_MAPPING_SOURCE_MODE", "tcp").strip() or "tcp"
                    sensor_port = os.environ.get("PC2_SENSOR_PORT", "19521").strip() or "19521"
                    cmd = (
                        "set +u; "
                        "[ -f /opt/ros/humble/setup.bash ] && source /opt/ros/humble/setup.bash; "
                        f"[ -f {setup_ws} ] && source {setup_ws}; "
                        f"exec ros2 launch g1_tour_bridge fast_lio_g1.launch.py "
                        f"source_mode:={shlex.quote(src_mode)} "
                        f"pc2_host:={shlex.quote(pc2_host)} "
                        f"pc2_sensor_port:={shlex.quote(sensor_port)}"
                    )
                    log_file_name = "fast_lio_g1.log"
                    ok_msg = f"已拉起 G1 FAST-LIO2 (Livox MID-360 · {src_mode})"
                else:
                    reloc_arg = "true" if enable_prior_reloc else "false"
                    terrain_arg = "true" if self._terrain_analysis_available() else "false"
                    launch_args = [
                        f"enable_prior_reloc:={reloc_arg}",
                        f"enable_terrain_analysis:={terrain_arg}",
                    ]
                    if clean_map_path:
                        launch_args.append(f"prior_map_path:={shlex.quote(clean_map_path)}")
                    launch_arg_str = " ".join(launch_args)
                    cmd = (
                        "set +u; "
                        "[ -f /agibot/etc/basic_env ] && source /agibot/etc/basic_env; "
                        "[ -f /opt/ros/humble/setup.bash ] && source /opt/ros/humble/setup.bash; "
                        f"[ -f {setup_ws} ] && source {setup_ws}; "
                        f"exec ros2 launch tour_guide_bringup fast_lio_x2.launch.py {launch_arg_str}"
                    )
                    log_file_name = "fast_lio_x2.log"
                    ok_msg = (
                        "已拉起自研 FAST-LIO2 + 轻量 prior_reloc 重定位节点"
                        if enable_prior_reloc
                        else "已拉起自研 FAST-LIO2 (RoboSense E1R 标定版 + X2 IMU 预处理)"
                    )
                proc = self._spawn_bg("fast_lio", cmd, log_file_name)
                for _ in range(15):
                    if proc.poll() is not None:
                        break
                    time.sleep(0.10)
                if proc.poll() is not None:
                    self._procs.pop("fast_lio", None)
                    lf = self._log_files.pop("fast_lio", None)
                    if lf is not None:
                        try:
                            lf.close()
                        except Exception:
                            pass
                    err_tail = _tail_file_text(self.project_root / "logs" / log_file_name)
                    self._active = "none"
                    self._last_error = err_tail or f"fast_lio exited immediately (rc={proc.returncode})"
                    return {
                        "success": False,
                        "engine": "fast_lio",
                        "mode": target_fl_mode,
                        "launched": False,
                        "message": f"自研 FAST-LIO2 启动失败：{self._last_error}",
                    }
                self._active = "fast_lio"
                self._fast_lio_mode = target_fl_mode
                self._prior_map_path = clean_map_path
                self._simulated = False
                return {
                    "success": True,
                    "engine": "fast_lio",
                    "mode": target_fl_mode,
                    "launched": True,
                    "message": ok_msg,
                }
            self._active = "fast_lio"
            self._fast_lio_mode = target_fl_mode
            if prior_map_path:
                self._prior_map_path = str(prior_map_path)
            self._simulated = False
            return {
                "success": True,
                "engine": "fast_lio",
                "mode": target_fl_mode,
                "launched": False,
                "message": "自研 FAST-LIO2 已在线运行",
            }

    def ensure_localization_running(self, prior_map_path: str = "", *, ros_attached: bool = False,
                                    engine: str = "fast_lio") -> Dict[str, Any]:
        if engine == "official" and not prior_map_path:
            return {**self.ensure_started(engine, ros_attached=ros_attached), "mode": "official"}
        if engine != "fast_lio":
            return {"success": False, "message": "定位引擎与先验地图不匹配"}
        clean_map = str(prior_map_path or "").strip()
        use_prior = bool(clean_map)
        mode_lbl = "prior_reloc" if use_prior else "localization"
        res = self.ensure_started(
            "fast_lio",
            ros_attached=ros_attached,
            enable_prior_reloc=use_prior,
            prior_map_path=clean_map,
            mode_label=mode_lbl,
        )
        return {**res, "mode": mode_lbl}

    def stop_localization(self, *, ros_attached: bool = False) -> Dict[str, Any]:
        """Never signal a process not spawned by this instance."""
        with self._lock:
            self._invalidate_probe_cache_locked()
            self._stop_proc_keys(("fast_lio", "official_slam", "official_map_manager"))
            self._active = "none"
            self._prior_map_path = ""
            self._fast_lio_mode = "idle"
            self._last_error = ""
            if ros_attached and (self._pgrep_running(OFFICIAL_SLAM_PGREP) or self._pgrep_running("fastlio_mapping|[p]rior_reloc_node")):
                return {"success": False, "message": "仍检测到引擎进程，未接管外部实例"}
        return {"success": True, "active": self._active, "message": "已停止定位进程"}

    def stop_mapping_engine(self, *, keep_official_warm: bool = True, keep_fast_lio_warm: bool = True) -> None:
        with self._lock:
            self._invalidate_probe_cache_locked()
            if self._active == "fast_lio":
                if not keep_fast_lio_warm:
                    self._stop_proc_keys(("fast_lio",))
                    self._active = "none"
            elif self._active == "official" and not keep_official_warm:
                self._stop_proc_keys(("official_slam", "official_map_manager"))
                self._active = "none"
            elif self._active == "lightweight":
                self._active = "none"

    def shutdown_all(self) -> None:
        with self._lock:
            self._invalidate_probe_cache_locked()
            self._stop_proc_keys(("fast_lio", "official_slam", "official_map_manager"))
            self._active = "none"

    def status(self, *, official_srv_online: bool = False, ros_attached: bool = False) -> Dict[str, Any]:
        now = time.monotonic()
        with self._lock:
            if ros_attached and (now - self._probe_cache_ts) >= self._PROBE_CACHE_TTL_S:
                self._cached_off_up = self._pgrep_running(OFFICIAL_SLAM_PGREP)
                self._cached_mm_up = self._pgrep_running(OFFICIAL_MM_PGREP)
                self._cached_fl_up = self._pgrep_running("fastlio_mapping")
                self._probe_cache_ts = now

            off_proc_up = self._is_managed_proc_alive("official_slam") or (ros_attached and self._cached_off_up)
            mm_proc_up = self._is_managed_proc_alive("official_map_manager") or (ros_attached and self._cached_mm_up)
            fl_proc_up = self._is_managed_proc_alive("fast_lio") or (ros_attached and self._cached_fl_up)
            off_avail = self._official_scripts_exist() or official_srv_online or (not ros_attached)
            fl_avail = self._fast_lio_available() or (not ros_attached)

            active = self._active
            if ros_attached:
                if fl_proc_up and off_proc_up:
                    active = "conflict"
                elif fl_proc_up:
                    active = "fast_lio"
                elif off_proc_up:
                    active = "official"
                elif active not in ("lightweight",):
                    active = "none"

            g1_mode = is_g1_robot()
            if g1_mode:
                engines_meta = [
                    {
                        "id": "fast_lio",
                        "label": "G1 FAST-LIO2（Livox MID-360 · 3D 建图推荐）",
                        "short_label": "G1 FAST-LIO2",
                        "available": bool(fl_avail),
                        "running": bool(fl_proc_up or (not ros_attached and active == "fast_lio")),
                        "description": "面向宇树 G1 Livox MID-360 + IMU 的实时 3D 建图引擎，自动桥接 PC2 :19521 并输出 3D 点云与 2D 栅格",
                    },
                    {
                        "id": "lightweight",
                        "label": "轻量预览 / G1 录包离线回放",
                        "short_label": "轻量 / 回放",
                        "available": True,
                        "running": bool(active == "lightweight"),
                        "description": "零额外进程开销，适合查看实时点云或回放历史 G1 .db3 录包生成 3D/2D 地图",
                    },
                    {
                        "id": "official",
                        "label": "智元原厂 SLAM（G1 不适用）",
                        "short_label": "原厂(X2)",
                        "available": False,
                        "running": False,
                        "description": "仅适用于智元 X2 原厂环境；宇树 G1 请使用 FAST-LIO2 建图与 AS2 定位",
                    },
                ]
            else:
                engines_meta = [
                    {
                        "id": "fast_lio",
                        "label": "FAST-LIO2（openloong E1R 标定版 · 默认推荐）",
                        "short_label": "FAST-LIO2",
                        "available": bool(fl_avail),
                        "running": bool(fl_proc_up or (not ros_attached and active == "fast_lio")),
                        "description": "移植自 openloong_final 的 X2 胸部 E1R 标定版 3D LIO + 地形分位数代价图 + A* 闭环导航，无原点堆叠",
                    },
                    {
                        "id": "official",
                        "label": "官方 SLAM（智元原厂）",
                        "short_label": "官方 SLAM",
                        "available": bool(off_avail),
                        "running": bool(off_proc_up or (not ros_attached and active == "official")),
                        "description": "拉起原厂 /agibot/software/nav/bin/slam + map_manager（需官方地图库/重定位环境）",
                    },
                    {
                        "id": "lightweight",
                        "label": "轻量预览（IMU+2D 匹配 / 录包回放）",
                        "short_label": "轻量预览",
                        "available": True,
                        "running": bool(active == "lightweight"),
                        "description": "零额外进程开销，适合轻量实时预览或 .db3 数据包离线回放",
                    },
                ]

            return {
                "selected": self._selected,
                "active": active,
                "external": bool((fl_proc_up and not self._is_managed_proc_alive('fast_lio')) or
                                 (off_proc_up and not self._is_managed_proc_alive('official_slam'))),
                "running": bool(off_proc_up or fl_proc_up or active in ("official", "fast_lio", "lightweight")),
                "official_slam_running": bool(off_proc_up),
                "official_map_manager_running": bool(mm_proc_up or official_srv_online),
                "fast_lio_running": bool(fl_proc_up),
                "localization_mode": self._fast_lio_mode,
                "prior_map_path": self._prior_map_path,
                "simulated": bool(self._simulated or not ros_attached),
                "last_error": self._last_error,
                "engines": engines_meta,
            }
