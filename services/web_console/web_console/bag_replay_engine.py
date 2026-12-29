"""In-process isolated ROS 2 bag (.db3 / .mcap) replay engine for 3D point cloud + 2D grid reconstruction.

Reads recorded SQLite3/MCAP bags directly in Python without launching `ros2 bag play` onto the
live robot DDS domain, preventing `/tf` and live LiDAR topic collisions. Matches scans to 6-DoF
poses by header/bag timestamp so historical trajectories and 3D scans reconstruct deterministically.
"""

from __future__ import annotations

from bisect import bisect_left
from contextlib import closing
import math
from pathlib import Path
import sqlite3
import struct
import threading
import time
from typing import Any, Callable, Dict, List, Optional, Tuple

try:
    import numpy as np  # type: ignore
except ImportError:  # pragma: no cover
    np = None  # type: ignore

from .cloud_store import cloud_xyz, rpy_from_quaternion

try:
    from rclpy.serialization import deserialize_message as _rclpy_deserialize  # type: ignore
    from nav_msgs.msg import Odometry as _RosOdometry  # type: ignore
    from sensor_msgs.msg import PointCloud2 as _RosPointCloud2  # type: ignore
    from tf2_msgs.msg import TFMessage as _RosTFMessage  # type: ignore

    _HAS_RCLPY = True
except Exception:  # pragma: no cover
    _rclpy_deserialize = None
    _RosOdometry = None
    _RosPointCloud2 = None
    _RosTFMessage = None
    _HAS_RCLPY = False


PoseSample = Tuple[int, float, float, float, float, float, float]
FrameCallback = Callable[
    [
        int,
        Optional[Tuple[float, float, float, float, float, float]],
        Tuple[float, float],
        Any,
        str,
        bool,
    ],
    None,
]


def _align4(pos: int) -> int:
    return (pos + 3) & ~3


def _align8(pos: int) -> int:
    # ROS 2 CDR encapsulation header occupies bytes [0..4), so 8-byte CDR alignment is relative to offset 4.
    return 4 + (((pos - 4) + 7) & ~7)


def _cdr_read_string(buf: bytes, pos: int) -> Tuple[str, int]:
    pos = _align4(pos)
    slen = struct.unpack_from("<I", buf, pos)[0]
    pos += 4
    raw = buf[pos : pos + max(0, slen - 1)]
    return raw.decode("utf-8", errors="replace"), pos + slen


def _cdr_parse_odometry(raw: bytes) -> Optional[PoseSample]:
    if _HAS_RCLPY and _RosOdometry is not None and _rclpy_deserialize is not None:
        try:
            msg = _rclpy_deserialize(raw, _RosOdometry)
            st = msg.header.stamp
            ns = int(st.sec) * 1_000_000_000 + int(st.nanosec)
            p = msg.pose.pose.position
            q = msg.pose.pose.orientation
            if abs(q.x * q.x + q.y * q.y + q.z * q.z + q.w * q.w - 1.0) > 0.2:
                return None
            r, pi, yaw = rpy_from_quaternion(q.x, q.y, q.z, q.w)
            vals = (float(p.x), float(p.y), float(p.z), r, pi, yaw)
            if not all(math.isfinite(v) for v in vals):
                return None
            return (ns, *vals)
        except Exception:
            pass
    # Lightweight CDR fallback (LE encapsulation 0x0001)
    try:
        if len(raw) < 96:
            return None
        pos = 4
        sec, nsec = struct.unpack_from("<iI", raw, pos)
        pos += 8
        _fid, pos = _cdr_read_string(raw, pos)
        _child, pos = _cdr_read_string(raw, pos)
        pos = _align8(pos)
        px, py, pz, qx, qy, qz, qw = struct.unpack_from("<7d", raw, pos)
        r, pi, yaw = rpy_from_quaternion(qx, qy, qz, qw)
        ns = int(sec) * 1_000_000_000 + int(nsec)
        vals = (float(px), float(py), float(pz), r, pi, yaw)
        if not all(math.isfinite(v) for v in vals):
            return None
        return (ns, *vals)
    except Exception:
        return None


def _cdr_parse_tf_message(raw: bytes) -> List[Tuple[str, str, PoseSample]]:
    out: List[Tuple[str, str, PoseSample]] = []
    if _HAS_RCLPY and _RosTFMessage is not None and _rclpy_deserialize is not None:
        try:
            msg = _rclpy_deserialize(raw, _RosTFMessage)
            for tr in getattr(msg, "transforms", ()):
                parent = str(tr.header.frame_id or "").strip().lstrip("/")
                child = str(tr.child_frame_id or "").strip().lstrip("/")
                st = tr.header.stamp
                ns = int(st.sec) * 1_000_000_000 + int(st.nanosec)
                t = tr.transform.translation
                q = tr.transform.rotation
                r, pi, yaw = rpy_from_quaternion(q.x, q.y, q.z, q.w)
                vals = (float(t.x), float(t.y), float(t.z), r, pi, yaw)
                if all(math.isfinite(v) for v in vals):
                    out.append((parent, child, (ns, *vals)))
            return out
        except Exception:
            out.clear()
    try:
        if len(raw) < 64:
            return []
        pos = 4
        count = struct.unpack_from("<I", raw, pos)[0]
        pos += 4
        for _ in range(min(count, 32)):
            pos = _align4(pos)
            sec, nsec = struct.unpack_from("<iI", raw, pos)
            pos += 8
            parent, pos = _cdr_read_string(raw, pos)
            child, pos = _cdr_read_string(raw, pos)
            pos = _align8(pos)
            tx, ty, tz, qx, qy, qz, qw = struct.unpack_from("<7d", raw, pos)
            pos += 56
            r, pi, yaw = rpy_from_quaternion(qx, qy, qz, qw)
            ns = int(sec) * 1_000_000_000 + int(nsec)
            vals = (float(tx), float(ty), float(tz), r, pi, yaw)
            if all(math.isfinite(v) for v in vals):
                out.append((parent.lstrip("/"), child.lstrip("/"), (ns, *vals)))
    except Exception:
        pass
    return out


class _ParsedPointCloud:
    """Minimal PointCloud2 shim compatible with cloud_xyz()."""

    __slots__ = ("header", "height", "width", "fields", "is_bigendian", "point_step", "row_step", "data")

    def __init__(
        self,
        frame_id: str,
        stamp_ns: int,
        height: int,
        width: int,
        fields: List[Any],
        is_bigendian: bool,
        point_step: int,
        row_step: int,
        data: bytes,
    ) -> None:
        sec, nsec = divmod(int(stamp_ns), 1_000_000_000)

        class _Stamp:
            __slots__ = ("sec", "nanosec")

            def __init__(self, s: int, ns: int) -> None:
                self.sec = s
                self.nanosec = ns

        class _Hdr:
            __slots__ = ("frame_id", "stamp")

            def __init__(self, fid: str, st: Any) -> None:
                self.frame_id = fid
                self.stamp = st

        self.header = _Hdr(frame_id, _Stamp(sec, nsec))
        self.height = height
        self.width = width
        self.fields = fields
        self.is_bigendian = is_bigendian
        self.point_step = point_step
        self.row_step = row_step
        self.data = data


class _FieldSpec:
    __slots__ = ("name", "offset", "datatype", "count")

    def __init__(self, name: str, offset: int, datatype: int, count: int) -> None:
        self.name = name
        self.offset = offset
        self.datatype = datatype
        self.count = count


def _cdr_parse_pointcloud2(raw: bytes, fallback_ns: int = 0) -> Optional[Tuple[int, str, Any]]:
    if _HAS_RCLPY and _RosPointCloud2 is not None and _rclpy_deserialize is not None:
        try:
            msg = _rclpy_deserialize(raw, _RosPointCloud2)
            st = msg.header.stamp
            ns = int(st.sec) * 1_000_000_000 + int(st.nanosec)
            fid = str(msg.header.frame_id or "").strip().lstrip("/")
            xyz = cloud_xyz(msg)
            return (ns or fallback_ns), fid, xyz
        except Exception:
            pass
    try:
        if len(raw) < 48 or np is None:
            return None
        pos = 4
        sec, nsec = struct.unpack_from("<iI", raw, pos)
        pos += 8
        fid, pos = _cdr_read_string(raw, pos)
        pos = _align4(pos)
        height, width = struct.unpack_from("<II", raw, pos)
        pos += 8
        f_count = struct.unpack_from("<I", raw, pos)[0]
        pos += 4
        fields: List[_FieldSpec] = []
        for _ in range(min(f_count, 32)):
            fname, pos = _cdr_read_string(raw, pos)
            pos = _align4(pos)
            offset, datatype = struct.unpack_from("<IB", raw, pos)
            pos += 5
            pos = _align4(pos)
            cnt = struct.unpack_from("<I", raw, pos)[0]
            pos += 4
            fields.append(_FieldSpec(fname, int(offset), int(datatype), int(cnt)))
        is_big = bool(raw[pos])
        pos = _align4(pos + 1)
        point_step, row_step = struct.unpack_from("<II", raw, pos)
        pos += 8
        data_len = struct.unpack_from("<I", raw, pos)[0]
        pos += 4
        data = raw[pos : pos + data_len]
        ns = int(sec) * 1_000_000_000 + int(nsec)
        shim = _ParsedPointCloud(fid.lstrip("/"), ns, height, width, fields, is_big, point_step, row_step, data)
        return (ns or fallback_ns), fid.lstrip("/"), cloud_xyz(shim)
    except Exception:
        return None


def _wrap_angle_diff(a: float, b: float) -> float:
    return math.atan2(math.sin(a - b), math.cos(a - b))


def _interpolate_pose(
    samples: List[PoseSample],
    stamps: List[int],
    target_ns: int,
    max_gap_ns: int = 500_000_000,
) -> Optional[Tuple[float, float, float, float, float, float]]:
    if not samples:
        return None
    idx = bisect_left(stamps, target_ns)
    if idx <= 0:
        if abs(stamps[0] - target_ns) <= max_gap_ns:
            return samples[0][1:]
        return None
    if idx >= len(samples):
        if abs(target_ns - stamps[-1]) <= max_gap_ns:
            return samples[-1][1:]
        return None
    s0 = samples[idx - 1]
    s1 = samples[idx]
    t0, t1 = s0[0], s1[0]
    if target_ns - t0 > max_gap_ns and t1 - target_ns > max_gap_ns:
        return None
    dt = max(1, t1 - t0)
    alpha = max(0.0, min(1.0, (target_ns - t0) / float(dt)))
    x = s0[1] + alpha * (s1[1] - s0[1])
    y = s0[2] + alpha * (s1[2] - s0[2])
    z = s0[3] + alpha * (s1[3] - s0[3])
    r = s0[4] + alpha * _wrap_angle_diff(s1[4], s0[4])
    p = s0[5] + alpha * _wrap_angle_diff(s1[5], s0[5])
    yaw = s0[6] + alpha * _wrap_angle_diff(s1[6], s0[6])
    return (x, y, z, r, p, yaw)


def _open_sqlite_ro(db_path: Path, timeout: float = 2.0) -> sqlite3.Connection:
    """Open a ROS 2 sqlite3 .db3 bag read-only, falling back to immutable=1 for ro mounts with -wal."""
    resolved = db_path.resolve()
    try:
        conn = sqlite3.connect(f"file:{resolved}?mode=ro", uri=True, timeout=timeout)
        conn.execute("SELECT 1 FROM sqlite_master LIMIT 1").fetchone()
        return conn
    except sqlite3.OperationalError:
        return sqlite3.connect(f"file:{resolved}?mode=ro&immutable=1", uri=True, timeout=timeout)


def has_valid_sqlite_bag(bag_path: Path) -> bool:
    """Return True if bag_path contains at least one readable ROS 2 sqlite3 .db3 with topics/messages."""
    db_files = sorted(bag_path.glob("*.db3"))
    if not db_files:
        return False
    try:
        with closing(_open_sqlite_ro(db_files[0], timeout=0.5)) as conn:
            row = conn.execute(
                "SELECT name FROM sqlite_master WHERE type='table' AND name IN ('topics', 'messages')"
            ).fetchall()
            if len(row) < 2:
                return False
            msg_cnt = conn.execute("SELECT COUNT(*) FROM messages").fetchone()[0]
            return int(msg_cnt or 0) > 0
    except Exception:
        return False


class IsolatedBagReplayEngine:
    """Deterministic in-process ROS 2 SQLite3 bag replayer with timeline seek and 6-DoF sync."""

    _ODOM_PRIORITY = (
        "/Odometry",
        "/odometry",
        "/unitree/slam_mapping/odom",
        "/slam/localized_odom",
        "/slam/localization/odometry",
        "/slam/mapping/odometry",
        "/slam/lidar_loc",
        "/slam/lidar_odom",
        "/dog_odom",
        "/state_estimator/odom_pelvis",
        "/odom",
    )

    def __init__(self, on_frame: Optional[FrameCallback] = None) -> None:
        self._on_frame = on_frame
        self._lock = threading.Lock()
        self._stop_ev = threading.Event()
        self._thread: Optional[threading.Thread] = None
        self._bag_name = ""
        self._bag_path = ""
        self._playing = False
        self._paused = False
        self._rate = 1.0
        self._loop = False
        self._duration_s = 0.0
        self._elapsed_s = 0.0
        self._frame_index = 0
        self._total_frames = 0
        self._seek_index: Optional[int] = None
        self._odom_topic = ""
        self._lidar_topic = ""
        self._is_chest_lidar = True
        self._odom_hits = 0
        self._odom_queries = 0
        self._last_error = ""

        # Indexed bag contents
        self._db_files: List[Path] = []
        self._pose_samples: List[PoseSample] = []
        self._pose_stamps: List[int] = []
        self._rp_ref: Tuple[float, float] = (0.0, 0.0)
        self._lidar_index: List[Tuple[int, int, int]] = []  # (bag_ts_ns, db_idx, rowid)

    def set_callback(self, cb: Optional[FrameCallback]) -> None:
        with self._lock:
            self._on_frame = cb

    def _index_bag(self, bag_path: Path) -> None:
        db_files = sorted(bag_path.glob("*.db3"))
        if not db_files:
            raise FileNotFoundError(f"No .db3 files found in {bag_path}")

        topic_counts: Dict[str, int] = {}
        topic_ids_per_db: List[Dict[str, int]] = []
        for db in db_files:
            with closing(_open_sqlite_ro(db, timeout=2.0)) as conn:
                tmap: Dict[str, int] = {}
                for tid, name in conn.execute("SELECT id, name FROM topics"):
                    cnt = int(conn.execute("SELECT COUNT(*) FROM messages WHERE topic_id=?", (tid,)).fetchone()[0] or 0)
                    tmap[str(name)] = int(tid)
                    topic_counts[str(name)] = topic_counts.get(str(name), 0) + cnt
                topic_ids_per_db.append(tmap)

        # Pick LiDAR + Pose pair cleanly (supports both Unitree G1 MID-360 and AgiBot X2 bags)
        has_registered = topic_counts.get("/cloud_registered", 0) > 0 and topic_counts.get("/Odometry", 0) > 0
        has_unitree_slam = (
            topic_counts.get("/unitree/slam_mapping/points", 0) > 0
            and topic_counts.get("/unitree/slam_mapping/odom", 0) > 0
        )
        if has_registered:
            lidar_topic = "/cloud_registered"
            odom_topic = "/Odometry"
            is_chest = False
        elif has_unitree_slam:
            lidar_topic = "/unitree/slam_mapping/points"
            odom_topic = "/unitree/slam_mapping/odom"
            is_chest = False
        else:
            if topic_counts.get("/aima/hal/sensor/lidar_chest_front/lidar_pointcloud", 0) > 0:
                lidar_topic = "/aima/hal/sensor/lidar_chest_front/lidar_pointcloud"
                is_chest = True
            elif topic_counts.get("/aima/hal/sensor/lidar_chest_front/lidar_pointcloud_down_sampling", 0) > 0:
                lidar_topic = "/aima/hal/sensor/lidar_chest_front/lidar_pointcloud_down_sampling"
                is_chest = True
            elif topic_counts.get("/utlidar/cloud_livox_mid360", 0) > 0:
                lidar_topic = "/utlidar/cloud_livox_mid360"
                is_chest = False
            elif topic_counts.get("/unitree/slam_mapping/points", 0) > 0:
                lidar_topic = "/unitree/slam_mapping/points"
                is_chest = False
            elif topic_counts.get("/cloud_registered", 0) > 0:
                lidar_topic = "/cloud_registered"
                is_chest = False
            elif topic_counts.get("/g1/obstacles_cloud", 0) > 0:
                lidar_topic = "/g1/obstacles_cloud"
                is_chest = False
            else:
                raise ValueError("数据包中未包含可回放的激光雷达点云话题")

            odom_topic = ""
            for cand in self._ODOM_PRIORITY:
                if topic_counts.get(cand, 0) > 0:
                    odom_topic = cand
                    break
            if not odom_topic and topic_counts.get("/tf", 0) > 0:
                odom_topic = "/tf"

        pose_samples: List[PoseSample] = []
        lidar_index: List[Tuple[int, int, int]] = []
        for db_idx, db in enumerate(db_files):
            tmap = topic_ids_per_db[db_idx]
            with closing(_open_sqlite_ro(db, timeout=4.0)) as conn:
                if odom_topic and odom_topic in tmap:
                    otid = tmap[odom_topic]
                    if odom_topic == "/tf":
                        for ts_ns, raw in conn.execute(
                            "SELECT timestamp, data FROM messages WHERE topic_id=? ORDER BY timestamp",
                            (otid,),
                        ):
                            for parent, child, ps in _cdr_parse_tf_message(bytes(raw)):
                                if (parent, child) in (("odom", "base_link"), ("camera_init", "body"), ("map", "base_link")):
                                    pose_samples.append((ps[0] or int(ts_ns), *ps[1:]))
                                    break
                    else:
                        for ts_ns, raw in conn.execute(
                            "SELECT timestamp, data FROM messages WHERE topic_id=? ORDER BY timestamp",
                            (otid,),
                        ):
                            ps = _cdr_parse_odometry(bytes(raw))
                            if ps is not None:
                                pose_samples.append((ps[0] or int(ts_ns), *ps[1:]))

                if lidar_topic in tmap:
                    ltid = tmap[lidar_topic]
                    for rowid, ts_ns in conn.execute(
                        "SELECT id, timestamp FROM messages WHERE topic_id=? ORDER BY timestamp",
                        (ltid,),
                    ):
                        lidar_index.append((int(ts_ns), db_idx, int(rowid)))

        pose_samples.sort(key=lambda s: s[0])
        pose_stamps = [s[0] for s in pose_samples]
        lidar_index.sort(key=lambda item: item[0])

        # Compute median initial stationary roll/pitch tilt across early samples (if available)
        rp_ref = (0.0, 0.0)
        if pose_samples:
            early_limit = pose_samples[0][0] + 2_000_000_000
            early = [s for s in pose_samples[:40] if s[0] <= early_limit] or pose_samples[:5]
            rolls = sorted(s[4] for s in early)
            pitches = sorted(s[5] for s in early)
            mid = len(early) // 2
            rp_ref = (rolls[mid], pitches[mid])

        duration_s = 0.0
        if len(lidar_index) >= 2:
            duration_s = max(0.0, (lidar_index[-1][0] - lidar_index[0][0]) / 1e9)
        elif len(pose_samples) >= 2:
            duration_s = max(0.0, (pose_samples[-1][0] - pose_samples[0][0]) / 1e9)

        self._db_files = db_files
        self._pose_samples = pose_samples
        self._pose_stamps = pose_stamps
        self._rp_ref = rp_ref
        self._lidar_index = lidar_index
        self._odom_topic = odom_topic
        self._lidar_topic = lidar_topic
        self._is_chest_lidar = is_chest
        self._duration_s = round(duration_s, 1)
        self._total_frames = len(lidar_index)

    def start(self, bag_name: str, bag_path: Path, *, rate: float = 1.0, loop: bool = False) -> Dict[str, Any]:
        self.stop()
        try:
            self._index_bag(bag_path)
        except Exception as exc:
            with self._lock:
                self._last_error = str(exc)
            return {**self.status(), "success": False, "message": f"解析数据包失败：{exc}"}

        eff_rate = max(0.25, min(8.0, float(rate or 1.0)))
        self._stop_ev.clear()
        with self._lock:
            self._bag_name = bag_name
            self._bag_path = str(bag_path)
            self._rate = eff_rate
            self._loop = bool(loop)
            self._paused = False
            self._playing = True
            self._frame_index = 0
            self._elapsed_s = 0.0
            self._seek_index = None
            self._odom_hits = 0
            self._odom_queries = 0
            self._last_error = ""
            t = threading.Thread(target=self._run_loop, name="isolated_bag_replay", daemon=True)
            self._thread = t
        t.start()
        return {
            **self.status(),
            "success": True,
            "message": f"已启动隔离式回放 {bag_name}（{eff_rate:g}x · 话题 {self._odom_topic or 'lightweight'} + {self._lidar_topic}）",
        }

    def _run_loop(self) -> None:
        conns: List[sqlite3.Connection] = []
        try:
            conns = [_open_sqlite_ro(db, timeout=4.0) for db in self._db_files]
            idx = 0
            total = len(self._lidar_index)
            if total == 0:
                return
            t0_ns = self._lidar_index[0][0]
            prev_ts_ns = self._lidar_index[0][0]

            while not self._stop_ev.is_set():
                with self._lock:
                    if not self._playing:
                        return
                    seek_target = self._seek_index
                    self._seek_index = None
                    paused = self._paused
                    rate = self._rate
                    loop_flag = self._loop
                    cb = self._on_frame
                if seek_target is not None:
                    idx = max(0, min(total - 1, seek_target))
                    prev_ts_ns = self._lidar_index[idx][0]
                if paused:
                    time.sleep(0.05)
                    continue
                if idx >= total:
                    if loop_flag:
                        idx = 0
                        prev_ts_ns = self._lidar_index[0][0]
                    else:
                        break

                ts_ns, db_idx, rowid = self._lidar_index[idx]
                row = conns[db_idx].execute("SELECT data FROM messages WHERE id=?", (rowid,)).fetchone()
                if row is not None:
                    parsed = _cdr_parse_pointcloud2(bytes(row[0]), fallback_ns=ts_ns)
                    if parsed is not None:
                        hdr_ns, fid, xyz = parsed
                        match_ns = hdr_ns or ts_ns
                        pose6 = (
                            _interpolate_pose(self._pose_samples, self._pose_stamps, match_ns)
                            if self._pose_samples
                            else None
                        )
                        with self._lock:
                            self._odom_queries += 1
                            if pose6 is not None:
                                self._odom_hits += 1
                        if cb is not None and xyz is not None and len(xyz) > 0:
                            cb(match_ns, pose6, self._rp_ref, xyz, fid, self._is_chest_lidar)

                with self._lock:
                    self._frame_index = idx + 1
                    self._elapsed_s = round(max(0.0, (ts_ns - t0_ns) / 1e9), 1)

                idx += 1
                if idx < total:
                    next_ns = self._lidar_index[idx][0]
                    dt_s = max(0.0, (next_ns - prev_ts_ns) / 1e9) / max(0.25, rate)
                    prev_ts_ns = next_ns
                    # Cap inter-frame wait so gaps in recordings stay responsive while respecting rate
                    wait_s = min(0.5, dt_s)
                    if wait_s > 0.002:
                        self._stop_ev.wait(timeout=wait_s)
        except Exception as exc:
            with self._lock:
                self._last_error = f"隔离回放异常：{exc}"
        finally:
            for c in conns:
                try:
                    c.close()
                except Exception:
                    pass
            with self._lock:
                self._playing = False
                self._paused = False

    def toggle_pause(self) -> Dict[str, Any]:
        with self._lock:
            if not self._playing:
                return {**self._status_locked(), "success": False, "message": "当前没有正在回放的数据包"}
            self._paused = not self._paused
            msg = f"已暂停回放 {self._bag_name}" if self._paused else f"已恢复回放 {self._bag_name}"
            return {**self._status_locked(), "success": True, "message": msg}

    def seek(self, position_s: float, rate: Optional[float] = None) -> Dict[str, Any]:
        with self._lock:
            if rate is not None:
                self._rate = max(0.25, min(8.0, float(rate)))
            if not self._playing or not self._lidar_index:
                return {**self._status_locked(), "success": False, "message": "当前未在回放数据包"}
            t0 = self._lidar_index[0][0]
            target_ns = t0 + int(max(0.0, float(position_s)) * 1_000_000_000)
            stamps = [item[0] for item in self._lidar_index]
            pos_idx = max(0, min(len(self._lidar_index) - 1, bisect_left(stamps, target_ns)))
            self._seek_index = pos_idx
            self._frame_index = pos_idx
            self._elapsed_s = round(max(0.0, (self._lidar_index[pos_idx][0] - t0) / 1e9), 1)
            return {**self._status_locked(), "success": True, "message": f"已跳转至 {self._elapsed_s:.1f}s"}

    def stop(self) -> Dict[str, Any]:
        self._stop_ev.set()
        with self._lock:
            was_playing = self._playing
            prev_name = self._bag_name
            t = self._thread
            self._playing = False
            self._paused = False
            self._thread = None
        if t is not None and t.is_alive() and t is not threading.current_thread():
            t.join(timeout=1.5)
        with self._lock:
            return {
                **self._status_locked(),
                "success": True,
                "message": f"已停止回放 {prev_name}" if was_playing else "当前未在回放数据包",
            }

    def is_playing(self) -> bool:
        with self._lock:
            return bool(self._playing)

    def _status_locked(self) -> Dict[str, Any]:
        dur = float(self._duration_s)
        el = float(self._elapsed_s) if self._playing else 0.0
        pct = round(min(100.0, (el / dur) * 100.0), 1) if (self._playing and dur > 0) else 0.0
        hit_rate = round(self._odom_hits / float(self._odom_queries), 4) if self._odom_queries > 0 else 1.0
        return {
            "playing": bool(self._playing),
            "paused": bool(self._playing and self._paused),
            "bag_name": self._bag_name if self._playing else "",
            "bag_path": self._bag_path if self._playing else "",
            "rate": self._rate,
            "loop": self._loop,
            "elapsed_s": el,
            "duration_s": dur,
            "progress_pct": pct,
            "progress": round(pct / 100.0, 4),
            "frame_index": self._frame_index if self._playing else 0,
            "total_frames": self._total_frames,
            "odom_topic": self._odom_topic,
            "lidar_topic": self._lidar_topic,
            "odom_hit_rate": hit_rate,
            "isolated": True,
            "simulated": False,
            "last_error": self._last_error,
        }

    def status(self) -> Dict[str, Any]:
        with self._lock:
            return self._status_locked()
