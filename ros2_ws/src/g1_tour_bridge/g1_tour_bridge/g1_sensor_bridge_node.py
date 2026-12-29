"""Unitree G1 MID-360 Sensor Bridge for Online FAST-LIO2 Mapping.

Supports two clean modes:
  - source_mode='tcp'       : Connects to PC2 `g1_pc2_sensor_stream.py` (:19521) binary TCP stream
                              and publishes standard ROS 2 `/utlidar/cloud_livox_mid360` (PointCloud2
                              compatible with FAST-LIO2 lidar_type=2) + `/g1/imu_livox_mps2` (Imu).
  - source_mode='imu_relay' : Relays `/utlidar/imu_livox_mid360` -> `/g1/imu_livox_mps2`, automatically
                              converting Unitree g-unit linear acceleration to m/s^2 when ||a|| < 3.0.

Also provides `normalize_imu_accel_mps2()` and `make_velodyne_cloud2()` pure helpers for offline tests.
"""

from __future__ import annotations

import math
import os
import socket
import struct
import threading
import time
from typing import Any, List, Optional, Tuple

import numpy as np
import rclpy
from builtin_interfaces.msg import Time as RosTime
from rclpy.node import Node
from rclpy.qos import HistoryPolicy, QoSProfile, ReliabilityPolicy
from sensor_msgs.msg import Imu, PointCloud2, PointField

PACK_STRUCT = struct.Struct("<dddii")
META_STRUCT = struct.Struct("<ddddddd")
GRAVITY_MPS2 = 9.80665

_VELODYNE_DTYPE = np.dtype(
    [
        ("x", "<f4"),
        ("y", "<f4"),
        ("z", "<f4"),
        ("intensity", "<f4"),
        ("time", "<f4"),
        ("ring", "<u2"),
        ("_pad", "<u2"),
    ]
)

_VELODYNE_FIELDS = [
    PointField(name="x", offset=0, datatype=PointField.FLOAT32, count=1),
    PointField(name="y", offset=4, datatype=PointField.FLOAT32, count=1),
    PointField(name="z", offset=8, datatype=PointField.FLOAT32, count=1),
    PointField(name="intensity", offset=12, datatype=PointField.FLOAT32, count=1),
    PointField(name="time", offset=16, datatype=PointField.FLOAT32, count=1),
    PointField(name="ring", offset=20, datatype=PointField.UINT16, count=1),
]


def normalize_imu_accel_mps2(ax: float, ay: float, az: float) -> Tuple[float, float, float]:
    """Scale g-unit acceleration to m/s^2 if norm looks like ~1g (< 3.0)."""
    norm = math.sqrt(ax * ax + ay * ay + az * az)
    if 0.25 < norm < 3.0:
        return (ax * GRAVITY_MPS2, ay * GRAVITY_MPS2, az * GRAVITY_MPS2)
    return (ax, ay, az)


def _ros_time_from_sec(sec_f: float) -> RosTime:
    sec_f = max(0.0, float(sec_f))
    sec = int(sec_f)
    nsec = int(round((sec_f - sec) * 1e9))
    if nsec >= 1_000_000_000:
        sec += 1
        nsec -= 1_000_000_000
    msg = RosTime()
    msg.sec = sec
    msg.nanosec = nsec
    return msg


def make_velodyne_cloud2(stamp: RosTime, frame_id: str, pts_xyzt: np.ndarray) -> PointCloud2:
    """Pack (N, 4) [x, y, z, dt_sec] into a PointCloud2 compatible with FAST-LIO2 lidar_type=2."""
    n = int(len(pts_xyzt))
    buf = np.zeros(n, dtype=_VELODYNE_DTYPE)
    if n > 0:
        buf["x"] = pts_xyzt[:, 0]
        buf["y"] = pts_xyzt[:, 1]
        buf["z"] = pts_xyzt[:, 2]
        buf["intensity"] = 100.0
        t_rel = pts_xyzt[:, 3] - float(pts_xyzt[0, 3])
        buf["time"] = np.clip(t_rel * 1e9, 0.0, 2.5e8).astype(np.float32)
        buf["ring"] = (np.arange(n, dtype=np.uint16) % 4)
    msg = PointCloud2()
    msg.header.stamp = stamp
    msg.header.frame_id = frame_id
    msg.height = 1
    msg.width = n
    msg.fields = _VELODYNE_FIELDS
    msg.is_bigendian = False
    msg.point_step = _VELODYNE_DTYPE.itemsize
    msg.row_step = _VELODYNE_DTYPE.itemsize * n
    msg.is_dense = True
    msg.data = buf.tobytes() if n > 0 else b""
    return msg


def _recv_exact(sock: socket.socket, n: int) -> bytes:
    buf = bytearray(n)
    view = memoryview(buf)
    got = 0
    while got < n:
        chunk = sock.recv(n - got)
        if not chunk:
            raise ConnectionError("pc2_sensor_eof")
        view[got : got + len(chunk)] = chunk
        got += len(chunk)
    return bytes(buf)


class G1SensorBridgeNode(Node):
    """Bridges G1 MID-360 point cloud & IMU into standard ROS 2 topics for FAST-LIO2."""

    def __init__(self) -> None:
        super().__init__("g1_sensor_bridge")

        self.declare_parameter("source_mode", os.environ.get("G1_MAPPING_SOURCE_MODE", "tcp"))
        self.declare_parameter("pc2_host", os.environ.get("PC2_HOST", "192.168.1.50"))
        self.declare_parameter("pc2_sensor_port", int(os.environ.get("PC2_SENSOR_PORT", "19521") or "19521"))
        self.declare_parameter("frame_id", "livox_frame")
        self.declare_parameter("cloud_topic", "/utlidar/cloud_livox_mid360")
        self.declare_parameter("raw_imu_topic", "/utlidar/imu_livox_mid360")
        self.declare_parameter("imu_topic", "/g1/imu_livox_mps2")

        self.source_mode = str(self.get_parameter("source_mode").value or "tcp").strip().lower()
        self.pc2_host = str(self.get_parameter("pc2_host").value or "192.168.1.50").strip()
        self.pc2_sensor_port = int(self.get_parameter("pc2_sensor_port").value)
        self.frame_id = str(self.get_parameter("frame_id").value or "livox_frame")
        self.cloud_topic = str(self.get_parameter("cloud_topic").value or "/utlidar/cloud_livox_mid360")
        self.raw_imu_topic = str(self.get_parameter("raw_imu_topic").value or "/utlidar/imu_livox_mid360")
        self.imu_topic = str(self.get_parameter("imu_topic").value or "/g1/imu_livox_mps2")

        sensor_qos = QoSProfile(
            depth=20,
            history=HistoryPolicy.KEEP_LAST,
            reliability=ReliabilityPolicy.BEST_EFFORT,
        )
        self._imu_pub = self.create_publisher(Imu, self.imu_topic, 200)
        self._cloud_pub = self.create_publisher(PointCloud2, self.cloud_topic, 20)
        self._stop_ev = threading.Event()
        self._worker: Optional[threading.Thread] = None

        if self.source_mode == "tcp":
            self._worker = threading.Thread(target=self._tcp_loop, name="g1_sensor_tcp", daemon=True)
            self._worker.start()
            self.get_logger().info(
                f"g1_sensor_bridge started (mode=tcp -> {self.pc2_host}:{self.pc2_sensor_port}, "
                f"pub={self.cloud_topic}, {self.imu_topic})"
            )
        else:
            self.create_subscription(Imu, self.raw_imu_topic, self._on_raw_imu, sensor_qos)
            self.get_logger().info(
                f"g1_sensor_bridge started (mode=imu_relay: {self.raw_imu_topic} -> {self.imu_topic})"
            )

    def _on_raw_imu(self, msg: Imu) -> None:
        out = Imu()
        out.header = msg.header
        out.orientation = msg.orientation
        out.angular_velocity = msg.angular_velocity
        ax, ay, az = normalize_imu_accel_mps2(
            float(msg.linear_acceleration.x),
            float(msg.linear_acceleration.y),
            float(msg.linear_acceleration.z),
        )
        out.linear_acceleration.x = ax
        out.linear_acceleration.y = ay
        out.linear_acceleration.z = az
        self._imu_pub.publish(out)

    def _tcp_loop(self) -> None:
        while not self._stop_ev.is_set() and rclpy.ok():
            sock: Optional[socket.socket] = None
            try:
                sock = socket.create_connection((self.pc2_host, self.pc2_sensor_port), timeout=5.0)
                sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
                sock.settimeout(6.0)
                self.get_logger().info(f"Connected to PC2 sensor TCP {self.pc2_host}:{self.pc2_sensor_port}")
                base_wall_s: Optional[float] = None
                while not self._stop_ev.is_set() and rclpy.ok():
                    head = _recv_exact(sock, PACK_STRUCT.size)
                    _recv_t, stamp_t, _end_t, m_imu, n_pts = PACK_STRUCT.unpack(head)
                    if not (0 <= m_imu <= 2000 and 10 <= n_pts <= 40000):
                        raise ValueError(f"invalid_packet_dims m={m_imu} n={n_pts}")
                    body = _recv_exact(sock, m_imu * 32 + n_pts * 16)
                    meta_raw = _recv_exact(sock, META_STRUCT.size)
                    imu = np.frombuffer(body, "<f8", count=m_imu * 4).reshape(-1, 4)
                    pts = np.frombuffer(body, "<f4", offset=m_imu * 32).reshape(-1, 4)
                    meta = META_STRUCT.unpack(meta_raw)
                    ax, ay, az = normalize_imu_accel_mps2(float(meta[4]), float(meta[5]), float(meta[6]))

                    if base_wall_s is None:
                        base_wall_s = time.time() - float(stamp_t)

                    # Publish IMU samples in chronological order before the scan
                    for row in imu:
                        t_imu = base_wall_s + float(row[0])
                        im = Imu()
                        im.header.stamp = _ros_time_from_sec(t_imu)
                        im.header.frame_id = self.frame_id
                        im.angular_velocity.x = float(row[1])
                        im.angular_velocity.y = float(row[2])
                        im.angular_velocity.z = float(row[3])
                        im.linear_acceleration.x = ax
                        im.linear_acceleration.y = ay
                        im.linear_acceleration.z = az
                        self._imu_pub.publish(im)

                    # Scan header timestamp = start of scan (stamp_t is scan midpoint in g1_pc2_sensor_stream)
                    scan_start_s = base_wall_s + float(stamp_t) + float(pts[0, 3])
                    cloud_msg = make_velodyne_cloud2(_ros_time_from_sec(scan_start_s), self.frame_id, pts)
                    self._cloud_pub.publish(cloud_msg)
            except Exception as exc:
                if not self._stop_ev.is_set():
                    self.get_logger().warn(f"PC2 sensor TCP reconnect in 1.5s ({exc})")
            finally:
                if sock is not None:
                    try:
                        sock.close()
                    except Exception:
                        pass
            self._stop_ev.wait(1.5)

    def destroy_node(self) -> bool:
        self._stop_ev.set()
        return super().destroy_node()


def main(args: Optional[List[str]] = None) -> None:
    rclpy.init(args=args)
    node = G1SensorBridgeNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    main()
