#!/usr/bin/env python3
"""Persistent PC2 ROS 2 Foxy -> 5090 TCP Sensor Streamer for G1 AS2 Localization.

Subscribes to:
  - /utlidar/imu_livox_mid360 (sensor_msgs/Imu)
  - /dog_odom                 (nav_msgs/Odometry)
  - /utlidar/cloud_livox_mid360 (sensor_msgs/PointCloud2)

Streams synchronized binary AS2 frames directly over TCP :19521 to 5090 g1_as2_localizer.
Automatically accepts reconnections from 5090 without restarting PC2.
"""
from __future__ import annotations

import math
import os
import queue
import socket
import struct
import sys
import threading
import time
from typing import List, Optional, Tuple

import numpy as np

PACK_STRUCT = struct.Struct("<dddii")
META_STRUCT = struct.Struct("<ddddddd")


def _stamp_ns(msg) -> int:
    return int(msg.header.stamp.sec) * 1_000_000_000 + int(msg.header.stamp.nanosec)


class SensorStreamer:
    def __init__(self, host: str = "0.0.0.0", port: int = 19521) -> None:
        self.host = host
        self.port = port
        self._lock = threading.Lock()
        self._client: Optional[socket.socket] = None
        self._client_stride: int = 3
        self._forced_stride: int = int(os.environ.get("G1_LIDAR_STRIDE", "0") or "0")
        self._imu: List[Tuple[int, float, float, float, float, float, float]] = []
        self._odom: Optional[Tuple[int, float, float, float]] = None
        self._first_ns: Optional[int] = None
        self._prev_ns: int = 0
        self._seq: int = 0
        self._stop = threading.Event()
        self._send_q: "queue.Queue[Tuple[socket.socket, bytes]]" = queue.Queue(maxsize=30)

        self._srv = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        self._srv.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        self._srv.bind((self.host, self.port))
        self._srv.listen(2)
        self._srv.settimeout(1.0)
        self._accept_thread = threading.Thread(target=self._accept_loop, daemon=True)
        self._accept_thread.start()
        self._sender_thread = threading.Thread(target=self._sender_loop, daemon=True)
        self._sender_thread.start()
        print(f"[g1_pc2_sensor_stream] Listening on TCP {self.host}:{self.port}", flush=True)

    def _sender_loop(self) -> None:
        while not self._stop.is_set():
            try:
                conn, payload = self._send_q.get(timeout=0.5)
            except queue.Empty:
                continue
            with self._lock:
                if self._client is not conn:
                    continue
            try:
                conn.sendall(payload)
            except Exception as exc:
                print(f"[g1_pc2_sensor_stream] client disconnected ({exc})", flush=True)
                with self._lock:
                    if self._client is conn:
                        try:
                            conn.close()
                        except Exception:
                            pass
                        self._client = None

    def _accept_loop(self) -> None:
        while not self._stop.is_set():
            try:
                conn, addr = self._srv.accept()
                conn.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
                conn.setsockopt(socket.SOL_SOCKET, socket.SO_KEEPALIVE, 1)
                conn.settimeout(5.0)
                peer_ip = str(addr[0]) if addr else ""
                is_local = peer_ip in ("127.0.0.1", "::1")
                stride = self._forced_stride if self._forced_stride >= 1 else (1 if is_local else 3)
                print(f"[g1_pc2_sensor_stream] client connected from {addr} (stride={stride})", flush=True)
                with self._lock:
                    if self._client is not None:
                        try:
                            self._client.close()
                        except Exception:
                            pass
                    self._client = conn
                    self._client_stride = stride
                    self._first_ns = None
                    self._prev_ns = 0
                    self._seq = 0
                    self._imu.clear()
                while not self._send_q.empty():
                    try:
                        self._send_q.get_nowait()
                    except queue.Empty:
                        break
            except socket.timeout:
                continue
            except Exception as exc:
                if not self._stop.is_set():
                    print(f"[g1_pc2_sensor_stream] accept warn: {exc}", flush=True)

    def on_imu(self, msg) -> None:
        w = msg.angular_velocity
        a = msg.linear_acceleration
        with self._lock:
            self._imu.append((_stamp_ns(msg), w.x, w.y, w.z, a.x, a.y, a.z))
            if len(self._imu) > 1600:
                self._imu = self._imu[-800:]

    def on_odom(self, msg) -> None:
        p = msg.pose.pose.position
        q = msg.pose.pose.orientation
        yaw = math.atan2(2.0 * (q.w * q.z + q.x * q.y), 1.0 - 2.0 * (q.y * q.y + q.z * q.z))
        with self._lock:
            self._odom = (_stamp_ns(msg), float(p.x), float(p.y), float(yaw))

    def on_cloud(self, msg) -> None:
        with self._lock:
            conn = self._client
            if conn is None:
                self._imu.clear()
                return
            if len(self._imu) < 3:
                return
            st = _stamp_ns(msg)
            if st <= self._prev_ns or msg.height != 1 or msg.is_bigendian:
                return
            self._prev_ns = st
            fields = {f.name: f for f in msg.fields}
            names = ["x", "y", "z", "time"]
            if not all(k in fields and fields[k].datatype == 7 for k in names):
                return
            if not (1000 <= msg.width <= 36000 and len(msg.data) == msg.width * msg.point_step):
                return
            table = np.frombuffer(
                msg.data,
                dtype=np.dtype(
                    {
                        "names": names,
                        "formats": ["<f4"] * 4,
                        "offsets": [fields[k].offset for k in names],
                        "itemsize": msg.point_step,
                    }
                ),
            )
            span = float(table["time"][-1]) * 1e-9
            if not (0.04 < span < 0.18):
                return
            if self._first_ns is None:
                self._first_ns = st
            offset = (st - self._first_ns) * 1e-9
            stride = max(1, int(self._client_stride))
            pkt = table[self._seq % stride :: stride] if stride > 1 else table
            pts = np.stack([pkt[k] for k in names], axis=1)
            if not np.isfinite(pts).all():
                return
            pts[:, 3] = pts[:, 3] * 1e-9 - 0.5 * span
            r2 = np.sum(pts[:, :3] ** 2, axis=1)
            pts = pts[(r2 > 0.35 ** 2) & (r2 < 19.0 ** 2)]
            if len(pts) < 100:
                return
            samples = self._imu
            self._imu = []
            angular = np.array([((a[0] - self._first_ns) * 1e-9, *a[1:4]) for a in samples], dtype="<f8")
            gravity = np.mean([a[4:] for a in samples], axis=0)
            ot, ox, oy, oyaw = self._odom if self._odom is not None else (st, 0.0, 0.0, 0.0)
            self._seq += 1
            head = PACK_STRUCT.pack(offset + span, offset + span * 0.5, offset + span, len(samples), len(pts))
            meta = META_STRUCT.pack((ot - self._first_ns) * 1e-9, ox, oy, oyaw, *gravity)
            payload = head + angular.tobytes() + pts.astype("<f4").tobytes() + meta

        if self._send_q.full():
            try:
                self._send_q.get_nowait()
            except queue.Empty:
                pass
        try:
            self._send_q.put_nowait((conn, payload))
        except queue.Full:
            pass

    def close(self) -> None:
        self._stop.set()
        with self._lock:
            if self._client is not None:
                try:
                    self._client.close()
                except Exception:
                    pass
                self._client = None
        try:
            self._srv.close()
        except Exception:
            pass


def main() -> None:
    import rclpy
    from nav_msgs.msg import Odometry
    from rclpy.node import Node
    from rclpy.qos import qos_profile_sensor_data
    from sensor_msgs.msg import Imu, PointCloud2

    port = int(sys.argv[1]) if len(sys.argv) >= 2 else 19521
    depth_pub = None
    if os.environ.get("G1_D435_DEPTH_ENABLE", "1").strip().lower() not in ("0", "false", "no", "off"):
        try:
            script_dir = os.path.dirname(os.path.abspath(__file__))
            if script_dir not in sys.path:
                sys.path.insert(0, script_dir)
            from g1_d435i_depth import D435iDepthUdpPublisher  # type: ignore

            depth_pub = D435iDepthUdpPublisher(
                device=os.environ.get("G1_DEPTH_VIDEO_DEV", "/dev/video0"),
                target_host="127.0.0.1",
                target_port=int(os.environ.get("G1_D435_UDP_PORT", "19523")),
                target_hz=float(os.environ.get("G1_D435_DEPTH_HZ", "10.0")),
            )
            depth_pub.start()
        except Exception as exc:
            print(f"[g1_pc2_sensor_stream] D435i depth publisher disabled ({exc})", flush=True)
    rclpy.init(args=None)
    node = Node("g1_pc2_sensor_stream")
    streamer = SensorStreamer(port=port)
    node.create_subscription(Imu, "/utlidar/imu_livox_mid360", streamer.on_imu, qos_profile_sensor_data)
    node.create_subscription(Odometry, "/dog_odom", streamer.on_odom, qos_profile_sensor_data)
    node.create_subscription(Odometry, "/state_estimator/odom_pelvis", streamer.on_odom, qos_profile_sensor_data)
    node.create_subscription(PointCloud2, "/utlidar/cloud_livox_mid360", streamer.on_cloud, qos_profile_sensor_data)
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        if depth_pub is not None:
            depth_pub.stop()
        streamer.close()
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    main()
