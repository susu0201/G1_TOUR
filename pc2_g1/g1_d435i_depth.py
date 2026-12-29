#!/usr/bin/env python3
"""Pure-Python V4L2 Z16 RealSense D435i Depth -> 3D Point Cloud UDP Publisher for Unitree G1 PC2.

Why pure V4L2 (fcntl + mmap + numpy):
  - PC2 host Python 3.8 does not ship pyrealsense2, and OpenCV VideoCapture cannot open 16-bit Z16.
  - RealSense D435i exposes its depth stream independently on /dev/video0 (UVC interface 0, Z16 1mm),
    while RGB stays completely untouched on /dev/video5 (UVC interface 3, YUYV).
  - Runs on PC2 host alongside g1_pc2_sensor_stream.py and streams compact int16-mm 3D points in ROS
    d435_link frame over localhost UDP (127.0.0.1:19523, ~10Hz, <14 KB/pkt) into g1_as2_localizer,
    filling the Unitree G1 MID-360 [-45 deg, +45 deg] physical front blind cone with zero Docker changes.
"""
from __future__ import annotations

import fcntl
import mmap
import os
import select
import socket
import struct
import threading
import time
from typing import List, Optional, Tuple

import numpy as np

# Verified 64-bit Linux (x86_64 & aarch64) <linux/videodev2.h> constants
V4L2_BUF_TYPE_VIDEO_CAPTURE = 1
V4L2_MEMORY_MMAP = 1
V4L2_FIELD_ANY = 0
V4L2_PIX_FMT_Z16 = 0x2036315A  # 'Z16 '

VIDIOC_QUERYCAP = 0x80685600
VIDIOC_G_FMT = 0xC0D05604
VIDIOC_S_FMT = 0xC0D05605
VIDIOC_REQBUFS = 0xC0145608
VIDIOC_QUERYBUF = 0xC0585609
VIDIOC_QBUF = 0xC058560F
VIDIOC_DQBUF = 0xC0585611
VIDIOC_STREAMON = 0x40045612
VIDIOC_STREAMOFF = 0x40045613
VIDIOC_S_PARM = 0xC0CC5616

# UDP packet format: magic(4s) + stamp_s(d) + n_pts(I) + int16[n_pts, 3] (millimeters in ROS d435_link)
DEPTH_UDP_MAGIC = b"G1D4"
DEPTH_UDP_HDR = struct.Struct("<4sdI")
MAX_UDP_POINTS = 2800


def nominal_d435_intrinsics(width: int, height: int) -> Tuple[float, float, float, float]:
    """Return nominal OV9282 pinhole intrinsics (fx, fy, cx, cy) for standard D435i depth modes."""
    env_fx = float(os.environ.get("G1_D435_FX", "0") or "0")
    env_fy = float(os.environ.get("G1_D435_FY", "0") or "0")
    cx = (width - 1) * 0.5
    cy = (height - 1) * 0.5
    if env_fx > 10.0 and env_fy > 10.0:
        return env_fx, env_fy, cx, cy
    aspect = float(width) / max(1.0, float(height))
    if aspect > 1.55:
        # 16:9 modes (424x240, 848x480, 640x360, 1280x720): ~89.5 deg HFOV, ~58.5 deg VFOV
        f = 426.0 * (float(width) / 848.0)
    else:
        # 4:3 modes (640x480, 320x240): cropped from 1280x800, ~79.5 deg HFOV, ~63.8 deg VFOV
        f = 385.0 * (float(width) / 640.0)
    return f, f, cx, cy


def depth_z16_to_d435_points(
    depth_mm: np.ndarray,
    *,
    fx: Optional[float] = None,
    fy: Optional[float] = None,
    cx: Optional[float] = None,
    cy: Optional[float] = None,
    min_depth_m: float = 0.28,
    max_depth_m: float = 4.20,
    stride_x: int = 4,
    stride_y: int = 4,
    max_points: int = MAX_UDP_POINTS,
) -> np.ndarray:
    """Convert a 2D uint16 Z16 depth image (mm) to denoised 3D points (m) in ROS d435_link frame.

    ROS d435_link convention (matching Unitree G1 g1_29dof.urdf):
      +x = optical forward (+Z_opt)
      +y = optical left    (-X_opt)
      +z = optical up      (-Y_opt)

    Uses a fast 2x2 neighborhood consistency check (max range spread <= 0.12m) on raw Z16 pixels
    to suppress stereo flying pixels at object edges without blurring real obstacles.
    """
    if depth_mm is None or depth_mm.ndim != 2 or depth_mm.size == 0:
        return np.empty((0, 3), dtype=np.float32)
    h, w = depth_mm.shape
    if fx is None or fy is None or cx is None or cy is None:
        nfx, nfy, ncx, ncy = nominal_d435_intrinsics(w, h)
        fx = nfx if fx is None else float(fx)
        fy = nfy if fy is None else float(fy)
        cx = ncx if cx is None else float(cx)
        cy = ncy if cy is None else float(cy)

    sx = max(2, int(stride_x))
    sy = max(2, int(stride_y))
    # Ensure 2x2 patch stays in-bounds
    ys = np.arange(0, h - 1, sy, dtype=np.int32)
    xs = np.arange(0, w - 1, sx, dtype=np.int32)
    if len(ys) == 0 or len(xs) == 0:
        return np.empty((0, 3), dtype=np.float32)

    p00 = depth_mm[np.ix_(ys, xs)].astype(np.int32)
    p01 = depth_mm[np.ix_(ys, xs + 1)].astype(np.int32)
    p10 = depth_mm[np.ix_(ys + 1, xs)].astype(np.int32)
    p11 = depth_mm[np.ix_(ys + 1, xs + 1)].astype(np.int32)

    min_mm = int(round(min_depth_m * 1000.0))
    max_mm = int(round(max_depth_m * 1000.0))
    d_min = np.minimum(np.minimum(p00, p01), np.minimum(p10, p11))
    d_max = np.maximum(np.maximum(p00, p01), np.maximum(p10, p11))
    # All 4 pixels valid & mutually consistent within 120mm (kills edge flying pixels & specular spikes)
    valid = (d_min >= min_mm) & (d_max <= max_mm) & ((d_max - d_min) <= 120)
    if not np.any(valid):
        return np.empty((0, 3), dtype=np.float32)

    z_m = ((p00 + p01 + p10 + p11) * 0.00025).astype(np.float32)  # mean of 4 pixels in meters
    uu, vv = np.meshgrid(xs.astype(np.float32) + 0.5, ys.astype(np.float32) + 0.5)

    z = z_m[valid]
    u = uu[valid]
    v = vv[valid]
    pts = np.empty((len(z), 3), dtype=np.float32)
    pts[:, 0] = z
    pts[:, 1] = -(u - float(cx)) * (z / float(fx))
    pts[:, 2] = -(v - float(cy)) * (z / float(fy))

    if len(pts) > max_points:
        step = max(1, len(pts) // max_points)
        pts = pts[::step][:max_points]
    return np.ascontiguousarray(pts, dtype=np.float32)


def pack_depth_udp(pts_d435_m: np.ndarray, stamp_s: float) -> bytes:
    """Pack up to MAX_UDP_POINTS float32 meters into compact int16-mm UDP payload."""
    if pts_d435_m is None or len(pts_d435_m) == 0:
        return DEPTH_UDP_HDR.pack(DEPTH_UDP_MAGIC, float(stamp_s), 0)
    pts = np.asarray(pts_d435_m[:, :3], dtype=np.float32)
    if len(pts) > MAX_UDP_POINTS:
        step = max(1, len(pts) // MAX_UDP_POINTS)
        pts = pts[::step][:MAX_UDP_POINTS]
    pts_mm = np.clip(np.rint(pts * 1000.0), -32000, 32000).astype("<i2")
    return DEPTH_UDP_HDR.pack(DEPTH_UDP_MAGIC, float(stamp_s), len(pts_mm)) + pts_mm.tobytes()


def unpack_depth_udp(packet: bytes) -> Optional[Tuple[float, np.ndarray]]:
    """Unpack UDP payload back into (stamp_s, float32[N, 3] meters in d435_link)."""
    if not packet or len(packet) < DEPTH_UDP_HDR.size:
        return None
    magic, stamp_s, n_pts = DEPTH_UDP_HDR.unpack_from(packet, 0)
    if magic != DEPTH_UDP_MAGIC or n_pts > 10000:
        return None
    expected = DEPTH_UDP_HDR.size + int(n_pts) * 6
    if len(packet) < expected:
        return None
    if n_pts == 0:
        return float(stamp_s), np.empty((0, 3), dtype=np.float32)
    pts_mm = np.frombuffer(packet, dtype="<i2", count=int(n_pts) * 3, offset=DEPTH_UDP_HDR.size).reshape(-1, 3)
    return float(stamp_s), (pts_mm.astype(np.float32) * 0.001)


class V4L2DepthCapture:
    """Zero-dependency Linux V4L2 MMAP reader for 16-bit Z16 RealSense depth streams."""

    def __init__(
        self,
        device: str = "/dev/video0",
        preferred_modes: Tuple[Tuple[int, int, int], ...] = (
            (424, 240, 15),
            (640, 480, 15),
            (848, 480, 15),
        ),
    ) -> None:
        self.device = device
        self.preferred_modes = preferred_modes
        self.fd: Optional[int] = None
        self.width: int = 0
        self.height: int = 0
        self.bytesperline: int = 0
        self._mmaps: List[Tuple[mmap.mmap, int]] = []
        self._streaming: bool = False

    def open(self) -> Tuple[int, int]:
        self.close()
        fd = os.open(self.device, os.O_RDWR | os.O_NONBLOCK)
        self.fd = fd
        try:
            # Verify device is video capture (and log card name)
            cap = bytearray(104)
            fcntl.ioctl(fd, VIDIOC_QUERYCAP, cap)

            negotiated = False
            last_os_err: Optional[OSError] = None
            for req_w, req_h, req_fps in self.preferred_modes:
                fmt = bytearray(208)
                struct.pack_into("<I", fmt, 0, V4L2_BUF_TYPE_VIDEO_CAPTURE)
                struct.pack_into("<IIII", fmt, 8, req_w, req_h, V4L2_PIX_FMT_Z16, V4L2_FIELD_ANY)
                try:
                    fcntl.ioctl(fd, VIDIOC_S_FMT, fmt)
                except OSError as exc:
                    last_os_err = exc
                    continue
                act_w, act_h, act_pf, _field, act_bpl = struct.unpack_from("<IIIII", fmt, 8)
                if act_pf == V4L2_PIX_FMT_Z16 and act_w >= 160 and act_h >= 120:
                    self.width = int(act_w)
                    self.height = int(act_h)
                    self.bytesperline = int(act_bpl) if act_bpl >= act_w * 2 else int(act_w * 2)
                    # Best-effort FPS setting (non-fatal if UVC ignores)
                    try:
                        parm = bytearray(204)
                        struct.pack_into("<I", parm, 0, V4L2_BUF_TYPE_VIDEO_CAPTURE)
                        struct.pack_into("<II", parm, 12, 1, int(req_fps))
                        fcntl.ioctl(fd, VIDIOC_S_PARM, parm)
                    except OSError:
                        pass
                    negotiated = True
                    break

            if not negotiated:
                if last_os_err is not None:
                    raise RuntimeError(f"{self.device} VIDIOC_S_FMT failed: {last_os_err}")
                raise RuntimeError(f"{self.device} does not support V4L2 Z16 depth format")

            # Request 3 MMAP buffers
            req = bytearray(20)
            struct.pack_into("<III", req, 0, 3, V4L2_BUF_TYPE_VIDEO_CAPTURE, V4L2_MEMORY_MMAP)
            fcntl.ioctl(fd, VIDIOC_REQBUFS, req)
            buf_count = struct.unpack_from("<I", req, 0)[0]
            if buf_count < 1:
                raise RuntimeError(f"{self.device} returned 0 MMAP buffers")

            for idx in range(buf_count):
                buf = bytearray(88)
                struct.pack_into("<II", buf, 0, idx, V4L2_BUF_TYPE_VIDEO_CAPTURE)
                struct.pack_into("<I", buf, 60, V4L2_MEMORY_MMAP)
                fcntl.ioctl(fd, VIDIOC_QUERYBUF, buf)
                offset = struct.unpack_from("<I", buf, 64)[0]
                length = struct.unpack_from("<I", buf, 72)[0]
                mm = mmap.mmap(fd, length, mmap.MAP_SHARED, mmap.PROT_READ | mmap.PROT_WRITE, offset=offset)
                self._mmaps.append((mm, length))
                fcntl.ioctl(fd, VIDIOC_QBUF, buf)

            btype = struct.pack("<I", V4L2_BUF_TYPE_VIDEO_CAPTURE)
            fcntl.ioctl(fd, VIDIOC_STREAMON, btype)
            self._streaming = True
            return self.width, self.height
        except Exception:
            self.close()
            raise

    def read_frame(self, timeout_s: float = 1.0) -> Optional[np.ndarray]:
        if self.fd is None or not self._streaming:
            return None
        rlist, _, _ = select.select([self.fd], [], [], timeout_s)
        if not rlist:
            return None
        buf = bytearray(88)
        struct.pack_into("<I", buf, 4, V4L2_BUF_TYPE_VIDEO_CAPTURE)
        struct.pack_into("<I", buf, 60, V4L2_MEMORY_MMAP)
        fcntl.ioctl(self.fd, VIDIOC_DQBUF, buf)
        idx = struct.unpack_from("<I", buf, 0)[0]
        bytesused = struct.unpack_from("<I", buf, 8)[0]
        try:
            mm, length = self._mmaps[idx]
            need = self.height * self.bytesperline
            if bytesused < need:
                return None
            raw = mm[:need]
            if self.bytesperline == self.width * 2:
                frame = np.frombuffer(raw, dtype="<u2", count=self.width * self.height).reshape(self.height, self.width).copy()
            else:
                rows = np.frombuffer(raw, dtype=np.uint8).reshape(self.height, self.bytesperline)
                frame = np.ascontiguousarray(rows[:, : self.width * 2]).view("<u2").reshape(self.height, self.width).copy()
            return frame
        finally:
            # Always re-queue the buffer
            qbuf = bytearray(88)
            struct.pack_into("<II", qbuf, 0, idx, V4L2_BUF_TYPE_VIDEO_CAPTURE)
            struct.pack_into("<I", qbuf, 60, V4L2_MEMORY_MMAP)
            fcntl.ioctl(self.fd, VIDIOC_QBUF, qbuf)

    def close(self) -> None:
        if self.fd is not None and self._streaming:
            try:
                fcntl.ioctl(self.fd, VIDIOC_STREAMOFF, struct.pack("<I", V4L2_BUF_TYPE_VIDEO_CAPTURE))
            except OSError:
                pass
        self._streaming = False
        for mm, _length in self._mmaps:
            try:
                mm.close()
            except Exception:
                pass
        self._mmaps.clear()
        if self.fd is not None:
            try:
                os.close(self.fd)
            except OSError:
                pass
            self.fd = None


class D435iDepthUdpPublisher:
    """Background daemon that streams D435i Z16 obstacle clouds to local g1_as2_localizer over UDP."""

    def __init__(
        self,
        *,
        device: str = "/dev/video0",
        target_host: str = "127.0.0.1",
        target_port: int = 19523,
        target_hz: float = 10.0,
    ) -> None:
        self.device = device
        self.target_host = target_host
        self.target_port = int(target_port)
        self.period_s = 1.0 / max(1.0, float(target_hz))
        self._stop = threading.Event()
        self._thread: Optional[threading.Thread] = None

    def start(self) -> None:
        if self._thread is not None and self._thread.is_alive():
            return
        self._stop.clear()
        self._thread = threading.Thread(target=self._loop, name="d435i-depth-udp", daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self._stop.set()

    def _loop(self) -> None:
        sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        cap = V4L2DepthCapture(device=self.device)
        last_warn = ""
        try:
            while not self._stop.is_set():
                try:
                    w, h = cap.open()
                    fx, fy, cx, cy = nominal_d435_intrinsics(w, h)
                    sx = max(4, w // 106)
                    sy = max(4, h // 60)
                    print(
                        f"[g1_d435i_depth] Streaming {self.device} Z16 {w}x{h} (fx={fx:.1f}, stride={sx}x{sy}) "
                        f"-> udp://{self.target_host}:{self.target_port}",
                        flush=True,
                    )
                    last_warn = ""
                    while not self._stop.is_set():
                        t0 = time.monotonic()
                        frame = cap.read_frame(timeout_s=1.0)
                        if frame is None:
                            continue
                        pts = depth_z16_to_d435_points(
                            frame, fx=fx, fy=fy, cx=cx, cy=cy, stride_x=sx, stride_y=sy
                        )
                        pkt = pack_depth_udp(pts, time.time())
                        sock.sendto(pkt, (self.target_host, self.target_port))
                        sleep_s = self.period_s - (time.monotonic() - t0)
                        if sleep_s > 0.002:
                            self._stop.wait(sleep_s)
                except Exception as exc:
                    cap.close()
                    msg = str(exc)
                    if msg != last_warn:
                        print(f"[g1_d435i_depth] Depth capture unavailable ({msg}); retrying in 3s", flush=True)
                        last_warn = msg
                    self._stop.wait(3.0)
        finally:
            cap.close()
            try:
                sock.close()
            except Exception:
                pass


if __name__ == "__main__":
    dev = os.environ.get("G1_DEPTH_VIDEO_DEV", "/dev/video0")
    port = int(os.environ.get("G1_D435_UDP_PORT", "19523"))
    pub = D435iDepthUdpPublisher(device=dev, target_port=port)
    pub.start()
    try:
        while True:
            time.sleep(1.0)
    except KeyboardInterrupt:
        pub.stop()
