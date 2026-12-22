"""Hardware-aligned RGB-D depth back-projection with head yaw compensation for AgiBot X2 Ultra."""

from __future__ import annotations

import base64
from collections import deque
from dataclasses import dataclass
import json
import math
import os
import threading
import time
from typing import Any, Callable, Deque, Dict, List, Optional, Sequence, Tuple
import urllib.request

from agibot_x2_hal.lidar_safety import HEAD_CAMERA_DEFAULT_PITCH_RAD, filter_robot_body_points

try:
    import cv2  # type: ignore
except ImportError:  # pragma: no cover
    cv2 = None  # type: ignore

try:
    import numpy as np  # type: ignore
except ImportError:  # pragma: no cover
    np = None  # type: ignore


def wrap_angle_rad(rad: float) -> float:
    """Wrap angle in radians into (-pi, pi]."""
    return math.atan2(math.sin(float(rad)), math.cos(float(rad)))


@dataclass
class CameraIntrinsics:
    width: int = 1280
    height: int = 720
    fx: float = 692.6849
    fy: float = 692.5092
    cx: float = 635.7537
    cy: float = 361.6660

    def rotate(self, rotate_deg: int) -> "CameraIntrinsics":
        """Return intrinsics transformed for clockwise image rotation (0, 90, 180, 270)."""
        deg = int(rotate_deg) % 360
        if deg == 0:
            return CameraIntrinsics(self.width, self.height, self.fx, self.fy, self.cx, self.cy)
        if deg == 90:
            return CameraIntrinsics(self.height, self.width, self.fy, self.fx, float(self.height - 1) - self.cy, self.cx)
        if deg == 180:
            return CameraIntrinsics(
                self.width,
                self.height,
                self.fx,
                self.fy,
                float(self.width - 1) - self.cx,
                float(self.height - 1) - self.cy,
            )
        if deg == 270:
            return CameraIntrinsics(self.height, self.width, self.fy, self.fx, self.cy, float(self.width - 1) - self.cx)
        raise ValueError(f"Unsupported rotate_deg={rotate_deg}; expected 0, 90, 180, or 270")

    def scaled(self, width: int, height: int) -> "CameraIntrinsics":
        sx, sy = width / self.width, height / self.height
        return CameraIntrinsics(width, height, self.fx * sx, self.fy * sy, self.cx * sx, self.cy * sy)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "width": self.width,
            "height": self.height,
            "fx": self.fx,
            "fy": self.fy,
            "cx": self.cx,
            "cy": self.cy,
        }


def extract_head_yaw_from_joint_msg(
    msg: Any,
    joint_name: str = "",
    sign: float = 1.0,
) -> Optional[float]:
    """Extract head yaw (rad) from AimDK JointStateArray, ROS JointState, or telemetry dict."""
    if msg is None:
        return None
    target = joint_name.strip().lower()
    sgn = float(sign) if sign else 1.0

    # Dict format (for tests / telemetry payloads)
    if isinstance(msg, dict):
        if msg.get("head_yaw_rad") is not None:
            return wrap_angle_rad(float(msg["head_yaw_rad"]) * sgn)
        joints = msg.get("joints")
        if isinstance(joints, list):
            for j in joints:
                if isinstance(j, dict):
                    name = str(j.get("name", "")).lower()
                    if (target and name == target) or (not target and ("yaw" in name or "pan" in name)):
                        return wrap_angle_rad(float(j.get("position", 0.0)) * sgn)
        return None

    # AimDK aimdk_msgs/msg/JointStateArray: msg.joints -> [{name, position, ...}]
    joints_seq = getattr(msg, "joints", None)
    if joints_seq is not None:
        fallback_first: Optional[float] = None
        for idx, j in enumerate(joints_seq):
            name = str(getattr(j, "name", "") or "").lower()
            pos = float(getattr(j, "position", 0.0))
            if target and name == target:
                return wrap_angle_rad(pos * sgn)
            if not target and ("yaw" in name or "pan" in name):
                return wrap_angle_rad(pos * sgn)
            if idx == 0 and not name:
                fallback_first = pos
        if target == "" and fallback_first is not None and len(list(joints_seq)) == 1:
            return wrap_angle_rad(fallback_first * sgn)

    # Standard sensor_msgs/msg/JointState: msg.name[], msg.position[]
    names = getattr(msg, "name", None)
    positions = getattr(msg, "position", None)
    if names is not None and positions is not None:
        for name_raw, pos_raw in zip(names, positions):
            name = str(name_raw or "").lower()
            if (target and name == target) or (not target and ("yaw" in name or "pan" in name)):
                return wrap_angle_rad(float(pos_raw) * sgn)
    return None


def extract_yaw_from_tf_quat(
    qx: float,
    qy: float,
    qz: float,
    qw: float,
    forward_axis: str = "z",
) -> float:
    """Compute horizontal yaw (rad) of camera forward axis in base_link frame from TF quaternion.

    Invarant to camera pitch and 180-deg mounting roll by projecting the physical camera
    forward ray (+Z in optical frame or +X in link frame) onto the base_link XY plane.
    """
    n = math.sqrt(qx * qx + qy * qy + qz * qz + qw * qw)
    if n <= 1e-9:
        return 0.0
    x, y, z, w = qx / n, qy / n, qz / n, qw / n
    # Columns of rotation matrix R_base_from_child
    if forward_axis.lower() == "x":
        fx = 1.0 - 2.0 * (y * y + z * z)
        fy = 2.0 * (x * y + z * w)
    else:
        # Optical +Z axis column (3rd column of R)
        fx = 2.0 * (x * z + y * w)
        fy = 2.0 * (y * z - x * w)
    if math.hypot(fx, fy) < 1e-6:
        return 0.0
    return math.atan2(fy, fx)


def rotate_image_array(arr: Any, rotate_deg: int) -> Any:
    """Rotate 2D/3D numpy image clockwise by 0/90/180/270 degrees."""
    deg = int(rotate_deg) % 360
    if deg == 0 or arr is None:
        return arr
    if np is None:  # pragma: no cover
        raise RuntimeError("numpy is required to rotate depth arrays")
    if cv2 is not None:
        if deg == 90:
            return cv2.rotate(arr, cv2.ROTATE_90_CLOCKWISE)
        if deg == 180:
            return cv2.rotate(arr, cv2.ROTATE_180)
        if deg == 270:
            return cv2.rotate(arr, cv2.ROTATE_90_COUNTERCLOCKWISE)
    else:
        if deg == 90:
            return np.rot90(arr, k=3).copy()
        if deg == 180:
            return np.rot90(arr, k=2).copy()
        if deg == 270:
            return np.rot90(arr, k=1).copy()
    raise ValueError(f"Unsupported rotate_deg={rotate_deg}; expected 0, 90, 180, or 270")


def rotate_jpeg_bytes(raw_jpeg: bytes, rotate_deg: int, quality: int = 85) -> bytes:
    """Rotate encoded JPEG clockwise by 0/90/180/270 degrees."""
    deg = int(rotate_deg) % 360
    if deg == 0 or not raw_jpeg:
        return raw_jpeg
    if cv2 is not None and np is not None:
        arr = np.frombuffer(raw_jpeg, dtype=np.uint8)
        img = cv2.imdecode(arr, cv2.IMREAD_COLOR)
        if img is not None:
            rot = rotate_image_array(img, deg)
            ok, enc = cv2.imencode(".jpg", rot, [int(cv2.IMWRITE_JPEG_QUALITY), int(quality)])
            if ok:
                return enc.tobytes()
    from PIL import Image  # type: ignore
    import io

    with Image.open(io.BytesIO(raw_jpeg)) as im:
        pil_rot = im.rotate(-deg, expand=True)
        out = io.BytesIO()
        pil_rot.convert("RGB").save(out, format="JPEG", quality=int(quality))
        return out.getvalue()


def _rescale_box_and_poly(
    bbox_xyxy: Sequence[float],
    polygon_uv: Optional[Sequence[Sequence[float]]],
    det_w: int,
    det_h: int,
    depth_w: int,
    depth_h: int,
) -> Tuple[Tuple[float, float, float, float], List[Tuple[float, float]]]:
    sx = float(depth_w) / float(det_w) if det_w > 0 and det_w != depth_w else 1.0
    sy = float(depth_h) / float(det_h) if det_h > 0 and det_h != depth_h else 1.0
    x1, y1, x2, y2 = [float(v) for v in bbox_xyxy[:4]]
    box = (
        max(0.0, min(float(depth_w), x1 * sx)),
        max(0.0, min(float(depth_h), y1 * sy)),
        max(0.0, min(float(depth_w), x2 * sx)),
        max(0.0, min(float(depth_h), y2 * sy)),
    )
    pts: List[Tuple[float, float]] = []
    if polygon_uv:
        for p in polygon_uv:
            if len(p) >= 2:
                pts.append((float(p[0]) * sx, float(p[1]) * sy))
    return box, pts


def _median_sorted(vals: List[int]) -> float:
    vals.sort()
    n = len(vals)
    mid = n // 2
    if n % 2 == 1:
        return float(vals[mid])
    return 0.5 * float(vals[mid - 1] + vals[mid])


def extract_robust_depth_m(
    depth_u16: Any,
    bbox_xyxy: Sequence[float],
    polygon_uv: Optional[Sequence[Sequence[float]]] = None,
    det_image_size: Optional[Tuple[int, int]] = None,
    min_depth_mm: int = 300,
    max_depth_mm: int = 6000,
    min_valid_pixels: int = 5,
) -> Tuple[Optional[float], Tuple[float, float], int]:
    """Compute robust median depth (m) and target pixel (u, v) from aligned 16UC1 depth."""
    if np is not None and isinstance(depth_u16, np.ndarray):
        h, w = int(depth_u16.shape[0]), int(depth_u16.shape[1])
    else:
        # Pure-Python sequence fallback for minimal test hosts without numpy
        h = len(depth_u16)
        w = len(depth_u16[0]) if h > 0 else 0
    if h <= 0 or w <= 0:
        return None, (0.0, 0.0), 0

    det_w, det_h = det_image_size if det_image_size else (w, h)
    (x1, y1, x2, y2), poly_pts = _rescale_box_and_poly(bbox_xyxy, polygon_uv, det_w, det_h, w, h)
    u_fallback = 0.5 * (x1 + x2)
    v_fallback = 0.5 * (y1 + y2)

    if np is not None and isinstance(depth_u16, np.ndarray):
        # Strategy A: eroded segmentation polygon mask
        if len(poly_pts) >= 3 and cv2 is not None:
            mask = np.zeros((h, w), dtype=np.uint8)
            pts_i32 = np.rint(np.asarray(poly_pts, dtype=np.float64)).astype(np.int32).reshape(-1, 1, 2)
            cv2.fillPoly(mask, [pts_i32], 1)
            kernel = np.ones((5, 5), dtype=np.uint8)
            eroded = cv2.erode(mask, kernel, iterations=1)
            use_mask = eroded if int(np.count_nonzero(eroded)) >= min_valid_pixels else mask
            vs, us = np.nonzero(use_mask)
            if len(us) > 0:
                d_vals = depth_u16[vs, us]
                valid = (d_vals >= min_depth_mm) & (d_vals <= max_depth_mm)
                n_valid = int(np.count_nonzero(valid))
                if n_valid >= min_valid_pixels:
                    z_m = float(np.median(d_vals[valid])) / 1000.0
                    u_c = float(np.mean(us[valid]))
                    v_c = float(np.mean(vs[valid]))
                    return round(z_m, 4), (round(u_c, 2), round(v_c, 2)), n_valid

        # Strategy B: center 50% sub-rectangle of bounding box, falling back to full box
        bw = max(1.0, x2 - x1)
        bh = max(1.0, y2 - y1)
        cx1 = max(0, min(w - 1, int(round(x1 + 0.25 * bw))))
        cx2 = max(cx1 + 1, min(w, int(round(x2 - 0.25 * bw))))
        cy1 = max(0, min(h - 1, int(round(y1 + 0.25 * bh))))
        cy2 = max(cy1 + 1, min(h, int(round(y2 - 0.25 * bh))))
        sub = depth_u16[cy1:cy2, cx1:cx2]
        valid_sub = sub[(sub >= min_depth_mm) & (sub <= max_depth_mm)]
        if int(valid_sub.size) >= min_valid_pixels:
            return (
                round(float(np.median(valid_sub)) / 1000.0, 4),
                (round(u_fallback, 2), round(v_fallback, 2)),
                int(valid_sub.size),
            )

        bx1, bx2 = max(0, min(w - 1, int(round(x1)))), max(1, min(w, int(round(x2))))
        by1, by2 = max(0, min(h - 1, int(round(y1)))), max(1, min(h, int(round(y2))))
        full = depth_u16[by1:by2, bx1:bx2]
        valid_full = full[(full >= min_depth_mm) & (full <= max_depth_mm)]
        n_full = int(valid_full.size)
        if n_full > 0:
            return round(float(np.median(valid_full)) / 1000.0, 4), (round(u_fallback, 2), round(v_fallback, 2)), n_full
        return None, (round(u_fallback, 2), round(v_fallback, 2)), 0

    # Pure-Python fallback (center 50% then full box)
    bw = max(1.0, x2 - x1)
    bh = max(1.0, y2 - y1)
    for pad in (0.25, 0.0):
        rx1 = max(0, min(w - 1, int(round(x1 + pad * bw))))
        rx2 = max(rx1 + 1, min(w, int(round(x2 - pad * bw))))
        ry1 = max(0, min(h - 1, int(round(y1 + pad * bh))))
        ry2 = max(ry1 + 1, min(h, int(round(y2 - pad * bh))))
        vals: List[int] = []
        for row_idx in range(ry1, ry2):
            row = depth_u16[row_idx]
            for col_idx in range(rx1, rx2):
                dv = int(row[col_idx])
                if min_depth_mm <= dv <= max_depth_mm:
                    vals.append(dv)
        if len(vals) >= min_valid_pixels or (pad == 0.0 and len(vals) > 0):
            return round(_median_sorted(vals) / 1000.0, 4), (round(u_fallback, 2), round(v_fallback, 2)), len(vals)
    return None, (round(u_fallback, 2), round(v_fallback, 2)), 0


def format_bearing_direction_cn(bearing_deg: float) -> str:
    """Format body-frame bearing angle (deg, +left / -right) into concise spoken Chinese."""
    deg = float(bearing_deg)
    abs_deg = abs(deg)
    if abs_deg <= 8.0:
        return "正前方"
    if deg > 0.0:
        if deg <= 45.0:
            return f"左前方约 {round(abs_deg)} 度"
        return f"左侧约 {round(abs_deg)} 度"
    if deg >= -45.0:
        return f"右前方约 {round(abs_deg)} 度"
    return f"右侧约 {round(abs_deg)} 度"


def backproject_pixel_to_body(
    u: float,
    v: float,
    depth_m: float,
    intrinsics: CameraIntrinsics,
    head_yaw_rad: float = 0.0,
    head_offset_xy: Tuple[float, float] = (0.0, 0.0),
    pitch_rad: float = 0.0,
) -> Dict[str, Any]:
    """Back-project pixel (u, v) + depth Z_m into head-yaw-compensated robot base_link pose.

    Camera frame: +X right, +Y down, +Z forward.
    Robot body frame (base_link): +X forward, +Y left, +Z up; bearing +left / -right.
    """
    z_cam = float(depth_m)
    x_cam = (float(u) - float(intrinsics.cx)) * z_cam / float(intrinsics.fx)
    y_cam = (float(v) - float(intrinsics.cy)) * z_cam / float(intrinsics.fy)

    forward = math.cos(pitch_rad) * z_cam - math.sin(pitch_rad) * y_cam
    bearing_cam_rad = -math.atan2(x_cam, forward)

    # Body-frame horizontal vector before applying the head yaw.
    hyaw = float(head_yaw_rad)
    c, s = math.cos(hyaw), math.sin(hyaw)
    ox, oy = float(head_offset_xy[0]), float(head_offset_xy[1])
    x_base = ox + c * forward - s * (-x_cam)
    y_base = oy + s * forward + c * (-x_cam)

    bearing_rad = wrap_angle_rad(math.atan2(y_base, x_base))
    bearing_deg = math.degrees(bearing_rad)
    distance_m = math.hypot(x_base, y_base)

    return {
        "distance_m": round(distance_m, 3),
        "depth_m": round(z_cam, 3),
        "x_cam_m": round(x_cam, 3),
        "y_cam_m": round(y_cam, 3),
        "z_cam_m": round(z_cam, 3),
        "x_base_m": round(x_base, 3),
        "y_base_m": round(y_base, 3),
        "bearing_cam_rad": round(bearing_cam_rad, 4),
        "bearing_cam_deg": round(math.degrees(bearing_cam_rad), 1),
        "head_yaw_rad": round(wrap_angle_rad(hyaw), 4),
        "head_yaw_deg": round(math.degrees(wrap_angle_rad(hyaw)), 1),
        "bearing_rad": round(bearing_rad, 4),
        "bearing_deg": round(bearing_deg, 1),
        "direction_cn": format_bearing_direction_cn(bearing_deg),
    }


class RgbdSyncCache:
    """Thread-safe 3-frame local RGB-D + head yaw synchronization cache (never pushed raw over Wi-Fi)."""

    def __init__(
        self,
        maxlen: int = 3,
        sync_tol_s: float = 0.08,
        head_yaw_max_age_s: float = 2.0,
    ) -> None:
        self.maxlen = max(1, int(maxlen))
        self.sync_tol_s = float(sync_tol_s)
        self.head_yaw_max_age_s = float(head_yaw_max_age_s)
        self._lock = threading.Lock()
        self._rgb_buf: "Deque[Tuple[float, bytes]]" = deque(maxlen=self.maxlen)
        self._depth_buf: "Deque[Tuple[float, Any]]" = deque(maxlen=self.maxlen)
        self._intrinsics = CameraIntrinsics()
        self._rgb_rx_mono = self._depth_rx_mono = 0.0
        self._intrinsics_from_camera_info = False
        self._joint_head_yaw: Optional[Tuple[float, float]] = None  # (ts, rad)
        self._tf_head_yaw: Optional[Tuple[float, float]] = None  # (ts, rad)

    def push_rgb(self, stamp_s: float, jpeg_bytes: bytes) -> None:
        if not jpeg_bytes:
            return
        with self._lock:
            self._rgb_rx_mono = time.monotonic()
            self._rgb_buf.append((float(stamp_s), bytes(jpeg_bytes)))

    def get_latest_rgb(self) -> Optional[Tuple[float, bytes]]:
        with self._lock:
            if not self._rgb_buf:
                return None
            ts_s, jpeg = self._rgb_buf[-1]
            return float(ts_s), bytes(jpeg)

    def push_depth(self, stamp_s: float, depth_u16: Any) -> None:
        if depth_u16 is None:
            return
        with self._lock:
            self._depth_rx_mono = time.monotonic()
            self._depth_buf.append((float(stamp_s), depth_u16))

    def get_latest_depth(self) -> Optional[Tuple[float, Any]]:
        with self._lock:
            if not self._depth_buf:
                return None
            ts_s, depth = self._depth_buf[-1]
            return float(ts_s), depth

    def set_intrinsics(self, intr: CameraIntrinsics, from_camera_info: bool = True) -> None:
        with self._lock:
            self._intrinsics = intr
            self._intrinsics_from_camera_info = from_camera_info

    def update_joint_head_yaw(self, yaw_rad: float, ts_s: Optional[float] = None) -> None:
        ts = float(ts_s) if ts_s is not None else time.monotonic()
        with self._lock:
            self._joint_head_yaw = (ts, wrap_angle_rad(yaw_rad))

    def update_tf_head_yaw(self, yaw_rad: float, ts_s: Optional[float] = None) -> None:
        ts = float(ts_s) if ts_s is not None else time.monotonic()
        with self._lock:
            self._tf_head_yaw = (ts, wrap_angle_rad(yaw_rad))

    def get_head_yaw(self, now_s: Optional[float] = None) -> Tuple[float, str]:
        now = float(now_s) if now_s is not None else time.monotonic()
        with self._lock:
            if self._joint_head_yaw is not None and (now - self._joint_head_yaw[0]) <= self.head_yaw_max_age_s:
                return self._joint_head_yaw[1], "joint_state"
            if self._tf_head_yaw is not None and (now - self._tf_head_yaw[0]) <= self.head_yaw_max_age_s:
                return self._tf_head_yaw[1], "tf"
        return 0.0, "default_zero"

    def get_synced_pair(self, now_s: Optional[float] = None) -> Optional[Dict[str, Any]]:
        now = float(now_s) if now_s is not None else time.monotonic()
        with self._lock:
            rgbs = list(self._rgb_buf)
            depths = list(self._depth_buf)
            if now_s is None and now - min(self._rgb_rx_mono, self._depth_rx_mono) > 2.0:
                return None
            intr = self._intrinsics
            intr_live = self._intrinsics_from_camera_info

        if not rgbs or not depths:
            return None

        best_pair: Optional[Tuple[float, Tuple[float, bytes], Tuple[float, Any]]] = None
        # Search newest-first so we pick the freshest synchronized pair within tolerance
        for r_item in reversed(rgbs):
            for d_item in reversed(depths):
                dt = abs(r_item[0] - d_item[0])
                if dt <= self.sync_tol_s:
                    if best_pair is None or r_item[0] > best_pair[1][0] or (r_item[0] == best_pair[1][0] and dt < best_pair[0]):
                        best_pair = (dt, r_item, d_item)
            if best_pair is not None:
                break

        if best_pair is None:
            return None

        dt_s, (t_rgb, jpeg), (t_depth, depth_u16) = best_pair
        head_yaw_rad, yaw_src = self.get_head_yaw(now_s=now)
        return {
            "rgb_stamp_s": t_rgb,
            "depth_stamp_s": t_depth,
            "sync_dt_ms": round(dt_s * 1000.0, 2),
            "rgb_jpeg": jpeg,
            "depth_u16": depth_u16,
            "intrinsics": (intr.scaled(depth_u16.shape[1], depth_u16.shape[0])
                           if getattr(depth_u16, "ndim", None) == 2 else intr),
            "intrinsics_from_camera_info": intr_live,
            "head_yaw_rad": head_yaw_rad,
            "head_yaw_source": yaw_src,
        }

    def stats(self) -> Dict[str, Any]:
        head_yaw_rad, yaw_src = self.get_head_yaw()
        with self._lock:
            return {
                "rgb_frames": len(self._rgb_buf),
                "depth_frames": len(self._depth_buf),
                "intrinsics_live": self._intrinsics_from_camera_info,
                "head_yaw_rad": round(head_yaw_rad, 4),
                "head_yaw_deg": round(math.degrees(head_yaw_rad), 1),
                "head_yaw_source": yaw_src,
            }


def _default_http_post_json(url: str, payload: Dict[str, Any], timeout_s: float) -> Dict[str, Any]:
    req = urllib.request.Request(
        url,
        data=json.dumps(payload, ensure_ascii=False).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=timeout_s) as resp:
        return json.loads(resp.read().decode("utf-8"))


def estimate_sector_range_m(points: Any, bearing: float, half_width: float) -> Optional[float]:
    """Use the nearest supported return cluster, never a lone point or an angle outside the E1R FOV."""
    if np is None or points is None or abs(bearing) > math.radians(60):
        return None
    pts = np.asarray(points, dtype=np.float32)
    if pts.ndim != 2 or pts.shape[1] < 3:
        return None
    pts = filter_robot_body_points(pts)
    angle = np.arctan2(pts[:, 1], pts[:, 0])
    ranges = np.hypot(pts[:, 0], pts[:, 1])
    candidates = np.sort(ranges[
        (np.abs(angle) <= math.radians(60)) & (np.abs(angle - bearing) <= half_width)
        & (ranges >= 0.35) & (ranges <= 8.0) & (pts[:, 2] >= 0.18) & (pts[:, 2] <= 1.80)
    ])
    if candidates.size < 4:
        return None
    for cluster in np.split(candidates, np.flatnonzero(np.diff(candidates) > 0.12) + 1):
        if cluster.size >= 4:
            return round(float(np.median(cluster)), 2)
    return None


class RgbdObjectLocator:
    """Combines workstation YOLOE-26s detection with onboard hardware-aligned RGB-D back-projection."""

    def __init__(
        self,
        cache: RgbdSyncCache,
        detector_url: str = "",
        image_rotate_deg: int = 180,
        head_offset_xy: Tuple[float, float] = (0.0, 0.0),
        http_post_fn: Optional[Callable[[str, Dict[str, Any], float], Dict[str, Any]]] = None,
        front_observation: Optional[Callable[[], Optional[Dict[str, Any]]]] = None,
        head_pitch_rad: float = HEAD_CAMERA_DEFAULT_PITCH_RAD,
    ) -> None:
        self.cache = cache
        eff_url = (
            detector_url.strip()
            or os.environ.get("VISION_DETECTOR_URL", "").strip()
            or os.environ.get("X2_VISION_URL", "").strip()
            or f"http://{os.environ.get('WORKSTATION_IP', '192.168.1.105').strip() or '192.168.1.105'}:8120"
        )
        self.detector_url = eff_url.rstrip("/")
        self.image_rotate_deg = int(image_rotate_deg) % 360
        self.head_offset_xy = head_offset_xy
        self._http_post = http_post_fn or _default_http_post_json
        self._front_observation = front_observation
        self.head_pitch_rad = head_pitch_rad

    def _detect(self, query: str, jpeg: bytes, conf: float, timeout: float, prompt_en: str, polygon: bool) -> Dict[str, Any]:
        request = {
            "image_b64": base64.b64encode(jpeg).decode("ascii"),
            "query": query,
            "conf_thresh": float(conf),
            "return_polygon": polygon,
        }
        if prompt_en.strip():
            request["prompt_en"] = prompt_en.strip()
        return self._http_post(f"{self.detector_url}/v1/detect", request, timeout)

    def locate_object(
        self, object_name: str, conf_thresh: float = 0.25,
        timeout_s: float = 6.0, prompt_en: str = "",
    ) -> Dict[str, Any]:
        query = str(object_name or "").strip()
        if not query:
            return {"found": False, "query": query, "reason": "empty_query", "summary_cn": "请告诉我要查找的物体名称。"}

        # Snapshot onboard sensors before detector latency. Each stage has its own RPC timeout.
        front = self._front_observation() if self._front_observation else None
        head = self._locate_head(query, conf_thresh, timeout_s, prompt_en)
        if head.get("depth_valid"):
            return head
        result = self._locate_front(query, front, conf_thresh, timeout_s, prompt_en) if front else None
        if head.get("found") or (result is not None and result.get("found")):
            return head if head.get("found") and not (result and result.get("found")) else (result or head)
        if conf_thresh > 0.16 and head.get("reason") == "not_detected":
            retry_conf = max(0.14, float(conf_thresh) - 0.10)
            retry_head = self._locate_head(query, retry_conf, timeout_s, prompt_en)
            if retry_head.get("found"):
                return retry_head
            if front and result is not None and result.get("reason") == "not_detected":
                retry_front = self._locate_front(query, front, retry_conf, timeout_s, prompt_en)
                if retry_front.get("found"):
                    return retry_front
        return result if (result is not None and not head.get("found")) else head

    def _locate_front(self, query: str, observation: Dict[str, Any], conf: float, timeout: float, prompt_en: str) -> Dict[str, Any]:
        try:
            det = self._detect(query, observation["jpeg"], conf, timeout, prompt_en, False)
        except Exception as exc:
            is_timeout = isinstance(exc, TimeoutError) or "timed out" in str(exc).lower()
            return {"found": False, "query": query,
                    "reason": "detector_timeout" if is_timeout else "detector_unavailable",
                    "summary_cn": (f"视觉检测超时，请稍后再试定位「{query}」。" if is_timeout
                                   else f"视觉检测服务暂不可用，暂时无法定位「{query}」。")}
        detections = det.get("detections") or []
        if not detections:
            return {"found": False, "query": query, "reason": "not_detected",
                    "summary_cn": f"头部和水平画面均未定位到「{query}」。"}

        top = detections[0]
        intr = observation.get("intrinsics") or CameraIntrinsics(cx=640.0)
        intr = intr.scaled(int(det.get("image_width") or intr.width), int(det.get("image_height") or intr.height))
        bbox = top.get("bbox_xyxy")
        centroid = top.get("centroid_uv")
        u = float(centroid[0]) if centroid else (0.5 * (bbox[0] + bbox[2]) if bbox else intr.cx)
        yaw = float(observation.get("yaw_rad", 0.0))
        bearing = wrap_angle_rad(yaw - math.atan2(u - intr.cx, intr.fx))
        half_width = math.radians(4.0)
        if bbox:
            half_width = max(math.radians(2.0), min(math.radians(8.0), abs(
                math.atan2(bbox[2] - intr.cx, intr.fx) - math.atan2(bbox[0] - intr.cx, intr.fx)
            ) * 0.5))
        distance = estimate_sector_range_m(observation.get("lidar_base_xyz"), bearing, half_width)
        bearing_deg = round(math.degrees(bearing), 1)
        direction = format_bearing_direction_cn(bearing_deg)
        label = str(top.get("canonical_label") or top.get("label") or query)
        detail = (f"，该方向雷达回波约 {distance:.1f} 米（估测）" if distance is not None
                  else "，但该方向没有可靠雷达回波")
        return {
            "found": True, "query": query, "label": top.get("label", query), "canonical_label": label,
            "confidence": float(top.get("conf", 0.0)), "distance_m": distance, "depth_valid": False,
            "range_source": "chest_e1r_sector" if distance is not None else None,
            "camera_source": "rgb_front", "bearing_rad": round(bearing, 4), "bearing_deg": bearing_deg,
            "direction_cn": direction, "bbox_xyxy": bbox,
            "summary_cn": f"在机器人{direction}发现了「{label}」{detail}。",
        }

    def _locate_head(
        self,
        object_name: str,
        conf_thresh: float = 0.25,
        timeout_s: float = 6.0,
        prompt_en: str = "",
    ) -> Dict[str, Any]:
        query = str(object_name or "").strip()
        if not query:
            return {"found": False, "query": query, "reason": "empty_query", "summary_cn": "请告诉我要查找的物体名称。"}

        pair = self.cache.get_synced_pair()
        if pair is None:
            return {
                "found": False,
                "query": query,
                "reason": "no_synced_rgbd_frame",
                "summary_cn": f"抱歉，当前未获取到同步的头部 RGB-D 画面，暂时无法测算「{query}」的距离和方位。",
            }

        rgb_jpeg = rotate_jpeg_bytes(pair["rgb_jpeg"], self.image_rotate_deg)
        depth_u16 = rotate_image_array(pair["depth_u16"], self.image_rotate_deg)
        intr: CameraIntrinsics = pair["intrinsics"].rotate(self.image_rotate_deg)
        head_yaw_rad = float(pair["head_yaw_rad"])
        yaw_source = str(pair["head_yaw_source"])

        try:
            det_resp = self._detect(query, rgb_jpeg, conf_thresh, float(timeout_s), prompt_en, True)
        except Exception as exc:
            is_timeout = isinstance(exc, TimeoutError) or "timed out" in str(exc).lower()
            return {
                "found": False,
                "query": query,
                "reason": ("detector_timeout" if is_timeout else f"detector_unreachable: {exc}"),
                "summary_cn": (
                    f"视觉检测超时，请稍后再试定位「{query}」。"
                    if is_timeout
                    else f"视觉检测服务暂不可用，暂时无法定位「{query}」。"
                ),
            }

        detections = list(det_resp.get("detections") or [])
        if not detections:
            return {
                "found": False,
                "query": query,
                "reason": "not_detected",
                "sync_dt_ms": pair["sync_dt_ms"],
                "infer_ms": det_resp.get("infer_ms"),
                "head_yaw_deg": round(math.degrees(head_yaw_rad), 1),
                "head_yaw_source": yaw_source,
                "summary_cn": f"我观察了前方视野，目前没有检测到明显的「{query}」。",
            }

        det_size = (
            int(det_resp.get("image_width") or intr.width),
            int(det_resp.get("image_height") or intr.height),
        )

        chosen_det = detections[0]
        chosen_depth_m: Optional[float] = None
        raw_c = chosen_det.get("centroid_uv")
        if not raw_c and chosen_det.get("bbox_xyxy"):
            bx = chosen_det["bbox_xyxy"]
            raw_c = [0.5 * (bx[0] + bx[2]), 0.5 * (bx[1] + bx[3])]
        raw_uv = (float(raw_c[0]), float(raw_c[1])) if raw_c else (0.5 * det_size[0], 0.5 * det_size[1])
        chosen_uv = (
            raw_uv[0] * (intr.width / float(max(1, det_size[0]))),
            raw_uv[1] * (intr.height / float(max(1, det_size[1]))),
        )
        chosen_valid_px = 0
        for det in detections:
            bbox = det.get("bbox_xyxy")
            if not bbox or len(bbox) < 4:
                continue
            d_m, uv, valid_px = extract_robust_depth_m(
                depth_u16,
                bbox,
                polygon_uv=det.get("polygon_uv"),
                det_image_size=det_size,
            )
            if d_m is not None:
                chosen_det = det
                chosen_depth_m = d_m
                chosen_uv = uv
                chosen_valid_px = valid_px
                break

        if chosen_depth_m is None:
            # 2D-only fallback if depth holes prevent range measurement
            pseudo = backproject_pixel_to_body(
                chosen_uv[0],
                chosen_uv[1],
                depth_m=1.0,
                intrinsics=intr,
                head_yaw_rad=head_yaw_rad,
                head_offset_xy=(0.0, 0.0),
                pitch_rad=self.head_pitch_rad,
            )
            return {
                "found": True,
                "depth_valid": False,
                "camera_source": "rgbd_head_front",
                "query": query,
                "label": chosen_det.get("label", query),
                "canonical_label": chosen_det.get("canonical_label", query),
                "confidence": float(chosen_det.get("conf", 0.0)),
                "distance_m": None,
                "bearing_rad": pseudo["bearing_rad"],
                "bearing_deg": pseudo["bearing_deg"],
                "bearing_cam_deg": pseudo["bearing_cam_deg"],
                "head_yaw_rad": pseudo["head_yaw_rad"],
                "head_yaw_deg": pseudo["head_yaw_deg"],
                "head_yaw_source": yaw_source,
                "direction_cn": pseudo["direction_cn"],
                "bbox_xyxy": chosen_det.get("bbox_xyxy"),
                "valid_depth_pixels": chosen_valid_px,
                "sync_dt_ms": pair["sync_dt_ms"],
                "infer_ms": det_resp.get("infer_ms"),
                "summary_cn": f"在机器人{pseudo['direction_cn']}发现了「{chosen_det.get('canonical_label', query)}」，但该区域深度值缺失暂无法测出准确距离。",
            }

        proj = backproject_pixel_to_body(
            chosen_uv[0],
            chosen_uv[1],
            depth_m=chosen_depth_m,
            intrinsics=intr,
            head_yaw_rad=head_yaw_rad,
            head_offset_xy=self.head_offset_xy,
            pitch_rad=self.head_pitch_rad,
        )
        cname = str(chosen_det.get("canonical_label") or chosen_det.get("label") or query)
        return {
            "found": True,
            "depth_valid": True,
            "camera_source": "rgbd_head_front",
            "range_source": "rgbd_depth",
            "rgb_stamp_s": pair['rgb_stamp_s'],
            "depth_stamp_s": pair['depth_stamp_s'],
            "intrinsics_live": pair['intrinsics_from_camera_info'],
            "query": query,
            "label": chosen_det.get("label", query),
            "canonical_label": cname,
            "confidence": float(chosen_det.get("conf", 0.0)),
            "distance_m": round(proj["distance_m"], 2),
            "depth_m": round(proj["depth_m"], 2),
            "bearing_rad": proj["bearing_rad"],
            "bearing_deg": proj["bearing_deg"],
            "bearing_cam_deg": proj["bearing_cam_deg"],
            "head_yaw_rad": proj["head_yaw_rad"],
            "head_yaw_deg": proj["head_yaw_deg"],
            "head_yaw_source": yaw_source,
            "direction_cn": proj["direction_cn"],
            "position_base_m": [proj["x_base_m"], proj["y_base_m"]],
            "bbox_xyxy": chosen_det.get("bbox_xyxy"),
            "valid_depth_pixels": chosen_valid_px,
            "sync_dt_ms": pair["sync_dt_ms"],
            "infer_ms": det_resp.get("infer_ms"),
            "summary_cn": f"在机器人{proj['direction_cn']}约 {proj['distance_m']:.1f} 米处发现「{cname}」。",
        }
