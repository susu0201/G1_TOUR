"""X2 Ultra Chest E1R IMU Preprocessor Node for FAST-LIO2.

Ported cleanly from openloong_final's verified AgiBot X2 Ultra calibration:
- Rotates raw E1R IMU (+X=up, +Y=left, +Z=back) into upright base_link-parallel virtual IMU (+X=fwd, +Y=left, +Z=up)
- Auto-detects g vs m/s^2 acceleration units & drops non-monotonic/NaN samples
- Publishes /clean/imu for fast_lio/fastlio_mapping (robosense_e1r_x2.yaml).
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import List, Optional, Tuple

def orthonormalize_r3x3(
    R: Tuple[Tuple[float, float, float], ...],
) -> Tuple[Tuple[float, float, float], ...]:
    """Project a near-orthogonal 3x3 matrix onto SO(3) (Gram-Schmidt + right-handedness check)."""
    def _dot(a: Tuple[float, float, float], b: Tuple[float, float, float]) -> float:
        return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]

    def _norm(a: Tuple[float, float, float]) -> Tuple[float, float, float]:
        n = math.sqrt(_dot(a, a))
        return (a[0] / n, a[1] / n, a[2] / n) if n > 1e-12 else (1.0, 0.0, 0.0)

    def _cross(a: Tuple[float, float, float], b: Tuple[float, float, float]) -> Tuple[float, float, float]:
        return (
            a[1] * b[2] - a[2] * b[1],
            a[2] * b[0] - a[0] * b[2],
            a[0] * b[1] - a[1] * b[0],
        )

    r0 = _norm((float(R[0][0]), float(R[0][1]), float(R[0][2])))
    r1_raw = (float(R[1][0]), float(R[1][1]), float(R[1][2]))
    proj01 = _dot(r1_raw, r0)
    r1 = _norm((r1_raw[0] - proj01 * r0[0], r1_raw[1] - proj01 * r0[1], r1_raw[2] - proj01 * r0[2]))
    r2 = _cross(r0, r1)
    # Preserve sign consistent with original third row
    if _dot(r2, (float(R[2][0]), float(R[2][1]), float(R[2][2]))) < 0.0:
        r2 = (-r2[0], -r2[1], -r2[2])
    return (r0, r1, r2)


# Verified factory-calibrated rotation: virtual upright imu_base <- raw E1R chest IMU
# Orthonormalized to SO(3) to prevent subtle scaling/skew drift across long corridors.
X2_IMU_TO_BODY_R: Tuple[Tuple[float, float, float], ...] = orthonormalize_r3x3(
    (
        (-0.006994, -0.005923, -0.999958),
        (0.002341, 0.999980, -0.005940),
        (0.999973, -0.002383, -0.006980),
    )
)


@dataclass
class ImuSample:
    stamp_s: float
    ax: float
    ay: float
    az: float
    gx: float
    gy: float
    gz: float
    payload: object = None


def rotate_vec3(
    R: Tuple[Tuple[float, float, float], ...],
    x: float,
    y: float,
    z: float,
) -> Tuple[float, float, float]:
    return (
        R[0][0] * x + R[0][1] * y + R[0][2] * z,
        R[1][0] * x + R[1][1] * y + R[1][2] * z,
        R[2][0] * x + R[2][1] * y + R[2][2] * z,
    )


def rotate_orientation_quat(
    R_body_from_imu: Tuple[Tuple[float, float, float], ...],
    qx: float,
    qy: float,
    qz: float,
    qw: float,
) -> Tuple[float, float, float, float]:
    """Rotate raw IMU orientation (world<-imu) to world<-body (= R_world_imu * R_body_from_imu^T)."""
    n2 = qx * qx + qy * qy + qz * qz + qw * qw
    if n2 < 1e-12:
        return (0.0, 0.0, 0.0, 1.0)
    inv_n = 1.0 / math.sqrt(n2)
    x, y, z, w = qx * inv_n, qy * inv_n, qz * inv_n, qw * inv_n
    Rw = (
        (1.0 - 2.0 * (y * y + z * z), 2.0 * (x * y - z * w), 2.0 * (x * z + y * w)),
        (2.0 * (x * y + z * w), 1.0 - 2.0 * (x * x + z * z), 2.0 * (y * z - x * w)),
        (2.0 * (x * z - y * w), 2.0 * (y * z + x * w), 1.0 - 2.0 * (x * x + y * y)),
    )
    # Multiply Rw * R_body_from_imu^T
    M = [
        [
            sum(Rw[r][k] * R_body_from_imu[c][k] for k in range(3))
            for c in range(3)
        ]
        for r in range(3)
    ]
    tr = M[0][0] + M[1][1] + M[2][2]
    if tr > 0.0:
        s = math.sqrt(tr + 1.0) * 2.0
        ow = 0.25 * s
        ox = (M[2][1] - M[1][2]) / s
        oy = (M[0][2] - M[2][0]) / s
        oz = (M[1][0] - M[0][1]) / s
    elif M[0][0] > M[1][1] and M[0][0] > M[2][2]:
        s = math.sqrt(1.0 + M[0][0] - M[1][1] - M[2][2]) * 2.0
        ow = (M[2][1] - M[1][2]) / s
        ox = 0.25 * s
        oy = (M[0][1] + M[1][0]) / s
        oz = (M[0][2] + M[2][0]) / s
    elif M[1][1] > M[2][2]:
        s = math.sqrt(1.0 + M[1][1] - M[0][0] - M[2][2]) * 2.0
        ow = (M[0][2] - M[2][0]) / s
        ox = (M[0][1] + M[1][0]) / s
        oy = 0.25 * s
        oz = (M[1][2] + M[2][1]) / s
    else:
        s = math.sqrt(1.0 + M[2][2] - M[0][0] - M[1][1]) * 2.0
        ow = (M[1][0] - M[0][1]) / s
        ox = (M[0][2] + M[2][0]) / s
        oy = (M[1][2] + M[2][1]) / s
        oz = 0.25 * s
    return (ox, oy, oz, ow)


class ImuUnitDetector:
    """Auto-detect whether IMU linear acceleration is in g (~1.0) or m/s^2 (~9.81)."""

    def __init__(
        self,
        mode: str = "auto",
        window_size: int = 20,
        g_norm: float = 9.80665,
        gap_warn_s: float = 0.05,
    ) -> None:
        if mode not in ("auto", "g", "mps2"):
            raise ValueError(f"Unsupported imu_unit_mode: {mode}")
        self.mode = mode
        self.window_size = max(1, int(window_size))
        self.g_norm = float(g_norm)
        self.gap_warn_s = float(gap_warn_s)
        self._scale: Optional[float] = self.g_norm if mode == "g" else (1.0 if mode == "mps2" else None)
        self._buffer: List[ImuSample] = []
        self._last_stamp_s: Optional[float] = None
        self.dropped_non_monotonic = 0

    @property
    def scale(self) -> Optional[float]:
        return self._scale

    @property
    def is_locked(self) -> bool:
        return self._scale is not None

    def process(self, sample: ImuSample) -> Tuple[List[ImuSample], Optional[str]]:
        if not math.isfinite(sample.stamp_s) or not all(
            math.isfinite(v) for v in (sample.ax, sample.ay, sample.az, sample.gx, sample.gy, sample.gz)
        ):
            return [], "Dropped non-finite IMU sample"

        warning: Optional[str] = None
        if self._last_stamp_s is not None:
            dt = sample.stamp_s - self._last_stamp_s
            if dt <= 0.0:
                if self._last_stamp_s - sample.stamp_s > 1.0:
                    # Bag loop / time reset -> reset monotonic baseline
                    self._last_stamp_s = sample.stamp_s
                else:
                    self.dropped_non_monotonic += 1
                    return [], f"Dropped non-increasing IMU stamp (dt={dt:.6f}s)"
            elif dt > self.gap_warn_s:
                warning = f"IMU gap: {dt * 1000.0:.1f} ms"
        self._last_stamp_s = sample.stamp_s

        if self._scale is None:
            self._buffer.append(sample)
            if len(self._buffer) < self.window_size:
                return [], warning
            norms = sorted(math.sqrt(s.ax * s.ax + s.ay * s.ay + s.az * s.az) for s in self._buffer)
            median_norm = norms[len(norms) // 2]
            if 0.5 <= median_norm <= 2.5:
                self._scale = self.g_norm
            else:
                self._scale = 1.0
                if not (7.0 <= median_norm <= 13.0):
                    warning = f"Unexpected IMU gravity norm {median_norm:.3f}; assuming m/s^2"
            ready = [self._apply_scale(s, self._scale) for s in self._buffer]
            self._buffer.clear()
            return ready, warning

        return [self._apply_scale(sample, self._scale)], warning

    @staticmethod
    def _apply_scale(sample: ImuSample, scale: float) -> ImuSample:
        return ImuSample(
            stamp_s=sample.stamp_s,
            ax=sample.ax * scale,
            ay=sample.ay * scale,
            az=sample.az * scale,
            gx=sample.gx,
            gy=sample.gy,
            gz=sample.gz,
            payload=sample.payload,
        )


def main(args=None) -> None:
    import rclpy  # type: ignore
    from rclpy.executors import MultiThreadedExecutor  # type: ignore
    from rclpy.node import Node  # type: ignore
    from rclpy.qos import DurabilityPolicy, HistoryPolicy, QoSProfile, ReliabilityPolicy  # type: ignore
    from sensor_msgs.msg import Imu  # type: ignore

    class X2ImuPreprocessorNode(Node):
        def __init__(self) -> None:
            super().__init__("x2_imu_preprocessor")
            self.declare_parameter("imu_in_topic", "/aima/hal/sensor/lidar_chest_front/imu")
            self.declare_parameter("imu_out_topic", "/clean/imu")
            self.declare_parameter("imu_unit_mode", "auto")
            self.declare_parameter("g_norm", 9.80665)
            self.declare_parameter("imu_qos_reliable", True)

            in_topic = self.get_parameter("imu_in_topic").get_parameter_value().string_value
            out_topic = self.get_parameter("imu_out_topic").get_parameter_value().string_value
            unit_mode = self.get_parameter("imu_unit_mode").get_parameter_value().string_value or "auto"
            g_norm = self.get_parameter("g_norm").get_parameter_value().double_value or 9.80665
            qos_reliable = bool(self.get_parameter("imu_qos_reliable").get_parameter_value().bool_value)

            self.detector = ImuUnitDetector(mode=unit_mode, window_size=20, g_norm=g_norm)
            self._locked_logged = False

            # Match openloong_final & soc1_hal_sensor_orin2416 (RELIABLE+TRANSIENT_LOCAL):
            # RELIABLE+VOLATILE avoids silently dropping IMU packets during Orin CPU spikes.
            sub_qos = QoSProfile(
                history=HistoryPolicy.KEEP_LAST,
                depth=200,
                reliability=ReliabilityPolicy.RELIABLE if qos_reliable else ReliabilityPolicy.BEST_EFFORT,
                durability=DurabilityPolicy.VOLATILE,
            )
            pub_qos = QoSProfile(
                history=HistoryPolicy.KEEP_LAST,
                depth=200,
                reliability=ReliabilityPolicy.RELIABLE,
                durability=DurabilityPolicy.VOLATILE,
            )
            self.pub = self.create_publisher(Imu, out_topic, pub_qos)
            self.sub = self.create_subscription(Imu, in_topic, self._on_imu, sub_qos)
            self.get_logger().info(
                f"x2_imu_preprocessor ready: {in_topic} -> {out_topic} "
                f"(mode={unit_mode}, reliable={qos_reliable})"
            )

        def _on_imu(self, msg: Imu) -> None:
            ax, ay, az = rotate_vec3(
                X2_IMU_TO_BODY_R,
                float(msg.linear_acceleration.x),
                float(msg.linear_acceleration.y),
                float(msg.linear_acceleration.z),
            )
            gx, gy, gz = rotate_vec3(
                X2_IMU_TO_BODY_R,
                float(msg.angular_velocity.x),
                float(msg.angular_velocity.y),
                float(msg.angular_velocity.z),
            )
            stamp_s = float(msg.header.stamp.sec) + float(msg.header.stamp.nanosec) * 1e-9
            ready, warn = self.detector.process(
                ImuSample(stamp_s=stamp_s, ax=ax, ay=ay, az=az, gx=gx, gy=gy, gz=gz, payload=msg)
            )
            if warn:
                self.get_logger().warn(warn, throttle_duration_sec=5.0)
            if self.detector.is_locked and not self._locked_logged:
                self._locked_logged = True
                self.get_logger().info(f"X2 IMU unit scale locked at {self.detector.scale:.5f}")

            for item in ready:
                src = item.payload
                out = Imu()
                out.header = src.header
                out.header.frame_id = "base_link"
                ox, oy, oz, ow = rotate_orientation_quat(
                    X2_IMU_TO_BODY_R,
                    float(src.orientation.x),
                    float(src.orientation.y),
                    float(src.orientation.z),
                    float(src.orientation.w),
                )
                out.orientation.x = ox
                out.orientation.y = oy
                out.orientation.z = oz
                out.orientation.w = ow
                out.orientation_covariance = src.orientation_covariance
                out.angular_velocity.x = item.gx
                out.angular_velocity.y = item.gy
                out.angular_velocity.z = item.gz
                out.angular_velocity_covariance = src.angular_velocity_covariance
                out.linear_acceleration.x = item.ax
                out.linear_acceleration.y = item.ay
                out.linear_acceleration.z = item.az
                out.linear_acceleration_covariance = src.linear_acceleration_covariance
                self.pub.publish(out)

    rclpy.init(args=args)
    node = X2ImuPreprocessorNode()
    executor = MultiThreadedExecutor(num_threads=2)
    executor.add_node(node)
    try:
        executor.spin()
    except KeyboardInterrupt:
        pass
    finally:
        executor.shutdown()
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    main()
