"""Authoritative single-source sensor mounting & body envelope constants for AgiBot X2 Ultra."""

from __future__ import annotations

# Chest RoboSense E1R LiDAR mounting (x2_31dof_hand.urdf + calibrated standing ground Z)
CHEST_LIDAR_X_OFFSET_M: float = 0.102633
CHEST_LIDAR_GROUND_Z_M: float = 0.98

# Head Orbbec RGB-D depth mounting (x2_31dof_hand.urdf: 40 deg down tilt; live floor fit: 45.19 deg / 1.183m)
HEAD_CAMERA_X_OFFSET_M: float = 0.06
HEAD_CAMERA_GROUND_Z_M: float = 1.22
HEAD_CAMERA_DEFAULT_PITCH_RAD: float = 0.6981
HEAD_CAMERA_CALIBRATED_Z_M: float = 1.183
HEAD_CAMERA_CALIBRATED_PITCH_RAD: float = 0.7887
HEAD_DEPTH_INTRINSICS = (692.6849 / 2, 692.5092 * 2 / 3, 635.7537 / 2, 361.6660 * 2 / 3, 640, 480)

# Unified standing torso + swinging arm self-exclusion box in base_ground frame
BODY_BOX_X_MIN_M: float = -0.28
BODY_BOX_X_MAX_M: float = 0.36
BODY_BOX_ABS_Y_M: float = 0.338
BODY_BOX_Z_MIN_M: float = 0.0
BODY_BOX_Z_MAX_M: float = 1.55

# Unified collision/brake guardrails for Nav2 bridge vs legacy HAL
NAV2_HARD_BRAKE_FRONT_M: float = 0.48
NAV2_HARD_BRAKE_LATERAL_M: float = 0.35
