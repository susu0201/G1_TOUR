"""Headless FAST-LIO2 launch for AgiBot X2 Ultra (chest RoboSense E1R + IMU preprocessor + TF + Terrain + PriorReloc).

Ported from openloong_final's verified AgiBot X2 Ultra calibration and TF tree:
  - x2_imu_preprocessor_node: rotates E1R IMU to upright base_link frame & auto-scales g -> m/s^2 -> /clean/imu
  - fastlio_mapping: RoboSense E1R PointCloud2 SLAM -> /Odometry + /cloud_registered + TF (odom -> base_link)
  - prior_reloc_node (when enable_prior_reloc=true): trimmed ICP localization -> dynamic map->odom TF & /slam/localized_odom
  - terrainAnalysis (when enable_terrain_analysis=true): C++ local ground plane & obstacle segmentation -> /terrain_map
  - static TF publishers: conditional map -> odom (mapping mode), base_link -> lidar_chest_front, base_link -> rgbd_head_front
"""

import os

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument
from launch.conditions import IfCondition, UnlessCondition
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node
from launch_ros.parameter_descriptions import ParameterValue


def generate_launch_description() -> LaunchDescription:
    fast_lio_share = get_package_share_directory("fast_lio")
    default_cfg = os.path.join(fast_lio_share, "config", "robosense_e1r_x2.yaml")

    use_sim_time = LaunchConfiguration("use_sim_time")
    config_file = LaunchConfiguration("config_file")
    enable_prior_reloc = LaunchConfiguration("enable_prior_reloc")
    prior_map_path = LaunchConfiguration("prior_map_path")
    enable_terrain_analysis = LaunchConfiguration("enable_terrain_analysis")

    return LaunchDescription(
        [
            DeclareLaunchArgument("use_sim_time", default_value="false"),
            DeclareLaunchArgument("config_file", default_value=default_cfg),
            DeclareLaunchArgument('map_voxel', default_value='0.20', choices=['0.20', '0.10']),
            DeclareLaunchArgument("enable_prior_reloc", default_value="false"),
            DeclareLaunchArgument("prior_map_path", default_value=""),
            DeclareLaunchArgument("enable_terrain_analysis", default_value="true"),
            Node(
                package="tf2_ros",
                executable="static_transform_publisher",
                name="x2_tf_map_odom",
                condition=UnlessCondition(enable_prior_reloc),
                arguments=[
                    "--x", "0.0", "--y", "0.0", "--z", "0.0",
                    "--roll", "0.0", "--pitch", "0.0", "--yaw", "0.0",
                    "--frame-id", "map", "--child-frame-id", "odom",
                ],
                output="screen",
            ),
            Node(
                package="tf2_ros",
                executable="static_transform_publisher",
                name="x2_tf_base_lidar",
                arguments=[
                    "--x", "0.102633", "--y", "0.0", "--z", "0.336658",
                    "--roll", "-1.5707963", "--pitch", "0.0", "--yaw", "0.0",
                    "--frame-id", "base_link", "--child-frame-id", "lidar_chest_front",
                ],
                output="screen",
            ),
            Node(
                package="tf2_ros",
                executable="static_transform_publisher",
                name="x2_tf_base_rgbd",
                arguments=[
                    "--x", "0.08", "--y", "0.0", "--z", "0.56",
                    "--roll", "0.0", "--pitch", "0.52", "--yaw", "0.0",
                    "--frame-id", "base_link", "--child-frame-id", "rgbd_head_front",
                ],
                output="screen",
            ),
            Node(
                package="tour_guide_bringup",
                executable="x2_imu_preprocessor_node",
                name="x2_imu_preprocessor",
                parameters=[{"use_sim_time": ParameterValue(use_sim_time, value_type=bool)}],
                output="screen",
            ),
            Node(
                package="fast_lio",
                executable="fastlio_mapping",
                name="fast_lio_mapping",
                parameters=[config_file, {"use_sim_time": ParameterValue(use_sim_time, value_type=bool),
                                          "filter_size_map": ParameterValue(LaunchConfiguration('map_voxel'), value_type=float)}],
                remappings=[
                    ("/path", "/slam/path"),
                ],
                output="screen",
            ),
            Node(
                package="tour_guide_bringup",
                executable="prior_reloc_node",
                name="prior_reloc_node",
                condition=IfCondition(enable_prior_reloc),
                parameters=[
                    {
                        "prior_map_path": prior_map_path,
                        "scan_topic": "/cloud_registered",
                        "odom_topic": "/Odometry",
                        "use_sim_time": ParameterValue(use_sim_time, value_type=bool),
                    }
                ],
                output="screen",
            ),
            Node(
                package="terrain_analysis",
                executable="terrainAnalysis",
                name="terrainAnalysis",
                condition=IfCondition(enable_terrain_analysis),
                parameters=[
                    {
                        "use_sim_time": ParameterValue(use_sim_time, value_type=bool),
                        "useFixedGround": False,
                        "fixedGroundZ": -0.94,
                        "scanVoxelSize": 0.05,
                        "decayTime": 0.5,
                        "noDecayDis": 0.0,
                        "selfFilterRadius": 0.38,
                        "clearingDis": 8.0,
                        "useSorting": True,
                        "quantileZ": 0.20,
                        "considerDrop": False,
                        "limitGroundLift": True,
                        "maxGroundLift": 0.15,
                        "clearDyObs": True,
                        "minDyObsDis": 0.20,
                        "absDyObsRelZThre": 0.2,
                        "minDyObsVFOV": -45.0,
                        "maxDyObsVFOV": 45.0,
                        "dyObsHFOVDeg": 120.0,
                        "minDyObsPointNum": 1,
                        "minOutOfFovPointNum": 10,
                        "obstacleHeightThre": 0.22,
                        "noDataObstacle": False,
                        "noDataBlockSkipNum": 0,
                        "minBlockPointNum": 10,
                        "vehicleHeight": 1.45,
                        "voxelPointUpdateThre": 100,
                        "voxelTimeUpdateThre": 0.5,
                        "minRelZ": -1.55,
                        "maxRelZ": 0.60,
                        "disRatioZ": 0.2,
                    }
                ],
                remappings=[
                    ("/state_estimation", "/Odometry"),
                    ("/registered_scan", "/cloud_registered"),
                ],
                output="screen",
            ),
        ]
    )
