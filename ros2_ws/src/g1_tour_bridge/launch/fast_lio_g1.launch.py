"""ROS 2 Humble Launch for Unitree G1 Online 3D Mapping (FAST-LIO2 + Livox MID-360).

Launches:
  1. g1_sensor_bridge (source_mode=tcp from PC2 :19521, or imu_relay for local ROS bag replay)
  2. fast_lio / fastlio_mapping with verified G1 Livox MID-360 parameters
"""
from __future__ import annotations

import os

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node


def generate_launch_description() -> LaunchDescription:
    g1_share = get_package_share_directory("g1_tour_bridge")
    default_cfg = os.path.join(g1_share, "config", "fast_lio_g1_mid360.yaml")
    default_pc2_host = os.environ.get("PC2_HOST", "192.168.1.50")
    default_source = os.environ.get("G1_MAPPING_SOURCE_MODE", "tcp")

    source_mode = LaunchConfiguration("source_mode")
    pc2_host = LaunchConfiguration("pc2_host")
    pc2_sensor_port = LaunchConfiguration("pc2_sensor_port")
    config_file = LaunchConfiguration("config_file")

    return LaunchDescription(
        [
            DeclareLaunchArgument("source_mode", default_value=default_source),
            DeclareLaunchArgument("pc2_host", default_value=default_pc2_host),
            DeclareLaunchArgument("pc2_sensor_port", default_value="19521"),
            DeclareLaunchArgument("config_file", default_value=default_cfg),
            Node(
                package="g1_tour_bridge",
                executable="g1_sensor_bridge",
                name="g1_sensor_bridge",
                output="screen",
                parameters=[
                    {
                        "source_mode": source_mode,
                        "pc2_host": pc2_host,
                        "pc2_sensor_port": pc2_sensor_port,
                    }
                ],
            ),
            Node(
                package="fast_lio",
                executable="fastlio_mapping",
                name="laser_mapping",
                output="screen",
                parameters=[config_file],
            ),
        ]
    )
