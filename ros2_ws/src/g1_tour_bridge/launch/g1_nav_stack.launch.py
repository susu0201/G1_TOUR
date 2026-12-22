"""Unified ROS 2 Humble Launch for Unitree G1 Tour Guide Navigation Stack.

Starts:
  1. nav2_map_server (serving 18F_edit map.yaml) + lifecycle manager
  2. Standard Nav2 navigation_launch.py (Smac2D + MPPI + VoxelLayer + velocity_smoother)
  3. g1_as2_localizer (sim or live PC2 AS2 tracker + MID-360 obstacles cloud)
  4. g1_cmd_vel_bridge (lean 4-rule safety gate -> sim or PC2 UDP)
  5. g1_tour_bridge (Web Console ROS 2 interface <-> Nav2 action server)
"""
from __future__ import annotations

import os

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, IncludeLaunchDescription
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node


def generate_launch_description() -> LaunchDescription:
    g1_share = get_package_share_directory("g1_tour_bridge")
    nav2_share = get_package_share_directory("nav2_bringup")

    default_params = os.path.join(g1_share, "config", "nav2_g1_params.yaml")
    default_map_yaml = "/home/swf/ROBOT/g1_tour_guide/config/scenes/floor_18f/maps/18F_edit/map.yaml"

    mode = LaunchConfiguration("mode")
    map_yaml = LaunchConfiguration("map_yaml")
    params_file = LaunchConfiguration("params_file")
    pc2_host = LaunchConfiguration("pc2_host")
    init_x = LaunchConfiguration("init_x")
    init_y = LaunchConfiguration("init_y")
    init_yaw = LaunchConfiguration("init_yaw")
    enable_locomotion_on_start = LaunchConfiguration("enable_locomotion_on_start")

    return LaunchDescription(
        [
            DeclareLaunchArgument("mode", default_value="sim"),
            DeclareLaunchArgument("map_yaml", default_value=default_map_yaml),
            DeclareLaunchArgument("params_file", default_value=default_params),
            DeclareLaunchArgument("pc2_host", default_value="192.168.1.50"),
            DeclareLaunchArgument("init_x", default_value="0.467"),
            DeclareLaunchArgument("init_y", default_value="-0.727"),
            DeclareLaunchArgument("init_yaw", default_value="0.0"),
            DeclareLaunchArgument("enable_locomotion_on_start", default_value="false"),
            Node(
                package="nav2_map_server",
                executable="map_server",
                name="map_server",
                output="screen",
                parameters=[params_file, {"yaml_filename": map_yaml, "use_sim_time": False}],
            ),
            Node(
                package="nav2_lifecycle_manager",
                executable="lifecycle_manager",
                name="lifecycle_manager_map",
                output="screen",
                parameters=[
                    {
                        "use_sim_time": False,
                        "autostart": True,
                        "node_names": ["map_server"],
                        "bond_timeout": 10.0,
                    }
                ],
            ),
            IncludeLaunchDescription(
                PythonLaunchDescriptionSource(
                    os.path.join(nav2_share, "launch", "navigation_launch.py")
                ),
                launch_arguments={
                    "use_sim_time": "false",
                    "autostart": "true",
                    "params_file": params_file,
                }.items(),
            ),
            Node(
                package="g1_tour_bridge",
                executable="g1_as2_localizer",
                name="g1_as2_localizer",
                output="screen",
                parameters=[
                    {
                        "mode": mode,
                        "pc2_host": pc2_host,
                        "init_x": init_x,
                        "init_y": init_y,
                        "init_yaw": init_yaw,
                    }
                ],
            ),
            Node(
                package="g1_tour_bridge",
                executable="g1_cmd_vel_bridge",
                name="g1_cmd_vel_bridge",
                output="screen",
                parameters=[
                    {
                        "mode": mode,
                        "pc2_host": pc2_host,
                    }
                ],
            ),
            Node(
                package="g1_tour_bridge",
                executable="g1_tour_bridge",
                name="g1_tour_bridge",
                output="screen",
                parameters=[
                    {
                        "mode": mode,
                        "enable_locomotion_on_start": enable_locomotion_on_start,
                    }
                ],
            ),
        ]
    )
