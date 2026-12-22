import os

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, OpaqueFunction
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node


def _build_fast_lio(context, *args, **kwargs):
    use_sim_time = context.perform_substitution(LaunchConfiguration("use_sim_time")).strip().lower() in (
        "1", "true", "yes", "on"
    )
    config_file = context.perform_substitution(LaunchConfiguration("config_file")).strip()
    lid_topic = context.perform_substitution(LaunchConfiguration("lid_topic")).strip()
    lidar_type_raw = context.perform_substitution(LaunchConfiguration("lidar_type")).strip()

    overrides = {"use_sim_time": use_sim_time}
    if lid_topic:
        overrides["common.lid_topic"] = lid_topic
    if lidar_type_raw:
        try:
            lt = int(lidar_type_raw)
            if lt > 0:
                overrides["preprocess.lidar_type"] = lt
        except ValueError:
            pass

    return [
        Node(
            package="fast_lio",
            executable="fastlio_mapping",
            name="fastlio_mapping",
            output="screen",
            parameters=[config_file, overrides],
            remappings=[
                ("/Odometry", "/odometry"),
                ("/cloud_registered", "/registered_scan"),
            ],
        )
    ]


def generate_launch_description():
    pkg_share = get_package_share_directory("fast_lio")
    default_cfg = os.path.join(pkg_share, "config", "mid360_linglong.yaml")

    return LaunchDescription([
        DeclareLaunchArgument("use_sim_time", default_value="false"),
        DeclareLaunchArgument("config_file", default_value=default_cfg),
        DeclareLaunchArgument("lid_topic", default_value=""),
        DeclareLaunchArgument("lidar_type", default_value="0"),
        OpaqueFunction(function=_build_fast_lio),
    ])
