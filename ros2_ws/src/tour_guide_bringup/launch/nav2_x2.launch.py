"""ROS 2 Humble Nav2 launch file for Agibot X2 Ultra with MPPI, SmacPlanner2D & safety cmd_vel bridge."""
import os

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, IncludeLaunchDescription
from launch.conditions import IfCondition
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import LaunchConfiguration, PythonExpression
from launch_ros.actions import Node


def generate_launch_description() -> LaunchDescription:
    bringup_share = get_package_share_directory("tour_guide_bringup")
    nav2_share = get_package_share_directory("nav2_bringup")

    default_params = os.path.join(bringup_share, "config", "nav2_x2_params.yaml")

    map_yaml = LaunchConfiguration("map_yaml")
    keepout_yaml = LaunchConfiguration("keepout_yaml")
    params_file = LaunchConfiguration("params_file")
    use_sim_time = LaunchConfiguration("use_sim_time")
    autostart = LaunchConfiguration("autostart")
    enable_cmd_vel_bridge = LaunchConfiguration("enable_cmd_vel_bridge")

    return LaunchDescription(
        [
            DeclareLaunchArgument("map_yaml", default_value=""),
            DeclareLaunchArgument("keepout_yaml", default_value=""),
            DeclareLaunchArgument("params_file", default_value=default_params),
            DeclareLaunchArgument("use_sim_time", default_value="false"),
            DeclareLaunchArgument("autostart", default_value="true"),
            DeclareLaunchArgument("enable_cmd_vel_bridge", default_value="true"),
            Node(
                package="nav2_map_server",
                executable="map_server",
                name="map_server",
                output="screen",
                condition=IfCondition(PythonExpression(["len('", map_yaml, "') > 0"])),
                parameters=[params_file, {"yaml_filename": map_yaml, "use_sim_time": use_sim_time}],
            ),
            Node(
                package="nav2_map_server",
                executable="map_server",
                name="keepout_filter_mask_server",
                output="screen",
                condition=IfCondition(PythonExpression(["len('", map_yaml, "') > 0 and len('", keepout_yaml, "') > 0"])),
                parameters=[params_file, {"yaml_filename": keepout_yaml, "use_sim_time": use_sim_time}],
            ),
            Node(
                package="nav2_map_server",
                executable="costmap_filter_info_server",
                name="costmap_filter_info_server",
                output="screen",
                condition=IfCondition(PythonExpression(["len('", map_yaml, "') > 0 and len('", keepout_yaml, "') > 0"])),
                parameters=[params_file, {"use_sim_time": use_sim_time}],
            ),
            Node(
                package="nav2_lifecycle_manager",
                executable="lifecycle_manager",
                name="lifecycle_manager_map",
                output="screen",
                condition=IfCondition(
                    PythonExpression(["len('", map_yaml, "') > 0 and len('", keepout_yaml, "') == 0"])
                ),
                parameters=[
                    {
                        "use_sim_time": use_sim_time,
                        "autostart": autostart,
                        "node_names": ["map_server"],
                        "bond_timeout": 10.0,
                    }
                ],
            ),
            Node(
                package="nav2_lifecycle_manager",
                executable="lifecycle_manager",
                name="lifecycle_manager_map_keepout",
                output="screen",
                condition=IfCondition(
                    PythonExpression(["len('", map_yaml, "') > 0 and len('", keepout_yaml, "') > 0"])
                ),
                parameters=[
                    {
                        "use_sim_time": use_sim_time,
                        "autostart": autostart,
                        "node_names": ["map_server", "keepout_filter_mask_server", "costmap_filter_info_server"],
                        "bond_timeout": 10.0,
                    }
                ],
            ),
            IncludeLaunchDescription(
                PythonLaunchDescriptionSource(
                    os.path.join(nav2_share, "launch", "navigation_launch.py")
                ),
                launch_arguments={
                    "use_sim_time": use_sim_time,
                    "autostart": autostart,
                    "params_file": params_file,
                }.items(),
            ),
            Node(
                package="agibot_x2_hal",
                executable="x2_nav2_cmd_vel_bridge",
                name="x2_nav2_cmd_vel_bridge",
                output="screen",
                condition=IfCondition(enable_cmd_vel_bridge),
                remappings=[("/cmd_vel_nav", "/cmd_vel")],
            ),
        ]
    )
