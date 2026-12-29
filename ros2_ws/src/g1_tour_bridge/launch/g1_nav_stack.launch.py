"""Unified ROS 2 Humble Launch for Unitree G1 Tour Guide Navigation Stack.

Works identically on both:
  - PC2 onboard ARM64 Humble container (mode=live, pc2_host=127.0.0.1)
  - 5090 workstation Humble container (mode=sim or legacy remote live)

Lean direct pipeline (NO velocity_smoother / smoother_server / waypoint_follower):
  1. nav2_map_server (serving active 18F_edit map.yaml) + lifecycle manager
  2. Direct Nav2 core nodes: controller_server (publishes directly to /cmd_vel),
     planner_server, behavior_server, bt_navigator + lifecycle manager
  3. g1_as2_localizer (sim with realistic G1 biped dynamics, or live PC2 AS2 tracker + MID-360)
  4. g1_cmd_vel_bridge (lean 4-rule safety gate + 10Hz CSV black-box recorder -> sim or PC2 UDP)
  5. g1_tour_bridge (Web Console ROS 2 interface <-> Nav2 action server + Stage-2 yaw align)
"""
from __future__ import annotations

import os

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node
from nav2_common.launch import RewrittenYaml


def _resolve_repo_root() -> str:
    return (
        os.environ.get("AGIBOT_PROJECT_ROOT")
        or os.environ.get("AGIBOT_TOUR_GUIDE_ROOT")
        or "/home/swf/ROBOT/g1_tour_guide"
    ).rstrip("/")


def _resolve_default_map_yaml(repo_root: str) -> str:
    env_map = (os.environ.get("G1_MAP_YAML") or "").strip()
    if env_map and os.path.isfile(env_map):
        return env_map
    scene_yaml = os.path.join(repo_root, "config", "scenes", "floor_18f", "scene.yaml")
    active_name = "18F_edit"
    try:
        with open(scene_yaml, "r", encoding="utf-8") as f:
            for line in f:
                s = line.strip()
                if s.startswith("active_map_name:"):
                    cand = s.split(":", 1)[1].strip().strip("'\"")
                    if cand:
                        active_name = cand
                    break
    except Exception:
        pass
    cand_yaml = os.path.join(repo_root, "config", "scenes", "floor_18f", "maps", active_name, "map.yaml")
    if os.path.isfile(cand_yaml):
        return cand_yaml
    return os.path.join(repo_root, "config", "scenes", "floor_18f", "maps", "18F_edit", "map.yaml")


def generate_launch_description() -> LaunchDescription:
    g1_share = get_package_share_directory("g1_tour_bridge")
    repo_root = _resolve_repo_root()

    default_params = os.path.join(g1_share, "config", "nav2_g1_params.yaml")
    default_bt_xml = os.path.join(g1_share, "config", "g1_nav_bt.xml")
    default_map_yaml = _resolve_default_map_yaml(repo_root)
    active_map_dir = os.path.dirname(default_map_yaml)
    default_pc2_host = os.environ.get("PC2_HOST", "192.168.1.50")
    default_pc2_media_url = os.environ.get("PC2_MEDIA_URL", f"http://{default_pc2_host}:19522")
    default_blackbox_csv = os.environ.get(
        "G1_NAV_BLACKBOX_CSV",
        os.path.join(repo_root, "logs", "nav_blackbox.csv"),
    )
    default_as2_tracker_bin = os.environ.get(
        "AS2_TRACKER_BIN",
        os.path.join(repo_root, "pc2_g1", "as2", "tracker")
        if os.path.isfile(os.path.join(repo_root, "pc2_g1", "as2", "tracker"))
        else "/home/swf/ROBOT/from_4090/g1-nav2-20261218/tracker",
    )
    active_planes_cand = os.path.join(active_map_dir, "planes")
    default_as2_planes_file = os.environ.get(
        "AS2_PLANES_FILE",
        active_planes_cand
        if os.path.isfile(active_planes_cand)
        else (
            os.path.join(repo_root, "data", "as2", "planes")
            if os.path.isfile(os.path.join(repo_root, "data", "as2", "planes"))
            else "/home/swf/ROBOT/from_4090/g1-nav2-20261218/planes"
        ),
    )
    active_pcd_cand = os.path.join(active_map_dir, "map.pcd")
    default_as2_map_pcd = os.environ.get(
        "AS2_MAP_PCD",
        active_pcd_cand
        if os.path.isfile(active_pcd_cand)
        else (
            os.path.join(repo_root, "data", "as2", "explore_1201_0551", "map.pcd")
            if os.path.isfile(os.path.join(repo_root, "data", "as2", "explore_1201_0551", "map.pcd"))
            else "/home/swf/ROBOT/from_4090/robot_console_data/maps/explore_1201_0551/map.pcd"
        ),
    )
    default_as2_reg_dir = os.environ.get(
        "AS2_REG_DIR",
        os.path.join(repo_root, "pc2_g1", "as2")
        if os.path.isfile(os.path.join(repo_root, "pc2_g1", "as2", "registration.py"))
        else "/home/swf/ROBOT/g1_nav/workstation",
    )

    mode = LaunchConfiguration("mode")
    map_yaml = LaunchConfiguration("map_yaml")
    params_file = LaunchConfiguration("params_file")
    pc2_host = LaunchConfiguration("pc2_host")
    pc2_media_url = LaunchConfiguration("pc2_media_url")
    blackbox_csv_path = LaunchConfiguration("blackbox_csv_path")
    init_x = LaunchConfiguration("init_x")
    init_y = LaunchConfiguration("init_y")
    init_yaw = LaunchConfiguration("init_yaw")
    enable_locomotion_on_start = LaunchConfiguration("enable_locomotion_on_start")
    as2_tracker_bin = LaunchConfiguration("as2_tracker_bin")
    as2_planes_file = LaunchConfiguration("as2_planes_file")
    as2_map_pcd = LaunchConfiguration("as2_map_pcd")
    as2_reg_dir = LaunchConfiguration("as2_reg_dir")

    configured_params = RewrittenYaml(
        source_file=params_file,
        root_key="",
        param_rewrites={
            "default_nav_to_pose_bt_xml": default_bt_xml,
        },
        convert_types=True,
    )

    nav_lifecycle_nodes = [
        "controller_server",
        "planner_server",
        "behavior_server",
        "bt_navigator",
    ]

    return LaunchDescription(
        [
            DeclareLaunchArgument("mode", default_value="sim"),
            DeclareLaunchArgument("map_yaml", default_value=default_map_yaml),
            DeclareLaunchArgument("params_file", default_value=default_params),
            DeclareLaunchArgument("pc2_host", default_value=default_pc2_host),
            DeclareLaunchArgument("pc2_media_url", default_value=default_pc2_media_url),
            DeclareLaunchArgument("blackbox_csv_path", default_value=default_blackbox_csv),
            DeclareLaunchArgument("init_x", default_value="0.467"),
            DeclareLaunchArgument("init_y", default_value="-0.727"),
            DeclareLaunchArgument("init_yaw", default_value="0.0"),
            DeclareLaunchArgument("enable_locomotion_on_start", default_value="false"),
            DeclareLaunchArgument("as2_tracker_bin", default_value=default_as2_tracker_bin),
            DeclareLaunchArgument("as2_planes_file", default_value=default_as2_planes_file),
            DeclareLaunchArgument("as2_map_pcd", default_value=default_as2_map_pcd),
            DeclareLaunchArgument("as2_reg_dir", default_value=default_as2_reg_dir),
            Node(
                package="nav2_map_server",
                executable="map_server",
                name="map_server",
                output="screen",
                parameters=[configured_params, {"yaml_filename": map_yaml, "use_sim_time": False}],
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
            # Direct Nav2 core nodes: controller_server publishes straight to /cmd_vel
            Node(
                package="nav2_controller",
                executable="controller_server",
                name="controller_server",
                output="screen",
                respawn=False,
                parameters=[configured_params],
            ),
            Node(
                package="nav2_planner",
                executable="planner_server",
                name="planner_server",
                output="screen",
                respawn=False,
                parameters=[configured_params],
            ),
            Node(
                package="nav2_behaviors",
                executable="behavior_server",
                name="behavior_server",
                output="screen",
                respawn=False,
                parameters=[configured_params],
            ),
            Node(
                package="nav2_bt_navigator",
                executable="bt_navigator",
                name="bt_navigator",
                output="screen",
                respawn=False,
                parameters=[configured_params],
            ),
            Node(
                package="nav2_lifecycle_manager",
                executable="lifecycle_manager",
                name="lifecycle_manager_navigation",
                output="screen",
                parameters=[
                    {
                        "use_sim_time": False,
                        "autostart": True,
                        "node_names": nav_lifecycle_nodes,
                        "bond_timeout": 10.0,
                    }
                ],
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
                        "as2_tracker_bin": as2_tracker_bin,
                        "as2_planes_file": as2_planes_file,
                        "as2_map_pcd": as2_map_pcd,
                        "as2_reg_dir": as2_reg_dir,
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
                        "blackbox_csv_path": blackbox_csv_path,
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
                        "repo_root": repo_root,
                        "mode": mode,
                        "pc2_media_url": pc2_media_url,
                        "enable_locomotion_on_start": enable_locomotion_on_start,
                    }
                ],
            ),
        ]
    )
