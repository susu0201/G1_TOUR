"""Stage 1-2 hardware-free Mock MVP launch file."""

import os
from pathlib import Path

from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node


def _default_scene_graph() -> str:
    env_root = os.environ.get("AGIBOT_PROJECT_ROOT", "").strip()
    if env_root:
        cand = Path(env_root) / "config" / "floor_scene_graph.yaml"
        if cand.exists():
            return str(cand)
    here = Path(__file__).resolve()
    for p in here.parents:
        cand = p / "config" / "floor_scene_graph.yaml"
        if cand.exists():
            return str(cand)
    return str(Path.cwd() / "config" / "floor_scene_graph.yaml")


def generate_launch_description() -> LaunchDescription:
    hal_mode = LaunchConfiguration("hal_mode")
    scene_graph_path = LaunchConfiguration("scene_graph_path")

    return LaunchDescription(
        [
            DeclareLaunchArgument("hal_mode", default_value="mock"),
            DeclareLaunchArgument(
                "scene_graph_path",
                default_value=_default_scene_graph(),
            ),
            Node(
                package="tour_guide_fsm",
                executable="fsm_node",
                name="tour_guide_fsm_node",
                output="screen",
                parameters=[
                    {
                        "hal_mode": hal_mode,
                        "scene_graph_path": scene_graph_path,
                    }
                ],
            ),
        ]
    )
