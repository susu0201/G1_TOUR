"""Stage 3 real Lingxi X2 Ultra launch file (runs natively onboard Orin soc1)."""

import os

from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument
from launch.substitutions import EnvironmentVariable, LaunchConfiguration, PathJoinSubstitution
from launch_ros.actions import Node


def generate_launch_description() -> LaunchDescription:
    scene_graph_path = LaunchConfiguration("scene_graph_path")
    brain_server_url = LaunchConfiguration("brain_server_url")
    detector_url = LaunchConfiguration("detector_url")
    console_url = LaunchConfiguration("console_url")
    enable_locomotion = LaunchConfiguration("enable_locomotion")
    enable_gestures = LaunchConfiguration("enable_gestures")
    disable_builtin_cloud = LaunchConfiguration("disable_builtin_cloud")
    prefer_official_nav = LaunchConfiguration("prefer_official_nav")
    enable_audio_bridge = LaunchConfiguration("enable_audio_bridge")
    enable_vision_bridge = LaunchConfiguration("enable_vision_bridge")
    enable_rgbd_locator = LaunchConfiguration("enable_rgbd_locator")
    vqe_stitch_window_s = LaunchConfiguration("vqe_stitch_window_s")
    barge_in_min_rms = LaunchConfiguration("barge_in_min_rms")
    vqe_min_rms = LaunchConfiguration("vqe_min_rms")

    default_sg = PathJoinSubstitution(
        [
            EnvironmentVariable("AGIBOT_PROJECT_ROOT", default_value="/home/run/agibot_x2_tour_guide"),
            "config",
            "floor_scene_graph.yaml",
        ]
    )

    return LaunchDescription(
        [
            DeclareLaunchArgument("scene_graph_path", default_value=default_sg),
            DeclareLaunchArgument(
                "brain_server_url",
                default_value=os.environ.get("BRAIN_SERVER_URL", "http://192.168.1.105:8100"),
            ),
            DeclareLaunchArgument("detector_url", default_value=os.environ.get("VISION_DETECTOR_URL", "")),
            DeclareLaunchArgument(
                "console_url",
                default_value=os.environ.get("CONSOLE_URL", f"http://127.0.0.1:{os.environ.get('CONSOLE_PORT', '8090')}"),
            ),
            DeclareLaunchArgument("enable_locomotion", default_value="false"),
            DeclareLaunchArgument("enable_gestures", default_value="false"),
            DeclareLaunchArgument("disable_builtin_cloud", default_value="true"),
            DeclareLaunchArgument("prefer_official_nav", default_value="true"),
            DeclareLaunchArgument("enable_audio_bridge", default_value="true"),
            DeclareLaunchArgument("enable_vision_bridge", default_value="true"),
            DeclareLaunchArgument("enable_rgbd_locator", default_value="true"),
            DeclareLaunchArgument(
                "vqe_stitch_window_s",
                default_value=os.environ.get("X2_VQE_STITCH_WINDOW_S", "0.55"),
            ),
            DeclareLaunchArgument(
                "barge_in_min_rms",
                default_value=os.environ.get("X2_BARGE_IN_MIN_RMS", "260.0"),
            ),
            DeclareLaunchArgument(
                "vqe_min_rms",
                default_value=os.environ.get("X2_VQE_MIN_RMS", "38.0"),
            ),
            Node(
                package="tour_guide_fsm",
                executable="fsm_node",
                name="tour_guide_fsm_node",
                output="screen",
                parameters=[
                    {
                        "scene_graph_path": scene_graph_path,
                        "hal_mode": "aimdk",
                        "enable_locomotion": enable_locomotion,
                        "enable_gestures": enable_gestures,
                        "disable_builtin_cloud": disable_builtin_cloud,
                        "prefer_official_nav": prefer_official_nav,
                        "brain_server_url": brain_server_url,
                    }
                ],
            ),
            Node(
                package="tour_guide_fsm",
                executable="x2_multimodal_bridge",
                name="x2_multimodal_bridge",
                output="screen",
                parameters=[
                    {
                        "brain_server_url": brain_server_url,
                        "detector_url": detector_url,
                        "console_url": console_url,
                        "enable_audio_bridge": enable_audio_bridge,
                        "enable_vision_bridge": enable_vision_bridge,
                        "enable_rgbd_locator": enable_rgbd_locator,
                        "vqe_stitch_window_s": vqe_stitch_window_s,
                        "barge_in_min_rms": barge_in_min_rms,
                        "vqe_min_rms": vqe_min_rms,
                    }
                ],
            ),
        ]
    )
