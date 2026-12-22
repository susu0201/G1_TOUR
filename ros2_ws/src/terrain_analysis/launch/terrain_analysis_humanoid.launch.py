from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node
from launch_ros.parameter_descriptions import ParameterValue


def generate_launch_description():
    use_sim_time = LaunchConfiguration("use_sim_time")
    use_fixed_ground = LaunchConfiguration("useFixedGround")
    fixed_ground_z = LaunchConfiguration("fixedGroundZ")
    limit_ground_lift = LaunchConfiguration("limitGroundLift")
    quantile_z = LaunchConfiguration("quantileZ")
    obstacle_height_thre = LaunchConfiguration("obstacleHeightThre")
    min_rel_z = LaunchConfiguration("minRelZ")
    max_rel_z = LaunchConfiguration("maxRelZ")
    # Verified on AgiBot X2 Ultra chest RoboSense E1R (~0.94m above floor, FOV -45..+45 deg, 120 deg HFOV).
    min_dy_obs_vfov = LaunchConfiguration("minDyObsVFOV")
    max_dy_obs_vfov = LaunchConfiguration("maxDyObsVFOV")
    dy_obs_hfov_deg = LaunchConfiguration("dyObsHFOVDeg")
    decay_time = LaunchConfiguration("decayTime")
    voxel_time_update_thre = LaunchConfiguration("voxelTimeUpdateThre")
    no_decay_dis = LaunchConfiguration("noDecayDis")
    odom_topic = LaunchConfiguration("odom_topic")
    scan_topic = LaunchConfiguration("scan_topic")

    return LaunchDescription([
        DeclareLaunchArgument("use_sim_time", default_value="false"),
        DeclareLaunchArgument("odom_topic", default_value="/Odometry"),
        DeclareLaunchArgument("scan_topic", default_value="/cloud_registered"),
        DeclareLaunchArgument("useFixedGround", default_value="false"),
        DeclareLaunchArgument("fixedGroundZ", default_value="-0.94"),
        DeclareLaunchArgument("limitGroundLift", default_value="true"),
        DeclareLaunchArgument("quantileZ", default_value="0.20"),
        DeclareLaunchArgument("obstacleHeightThre", default_value="0.22"),
        DeclareLaunchArgument("minRelZ", default_value="-1.25"),
        DeclareLaunchArgument("maxRelZ", default_value="0.60"),
        DeclareLaunchArgument("minDyObsVFOV", default_value="-45.0"),
        DeclareLaunchArgument("maxDyObsVFOV", default_value="45.0"),
        DeclareLaunchArgument("dyObsHFOVDeg", default_value="120.0"),
        DeclareLaunchArgument("decayTime", default_value="0.5"),
        DeclareLaunchArgument("voxelTimeUpdateThre", default_value="0.5"),
        DeclareLaunchArgument("noDecayDis", default_value="0.0"),

        Node(
            package="terrain_analysis",
            executable="terrainAnalysis",
            name="terrainAnalysis",
            output="screen",
            parameters=[{
                "use_sim_time": use_sim_time,
                "useFixedGround": ParameterValue(use_fixed_ground, value_type=bool),
                "fixedGroundZ": ParameterValue(fixed_ground_z, value_type=float),
                "scanVoxelSize": 0.05,
                "decayTime": ParameterValue(decay_time, value_type=float),
                "noDecayDis": ParameterValue(no_decay_dis, value_type=float),
                "clearingDis": 8.0,
                "useSorting": True,
                "quantileZ": ParameterValue(quantile_z, value_type=float),
                "considerDrop": False,
                "limitGroundLift": ParameterValue(limit_ground_lift, value_type=bool),
                "maxGroundLift": 0.15,
                "clearDyObs": True,
                "minDyObsDis": 0.20,
                "absDyObsRelZThre": 0.2,
                "minDyObsVFOV": ParameterValue(min_dy_obs_vfov, value_type=float),
                "maxDyObsVFOV": ParameterValue(max_dy_obs_vfov, value_type=float),
                "dyObsHFOVDeg": ParameterValue(dy_obs_hfov_deg, value_type=float),
                "minDyObsPointNum": 1,
                "minOutOfFovPointNum": 10,
                "obstacleHeightThre": ParameterValue(obstacle_height_thre, value_type=float),
                "noDataObstacle": False,
                "noDataBlockSkipNum": 0,
                "minBlockPointNum": 10,
                "vehicleHeight": 1.45,
                "voxelPointUpdateThre": 100,
                "voxelTimeUpdateThre": ParameterValue(voxel_time_update_thre, value_type=float),
                "minRelZ": ParameterValue(min_rel_z, value_type=float),
                "maxRelZ": ParameterValue(max_rel_z, value_type=float),
                "disRatioZ": 0.2,
            }],
            remappings=[
                ("/state_estimation", odom_topic),
                ("/registered_scan", scan_topic),
            ],
        ),
    ])
