import os

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import (
    DeclareLaunchArgument,
    IncludeLaunchDescription,
    TimerAction,
    SetEnvironmentVariable,
)
from launch.conditions import IfCondition
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node
from launch_ros.parameter_descriptions import ParameterValue


def generate_launch_description():
    pkg_bringup = get_package_share_directory("vln_bringup")
    pkg_nav2 = get_package_share_directory("nav2_bringup")

    nav2_params_file = os.path.join(pkg_bringup, "config", "nav2_params.yaml")
    vln_params_file = os.path.join(pkg_bringup, "config", "vln_params.yaml")
    rviz_config_file = os.path.join(pkg_bringup, "rviz", "vln_viz.rviz")

    # 1. 声明命令行开关（默认开启仿真与 RViz；以后切真机可传 use_sim:=false）
    use_sim = LaunchConfiguration("use_sim")
    use_rviz = LaunchConfiguration("use_rviz")
    use_sim_bool = ParameterValue(
        use_sim, value_type=bool
    )  # 防止 C++ 节点把字符串当 bool 报错

    declare_use_sim = DeclareLaunchArgument(
        "use_sim",
        default_value="true",
        description="Launch Gazebo simulation and use_sim_time",
    )
    declare_use_rviz = DeclareLaunchArgument(
        "use_rviz", default_value="true", description="Launch RViz2 visualization"
    )

    # 2. [t = 0s] 拉起 Gazebo 仿真 + 机器人
    sim_world = IncludeLaunchDescription(
        PythonLaunchDescriptionSource(
            os.path.join(pkg_bringup, "launch", "sim_world.launch.py")
        ),
        condition=IfCondition(use_sim),
    )

    # 3. [t = 4s] 错峰拉起 SLAM Toolbox + Nav2 与 RViz2
    nav2_bringup = IncludeLaunchDescription(
        PythonLaunchDescriptionSource(
            os.path.join(pkg_nav2, "launch", "bringup_launch.py")
        ),
        launch_arguments={
            "use_sim_time": use_sim,
            "slam": "True",
            "map": "none",
            "params_file": nav2_params_file,
            "log_level": "warn",
        }.items(),
    )
    rviz_node = Node(
        package="rviz2",
        executable="rviz2",
        arguments=["-d", rviz_config_file],
        parameters=[{"use_sim_time": use_sim_bool}],
        condition=IfCondition(use_rviz),
        output="log",
    )

    # 4. [t = 7s] 错峰拉起你的 C++17 语义建图 + Python 神经符号规划（统一读 vln_params.yaml！）
    semantic_mapper = Node(
        package="vln_semantic_mapper",
        executable="semantic_mapper_node",
        name="semantic_mapper",
        parameters=[vln_params_file, {"use_sim_time": use_sim_bool}],
        output="screen",
    )
    vln_planner = Node(
        package="vln_planner",
        executable="vln_planner_node",
        name="vln_planner",
        parameters=[vln_params_file, {"use_sim_time": use_sim_bool}],
        output="screen",
    )

    return LaunchDescription(
        [
            SetEnvironmentVariable("RCUTILS_COLORIZED_OUTPUT", "1"),
            declare_use_sim,
            declare_use_rviz,
            sim_world,
            TimerAction(period=4.0, actions=[nav2_bringup, rviz_node]),
            TimerAction(period=7.0, actions=[semantic_mapper, vln_planner]),
        ]
    )
