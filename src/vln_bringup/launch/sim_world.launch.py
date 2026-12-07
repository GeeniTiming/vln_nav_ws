import os

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import IncludeLaunchDescription, SetEnvironmentVariable
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch_ros.actions import Node


def generate_launch_description():
    pkg_gazebo_ros = get_package_share_directory("gazebo_ros")
    pkg_bringup = get_package_share_directory("vln_bringup")

    # pkg_bringup 路径为 <ws>/install/vln_bringup/share/vln_bringup，往上 4 级就是任意机器的工作区根目录
    ws_dir = os.path.abspath(os.path.join(pkg_bringup, "..", "..", "..", ".."))
    house_dir = os.path.join(ws_dir, "worlds", "aws-robomaker-small-house-world")
    world_file = os.path.join(house_dir, "worlds", "small_house.world")
    house_models = os.path.join(house_dir, "models")

    urdf_path = os.path.join(
        pkg_bringup, "models", "turtlebot3_waffle_rgbd", "model.urdf"
    )
    sdf_path = os.path.join(
        pkg_bringup, "models", "turtlebot3_waffle_rgbd", "model.sdf"
    )

    old_model_path = os.environ.get("GAZEBO_MODEL_PATH", "")
    new_model_path = ":".join(
        p
        for p in [house_models, os.path.expanduser("~/.gazebo/models"), old_model_path]
        if p
    )

    with open(urdf_path, "r", encoding="utf-8") as f:
        robot_desc = f.read()

    gzserver = IncludeLaunchDescription(
        PythonLaunchDescriptionSource(
            os.path.join(pkg_gazebo_ros, "launch", "gzserver.launch.py")
        ),
        launch_arguments={"world": world_file}.items(),
    )
    gzclient = IncludeLaunchDescription(
        PythonLaunchDescriptionSource(
            os.path.join(pkg_gazebo_ros, "launch", "gzclient.launch.py")
        ),
    )

    robot_state_publisher = Node(
        package="robot_state_publisher",
        executable="robot_state_publisher",
        output="log",
        parameters=[{"use_sim_time": True, "robot_description": robot_desc}],
    )

    spawn_entity = Node(
        package="gazebo_ros",
        executable="spawn_entity.py",
        output="screen",
        arguments=[
            "-entity",
            "waffle_rgbd",
            "-file",
            sdf_path,
            "-x",
            "-3.5",
            "-y",
            "1.0",
            "-z",
            "0.01",
        ],
    )

    return LaunchDescription(
        [
            SetEnvironmentVariable("GAZEBO_MODEL_PATH", new_model_path),
            SetEnvironmentVariable("GAZEBO_MODEL_DATABASE_URI", ""),
            gzserver,
            gzclient,
            robot_state_publisher,
            spawn_entity,
        ]
    )
