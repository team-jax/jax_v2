"""Stack against the simulator: can_node on vcan0 + robot model (TF).
Start the simulator separately: docker compose -f docker/compose.yaml up sim
Plus init_service (/init), robot_service (/robot/grasp), joint_state_merger (/joint_states -> TF).
rviz:=true opens RViz2 (robot model, TF, camera colour image, the cube the chain uses).
Plus vision_node (/vision/cube from the camera, jax_vision).
Camera mount: xacro_args (default env JAX_XACRO_ARGS, which the sim service's sim_node reads too)."""
import os

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, IncludeLaunchDescription
from launch.conditions import IfCondition
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import EnvironmentVariable, LaunchConfiguration
from launch_ros.actions import Node


def _include(pkg, name, args=None):
    path = os.path.join(get_package_share_directory(pkg), "launch", name)
    return IncludeLaunchDescription(PythonLaunchDescriptionSource(path), launch_arguments=(args or {}).items())


def generate_launch_description():
    rviz_cfg = os.path.join(get_package_share_directory("jax_bringup"), "rviz", "jax.rviz")
    return LaunchDescription([
        DeclareLaunchArgument("rviz", default_value="false", description="open RViz2"),
        DeclareLaunchArgument("xacro_args", default_value=EnvironmentVariable("JAX_XACRO_ARGS", default_value=""),
                              description="jax.urdf.xacro arguments (camera mount), default env JAX_XACRO_ARGS"),
        _include("jax_can", "can.launch.py", {"can_interface": "vcan0"}),
        _include("jax_description", "description.launch.py", {"xacro_args": LaunchConfiguration("xacro_args")}),
        _include("jax_vision", "vision.launch.py"),
        Node(package="jax_devices", executable="ak45_node", output="screen"),
        Node(package="jax_devices", executable="finger_node", output="screen"),
        Node(package="jax_devices", executable="servo_node", output="screen"),
        Node(package="jax_robot", executable="init_service", output="screen"),
        Node(package="jax_robot", executable="robot_service", output="screen"),
        Node(package="jax_robot", executable="joint_state_merger", output="screen"),
        Node(package="rviz2", executable="rviz2", output="screen", arguments=["-d", rviz_cfg],
             condition=IfCondition(LaunchConfiguration("rviz"))),
    ])
