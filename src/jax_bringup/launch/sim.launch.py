"""Stack against the simulator: can_node on vcan0 + robot model (TF).
Start the simulator separately: docker compose -f docker/compose.yaml up sim
Later plans add robot_service and vision_node here."""
import os

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import IncludeLaunchDescription
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch_ros.actions import Node


def _include(pkg, name, args=None):
    path = os.path.join(get_package_share_directory(pkg), "launch", name)
    return IncludeLaunchDescription(PythonLaunchDescriptionSource(path), launch_arguments=(args or {}).items())


def generate_launch_description():
    return LaunchDescription([
        _include("jax_can", "can.launch.py", {"can_interface": "vcan0"}),
        _include("jax_description", "description.launch.py"),
        Node(package="jax_devices", executable="ak45_node", output="screen"),
        Node(package="jax_devices", executable="finger_node", output="screen"),
        Node(package="jax_devices", executable="servo_node", output="screen"),
        Node(package="jax_robot", executable="init_service", output="screen"),
    ])
