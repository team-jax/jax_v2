"""robot_state_publisher with the JAX model (robot_v3 + D435)."""
import os

import xacro
from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch_ros.actions import Node


def generate_launch_description():
    path = os.path.join(get_package_share_directory("jax_description"), "urdf", "jax.urdf.xacro")
    return LaunchDescription([
        Node(package="robot_state_publisher", executable="robot_state_publisher", output="screen",
             parameters=[{"robot_description": xacro.process_file(path).toxml()}]),
    ])
