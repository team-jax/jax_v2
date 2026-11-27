"""vision_node (marker parameters: node defaults, docs/TODO.md #12)."""
from launch import LaunchDescription
from launch_ros.actions import Node


def generate_launch_description():
    return LaunchDescription([
        Node(package="jax_vision", executable="vision_node", output="screen"),
    ])
