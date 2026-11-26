"""can_node. Usage: ros2 launch jax_can can.launch.py can_interface:=can0"""
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node


def generate_launch_description():
    return LaunchDescription([
        DeclareLaunchArgument("can_interface", default_value="can0"),
        Node(
            package="jax_can",
            executable="can_node",
            name="can_node",
            output="screen",
            parameters=[{"can_interface": LaunchConfiguration("can_interface")}],
        ),
    ])
