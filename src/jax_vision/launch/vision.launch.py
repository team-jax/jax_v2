"""vision_node (marker parameters: node defaults, docs/TODO.md #12).

Camera frames (848x480, 1.2 MB) need Fast DDS shared memory with 16 MB segments; every other process talks UDP only
(docs/ARCHITECTURE.md §7.1). So vision_node alone gets the profile named by JAX_SHM_PROFILES_FILE (set by
docker/compose.yaml); without it vision_node inherits the default profile."""
import os

from launch import LaunchDescription
from launch_ros.actions import Node


def generate_launch_description():
    shm = os.environ.get("JAX_SHM_PROFILES_FILE")
    env = {"FASTRTPS_DEFAULT_PROFILES_FILE": shm} if shm else {}
    return LaunchDescription([
        Node(package="jax_vision", executable="vision_node", output="screen", additional_env=env),
    ])
