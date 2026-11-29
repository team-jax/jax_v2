"""vision_node. marker_id / marker_dictionary: the cube's marker (defaults = the node's own, docs/TODO.md #12); they reach
it from sim.launch.py, robot.launch.py and camera.launch.py too (`ros2 launch ... marker_id:=1`).

Camera frames (848x480, 1.2 MB) need Fast DDS shared memory with 16 MB segments; every other process talks UDP only
(docs/ARCHITECTURE.md §7.1). So vision_node alone gets the profile named by JAX_SHM_PROFILES_FILE (set by
docker/compose.yaml); without it vision_node inherits the default profile."""
import os

from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument
from launch.substitutions import EnvironmentVariable, LaunchConfiguration
from launch_ros.actions import Node
from launch_ros.parameter_descriptions import ParameterValue

from jax_vision.detect import MarkerSpec


def generate_launch_description():
    shm = os.environ.get("JAX_SHM_PROFILES_FILE")
    env = {"FASTRTPS_DEFAULT_PROFILES_FILE": shm} if shm else {}
    return LaunchDescription([
        DeclareLaunchArgument("marker_id", default_value=EnvironmentVariable("JAX_MARKER_ID",
                                                                             default_value=str(MarkerSpec.marker_id))),
        DeclareLaunchArgument("marker_dictionary", default_value=MarkerSpec.dictionary),
        Node(package="jax_vision", executable="vision_node", output="screen", additional_env=env,
             parameters=[{"marker_id": ParameterValue(LaunchConfiguration("marker_id"), value_type=int),
                          "marker_dictionary": ParameterValue(LaunchConfiguration("marker_dictionary"),
                                                              value_type=str)}]),
    ])
