"""The camera alone: RealSense D415 driver + robot model (TF) + vision_node. Nothing here opens CAN or moves a motor.

For the camera bring-up with the camera_check tool (docs/SETUP.md §11), e.g. before the mount is known:
    ros2 launch jax_bringup camera.launch.py                      # USB 3
    ros2 launch jax_bringup camera.launch.py color_profile:=640,480,30 depth_profile:=640,480,30    # USB 2
    ros2 run jax_vision camera_check --out /out --png             # another shell (give it the same profiles)
marker_id / marker_dictionary: vision_node's marker (defaults jax_vision.detect.MarkerSpec, TODO #12).
Do not run it beside robot.launch.py (camera:=true): two drivers would fight over the device.
"""
import os

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, IncludeLaunchDescription
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import EnvironmentVariable, LaunchConfiguration

from jax_bringup.camera import profile_args, realsense_node
from jax_vision.detect import MarkerSpec


def _include(pkg, name, *args):
    """Include pkg's launch file, passing these launch arguments on."""
    path = os.path.join(get_package_share_directory(pkg), "launch", name)
    return IncludeLaunchDescription(PythonLaunchDescriptionSource(path),
                                    launch_arguments={a: LaunchConfiguration(a) for a in args}.items())


def generate_launch_description():
    return LaunchDescription([
        *profile_args(),
        DeclareLaunchArgument("marker_id", default_value=EnvironmentVariable("JAX_MARKER_ID",
                                                                             default_value=str(MarkerSpec.marker_id)),
                              description="vision_node: ArUco ID of the cube's marker"),
        DeclareLaunchArgument("marker_dictionary", default_value=MarkerSpec.dictionary,
                              description="vision_node: ArUco dictionary of the cube's marker"),
        DeclareLaunchArgument("xacro_args", default_value=EnvironmentVariable("JAX_XACRO_ARGS", default_value=""),
                              description="jax.urdf.xacro arguments (camera mount), default env JAX_XACRO_ARGS"),
        realsense_node(),
        _include("jax_description", "description.launch.py", "xacro_args"),
        _include("jax_vision", "vision.launch.py", "marker_id", "marker_dictionary"),
    ])
