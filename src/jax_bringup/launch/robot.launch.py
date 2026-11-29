"""Stack on the real robot: can_node on can0 + robot model (TF) + the RealSense D415 driver.
Plus init_service (/init), robot_service (/robot/grasp), joint_state_merger (/joint_states -> TF).
rviz:=true opens RViz2 (robot model, TF, camera colour image, the cube the chain uses).
Plus vision_node (/vision/cube from the camera, jax_vision).

Camera (realsense2_camera, jax_bringup.camera, docs/SETUP.md §11, docs/ARCHITECTURE.md §7):
- camera:=false starts the stack without the driver (grasps with cube_source manual). Without a connected D415 the
  driver keeps waiting for one ("No RealSense devices were found!") and the rest runs on.
- color_profile / depth_profile: the driver's profiles; topics, frames and DDS profile: jax_bringup.camera.
- Camera mount: xacro_args (default env JAX_XACRO_ARGS) moves the frames only; the intrinsics come from the device.
- The camera alone, nothing on CAN: camera.launch.py.
"""
import os

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, IncludeLaunchDescription
from launch.conditions import IfCondition
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import EnvironmentVariable, LaunchConfiguration
from launch_ros.actions import Node

from jax_bringup.camera import profile_args, realsense_node


def _include(pkg, name, args=None):
    path = os.path.join(get_package_share_directory(pkg), "launch", name)
    return IncludeLaunchDescription(PythonLaunchDescriptionSource(path), launch_arguments=(args or {}).items())


def generate_launch_description():
    rviz_cfg = os.path.join(get_package_share_directory("jax_bringup"), "rviz", "jax.rviz")
    return LaunchDescription([
        DeclareLaunchArgument("rviz", default_value="false", description="open RViz2"),
        DeclareLaunchArgument("camera", default_value="true",
                              description="start the RealSense D415 driver (false: the stack without a camera)"),
        *profile_args(),
        DeclareLaunchArgument("preset_file", default_value=EnvironmentVariable("JAX_PRESET", default_value=""),
                              description="servo zeros (preset.json), default env JAX_PRESET; empty: joints.yaml"),
        DeclareLaunchArgument("can_interface", default_value="can0",
                              description="CAN interface (vcan0: a dry run without the robot)"),
        DeclareLaunchArgument("xacro_args", default_value=EnvironmentVariable("JAX_XACRO_ARGS", default_value=""),
                              description="jax.urdf.xacro arguments (camera mount), default env JAX_XACRO_ARGS"),
        _include("jax_can", "can.launch.py", {"can_interface": LaunchConfiguration("can_interface")}),
        _include("jax_description", "description.launch.py", {"xacro_args": LaunchConfiguration("xacro_args")}),
        realsense_node(IfCondition(LaunchConfiguration("camera"))),
        _include("jax_vision", "vision.launch.py"),
        Node(package="jax_devices", executable="ak45_node", output="screen"),
        # servo zeros measured on this robot (jax_common.preset, the web page's servo calibration): real robot only
        Node(package="jax_devices", executable="finger_node", output="screen",
             parameters=[{"preset_file": LaunchConfiguration("preset_file")}]),
        Node(package="jax_devices", executable="servo_node", output="screen",
             parameters=[{"preset_file": LaunchConfiguration("preset_file")}]),
        Node(package="jax_robot", executable="init_service", output="screen"),
        Node(package="jax_robot", executable="robot_service", output="screen",
             parameters=[{"preset_file": LaunchConfiguration("preset_file")}]),
        Node(package="jax_robot", executable="joint_state_merger", output="screen"),
        Node(package="rviz2", executable="rviz2", output="screen", arguments=["-d", rviz_cfg],
             condition=IfCondition(LaunchConfiguration("rviz"))),
    ])
