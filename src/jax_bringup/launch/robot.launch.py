"""Stack on the real robot: can_node on can0 + robot model (TF) + the RealSense D415 driver.
Plus init_service (/init), robot_service (/robot/grasp), joint_state_merger (/joint_states -> TF).
rviz:=true opens RViz2 (robot model, TF, camera colour image, the cube the chain uses).
Plus vision_node (/vision/cube from the camera, jax_vision).

Camera (realsense2_camera, docs/SETUP.md §11, docs/ARCHITECTURE.md §7):
- camera:=false starts the stack without the driver (grasps with cube_source manual). Without a connected D415 the
  driver keeps waiting for one ("No RealSense devices were found!") and the rest runs on.
- Topics as the simulator's: /camera/camera/color/{image_raw,camera_info},
  /camera/camera/aligned_depth_to_color/{image_raw,camera_info} (namespace camera, node camera).
- Frames: the URDF owns them (jax.urdf.xacro sensor_d415 name "camera" via robot_state_publisher), so the driver
  publishes no TF; its frame ids are <camera_name>_..., i.e. camera_color_optical_frame as in the URDF.
- Colour and depth 848x480 at 30 Hz; color_profile:=1280,720,30 for bigger markers (vision_node takes K from
  camera_info). The aligned depth follows the colour size.
- Fast DDS shared-memory profile (JAX_SHM_PROFILES_FILE) for the driver alone, as vision_node: whole camera frames
  over SHM, every other process UDP (docs/ARCHITECTURE.md §7.1).
- Camera mount: xacro_args (default env JAX_XACRO_ARGS) moves the frames only; the intrinsics come from the device.
"""
import os

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, IncludeLaunchDescription
from launch.conditions import IfCondition
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import EnvironmentVariable, LaunchConfiguration
from launch_ros.actions import Node

CAMERA_NAMESPACE = CAMERA_NAME = "camera"   # /camera/camera/...; frame ids camera_* (URDF sensor_d415 name)
DEPTH_PROFILE = "848,480,30"                # width,height,fps; D415 Min-Z ~0.3 m at 848 px (cube at 0.59-0.68 m)


def _include(pkg, name, args=None):
    path = os.path.join(get_package_share_directory(pkg), "launch", name)
    return IncludeLaunchDescription(PythonLaunchDescriptionSource(path), launch_arguments=(args or {}).items())


def realsense_node():
    shm = os.environ.get("JAX_SHM_PROFILES_FILE")
    return Node(
        package="realsense2_camera", executable="realsense2_camera_node",
        namespace=CAMERA_NAMESPACE, name=CAMERA_NAME, output="screen", emulate_tty=True,
        additional_env={"FASTRTPS_DEFAULT_PROFILES_FILE": shm} if shm else {},
        condition=IfCondition(LaunchConfiguration("camera")),
        parameters=[{
            "camera_name": CAMERA_NAME,
            "enable_color": True,
            "enable_depth": True,
            "enable_infra1": False,
            "enable_infra2": False,
            "rgb_camera.color_profile": LaunchConfiguration("color_profile"),
            "depth_module.depth_profile": DEPTH_PROFILE,
            "align_depth.enable": True,
            "pointcloud.enable": False,
            "publish_tf": False,
        }],
    )


def generate_launch_description():
    rviz_cfg = os.path.join(get_package_share_directory("jax_bringup"), "rviz", "jax.rviz")
    return LaunchDescription([
        DeclareLaunchArgument("rviz", default_value="false", description="open RViz2"),
        DeclareLaunchArgument("camera", default_value="true",
                              description="start the RealSense D415 driver (false: the stack without a camera)"),
        DeclareLaunchArgument("color_profile", default_value="848,480,30",
                              description="RealSense colour width,height,fps; 1280,720,30 for bigger markers"),
        DeclareLaunchArgument("can_interface", default_value="can0",
                              description="CAN interface (vcan0: a dry run without the robot)"),
        DeclareLaunchArgument("xacro_args", default_value=EnvironmentVariable("JAX_XACRO_ARGS", default_value=""),
                              description="jax.urdf.xacro arguments (camera mount), default env JAX_XACRO_ARGS"),
        _include("jax_can", "can.launch.py", {"can_interface": LaunchConfiguration("can_interface")}),
        _include("jax_description", "description.launch.py", {"xacro_args": LaunchConfiguration("xacro_args")}),
        realsense_node(),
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
