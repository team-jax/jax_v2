"""The RealSense D415 driver action shared by robot.launch.py and camera.launch.py (docs/SETUP.md §11).

- Topics as the simulator's: /camera/camera/color/{image_raw,camera_info},
  /camera/camera/aligned_depth_to_color/{image_raw,camera_info} (namespace camera, node camera).
- Frames: the URDF owns them (jax.urdf.xacro sensor_d415 name "camera" via robot_state_publisher), so the driver
  publishes no TF; its frame ids are <camera_name>_..., i.e. camera_color_optical_frame as in the URDF.
  (With publish_tf false the driver 4.59 sends no ~/extrinsics/... either: it fills them only while building TF.)
- Profiles "width,height,fps": colour and depth 848x480 at 30 Hz; color_profile:=1280,720,30 for bigger markers
  (vision_node takes K from camera_info). The aligned depth follows the colour size. On USB 2 the D415 offers no
  848x480x30: color_profile:=640,480,30 depth_profile:=640,480,30. A profile the device does not offer does not fail:
  the driver logs "Given value, ... is invalid" and opens its default (640x480x15 on USB 2); camera_check reports it.
- Fast DDS shared-memory profile (JAX_SHM_PROFILES_FILE) for the driver alone, as vision_node: whole camera frames
  over SHM, every other process UDP (docs/ARCHITECTURE.md §7.1).
"""
import os

from launch.actions import DeclareLaunchArgument
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node

CAMERA_NAMESPACE = CAMERA_NAME = "camera"   # /camera/camera/...; frame ids camera_* (URDF sensor_d415 name)
COLOR_PROFILE = "848,480,30"
DEPTH_PROFILE = "848,480,30"                # D415 Min-Z ~0.3 m at 848 px (cube at 0.59-0.68 m)


def profile_args():
    """Launch arguments color_profile and depth_profile."""
    return [
        DeclareLaunchArgument("color_profile", default_value=COLOR_PROFILE,
                              description="RealSense colour width,height,fps; 1280,720,30 for bigger markers, "
                                          "640,480,30 on USB 2"),
        DeclareLaunchArgument("depth_profile", default_value=DEPTH_PROFILE,
                              description="RealSense depth width,height,fps; 640,480,30 on USB 2"),
    ]


def realsense_node(condition=None):
    """The driver (needs profile_args in the same launch description)."""
    shm = os.environ.get("JAX_SHM_PROFILES_FILE")
    return Node(
        package="realsense2_camera", executable="realsense2_camera_node",
        namespace=CAMERA_NAMESPACE, name=CAMERA_NAME, output="screen", emulate_tty=True,
        additional_env={"FASTRTPS_DEFAULT_PROFILES_FILE": shm} if shm else {},
        condition=condition,
        parameters=[{
            "camera_name": CAMERA_NAME,
            "enable_color": True,
            "enable_depth": True,
            "enable_infra1": False,
            "enable_infra2": False,
            "rgb_camera.color_profile": LaunchConfiguration("color_profile"),
            "depth_module.depth_profile": LaunchConfiguration("depth_profile"),
            "align_depth.enable": True,
            "pointcloud.enable": False,
            "publish_tf": False,
        }],
    )
