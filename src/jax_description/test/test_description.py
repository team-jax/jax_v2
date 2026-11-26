"""jax_description: robot_v3 (unchanged) + RealSense D435 on a fixed joint (provisional pose, TODO #3)."""
import math
import os

import numpy as np
import xacro
from ament_index_python.packages import get_package_share_directory
from urdf_parser_py.urdf import URDF

SHARE = get_package_share_directory("jax_description")
XACRO = os.path.join(SHARE, "urdf", "jax.urdf.xacro")
JOINTS = ["shoulder_pitch_to_shoulder_roll", "shoulder_roll_to_shoulder_yaw", "shoulder_yaw_to_upper_arm",
          "upper_arm_to_under_arm", "under_arm_to_wrist_pitch", "wrist_pitch_to_wrist_yaw",
          "wrist_yaw_to_hand_base", "hand_base_to_finger_1_1", "finger_1_1_to_finger_1_2",
          "hand_base_to_finger_2_1", "finger_1_2_to_finger_2_2", "hand_base_to_rotation_base",
          "rotation_base_to_finger_3_1", "finger_3_1_to_finger_3_2"]
TARGET_BASE = np.array([-0.2098, -0.3189, 0.765])  # aim point doc world (-0.3189, 0.2198, 0.76) in base_link


def robot():
    return URDF.from_xml_string(xacro.process_file(XACRO).toxml())


def tf(origin):
    xyz = origin.xyz if origin and origin.xyz else [0, 0, 0]
    r, p, y = origin.rpy if origin and origin.rpy else [0, 0, 0]
    cr, sr, cp, sp, cy, sy = math.cos(r), math.sin(r), math.cos(p), math.sin(p), math.cos(y), math.sin(y)
    m = np.eye(4)
    m[:3, :3] = [[cy * cp, cy * sp * sr - sy * cr, cy * sp * cr + sy * sr],
                 [sy * cp, sy * sp * sr + cy * cr, sy * sp * cr - cy * sr],
                 [-sp, cp * sr, cp * cr]]
    m[:3, 3] = xyz
    return m


def chain(r, root, tip):
    m = np.eye(4)
    for name in r.get_chain(root, tip, links=False):
        m = m @ tf(r.joint_map[name].origin)
    return m


def test_has_robot_and_camera_frames():
    r = robot()
    moving = {j.name for j in r.joints if j.type != "fixed"}
    assert moving == set(JOINTS)
    links = {l.name for l in r.links}
    assert {"camera_link", "camera_color_optical_frame"} <= links


def test_mesh_paths_are_package_uris_and_exist():
    r = robot()
    robot_prefix = "package://jax_description/robot_v3/meshes/"
    n = 0
    for link in r.links:
        for el in list(link.visuals) + list(link.collisions):
            fn = getattr(el.geometry, "filename", None)
            if fn is None or fn.startswith("package://realsense2_description/"):
                continue
            assert fn.startswith(robot_prefix), fn
            assert os.path.isfile(os.path.join(SHARE, "robot_v3", "meshes", fn[len(robot_prefix):])), fn
            n += 1
    assert n >= 30   # 17 visual + 16 collision in robot_v3


def test_optical_axis_points_at_aim_point():
    m = chain(robot(), "base_link", "camera_color_optical_frame")
    origin, z = m[:3, 3], m[:3, 2]
    to_target = (TARGET_BASE - origin) / np.linalg.norm(TARGET_BASE - origin)
    assert math.degrees(math.acos(float(np.clip(z @ to_target, -1, 1)))) < 4.0


def test_shoulder_height():
    r = robot()
    child = r.joint_map["shoulder_pitch_to_shoulder_roll"].child   # parent is Holder, not base_link
    assert abs(chain(r, "base_link", child)[2, 3] - 1.2125) < 1e-6
