"""jax_description: robot_v3 (holder joint turns with the camera) + RealSense D415 (placeholder pose, TODO #3)."""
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
HOLDER_PIVOT = np.array([0.005, -0.089, 1.262])     # holder tilt axis (base x) through this point, Holder_1.dae


def robot(**args):
    return URDF.from_xml_string(xacro.process_file(XACRO, mappings={k: str(v) for k, v in args.items()}).toxml())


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


def test_camera_on_holder_follows_pitch():
    """camera_mount holder: optical axis toward base -y (the table; yaw is fixed), pitch below horizontal from the arg
    (default 45); the Holder link turns with it about the pivot, so the camera keeps its place on the plate."""
    on_plate = None
    for args, pitch in (({}, 45.0), ({"camera_pitch_deg": 65}, 65.0), ({"camera_pitch_deg": 75}, 75.0)):
        r = robot(camera_mount="holder", **args)
        z = chain(r, "base_link", "camera_color_optical_frame")[:3, 2]
        assert abs(z[0]) < 1e-9 and z[1] < 0, z
        assert abs(math.degrees(math.asin(-z[2])) - pitch) < 1e-6, z
        assert np.allclose(chain(r, "base_link", "camera_holder_tilt")[:3, 3], HOLDER_PIVOT)
        holder_to_camera = np.linalg.inv(chain(r, "base_link", "Holder")) @ chain(r, "base_link", "camera_link")
        on_plate = holder_to_camera if on_plate is None else on_plate
        assert np.allclose(holder_to_camera, on_plate, atol=1e-9), args
    exported = robot(camera_mount="holder").joint_map["base_link_to_holder"].origin
    assert np.allclose(exported.xyz, [-0.2, -0.04, 1.232]) and np.allclose(exported.rpy, [1.570796, 0, 0])


def test_default_is_the_placeholder_pose():
    """Default (camera_mount custom, until the head URDF exists): a head 0.09 m up a neck tilted 25 deg toward the
    table from the top of the shoulder housing, optical axis 55 deg below horizontal facing base -y, on base_link; the
    holder itself stays as exported."""
    r = robot()
    assert r.joint_map["camera_joint"].parent == "base_link" and "camera_holder_tilt" not in r.link_map
    neck_top = np.array([-0.2374901, 0.0023918, 1.2500])         # Shoulder_Roll mesh top (camera_coverage.neck_pivot)
    t = math.radians(25)
    head = neck_top + 0.09 * np.array([0, -math.sin(t), math.cos(t)])
    assert np.allclose(r.joint_map["camera_joint"].origin.xyz, head, atol=1e-6)
    z = chain(r, "base_link", "camera_color_optical_frame")[:3, 2]
    assert abs(z[0]) < 1e-6 and z[1] < 0 and abs(math.degrees(math.asin(-z[2])) - 55.0) < 1e-5, z
    assert np.allclose(r.joint_map["base_link_to_holder"].origin.rpy, [1.570796, 0, 0])


def test_custom_camera_mount():
    """camera_mount custom (the later head mount): the D415 origin at camera_xyz / camera_rpy in camera_parent; the
    holder stays as robot_v3 exports it."""
    r = robot(camera_mount="custom", camera_parent="Holder", camera_xyz="0.01 0.02 0.03", camera_rpy="0.1 0.2 0.3")
    j = r.joint_map["camera_joint"]
    assert j.parent == "Holder"
    assert np.allclose(j.origin.xyz, [0.01, 0.02, 0.03]) and np.allclose(j.origin.rpy, [0.1, 0.2, 0.3])
    assert np.allclose(r.joint_map["base_link_to_holder"].origin.rpy, [1.570796, 0, 0])
    assert "camera_holder_tilt" not in r.link_map


def test_shoulder_height():
    r = robot()
    child = r.joint_map["shoulder_pitch_to_shoulder_roll"].child   # parent is Holder, not base_link
    assert abs(chain(r, "base_link", child)[2, 3] - 1.2125) < 1e-6


def test_xacro_args_list_matches_the_model():
    """jax_common.xacro_args.ARGS (what JAX_XACRO_ARGS may name) = the arguments jax.urdf.xacro declares."""
    import re
    from jax_common import xacro_args
    with open(XACRO) as f:
        declared = re.findall(r'<xacro:arg\s+name="(\w+)"', f.read())
    assert sorted(declared) == sorted(xacro_args.ARGS)
