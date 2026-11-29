"""jax_description: robot_v3 (holder joint turns with the camera), robot_v4 neck and head, RealSense D415 in the head."""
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
    n = {"robot_v3": 0, "robot_v4": 0}
    for link in r.links:
        for el in list(link.visuals) + list(link.collisions):
            fn = getattr(el.geometry, "filename", None)
            if fn is None or fn.startswith("package://realsense2_description/"):
                continue
            model = fn.split("/")[3]
            prefix = f"package://jax_description/{model}/meshes/"
            assert model in n and fn.startswith(prefix), fn
            assert os.path.isfile(os.path.join(SHARE, model, "meshes", fn[len(prefix):])), fn
            n[model] += 1
    assert n["robot_v3"] >= 30   # 17 visual + 16 collision in robot_v3
    assert n["robot_v4"] == 8    # neck and head: 4 visual + 4 collision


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


def test_holder_is_drawn_only_with_the_holder_mount():
    """The real robot has no camera holder (user, 2026-11-29): robot_v3's Holder link keeps its frame but no geometry,
    except with camera_mount holder."""
    for args, n in (({}, 0), ({"camera_mount": "custom"}, 0), ({"camera_mount": "holder"}, 1)):
        link = robot(**args).link_map["Holder"]
        assert (len(link.visuals), len(link.collisions)) == (n, n), args


def test_neck_and_head_are_fixed_and_the_arm_stays_v3():
    """Only robot_v4's neck and head are taken: fixed links under base_link; its arm would turn AK45_2 the other way."""
    r = robot()
    for link in ("Neck_base_1_1", "Neck_base_2_1", "NECK", "Head_1"):
        assert all(r.joint_map[j].type == "fixed" for j in r.get_chain("base_link", link, links=False)), link
    v4_arm = {"Shoulder_Pitch_3", "Shoulder_Roll_3", "Shoulder_Yaw_3", "Upper_Arm_3", "Under_Arm_3", "Wrist_Pitch_3",
              "Wrist_yaw_3", "MG996R_3", "RotationBody_3"}
    assert not v4_arm & set(r.link_map)
    roll = r.joint_map["shoulder_roll_to_shoulder_yaw"]
    assert (round(math.degrees(roll.limit.lower)), round(math.degrees(roll.limit.upper))) == (0, 50)


def test_default_is_the_head_pocket():
    """Default: the D415 in the eye-slot pocket of robot_v4's Head_1 (mesh pocket, not a link in the upstream URDF)."""
    r = robot()
    assert r.joint_map["camera_joint"].parent == "Head_1" and "camera_holder_tilt" not in r.link_map
    T = chain(r, "base_link", "camera_color_optical_frame")
    z = T[:3, 2]
    assert abs(math.degrees(math.asin(-z[2])) - 65.0) < 1e-3 and z[1] < 0                 # 65 deg down, to the table
    assert abs(math.degrees(math.atan2(-z[0], -z[1])) - 2.37887) < 1e-2                   # robot_v4's head yaw
    assert abs(math.degrees(math.asin(-T[2, 0]))) < 1e-3                                  # no roll: image x horizontal
    screw = chain(r, "base_link", "camera_bottom_screw_frame")
    assert np.allclose(screw[:3, 3], [-0.01039, -0.124538, 1.333466], atol=1e-5)          # pocket measured on the mesh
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
