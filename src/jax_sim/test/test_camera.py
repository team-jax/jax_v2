"""RealSense D415-like RGB-D camera (848x480, fx=fy=616.9), pose from jax_description. Headless (EGL)."""
import math
import os
import time

import cv2
import numpy as np
import pytest
from ament_index_python.packages import get_package_share_directory

from jax_sim.camera import (CX, CY, FX, HEIGHT, OPTICAL_FRAME, WIDTH, SimCamera, depth_fov_mask, model_frames,
                            mount_args, optical_pose_world)
from jax_sim.world import World

SHARE = get_package_share_directory("jax_description")
XACRO = os.path.join(SHARE, "urdf", "jax.urdf.xacro")
# default pose: the D415 in robot_v4's head, 65 deg down, 2.379 deg (the head's yaw) off world -x (the table)
_P, _Y = math.radians(65), math.radians(2.37887)
AXIS = np.array([-math.cos(_P) * math.cos(_Y), math.cos(_P) * math.sin(_Y), -math.sin(_P)])
CUBE_XY = (-0.395, 0.17)        # reach cell (dx -0.11, dy -0.09): valid at all 7 yaws at the default pose
                                # (scripts/camera_coverage.py; also with the D455 at its holder poses)
TOP_CENTER = np.array([*CUBE_XY, 0.785])


@pytest.fixture(scope="module")
def setup():
    from jax_common.joints import JointTable
    table = JointTable.load(os.path.join(os.path.dirname(__file__), "..", "..", "jax_common", "config", "joints.yaml"))
    w = World.build(os.path.join(SHARE, "robot_v3"), table)
    pos, R = optical_pose_world(XACRO)
    return w, SimCamera(w, pos, R), pos, R


def test_pose_from_description(setup):
    _, _, _, R = setup
    assert math.degrees(math.acos(float(np.clip(R[:, 2] @ AXIS, -1, 1)))) < 0.5


def test_base_pose_reads_back_the_model_frame(setup):
    """SimCamera.base_pose (published on /sim/status) = base_link <- camera_color_optical_frame of the model."""
    _, cam, _, _ = setup
    T = model_frames(XACRO, frames=(OPTICAL_FRAME,))[OPTICAL_FRAME]
    pos, R = cam.base_pose()
    assert np.allclose(pos, T[:3, 3], atol=1e-9) and np.allclose(R, T[:3, :3], atol=1e-9)


def test_mount_args_env_then_parameters():
    """JAX_XACRO_ARGS is the base (the stack's setting); a set sim_node parameter goes on top and is reported when it
    differs from the env; malformed env text is refused."""
    env = {"JAX_XACRO_ARGS": "camera_mount:=holder camera_pitch_deg:=55"}
    unset = {"camera_mount": "", "camera_pitch_deg": "", "camera_xyz": None}
    assert mount_args(unset, env) == ({"camera_mount": "holder", "camera_pitch_deg": "55"}, [])
    assert mount_args(unset, {}) == ({}, [])
    assert mount_args({"camera_pitch_deg": 60, "camera_mount": "holder"}, env) == (
        {"camera_mount": "holder", "camera_pitch_deg": "60"}, ["camera_pitch_deg"])
    assert mount_args({"camera_xyz": [0.1, -0.2, 1.3]}, {})[0] == {"camera_xyz": "0.1 -0.2 1.3"}
    with pytest.raises(ValueError):
        mount_args({}, {"JAX_XACRO_ARGS": "camera_mount=holder"})


def test_wrong_camera_parent_names_the_link():
    with pytest.raises(ValueError, match="'Head_3'.*'Head_1'"):
        model_frames(XACRO, {"camera_parent": "Head_3"}, frames=(OPTICAL_FRAME,))


def test_d415_view_and_depth_fov():
    """69 deg colour HFOV; the 65 x 40 deg depth FOV leaves ~31 px without depth at the left / right edges and
    ~16 px at the top / bottom (D415: RealSense comparison table, docs/ARCHITECTURE.md §5.3)."""
    assert abs(math.degrees(2 * math.atan(CX / FX)) - 69.0) < 0.01
    m = depth_fov_mask()
    cols, rows = np.where(m.any(axis=0))[0], np.where(m.any(axis=1))[0]
    assert (cols[0], WIDTH - 1 - cols[-1]) == (31, 30) and (rows[0], HEIGHT - 1 - rows[-1]) == (16, 15)


def test_depth_at_cube_top_center(setup):
    w, cam, _, _ = setup
    w.place_cube(*CUBE_XY, 0.0)
    rgb, depth = cam.render()
    assert rgb.shape == (HEIGHT, WIDTH, 3) and rgb.dtype == np.uint8
    assert depth.shape == (HEIGHT, WIDTH) and depth.dtype == np.uint16
    u, v, z = cam.project(TOP_CENTER)
    assert abs(int(depth[int(round(v)), int(round(u))]) - z * 1000) <= 5


def test_depth_values_in_range_or_zero(setup):
    _, cam, _, _ = setup
    _, depth = cam.render()
    nz = depth[depth > 0]
    assert nz.size > 0 and nz.min() >= 298 and nz.max() <= 3000    # D415 Min-Z 0.298 m at 848x480


def test_aruco_detected_at_reference(setup):
    w, cam, _, _ = setup
    w.place_cube(*CUBE_XY, math.radians(20))
    rgb, _ = cam.render()
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    d = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50)
    corners, ids, _ = cv2.aruco.detectMarkers(gray, d, parameters=cv2.aruco.DetectorParameters_create())
    assert ids is not None and 0 in ids.flatten()
    k = list(ids.flatten()).index(0)
    u, v, _ = cam.project(TOP_CENTER)
    assert np.linalg.norm(corners[k][0].mean(axis=0) - [u, v]) < 3.0


def test_render_rate(setup):
    _, cam, _, _ = setup
    t = time.monotonic()
    for _ in range(30):
        cam.render()
    # loose bound: llvmpipe shares the CPU with whatever else runs (e.g. a live sim with viewer)
    assert time.monotonic() - t < 3.0


def test_first_render_uses_camera_pose():
    """Rendering right after construction (no world step in between) must already use the pose."""
    from jax_common.joints import JointTable
    table = JointTable.load(os.path.join(os.path.dirname(__file__), "..", "..", "jax_common", "config", "joints.yaml"))
    w = World.build(os.path.join(SHARE, "robot_v3"), table)
    w.place_cube(*CUBE_XY, math.radians(20))
    cam = SimCamera(w, *optical_pose_world(XACRO))
    rgb, _ = cam.render()
    d = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50)
    corners, ids, _ = cv2.aruco.detectMarkers(cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY), d,
                                              parameters=cv2.aruco.DetectorParameters_create())
    assert ids is not None and 0 in ids.flatten()


def test_reach_cells_mostly_visible(setup):
    """Line of sight camera -> cube top for every reachable cell (reach_mask_v65), through what the camera renders
    (geom groups 0-2: not the holder's bounding box). Occlusion only; which cells are in the image, per mount
    setting, is scripts/camera_coverage.py's job. The old CAMERA.md mount behind the stand's top bar hid 7 of 232
    near cells; nothing hides any from the holder mount (docs/TODO.md #3)."""
    import mujoco
    w, _, pos, _ = setup
    RENDERED_GROUPS = np.array([1, 1, 1, 0, 0, 0], np.uint8)        # MuJoCo's default visible geom groups
    mask = np.load(os.path.join(os.path.dirname(__file__), "..", "..", "..", "models", "deploy", "reach_mask_v65.npz"))
    gid = np.array([-1], np.int32)
    hidden = total = 0
    for i, gx in enumerate(mask["gx"]):
        for j, gy in enumerate(mask["gy"]):
            if not mask["valid"][i, j]:
                continue
            total += 1
            w.place_cube(-0.285 + gx, 0.26 + gy, 0.0)
            v = np.array([-0.285 + gx, 0.26 + gy, 0.785]) - pos
            mujoco.mj_ray(w.model, w.data, pos, v / np.linalg.norm(v), RENDERED_GROUPS, 1, -1, gid)
            hidden += w.model.geom(gid[0]).name not in ("cube_box", "cube_marker")
    assert total == 232
    assert hidden == 0, hidden


def test_the_head_does_not_block_the_default_camera():
    """The D415 sits in the head's pocket: the simulator draws the head, and no pixel of the default view may be head.
    Control: turned round (toward +y, up) the same camera sees the head."""
    import mujoco
    from jax_common.joints import JointTable
    from jax_sim import head
    table = JointTable.load(os.path.join(os.path.dirname(__file__), "..", "..", "jax_common", "config", "joints.yaml"))
    frames = model_frames(XACRO, frames=(OPTICAL_FRAME,) + head.LINKS)
    w = World.build(os.path.join(SHARE, "robot_v3"), table, head=head.parts(SHARE, frames))
    ids = {w.model.geom(f"head_{n}").id for n in head.LINKS}
    pos, R = optical_pose_world(XACRO)

    def head_pixels(rot):
        cam = SimCamera(w, pos, rot)
        r = mujoco.Renderer(w.model, HEIGHT, WIDTH)
        r.enable_segmentation_rendering()
        r.update_scene(w.data, camera="rgbd")
        seg = r.render()
        r.close()
        hit = np.isin(seg[:, :, 0], list(ids)) & (seg[:, :, 1] == int(mujoco.mjtObj.mjOBJ_GEOM))
        del cam
        return float(hit.mean())
    assert head_pixels(R) == 0.0
    assert head_pixels(R @ np.diag([-1.0, 1.0, -1.0])) > 0.5              # looking the other way: into the head
