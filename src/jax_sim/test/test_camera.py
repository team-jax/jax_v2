"""RealSense D435-like RGB-D camera (848x480, fx=fy=615), pose from jax_description. Headless (EGL)."""
import math
import os
import time

import cv2
import numpy as np
import pytest
from ament_index_python.packages import get_package_share_directory

from jax_sim.camera import CX, CY, FX, HEIGHT, WIDTH, SimCamera, optical_pose_world
from jax_sim.world import World

SHARE = get_package_share_directory("jax_description")
XACRO = os.path.join(SHARE, "urdf", "jax.urdf.xacro")
AIM = np.array([-0.3189, 0.2198, 0.76])    # jax_description provisional aim point
TOP_CENTER = np.array([-0.285, 0.26, 0.785])


@pytest.fixture(scope="module")
def setup():
    from jax_common.joints import JointTable
    table = JointTable.load(os.path.join(os.path.dirname(__file__), "..", "..", "jax_common", "config", "joints.yaml"))
    w = World.build(os.path.join(SHARE, "robot_v3"), table)
    pos, R = optical_pose_world(XACRO)
    return w, SimCamera(w, pos, R), pos, R


def test_pose_from_description(setup):
    _, _, pos, R = setup
    v = (AIM - pos) / np.linalg.norm(AIM - pos)
    assert math.degrees(math.acos(float(np.clip(R[:, 2] @ v, -1, 1)))) < 4.0


def test_cube_range_in_view(setup):
    _, cam, _, _ = setup
    for dx in (-0.14, 0.02):
        for dy in (-0.28, 0.28):
            c = np.array([-0.285 + dx, 0.26 + dy])
            for ox in (-0.025, 0.025):
                for oy in (-0.025, 0.025):
                    for z in (0.735, 0.785):
                        u, v, d = cam.project(np.array([c[0] + ox, c[1] + oy, z]))
                        assert d > 0 and 0 <= u < WIDTH and 0 <= v < HEIGHT, (dx, dy, u, v)


def test_depth_at_cube_top_center(setup):
    w, cam, _, _ = setup
    w.place_cube(-0.285, 0.26, 0.0)
    rgb, depth = cam.render()
    assert rgb.shape == (HEIGHT, WIDTH, 3) and rgb.dtype == np.uint8
    assert depth.shape == (HEIGHT, WIDTH) and depth.dtype == np.uint16
    u, v, z = cam.project(TOP_CENTER)
    assert abs(int(depth[int(round(v)), int(round(u))]) - z * 1000) <= 5


def test_depth_values_in_range_or_zero(setup):
    _, cam, _, _ = setup
    _, depth = cam.render()
    nz = depth[depth > 0]
    assert nz.size > 0 and nz.min() >= 200 and nz.max() <= 3000


def test_aruco_detected_at_reference(setup):
    w, cam, _, _ = setup
    w.place_cube(-0.285, 0.26, math.radians(20))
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
    w.place_cube(-0.285, 0.26, math.radians(20))
    cam = SimCamera(w, *optical_pose_world(XACRO))
    rgb, _ = cam.render()
    d = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50)
    corners, ids, _ = cv2.aruco.detectMarkers(cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY), d,
                                              parameters=cv2.aruco.DetectorParameters_create())
    assert ids is not None and 0 in ids.flatten()


def test_reach_cells_mostly_visible(setup):
    """Line of sight camera -> cube top for every reachable cell (reach_mask_v65). With the provisional
    CAMERA.md mount the stand's top bar (Holder) hides 7 of 232 near cells (dy -0.26..-0.30);
    this pins that so a pose change that hides more is noticed (docs/TODO.md #3)."""
    import mujoco
    w, _, pos, _ = setup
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
            mujoco.mj_ray(w.model, w.data, pos, v / np.linalg.norm(v), None, 1, -1, gid)
            hidden += w.model.geom(gid[0]).name not in ("cube_box", "cube_marker")
    assert total == 232
    assert hidden <= 7, hidden
