"""jax_vision.tilt: conventions, the table plane from depth, and the JAX_XACRO_ARGS line (xacro -> frames -> same tilt)."""
import math
import os

import numpy as np
import pytest

from jax_vision import tilt

K = np.array([[608.0, 0.0, 325.0], [0.0, 608.0, 237.0], [0.0, 0.0, 1.0]])
W, H = 640, 480


def optical(roll, pitch, yaw):
    """base_link <- optical rotation of a camera body with this rpy (deg)."""
    return tilt.rpy_matrix(*(math.radians(v) for v in (roll, pitch, yaw))) @ tilt.R_BODY_OPT


def plane_depth(up, height, far=0.0):
    """(H, W) m: z-depth of the plane with this normal (optical axes) that the camera is `height` over; far fills
    the rays that miss it (0 = no value)."""
    u, v = np.meshgrid(np.arange(W, dtype=float), np.arange(H, dtype=float))
    den = -(up[0] * (u - K[0, 2]) / K[0, 0] + up[1] * (v - K[1, 2]) / K[1, 1] + up[2])
    z = np.where(den > 1e-6, height / np.maximum(den, 1e-6), 0.0)
    return np.where((z > 0) & (z < 5.0), z, far)


def to_mm(z):
    return np.round(z * 1000.0).astype(np.uint16)


@pytest.mark.parametrize("yaw", [0.0, -90.0, 137.0])
@pytest.mark.parametrize("roll,pitch", [(0.0, 0.0), (0.0, 55.0), (7.0, 65.0), (-12.0, 30.0), (3.0, -10.0)])
def test_pitch_roll_do_not_depend_on_yaw(roll, pitch, yaw):
    assert tilt.pitch_roll(tilt.up_of(optical(roll, pitch, yaw))) == pytest.approx((pitch, roll), abs=1e-9)


def test_pitch_is_down_and_roll_drops_the_right_side():
    assert tilt.pitch_roll([0.0, -1.0, 0.0]) == pytest.approx((0.0, 0.0))            # level: up = -y of the image
    assert tilt.pitch_roll([0.0, 0.0, -1.0])[0] == pytest.approx(90.0)               # straight down
    assert tilt.pitch_roll([-math.sin(0.1), -math.cos(0.1), 0.0])[1] == pytest.approx(math.degrees(0.1))   # up leans left


@pytest.mark.parametrize("roll,pitch", [(0.0, 55.0), (7.0, 65.0), (-4.0, 40.0)])
def test_table_plane_with_noise_and_things_on_it(roll, pitch):
    up = tilt.up_of(optical(roll, pitch, -90.0))
    z = plane_depth(up, 0.6)
    rng = np.random.default_rng(1)
    z = np.where(z > 0, z + rng.normal(0.0, 0.0015, z.shape), 0.0)
    z[100:200, 200:330] -= 0.08                                                       # a box on the table
    z[rng.random(z.shape) < 0.2] = 0.0                                                # holes
    p, why = tilt.table_plane(to_mm(np.maximum(z, 0)), K)
    assert p is not None, why
    assert tilt.angle_deg(p.normal, up) < 0.1
    assert p.height_m == pytest.approx(0.6, abs=0.002)
    assert tilt.pitch_roll(p.normal) == pytest.approx((pitch, roll), abs=0.1)
    assert p.over([0.0, 0.0, 0.0]) == pytest.approx(p.height_m)                        # the camera itself


def test_the_marker_picks_the_table_not_the_larger_wall():
    up = tilt.up_of(optical(0.0, 30.0, 0.0))
    table, wall_n = plane_depth(up, 0.4), optical(0.0, 30.0, 0.0).T @ np.array([-1.0, 0.0, 0.0])
    z = np.where(np.arange(H)[:, None] < 300, plane_depth(wall_n, 0.9), table)        # wall above row 300
    mm = to_mm(z)
    assert tilt.angle_deg(tilt.planes(mm, K)[0][0].normal, wall_n) < 0.5              # the wall is the largest
    ray = np.array([(320 - K[0, 2]) / K[0, 0], (420 - K[1, 2]) / K[1, 1], 1.0])
    cube_top = ray * (0.4 - 0.05) / -(up @ ray)                                       # 50 mm over the table
    p, why = tilt.table_plane(mm, K, cube_top)
    assert p is not None, why
    assert tilt.angle_deg(p.normal, up) < 0.2 and p.over(cube_top) == pytest.approx(0.05, abs=0.002)
    p, why = tilt.table_plane(mm, K, np.array([0.0, 0.0, 0.2]))                       # a marker on neither
    assert p is None and "no plane under the marker" in why


def test_no_plane():
    assert tilt.table_plane(np.zeros((H, W), np.uint16), K)[0] is None
    noise = np.random.default_rng(0).integers(300, 2900, (H, W)).astype(np.uint16)
    p, why = tilt.table_plane(noise, K)
    assert p is None and "no plane" in why


MOUNTS = [{}, {"camera_mount": "holder", "camera_pitch_deg": "62"},
          {"camera_mount": "custom", "camera_xyz": "0.05 -0.31 1.28", "camera_rpy": "0.07 0.82 -1.35"}]


@pytest.mark.parametrize("now", MOUNTS)
@pytest.mark.parametrize("roll,pitch", [(0.0, 55.0), (7.3, 64.5), (-5.0, 38.2)])
def test_the_printed_mount_line_gives_the_measured_tilt(now, roll, pitch):
    """JAX_XACRO_ARGS -> xacro -> base_link <- camera_color_optical_frame: the tilt that was measured, within 0.1 deg,
    at the current position and yaw."""
    from ament_index_python.packages import get_package_share_directory
    from jax_common import xacro_args
    from jax_sim.camera import OPTICAL_FRAME, model_frames
    path = os.path.join(get_package_share_directory("jax_description"), "urdf", "jax.urdf.xacro")
    screw = "camera_bottom_screw_frame"
    cur = model_frames(path, now, frames=(OPTICAL_FRAME, screw))
    up = tilt.up_of(optical(roll, pitch, 25.0))                                       # any yaw: not observable
    line = tilt.mount_args(cur[screw], cur[screw][:3, :3].T @ cur[OPTICAL_FRAME][:3, :3], up)
    new = model_frames(path, xacro_args.parse(line), frames=(OPTICAL_FRAME, screw))
    assert tilt.angle_deg(tilt.up_of(new[OPTICAL_FRAME][:3, :3]), up) < 0.1
    assert tilt.pitch_roll(tilt.up_of(new[OPTICAL_FRAME][:3, :3])) == pytest.approx((pitch, roll), abs=0.1)
    assert new[screw][:3, 3] == pytest.approx(cur[screw][:3, 3], abs=1e-5)
    yaw = [math.atan2(T[screw][1, 0], T[screw][0, 0]) for T in (cur, new)]
    assert math.degrees(yaw[1] - yaw[0]) == pytest.approx(0.0, abs=0.01)
