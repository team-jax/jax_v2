"""Plan 4 Task 3: 45-input observation (README 8.1) and the ONNX policy (README 2, 8.2)."""
import os

import numpy as np
from conftest import DEPLOY

from jax_policy.obs import CubeTrack, build_obs
from jax_policy.policy import ActionFilter, OnnxPolicy

GOLDEN = os.path.join(DEPLOY, "grasp_lift_25550_golden.npz")
ONNX = os.path.join(DEPLOY, "grasp_lift_25550.onnx")
Z14, Z3, Z6 = np.zeros(14), np.zeros(3), np.zeros(6)
CUBE0 = np.array([-0.285, 0.26, 0.760])


def test_onnx_matches_torchscript_golden():
    g, p = np.load(GOLDEN), OnnxPolicy(ONNX)
    for o, a in zip(g["obs"], g["act"]):
        assert np.max(np.abs(p(o) - a)) < 5e-4    # README 2: ONNX vs TorchScript 1.2e-4


def test_action_filter():
    f = ActionFilter()
    assert np.allclose(f.step(np.full(11, 3.0)), 0.25) and np.allclose(f.step(np.full(11, 1.0)), 0.4375)
    f.reset()
    assert np.allclose(f.step(np.full(11, -1.0)), -0.25)


def test_obs_cube_reference_on_table():          # README 8.1: (-0.26, -0.40, 0.460)
    o = build_obs(Z14, Z14, CUBE0, Z3, Z3, Z6, 0.0)
    assert o.shape == (45,) and o.dtype == np.float32
    assert np.allclose(o[28:31], [-0.26, -0.40, 0.460], atol=1e-6)


def test_obs_joint_normalization():
    q = np.zeros(14)
    q[1], q[3] = np.radians(45), np.radians(-105)
    o = build_obs(q, q, CUBE0, Z3, Z3, Z6, 0.0)
    assert abs(o[1] - 1.0) < 1e-6 and abs(o[3] + 1.0) < 1e-6
    assert o[9] == np.float32(-0.7222) and o[23] == 0.0


def test_obs_rates_and_clip():
    q0, q1 = np.zeros(14), np.zeros(14)
    q1[0] = 0.5                                   # 0.5 rad in one step -> 30 rad/s * 0.2 = 6 -> clipped to 5
    o = build_obs(q1, q0, CUBE0, Z3, Z3, Z6, 0.0)
    assert o[14] == 5.0


def test_obs_yaw():                               # README 8.1: +30 deg at (0, 0) -> 0.866, -0.5
    o = build_obs(Z14, Z14, CUBE0, Z3, Z3, Z6, np.radians(30))
    assert np.allclose(o[43:45], [0.866025, -0.5], atol=1e-5)


def test_obs_tip_offset_base_frame():            # world +x -> base +y; world +y -> base -x
    o = build_obs(Z14, Z14, CUBE0, Z3, CUBE0 - [0.01, 0.02, 0.03], Z6, 0.0)
    assert np.allclose(o[34:37], [-0.02, 0.01, 0.03], atol=1e-6)


def test_obs_cube_velocity_and_pads():
    o = build_obs(Z14, Z14, CUBE0, np.array([0.1, 0.2, 0.3]), Z3, np.arange(6) / 10, 0.0)
    assert np.allclose(o[31:34], [-0.2, 0.1, 0.3], atol=1e-6) and np.allclose(o[37:43], np.arange(6) / 10)


def test_cube_track():
    c = CubeTrack()
    c.update(0.0, np.array([0, 0, 0.76]))
    c.update(0.1, np.array([0, 0, 0.77]))
    assert np.allclose(c.vel, [0, 0, 0.1])
    c.update(0.2, None)
    assert np.allclose(c.pos, [0, 0, 0.77]) and np.allclose(c.vel, 0) and c.missing_steps == 1
    c.update(0.3, np.array([0, 0, 0.78]))
    assert c.missing_steps == 0
