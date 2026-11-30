"""Another table height: the hand is moved, the model sees the trained one (jax_policy.table_shift)."""
import math
import os

import numpy as np
import pytest
from conftest import DEPLOY, REPO, URDF

from jax_policy.chain import Chain, ChainError, StepInput
from jax_policy.constants import CUBE_REF_XY, D_SPEC, DT, JOINTS, LIMITS_V3_RAD
from jax_policy.kinematics import Kinematics
from jax_policy.policy import OnnxPolicy
from jax_policy.table_shift import D_MAX_M, D_MIN_M, HandShift, ShiftedChain
from jax_policy.tables import Tables

Z = 0.760                                                # cube centre on the trained table (document frame)
REAL_LIMITS = LIMITS_V3_RAD[:7].copy()                   # this robot's calibrated wrist servos (preset.json 2026-11-29)
REAL_LIMITS[5] = np.radians([-90.0, 65.0])
REAL_LIMITS[6] = np.radians([-90.0, 90.0])


def chain(dx=-0.08, dy=0.0):
    c0 = np.array([CUBE_REF_XY[0] + dx, CUBE_REF_XY[1] + dy, Z])
    return Chain(Tables.load(DEPLOY), Kinematics(URDF), OnnxPolicy(os.path.join(DEPLOY, "grasp_lift_25550.onnx")),
                 cube_pos=c0, cube_yaw_deg=0.0), c0


@pytest.mark.parametrize("dz", [-0.02, 0.03, 0.05])
def test_hand_moves_by_dz_and_keeps_its_orientation(dz):
    kin = Kinematics(URDF)
    q = np.zeros(14)
    q[:7] = np.radians([-16.8, 0.0, 1.5, 58.5, -5.4, 39.5, 3.7])
    s = HandShift(kin, REAL_LIMITS)
    for _ in range(60):
        q7 = s.solve(q, dz)
    r = q.copy()
    r[:7] = q7
    a, b = kin.fk(q), kin.fk(r)
    assert np.allclose(b.hand_pos - a.hand_pos, [0, 0, dz], atol=5e-4)
    assert math.degrees(np.arccos((np.trace(a.hand_R.T @ b.hand_R) - 1) / 2)) < 0.5
    assert np.all(q7 >= REAL_LIMITS[:, 0] - 1e-9) and np.all(q7 <= REAL_LIMITS[:, 1] + 1e-9)


@pytest.mark.parametrize("d", [0.4225, 0.4525, 0.4925])
def test_targets_follow_and_start_and_end_as_the_chain(d):
    c, c0 = chain()
    s, dz = ShiftedChain(c, d, REAL_LIMITS), D_SPEC - d
    prev = np.zeros(14)
    for n in range(int(11.0 / DT)):
        o = s.step(StepInput(n * DT, c0 + [0, 0, dz], np.zeros(6), np.zeros(6)))
        assert np.max(np.abs(o.q_cmd - prev)) <= DT + 1e-9          # 1 rad/s, as the chain's own
        prev = o.q_cmd.copy()
        if n == 0:
            assert np.max(np.abs(o.q_cmd)) < 0.02                   # hanging
        if o.stage == "settle":
            a, b = c.kin.fk(np.r_[s.raw - s.shift.offset, o.q_cmd[7:]]), c.kin.fk(o.q_cmd)
            assert abs(b.hand_pos[2] - a.hand_pos[2] - dz) < 2e-3
    assert np.allclose(c.track.pos, c0) and np.allclose(s.track.pos, c0 + [0, 0, dz])      # the model sees the trained table


def test_trained_height_changes_nothing():
    (c1, c0), (c2, _) = chain(), chain()
    s = ShiftedChain(c2, D_SPEC)
    for n in range(int(10.0 / DT)):
        inp = StepInput(n * DT, c0.copy(), np.zeros(6), np.zeros(6))
        assert np.allclose(c1.step(inp).q_cmd, s.step(inp).q_cmd, atol=1e-9)


def test_a_cell_the_arm_cannot_reach_is_refused_before_moving():
    c, _ = chain(-0.14, 0.06)
    with pytest.raises(ChainError, match="short of the cube"):
        ShiftedChain(c, 0.5125, REAL_LIMITS)


def test_range():
    assert (D_MIN_M, D_MAX_M) == (0.4225, 0.5125)


@pytest.mark.parametrize("d,dx,dy", [(0.4225, -0.08, 0.0), (0.4425, 0.0, 0.0), (0.4925, -0.06, 0.0), (0.5025, 0.0, 0.0)])
def test_grasps_at_other_table_heights_in_mujoco(d, dx, dy):
    from jax_common.joints import JointTable
    from jax_common.pressure import force_to_adc10
    from jax_sim.world import TIMESTEP, World, WorldParams
    w = World.build(os.path.join(REPO, "models", "robot_v3"),
                    JointTable.load(os.path.join(REPO, "src", "jax_common", "config", "joints.yaml")),
                    WorldParams(table_d_m=d))
    w.place_cube(CUBE_REF_XY[0] + dx, CUBE_REF_XY[1] + dy, 0.0)
    w.settle(1.0)
    w.data.time = 0.0
    c0, _ = w.cube_pose()
    assert abs(c0[2] - (Z + D_SPEC - d)) < 2e-3
    c = Chain(Tables.load(DEPLOY), Kinematics(URDF), OnnxPolicy(os.path.join(DEPLOY, "grasp_lift_25550.onnx")),
              cube_pos=c0 - [0, 0, D_SPEC - d], cube_yaw_deg=0.0)
    s = ShiftedChain(c, d, REAL_LIMITS)
    q = w.q()
    slew = {j: q[j] for j in JOINTS[:4]}
    for n in range(int(25.0 / DT)):
        pads = np.array(w.pad_forces())
        p, _ = w.cube_pose()
        o = s.step(StepInput(n * DT, p.copy(), np.array([force_to_adc10(f) / 1023 for f in pads]), pads))
        if o.stage in ("done", "failed"):
            break
        t = {j: float(v) for j, v in zip(JOINTS, o.q_cmd)}
        w.set_targets({j: v for j, v in t.items() if j not in slew})
        while w.data.time < (n + 1) * DT - 1e-9:
            for j in slew:
                slew[j] += max(-TIMESTEP, min(TIMESTEP, t[j] - slew[j]))
            w.set_targets(slew)
            w.step()
    assert o.stage == "done", o.reason
    assert w.cube_pose()[0][2] - c0[2] >= 0.04


def test_the_twists_stay_near_the_push_end_while_lifting():
    """Real robot 2026-11-30: holding the last degrees of the hand's orientation with the wrist nearly straight swung the
    forearm and hand twist servos 89 deg apart and back during a lift."""
    kin, s = Kinematics(URDF), None
    s = HandShift(kin, REAL_LIMITS)
    s.twist = (math.radians(-9.0), math.radians(8.0))
    q = np.zeros(14)
    for wrist in np.linspace(30.0, -10.0, 120):                  # the wrist goes through straight, as in that lift
        q[:7] = np.radians([-7.0, 0.0, 7.0, 49.0 + (30.0 - wrist) * 1.1, -9.0, wrist, 8.0])
        q7 = s.solve(q, 0.01)
        assert abs(q7[4] - s.twist[0]) <= math.radians(30.5) and abs(q7[6] - s.twist[1]) <= math.radians(30.5)
    r = q.copy()
    r[:7] = q7
    assert np.linalg.norm(kin.fk(r).hand_pos - kin.fk(q).hand_pos - [0, 0, 0.01]) < 0.004
