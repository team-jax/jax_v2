"""Plan 4 Task 5: chain state machine with a scripted policy and a fake world (no physics)."""
import math

import numpy as np
import pytest
from conftest import DEPLOY, URDF

from jax_policy.chain import PUSH_HOLD, PUSH_MOVE, Chain, ChainError, StepInput
from jax_policy.constants import ARM_IDS, DT, FINGER_IDS, LIMITS_V3_RAD
from jax_policy.kinematics import Kinematics
from jax_policy.raise_path import push_delta
from jax_policy.tables import Tables

TABLES = Tables.load(DEPLOY)
KIN = Kinematics(URDF)
CUBE = np.array([-0.285, 0.26, 0.760])
END_POSE_00 = np.radians([-24.13, 0, 1.33, 60.31, -5.33, 44.94, -8.84, -170.1])   # README 5.4 / 7.1


class ScriptedPolicy:
    """Lifts at full speed (a0 = -1), squeeze 1.2 N, half curl."""

    def __call__(self, obs):
        assert obs.shape == (45,) and np.all(np.isfinite(obs))
        a = np.zeros(11)
        a[0], a[8], a[10] = -1.0, 0.5, 0.5
        return a


class FakeWorld:
    """Pads: 0.5 N on the distal pad of a digit whose first joint closed > 4 deg from open.
    Cube: on the table until every digit touches, then follows the fingertip midpoint up."""

    def __init__(self, lose_cube_from_grasp=False, drop_in_return=False, cube=CUBE):
        self.q = None
        self.tip0 = None
        self.lose = lose_cube_from_grasp
        self.drop = drop_in_return
        self.cube0 = np.asarray(cube, float)
        self.stage = "raise"

    def pads(self):
        p = np.zeros(6)
        if self.q is not None:
            first = self.q[[7, 8, 12]]
            closed = first - np.radians([0, 0, -30]) > np.radians(4)
            p[3:][closed] = 0.5
        return p

    def cube(self):
        p = self.pads()
        if self.q is None or not np.all(p[3:] > 0) or (self.drop and self.stage == "return"):
            self.tip0 = None
            return self.cube0.copy()
        tip = KIN.fk(self.q).tip_mid
        if self.tip0 is None:
            self.tip0 = tip
        return self.cube0 + [0, 0, max(0.0, tip[2] - self.tip0[2])]

    def input(self, n, stage):
        self.stage = stage
        f = self.pads()
        cube = None if (self.lose and stage in ("grasp", "return")) else self.cube()
        return StepInput(stamp_s=n * DT, cube_pos=cube, pads_adc01=f / 5.0, pads_force_n=f)


def make_chain(cube=CUBE, **kw):
    return Chain(TABLES, KIN, ScriptedPolicy(), cube_pos=cube, cube_yaw_deg=0.0, **kw)


def run(chain, world, until, max_steps=3000):
    outs, stage = [], "raise"
    for n in range(max_steps):
        out = chain.step(world.input(n, stage))
        world.q, stage = out.q_cmd, out.stage
        outs.append(out)
        if until(out):
            break
    return outs


def test_raise_ends_at_reference_pose():
    outs = run(make_chain(), FakeWorld(), lambda o: o.stage == "push")
    assert outs[-2].stage == "settle" and abs(outs[-1].t - 8.65) < 1e-6
    assert np.allclose(outs[-2].q_cmd[list(ARM_IDS)], END_POSE_00, atol=np.radians(0.1)), \
        np.degrees(outs[-2].q_cmd[list(ARM_IDS)])


def test_push_end_pose():
    outs = run(make_chain(), FakeWorld(), lambda o: o.stage == "grasp")
    push = [o for o in outs if o.stage == "push"]
    assert (PUSH_MOVE, PUSH_HOLD) == (60, 15)          # 1.0 s move (README 7.3: 30; user decision 2026-11-27)
    assert len(push) == 75
    want = np.clip(END_POSE_00 + push_delta(TABLES, 0, 0), LIMITS_V3_RAD[list(ARM_IDS), 0], LIMITS_V3_RAD[list(ARM_IDS), 1])
    assert np.allclose(push[-1].q_cmd[list(ARM_IDS)], want, atol=np.radians(0.1))
    assert np.isclose(push[-1].q_cmd[12], math.radians(-30.0))      # thumb still open


def test_grasp_blend_starts_from_handover():
    outs = run(make_chain(), FakeWorld(), lambda o: o.stage == "grasp")
    assert np.allclose(outs[-1].q_cmd, outs[-2].q_cmd, atol=np.radians(0.5))
    assert np.isclose(outs[-1].q_cmd[9], outs[-2].q_cmd[9])          # RotationBody blends from -170.1 too


def test_full_chain_with_fake_world():
    outs = run(make_chain(), FakeWorld(), lambda o: o.stage in ("done", "failed"))
    o = outs[-1]
    assert o.stage == "done", (o.stage, o.reason, o.t)
    assert o.t < 20.0
    stages = [s for i, s in enumerate(x.stage for x in outs) if i == 0 or s != outs[i - 1].stage]
    assert stages == ["raise", "settle", "push", "grasp", "return", "done"]
    for k in ("arm_q_deg", "finger_q_deg", "hand_pos_m", "hand_quat_wxyz", "fingertip_mid_pos_m", "cube_pos_m",
              "cube_rise_m", "pad_N", "t_after_handover_s", "episode_t_s"):
        assert k in o.handover, k
    assert o.handover["cube_rise_m"] >= 0.04 and len(o.handover["arm_q_deg"]) == 8
    assert np.isclose(np.degrees(o.q_cmd[9]), -170.0)


def test_start_rejects_unreachable():
    with pytest.raises(ChainError, match="reach"):
        make_chain(cube=CUBE + [0.05, 0, 0])


def test_cube_lost_times_out():
    outs = run(make_chain(), FakeWorld(lose_cube_from_grasp=True), lambda o: o.stage in ("done", "failed"))
    o = outs[-1]
    grasp_t0 = next(x.t for x in outs if x.stage == "grasp")
    assert o.stage == "failed" and "lift" in o.reason, (o.stage, o.reason)
    assert abs(o.t - (grasp_t0 + 10.0)) < 2 * DT and o.missing_steps >= 590


def test_nan_input_raises():
    chain, world = make_chain(), FakeWorld()
    outs = run(chain, world, lambda o: o.stage == "grasp")
    bad = world.input(len(outs), "grasp")
    bad.pads_adc01 = np.full(6, np.nan)
    with pytest.raises(ChainError):
        chain.step(bad)
    assert all(np.all(np.isfinite(o.q_cmd)) for o in outs)


def test_step_after_done_holds():
    chain, world = make_chain(), FakeWorld()
    outs = run(chain, world, lambda o: o.stage == "done")
    for n in range(10):
        o = chain.step(world.input(len(outs) + n, "done"))
        assert o.stage == "done" and np.array_equal(o.q_cmd, outs[-1].q_cmd)


def test_output_within_limits():
    lim = LIMITS_V3_RAD.copy()
    lim[3, 1] = math.radians(61.0)                # elbow cap below the ~63 deg the raise passes through (ends at 60.3)
    outs = run(make_chain(limits_rad=lim), FakeWorld(), lambda o: o.stage in ("done", "failed"))
    for o in outs:
        assert np.all(o.q_cmd >= lim[:, 0] - 1e-12) and np.all(o.q_cmd <= lim[:, 1] + 1e-12)
    assert any(np.isclose(o.q_cmd[3], lim[3, 1]) for o in outs)                 # the cap was actually hit


# ---------------------------------------------------------------- final-review fixes
def test_cube_dropped_during_return_fails():
    """Final review #1: a drop during the return (most of the trained policy's failures, README 7.7) must end
    the chain, not leave it in "return" forever."""
    outs = run(make_chain(), FakeWorld(drop_in_return=True), lambda o: o.stage in ("done", "failed"))
    o = outs[-1]
    t_ret = next(x.t for x in outs if x.stage == "return")
    assert o.stage == "failed" and "return" in o.reason, (o.stage, o.reason, o.t)
    assert abs(o.t - (t_ret + 5.0)) < 2 * DT, (o.t, t_ret)


def test_motor_targets_rate_limited():
    """Final review #2: the trained motors could not move faster than 1 rad/s (README 5.3); at edge cubes the
    README push (30 steps) commanded up to ~3.5 rad/s. Motor targets change <= 1 rad/s * DT per step."""
    cube = CUBE + [-0.12, 0.16, 0.0]
    outs = run(make_chain(cube=cube), FakeWorld(cube=cube), lambda o: o.stage in ("done", "failed"))
    q = np.array([np.zeros(14)] + [o.q_cmd for o in outs])
    assert np.max(np.abs(np.diff(q, axis=0))) <= 1.0 * DT + 1e-9, np.max(np.abs(np.diff(q, axis=0))) / DT
    assert outs[-1].stage == "done", (outs[-1].stage, outs[-1].reason)


def test_push_stays_under_the_motor_limit_at_every_cell_centre():
    """The 60-step push (user decision 2026-11-27) keeps the smoothstep peak speed (1.5 x delta / move time) at or
    under 1 rad/s at the centres of the 164 cells /sim/reset random_cube samples from (max 0.95). The README 30-step
    push needed more at 38 of them (up to 1.89), and the 1 rad/s limit bent the hand path into the cube."""
    from jax_sim.cube import DX_RANGE, DY_RANGE
    gx, gy, valid = TABLES.mask["gx"], TABLES.mask["gy"], TABLES.mask["valid"]
    peaks = []
    for i in range(len(gx) - 1):
        for j in range(len(gy) - 1):
            if not (valid[i, j] and valid[i + 1, j] and valid[i, j + 1] and valid[i + 1, j + 1]):
                continue
            if (gx[i + 1] <= DX_RANGE[0] + 1e-6 or gx[i] >= DX_RANGE[1] - 1e-6
                    or gy[j + 1] <= DY_RANGE[0] + 1e-6 or gy[j] >= DY_RANGE[1] - 1e-6):
                continue
            d = push_delta(TABLES, (gx[i] + gx[i + 1]) / 2, (gy[j] + gy[j + 1]) / 2)
            peaks.append(1.5 * float(np.max(np.abs(d[:7]))) / (PUSH_MOVE * DT))
    assert len(peaks) == 164
    assert max(peaks) <= 1.0, max(peaks)
