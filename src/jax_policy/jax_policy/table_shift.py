"""Another table height (user decision 2026-11-29): the chain always works as if the shoulder axis were 47.25 cm over the
table (what the model was trained on); the HAND is then moved up / down by the difference, orientation kept.

ShiftedChain wraps Chain: the measured cube goes in lowered by the shift, the 7 arm joints come out re-solved for the
shifted hand (HandShift). The shift is blended in during the raise and out during the return, so the hanging pose and the
L pose are the chain's own. Reach is the only limit: 1 cm under the trained height the farthest cells are out of reach, 4 cm under it half of them.
"""
import math
from types import SimpleNamespace

import numpy as np
import pinocchio as pin

from jax_policy.chain import MOTOR_RATE_RAD_S, ChainError
from jax_policy.constants import ARM_IDS, DT, D_SPEC, LIMITS_V3_RAD
from jax_policy.curves import smoothstep
from jax_policy.raise_path import p_geo

D_MIN_M, D_MAX_M = 0.4225, 0.5125    # shoulder axis -> table top: +5 / -4 cm around 47.25 (sim, 2026-11-29)
T_BENT_S = 5.0                       # README 7.1: from this knot on the elbow is well bent (one clear arm solution)
RAMP_IN_HIGH_S = (1.0, 4.0)          # a higher table: the hand must be higher before it is over the table's edge. The
                                     # arm is still nearly straight then (the elbow could bend either way), so the joint
                                     # offsets of the T_BENT_S pose are blended in, not solved
RAMP_IN_LOW_S = (5.0, 8.0)           # a lower one: go down only once over the table
REACH_ERROR_M = 0.003                # the hand must come this near to where the push should end
RAMP_OUT_S = 3.5                     # from the return start (the L pose is reached after 2.5 s, the time limit is 5 s)
POS_SIGMA_M, ROT_SIGMA_RAD, ANCHOR_SIGMA_RAD = 0.0005, 0.005, 1.0
ITERATIONS = 8
MAX_STEP_RAD = 0.15
WRIST_RATE = 0.7                     # of MOTOR_RATE_RAD_S for joints 4, 5, 6 (the wrist servos): easy on them
TWIST_JOINTS = (4, 6)                # forearm twist and hand twist: one axis when the wrist is straight
TWIST_MAX_RAD = math.radians(30.0)   # from the push end on they stay this near to where they were there: holding the hand's
                                     # last 2-3 deg of orientation swung them 89 deg one way and back during a lift (real
                                     # robot 2026-11-30, just before the hand twist servo failed)
TRUST_RAD = 0.02                     # an offset changes at most this much per control step: follow, never jump


def _residual(kin, q, pd, Rd, anchor, rot_sigma):
    f = kin.fk(q)
    return np.concatenate(((pd - f.hand_pos) / POS_SIGMA_M, pin.log3(Rd @ f.hand_R.T) / rot_sigma,
                           (anchor - q[:7]) / ANCHOR_SIGMA_RAD))


def _jacobian(kin, q, rot_sigma):
    J = pin.computeFrameJacobian(kin.model, kin.data, kin._q(q), kin.hand_id, pin.ReferenceFrame.LOCAL_WORLD_ALIGNED)
    J = J[:, [kin.v_idx[j] for j in range(7)]]
    return np.vstack((kin.base_R @ J[:3] / POS_SIGMA_M, kin.base_R @ J[3:] / rot_sigma,
                      np.eye(7) / ANCHOR_SIGMA_RAD))


def pose_ik(kin, limits7, q14, pd, Rd, anchor7, seed7, iterations=ITERATIONS, rot_sigma=ROT_SIGMA_RAD,
            twist=None):
    """(q7, hand position error m): the arm joints that bring the hand of q14 to pd, Rd. Least squares anchored at anchor7:
    among the arm's solutions (7 joints, 6 conditions, and the forearm / hand twists that turn about nearly the same axis
    when the wrist is straight) the one nearest to it, so nothing flips. The elbow never bends backward."""
    anchor = np.asarray(anchor7, float)
    lim = np.array(limits7, float)
    lim[3, 0] = max(lim[3, 0], min(0.0, anchor[3]))
    if twist is not None:                    # (center4, center6): the twists stay within TWIST_MAX_RAD of it
        for j, c in zip(TWIST_JOINTS, twist):
            lim[j] = max(lim[j, 0], c - TWIST_MAX_RAD), min(lim[j, 1], c + TWIST_MAX_RAD)
    q = np.asarray(q14, float).copy()
    q[:7] = np.clip(seed7, lim[:, 0], lim[:, 1])
    lam = 1e-3
    r = _residual(kin, q, pd, Rd, anchor, rot_sigma)
    for _ in range(iterations):
        J = _jacobian(kin, q, rot_sigma)
        free = np.ones(7, bool)
        for _ in range(7):                                   # joints that push against their limit stay there
            Jf = J[:, free]
            A = Jf.T @ Jf
            d = np.zeros(7)
            d[free] = np.linalg.solve(A + lam * np.diag(np.diag(A)), Jf.T @ r)
            stuck = free & (((q[:7] <= lim[:, 0] + 1e-9) & (d < 0)) | ((q[:7] >= lim[:, 1] - 1e-9) & (d > 0)))
            if not stuck.any():
                break
            free &= ~stuck
            if not free.any():
                break
        m = float(np.max(np.abs(d)))
        if m < 1e-7:
            break
        if m > MAX_STEP_RAD:
            d *= MAX_STEP_RAD / m
        q2 = q.copy()
        q2[:7] = np.clip(q[:7] + d, lim[:, 0], lim[:, 1])
        r2 = _residual(kin, q2, pd, Rd, anchor, rot_sigma)
        if r2 @ r2 < r @ r:
            q, r, lam = q2, r2, max(lam * 0.3, 1e-6)
        else:
            lam = min(lam * 5.0, 1e3)
    return q[:7].copy(), float(np.linalg.norm(pd - kin.fk(q).hand_pos))


class HandShift:
    """q7 of the arm whose hand is dz (m) over the hand of q14, same orientation (pose_ik anchored at q14)."""

    def __init__(self, kin, limits7=None):
        self.kin = kin
        self.lim = np.asarray(LIMITS_V3_RAD[:7] if limits7 is None else limits7, float)
        self.offset = np.zeros(7)
        self.error_m = 0.0
        self.twist = None                                # where the two twists were at the push end, from then on

    def solve(self, q14, dz: float, trust=TRUST_RAD) -> np.ndarray:
        q14 = np.asarray(q14, float)
        anchor = q14[:7].copy()
        far = self.twist is not None and any(abs(anchor[j] - c) > TWIST_MAX_RAD for j, c in zip(TWIST_JOINTS, self.twist))
        if abs(dz) < 1e-9 and not far:
            self.offset = self.offset - np.clip(self.offset, -TRUST_RAD, TRUST_RAD)     # never drop it at once
            self.error_m = 0.0
            return anchor + self.offset
        f = self.kin.fk(q14)
        pd, Rd = f.hand_pos + [0.0, 0.0, dz], f.hand_R
        q7, _ = pose_ik(self.kin, self.lim, q14, pd, Rd, anchor, anchor + self.offset, twist=self.twist)
        off = q7 - anchor
        self.offset = off if trust is None else self.offset + np.clip(off - self.offset, -trust, trust)
        q = q14.copy()
        q[:7] = np.clip(anchor + self.offset, self.lim[:, 0], self.lim[:, 1])
        self.error_m = float(np.linalg.norm(pd - self.kin.fk(q).hand_pos))
        return q[:7].copy()


class ShiftedChain:
    """Chain for a table at table_d_m (shoulder axis -> table top). Same interface: step(StepInput) -> StepOutput."""

    def __init__(self, chain, table_d_m: float, limits7=None):
        self.chain = chain
        self.dz = D_SPEC - float(table_d_m)                      # > 0: a higher table
        self.shift = HandShift(chain.kin, limits7)
        self.ret_n = self.ret_offset = None
        self.cmd = np.zeros(7)
        self.raw = np.zeros(7)                                   # before the rate limit
        self.b = 0.0
        tab, at = chain.tables, (chain.dx, chain.dy, chain.e)
        self._offset(p_geo(8.0) + tab.raise_shift(8.0, *at) + chain.delta)        # where the push ends
        if self.shift.error_m > REACH_ERROR_M:
            raise ChainError(f"the arm is {1000 * self.shift.error_m:.0f} mm short of the cube at this table height "
                             f"({100 * table_d_m:.1f} cm): move the cube nearer or raise the table")
        self.start_offset = self._offset(p_geo(T_BENT_S) + tab.raise_shift(T_BENT_S, *at)) if self.dz > 0 else np.zeros(7)
        self.shift.offset = np.zeros(7)

    def _offset(self, arm8):
        """Joint offsets that shift the hand of this arm pose by dz, walked there (the near solution)."""
        q = np.zeros(14)
        q[list(ARM_IDS)] = arm8
        self.shift.offset = np.zeros(7)
        for k in range(1, 11):
            out = self.shift.solve(q, self.dz * k / 10, trust=None) - q[:7]
        return out

    @property
    def track(self):
        """The cube where it really is (the chain's own track has it on the trained table)."""
        p = self.chain.track.pos
        return SimpleNamespace(pos=None if p is None else np.asarray(p, float) + [0.0, 0.0, self.dz])

    def blend(self, stage: str, t: float) -> float:
        if stage == "return" and self.ret_n is None:
            self.ret_n = self.chain.n
        if self.ret_n is not None:
            return 1.0 - smoothstep(min((self.chain.n - self.ret_n) * DT / RAMP_OUT_S, 1.0))
        a, b = RAMP_IN_HIGH_S if self.dz > 0 else RAMP_IN_LOW_S
        return smoothstep(min(max((t - a) / (b - a), 0.0), 1.0))

    def step(self, inp):
        if inp.cube_pos is not None:
            # always by the whole shift, also while the return blends it out: the rise must be the cube's own (the
            # return uses the policy's output for nothing that looks at the cube)
            inp = type(inp)(inp.stamp_s, np.asarray(inp.cube_pos, float) - [0.0, 0.0, self.dz], inp.pads_adc01,
                            inp.pads_force_n)
        out = self.chain.step(inp)
        self.b = self.blend(out.stage, out.t)
        q = out.q_cmd.copy()
        if out.stage == "grasp" and self.shift.twist is None:
            self.shift.twist = tuple(self.cmd[list(TWIST_JOINTS)])
        if self.dz > 0 and out.t < T_BENT_S:
            self.shift.offset = self.b * self.start_offset
            self.raw = np.clip(q[:7] + self.shift.offset, self.shift.lim[:, 0], self.shift.lim[:, 1])
        elif self.ret_n is not None:        # free space, and at the L pose the wrist is straight (the forearm and hand
            if self.ret_offset is None:     # twists are one axis): the offsets fade out, nothing is solved
                self.ret_offset = self.shift.offset.copy()
            self.shift.offset = self.b * self.ret_offset
            self.raw = np.clip(q[:7] + self.shift.offset, self.shift.lim[:, 0], self.shift.lim[:, 1])
        else:
            self.raw = self.shift.solve(q, self.b * self.dz)
        lim = MOTOR_RATE_RAD_S * DT * np.array([1.0] * 4 + [WRIST_RATE] * 3)
        self.cmd = self.cmd + np.clip(self.raw - self.cmd, -lim, lim)
        q[:7] = self.cmd
        out.q_cmd = q
        return out
