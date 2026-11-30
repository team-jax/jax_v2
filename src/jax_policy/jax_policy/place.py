"""Put the held cube down on another cell (user request 2026-11-30). No trained model: the poses are the chain's own.

Held: where the cube sits in the hand, taken when the lift has ended (the hand still has the orientation it gripped with).
plan_place(): waypoints (14 joint targets, speed scale) from where the arm is:
  over the target -> straight down -> fingers open -> straight back, the push of that cell reversed -> the chain's raise of
  that cell reversed -> hanging.
The hand has the orientation the chain grips with at the target cell, so the cube stands upright again.
"""
import math
from dataclasses import dataclass

import numpy as np
import pinocchio as pin

from jax_policy.chain import Chain, ChainError, StepInput
from jax_policy.constants import CUBE_REF_XY, D_SPEC, DT, FINGER_IDS
from jax_policy.curves import smoothstep
from jax_policy.table_shift import ROT_SIGMA_RAD, ShiftedChain, pose_ik

CUBE_Z = 0.760              # cube centre on the trained table (document frame)
OVER_M = 0.09               # the cube comes in this high over its place
GAP_M = 0.002               # ... and is let go this far over the table
LINE_STEP_M = 0.004
FREE_ROT_RAD = 0.12         # over the target the hand need not stand straight: with the wrist nearly straight there, the last
                            # degrees cost 65 deg of forearm and hand twist (real robot 2026-11-30: the cube slipped)
LINE_ERROR_M = 0.006        # a waypoint's hand may be this far off
SQUEEZE_JOINTS, SQUEEZE = (7, 8, 12), math.radians(2.0)        # a little tighter on the way (sim, 147 cubes: 144 instead of
                                                                # 139 placed within 2 cm)
WAIT_S = 0.4                                                    # before and after the fingers open
CARRY, DOWN, OPEN, BACK, HOME = 0.35, 0.35, 0.5, 0.35, 1.0      # speed scales (1: the lowering speeds)
OPEN_Q = {12: math.radians(-30.0)}                              # the chain's open hand: thumb first joint -30, others 0


@dataclass
class Held:
    offset: np.ndarray      # (3,) cube centre in the hand frame

    @staticmethod
    def at(kin, q14, cube_pos):
        f = kin.fk(q14)
        return Held(f.hand_R.T @ (np.asarray(cube_pos, float) - f.hand_pos))


def approach(tables, kin, dx, dy, shift_m=0.0, limits7=None):
    """(targets from the hanging pose to the end of the push, index of the last raise target) of the cell, as a grasp there
    would send them: the hand shifted up by shift_m (table height + clearance). ChainError if out of reach."""
    cube = np.array([CUBE_REF_XY[0] + dx, CUBE_REF_XY[1] + dy, CUBE_Z])
    c = Chain(tables, kin, lambda obs: np.zeros(11), cube_pos=cube, cube_yaw_deg=0.0)       # the policy is never reached
    if abs(shift_m) > 1e-4:
        c = ShiftedChain(c, D_SPEC - shift_m, limits7)
    out, settle, n = [], 0, 0
    while True:
        o = c.step(StepInput(n * DT, cube + [0.0, 0.0, shift_m], np.zeros(6), np.zeros(6)))
        if o.stage == "grasp":
            return out, settle
        out.append(o.q_cmd.copy())
        if o.stage in ("raise", "settle"):
            settle = len(out) - 1
        n += 1


class _Arm:
    """Hand poses -> joint targets, each solved next to the one before."""

    def __init__(self, kin, limits7, anchor14):
        self.kin, self.lim = kin, limits7
        self.anchor = np.asarray(anchor14, float)[:7].copy()
        self.q7 = self.anchor.copy()

    def at(self, base14, pos, R, what, slack=0.0, free=0.0):
        q = np.asarray(base14, float).copy()
        self.q7, err = pose_ik(self.kin, self.lim, q, pos, R, self.anchor, self.q7, iterations=30,
                               rot_sigma=ROT_SIGMA_RAD + free * FREE_ROT_RAD, twist=self.anchor[[4, 6]])
        if err > LINE_ERROR_M + slack:
            raise ChainError(f"cannot place there: the hand is {1000 * err:.0f} mm short {what}")
        q[:7] = self.q7
        return q


def _line(a, b):
    return np.linspace(0.0, 1.0, max(2, int(math.ceil(np.linalg.norm(np.asarray(b) - a) / LINE_STEP_M)) + 1))


def plan_place(kin, trail, settle, q_now, held, dx, dy, table_dz=0.0, limits7=None):
    """[(q14, speed scale) or (None, seconds to wait)] from q_now (holding the cube) to the hanging pose. trail, settle: approach() of the cell."""
    from jax_policy.constants import LIMITS_V3_RAD
    lim = np.asarray(LIMITS_V3_RAD[:7] if limits7 is None else limits7, float)
    q_now = np.asarray(q_now, float)
    q_in, q_out = trail[-1], trail[settle]                  # where the grasp there would close / before its push
    f_in, f_out = kin.fk(q_in), kin.fk(q_out)
    R = f_in.hand_R
    cube = np.array([CUBE_REF_XY[0] + dx, CUBE_REF_XY[1] + dy, CUBE_Z + table_dz + GAP_M])
    down = cube - R @ held.offset                           # the hand when the cube is in place
    over = down + [0.0, 0.0, OVER_M]
    arm = _Arm(kin, lim, q_in)
    out = []
    # the line down, solved from the bottom up (the chain's own pose is there), then played from the top
    grip = q_now.copy()
    for i in SQUEEZE_JOINTS:
        grip[i] += SQUEEZE
    line = [arm.at(grip, down + s * (over - down), R, "over the target", 0.02 * s, s) for s in _line(down, over)]
    out.append((grip, OPEN))
    out.append((line[-1], CARRY))
    out += [(q, DOWN) for q in reversed(line[:-1])]
    # let go: the arm stays, the fingers open
    q = line[0].copy()
    for i in FINGER_IDS:
        q[i] = OPEN_Q.get(i, 0.0)
    out += [(None, WAIT_S), (q, OPEN), (None, WAIT_S)]
    # straight back, as the push came in; the wrist turns back on the way
    arm.q7 = line[0][:7].copy()
    move, turn = f_out.hand_pos - f_in.hand_pos, pin.log3(f_out.hand_R @ R.T)
    for s in _line(down, down + move)[1:]:
        out.append((arm.at(q, down + s * move, pin.exp3(s * turn) @ R, "on the way back"), BACK))
    out += [(p, HOME) for p in reversed(trail[:settle + 1])]
    out.append((np.zeros(14), HOME))
    return out
