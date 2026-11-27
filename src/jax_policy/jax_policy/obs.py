"""Policy observation, 45 inputs (README 8.1), and the cube measurement track."""
import math

import numpy as np

from jax_policy.constants import D_SPEC, DT, LIMITS_V2_DEG, OBS_REF

_LO, _HI = np.radians(LIMITS_V2_DEG[:, 0]), np.radians(LIMITS_V2_DEG[:, 1])
ROTATION_BODY_OBS = -0.7222              # README 8.1: input 9 fixed (RotationBody as if at -155 deg)


def world_to_base(v) -> np.ndarray:
    """Rotate a world vector into the base frame (base x = world -y, base y = world x)."""
    v = np.asarray(v, float)
    return np.array([-v[1], v[0], v[2]])


def build_obs(q_tgt, q_tgt_prev, cube_pos, cube_vel, tip_mid, pads_adc01, psi_rad: float,
              d: float = D_SPEC) -> np.ndarray:
    """README 8.1. q_tgt / q_tgt_prev: SENT joint targets (Isaac order, rad) of this and the previous step
    (before the hand-over blend). Positions and velocities in the document world frame."""
    q, qp = np.asarray(q_tgt, float), np.asarray(q_tgt_prev, float)
    o = np.zeros(45)
    o[0:14] = 2.0 * (q - _LO) / (_HI - _LO) - 1.0
    o[14:28] = (q - qp) / DT * 0.2
    o[9], o[23] = ROTATION_BODY_OBS, 0.0
    o[28:31] = world_to_base(np.asarray(cube_pos, float) - OBS_REF)
    o[31:34] = world_to_base(cube_vel)
    o[34:37] = world_to_base(np.asarray(cube_pos, float) - np.asarray(tip_mid, float))
    o[37:43] = np.asarray(pads_adc01, float)
    o[:43] = np.clip(o[:43], -5.0, 5.0)
    o[29] -= 0.115                           # table moved 11.5 cm toward the robot after training began
    o[30] -= 0.415 - d                       # cube height seen from the table (dz = -0.0575 at 47.25 cm)
    o[43], o[44] = math.sin(4.0 * psi_rad), math.cos(4.0 * psi_rad)
    return o.astype(np.float32)


class CubeTrack:
    """Cube position from camera measurements: velocity = difference of the last two distinct measurements
    over their stamps; a missing measurement keeps the position, zeroes the velocity and counts the step
    (consecutive; reset by the next measurement) - TODO #9 provisional rule."""

    def __init__(self):
        self.pos = None
        self.vel = np.zeros(3)
        self.missing_steps = 0
        self._stamp = None

    def update(self, stamp_s: float, pos) -> None:
        if pos is None:
            self.vel = np.zeros(3)
            self.missing_steps += 1
            return
        pos = np.asarray(pos, float)
        if self.pos is not None and self._stamp is not None and stamp_s > self._stamp:
            self.vel = (pos - self.pos) / (stamp_s - self._stamp)
        self.pos, self._stamp, self.missing_steps = pos, stamp_s, 0
