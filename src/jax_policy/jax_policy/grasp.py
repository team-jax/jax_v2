"""Grasp-stage controllers (README 7.5-7.8; reference: v2_front_grasp_close._balanced_close,
v2_front_lift_rl._lift_ik_step / _lift_return_step / _lift_done_update). Angles rad, forces N.
Pad order (README 6.1): first links finger 1, 2, thumb; then distal links finger 1, 2, thumb.
"""
import math

import numpy as np
import pinocchio as pin

from jax_policy.constants import DT, IK_JOINTS, LIMITS_V3_RAD, Q_L_DEG
from jax_policy.curves import smoothstep

OPEN_HAND = np.radians([0.0, 0.0, -30.0, 0.0, 0.0, 0.0])   # finger bundle (README 5.4 펼침)
FIRST_MAX = np.radians([30.0, 30.0, 0.0])                   # README 7.5: fingers 1/2 0..30, thumb -30..0
TOUCH_N = 0.3
CLOSE_GAIN = 0.0012                                         # rad / N
CLOSE_SPEED = 0.15                                          # rad / s
CURL_DEG = 60.0
IK_V_XY, IK_V_Z = 0.005, 0.035                              # m / s per action unit
IK_POS_GAIN, IK_POS_CLAMP = 2.0, 0.02
IK_ROT_GAIN, IK_DAMPING, IK_MAX_RATE, IK_RANGE = 2.0, 0.02, 0.6, 1.0
RETURN_S = 2.5
DONE_STILL_DEG, DONE_RISE_M, HOLD_STEPS = 0.05, 0.04, 30    # 0.5 s at 60 Hz


GRIP_GENTLE = np.radians([10.0, 8.0, -28.0])      # with working pads the first joints hold at about 6, 5, -30 deg (sim)


def grip_limit(strength: float) -> np.ndarray:
    """How far the first joints may close without pads: 0 about where they touch, 1 all the way (the servos then push against
    the cube with all they have for as long as it is held)."""
    s = min(max(float(strength), 0.0), 1.0)
    return GRIP_GENTLE + s * (FIRST_MAX - GRIP_GENTLE)


def digit_forces(pads_n) -> np.ndarray:
    """(finger 1, finger 2, thumb) = first link + distal link pad."""
    p = np.asarray(pads_n, float)
    return p[:3] + p[3:]


class FingerClose:
    """README 7.5 force-controlled close; the policy sets the squeeze (a7, a9) and the distal curl (a8, a10)."""

    def __init__(self):
        self.first_max = FIRST_MAX               # lower without working pads (grip_limit): nothing else stops the squeeze
        self.reset()

    def reset(self) -> None:
        self.q = OPEN_HAND.copy()

    def step(self, pads_n, a) -> np.ndarray:
        f = digit_forces(pads_n)
        on = f >= TOUCH_N
        sf = max(1.2 + 0.8 * a[7], TOUCH_N)
        st = max(1.2 + 0.8 * a[9], TOUCH_N)
        want = np.array([sf / 2, sf / 2, st]) if on.all() else np.full(3, TOUCH_N)
        dmax = CLOSE_SPEED * DT
        step = np.where(on, np.clip(CLOSE_GAIN * (want - f), -dmax, dmax), dmax)
        self.q[:3] = np.clip(self.q[:3] + step, OPEN_HAND[:3], self.first_max)
        self.q[3:] = OPEN_HAND[3:] + math.radians(CURL_DEG) * np.clip(np.asarray(a, float)[[8, 8, 10]], 0.0, 1.0)
        return self.q.copy()


def _skew(r):
    return np.array([[0.0, -r[2], r[1]], [r[2], 0.0, -r[0]], [-r[1], r[0], 0.0]])


class LiftIK:
    """README 7.6: the policy commands the fingertip-midpoint velocity, damped least squares on the hand
    Jacobian moves arm joints IK_JOINTS (shoulder roll held), hand orientation held at its lift-start value.
    Kinematics use the SENT targets."""

    def __init__(self, kin, limits_rad=None):
        self.kin = kin
        self.limits = np.asarray(LIMITS_V3_RAD if limits_rad is None else limits_rad, float)

    def start(self, q14_target) -> None:
        q = np.asarray(q14_target, float)
        f = self.kin.fk(q)
        self.hold = q[:7].copy()
        self.offset = np.zeros(7)
        self.p_des = f.tip_mid.copy()
        self.R0 = f.hand_R.copy()

    @property
    def target7(self) -> np.ndarray:
        return np.clip(self.hold + self.offset, self.limits[:7, 0], self.limits[:7, 1])

    def step(self, q14_target, a) -> np.ndarray:
        q = np.asarray(q14_target, float)
        f = self.kin.fk(q)
        v = np.array([IK_V_XY * a[3], IK_V_XY * a[5], -IK_V_Z * a[0]])
        self.p_des = self.p_des + v * DT
        v = v + IK_POS_GAIN * np.clip(self.p_des - f.tip_mid, -IK_POS_CLAMP, IK_POS_CLAMP)
        w = IK_ROT_GAIN * pin.log3(self.R0 @ f.hand_R.T)
        J = self.kin.hand_jacobian(q)
        r = f.tip_mid - f.hand_pos
        Jt = np.vstack((J[:3] - _skew(r) @ J[3:], J[3:]))
        x = np.concatenate((v, w))
        dq = Jt.T @ np.linalg.solve(Jt @ Jt.T + IK_DAMPING ** 2 * np.eye(6), x)
        dq = np.clip(dq, -IK_MAX_RATE, IK_MAX_RATE)
        step = np.zeros(7)
        step[list(IK_JOINTS)] = dq * DT
        self.offset = np.clip(self.offset + step, -IK_RANGE, IK_RANGE)
        return self.target7


class ReturnL:
    """README 7.7: arm 7 from q0 to q_L over 2.5 s (smoothstep), then held. The first step is q0."""

    def __init__(self):
        self.q0 = None
        self.k = 0
        self.qL = np.radians(Q_L_DEG)

    def start(self, q7_from) -> None:
        self.q0 = np.asarray(q7_from, float).copy()
        self.k = 0

    def step(self) -> np.ndarray:
        out = self.q0 + smoothstep(self.k * DT / RETURN_S) * (self.qL - self.q0)
        self.k += 1
        return out

    @property
    def finished(self) -> bool:
        return self.k >= round(RETURN_S / DT)


class DoneCheck:
    """README 7.8: return finished, arm 7 still (< 0.05 deg / step, on the SENT targets), cube >= 4 cm up,
    thumb >= 0.3 N and finger 1 or 2 >= 0.3 N (first + distal pad) - 30 steps in a row."""

    def __init__(self):
        self.prev = None
        self.count = 0

    def step(self, returned: bool, arm7_target, cube_rise_m: float, pads_n, grip=None) -> bool:
        """grip: judged from outside (no working pads, jax_robot.grasp_logic.CarryJudge); None: by the pads."""
        q = np.asarray(arm7_target, float)
        still = self.prev is None or float(np.max(np.abs(q - self.prev))) < math.radians(DONE_STILL_DEG)
        self.prev = q.copy()
        f = digit_forces(pads_n)
        if grip is None:
            grip = f[2] >= TOUCH_N and (f[0] >= TOUCH_N or f[1] >= TOUCH_N)
        ok = returned and still and grip and cube_rise_m >= DONE_RISE_M
        self.count = self.count + 1 if ok else 0
        return self.count >= HOLD_STEPS
