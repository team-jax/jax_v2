"""Raise (README 7.1) and push (README 7.3) commands, arm bundle order (ARM_IDS), rad."""
import math

import numpy as np

from jax_policy.constants import DT, P_GEO_KNOTS, PUSH_ROLL_DEG
from jax_policy.curves import hermite, smoothstep

_TS = np.array([k[0] for k in P_GEO_KNOTS])
_Q = np.radians(np.array([k[1] for k in P_GEO_KNOTS]))
ARM_RATE_RAD_S = 0.5                     # README 7.1 speed limit, arm 7 (RotationBody not limited)


def p_geo(t: float) -> np.ndarray:
    """P_geo(t) (8,) rad: geometric base path, held at the last knot after 8 s."""
    return hermite(_TS, _Q, t)


class RaiseFilter:
    """README 7.1 target smoothing: s = 0.85 s + 0.15 q_cmd, then arm 7 limited to +-0.5 rad/s * DT."""

    def __init__(self):
        self.s = np.zeros(8)

    def step(self, q_cmd) -> np.ndarray:
        new = 0.85 * self.s + 0.15 * np.asarray(q_cmd, float)
        d = new - self.s
        d[:7] = np.clip(d[:7], -ARM_RATE_RAD_S * DT, ARM_RATE_RAD_S * DT)
        self.s = self.s + d
        return self.s.copy()


def thumb_first(t: float) -> float:
    """README 7.1: thumb first joint target -30 deg * smoothstep((t - 1) / 3), rad."""
    return math.radians(-30.0) * smoothstep((t - 1.0) / 3.0)


PREGRASP_LOWER_M = 0.010   # README 7.3 (25550): 0.005. 1.0 cm by user decision 2026-11-27: finger 1 (top) reached the cube


def push_delta(tables, dx: float, dy: float, e: float = 0.0) -> np.ndarray:
    """README 7.3: F(e_F) - S_5(e), wrist yaw +12 deg; e_F = max(e - PREGRASP_LOWER_M, -0.01) (README floor)."""
    e_f = max(e - PREGRASP_LOWER_M, -0.01)
    d = tables.pregrasp_end(dx, dy, e_f) - tables.raise_shift(8.0, dx, dy, e)
    d[6] += math.radians(PUSH_ROLL_DEG)
    return d
