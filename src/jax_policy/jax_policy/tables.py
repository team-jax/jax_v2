"""Lookup tables of the deploy model (README 7.1, 7.3, 8.1, 10), converted to .npz (models/deploy/SOURCE.md).

Grids: gx -0.20..+0.04, gy -0.30..+0.30 m, 2 cm (13 x 31), indexed by the cube offset (dx, dy) from the
reference (-0.285, 0.26). Bilinear interpolation, clamped to the grid (grid_weights in the original code).
"""
import os

import numpy as np

from jax_policy.constants import S_EARLY_S, TABLE_BLEND_M
from jax_policy.curves import hermite


def _axis(g, v):
    v = min(max(float(v), float(g[0])), float(g[-1]))
    f = (v - g[0]) / (g[1] - g[0])
    i = int(min(max(np.floor(f), 0), len(g) - 2))
    return i, f - i


def bilinear(gx, gy, G, dx: float, dy: float) -> np.ndarray:
    """G[..., nx, ny, D] at (dx, dy) -> G[..., D]."""
    i, wx = _axis(gx, dx)
    j, wy = _axis(gy, dy)
    return ((1 - wx) * (1 - wy) * G[..., i, j, :] + wx * (1 - wy) * G[..., i + 1, j, :]
            + (1 - wx) * wy * G[..., i, j + 1, :] + wx * wy * G[..., i + 1, j + 1, :])


def _blend(base, minus, plus, e: float):
    """README 7.1: e < 0 -> base + (e / -0.03)(minus - base); e > 0 -> base + (e / 0.03)(plus - base)."""
    if e < 0:
        return base + (e / -TABLE_BLEND_M) * (minus - base)
    if e > 0:
        return base + (e / TABLE_BLEND_M) * (plus - base)
    return base


class Tables:
    def __init__(self, raise_grids, pregrasp_grids, theta, mask):
        self.raise_grids = raise_grids        # (basec, m3c, p3c) npz dicts
        self.pregrasp_grids = pregrasp_grids
        self.theta = theta
        self.mask = mask

    @staticmethod
    def load(deploy_dir: str) -> "Tables":
        def npz(name):
            with np.load(os.path.join(deploy_dir, name + ".npz")) as d:
                return {k: d[k].astype(np.float64) if d[k].dtype != bool else d[k] for k in d.files}
        sets = ("basec", "m3c", "p3c")
        return Tables(tuple(npz(f"raise_grid_v65_{s}") for s in sets),
                      tuple(npz(f"pregrasp_grid_v65_{s}") for s in sets),
                      npz("hand_theta_v65"), npz("reach_mask_v65"))

    def _knots(self, grids, k, dx, dy, e):
        vals = [bilinear(g["gx"], g["gy"], g["dq"][k], dx, dy) for g in grids]
        return _blend(*vals, e)

    def raise_shift(self, t: float, dx: float, dy: float, e: float = 0.0) -> np.ndarray:
        """S(t) (8,) rad, arm bundle: knots (0: 0), (2.0: S_0), (5.0: S_0), (5.6: S_1) ... (8.0: S_5)."""
        g = self.raise_grids[0]
        S = np.stack([self._knots(self.raise_grids, k, dx, dy, e) for k in range(len(g["ts"]))])
        ts = np.concatenate(([0.0, S_EARLY_S], g["ts"]))
        Q = np.concatenate((np.zeros((1, S.shape[1])), S[:1], S))
        return hermite(ts, Q, t)

    def pregrasp_end(self, dx: float, dy: float, e: float = 0.0) -> np.ndarray:
        """F (8,) rad: end pose of the push (README 7.3, pregrasp_grid dq[-1])."""
        return self._knots(self.pregrasp_grids, -1, dx, dy, e)

    def theta_deg(self, dx: float, dy: float) -> float:
        """README 8.1: hand heading drift theta at the cube offset."""
        t = self.theta
        return float(bilinear(t["gx"], t["gy"], t["theta_deg"][..., None], dx, dy)[0])

    def reachable(self, dx: float, dy: float) -> bool:
        """README 10: every surrounding grid point (with non-zero bilinear weight) is valid; off the grid -> False."""
        gx, gy, valid = self.mask["gx"], self.mask["gy"], self.mask["valid"]
        eps = 1e-9
        if not (gx[0] - eps <= dx <= gx[-1] + eps and gy[0] - eps <= dy <= gy[-1] + eps):
            return False
        i, wx = _axis(gx, dx)
        j, wy = _axis(gy, dy)
        for a, wa in ((i, 1 - wx), (i + 1, wx)):
            for b, wb in ((j, 1 - wy), (j + 1, wy)):
                if wa > eps and wb > eps and not valid[a, b]:
                    return False
        return True
