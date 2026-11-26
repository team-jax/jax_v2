"""Random cube placement: training box (README 14: dx -0.14..+0.02, dy -0.28..+0.28) and
the README 10 rule (all four surrounding reach_mask_v65 cells valid)."""
import math
import os

import numpy as np

from jax_sim.cube import DX_RANGE, DY_RANGE, REF_X, REF_Y, sample_cube

MASK = os.path.join(os.path.dirname(__file__), "..", "..", "..", "models", "deploy", "reach_mask_v65.npz")


def test_samples_inside_training_box_and_mask():
    m = np.load(MASK)
    gx, gy, valid = m["gx"], m["gy"], m["valid"]
    rng = np.random.default_rng(0)
    for _ in range(2000):
        x, y, yaw = sample_cube(rng, m)
        dx, dy = x - REF_X, y - REF_Y
        assert DX_RANGE[0] - 1e-9 <= dx <= DX_RANGE[1] + 1e-9 and DY_RANGE[0] - 1e-9 <= dy <= DY_RANGE[1] + 1e-9
        assert -math.pi / 4 <= yaw <= math.pi / 4
        i = min(np.searchsorted(gx, dx, side="right") - 1, len(gx) - 2)
        j = min(np.searchsorted(gy, dy, side="right") - 1, len(gy) - 2)
        assert valid[i, j] and valid[i + 1, j] and valid[i, j + 1] and valid[i + 1, j + 1], (dx, dy)


def test_samples_are_continuous():
    rng = np.random.default_rng(1)
    xs = {round(sample_cube(rng, np.load(MASK))[0], 4) for _ in range(200)}
    assert len(xs) > 100
