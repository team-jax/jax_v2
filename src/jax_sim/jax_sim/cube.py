"""Random cube placement inside the range the policy was trained on.

Training box (model README 14, GL_CUBE_BOX): dx -0.14..+0.02, dy -0.28..+0.28 m from the cube
reference (-0.285, 0.26). A point is accepted only if all four surrounding reach_mask_v65 cells
are valid (README 10: "the place may hold the cube only where the mask is valid"). Yaw U(-45, 45) deg.
"""
import math

import numpy as np

REF_X, REF_Y = -0.285, 0.26
DX_RANGE = (-0.14, 0.02)
DY_RANGE = (-0.28, 0.28)


def _cell_ok(mask, dx, dy):
    gx, gy, valid = mask["gx"], mask["gy"], mask["valid"]
    i = min(max(int(np.searchsorted(gx, dx, side="right")) - 1, 0), len(gx) - 2)
    j = min(max(int(np.searchsorted(gy, dy, side="right")) - 1, 0), len(gy) - 2)
    return bool(valid[i, j] and valid[i + 1, j] and valid[i, j + 1] and valid[i + 1, j + 1])


def sample_cube(rng, mask, tries: int = 10000):
    """(x, y, yaw_rad) in the model README document frame."""
    for _ in range(tries):
        dx = rng.uniform(*DX_RANGE)
        dy = rng.uniform(*DY_RANGE)
        if _cell_ok(mask, dx, dy):
            return REF_X + dx, REF_Y + dy, math.radians(rng.uniform(-45.0, 45.0))
    raise RuntimeError("no valid cube position found in reach_mask")
