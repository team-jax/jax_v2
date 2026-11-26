#!/usr/bin/env python3
"""Convert the deploy lookup tables (.pt, torch dicts) to .npz so the robot needs no torch.

Run once, with torch available, outside the repo's runtime image:
  python3 -I scripts/convert_deploy_tables.py <deploy_2026-11-05 dir> models/deploy
Tensor entries are saved as numpy arrays under the same keys; string entries are printed
(they go into models/deploy/SOURCE.md). The policy (.onnx) and its meta json are copied as is.
"""
import os
import shutil
import sys

import numpy as np
import torch

TABLES = [
    "raise_grid_v65_basec", "raise_grid_v65_m3c", "raise_grid_v65_p3c",
    "pregrasp_grid_v65_basec", "pregrasp_grid_v65_m3c", "pregrasp_grid_v65_p3c",
    "hand_theta_v65", "reach_mask_v65",
]
COPY = ["grasp_lift_25550.onnx", "grasp_lift_25550_meta.json", "handover_state_25550_example.json"]


def main(src, out):
    os.makedirs(out, exist_ok=True)
    for name in TABLES:
        d = torch.load(os.path.join(src, name + ".pt"), map_location="cpu", weights_only=False)
        arrays = {}
        for k, v in d.items():
            if torch.is_tensor(v):
                arrays[k] = v.numpy()
            else:
                print(f"{name}.{k} (not a tensor): {v!r}")
        np.savez(os.path.join(out, name + ".npz"), **arrays)
        print(name, {k: (a.shape, str(a.dtype)) for k, a in arrays.items()})
    for f in COPY:
        shutil.copy2(os.path.join(src, f), os.path.join(out, f))


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
