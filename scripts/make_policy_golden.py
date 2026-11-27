#!/usr/bin/env python3
"""Reference inputs/outputs of the grasp policy from the TorchScript file, so the robot's ONNX runtime
can be checked against it without torch (plan 4 Task 3).

Run once, with torch available, outside the repo's runtime image:
  python3 -I scripts/make_policy_golden.py <grasp_lift_25550.pt> <grasp_lift_25550_meta.json> models/deploy/grasp_lift_25550_golden.npz
obs: 16 normal draws around the normalizer (mean + std * N(0, 1), seed 0) + the mean itself -> (17, 45).
act: the TorchScript output (deterministic mean action, before clipping) -> (17, 11).
"""
import json
import sys

import numpy as np
import torch


def main(pt, meta, out):
    n = json.load(open(meta))["obs_normalizer"]
    mean, std = np.array(n["mean"], np.float32), np.array(n["std"], np.float32)
    rng = np.random.default_rng(0)
    obs = np.vstack([mean + std * rng.standard_normal((16, mean.size)).astype(np.float32), mean[None]])
    model = torch.jit.load(pt, map_location="cpu").eval()
    with torch.no_grad():
        act = model(torch.from_numpy(obs.astype(np.float32))).numpy()
    np.savez(out, obs=obs.astype(np.float32), act=act.astype(np.float32))
    print("obs", obs.shape, "act", act.shape, "act range", float(act.min()), float(act.max()))


if __name__ == "__main__":
    main(*sys.argv[1:4])
