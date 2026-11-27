"""OnnxPolicy on one onnxruntime thread (robot_service, 2026-11-27). The default intra-op pool (one thread per
core) spin-waits after every run: at 60 Hz it cost about a core (103 % CPU vs 1.0 % on one thread) for a 0.13 ms
inference, and robot_service 43-48 % vs 18-23 %."""
import os

import numpy as np
from conftest import DEPLOY

from jax_policy.policy import OnnxPolicy

GOLDEN = os.path.join(DEPLOY, "grasp_lift_25550_golden.npz")
ONNX = os.path.join(DEPLOY, "grasp_lift_25550.onnx")


def test_session_runs_on_one_thread_and_matches_torchscript_golden():
    p = OnnxPolicy(ONNX)
    so = p.session.get_session_options()
    assert (so.intra_op_num_threads, so.inter_op_num_threads) == (1, 1)
    g = np.load(GOLDEN)
    for o, a in zip(g["obs"], g["act"]):
        assert np.max(np.abs(p(o) - a)) < 5e-4    # README 2: ONNX vs TorchScript 1.2e-4
