"""Grasp-and-lift policy grasp_lift_25550 (README 2, 8): ONNX runtime, 45 -> 11, normalizer inside the file."""
import numpy as np
import onnxruntime as ort


class OnnxPolicy:
    def __init__(self, path: str):
        # one thread: the default intra-op pool (one thread per core) spin-waits after every run; at 60 Hz that
        # cost about a core for a 0.13 ms inference (robot_service, 2026-11-27)
        so = ort.SessionOptions()
        so.intra_op_num_threads = so.inter_op_num_threads = 1
        self.session = ort.InferenceSession(path, sess_options=so, providers=["CPUExecutionProvider"])
        self.input = self.session.get_inputs()[0].name

    def __call__(self, obs45) -> np.ndarray:
        """Raw action (11,), before clipping and filtering."""
        x = np.asarray(obs45, np.float32).reshape(1, 45)
        return self.session.run(None, {self.input: x})[0].reshape(11).astype(np.float64)


class ActionFilter:
    """README 8.2: clip to +-1, then a = 0.25 new + 0.75 previous (previous starts at 0)."""

    def __init__(self):
        self.a = np.zeros(11)

    def reset(self) -> None:
        self.a = np.zeros(11)

    def step(self, raw) -> np.ndarray:
        self.a = 0.25 * np.clip(np.asarray(raw, float), -1.0, 1.0) + 0.75 * self.a
        return self.a.copy()
