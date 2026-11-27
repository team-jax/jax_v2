"""Curves of the model README 7 (smoothstep; Catmull-Rom cubic Hermite = pchip_eval(catmull=True))."""
import numpy as np


def smoothstep(x: float) -> float:
    x = min(max(float(x), 0.0), 1.0)
    return x * x * (3.0 - 2.0 * x)


def hermite(ts, Q, t: float) -> np.ndarray:
    """Catmull-Rom cubic Hermite through knots ts (K,), Q (K, D) at t: inner tangents
    (Q[k+1] - Q[k-1]) / (t[k+1] - t[k-1]), zero at the first and last knot, t clamped to the knots."""
    ts, Q = np.asarray(ts, float), np.asarray(Q, float)
    m = np.zeros_like(Q)
    if len(ts) > 2:
        m[1:-1] = (Q[2:] - Q[:-2]) / (ts[2:] - ts[:-2])[:, None]
    tc = min(max(float(t), ts[0]), ts[-1])
    k = int(min(max(np.searchsorted(ts, tc, side="right") - 1, 0), len(ts) - 2))
    h = ts[k + 1] - ts[k]
    x = (tc - ts[k]) / h
    h00, h10, h01, h11 = 2 * x**3 - 3 * x**2 + 1, x**3 - 2 * x**2 + x, -2 * x**3 + 3 * x**2, x**3 - x**2
    return h00 * Q[k] + h10 * h * m[k] + h01 * Q[k + 1] + h11 * h * m[k + 1]
