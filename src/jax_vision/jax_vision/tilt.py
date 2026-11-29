"""Camera pitch and roll from the table plane in the aligned depth (docs/ARCHITECTURE.md §5.3). No ROS here.

This is a DEPTH estimate, not an IMU: it takes the fitted plane for a level table. A plane alone cannot say that it is
the table (a wall seen square on looks like a table seen from straight above), so table_plane() takes the marker
centre when there is one: the marker lies on or a little over the table. Yaw and position are not observable.

Angles are those of jax.urdf.xacro's camera_rpy (camera body axes: x forward, y left, z up; R = Rz(yaw) Ry(pitch)
Rx(roll)): pitch > 0 looks down, 0 horizontal, 90 straight down; roll > 0 drops the camera's right side ("y left" up).
Optical axes (camera_color_optical_frame): x right, y down, z forward. "up" is the world's up direction in one of them.
"""
import math
from dataclasses import dataclass

import numpy as np

R_BODY_OPT = np.array([[0.0, 0.0, 1.0], [-1.0, 0.0, 0.0], [0.0, -1.0, 0.0]])     # body <- optical
DEPTH_RANGE_M = (0.2, 3.0)
COARSE_STEP, FINE_STEP = 8, 4       # px: RANSAC / least squares
RANSAC_TRIALS = 300
INLIER_M = 0.006                    # point <-> plane; D415 at 0.6 m: about 1-2 mm noise plus a few mm of warp
MIN_POINTS = 300                    # coarse points with depth in range
MIN_SHARE = 0.15                    # of them on the plane, else there is no table to speak of
MAX_PLANES = 3                      # largest first; the next ones are tried when the marker rejects a plane
MARKER_OVER_M = (-0.02, 0.15)       # a table plane has the marker this far over it (cube top 0.05)


@dataclass(frozen=True)
class Plane:
    normal: np.ndarray              # (3,) unit, optical axes, pointing to the camera's side: "up" for a table
    height_m: float                 # camera (colour lens) over the plane
    share: float                    # of the points in range on the plane
    rms_m: float                    # of those points

    def over(self, p) -> float:
        """How far the point p (optical frame, m) is over the plane (m)."""
        return float(self.normal @ np.asarray(p, float) + self.height_m)


def rpy_matrix(r, p, y):
    cr, sr, cp, sp, cy, sy = math.cos(r), math.sin(r), math.cos(p), math.sin(p), math.cos(y), math.sin(y)
    return np.array([[cy * cp, cy * sp * sr - sy * cr, cy * sp * cr + sy * sr],
                     [sy * cp, sy * sp * sr + cy * cr, sy * sp * cr - cy * sr],
                     [-sp, cp * sr, cp * cr]])


def pitch_roll_body(up_body) -> tuple[float, float]:
    """(pitch, roll) in degrees from the up direction in camera body axes."""
    x, y, z = np.asarray(up_body, float) / np.linalg.norm(up_body)
    return math.degrees(math.asin(max(-1.0, min(1.0, -x)))), math.degrees(math.atan2(y, z))


def pitch_roll(up_opt) -> tuple[float, float]:
    """(pitch, roll) in degrees from the up direction in optical axes."""
    return pitch_roll_body(R_BODY_OPT @ np.asarray(up_opt, float))


def up_of(R_base_opt) -> np.ndarray:
    """base_link's up (z) in optical axes, from the rotation base_link <- optical."""
    return np.asarray(R_base_opt, float)[2, :].copy()


def angle_deg(a, b) -> float:
    a, b = np.asarray(a, float), np.asarray(b, float)
    return math.degrees(math.atan2(np.linalg.norm(np.cross(a, b)), float(a @ b)))


def points_of(depth_mm, K, step) -> np.ndarray:
    """(n, 3) optical-frame points (m) of every step-th pixel with depth inside DEPTH_RANGE_M."""
    d = np.asarray(depth_mm)[::step, ::step].astype(np.float64) / 1000.0
    v, u = np.nonzero((d >= DEPTH_RANGE_M[0]) & (d <= DEPTH_RANGE_M[1]))
    z = d[v, u]
    return np.stack([(u * step - K[0, 2]) * z / K[0, 0], (v * step - K[1, 2]) * z / K[1, 1], z], axis=1)


def _ransac(pts, rng):
    """(unit normal, offset) with n . p + offset = 0 of the plane most points lie on, or None."""
    tri = pts[rng.integers(0, len(pts), (RANSAC_TRIALS, 3))]
    n = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
    size = np.linalg.norm(n, axis=1)
    ok = size > 1e-6                                     # three points (nearly) on a line
    if not ok.any():
        return None
    n = n[ok] / size[ok, None]
    off = -np.einsum("ij,ij->i", n, tri[ok, 0])
    k = int(np.argmax((np.abs(n @ pts.T + off[:, None]) <= INLIER_M).sum(axis=1)))
    return n[k], float(off[k])


def _least_squares(pts):
    c = pts.mean(axis=0)
    n = np.linalg.eigh(np.cov((pts - c).T))[1][:, 0]     # direction of the smallest spread
    return n, float(-n @ c)


def planes(depth_mm, K, seed=0):
    """Planes of the depth image, the largest first (at most MAX_PLANES): RANSAC, then least squares on its points."""
    K = np.asarray(K, float)
    coarse, fine = points_of(depth_mm, K, COARSE_STEP), points_of(depth_mm, K, FINE_STEP)
    total, total_fine, rng, out = len(coarse), len(fine), np.random.default_rng(seed), []
    while len(out) < MAX_PLANES and len(coarse) >= MIN_POINTS:
        fit = _ransac(coarse, rng)
        if fit is None:
            break
        n, off = fit
        for _ in range(4):
            on = np.abs(fine @ n + off) <= INLIER_M
            if on.sum() < 3:
                break
            n, off = _least_squares(fine[on])
        r = fine @ n + off
        on = np.abs(r) <= INLIER_M
        share = float(on.sum()) / max(total_fine, 1)
        if share < MIN_SHARE:
            break
        if off < 0:                                       # n . 0 + off: the camera is on the normal's side
            n, off = -n, -off
        out.append(Plane(n, float(off), share, float(np.sqrt(np.mean(r[on] ** 2)))))
        # what is left for the next plane
        coarse = coarse[np.abs(coarse @ n + off) > 2 * INLIER_M]
        fine = fine[~(np.abs(fine @ n + off) <= 2 * INLIER_M)]
    return out, total


def table_plane(depth_mm, K, marker_m=None, seed=0):
    """(Plane, "") or (None, reason). marker_m: marker centre in the optical frame; then the plane must have it on or
    a little over it (MARKER_OVER_M). Without it the largest plane is returned, unconfirmed."""
    found, n = planes(depth_mm, K, seed)
    if not found:
        return None, (f"only {n} points with depth {DEPTH_RANGE_M[0]}-{DEPTH_RANGE_M[1]} m" if n < MIN_POINTS
                      else f"no plane holds {100 * MIN_SHARE:.0f} % of the points")
    if marker_m is None:
        return found[0], ""
    for p in found:
        if MARKER_OVER_M[0] <= p.over(marker_m) <= MARKER_OVER_M[1]:
            return p, ""
    return None, "no plane under the marker (marker over the planes: " + ", ".join(
        f"{1000 * p.over(marker_m):.0f} mm" for p in found) + ")"


def mount_args(T_base_screw, R_screw_opt, up_opt) -> str:
    """JAX_XACRO_ARGS value that gives the camera the measured tilt: camera_mount custom on base_link, the current
    position and yaw of the D415's screw frame, pitch and roll from the measured up direction (optical axes)."""
    T = np.asarray(T_base_screw, float)
    pitch, roll = (math.radians(a) for a in pitch_roll_body(np.asarray(R_screw_opt, float) @ np.asarray(up_opt, float)))
    yaw = math.atan2(T[1, 0], T[0, 0])
    xyz = " ".join(f"{v:.6f}" for v in T[:3, 3])
    return (f"camera_mount:=custom camera_parent:=base_link camera_xyz:={xyz} "
            f"camera_rpy:={roll:.6f} {pitch:.6f} {yaw:.6f}")
