"""Where the hand really is against where the joint angles say, from one depth image (2026-11-30).

AK45 zeros are the hanging pose at Init, and the upper arm's axis is vertical there: nothing turns it back, so the zero is
where it was left (real robot: the hand 1.3 cm off in one Init, 3 cm in the next). The camera's own pose is off too. Both
cancel when the arm is compared with the cube through the same camera: the depth points of the hand are laid onto the robot
model's surface by a translation (trimmed ICP). The translation is what to add to a seen cube before moving to it.
"""
import os
import xml.etree.ElementTree as ET

import numpy as np

LINKS = ("Under_Arm", "Wrist_Pitch", "Wrist_yaw", "MG996R", "RotationBody", "Finger_1_1", "Finger_2_1", "Finger_3_1",
         "Finger_1_2", "Finger_2_2", "Finger_3_2")
POINTS_PER_LINK = 600
STEP_PX = 3                  # depth image subsampling
MAX_POINTS = 600
MIN_POINTS = 120
BOX_M = 0.06                 # points this far around the model's hand are looked at
OVER_TABLE_M = 0.03
CUBE_CLEAR_M = 0.05          # ... but not those around the cube
NEAR_M = 0.010               # trimming: pairs farther apart than this and the median do not pull
MIN_SHARE = 0.45             # of the points must lie on the model (NEAR_M): the rest is the servo cables over the hand, not in
                             # the model (real robot: 50-84 % on it)
MAX_FIT_M = 0.006            # median distance of those within 2 cm
MAX_OFFSET_M = 0.06
STARTS = (0.0, 0.02, -0.02)  # base x: the fit is tried from several sides, the best one counts


def surface_points(urdf_path, mesh_dir, seed=0):
    """{link: (N, 3) points on its visual meshes, link frame}."""
    import pinocchio as pin
    import trimesh
    rng, out = np.random.default_rng(seed), {}
    for link in ET.parse(urdf_path).getroot().findall("link"):
        n = link.get("name")
        if n not in LINKS:
            continue
        for v in link.findall("visual"):
            g = v.find("geometry/mesh")
            path = os.path.join(mesh_dir, os.path.basename(g.get("filename")))
            m = trimesh.load(path, force="mesh")
            V, F = np.array(m.vertices, float), np.array(m.faces)
            if g.get("scale"):
                V = V * np.array([float(a) for a in g.get("scale").split()])
            o = v.find("origin")
            if o is not None:
                R = pin.rpy.rpyToMatrix(*[float(a) for a in (o.get("rpy") or "0 0 0").split()])
                V = V @ R.T + np.array([float(a) for a in (o.get("xyz") or "0 0 0").split()])
            a = np.linalg.norm(np.cross(V[F[:, 1]] - V[F[:, 0]], V[F[:, 2]] - V[F[:, 0]]), axis=1)
            i = rng.choice(len(F), POINTS_PER_LINK, p=a / a.sum())
            s, t = rng.random((2, POINTS_PER_LINK))
            s, t = np.where(s + t > 1, 1 - s, s), np.where(s + t > 1, 1 - t, t)
            p = V[F[i, 0]] + s[:, None] * (V[F[i, 1]] - V[F[i, 0]]) + t[:, None] * (V[F[i, 2]] - V[F[i, 0]])
            out[n] = np.vstack((out[n], p)) if n in out else p
    return out


class HandModel:
    """The hand's and forearm's surface in base_link at given joint angles."""

    def __init__(self, urdf_path, mesh_dir):
        import pinocchio as pin
        from jax_policy.constants import JOINTS
        self.pin = pin
        self.model = pin.buildModelFromUrdf(urdf_path)
        self.data = self.model.createData()
        self.q_idx = [self.model.joints[self.model.getJointId(n)].idx_q for n in JOINTS]
        self.points = {self.model.getFrameId(n): p for n, p in surface_points(urdf_path, mesh_dir).items()}

    def at(self, q14):
        q = self.pin.neutral(self.model)
        q[self.q_idx] = np.asarray(q14, float)
        self.pin.framesForwardKinematics(self.model, self.data, q)
        return np.vstack([p @ self.data.oMf[f].rotation.T + self.data.oMf[f].translation for f, p in self.points.items()])


def depth_points(depth_mm, K, T_base_opt):
    d = np.asarray(depth_mm)[::STEP_PX, ::STEP_PX].astype(float) / 1000.0
    v, u = np.mgrid[0:d.shape[0], 0:d.shape[1]] * STEP_PX
    ok = d > 0.2
    z = d[ok]
    p = np.stack([(u[ok] - K[0, 2]) * z / K[0, 0], (v[ok] - K[1, 2]) * z / K[1, 1], z], -1)
    return p @ T_base_opt[:3, :3].T + T_base_opt[:3, 3]


def _fit(P, tree, M, t):
    for _ in range(30):
        d, i = tree.query(P + t)
        g = d < max(NEAR_M, float(np.percentile(d, 60)))
        step = (M[i[g]] - (P + t)[g]).mean(0)
        t = t + step
        if np.linalg.norm(step) < 1e-4:
            break
    d = tree.query(P + t)[0]
    near = d[d < 2 * NEAR_M]
    return t, float(np.median(near)) if len(near) else 1.0, float((d < NEAR_M).mean())


def hand_offset(points, surface, table_z, cube_xy=None, seed=0):
    """(offset (3,) or None, message). points: the depth image in base_link; surface: HandModel.at(q)."""
    from scipy.spatial import cKDTree
    lo, hi = surface.min(0) - BOX_M, surface.max(0) + BOX_M
    P = points[(points[:, 2] > table_z + OVER_TABLE_M) & np.all((points > lo) & (points < hi), axis=1)]
    if cube_xy is not None:
        P = P[np.linalg.norm(P[:, :2] - np.asarray(cube_xy, float), axis=1) > CUBE_CLEAR_M]
    if len(P) < MIN_POINTS:
        return None, f"the camera sees too little of the hand ({len(P)} points)"
    P = P[np.random.default_rng(seed).choice(len(P), min(len(P), MAX_POINTS), replace=False)]
    tree = cKDTree(surface)
    t, fit, share = max((_fit(P, tree, surface, np.array([s, 0.0, 0.0])) for s in STARTS), key=lambda r: r[2])
    said = f"offset {np.round(1000 * t).astype(int).tolist()} mm, fit {1000 * fit:.1f} mm, {100 * share:.0f} % of {len(P)} points"
    if fit > MAX_FIT_M or share < MIN_SHARE:
        return None, "the hand does not fit the model: " + said
    if float(np.linalg.norm(t)) > MAX_OFFSET_M:
        return None, "implausible: " + said
    return t, said


SHOULDER_Z_BASE, BIN_M, BAND = 1.2125, 0.005, (0.55, 0.85)


def table_distance(points):
    """Shoulder axis -> table top (m) by the depth image: the most common height, None when no surface stands out."""
    z = points[:, 2]
    z = z[(z > BAND[0]) & (z < BAND[1])]
    if len(z) < 500:
        return None
    h, e = np.histogram(z, bins=np.arange(BAND[0], BAND[1] + BIN_M, BIN_M))
    k = int(np.argmax(h))
    near = z[np.abs(z - (e[k] + e[k + 1]) / 2) <= BIN_M]
    return SHOULDER_Z_BASE - float(np.median(near)) if len(near) >= 0.1 * len(z) else None
