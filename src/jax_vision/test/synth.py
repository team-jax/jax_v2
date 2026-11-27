"""Synthetic RealSense-like scenes for the vision tests (plan 6 Task 1).

Cubes lie flat on the table (document world z 0.76 = cube centre); each white 50 mm top face carries a
40 mm ArUco marker (texture row 0 points to the cube +y axis). The image is drawn at 4x resolution
with warpPerspective, reduced with INTER_AREA and blurred. The aligned depth is the optical-axis distance
(mm) of the horizontal plane of the cube tops (document z 0.785) at every pixel.
"""
import math

import cv2
import numpy as np

W, H = 848, 480
K = np.array([[615.0, 0.0, 424.0], [0.0, 615.0, 240.0], [0.0, 0.0, 1.0]])
REF = (-0.285, 0.26, 0.76)
TOP_DOC_Z = 0.785
FACE_M, MARKER_M = 0.050, 0.040
TEX_PX_PER_M = 6000                    # marker 240 px = 6 cells x 40 px
BACKGROUND = 40


def _rpy(r, p, y):
    cr, sr, cp, sp, cy, sy = math.cos(r), math.sin(r), math.cos(p), math.sin(p), math.cos(y), math.sin(y)
    return np.array([[cy * cp, cy * sp * sr - sy * cr, cy * sp * cr + sy * sr],
                     [sy * cp, sy * sp * sr + cy * cr, sy * sp * cr - cy * sr],
                     [-sp, cp * sr, cp * cr]])


def _tf(xyz=(0, 0, 0), rpy=(0, 0, 0)):
    T = np.eye(4)
    T[:3, :3] = _rpy(*rpy)
    T[:3, 3] = xyz
    return T


# base_link <- camera_link <- camera_color_frame <- camera_color_optical_frame (provisional xacro chain)
T_BASE_OPT = (_tf((-0.1177, 0.0, 1.2055), (0.0, 0.95, -1.95)) @ _tf((0.0, 0.015, 0.0))
              @ _tf(rpy=(-math.pi / 2, 0.0, -math.pi / 2)))


def doc_to_base(p):
    x, y, z = p
    return np.array([-(y - 0.01), x, z + 0.005])


def _texture(marker_id):
    face = int(round(FACE_M * TEX_PX_PER_M))
    side = int(round(MARKER_M * TEX_PX_PER_M))
    d = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50)
    tex = np.full((face, face), 255, np.uint8)
    o = (face - side) // 2
    tex[o:o + side, o:o + side] = cv2.aruco.drawMarker(d, marker_id, side)
    return tex


def _tilt(v, axis, tilt_deg):
    """Rotate v by tilt_deg about the unit axis (Rodrigues)."""
    th = math.radians(tilt_deg)
    return v * math.cos(th) + np.cross(axis, v) * math.sin(th) + axis * (axis @ v) * (1 - math.cos(th))


def _homography(c_doc, yaw_doc_deg, n, tilt=None):
    """Texture pixel (x, y, 1) -> optical-frame point (3x3); texture pixel centres at integers.

    tilt = (axis_deg, tilt_deg): the top face turned by tilt_deg about its own centre, around the horizontal
    axis at axis_deg from the cube +x axis (counter-clockwise seen from above)."""
    R, t = T_BASE_OPT[:3, :3], T_BASE_OPT[:3, 3]
    top = doc_to_base(c_doc) + np.array([0.0, 0.0, FACE_M / 2])
    psi = math.radians(yaw_doc_deg + 90.0)                       # base yaw = doc yaw + 90
    ex = np.array([math.cos(psi), math.sin(psi), 0.0])
    ey = np.array([-math.sin(psi), math.cos(psi), 0.0])
    if tilt is not None:
        a = math.radians(tilt[0])
        axis = math.cos(a) * ex + math.sin(a) * ey
        ex, ey = _tilt(ex, axis, tilt[1]), _tilt(ey, axis, tilt[1])
    s = FACE_M / n
    r1 = R.T @ ex * s                                            # texture column -> +x
    r2 = -R.T @ ey * s                                           # texture row    -> -y (row 0 = +y)
    t0 = R.T @ (top - t) + (r1 + r2) * (0.5 - n / 2)
    return np.column_stack([r1, r2, t0])


def render_scene(cubes, *, blur_px=0.7, top_doc_z=TOP_DOC_Z):
    """cubes: [(doc_xyz, doc_yaw_deg, marker_id[, (tilt_axis_deg, tilt_deg)])]
    -> (gray (480, 848) uint8, depth_mm (480, 848) uint16). The depth is the horizontal plane at document z
    top_doc_z (default: the top of a cube lying on the table)."""
    K4 = np.array([[4 * K[0, 0], 0.0, 4 * K[0, 2] + 1.5], [0.0, 4 * K[1, 1], 4 * K[1, 2] + 1.5], [0.0, 0.0, 1.0]])
    big = np.full((4 * H, 4 * W), float(BACKGROUND), np.float32)
    for c_doc, yaw, mid, *tilt in cubes:
        tex = _texture(mid)
        n = tex.shape[0]
        Hm = K4 @ _homography(c_doc, yaw, n, tilt[0] if tilt else None)
        img = cv2.warpPerspective(tex.astype(np.float32), Hm, (4 * W, 4 * H), flags=cv2.INTER_LINEAR,
                                  borderMode=cv2.BORDER_CONSTANT, borderValue=0)
        mask = cv2.warpPerspective(np.ones((n, n), np.float32), Hm, (4 * W, 4 * H), flags=cv2.INTER_LINEAR,
                                   borderMode=cv2.BORDER_CONSTANT, borderValue=0)
        big = big * (1.0 - mask) + img
    g = cv2.resize(big, (W, H), interpolation=cv2.INTER_AREA)
    if blur_px > 0:
        g = cv2.GaussianBlur(g, (0, 0), blur_px)
    gray = np.clip(np.round(g), 0, 255).astype(np.uint8)

    R, t = T_BASE_OPT[:3, :3], T_BASE_OPT[:3, 3]
    u, v = np.meshgrid(np.arange(W, dtype=float), np.arange(H, dtype=float))
    rays_z = (R[2, 0] * (u - K[0, 2]) / K[0, 0] + R[2, 1] * (v - K[1, 2]) / K[1, 1] + R[2, 2])
    plane_z = top_doc_z + 0.005                                  # base z of the cube tops
    dist = (plane_z - t[2]) / rays_z                             # optical z (ray has optical z = 1)
    depth = np.where(dist > 0, np.round(dist * 1000.0), 0).astype(np.uint16)
    return gray, depth
