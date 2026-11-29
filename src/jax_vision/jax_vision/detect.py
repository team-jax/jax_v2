"""Cube pose from the ArUco marker on its top face (docs/ARCHITECTURE.md §5.3, plan 6). No ROS here.

Method (no PnP, plan 6 design decision 1): marker corners (CORNER_REFINE_CONTOUR) + median of the aligned
depth inside the marker -> marker centre in base_link through the camera pose; the corners are back-projected
onto the horizontal plane at that height for the yaw. The cube lies flat: centre = marker centre - top_to_center
along base z.
"""
import math
from dataclasses import dataclass

import cv2
import numpy as np

BORDER_PX = 4               # a corner closer than this to the image edge -> rejected
INNER_SHRINK = 0.5          # depth is read inside the marker shrunk by this factor around its centre
MIN_DEPTH_FRACTION = 0.5    # at least this fraction of that area must have depth
SIDE_TOL = 0.2              # back-projected sides within (1 +- SIDE_TOL) * size_m. Kept at 0.2: the simulator
                            # measures -6.5 %..-1.3 % (120 poses, 2026-11-27), not well inside 10 %.

# Workspace / height gates (final review): a false ID-0 decode in clutter must not pass as the cube.
TABLE_TOP_Z = 1.2125 - 0.4725   # base_link: shoulder axis (URDF_1109) - shoulder-to-table 47.25 cm = 0.740 m
LOWEST_TABLE_M = 0.040      # a table may be this much under TABLE_TOP_Z (jax_policy.table_shift D_MAX_M); the cube's height
                            # against the entered table height is robot_service's check (cube_height_problem)
MIN_OVER_TABLE_M = 0.025 - LOWEST_TABLE_M   # marker centre at least this far over TABLE_TOP_Z: on the lowest table halfway
                            # between a marker lying on it (0) and a lying cube's (0.050), 25 mm margin (TODO #4)
MAX_OVER_TABLE_M = 0.30     # ... and at most this far (lifted cube: top ~0.21 m over the table, README 7.8)
REACH_REF_DOC = (-0.285, 0.26)   # model README 10 reach area (reach_mask_v65), document frame (m)
REACH_DX = (-0.20, 0.04)
REACH_DY = (-0.30, 0.30)
REACH_MARGIN_M = 0.05
# Tilt gate (final review): the corners are back-projected onto a horizontal plane, so a tilted face shows up as
# a non-square quad (unequal side pairs or skewed corners). The deviation grows with the view slope |v| =
# cot(elevation) of the ray, so it is divided by it: tilt ~ atan(squareness / |v|). Geometric sweep over the
# reach area (2026-11-27): every 2-10 deg tilt <= 12.3 deg, > 99.5 % of 20-40 deg tilts above 13 deg. The rest are
# tilts toward the camera at steep views that look like a smaller tilt away (Necker ambiguity of a 40 px marker).
MAX_TILT_DEG = 13.0
MIN_VIEW_SLOPE = 0.2        # floor for |v| (a camera looking straight down cannot see tilt this way)


@dataclass(frozen=True)
class MarkerSpec:
    dictionary: str = "DICT_4X4_50"     # cv2.aruco constant name (TODO #12, provisional)
    marker_id: int = 0
    size_m: float = 0.040               # black square side
    top_to_center_m: float = 0.025      # marker plane -> cube centre (50 mm cube)


@dataclass
class CubeDetection:
    valid: bool
    position: np.ndarray | None         # (3,) cube centre in base_link (m); None when not valid
    yaw_deg: float                      # folded to [-45, 45); 0.0 when not valid
    confidence: float                   # depth fraction on the marker; 0.0 when not valid
    reason: str                         # "" when valid


def _base_to_doc_xy(p):
    """base_link sits at document (0, 0.01, -0.005), turned -90 deg about z: base x = -doc y, base y = doc x."""
    return float(p[1]), 0.01 - float(p[0])


def invalid(reason: str) -> CubeDetection:
    return CubeDetection(False, None, 0.0, 0.0, reason)


def fold_yaw_deg(a: float) -> float:
    """Fold an angle (deg) of a 4-fold symmetric cube to [-45, 45)."""
    return float((a + 45.0) % 90.0 - 45.0)


_PARAMS = None


def _params():
    global _PARAMS
    if _PARAMS is None:
        p = cv2.aruco.DetectorParameters_create()
        p.cornerRefinementMethod = cv2.aruco.CORNER_REFINE_CONTOUR
        p.minDistanceToBorder = 0           # our own BORDER_PX check decides
        _PARAMS = p
    return _PARAMS


def find_marker(gray: np.ndarray, spec: MarkerSpec) -> tuple[np.ndarray | None, str]:
    """(4, 2) float64 corners in ArUco order (marker TL, TR, BR, BL), or (None, reason)."""
    d = cv2.aruco.getPredefinedDictionary(getattr(cv2.aruco, spec.dictionary))
    corners, ids, _ = cv2.aruco.detectMarkers(gray, d, parameters=_params())
    found = [] if ids is None else [c.reshape(4, 2) for c, i in zip(corners, ids.ravel()) if int(i) == spec.marker_id]
    if not found:
        return None, "marker not seen"
    if len(found) > 1:
        return None, f"marker {spec.marker_id} seen {len(found)} times"
    c = found[0].astype(np.float64)
    h, w = gray.shape[:2]
    if (c[:, 0].min() < BORDER_PX or c[:, 1].min() < BORDER_PX
            or c[:, 0].max() > w - 1 - BORDER_PX or c[:, 1].max() > h - 1 - BORDER_PX):
        return None, "marker at the image border"
    return c, ""


def _intersect(p0, p1, p2, p3):
    """Intersection of lines p0-p2 and p1-p3 (the marker diagonals) in the image."""
    d1, d2 = p2 - p0, p3 - p1
    den = d1[0] * d2[1] - d1[1] * d2[0]
    if abs(den) < 1e-12:
        return None
    s = ((p1[0] - p0[0]) * d2[1] - (p1[1] - p0[1]) * d2[0]) / den
    return p0 + s * d1


def locate_cube(corners: np.ndarray, depth_mm: np.ndarray, K: np.ndarray, T_base_opt: np.ndarray,
                spec: MarkerSpec) -> CubeDetection:
    fx, fy, cx, cy = K[0, 0], K[1, 1], K[0, 2], K[1, 2]
    R, t = T_base_opt[:3, :3], T_base_opt[:3, 3]
    c = np.asarray(corners, np.float64)
    centre = _intersect(c[0], c[1], c[2], c[3])
    if centre is None:
        return invalid("degenerate marker corners")
    uc, vc = centre

    inner = centre + INNER_SHRINK * (c - centre)
    mask = np.zeros(depth_mm.shape[:2], np.uint8)
    cv2.fillConvexPoly(mask, np.round(inner).astype(np.int32), 1)
    vals = depth_mm[mask > 0]
    n = int(vals.size)
    good = vals[vals > 0]
    k = int(good.size)
    if n == 0 or k / n < MIN_DEPTH_FRACTION:
        return invalid(f"no depth on the marker ({k}/{n} px)")
    z = float(np.median(good)) / 1000.0

    ray_c = R @ np.array([(uc - cx) / fx, (vc - cy) / fy, 1.0])
    m_b = z * ray_c + t
    over = m_b[2] - TABLE_TOP_Z
    if over < MIN_OVER_TABLE_M:
        return invalid(f"marker too low: {1000 * over:.0f} mm over the table, minimum {1000 * MIN_OVER_TABLE_M:.0f} mm")
    if over > MAX_OVER_TABLE_M:
        return invalid(f"marker too high: {1000 * over:.0f} mm over the table, maximum {1000 * MAX_OVER_TABLE_M:.0f} mm")
    x_doc, y_doc = _base_to_doc_xy(m_b)
    dx, dy = x_doc - REACH_REF_DOC[0], y_doc - REACH_REF_DOC[1]
    if not (REACH_DX[0] - REACH_MARGIN_M <= dx <= REACH_DX[1] + REACH_MARGIN_M
            and REACH_DY[0] - REACH_MARGIN_M <= dy <= REACH_DY[1] + REACH_MARGIN_M):
        return invalid(f"cube outside the reach area: document ({x_doc:.3f}, {y_doc:.3f}) m")
    P = []
    for u, v in c:
        r = R @ np.array([(u - cx) / fx, (v - cy) / fy, 1.0])
        s = (m_b[2] - t[2]) / r[2] if abs(r[2]) > 1e-12 else -1.0
        if s <= 0:
            return invalid("marker corner ray misses the marker plane")
        P.append(t + s * r)
    P = np.array(P)
    e_x = (P[1] - P[0]) + (P[2] - P[3])
    e_y = (P[0] - P[3]) + (P[1] - P[2])
    squareness = (math.hypot(-e_x[1] - e_y[0], e_x[0] - e_y[1])            # |rot90(e_x) - e_y|
                  / ((math.hypot(e_x[0], e_x[1]) + math.hypot(e_y[0], e_y[1])) / 2))
    slope = max(math.hypot(ray_c[0], ray_c[1]) / abs(ray_c[2]), MIN_VIEW_SLOPE)
    tilt = math.degrees(math.atan(squareness / slope))
    if tilt > MAX_TILT_DEG:
        return invalid(f"marker tilted: ~{tilt:.0f} deg, maximum {MAX_TILT_DEG:.0f} deg")
    sides = [float(np.linalg.norm(P[(i + 1) % 4] - P[i])) for i in range(4)]
    lo, hi = (1 - SIDE_TOL) * spec.size_m, (1 + SIDE_TOL) * spec.size_m
    if min(sides) < lo or max(sides) > hi:
        return invalid(f"marker side {1000 * min(sides):.1f}..{1000 * max(sides):.1f} mm, "
                       f"expected {1000 * spec.size_m:.1f} mm")

    a_x, a_y = math.atan2(e_x[1], e_x[0]), math.atan2(e_y[1], e_y[0])
    yaw = math.degrees(math.atan2(math.sin(4 * a_x) + math.sin(4 * a_y), math.cos(4 * a_x) + math.cos(4 * a_y)) / 4)
    position = m_b - np.array([0.0, 0.0, spec.top_to_center_m])
    return CubeDetection(True, position, fold_yaw_deg(yaw), k / n, "")


def detect_cube(gray, depth_mm, K, T_base_opt, spec: MarkerSpec = MarkerSpec()) -> CubeDetection:
    corners, why = find_marker(gray, spec)
    if corners is None:
        return invalid(why)
    return locate_cube(corners, depth_mm, np.asarray(K, np.float64), np.asarray(T_base_opt, np.float64), spec)
