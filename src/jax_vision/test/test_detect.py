"""jax_vision.detect on synthetic images (plan 6 Task 1)."""
import numpy as np
import pytest

from jax_vision.detect import MarkerSpec, detect_cube, find_marker, fold_yaw_deg
from synth import K, REF, T_BASE_OPT, doc_to_base, render_scene


def cube(dx, dy):
    return (REF[0] + dx, REF[1] + dy, REF[2])


def errors(det, c_doc, yaw_doc):          # (mm, deg); base yaw = doc yaw + 90 -> same folded value
    return 1000 * np.linalg.norm(det.position - doc_to_base(c_doc)), abs(fold_yaw_deg(det.yaw_deg - yaw_doc))


@pytest.mark.parametrize("dx,dy", [(0, 0), (0.02, 0.28), (-0.14, -0.10), (-0.14, 0.08), (0, -0.22), (-0.06, 0.12)])
@pytest.mark.parametrize("yaw", [0.0, 30.0, -40.0])
def test_cube_pose_in_range(dx, dy, yaw):            # README 10 range corners + middle
    g, d = render_scene([(cube(dx, dy), yaw, 0)])
    det = detect_cube(g, d, K, T_BASE_OPT)
    assert det.valid, det.reason
    e_mm, e_deg = errors(det, cube(dx, dy), yaw)
    assert e_mm <= 2.0 and e_deg <= 1.0, (e_mm, e_deg)
    assert det.confidence >= 0.9 and -45.0 <= det.yaw_deg < 45.0


def test_fold_yaw():
    assert fold_yaw_deg(44.9) == pytest.approx(44.9) and fold_yaw_deg(45.0) == -45.0 and fold_yaw_deg(-45.0) == -45.0
    assert fold_yaw_deg(100.0) == pytest.approx(10.0) and fold_yaw_deg(-50.0) == pytest.approx(40.0)


def test_yaw_sign_ccw_positive():                    # counter-clockwise seen from above is +
    for yaw, want in ((20.0, 20.0), (-20.0, -20.0), (50.0, -40.0)):
        g, d = render_scene([(REF, yaw, 0)])
        assert abs(fold_yaw_deg(detect_cube(g, d, K, T_BASE_OPT).yaw_deg - want)) <= 1.0


def test_not_seen():
    g, d = render_scene([])
    det = detect_cube(g, d, K, T_BASE_OPT)
    assert (det.valid, det.reason, det.position, det.confidence) == (False, "marker not seen", None, 0.0)


def bbox(corners):
    x0, y0 = np.floor(corners.min(axis=0)).astype(int)
    x1, y1 = np.ceil(corners.max(axis=0)).astype(int)
    return x0, y0, x1, y1


def test_partly_covered_marker_is_not_seen():        # a finger (grey bar, value 90) over the middle third
    g, d = render_scene([(REF, 0.0, 0)])
    c, _ = find_marker(g, MarkerSpec())
    assert c is not None
    x0, y0, x1, y1 = bbox(c)
    w = x1 - x0
    g2 = g.copy()
    g2[y0 - 2:y1 + 3, x0 + w // 3:x0 + 2 * w // 3 + 1] = 90
    det = detect_cube(g2, d, K, T_BASE_OPT)
    assert not det.valid and det.reason == "marker not seen", det.reason


def test_marker_cut_by_edge_not_seen():              # roll the image so the marker centre is at x = 0, wrapped strip = 40
    g, d = render_scene([(REF, 0.0, 0)])
    c, _ = find_marker(g, MarkerSpec())
    cx = int(round(c[:, 0].mean()))
    g2 = np.roll(g, -cx, axis=1)
    g2[:, g.shape[1] - cx:] = 40
    det = detect_cube(g2, d, K, T_BASE_OPT)
    assert not det.valid and det.reason == "marker not seen", det.reason


def test_marker_at_border_rejected():                # whole marker inside, leftmost corner at x ~ 2 px
    g, _ = render_scene([(REF, 0.0, 0)])
    c, _ = find_marker(g, MarkerSpec())
    g2 = np.roll(g, -int(np.floor(c[:, 0].min())) + 2, axis=1)
    c2, why = find_marker(g2, MarkerSpec())
    assert c2 is None and why == "marker at the image border"


def test_other_ids_ignored():                        # ID 1 cube 9 cm away; ID 1 alone -> not seen
    g, d = render_scene([(REF, 0.0, 0), (cube(0, 0.09), 20.0, 1)])
    det = detect_cube(g, d, K, T_BASE_OPT)
    assert det.valid and errors(det, REF, 0.0)[0] <= 2.0
    g, d = render_scene([(cube(0, 0.09), 20.0, 1)])
    assert detect_cube(g, d, K, T_BASE_OPT).reason == "marker not seen"


def test_two_cube_markers_rejected():
    g, d = render_scene([(REF, 0.0, 0), (cube(0, 0.09), 20.0, 0)])
    assert detect_cube(g, d, K, T_BASE_OPT).reason == "marker 0 seen 2 times"


def test_depth_hole():
    g, d = render_scene([(REF, 0.0, 0)])
    c, _ = find_marker(g, MarkerSpec())
    x0, y0, x1, y1 = bbox(c)
    d2 = d.copy()
    d2[y0 - 3:y1 + 4, x0 - 3:x1 + 4] = 0
    det = detect_cube(g, d2, K, T_BASE_OPT)
    assert not det.valid and det.reason.startswith("no depth on the marker"), det.reason
    assert det.position is None and det.confidence == 0.0
    d3 = d.copy()
    d3[y0:y1 + 1, x0:x1 + 1:3] = 0                    # every third column of the bbox
    det = detect_cube(g, d3, K, T_BASE_OPT)
    assert det.valid, det.reason
    assert 0.6 <= det.confidence <= 0.75 and errors(det, REF, 0.0)[0] <= 2.0, (det.confidence, errors(det, REF, 0.0))


def test_wrong_marker_size_rejected():               # 40 mm marker read with a 30 mm spec (TODO #12 mix-up)
    g, d = render_scene([(REF, 0.0, 0)])
    det = detect_cube(g, d, K, T_BASE_OPT, MarkerSpec(size_m=0.030))
    assert not det.valid and det.reason.startswith("marker side")


# ---------------------------------------------------------------- final review: workspace / height and tilt gates
def test_marker_too_low_rejected():                  # 3 cm below a cube top on the LOWEST table (-4 cm): clutter, false ID 0
    g, d = render_scene([((REF[0], REF[1], 0.69), 0.0, 0)], top_doc_z=0.715)
    det = detect_cube(g, d, K, T_BASE_OPT)
    assert not det.valid and det.reason.startswith("marker too low"), det.reason


def test_marker_too_high_rejected():                 # marker 0.32 m over the table (lifted ~0.21 m at most, README 7.8)
    g, d = render_scene([((-0.20, 0.14, 1.03), 0.0, 0)], top_doc_z=1.055)
    det = detect_cube(g, d, K, T_BASE_OPT)
    assert not det.valid and det.reason.startswith("marker too high"), det.reason


@pytest.mark.parametrize("x,y", [(-0.56, 0.26), (-0.16, 0.30)])   # beyond reach area + 5 cm margin (far x, near x)
def test_cube_outside_reach_area_rejected(x, y):
    g, d = render_scene([((x, y, 0.76), 0.0, 0)])
    det = detect_cube(g, d, K, T_BASE_OPT)
    assert not det.valid and det.reason.startswith("cube outside the reach area"), det.reason


@pytest.mark.parametrize("axis", range(0, 360, 30))
def test_tilted_30_deg_rejected(axis):               # a cube turned in the hand: 25 mm x sin(30) = 12 mm off
    g, d = render_scene([(REF, 0.0, 0, (axis, 30.0))])
    det = detect_cube(g, d, K, T_BASE_OPT)
    assert not det.valid and det.position is None, (axis, det.reason)


@pytest.mark.parametrize("axis", [0, 60, 90])        # these keep every side within +-20 %: only the tilt gate sees them
def test_tilted_30_deg_named_by_tilt_gate(axis):
    g, d = render_scene([(REF, 0.0, 0, (axis, 30.0))])
    assert detect_cube(g, d, K, T_BASE_OPT).reason.startswith("marker tilted")


@pytest.mark.parametrize("axis", range(0, 360, 30))
def test_tilted_10_deg_still_valid(axis):
    g, d = render_scene([(REF, 0.0, 0, (axis, 10.0))])
    det = detect_cube(g, d, K, T_BASE_OPT)
    assert det.valid, (axis, det.reason)


@pytest.mark.parametrize("over_mm,valid", [(-7, True), (-20, False)])   # lowest table (-40 mm) + 25 mm: halfway to a lying marker
def test_height_floor_between_table_and_lying_marker(over_mm, valid):
    top = 0.735 + over_mm / 1000                     # document z of the marker centre (table top 0.735)
    g, d = render_scene([((REF[0], REF[1], top - 0.025), 0.0, 0)], top_doc_z=top)
    det = detect_cube(g, d, K, T_BASE_OPT)
    assert det.valid == valid, det.reason
    assert valid or det.reason.startswith("marker too low"), det.reason
