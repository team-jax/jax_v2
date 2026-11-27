"""Plan 4 Task 1: raise path and lookup tables against the model README 7.1, 7.3, 8.1, 10."""
import numpy as np

from jax_policy.constants import DT
from jax_policy.raise_path import RaiseFilter, p_geo, push_delta, thumb_first

KNOTS_00 = {  # README 7.1 "기준 큐브 (0, 0)의 매듭 명령값" (P_geo + S, deg, e = 0)
    5.0: [-37.15, 0, 1.38, 62.86, -5.19, 55.39, -8.87, -170.1],
    6.2: [-32.29, 0, 1.40, 62.75, -5.10, 50.55, -8.95, -170.1],
    8.0: [-24.13, 0, 1.33, 60.31, -5.33, 44.94, -8.84, -170.1]}


def test_raise_knots_reference_cube(tables):
    for t, want in KNOTS_00.items():
        got = np.degrees(p_geo(t) + tables.raise_shift(t, 0.0, 0.0))
        assert np.allclose(got, want, atol=0.01), (t, got)


def test_raise_start_and_hold(tables):
    assert np.allclose(p_geo(0.0) + tables.raise_shift(0.0, 0.0, 0.0), 0.0)
    assert np.allclose(p_geo(9.0), p_geo(8.0))
    assert np.allclose(tables.raise_shift(9.0, .01, .1), tables.raise_shift(8.0, .01, .1))


def test_push_delta_readme_examples(tables):      # README 7.3 examples were made with F from basec only
    ex = {(0, 0): [7.33, 0, 0.20, -1.86, -0.02, -5.46, 12.52, 0],
          (0, -0.10): [7.75, 0, -2.00, -2.69, -0.21, -5.05, 11.45, 0],
          (0, 0.20): [9.95, 0, 5.62, -5.35, -0.85, -3.36, 16.79, 0],
          (0.02, -0.28): [15.38, 0, -14.16, -13.01, 2.10, 3.29, 0.51, 0]}
    for (dx, dy), want in ex.items():
        f = tables.pregrasp_end(dx, dy, e=0.0) - tables.raise_shift(8.0, dx, dy, e=0.0)
        f[6] += np.radians(12.0)
        assert np.allclose(np.degrees(f), want, atol=0.01), (dx, dy, np.degrees(f))


def test_push_delta_final_rule(tables):
    """Pre-grasp lowered 1.0 cm (user decision 2026-11-27; README 25550 rule: 0.5 cm): F blended at
    e_F = max(e - 0.010, -0.01). In the MuJoCo sweep finger 1 (the top finger) then touched the cube in
    15/15 runs instead of 12/15, with 15/15 grasps done (1.5 cm failed at the edge cell (-0.12, +0.16))."""
    for dx, dy in [(0, 0), (0.02, -0.28), (-0.12, 0.16)]:
        want = tables.pregrasp_end(dx, dy, -0.010) - tables.raise_shift(8.0, dx, dy, 0.0)
        want[6] += np.radians(12.0)
        assert np.allclose(push_delta(tables, dx, dy), want, atol=1e-9), (dx, dy)
    # a table measured 0.5 cm lower (e = -0.005) stays at the README floor -0.01
    want = tables.pregrasp_end(0, 0, -0.010) - tables.raise_shift(8.0, 0, 0, -0.005)
    want[6] += np.radians(12.0)
    assert np.allclose(push_delta(tables, 0, 0, e=-0.005), want, atol=1e-9)


def test_pregrasp_hand_half_a_centimetre_lower_than_the_readme_rule(tables):
    from conftest import URDF
    from jax_policy.constants import ARM_IDS
    from jax_policy.kinematics import Kinematics
    from jax_policy.raise_path import p_geo
    k = Kinematics(URDF)
    end8 = p_geo(8.0) + tables.raise_shift(8.0, 0, 0)

    def tip_z(delta):
        q = np.zeros(14)
        q[list(ARM_IDS)] = end8 + delta
        q[12] = np.radians(-30)
        return k.fk(q).tip_mid[2]
    readme = tables.pregrasp_end(0, 0, -0.005) - tables.raise_shift(8.0, 0, 0)
    readme[6] += np.radians(12.0)
    assert abs((tip_z(push_delta(tables, 0, 0)) - tip_z(readme)) + 0.005) < 0.002


def test_theta_examples(tables):                  # README 8.1
    for (dx, dy), th in {(0, 0): 0.0, (0, -0.10): 15.9, (0, 0.20): -33.8, (0.02, -0.28): 57.6,
                         (0.02, 0.28): -54.6}.items():
        assert abs(tables.theta_deg(dx, dy) - th) < 0.1, (dx, dy, tables.theta_deg(dx, dy))


def test_reachable_edges(tables):                 # README 10: x 0 -> y -0.26..+0.28; x -0.14 -> y -0.10..+0.08
    assert tables.reachable(0.0, 0.0) and tables.reachable(0.0, 0.28) and not tables.reachable(0.0, 0.30)
    assert tables.reachable(-0.14, 0.0) and not tables.reachable(-0.14, 0.12) and not tables.reachable(-0.16, 0.0)
    assert not tables.reachable(0.05, 0.0)        # outside the grid entirely


def test_raise_filter_rate_limit():
    f = RaiseFilter()
    s = f.step(np.radians([90, 0, 0, 0, 0, 0, 0, -170.0]))
    assert abs(s[0] - 0.5 * DT) < 1e-9            # arm joint: rate-limited
    assert abs(s[7] - 0.15 * np.radians(-170.0)) < 1e-9   # RotationBody: low-pass only


def test_thumb_first():
    assert thumb_first(1.0) == 0.0 and abs(np.degrees(thumb_first(4.0)) + 30.0) < 1e-9
