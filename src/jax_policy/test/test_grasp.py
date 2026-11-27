"""Plan 4 Task 4: grasp-stage controllers (README 7.5-7.8)."""
import numpy as np
from conftest import URDF, pregrasp_00_q14, rot_angle_deg

from jax_policy.constants import DT, LIMITS_V3_RAD, Q_L_DEG
from jax_policy.grasp import DoneCheck, FingerClose, LiftIK, ReturnL
from jax_policy.kinematics import Kinematics

ARM7 = list(range(7))


def test_close_moves_at_max_speed_until_touch():
    c = FingerClose()
    c.reset()
    g = c.step(np.zeros(6), np.zeros(11))
    assert np.allclose(g[:2], 0.15 * DT) and np.isclose(g[2], np.radians(-30) + 0.15 * DT)
    assert np.allclose(g[3:], 0.0)


def test_close_force_control_after_all_touch():
    c = FingerClose()
    c.reset()
    a, f = np.zeros(11), np.array([0.3, 0.3, 0.3, 0, 0, 0])    # S_f = S_t = 1.2 N -> targets 0.6, 0.6, 1.2
    g0 = c.step(f, a)
    g1 = c.step(f, a)
    assert np.isclose(g1[0] - g0[0], 0.0012 * 0.3) and np.isclose(g1[2] - g0[2], 0.0012 * 0.9)


def test_close_opens_on_too_much_force_and_stays_in_range():
    c = FingerClose()
    c.reset()
    a = np.zeros(11)
    for _ in range(600):
        g = c.step(np.zeros(6), a)                               # never touches: closes to the limits
    assert np.allclose(np.degrees(g[:3]), [30, 30, 0])
    g2 = c.step(np.array([5.0, 0, 0, 5.0, 0, 0]), a)            # finger 1 at 10 N, others not touching
    assert g2[0] < g[0] and np.isclose(g2[0], g[0] - 0.15 * DT)  # only finger 1 is "on": opens at max rate


def test_close_curls():
    c = FingerClose()
    c.reset()
    a = np.zeros(11)
    a[8], a[10] = 0.5, 2.0
    g = c.step(np.zeros(6), a)
    assert np.allclose(np.degrees(g[3:]), [30, 30, 60])


def test_lift_ik_up():                            # a0 = -1 for 1 s -> tip mid +0.035 m, hand orientation held
    k = Kinematics(URDF)
    q0 = pregrasp_00_q14()
    q = q0.copy()
    ik = LiftIK(k)
    ik.start(q)
    a = np.zeros(11)
    a[0] = -1.0
    for _ in range(60):
        q[ARM7] = ik.step(q, a)
    f0, f1 = k.fk(q0), k.fk(q)
    assert abs((f1.tip_mid - f0.tip_mid)[2] - 0.035) < 0.003, f1.tip_mid - f0.tip_mid
    assert np.linalg.norm((f1.tip_mid - f0.tip_mid)[:2]) < 0.003
    assert rot_angle_deg(f0.hand_R, f1.hand_R) < 1.0 and q[1] == q0[1]


def test_lift_ik_zero_action_holds():
    k = Kinematics(URDF)
    q = pregrasp_00_q14()
    ik = LiftIK(k)
    ik.start(q)
    for _ in range(30):
        out = ik.step(q, np.zeros(11))
    assert np.allclose(out, q[ARM7], atol=1e-6)


def test_ik_respects_limits():
    k = Kinematics(URDF)
    q = pregrasp_00_q14()
    lim = LIMITS_V3_RAD.copy()
    lim[:7, 0], lim[:7, 1] = q[:7] - np.radians(0.5), q[:7] + np.radians(0.5)   # +-0.5 deg box around the start
    ik = LiftIK(k, limits_rad=lim)
    ik.start(q)
    a = np.zeros(11)
    a[0] = -1.0
    for _ in range(120):
        out = ik.step(q, a)
        assert np.all(out >= lim[:7, 0] - 1e-12) and np.all(out <= lim[:7, 1] + 1e-12)
        q[ARM7] = out
    assert np.any(np.isclose(out, lim[:7, 0]) | np.isclose(out, lim[:7, 1]))   # it did hit a bound


def test_return_to_L():
    r = ReturnL()
    r.start(np.zeros(7))
    first = r.step()
    assert np.allclose(first, 0.0)                # starts where the lift left the arm
    for _ in range(150):
        out = r.step()
    assert np.allclose(np.degrees(out), Q_L_DEG, atol=1e-6) and r.finished


def test_done_needs_30_steps():
    f, q = np.array([0, 0, 0, 0.5, 0, 0.5]), np.radians(Q_L_DEG)
    d = DoneCheck()
    assert not any(d.step(True, q, 0.05, f) for _ in range(29)) and d.step(True, q, 0.05, f)
    d = DoneCheck()
    assert not any(DoneCheck().step(True, q, 0.03, f) for _ in range(40))      # rise < 4 cm
    d = DoneCheck()
    assert not any(d.step(True, q, 0.05, np.array([0, 0, 0, 0.5, 0, 0])) for _ in range(40))   # no thumb
    d = DoneCheck()
    assert not any(d.step(False, q, 0.05, f) for _ in range(40))               # return not finished


def test_done_needs_still_arm():
    f, q = np.array([0, 0, 0, 0.5, 0, 0.5]), np.radians(np.array(Q_L_DEG))
    d = DoneCheck()
    for i in range(40):
        assert not d.step(True, q + np.radians(0.06) * i, 0.05, f)              # 0.06 deg per step: moving
