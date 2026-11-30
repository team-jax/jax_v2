"""Plan 5 Task 1: grasp_logic (frames, cube sources, start check, tracking monitor), no ROS."""
import math

import numpy as np
import pytest

from jax_policy.constants import DT, JOINTS
from jax_robot.grasp_logic import (LOWER_AK45_RAD_S, LOWER_SERVO_RAD_S, Calibration, CarryJudge, GraspError, base_to_doc_vector, zero_lost, LowerPath, ManualCube, SimTruthCube,
                                   TrackingMonitor, VisionCube, base_to_doc, check_start, cube_height_problem, doc_to_base,
                                   fold45, hand_up, lower_arm_problem, lower_start_problem, table_dz, yaw_deg_from_quat_wxyz)


def test_frames_round_trip_and_reference():
    ref_doc = np.array([-0.285, 0.26, 0.760])
    assert np.allclose(doc_to_base(ref_doc), [-0.25, -0.285, 0.765])      # base x = world -y, base y = world x
    assert np.allclose(base_to_doc(doc_to_base(ref_doc)), ref_doc)


def test_fold45():
    assert [fold45(d) for d in (0, 44, 46, -46, 90, 135, -45)] == pytest.approx([0, 44, -44, 44, 0, -45, -45])


def test_yaw_from_quat():
    q = [math.cos(math.radians(15)), 0, 0, math.sin(math.radians(15))]   # 30 deg about z
    assert yaw_deg_from_quat_wxyz(q) == pytest.approx(30.0)


def test_vision_resends_last_valid_frame_with_its_stamp():
    v = VisionCube()
    v.on_msg(stamp_s=1.0, valid=True, pos_base=doc_to_base([-0.285, 0.26, 0.76]), yaw_deg=10.0)
    assert v.start(now_s=1.2)[1] == pytest.approx(10.0)
    s1 = v.sample(1.25, None, None)
    s2 = v.sample(1.27, None, None)                                      # no new frame between ticks
    assert s1[0] == s2[0] == 1.0 and np.allclose(s2[1], [-0.285, 0.26, 0.76])
    v.on_msg(stamp_s=1.3, valid=False, pos_base=None, yaw_deg=0.0)
    assert v.sample(1.31, None, None)[1] is None


def test_vision_start_needs_fresh_valid():
    v = VisionCube()
    with pytest.raises(GraspError, match="no cube"):
        v.start(now_s=5.0)
    v.on_msg(stamp_s=1.0, valid=True, pos_base=np.zeros(3), yaw_deg=0.0)
    with pytest.raises(GraspError, match="old"):
        v.start(now_s=1.6)


def test_vision_latest_invalid_refuses_start():
    v = VisionCube()
    v.on_msg(stamp_s=1.0, valid=True, pos_base=np.zeros(3), yaw_deg=0.0)
    v.on_msg(stamp_s=1.1, valid=False, pos_base=None, yaw_deg=0.0)
    with pytest.raises(GraspError, match="no cube"):
        v.start(now_s=1.2)


def test_vision_stale_stream_counts_as_missing():
    """Ruling (ledger): a valid frame older than 0.5 s is not re-sent, so a dead vision_node shows up in
    missing_steps instead of freezing the cube forever."""
    v = VisionCube()
    v.on_msg(stamp_s=1.0, valid=True, pos_base=np.zeros(3), yaw_deg=0.0)
    assert v.sample(1.4, None, None)[1] is not None
    assert v.sample(1.6, None, None)[1] is None


def test_sim_truth_start_and_sample():
    s = SimTruthCube()
    with pytest.raises(GraspError, match="no cube"):
        s.start(now_s=1.0)
    q = [math.cos(math.radians(30)), 0, 0, math.sin(math.radians(30))]   # 60 deg -> folds to -30
    s.on_msg(stamp_s=2.0, pos_doc=np.array([-0.3, 0.25, 0.76]), quat_wxyz=q)
    pos, yaw = s.start(now_s=2.1)
    assert np.allclose(pos, [-0.3, 0.25, 0.76]) and yaw == pytest.approx(-30.0)
    stamp, p = s.sample(2.2, None, None)
    assert stamp == 2.0 and np.allclose(p, [-0.3, 0.25, 0.76])
    with pytest.raises(GraspError, match="old"):
        s.start(now_s=2.6)


def test_manual_cube_follows_tip_after_grip():
    m = ManualCube(0.0, 0.0, 5.0)
    pos, yaw = m.start(now_s=0.0)
    assert np.allclose(pos, [-0.285, 0.26, 0.76]) and yaw == 5.0
    assert np.allclose(m.sample(0.1, np.zeros(6), np.array([-0.3, 0.27, 0.80]))[1], pos)        # not gripped yet
    grip = np.array([0, 0, 0, 0.4, 0.4, 0.4])
    m.sample(0.2, grip, np.array([-0.30, 0.27, 0.80]))                                            # offset latched
    assert np.allclose(m.sample(0.3, grip, np.array([-0.30, 0.27, 0.85]))[1], pos + [0, 0, 0.05])


def test_manual_cube_latches_on_thumb_and_one_finger():
    """Ruling (ledger): latch on the README 7.8 grip (thumb + finger 1 or 2 >= 0.3 N), not on all three digits:
    in the stack finger 1 often stays under 0.3 N while thumb + finger 2 already lift the cube, and a late latch
    left the estimate ~3 cm under the real cube until the policy dropped it."""
    m = ManualCube(0.0, 0.0, 0.0)
    pos, _ = m.start(now_s=0.0)
    thumb_f2 = np.array([0.0, 0.0, 0.0, 0.1, 2.0, 2.4])                 # finger 1 at 0.1 N
    m.sample(0.1, thumb_f2, np.array([-0.30, 0.27, 0.80]))
    assert np.allclose(m.sample(0.2, thumb_f2, np.array([-0.30, 0.27, 0.83]))[1], pos + [0, 0, 0.03])
    no_thumb = ManualCube(0.0, 0.0, 0.0)
    no_thumb.start(now_s=0.0)
    no_thumb.sample(0.1, np.array([0, 0, 0, 2.0, 2.0, 0.1]), np.array([-0.30, 0.27, 0.80]))
    assert np.allclose(no_thumb.sample(0.2, np.zeros(6), np.array([-0.30, 0.27, 0.83]))[1], pos)


def test_manual_outside_reach_rejected():
    with pytest.raises(GraspError, match="reach"):
        ManualCube(0.10, 0.0, 0.0).start(now_s=0.0)


def test_check_start():
    q = {j: 0.0 for j in JOINTS}
    assert check_start(q) is None
    q["upper_arm_to_under_arm"] = math.radians(4.0)
    assert "upper_arm_to_under_arm" in check_start(q)
    del q["upper_arm_to_under_arm"]
    assert "missing" in check_start(q)


def test_tracking_monitor_needs_persistence():
    t = TrackingMonitor()
    cmd, meas = np.zeros(4), np.radians([0, 0, 0, 11.0])
    assert all(t.update(cmd, meas) is None for _ in range(29))        # 0.48 s
    assert "AK45 4" in t.update(cmd, meas)                               # 0.5 s
    assert TrackingMonitor().update(cmd, np.radians([0, 0, 0, 9.0])) is None


def test_tracking_monitor_resets_on_recovery():
    t = TrackingMonitor()
    cmd, bad, good = np.zeros(4), np.radians([11.0, 0, 0, 0]), np.zeros(4)
    for _ in range(29):
        assert t.update(cmd, bad) is None
    assert t.update(cmd, good) is None
    assert all(t.update(cmd, bad) is None for _ in range(29))


# ------------------------------------------------------------------ vision: fill while the hand hides the cube
GRIP = np.array([0.0, 0.5, 0.0, 0.0, 0.5, 0.5])        # finger 2 + thumb (README 7.8 grip), finger 1 light
TIP = np.array([-0.30, 0.27, 0.80])
CUBE_DOC = np.array([-0.30, 0.27, 0.77])                # 3 cm under the fingertip midpoint


def _vision_gripped(stamp=10.0):
    v = VisionCube()
    v.on_msg(stamp_s=stamp, valid=True, pos_base=doc_to_base(CUBE_DOC), yaw_deg=0.0)
    s = v.sample(stamp + 0.01, GRIP, TIP, chain_t=5.0)       # valid gripped frame -> offset latched
    assert s[0] == stamp and np.allclose(s[1], CUBE_DOC)
    return v


def test_vision_fills_while_unseen_and_gripping_following_the_tip():
    v = _vision_gripped()
    v.on_msg(stamp_s=10.1, valid=False, pos_base=None, yaw_deg=0.0)
    stamp, pos = v.sample(10.11, GRIP, TIP + [0, 0, 0.02], chain_t=5.1)
    assert np.allclose(pos, CUBE_DOC + [0, 0, 0.02])
    stamp2, pos2 = v.sample(10.13, GRIP, TIP + [0, 0, 0.03], chain_t=5.1 + 1 / 60)
    assert np.allclose(pos2, CUBE_DOC + [0, 0, 0.03])
    assert stamp2 - stamp == pytest.approx(1 / 60)            # chain-time steps between filled samples
    assert stamp > 10.0                                       # after the last real frame


def test_vision_fills_when_the_last_valid_frame_is_stale():
    v = _vision_gripped()
    assert np.allclose(v.sample(10.7, GRIP, TIP + [0, 0, 0.01], chain_t=5.7)[1], CUBE_DOC + [0, 0, 0.01])


def test_vision_stops_filling_when_the_grip_is_lost():
    v = _vision_gripped()
    v.on_msg(stamp_s=10.1, valid=False, pos_base=None, yaw_deg=0.0)
    assert v.sample(10.11, np.zeros(6), TIP, chain_t=5.1)[1] is None
    no_thumb = np.array([0.5, 0.5, 0.0, 0.5, 0.5, 0.1])
    assert v.sample(10.12, no_thumb, TIP, chain_t=5.12)[1] is None


def test_vision_fresh_frame_replaces_the_estimate():
    v = _vision_gripped()
    v.on_msg(stamp_s=10.1, valid=False, pos_base=None, yaw_deg=0.0)
    v.sample(10.11, GRIP, TIP + [0, 0, 0.02], chain_t=5.1)
    seen = CUBE_DOC + [0.01, 0, 0.05]
    v.on_msg(stamp_s=10.2, valid=True, pos_base=doc_to_base(seen), yaw_deg=0.0)
    s = v.sample(10.21, GRIP, TIP + [0, 0, 0.03], chain_t=5.2)
    assert s[0] == 10.2 and np.allclose(s[1], seen)
    v.on_msg(stamp_s=10.3, valid=False, pos_base=None, yaw_deg=0.0)      # offset re-latched from that frame
    assert np.allclose(v.sample(10.31, GRIP, TIP + [0, 0, 0.04], chain_t=5.3)[1],
                       seen + [0, 0, 0.01])


# ------------------------------------------------------------------ vision: marker hidden before the grip forms
# Live demo 2026-11-27: the closing fingers hid the marker 0.12 s before the grip formed, so no gripped frame ever
# came and nothing was latched. Ruling (ledger, coordinator 2026-11-27): at grip onset with no offset yet, latch
# from the newest valid frame when (a) the camera is alive (newest message of either kind <= STALE_S old), (b) the
# marker vanished while the camera ran (an invalid frame followed that valid frame within STALE_S) and (c) that
# frame is <= GRIP_LATCH_MAX_AGE_S = 1.5 s old. This replaces test_vision_no_fill_before_an_offset, which asserted
# None for exactly the failing case (hidden 0.1 s before the grip).
T0 = 20.0                                               # stamp of the last valid frame
FRAME = 1 / 30                                          # camera period
CHAIN0 = 15.0                                           # chain_t = now - CHAIN0
OPEN = np.zeros(6)
TIP_ON = TIP + [0.004, -0.003, -0.006]                  # fingertip midpoint at grip onset: moved since the last frame


def _seen_then_hidden(hidden_until, first_invalid=T0 + FRAME, every=FRAME):
    """Valid frames up to T0 while the hand is open (offset not latched), then invalid frames from first_invalid
    every `every` s up to hidden_until (every=None: only the first one), each sampled like a control tick."""
    v = VisionCube()
    for k in range(3, -1, -1):
        s = T0 - k * FRAME
        v.on_msg(stamp_s=s, valid=True, pos_base=doc_to_base(CUBE_DOC), yaw_deg=0.0)
        assert np.allclose(v.sample(s + 0.01, OPEN, TIP, chain_t=s + 0.01 - CHAIN0)[1], CUBE_DOC)
    s = first_invalid
    while s <= hidden_until + 1e-9:
        v.on_msg(stamp_s=s, valid=False, pos_base=None, yaw_deg=0.0)
        assert v.sample(s + 0.01, OPEN, TIP_ON, chain_t=s + 0.01 - CHAIN0)[1] is None     # unseen, not gripped
        if every is None:
            break
        s += every
    return v


def test_vision_grip_latch_max_age_is_named():
    from jax_robot import grasp_logic
    assert grasp_logic.GRIP_LATCH_MAX_AGE_S == 1.5


@pytest.mark.parametrize("grip_after", [0.1, 0.8, 1.4])
def test_vision_marker_hidden_before_the_grip_latches_at_grip_onset(grip_after):
    """At grip onset the fill is exactly the last seen position; after that it follows the fingertip midpoint:
    last_pos + (tip_mid_now - tip_mid_at_grip_onset). 0.1 s = the live run; 0.8 s = sim, hidden from the grasp
    start (MuJoCo probe: grip 0.65-0.75 s after the grasp start, + up to 0.1 s for the 10 Hz pressure)."""
    t_on = T0 + grip_after
    v = _seen_then_hidden(hidden_until=t_on - 0.01)
    s_on, p_on = v.sample(t_on, GRIP, TIP_ON, chain_t=t_on - CHAIN0)
    assert p_on is not None and np.allclose(p_on, CUBE_DOC)
    assert s_on > T0                                                   # after the last real frame
    for k in range(1, 4):
        now = t_on + k / 60
        v.on_msg(stamp_s=now - 0.01, valid=False, pos_base=None, yaw_deg=0.0)           # camera still running
        rise = np.array([0.001 * k, 0.0, 0.02 * k])
        s, p = v.sample(now, GRIP, TIP_ON + rise, chain_t=now - CHAIN0)
        assert np.allclose(p, CUBE_DOC + rise)
        assert s - s_on == pytest.approx(k / 60)                       # chain-time steps from the base frame


def test_vision_no_latch_at_grip_onset_when_the_camera_went_silent():
    """(a): one invalid frame, then nothing: at grip onset the newest message is 0.57 s old (> STALE_S)."""
    v = _seen_then_hidden(hidden_until=T0 + FRAME, every=None)
    assert v.sample(T0 + 0.6, GRIP, TIP_ON, chain_t=T0 + 0.6 - CHAIN0)[1] is None
    assert v.sample(T0 + 0.62, GRIP, TIP_ON + [0, 0, 0.01], chain_t=T0 + 0.62 - CHAIN0)[1] is None


def test_vision_no_latch_when_the_stream_went_stale_before_the_marker_vanished():
    """(b): the first invalid frame came 0.6 s after the last valid one (> STALE_S): the camera stalled, so the
    marker may have vanished long before; the camera is alive again at grip onset."""
    v = _seen_then_hidden(hidden_until=T0 + 0.7, first_invalid=T0 + 0.6)
    assert v.sample(T0 + 0.72, GRIP, TIP_ON, chain_t=T0 + 0.72 - CHAIN0)[1] is None


def test_vision_no_latch_when_the_last_valid_frame_is_older_than_1_5_s():
    """(c): a grip long after the marker vanished (cube knocked away or moved) must not inherit that position."""
    v = _seen_then_hidden(hidden_until=T0 + 1.6)
    assert v.sample(T0 + 1.62, GRIP, TIP_ON, chain_t=T0 + 1.62 - CHAIN0)[1] is None


def test_vision_latches_only_at_grip_onset():
    """Ruling (ledger): the hidden-marker latch is taken only on the step the grip forms. A grip that formed while
    the camera was silent does not latch later when invalid frames resume: the hand may have lifted the cube
    since the onset, so last_pos - tip_mid(now) would place it too low."""
    v = _seen_then_hidden(hidden_until=T0 + FRAME, every=None)
    assert v.sample(T0 + 0.6, GRIP, TIP_ON, chain_t=T0 + 0.6 - CHAIN0)[1] is None       # onset: camera silent
    v.on_msg(stamp_s=T0 + 0.62, valid=False, pos_base=None, yaw_deg=0.0)                 # camera back, still hidden
    assert v.sample(T0 + 0.63, GRIP, TIP_ON + [0, 0, 0.01], chain_t=T0 + 0.63 - CHAIN0)[1] is None


def test_vision_fresh_gripped_frame_re_latches_after_a_grip_onset_latch():
    t_on = T0 + 0.8
    v = _seen_then_hidden(hidden_until=t_on - 0.01)
    p_on = v.sample(t_on, GRIP, TIP_ON, chain_t=t_on - CHAIN0)[1]
    assert p_on is not None and np.allclose(p_on, CUBE_DOC)
    seen = CUBE_DOC + [0.01, 0.0, 0.05]
    v.on_msg(stamp_s=t_on + 0.1, valid=True, pos_base=doc_to_base(seen), yaw_deg=0.0)
    s, p = v.sample(t_on + 0.11, GRIP, TIP_ON + [0, 0, 0.04], chain_t=t_on + 0.11 - CHAIN0)
    assert s == t_on + 0.1 and np.allclose(p, seen)                    # a fresh frame wins
    v.on_msg(stamp_s=t_on + 0.13, valid=False, pos_base=None, yaw_deg=0.0)
    p2 = v.sample(t_on + 0.14, GRIP, TIP_ON + [0, 0, 0.06], chain_t=t_on + 0.14 - CHAIN0)[1]
    assert np.allclose(p2, seen + [0, 0, 0.02])                        # offset re-latched from that frame


# ------------------------------------------------------------------ /can/status at the start (final review #4)
OK_KV = {"armed": "true", "estop": "false", "ak45_1": "None", "ak45_2": "None", "ak45_3": "None", "ak45_4": "None"}


def test_can_status_start_needs_every_ak45_commandable():
    from jax_robot.grasp_logic import can_status_problem
    assert can_status_problem(False, "", OK_KV, age_s=0.3, start=True) is None
    kv = dict(OK_KV, ak45_2="NoFeedback")
    why = can_status_problem(False, "", kv, age_s=0.3, start=True)
    assert "AK45 2" in why and "NoFeedback" in why
    assert can_status_problem(False, "", kv, age_s=0.3, start=False) is None     # running: results decide


def test_can_status_start_needs_a_recent_message():
    from jax_robot.grasp_logic import can_status_problem
    assert "old" in can_status_problem(False, "", OK_KV, age_s=1.6, start=True)
    assert can_status_problem(False, "", OK_KV, age_s=1.6, start=False) is None
    assert "no /can/status" in can_status_problem(False, "", None, age_s=None, start=True)


def test_can_status_bus_estop_armed():
    from jax_robot.grasp_logic import can_status_problem
    assert "CAN bus error" in can_status_problem(True, "CAN BusOff", OK_KV, 0.1, start=False)
    assert "e-stop" in can_status_problem(False, "", dict(OK_KV, estop="true"), 0.1, start=False)
    assert "armed" in can_status_problem(False, "", dict(OK_KV, armed="false"), 0.1, start=False)


# ------------------------------------------------------------------ command results, AK45 tx drops (user 2026-11-27)
DROP = "id {}: tx dropped (resend will retry); "


def test_ak45_tx_drop_tolerated_three_ticks_then_reset():
    from jax_robot.grasp_logic import ResultCheck
    c = ResultCheck()
    for _ in range(3):
        assert c.check("ak45", True, [1, 2, 3], [1, 2, 3, 4], DROP.format(4)) is None
    assert c.check("ak45", True, [1, 2, 3, 4], [1, 2, 3, 4], "") is None             # good tick resets
    for _ in range(3):
        assert c.check("ak45", True, [1, 2, 3], [1, 2, 3, 4], DROP.format(4)) is None


def test_ak45_tx_drop_fourth_tick_aborts():
    from jax_robot.grasp_logic import ResultCheck
    c = ResultCheck()
    for _ in range(3):
        assert c.check("ak45", True, [1, 2, 3], [1, 2, 3, 4], DROP.format(4)) is None
    assert "ak45 4: tx dropped 4 ticks in a row" in c.check("ak45", True, [1, 2, 3], [1, 2, 3, 4], DROP.format(4))


def test_ak45_tx_drop_of_another_motor_does_not_reset():
    from jax_robot.grasp_logic import ResultCheck
    c = ResultCheck()
    for _ in range(2):
        assert c.check("ak45", True, [1, 2, 3], [1, 2, 3, 4], DROP.format(4)) is None
    assert c.check("ak45", True, [1, 2, 4], [1, 2, 3, 4], DROP.format(3)) is None       # 4 sent: its count resets
    assert c.check("ak45", True, [1, 2], [1, 2, 3, 4], DROP.format(3) + DROP.format(4)) is None   # 3: 2, 4: 1
    assert c.check("ak45", True, [1, 2, 4], [1, 2, 3, 4], DROP.format(3)) is None       # 3: 3
    assert "ak45 3" in c.check("ak45", True, [1, 2, 4], [1, 2, 3, 4], DROP.format(3))  # 3: 4


@pytest.mark.parametrize("why", ["NoFeedback", "EStop", "MotorError"])
def test_ak45_other_missing_reasons_abort_at_once(why):
    from jax_robot.grasp_logic import ResultCheck
    assert ResultCheck().check("ak45", True, [1, 2, 3], [1, 2, 3, 4], f"id 4: {why}; ") is not None


def test_servo_missing_id_aborts_at_once():
    from jax_robot.grasp_logic import ResultCheck
    c = ResultCheck()
    assert c.check("finger", True, [0, 1, 2, 3, 4], [0, 1, 2, 3, 4, 5], "id 5: tx dropped; ") is not None
    assert ResultCheck().check("servo", True, [6, 7, 8], [6, 7, 8, 9], DROP.format(9)) is not None
    assert ResultCheck().check("ak45", False, [], [1, 2, 3, 4], "bad id") is not None
    assert ResultCheck().check("finger", True, [0, 1, 2, 3, 4, 5], [0, 1, 2, 3, 4, 5], "") is None


# ------------------------------------------------------------- 내리기 (spec 2026-11-29 stop-recovery)
def _trail(*last_deg):
    """60 Hz targets from the hanging pose: the shoulder goes up, then finger joint 7 closes."""
    up = [np.r_[np.radians(-30.0 * k / 60), np.zeros(13)] for k in range(61)]
    return up + [np.r_[np.radians(-30.0), np.zeros(6), np.radians(40.0 * k / 30), np.zeros(6)] for k in range(1, 31)]


def test_lower_path_goes_back_the_way_it_came_at_the_lower_speed():
    trail = _trail()
    p = LowerPath(trail, trail[-1])
    seen = [trail[-1]]
    while not p.finished:
        seen.append(p.step())
        assert len(seen) < 2000
    d = np.abs(np.diff(seen, axis=0))
    assert d[:, :4].max() <= LOWER_AK45_RAD_S * DT + 1e-9 and d[:, 4:].max() <= LOWER_SERVO_RAD_S * DT + 1e-9
    assert np.allclose(seen[-1], 0.0)
    for q in seen:                       # every point lies on the way up (shoulder first, then the finger), reversed
        assert abs(q[7]) < 1e-9 or abs(np.degrees(q[0]) + 30.0) < 1e-6
    k = next(i for i, q in enumerate(seen) if abs(q[7]) < 1e-9)
    assert abs(np.degrees(seen[k - 1][0]) + 30.0) < 1e-6         # the finger opens before the shoulder moves


def test_lower_path_starts_where_the_arm_is_and_skips_waiting_time():
    trail = _trail()
    held = trail + [trail[-1]] * 600                              # 10 s of holding still costs no time
    now = trail[-1] + np.radians(2.0)
    p = LowerPath(held, now)
    assert np.abs(p.step() - now).max() <= LOWER_SERVO_RAD_S * DT + 1e-9
    n = 1
    while not p.finished:
        p.step()
        n += 1
    assert n * DT < 3.5


def test_lower_path_stopped_half_way_keeps_the_rest():
    trail = _trail()
    p = LowerPath(trail, trail[-1])
    for _ in range(60):
        q = p.step()
    again = LowerPath(p.rest(), q)
    while not again.finished:
        q2 = again.step()
        assert -30.0 - 1e-6 <= np.degrees(q2[0]) <= np.degrees(q[0]) + 1e-6 or abs(q2[0]) <= abs(q[0]) + 1e-9
    assert np.allclose(q2, 0.0)


def test_lower_start_problem():
    trail = _trail()
    q = {j: float(v) for j, v in zip(JOINTS, trail[-1])}
    assert lower_start_problem(q, trail) is None
    assert "nothing to lower" in lower_start_problem(q, [])
    away = dict(q, **{JOINTS[0]: math.radians(-10.0)})
    assert JOINTS[0] in lower_start_problem(away, trail)
    missing = {k: v for k, v in q.items() if k != JOINTS[7]}
    assert JOINTS[7] in lower_start_problem(missing, trail)


@pytest.mark.parametrize("kv,why", [
    ({"armed": "true", "estop": "true", **{f"ak45_{i}_hold": "None" for i in (1, 2, 3, 4)}}, None),
    ({"armed": "false", "estop": "false"}, "Init"),
    ({"armed": "true", "estop": "true", "ak45_1_hold": "None", "ak45_2_hold": "NeedsRearm", "ak45_3_hold": "None",
      "ak45_4_hold": "None"}, "ak45_2"),
])
def test_lower_may_clear_a_stop_only_when_no_motor_rebooted(kv, why):
    got = lower_arm_problem(kv)
    assert (got is None) if why is None else (why in got)


# ------------------------------------------------------------- table height
def test_table_height_of_a_goal():
    assert table_dz(0.0) == 0.0 and table_dz(0.4725) == 0.0
    assert table_dz(0.4425) == pytest.approx(0.03) and table_dz(0.5125) == pytest.approx(-0.04)
    for d in (0.42, 0.52, -0.1, float("nan")):
        with pytest.raises(GraspError, match="table height"):
            table_dz(d)


def test_a_cube_at_another_height_than_entered_is_refused_with_the_height_seen():
    assert cube_height_problem(0.760, 0.0) is None and cube_height_problem(0.770 + 0.03, 0.03) is None
    why = cube_height_problem(0.720, 0.0)                         # the table is 4 cm lower than entered
    assert "51.2 cm" in why and "47.2 cm" in why, why


def test_manual_cube_lies_on_the_entered_table(tables_stub=None):
    assert ManualCube(0.0, 0.0, 0.0, dz=0.03).pos[2] == pytest.approx(0.79)


def test_hand_clearance_of_a_goal():
    assert hand_up(0.0) == 0.0 and hand_up(0.005) == 0.005 and hand_up(0.010) == 0.010
    for v in (-0.001, 0.011, float("nan")):
        with pytest.raises(GraspError, match="hand clearance"):
            hand_up(v)


def test_a_plan_is_walked_in_its_own_order_at_its_own_speed_with_waits():
    a, b = np.zeros(14), np.r_[np.zeros(7), np.radians(20.0), np.zeros(6)]
    p = LowerPath.along([(b, 0.5), (None, 0.5), (a, 1.0)], a)
    seen = [a]
    while not p.finished:
        seen.append(p.step())
        assert len(seen) < 500
    v = np.abs(np.diff(seen, axis=0)).max(axis=1) / DT
    up = int(np.argmax([q[7] for q in seen]))
    assert v[:up].max() <= 0.5 * LOWER_SERVO_RAD_S + 1e-6 and v.max() <= LOWER_SERVO_RAD_S + 1e-6
    assert sum(x < 1e-9 for x in v) == pytest.approx(30, abs=1) and np.allclose(seen[-1], a)
    p = LowerPath.along([(b, 0.5), (None, 0.5), (a, 1.0)], a)           # stopped half way: goes on, then ends hanging
    for _ in range(10):
        q = p.step()
    again = LowerPath(p.rest(), q)
    peak = 0.0
    while not again.finished:
        peak = max(peak, again.step()[7])
    assert peak == pytest.approx(b[7]) and np.allclose(again.q, 0.0)


# ------------------------------------------------------------- carried, without pads
def _judge(rises, seen):
    """60 Hz steps: hand rise (m) and whether the camera sees the cube lying there."""
    j, out = CarryJudge(), []
    for k, (z, s) in enumerate(zip(rises, seen)):
        out.append(j.step(k / 60, np.array([-0.3, 0.26, 0.76]) if s else None, [0.0, 0.0, 0.78 + z], True))
    return out


def test_carried_when_the_hand_is_up_and_the_cube_is_gone():
    up = [0.0] * 60 + [0.001 * k for k in range(120)]
    out = _judge(up, [True] * 90 + [False] * 90)
    first = next(i for i, (c, _) in enumerate(out) if c)
    assert first >= 89 + 60                                        # gone for a second, not a frame
    c, pos = out[-1]
    assert c and pos[2] > 0.76 + 0.05                              # rides up with the fingertips


def test_not_carried_when_the_cube_still_lies_there_or_the_hand_is_low_or_the_camera_is_dead():
    up = [0.0] * 60 + [0.001 * k for k in range(120)]
    assert not any(c for c, _ in _judge(up, [True] * 180))         # missed: it lies in plain view
    assert not any(c for c, _ in _judge([0.0] * 180, [True] * 60 + [False] * 120))      # hidden by the closing hand
    j = CarryJudge()
    j.step(0.0, [0, 0, 0.76], [0, 0, 0.78], True)
    assert j.step(5.0, None, [0, 0, 0.9], False) == (False, None)


def test_calibration_between_and_outside_the_cells_and_when_it_is_void():
    c = Calibration([(0.0, [0.0, -0.03, 0.004]), (-0.2, [0.01, -0.01, -0.002])])
    assert np.allclose(c.offset(-0.1), [0.005, -0.02, 0.001]) and np.allclose(c.offset(0.2), [0.0, -0.03, 0.004])
    assert c.raised(0.0) == pytest.approx(0.004) and c.raised(-0.3) == 0.0
    assert np.allclose(base_to_doc_vector([0.03, 0.005, 0.001]), [0.005, -0.03, 0.001])
    ok = {f"ak45_{i}_hold": "None" for i in (1, 2, 3, 4)}
    assert not zero_lost(ok) and not zero_lost(dict(ok, ak45_2_hold="Released"))
    assert zero_lost(dict(ok, ak45_3_hold="NeedsRearm")) and zero_lost({})


def test_carried_when_the_camera_sees_the_cube_in_the_air():
    j = CarryJudge()
    assert j.step(0.0, [0, 0, 0.76], [0, 0, 0.78], True)[0] is False
    c, pos = j.step(0.1, [0, 0, 0.80], [0, 0, 0.82], True)
    assert c and pos[2] == 0.80
    assert j.step(0.2, [0, 0, 0.762], [0, 0, 0.9], True)[0] is False           # fell back: lies there
