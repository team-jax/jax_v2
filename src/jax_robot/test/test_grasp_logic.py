"""Plan 5 Task 1: grasp_logic (frames, cube sources, start check, tracking monitor), no ROS."""
import math

import numpy as np
import pytest

from jax_policy.constants import JOINTS
from jax_robot.grasp_logic import (GraspError, ManualCube, SimTruthCube, TrackingMonitor, VisionCube, base_to_doc,
                                   check_start, doc_to_base, fold45, yaw_deg_from_quat_wxyz)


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


def test_vision_no_fill_before_an_offset():
    v = VisionCube()
    v.on_msg(stamp_s=10.0, valid=True, pos_base=doc_to_base(CUBE_DOC), yaw_deg=0.0)
    v.sample(10.01, np.zeros(6), TIP, chain_t=5.0)                         # seen, but not gripped: no latch
    v.on_msg(stamp_s=10.1, valid=False, pos_base=None, yaw_deg=0.0)
    assert v.sample(10.11, GRIP, TIP, chain_t=5.1)[1] is None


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
