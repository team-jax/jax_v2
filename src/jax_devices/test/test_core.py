import math
import os

import pytest

from jax_common.joints import JointTable
from jax_devices.core import CommandError, DeviceCore

TABLE = os.path.join(os.path.dirname(__file__), "..", "..", "jax_common", "config", "joints.yaml")
AK = ["shoulder_pitch_to_shoulder_roll", "shoulder_roll_to_shoulder_yaw", "shoulder_yaw_to_upper_arm",
      "upper_arm_to_under_arm"]
OFFSETS = [49.3, -82.9, -165.2, -174.1]


def ak45(preset=OFFSETS):
    c = DeviceCore(JointTable.load(TABLE), "ak45", [1, 2, 3, 4])
    if preset is not None:
        c.set_preset(preset)
    return c


def test_no_preset_rejects():
    c = ak45(None)
    assert not c.has_preset
    with pytest.raises(CommandError, match="preset"):
        c.to_motor([AK[3]], [0.0])


def test_ak45_conversion():
    c = ak45()
    ids, deg = c.to_motor([AK[3]], [math.radians(20)])
    assert ids == [4] and abs(deg[0] - (-154.1)) < 1e-9
    assert abs(c.joint_rad(4, -154.1) - math.radians(20)) < 1e-12


def test_servo_preset_and_conversion():
    c = DeviceCore(JointTable.load(TABLE), "servo", [6, 7, 8, 9])
    c.set_preset([])
    ids, deg = c.to_motor(["hand_base_to_rotation_base"], [math.radians(-170)])
    assert ids == [6] and abs(deg[0] - 5.0) < 1e-9
    with pytest.raises(ValueError):
        c.set_preset([1.0])


def test_rejects_other_device_joint():
    with pytest.raises(CommandError):
        ak45().to_motor(["hand_base_to_finger_1_1"], [0.0])


@pytest.mark.parametrize("names,pos", [
    (["x"], [0.0]),
    ([AK[0], AK[0]], [0.0, 0.1]),
    (AK[:2], [0.0]),
    (AK[:1], [math.nan]),
    (["shoulder_roll_to_shoulder_yaw"], [math.radians(60)]),
])
def test_whole_message_rejected(names, pos):
    with pytest.raises(CommandError):
        ak45().to_motor(names, pos)


def test_ak45_preset_validation():
    c = ak45(None)
    for bad in ([1.0, 2.0, 3.0], [1.0, 2.0, 3.0, math.inf]):
        with pytest.raises(ValueError):
            c.set_preset(bad)
    assert not c.has_preset


def test_ak45_motor_overflow_rejected():
    c = ak45([350.0, 0.0, 0.0, 0.0])
    with pytest.raises(CommandError, match="360"):
        c.to_motor([AK[0]], [math.radians(20)])


def test_servo_range_rejected():
    c = DeviceCore(JointTable.load(TABLE), "servo", [0, 1, 2, 3, 4, 5])
    c.set_preset([])
    assert c.to_motor(["hand_base_to_finger_1_1"], [math.radians(-90)]) == ([0], [0.0])
    with pytest.raises(CommandError, match="limit"):
        c.to_motor(["hand_base_to_finger_1_1"], [math.radians(-91)])


def test_state_from_feedback_skips_stale():
    c = ak45()
    names, pos, vel = c.state_from_feedback([1, 2, 3, 4], [49.3, -82.9, -165.2, -174.1],
                                            [7560.0, 0.0, 0.0, 0.0], [0.01, 0.5, 0.01, math.inf])
    assert names == [AK[0], AK[2]]
    assert abs(pos[0]) < 1e-12 and abs(vel[0] - 2 * math.pi * 10 / 60) < 1e-9


FINGERS = list(range(6))


def test_servo_preset_values_replace_the_zeros():
    """set_preset with one value per servo (the calibration page); [] goes back to the given zeros / the table."""
    c = DeviceCore(JointTable.load(TABLE), "servo", [6, 7, 8, 9])
    c.set_preset([172.0, 90.0, 90.0, 93.5])
    assert c.to_motor(["wrist_pitch_to_wrist_yaw"], [0.0]) == ([9], [93.5])
    ids, deg = c.to_motor(["hand_base_to_rotation_base"], [math.radians(-170)])
    assert ids == [6] and abs(deg[0] - 2.0) < 1e-9
    with pytest.raises(CommandError, match="limit"):                 # -175 was reachable with zero 175
        c.to_motor(["hand_base_to_rotation_base"], [math.radians(-174)])
    c.set_preset([])
    assert c.to_motor(["wrist_pitch_to_wrist_yaw"], [0.0]) == ([9], [90.0])


@pytest.mark.parametrize("bad", [[90.0], [90.0] * 5, [181.0, 90.0, 90.0, 90.0], [math.nan, 90.0, 90.0, 90.0], [-1.0, 90.0, 90.0, 90.0]])
def test_bad_servo_preset_changes_nothing(bad):
    c = DeviceCore(JointTable.load(TABLE), "servo", [6, 7, 8, 9])
    c.set_preset([])
    with pytest.raises(ValueError):
        c.set_preset(bad)
    assert c.to_motor(["wrist_pitch_to_wrist_yaw"], [0.0]) == ([9], [90.0])


def test_default_zeros_come_from_the_caller():
    """[] = the preset file's zeros when the node has one (device_node passes them)."""
    c = DeviceCore(JointTable.load(TABLE), "servo", [6, 7, 8, 9])
    c.set_preset([], default={6: 170.0, 7: 90.0, 8: 91.0, 9: 90.0})
    assert c.to_motor(["under_arm_to_wrist_pitch"], [0.0]) == ([8], [91.0])
    assert c.changed_zeros == {6, 8}                                  # vs. before (the table): for last_sent
    c.set_preset([170.0, 90.0, 92.0, 90.0])
    assert c.changed_zeros == {8}


def test_line_9_bends_the_wrist_and_line_8_twists_the_forearm():
    """The real robot (user, 2026-11-29): a command to 9 moved the wrist bend; straight at 65, bent back at 90 (the model's
    + is forward, so 9 counts down)."""
    c = DeviceCore(JointTable.load(TABLE), "servo", [6, 7, 8, 9])
    c.set_preset([175.0, 90.0, 90.0, 65.0])
    assert c.to_motor(["wrist_pitch_to_wrist_yaw"], [0.0]) == ([9], [65.0])
    ids, deg = c.to_motor(["wrist_pitch_to_wrist_yaw"], [math.radians(-25)])          # bent back
    assert ids == [9] and abs(deg[0] - 90.0) < 1e-9
    ids, deg = c.to_motor(["under_arm_to_wrist_pitch"], [math.radians(30)])
    assert ids == [8] and abs(deg[0] - 120.0) < 1e-9
    for j, lo, hi in (("wrist_pitch_to_wrist_yaw", -8.6, 55.5), ("under_arm_to_wrist_pitch", -68.6, 57.4)):
        c.to_motor([j], [math.radians(lo)]), c.to_motor([j], [math.radians(hi)])        # what the grasp chain uses


# ------------------------------------------------------------- servos are never told to jump (2026-11-30)
def test_ramp_walks_to_a_far_target_and_passes_near_ones():
    from jax_devices.core import SERVO_MAX_DEG_S, ServoRamp
    r, t = ServoRamp(), 0.0
    assert r.step(7, 90.0, t) == 90.0                              # unknown place: as it is
    r.sent(7, 90.0, t)
    for k in range(1, 61):                                         # 60 Hz at 57 deg/s: passes
        t = k / 60
        d = 90.0 + 57.0 * t
        assert r.step(7, d, t) == d
        r.sent(7, d, t)
    assert not r.goal
    t, seen = t + 1.0, []
    a = r.step(7, 90.0, t)
    while True:
        seen.append(a)
        r.sent(7, a, t)
        if 7 not in r.goal:
            break
        t += 1 / 50
        a = r.step(7, r.goal[7], t)
    v = [abs(b - a) * 50 for a, b in zip(seen, seen[1:])]
    assert seen[-1] == 90.0 and max(v) <= SERVO_MAX_DEG_S + 16 and len(seen) > 25
    r.step(7, 150.0, t)
    r.refused(7)
    assert not r.goal


def test_the_first_command_of_a_servo_is_not_known_to_be_far():
    from jax_devices.core import ServoRamp
    r = ServoRamp()
    assert r.step(3, 10.0, 0.0) == 10.0 and not r.goal
