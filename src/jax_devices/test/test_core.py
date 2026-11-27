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
