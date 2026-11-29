import os

import pytest

from jax_common.joints import (JointTable, ak45_joint_deg, ak45_motor_deg, joint_deg_from_servo,
                               servo_deg_from_joint)

TABLE = os.path.join(os.path.dirname(__file__), "..", "config", "joints.yaml")


def test_load_and_lookup():
    t = JointTable.load(TABLE)
    assert len(t.joints) == 14
    assert t.by_motor("ak45", 4).joint == "upper_arm_to_under_arm"
    assert t.by_joint("under_arm_to_wrist_pitch").id == 8 and t.by_joint("wrist_pitch_to_wrist_yaw").id == 9


def test_effective_limits_intersect_servo_range():
    t = JointTable.load(TABLE)
    assert t.by_motor("servo", 7).limit_deg == (-90.0, 90.0)   # URDF +-120 cut to servo 0-180
    assert t.by_motor("servo", 6).limit_deg == (-175.0, 0.0)   # zero 175
    assert t.by_motor("servo", 3).limit_deg == (0.0, 90.0)     # servo 3-5 = 끝 마디(실물 배선 2026-11-28)
    assert t.by_motor("servo", 1).limit_deg == (-90.0, 90.0)   # servo 1 = 옆 첫 마디
    assert t.by_motor("ak45", 3).limit_deg == (-90.0, 240.0)


def test_servo_and_ak45_conversions():
    t = JointTable.load(TABLE)
    assert servo_deg_from_joint(t.by_motor("servo", 6), -170.0) == 5.0
    assert joint_deg_from_servo(t.by_motor("servo", 8), 120.0) == 30.0
    assert joint_deg_from_servo(t.by_motor("servo", 9), 120.0) == -30.0      # sign -1
    j = t.by_motor("ak45", 1)
    assert ak45_motor_deg(j, 10.0, 30.0) == 40.0
    assert ak45_joint_deg(j, 40.0, 30.0) == 10.0


BASE = """
ak45:
  - {id: 1, name: A, joint: ja, isaac: 0, sign: 1, limit_deg: [-45, 45]}
servo:
  - {id: 0, name: S, joint: js, isaac: 7, sign: SIGN, zero_deg: ZERO, limit_deg: [-90, 90]}
"""


@pytest.mark.parametrize("text", [
    BASE.replace("SIGN", "1").replace("ZERO", "90") + "  - {id: 0, name: T, joint: jt, isaac: 8, sign: 1, zero_deg: 90, limit_deg: [0, 1]}\n",
    BASE.replace("SIGN", "2").replace("ZERO", "90"),
    BASE.replace("SIGN", "1").replace("ZERO", "300"),   # servo can reach nothing of [-90, 90]
])
def test_invalid_tables_rejected(tmp_path, text):
    p = tmp_path / "j.yaml"
    p.write_text(text)
    with pytest.raises(ValueError):
        JointTable.load(str(p))
