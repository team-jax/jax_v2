"""Fake STM32 board: servo frames 0x005 -> 10 servo joint targets; pressure frame 0x006. No ROS/MuJoCo.

Servo frame (team-jax/CAN_STM): standard id 5, [servo id][deg*10 H][L], 0..1800, id 0..9;
anything else is ignored like the firmware does. Servos hold their target (PWM keeps running);
before the first command they hold the power-on pose (joint 0).
"""
import math
from typing import Sequence

from jax_common.joints import JointTable, joint_deg_from_servo
from jax_common.pressure import encode_pressure

SERVO_STDID = 0x005
PRESSURE_STDID = 0x006


class StmEmulator:
    def __init__(self, table: JointTable):
        self._servos = {j.id: j for j in table.joints if j.kind == "servo"}
        self._target = {j.joint: 0.0 for j in self._servos.values()}

    def on_frame(self, arb_id: int, extended: bool, data: bytes) -> None:
        if extended or arb_id != SERVO_STDID or len(data) != 3:
            return
        j = self._servos.get(data[0])
        x10 = (data[1] << 8) | data[2]
        if j is None or x10 > 1800:
            return
        lo, hi = j.limit_deg
        q = joint_deg_from_servo(j, x10 / 10.0)
        self._target[j.joint] = math.radians(min(max(q, lo), hi))

    def targets(self) -> dict:
        return dict(self._target)

    def pressure_frame(self, pad_forces_n: Sequence[float]):
        return (PRESSURE_STDID, False, encode_pressure(pad_forces_n))
