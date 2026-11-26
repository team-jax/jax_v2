"""Four fake AK45-36 motors in servo (position) mode, as seen on the CAN bus. No ROS, no MuJoCo.

- motor angle = power-on offset + sign * joint angle (deg); the offset is the motor's power-on
  position, so the stack must measure a preset (init) before commanding anything.
- position command: extended 0x401-0x404, int32 BE deg*10000, |deg| <= 360 (else ignored).
- a motor that was never commanded is limp; a powered motor follows its target at <= 1 rad/s
  and goes limp hold_timeout_s after the last command (the real motor releases its hold).
- feedback: extended 0x2901-0x2904, int16 pos*0.1 deg, int16 speed*10 ERPM, int16 current*0.01 A,
  int8 temperature, uint8 error.
"""
import math
import struct

from jax_common.joints import JointTable, ak45_joint_deg, ak45_motor_deg

POS_MODE = 4
FEEDBACK_FUNC = 0x29
MAX_ABS_DEG = 360.0
POLE_PAIRS = 21          # approximate: the stack only uses position
GEAR = 36
KT_NM_PER_A = 0.1        # approximate torque constant for the current field


def _i16(x: float) -> int:
    return max(-32768, min(32767, int(round(x))))


class Ak45Emulator:
    def __init__(self, table: JointTable, offsets_deg: dict, hold_timeout_s: float = 0.5,
                 max_speed_rad_s: float = 1.0):
        self._joints = {j.id: j for j in table.joints if j.kind == "ak45"}
        self.offsets_deg = {i: float(offsets_deg[i]) for i in self._joints}
        self._hold = hold_timeout_s
        self._speed = max_speed_rad_s
        self._cmd = {i: None for i in self._joints}       # joint target, rad (limit-clamped)
        self._last_rx = {i: None for i in self._joints}
        self._slew = {i: None for i in self._joints}      # None = limp
        self._faults = {i: {} for i in self._joints}

    def on_frame(self, arb_id: int, extended: bool, data: bytes, now: float) -> None:
        if not extended or (arb_id >> 8) != POS_MODE or len(data) != 4:
            return
        i = arb_id & 0xFF
        j = self._joints.get(i)
        if j is None:
            return
        motor_deg = struct.unpack(">i", bytes(data))[0] / 10000.0
        if abs(motor_deg) > MAX_ABS_DEG:
            return
        q_deg = ak45_joint_deg(j, motor_deg, self.offsets_deg[i])
        lo, hi = j.limit_deg
        self._cmd[i] = math.radians(min(max(q_deg, lo), hi))
        self._last_rx[i] = now

    def step(self, dt: float, now: float, q_rad: dict) -> None:
        for i, j in self._joints.items():
            fresh = self._last_rx[i] is not None and now - self._last_rx[i] <= self._hold
            if not fresh:
                self._slew[i] = None
                continue
            if self._slew[i] is None:
                self._slew[i] = float(q_rad[j.joint])      # power on where the arm is
            err = self._cmd[i] - self._slew[i]
            lim = self._speed * dt
            self._slew[i] += max(-lim, min(lim, err))

    def targets(self) -> dict:
        return {j.joint: self._slew[i] for i, j in self._joints.items()}

    def feedback_frames(self, q_rad: dict, qd_rad: dict, tau: dict) -> list:
        out = []
        for i, j in self._joints.items():
            f = self._faults[i]
            if f.get("silence"):
                continue
            pos = ak45_motor_deg(j, math.degrees(q_rad[j.joint]), self.offsets_deg[i])
            erpm = j.sign * qd_rad[j.joint] * 60.0 / (2 * math.pi) * POLE_PAIRS * GEAR
            amps = j.sign * tau[j.joint] / KT_NM_PER_A
            data = struct.pack(">hhhbB", _i16(pos * 10), _i16(erpm / 10), _i16(amps * 100),
                               int(f.get("temp", 30)), int(f.get("error", 0)))
            out.append(((FEEDBACK_FUNC << 8) | i, True, data))
        return out

    def power_cycle(self, motor_id: int, new_offset_deg: float) -> None:
        self.offsets_deg[motor_id] = float(new_offset_deg)
        self._faults[motor_id].clear()          # a rebooted motor starts clean
        self._cmd[motor_id] = None
        self._last_rx[motor_id] = None
        self._slew[motor_id] = None

    def set_fault(self, motor_id: int, kind: str, value: float = 0.0) -> None:
        f = self._faults[motor_id]
        if kind in ("error", "temp"):
            lo, hi = (0, 255) if kind == "error" else (-128, 127)     # uint8 / int8 on the wire
            if not math.isfinite(value) or not lo <= value <= hi:
                raise ValueError(f"{kind} must be {lo}..{hi}, got {value}")
        if kind == "silence":
            f["silence"] = True
        elif kind == "error":
            f["error"] = int(value)
        elif kind == "temp":
            f["temp"] = int(value)
        elif kind == "clear":
            f.clear()
        else:
            raise ValueError(f"unknown fault kind {kind!r}")

    def powered(self, motor_id: int) -> bool:
        return self._slew[motor_id] is not None
