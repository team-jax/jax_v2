"""Robot angle (virtual angle) <-> motor angle for one device node. Pure Python, no ROS.

docs/ARCHITECTURE.md §3:  m = p + sign*q (deg),  q = sign*(m - p)
- AK45: p = power-on position measured by init_service (set_preset with 4 values)
- servo: p = the zero: joints.yaml zero_deg or the preset file's (set_preset with an empty list), or the values given
Any bad entry rejects the whole command; nothing is clamped.
"""
import math
from typing import Sequence

from jax_common.joints import JointTable, with_zero

AK45_MAX_ABS_DEG = 360.0
SERVO_MIN_DEG, SERVO_MAX_DEG = 0.0, 180.0
STALE_S = 0.2                    # feedback older than this is left out of the state
POLE_PAIRS, GEAR = 21, 36        # ERPM -> output shaft (approximate; position is what matters)
EPS = 1e-6


class CommandError(ValueError):
    pass


class DeviceCore:
    def __init__(self, table: JointTable, kind: str, ids: Sequence[int]):
        if kind not in ("ak45", "servo"):
            raise ValueError(f"kind must be ak45 or servo, got {kind!r}")
        self.kind = kind
        self._table_joints = tuple(table.by_motor(kind, i) for i in ids)
        self._set_joints(self._table_joints)
        self._preset = None
        self.changed_zeros = set()          # servo ids whose zero the last set_preset changed

    @property
    def has_preset(self) -> bool:
        return self._preset is not None

    def set_preset(self, preset_deg: Sequence[float], default=None) -> None:
        """ak45: one power-on position per motor. servo: one zero per servo, or [] = default {id: zero_deg} (the preset
        file), else joints.yaml. A bad value changes nothing."""
        preset_deg = list(preset_deg)
        if self.kind == "ak45":
            if len(preset_deg) != len(self.joints) or not all(math.isfinite(v) for v in preset_deg):
                raise ValueError(f"ak45 preset needs {len(self.joints)} finite values, got {preset_deg}")
            self._preset = {j.id: float(v) for j, v in zip(self.joints, preset_deg)}
        else:
            if preset_deg and len(preset_deg) != len(self.joints):
                raise ValueError(f"servo preset needs {len(self.joints)} values or none, got {preset_deg}")
            zeros = (dict(zip((j.id for j in self.joints), preset_deg)) if preset_deg else
                     {j.id: (default or {}).get(j.id, j.zero_deg) for j in self._table_joints})
            joints = tuple(with_zero(j, float(zeros[j.id])) for j in self._table_joints)
            old = self._preset or {j.id: j.zero_deg for j in self._table_joints}
            self.changed_zeros = {i for i, z in zeros.items() if float(z) != old[i]}
            self._set_joints(joints)
            self._preset = {j.id: j.zero_deg for j in joints}

    def _set_joints(self, joints):
        self.joints = tuple(joints)
        self._by_name = {j.joint: j for j in self.joints}
        self._by_id = {j.id: j for j in self.joints}

    def to_motor(self, names: Sequence[str], positions_rad: Sequence[float]):
        names, positions_rad = list(names), list(positions_rad)
        if not names:                        # init_service's connection probe, also before the first preset
            raise CommandError("empty command")
        if self._preset is None:
            raise CommandError("no preset yet (init_service must call set_preset)")
        if len(names) != len(positions_rad):
            raise CommandError("name/position length mismatch")
        if len(set(names)) != len(names):
            raise CommandError("duplicate joint name")
        ids, motor = [], []
        for n, q in zip(names, positions_rad):
            j = self._by_name.get(n)
            if j is None:
                raise CommandError(f"joint {n!r} is not driven by this node")
            if not math.isfinite(q):
                raise CommandError(f"{n}: position is not finite")
            deg = math.degrees(q)
            lo, hi = j.limit_deg
            if not lo - EPS <= deg <= hi + EPS:
                raise CommandError(f"{n}: {deg:.2f} deg outside joint limit [{lo:g}, {hi:g}]")
            m = self._preset[j.id] + j.sign * deg
            if self.kind == "ak45" and abs(m) > AK45_MAX_ABS_DEG:
                raise CommandError(f"{n}: motor angle {m:.2f} deg exceeds +-{AK45_MAX_ABS_DEG:g} (preset {self._preset[j.id]:.2f})")
            if self.kind == "servo" and not SERVO_MIN_DEG - EPS <= m <= SERVO_MAX_DEG + EPS:
                raise CommandError(f"{n}: servo angle {m:.2f} deg outside 0..180")
            ids.append(j.id)
            motor.append(min(max(m, SERVO_MIN_DEG), SERVO_MAX_DEG) if self.kind == "servo" else m)
        return ids, motor

    def joint_rad(self, motor_id: int, motor_deg: float) -> float:
        j = self._by_id[motor_id]
        return math.radians(j.sign * (motor_deg - self._preset[motor_id]))

    def state_from_feedback(self, ids, position_deg, speed_erpm, age_s):
        names, pos, vel = [], [], []
        if self._preset is None:
            return names, pos, vel
        for i, p, s, a in zip(ids, position_deg, speed_erpm, age_s):
            j = self._by_id.get(i)
            if j is None or not a < STALE_S or not math.isfinite(p):
                continue
            names.append(j.joint)
            pos.append(self.joint_rad(i, p))
            vel.append(j.sign * s / (POLE_PAIRS * GEAR) * 2 * math.pi / 60.0)
        return names, pos, vel


SERVO_MAX_DEG_S = 75.0        # a servo is never told to go faster: Init, a typed angle, a lost frame used to be a jump
SERVO_STEP_DEG = 0.3          # slack of one step (rounding to 0.1 deg)
RAMP_HZ = 50.0


class ServoRamp:
    """Servo targets that are far away are walked to (motor degrees). Where a servo stands is the last angle that went out;
    it survives an Init. The very first command of a servo goes out as it is: where it stands is not known."""

    def __init__(self):
        self.at, self.t, self.goal = {}, {}, {}

    def step(self, i, deg, now):
        """The angle to send now on the way to deg."""
        if i not in self.at:
            self.goal.pop(i, None)
            return deg
        most = SERVO_MAX_DEG_S * min(max(now - self.t[i], 1.0 / 60.0), 0.05) + SERVO_STEP_DEG
        d = deg - self.at[i]
        if abs(d) <= most:
            self.goal.pop(i, None)
            return deg
        self.goal[i] = deg
        return self.at[i] + (most if d > 0 else -most)

    def sent(self, i, deg, now):
        self.at[i], self.t[i] = deg, now

    def refused(self, i):
        self.goal.pop(i, None)
