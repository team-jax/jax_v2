"""Motor <-> URDF joint table (config/joints.yaml) and angle conversions. Pure Python.

AK45: motor_deg = offset + sign * q_deg   (offset = power-on position, measured by init)
servo: servo_deg = zero_deg + sign * q_deg (servo 0..180 deg)
"""
import math
import os
from dataclasses import dataclass, replace

import yaml

SERVO_MIN_DEG = 0.0
SERVO_MAX_DEG = 180.0


@dataclass(frozen=True)
class Joint:
    kind: str                         # "ak45" | "servo"
    id: int
    name: str
    joint: str                        # URDF joint name
    isaac: int
    sign: int
    zero_deg: float
    limit_deg: tuple                  # effective (lo, hi), degrees
    raw_limit_deg: tuple = ()         # joints.yaml's, before the cut to what the servo reaches


def servo_deg_from_joint(j: Joint, q_deg: float) -> float:
    return j.zero_deg + j.sign * q_deg


def joint_deg_from_servo(j: Joint, servo_deg: float) -> float:
    return (servo_deg - j.zero_deg) / j.sign


def ak45_motor_deg(j: Joint, q_deg: float, offset_deg: float) -> float:
    return offset_deg + j.sign * q_deg


def ak45_joint_deg(j: Joint, motor_deg: float, offset_deg: float) -> float:
    return (motor_deg - offset_deg) / j.sign


def servo_limit(raw_limit_deg, sign: int, zero_deg: float) -> tuple:
    """joints.yaml's limit cut to what servo 0..180 reaches with this zero."""
    a, b = (SERVO_MIN_DEG - zero_deg) / sign, (SERVO_MAX_DEG - zero_deg) / sign
    lo, hi = raw_limit_deg
    return max(lo, min(a, b)), min(hi, max(a, b))


def with_zero(j: Joint, zero_deg: float) -> Joint:
    """The servo joint with another zero (its effective limit follows). ValueError outside 0..180 or with no range left."""
    if j.kind != "servo":
        raise ValueError(f"{j.name}: only servos have a zero")
    if not (math.isfinite(zero_deg) and SERVO_MIN_DEG <= zero_deg <= SERVO_MAX_DEG):
        raise ValueError(f"servo {j.id} ({j.name}): zero {zero_deg!r} outside 0..180")
    lo, hi = servo_limit(j.raw_limit_deg, j.sign, zero_deg)
    if not lo < hi:
        raise ValueError(f"servo {j.id} ({j.name}): zero {zero_deg:g} leaves no range")
    return replace(j, zero_deg=float(zero_deg), limit_deg=(lo, hi))


def default_table_path() -> str:
    from ament_index_python.packages import get_package_share_directory
    return os.path.join(get_package_share_directory("jax_common"), "config", "joints.yaml")


class JointTable:
    def __init__(self, joints):
        self.joints = tuple(joints)
        self._motor = {(j.kind, j.id): j for j in self.joints}
        self._joint = {j.joint: j for j in self.joints}

    @staticmethod
    def load(path: str) -> "JointTable":
        with open(path) as f:
            doc = yaml.safe_load(f)
        joints = []
        for kind in ("ak45", "servo"):
            for e in doc.get(kind) or []:
                sign = int(e["sign"])
                if sign not in (1, -1):
                    raise ValueError(f"{kind} {e.get('id')}: sign must be +1 or -1, got {sign}")
                lo, hi = raw = tuple(float(v) for v in e["limit_deg"])
                zero = float(e.get("zero_deg", 0.0)) if kind == "servo" else 0.0
                if kind == "servo":
                    lo, hi = servo_limit(raw, sign, zero)
                if not lo < hi:
                    raise ValueError(f"{kind} {e.get('id')} ({e.get('joint')}): empty effective limit")
                joints.append(Joint(kind, int(e["id"]), str(e["name"]), str(e["joint"]), int(e["isaac"]),
                                    sign, zero, (lo, hi), raw))
        seen_m, seen_j = set(), set()
        for j in joints:
            if (j.kind, j.id) in seen_m:
                raise ValueError(f"duplicate {j.kind} id {j.id}")
            if j.joint in seen_j:
                raise ValueError(f"duplicate joint {j.joint}")
            seen_m.add((j.kind, j.id))
            seen_j.add(j.joint)
        return JointTable(joints)

    def by_motor(self, kind: str, id: int) -> Joint:
        return self._motor[(kind, id)]

    def by_joint(self, joint: str) -> Joint:
        return self._joint[joint]
