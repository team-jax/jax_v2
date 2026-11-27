"""robot_service decisions without ROS (docs/ARCHITECTURE.md §5.5, plan 5 Task 1).

Frames: the chain (jax_policy) works in the model README document frame; CubeState is in base_link.
  p_doc = Rz(BASE_YAW) p_base + BASE_POS        (base x = world -y, base y = world x)
/sim/truth/cube is already in the document frame. A cube yaw has a 90 deg period, so it is the same number in
both frames once folded to [-45, 45).

Cube sources give the chain one (stamp_s, pos_doc | None) per control step:
  VisionCube    the newest valid frame with its own stamp (re-sent unchanged while no new frame arrives, so the
                cube velocity does not jump to 0); when the newest frame is invalid or older than STALE_S: the
                fingertip midpoint + a latched offset while the hand grips, else None
  SimTruthCube  the newest /sim/truth/cube pose and its stamp
  ManualCube    the reference cube + (dx, dy); once gripped (thumb + finger 1 or 2) it rides with the fingertip midpoint
                (provisional assumption for the first real-robot runs, docs/TODO.md)
"""
import math
from typing import Optional, Tuple

import numpy as np

from jax_policy.constants import BASE_POS, BASE_YAW, CUBE_REF_XY, DT, JOINTS
from jax_policy.grasp import TOUCH_N, digit_forces

CUBE_REF_Z = 0.760          # README 10: reference cube centre height (document frame)
STALE_S = 0.5               # a cube measurement older than this does not start a grasp / is not re-sent
_C, _S = math.cos(BASE_YAW), math.sin(BASE_YAW)
_R = np.array([[_C, -_S, 0.0], [_S, _C, 0.0], [0.0, 0.0, 1.0]])
_P = np.asarray(BASE_POS, float)


class GraspError(Exception):
    pass


def base_to_doc(p) -> np.ndarray:
    return _R @ np.asarray(p, float) + _P


def doc_to_base(p) -> np.ndarray:
    return _R.T @ (np.asarray(p, float) - _P)


def fold45(deg: float) -> float:
    """Fold a cube yaw (90 deg period) to [-45, 45)."""
    return (float(deg) + 45.0) % 90.0 - 45.0


def yaw_deg_from_quat_wxyz(q) -> float:
    """Rotation about the vertical axis (deg, counter-clockwise seen from above), not folded."""
    w, x, y, z = (float(v) for v in q)
    return math.degrees(math.atan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z)))


CubeSample = Tuple[float, Optional[np.ndarray]]


def gripped(pads_n) -> bool:
    """README 7.8 grip (the chain's own done check): thumb and finger 1 or 2 at >= TOUCH_N (first + distal pad)."""
    f = digit_forces(pads_n)
    return bool(f[2] >= TOUCH_N and (f[0] >= TOUCH_N or f[1] >= TOUCH_N))


class VisionCube:
    """/vision/cube (CubeState, base_link).

    While the hand hides the cube (no valid frame, or the newest valid one older than STALE_S) and the hand grips
    (README 7.8: thumb + finger 1 or 2), the cube is filled in as fingertip midpoint (FK of the sent targets) +
    the offset latched from the last valid frame seen while gripping. The fill is stamped with chain time counted
    from that frame's stamp, so velocities stay consistent with the camera stamps. A fresh valid frame always
    wins; without a grip or an offset the step is "not seen" (None)."""

    def __init__(self):
        self.latest_valid = None        # (stamp_s, pos_doc, yaw_deg)
        self.latest_is_valid = False
        self.offset = None              # cube - fingertip midpoint, from a valid frame seen while gripping
        self.latched_stamp = None       # stamp of the frame the offset came from
        self.fill_base = None           # (stamp_s, chain_t) where filled stamps count from

    def on_msg(self, stamp_s: float, valid: bool, pos_base, yaw_deg: float) -> None:
        self.latest_is_valid = bool(valid)
        if valid:
            self.latest_valid = (float(stamp_s), base_to_doc(pos_base), fold45(yaw_deg))

    def start(self, now_s: float):
        if not self.latest_is_valid or self.latest_valid is None:
            raise GraspError("no cube: /vision/cube has no valid measurement (is vision_node running and the "
                             "cube in view?)")
        stamp, pos, yaw = self.latest_valid
        if now_s - stamp > STALE_S:
            raise GraspError(f"cube measurement too old: {now_s - stamp:.2f} s (> {STALE_S} s)")
        self.offset = self.latched_stamp = self.fill_base = None
        return pos.copy(), yaw

    def sample(self, now_s: float, pads_n, tip_mid, chain_t: Optional[float] = None) -> CubeSample:
        grip = pads_n is not None and tip_mid is not None and gripped(pads_n)
        fresh = (self.latest_is_valid and self.latest_valid is not None
                 and now_s - self.latest_valid[0] <= STALE_S)
        if fresh:
            stamp, pos, _ = self.latest_valid
            if grip and stamp != self.latched_stamp:             # latch from each new gripped frame
                self.offset = pos - np.asarray(tip_mid, float)
                self.latched_stamp = stamp
            self.fill_base = (stamp, chain_t)
            return stamp, pos.copy()
        if grip and self.offset is not None and chain_t is not None and self.fill_base is not None:
            base_stamp, base_t = self.fill_base
            if base_t is None:
                base_t = chain_t
                self.fill_base = (base_stamp, base_t)
            return base_stamp + (chain_t - base_t), np.asarray(tip_mid, float) + self.offset
        return now_s, None


class SimTruthCube:
    """/sim/truth/cube (PoseStamped, document frame)."""

    def __init__(self):
        self.latest = None              # (stamp_s, pos_doc, yaw_deg)

    def on_msg(self, stamp_s: float, pos_doc, quat_wxyz) -> None:
        self.latest = (float(stamp_s), np.asarray(pos_doc, float).copy(), fold45(yaw_deg_from_quat_wxyz(quat_wxyz)))

    def start(self, now_s: float):
        if self.latest is None:
            raise GraspError("no cube: no /sim/truth/cube message (is the simulator running?)")
        stamp, pos, yaw = self.latest
        if now_s - stamp > STALE_S:
            raise GraspError(f"cube measurement too old: {now_s - stamp:.2f} s (> {STALE_S} s)")
        return pos.copy(), yaw

    def sample(self, now_s: float, pads_n, tip_mid) -> CubeSample:
        if self.latest is None:
            return now_s, None
        return self.latest[0], self.latest[1].copy()


class ManualCube:
    """Cube at the reference + (dx, dy), no measurement. From the first step with a README 7.8 grip (thumb and
    finger 1 or 2 >= TOUCH_N) the cube is assumed to move with the fingertip midpoint of the sent targets
    (provisional). Not "all three digits": finger 1 often stays light while thumb + finger 2 already lift."""

    def __init__(self, dx: float, dy: float, yaw_deg: float, tables=None):
        self.dx, self.dy, self.yaw = float(dx), float(dy), float(yaw_deg)
        self.tables = tables
        self.pos = np.array([CUBE_REF_XY[0] + self.dx, CUBE_REF_XY[1] + self.dy, CUBE_REF_Z])
        self.offset = None

    def start(self, now_s: float):
        tables = self.tables
        if tables is None:
            from jax_policy.paths import default_deploy_dir
            from jax_policy.tables import Tables
            tables = Tables.load(default_deploy_dir())
        if not tables.reachable(self.dx, self.dy):
            raise GraspError(f"manual cube out of reach: offset ({self.dx:+.3f}, {self.dy:+.3f}) m is outside "
                             "reach_mask_v65 (README 10)")
        self.offset = None
        return self.pos.copy(), self.yaw

    def sample(self, now_s: float, pads_n, tip_mid) -> CubeSample:
        if self.offset is None and pads_n is not None and tip_mid is not None \
                and gripped(pads_n):
            self.offset = self.pos - np.asarray(tip_mid, float)
        if self.offset is None:
            return now_s, self.pos.copy()
        return now_s, np.asarray(tip_mid, float) + self.offset


def check_start(joint_rad: dict, tol_deg: float = 3.0) -> Optional[str]:
    """The chain starts from the hanging pose (all 14 joints 0). Returns the reason it cannot start, or None."""
    missing = [j for j in JOINTS if j not in joint_rad]
    if missing:
        return f"joint state missing for {missing} (are the device nodes running, and /init done?)"
    off = {j: math.degrees(joint_rad[j]) for j in JOINTS if abs(math.degrees(joint_rad[j])) > tol_deg}
    if off:
        listed = ", ".join(f"{j} {v:+.1f} deg" for j, v in off.items())
        return f"not at the hanging pose (|q| <= {tol_deg:.0f} deg): {listed}; run /init from the hanging pose"
    return None


class TrackingMonitor:
    """AK45 tracking watch (v1 watch.py): any joint |measured - sent| > limit for hold_s in a row -> reason.
    Call once per control step (DT)."""

    def __init__(self, limit_deg: float = 10.0, hold_s: float = 0.5):
        self.limit = math.radians(limit_deg)
        self.limit_deg = limit_deg
        self.hold_steps = int(round(hold_s / DT))
        self.count = np.zeros(4, int)

    def update(self, cmd4_rad, meas4_rad) -> Optional[str]:
        err = np.abs(np.asarray(meas4_rad, float) - np.asarray(cmd4_rad, float))
        self.count = np.where(err > self.limit, self.count + 1, 0)
        bad = np.nonzero(self.count >= self.hold_steps)[0]
        if bad.size:
            i = int(bad[0])
            return (f"AK45 {i + 1} tracking: |measured - sent| = {math.degrees(err[i]):.1f} deg > "
                    f"{self.limit_deg:.0f} deg for {self.hold_steps * DT:.1f} s")
        return None


STATUS_MAX_AGE_S = 1.5      # /can/status comes at 2 Hz
AK45_IDS = (1, 2, 3, 4)
TX_DROP_MAX_TICKS = 3       # AK45 tx drops tolerated in a row per motor (can_node resends at 10 Hz)


def can_status_problem(level_error: bool, message: str, kv: Optional[dict], age_s: Optional[float],
                       start: bool) -> Optional[str]:
    """/can/status -> reason not to move, or None. At the start also: the message is recent and every AK45 is
    commandable (ak45_<id> == "None"); while running, command results report blocked motors."""
    if kv is None:
        return "no /can/status (is can_node running?)"
    if level_error:
        return f"CAN bus error: {message}"
    if kv.get("estop") == "true":
        return "e-stop is active (/can/estop)"
    if kv.get("armed") != "true":
        return "can_node not armed: call /init first"
    if start:
        if age_s is None or age_s > STATUS_MAX_AGE_S:
            return f"/can/status too old ({age_s if age_s is None else round(age_s, 2)} s > {STATUS_MAX_AGE_S} s)"
        blocked = [(i, kv.get(f"ak45_{i}")) for i in AK45_IDS if kv.get(f"ak45_{i}") != "None"]
        if blocked:
            return "AK45 not commandable: " + ", ".join(f"AK45 {i} {b}" for i, b in blocked)
    return None


class ResultCheck:
    """Checks each /{dev}/command_result (docs/ARCHITECTURE.md §5.5). Every expected id must be sent, except an
    AK45 id that can_node reports as "id N: tx dropped (resend will retry)": can_node stored the target and
    resends it at 10 Hz, so up to TX_DROP_MAX_TICKS such ticks in a row per motor are tolerated (user decision
    2026-11-27; a small can0 TX queue drops single frames). Servos have no resend: any missing id aborts."""

    def __init__(self):
        self.drops = {i: 0 for i in AK45_IDS}

    def check(self, dev: str, accepted: bool, sent_id, expect, reason: str) -> Optional[str]:
        sent = set(int(i) for i in sent_id)
        missing = [i for i in expect if i not in sent]
        fail = (f"{dev} command not sent: accepted={accepted} sent={sorted(sent)} expected={list(expect)} "
                f"{reason}").strip()
        if not accepted:
            return fail
        if dev != "ak45":
            return fail if missing else None
        for i in expect:
            if i in sent:
                self.drops[i] = 0
        for i in missing:
            if f"id {i}: tx dropped (resend will retry)" not in reason:
                return fail
        for i in missing:
            self.drops[i] += 1
            if self.drops[i] > TX_DROP_MAX_TICKS:
                return f"ak45 {i}: tx dropped {self.drops[i]} ticks in a row ({reason.strip()})"
        return None
