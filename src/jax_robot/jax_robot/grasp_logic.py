"""robot_service decisions without ROS (docs/ARCHITECTURE.md §5.5, plan 5 Task 1).

Frames: the chain (jax_policy) works in the model README document frame; CubeState is in base_link.
  p_doc = Rz(BASE_YAW) p_base + BASE_POS        (base x = world -y, base y = world x)
/sim/truth/cube is already in the document frame. A cube yaw has a 90 deg period, so it is the same number in
both frames once folded to [-45, 45).

Cube sources give the chain one (stamp_s, pos_doc | None) per control step:
  VisionCube    the newest valid frame with its own stamp (re-sent unchanged while no new frame arrives, so the
                cube velocity does not jump to 0); when the newest frame is invalid or older than STALE_S: the
                fingertip midpoint + a latched offset while the hand grips (latched from a gripped frame, or at grip
                onset from the last frame when the marker vanished before the grip), else None
  SimTruthCube  the newest /sim/truth/cube pose and its stamp
  ManualCube    the reference cube + (dx, dy); once gripped (thumb + finger 1 or 2) it rides with the fingertip midpoint
                (provisional assumption for the first real-robot runs, docs/TODO.md)
"""
import math
from typing import Optional, Tuple

import numpy as np

from jax_policy.constants import BASE_POS, BASE_YAW, CUBE_REF_XY, D_SPEC, DT, JOINTS
from jax_policy.grasp import TOUCH_N, digit_forces
from jax_policy.table_shift import D_MAX_M, D_MIN_M

CUBE_REF_Z = 0.760          # README 10: reference cube centre height (document frame)
STALE_S = 0.5               # a cube measurement older than this does not start a grasp / is not re-sent
GRIP_LATCH_MAX_AGE_S = 1.5  # oldest last-seen frame a grip onset may latch from (VisionCube): marker hide -> grip
                            # seen by robot_service 0.6-0.85 s in the sim (grip 0.65-0.75 s after the grasp start
                            # + 10 Hz pressure), x ~2 margin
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
    a latched offset (cube - fingertip midpoint). The offset is latched
      - from each new valid frame seen while gripping (offset = that frame - fingertip midpoint now), and
      - at grip onset (the step the grip forms) with no offset yet, when the marker vanished before the grip
        (live demo 2026-11-27: the closing fingers hid it 0.12 s before the grip): offset = newest valid frame -
        fingertip midpoint at onset. The cube rests where it was last seen until the grip lifts it; the fingers
        closed onto it since. Only when (a) the camera is alive (newest message, valid or not, <= STALE_S old),
        (b) the marker vanished while the camera ran (an invalid frame followed that valid frame within STALE_S)
        and (c) that frame is <= GRIP_LATCH_MAX_AGE_S old: a grip long after the marker vanished (cube knocked
        away or moved) must not inherit that position. Not retried on later gripped steps (the hand may already
        have lifted the cube), only at the next onset.
    The fill is stamped with chain time counted from the base frame (the last frame sampled fresh, or the onset
    frame), so velocities stay consistent with the camera stamps. A fresh valid frame always wins; without a grip
    or an offset the step is "not seen" (None)."""

    def __init__(self):
        self.latest_valid = None        # (stamp_s, pos_doc, yaw_deg)
        self.latest_is_valid = False
        self.latest_msg_stamp = None    # newest message of either kind (camera alive)
        self.vanished_stamp = None      # first invalid message after the newest valid frame
        self.offset = None              # cube - fingertip midpoint (see the class docstring)
        self.latched_stamp = None       # stamp of the frame the offset came from
        self.fill_base = None           # (stamp_s, chain_t) where filled stamps count from
        self.was_gripped = False        # grip at the previous sample (grip onset = not before, now yes)

    def on_msg(self, stamp_s: float, valid: bool, pos_base, yaw_deg: float) -> None:
        stamp_s = float(stamp_s)
        self.latest_is_valid = bool(valid)
        self.latest_msg_stamp = stamp_s
        if valid:
            self.latest_valid = (stamp_s, base_to_doc(pos_base), fold45(yaw_deg))
            self.vanished_stamp = None
        elif self.vanished_stamp is None:
            self.vanished_stamp = stamp_s

    def alive(self, now_s: float) -> bool:
        return self.latest_msg_stamp is not None and now_s - self.latest_msg_stamp <= STALE_S

    def seen(self, now_s: float) -> bool:
        return self.latest_is_valid and self.latest_valid is not None and now_s - self.latest_valid[0] <= STALE_S

    def start(self, now_s: float):
        if not self.latest_is_valid or self.latest_valid is None:
            raise GraspError("no cube: /vision/cube has no valid measurement (is vision_node running and the "
                             "cube in view?)")
        stamp, pos, yaw = self.latest_valid
        if now_s - stamp > STALE_S:
            raise GraspError(f"cube measurement too old: {now_s - stamp:.2f} s (> {STALE_S} s)")
        self.offset = self.latched_stamp = self.fill_base = None
        self.was_gripped = False
        return pos.copy(), yaw

    def _hidden_before_grip(self, now_s: float) -> bool:
        """Grip-onset latch conditions (a)-(c), class docstring."""
        if self.latest_valid is None or self.vanished_stamp is None or self.latest_msg_stamp is None:
            return False
        stamp = self.latest_valid[0]
        return (now_s - self.latest_msg_stamp <= STALE_S                  # (a) camera alive
                and self.vanished_stamp - stamp <= STALE_S                 # (b) vanished while the camera ran
                and now_s - stamp <= GRIP_LATCH_MAX_AGE_S)                # (c) seen recently enough

    def sample(self, now_s: float, pads_n, tip_mid, chain_t: Optional[float] = None) -> CubeSample:
        grip = pads_n is not None and tip_mid is not None and gripped(pads_n)
        onset, self.was_gripped = grip and not self.was_gripped, grip
        fresh = (self.latest_is_valid and self.latest_valid is not None
                 and now_s - self.latest_valid[0] <= STALE_S)
        if not fresh and onset and self.offset is None and self._hidden_before_grip(now_s):
            stamp, pos, _ = self.latest_valid
            self.offset = pos - np.asarray(tip_mid, float)
            self.latched_stamp = stamp
            if self.fill_base is None or self.fill_base[0] != stamp:      # that frame was never sampled fresh
                self.fill_base = (stamp, chain_t)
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

    def __init__(self, dx: float, dy: float, yaw_deg: float, tables=None, dz: float = 0.0):
        self.dx, self.dy, self.yaw = float(dx), float(dy), float(yaw_deg)
        self.tables = tables
        self.pos = np.array([CUBE_REF_XY[0] + self.dx, CUBE_REF_XY[1] + self.dy, CUBE_REF_Z + float(dz)])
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


# ------------------------------------------------------------- 내리기 (docs/superpowers/specs/2026-11-29-stop-recovery-design.md)
LOWER_AK45_RAD_S = 0.4      # at 0.5 the real arm was 9 deg behind (it is stopped at 10)
LOWER_SERVO_RAD_S = 0.7
LOWER_START_MAX_RAD = math.radians(15.0)
_LOWER_RATE = np.array([LOWER_AK45_RAD_S] * 4 + [LOWER_SERVO_RAD_S] * 10)      # JOINTS order: AK45 1-4 first


def _waypoint(p):
    """A trail entry: joint targets, or (targets, speed scale), or (None, seconds to wait)."""
    if isinstance(p, tuple):
        return (None, float(p[1])) if p[0] is None else (np.asarray(p[0], float), float(p[1]))
    return np.asarray(p, float), 1.0


class LowerPath:
    """Waypoints from where the arm is, along the polyline in joint space, every joint at or below its lowering speed (times
    the waypoint's scale). LowerPath(trail, q): the targets of the last run played backward to the hanging pose; time spent
    holding still on the way up costs nothing. LowerPath.along(plan, q): a plan (jax_policy.place) in its own order."""

    def __init__(self, trail, q_now, points=None):
        self.q = np.asarray(q_now, float).copy()
        self.points = [_waypoint(p) for p in (points if points is not None else [*reversed(trail), np.zeros(14)])]
        self.k = 0
        self.waited = 0.0

    @classmethod
    def along(cls, plan, q_now):
        return cls([], q_now, points=plan)

    @property
    def finished(self) -> bool:
        return self.k >= len(self.points)

    def step(self) -> np.ndarray:
        left = DT
        while left > 1e-12 and not self.finished:
            p, v = self.points[self.k]
            if p is None:
                self.waited += left
                left = 0.0
                if self.waited >= v - 1e-9:
                    self.waited, self.k = 0.0, self.k + 1
                break
            d = p - self.q
            need = float(np.max(np.abs(d) / (_LOWER_RATE * v)))
            if need <= left:
                self.q = p.copy()
                left -= need
                self.k += 1
            else:
                self.q = self.q + d * (left / need)
                left = 0.0
        return self.q.copy()

    def rest(self):
        """The way still to go, as a trail (its end first): a motion stopped half way can go on."""
        return list(reversed(self.points[self.k:])) + [self.q.copy()]


def lower_start_problem(joint_q, trail):
    """Reason not to lower, or None. joint_q: name -> rad (AK45 measured, servos last sent)."""
    if not trail:
        return "nothing to lower: no recorded way up (hold the arm and release it)"
    missing = [j for j in JOINTS if j not in joint_q]
    if missing:
        return f"joint state missing for {missing}"
    far = [f"{j} {math.degrees(joint_q[j]):+.1f} deg (left at {math.degrees(v):+.1f})"
           for j, v in zip(JOINTS, _waypoint(trail[-1])[0]) if abs(joint_q[j] - v) > LOWER_START_MAX_RAD]
    if far:
        return "the arm is not where the last run left it: " + ", ".join(far) + "; hold the arm and release it"
    return None


def lower_arm_problem(kv):
    """Reason not to clear an e-stop (/can/arm) for a lowering, or None: a motor that rebooted has another zero."""
    if kv.get("armed") != "true":
        return "not armed: Init first"
    bad = [f"ak45_{i} {kv.get(f'ak45_{i}_hold')}" for i in AK45_IDS
           if kv.get(f"ak45_{i}_hold", "None") != "None"]
    return ("cannot clear the STOP: " + ", ".join(bad) + "; hold the arm and release it") if bad else None


# ------------------------------------------------------------- table height (jax_policy.table_shift)
CUBE_HEIGHT_TOL_M = 0.015   # measured cube height against the entered table height


def table_dz(table_d_m: float) -> float:
    """Goal table_d_m (0: the trained height) -> how much higher the table is than the trained one (m)."""
    d = float(table_d_m) or D_SPEC
    if not D_MIN_M - 1e-9 <= d <= D_MAX_M + 1e-9:
        raise GraspError(f"table height {100 * d:.1f} cm: shoulder axis -> table top must be within "
                         f"{100 * D_MIN_M:.2f}..{100 * D_MAX_M:.2f} cm")
    return D_SPEC - d


def cube_height_problem(cube_z: float, dz: float):
    """A cube seen higher or lower than one lying on the entered table: the height (or the camera) is wrong. None = fine."""
    off = float(cube_z) - (CUBE_REF_Z + dz)
    if abs(off) <= CUBE_HEIGHT_TOL_M:
        return None
    return (f"the cube is {1000 * off:+.0f} mm off the entered table height: by the camera the table is at "
            f"{100 * (D_SPEC - dz - off):.1f} cm, entered {100 * (D_SPEC - dz):.1f} cm")


HAND_UP_MAX_M = 0.010       # 5 mm halves the fingers' force on the table, 15 mm loses half of the cubes (sim, 2026-11-30)


def hand_up(m: float) -> float:
    """Goal hand_up_m: the hand works this much higher over the (real) table."""
    if not 0.0 <= float(m) <= HAND_UP_MAX_M + 1e-9:
        raise GraspError(f"hand clearance {1000 * m:.0f} mm: must be within 0..{1000 * HAND_UP_MAX_M:.0f} mm")
    return float(m)


# ------------------------------------------------------------- is the cube in the hand, without pads (2026-11-30)
class CarryJudge:
    """The hand has gone up and the camera no longer sees the cube lying there: the hand carries it. The marker is hidden or
    tilted in the hand (vision_node calls it invalid then), but a cube left behind lies in plain view. Right on all four
    recorded real attempts (three held, one missed; all pads read 0). While carried the cube moves with the fingertips."""
    RISE_M = 0.03
    UNSEEN_S = 1.0

    def __init__(self):
        self.z0 = self.seen_t = self.pos = self.tip = self.rest_z = None
        self.carried = False

    def step(self, now_s, pos, tip, camera_alive):
        """(carried, cube position or None). pos: the cube as the camera sees it now (None: not seen), tip: fingertips."""
        tip = np.asarray(tip, float)
        if self.z0 is None:
            self.z0, self.seen_t = tip[2], now_s
        if pos is not None:
            self.seen_t, self.pos, self.tip = now_s, np.asarray(pos, float), tip
            if self.rest_z is None:
                self.rest_z = self.pos[2]
        if pos is not None and self.pos[2] - self.rest_z >= self.RISE_M:      # seen in the air
            self.carried = True
            return True, pos
        up = tip[2] - self.z0 >= self.RISE_M
        self.carried = bool(camera_alive and up and self.pos is not None and now_s - self.seen_t >= self.UNSEEN_S)
        if pos is None and self.carried:
            return True, self.pos + tip - self.tip
        return self.carried, pos


# ------------------------------------------------------------- calibration of the hand against the camera (2026-11-30)
CAL_CELLS = (("왼쪽", -0.06, -0.16), ("가운데", -0.08, -0.08), ("오른쪽", -0.08, 0.0))      # name, dx, dy
CAL_UP_M = 0.04             # the hand works this much higher than for a grasp: nothing to touch
CAL_Z_MAX_M = 0.008         # a hand lower than the joints say is raised by at most this; it is never lowered


class Calibration:
    """Offsets (document frame, m) measured at CAL_CELLS; add them to a place the camera sees to get it for the joints.
    Between the cells: linear in dy, outside: the nearest. Void as soon as an AK45 gets a new zero."""

    def __init__(self, measured):
        self.at = sorted((dy, np.asarray(o, float)) for dy, o in measured)

    def offset(self, dy):
        dys = [d for d, _ in self.at]
        return np.array([np.interp(dy, dys, [o[i] for _, o in self.at]) for i in range(3)])

    def raised(self, dy):
        return float(min(max(self.offset(dy)[2], 0.0), CAL_Z_MAX_M))


def base_to_doc_vector(v):
    """A direction in base_link -> document frame (document x = base y, y = -base x)."""
    return np.array([v[1], -v[0], v[2]], float)


def zero_lost(kv):
    """/can/status values: an AK45 has, or will get, another zero than at the last Init (a reboot, never armed)."""
    return any(kv.get(f"ak45_{i}_hold", kv.get(f"ak45_{i}")) in ("NotArmed", "NeedsRearm", "NoFeedback", None)
               for i in AK45_IDS)
