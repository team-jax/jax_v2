"""The grasp chain (README 3, 7; MUJOCO_SIM2SIM.md stages RAISE, SETTLE, INSERT, GRASP_LIFT, RETURN, DONE).

One call of Chain.step() = one 60 Hz control step. Time is the step count x DT; nothing reads a clock.
Output: 14 joint targets (Isaac order, rad, document sign convention) to send to the motors.

  raise   0 <= t < 8.0      P_geo + S -> low-pass + rate limit; thumb first joint closes to -30 deg
  settle  8.0 <= t < 8.65   same rule, the path holds its last knot (README 7.2: fixed 8.65 s on the robot)
  push    75 steps          q_h + smoothstep(k / 60) delta for 60 steps (1.0 s), then held 15 (README 7.3 moves
                            in 30 steps; see PUSH_MOVE)
  grasp                     policy -> force close -> lift IK, 0.5 s blend from the push pose (README 7.4-7.6)
  return  2.5 s + hold      once the cube is 4 cm up for 0.5 s: smoothstep to the L pose (README 7.7)
  done                      README 7.8 conditions for 0.5 s; then the last targets are held
  failed                    the cube was not lifted within grasp_timeout_s of the grasp start, or the done
                            conditions were not met within RETURN_TIMEOUT_S of the return start (dropped)

Motor targets change at most MOTOR_RATE_RAD_S per joint (README 5.3: the trained drives were capped at 1 rad/s;
a real servo tracks whatever it is sent). Observations keep the un-limited targets, as in training.
"""
import math
from dataclasses import dataclass, field
from typing import Optional

import numpy as np

from jax_policy.constants import (ARM_IDS, CUBE_REF_XY, D_SPEC, DT, FINGER_IDS, LIMITS_V3_RAD,
                                  ROTATION_BODY_GRASP_DEG)
from jax_policy.curves import smoothstep
from jax_policy.grasp import DONE_RISE_M, HOLD_STEPS, DoneCheck, FingerClose, LiftIK, ReturnL
from jax_policy.obs import CubeTrack, build_obs
from jax_policy.policy import ActionFilter
from jax_policy.raise_path import RaiseFilter, p_geo, push_delta, thumb_first

N_RAISE_END = 480            # 8.0 s
N_HANDOVER = 519             # 8.65 s
# Push: README 7.3 moves in 30 steps (0.5 s). At 38 of the 164 reach cells that needs more than 1 rad/s (up to
# 1.89; reference cell 0.64), the 1 rad/s motor limit clips the fast joints, the hand path bends and the fingers
# shove the cube 2-3 cm before the grasp. 60 steps (1.0 s): <= 0.95 rad/s at every cell centre. User decision
# 2026-11-27 (ARCHITECTURE 5.5).
PUSH_MOVE, PUSH_HOLD = 60, 15
BLEND_STEPS = 30             # 0.5 s
MOTOR_RATE_RAD_S = 1.0       # README 5.3 drive speed limit (arm and fingers)
RETURN_TIMEOUT_S = 5.0       # 2.5 s return + 0.5 s done hold + margin


class ChainError(Exception):
    pass


@dataclass
class StepInput:
    stamp_s: float                       # cube measurement stamp (s); used only for the velocity
    cube_pos: Optional[np.ndarray]       # (3,) document world, None = not seen this step
    pads_adc01: np.ndarray               # (6,) README 6.1 order, policy input
    pads_force_n: np.ndarray             # (6,) N, closing + done check


@dataclass
class StepOutput:
    q_cmd: np.ndarray                    # (14,) send this to the motors (blend and 1 rad/s rate limit applied)
    stage: str
    t: float
    missing_steps: int
    handover: Optional[dict] = None
    reason: str = ""


def _finite(x, n, what):
    a = np.asarray(x, float)
    if a.shape != (n,) or not np.all(np.isfinite(a)):
        raise ChainError(f"bad {what}: {x!r}")
    return a


class Chain:
    def __init__(self, tables, kin, policy, cube_pos, cube_yaw_deg: float, e: float = 0.0, limits_rad=None,
                 grasp_timeout_s: float = 10.0):
        cube = _finite(cube_pos, 3, "cube position")
        self.dx, self.dy = cube[0] - CUBE_REF_XY[0], cube[1] - CUBE_REF_XY[1]
        if not tables.reachable(self.dx, self.dy):
            raise ChainError(f"cube out of reach: offset ({self.dx:+.3f}, {self.dy:+.3f}) m from the reference "
                             "is outside reach_mask_v65 (README 10)")
        self.tables, self.kin, self.policy, self.e = tables, kin, policy, e
        self.d = D_SPEC - e
        self.limits = np.asarray(LIMITS_V3_RAD if limits_rad is None else limits_rad, float)
        self.timeout_steps = int(round(grasp_timeout_s / DT))
        self.psi = math.radians(float(cube_yaw_deg) - tables.theta_deg(self.dx, self.dy))
        self.delta = push_delta(tables, self.dx, self.dy, e)
        self.filter = RaiseFilter()
        self.track = CubeTrack()
        self.track.pos = cube.copy()
        self.n = 0
        self.stage = "raise"
        self.q_cmd = np.zeros(14)            # sent to the motors (rate limited); starts at the hanging pose
        self.q_des = np.zeros(14)            # stage output before the rate limit
        self.q_h = np.zeros(8)
        self.handover = None
        self.reason = ""
        self.first_max = None                # grasp.grip_limit: without pads
        self.carried = None                  # grip judged from outside (True / False); None: by the pads

    def _clip(self, q):
        return np.clip(q, self.limits[:, 0], self.limits[:, 1])

    def _out(self):
        return StepOutput(self.q_cmd.copy(), self.stage, self.n * DT, self.track.missing_steps, self.handover,
                          self.reason)

    def step(self, inp: StepInput) -> StepOutput:
        pads_adc = _finite(inp.pads_adc01, 6, "pads_adc01")
        pads_n = _finite(inp.pads_force_n, 6, "pads_force_n")
        cube = None if inp.cube_pos is None else _finite(inp.cube_pos, 3, "cube position")
        if self.stage in ("done", "failed"):
            return self._out()
        self.track.update(float(inp.stamp_s), cube)
        t = self.n * DT
        if self.n < N_HANDOVER:
            self.q_h = self.filter.step(p_geo(t) + self.tables.raise_shift(t, self.dx, self.dy, self.e))
            q = np.zeros(14)
            q[list(ARM_IDS)] = self.q_h
            q[12] = thumb_first(t)
            self.q_des = self._clip(q)
            self.stage = "raise" if self.n < N_RAISE_END else "settle"
        elif self.n < N_HANDOVER + PUSH_MOVE + PUSH_HOLD:
            k = min(self.n - N_HANDOVER + 1, PUSH_MOVE)
            q = self.q_des.copy()
            q[list(ARM_IDS)] = self.q_h + smoothstep(k / PUSH_MOVE) * self.delta
            self.q_des = self._clip(q)
            self.stage = "push"
        else:
            if self.stage == "push":
                self._grasp_start()
            self._grasp_step(pads_adc, pads_n)
        if not np.all(np.isfinite(self.q_des)):
            raise ChainError(f"non-finite joint targets at t = {t:.3f} s")
        if self.stage != "failed":
            step = MOTOR_RATE_RAD_S * DT
            self.q_cmd = self._clip(self.q_cmd + np.clip(self.q_des - self.q_cmd, -step, step))
        out = self._out()
        self.n += 1
        return out

    # ------------------------------------------------------------------ grasp (README 7.4)
    def _grasp_start(self):
        self.q_start = self.q_des.copy()
        q = self.q_des.copy()
        q[9] = math.radians(ROTATION_BODY_GRASP_DEG)
        self.q_tgt = self._clip(q)
        self.q_prev = self.q_tgt.copy()
        self.afilter = ActionFilter()
        self.close = FingerClose()
        if self.first_max is not None:
            self.close.first_max = np.asarray(self.first_max, float)
        self.lift = LiftIK(self.kin, self.limits)
        self.lift.start(self.q_tgt)
        self.ret = ReturnL()
        self.done = DoneCheck()
        self.returning = False
        self.rise_count = 0
        self.ret_k = 0
        self.a_hold = np.zeros(3)
        self.z0 = float(self.track.pos[2])
        self.k = 0
        self.stage = "grasp"

    def _grasp_step(self, pads_adc, pads_n):
        tip = self.kin.fk(self.q_tgt).tip_mid
        obs = build_obs(self.q_tgt, self.q_prev, self.track.pos, self.track.vel, tip, pads_adc, self.psi, self.d)
        raw = np.asarray(self.policy(obs), float)
        if raw.shape != (11,) or not np.all(np.isfinite(raw)):
            raise ChainError(f"bad policy output: {raw!r}")
        if self.returning:                       # README 7.7: squeeze of the finger side at max, curls held
            raw = raw.copy()
            raw[7], raw[8:11] = 1.0, self.a_hold
        a = self.afilter.step(raw)
        q = self.q_tgt.copy()
        q[list(FINGER_IDS)] = self.close.step(pads_n, a)
        q[9] = math.radians(ROTATION_BODY_GRASP_DEG)
        rise = float(self.track.pos[2]) - self.z0
        if not self.returning:
            self.rise_count = self.rise_count + 1 if rise >= DONE_RISE_M else 0
            if self.rise_count >= HOLD_STEPS:
                self.returning = True
                self.ret.start(self.lift.target7)
                self.a_hold = a[8:11].copy()
        q[:7] = self.ret.step() if self.returning else self.lift.step(q, a)
        q = self._clip(q)
        w = smoothstep(self.k * DT / (BLEND_STEPS * DT)) if self.k < BLEND_STEPS else 1.0
        self.q_des = self.q_start + w * (q - self.q_start)
        self.q_prev, self.q_tgt = self.q_tgt, q
        self.stage = "return" if self.returning else "grasp"
        if self.returning and self.done.step(self.ret.finished, q[:7], rise, pads_n, self.carried):
            self.stage = "done"
            self.handover = self._handover(q, rise, pads_n)
        elif not self.returning and self.k + 1 >= self.timeout_steps:
            self.stage = "failed"
            self.reason = (f"no lift: the cube was not {DONE_RISE_M * 100:.0f} cm up for 0.5 s within "
                           f"{self.timeout_steps * DT:.1f} s of the grasp start (rise {rise * 100:.1f} cm)")
        elif self.returning:
            self.ret_k += 1
            if self.ret_k >= round(RETURN_TIMEOUT_S / DT):
                self.stage = "failed"
                self.reason = (f"cube lost during the return: README 7.8 done conditions not met within "
                               f"{RETURN_TIMEOUT_S:.1f} s of the return start (rise {rise * 100:.1f} cm)")
        self.k += 1

    def _handover(self, q, rise, pads_n):
        f = self.kin.fk(q)
        return {
            "arm_q_deg": [float(v) for v in np.degrees(q[list(ARM_IDS)])],
            "finger_q_deg": [float(v) for v in np.degrees(q[list(FINGER_IDS)])],
            "hand_pos_m": [float(v) for v in f.hand_pos],
            "hand_quat_wxyz": [float(v) for v in f.hand_quat_wxyz],
            "fingertip_mid_pos_m": [float(v) for v in f.tip_mid],
            "cube_pos_m": [float(v) for v in self.track.pos],
            "cube_rise_m": float(rise),
            "pad_N": [float(v) for v in pads_n],
            "t_after_handover_s": float(self.k * DT),
            "episode_t_s": float(self.n * DT),
        }
