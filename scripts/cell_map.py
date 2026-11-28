#!/usr/bin/env python3
"""Grasp-chain success map over the reach cells, and per-run traces (direct chain + MuJoCo, no ROS).

The chain (jax_policy.Chain: raise + push from the IK tables, grasp_lift_25550 ONNX, force close, DLS lift, L return,
done check) runs against the jax_sim MuJoCo world exactly as src/jax_policy/test/test_chain_mujoco.py does, with the
sim-truth cube. Cells = the reach_mask_v65 cells /sim/reset random_cube samples from (all four corners valid, inside
the training box; jax_sim.cube), cube at the cell centre.

What the chain is fed / how the motors move:
  ideal  as test_chain_mujoco: pads and cube every 60 Hz step, pad force unquantized (deterministic: 1 trial)
  ros    as the live stack's sensors: STM pressure byte (adc12 >> 4) sampled every 10 ms, sent every 100 ms, force from
         the byte like finger_node; /sim/truth/cube at 30 Hz with its stamp; command delay CMD_DELAY_S
  live   ros + robot_service's measured tick timing (late / bunched ticks), random command and pressure delays
  --ak45-slew on (default): the AK45 joints follow their command at <= 1 rad/s in physics time like sim_node's
         Ak45Emulator (and the real drive). test_chain_mujoco has no slew; the ROS cross-check only matches with it.
  --contact: finger-cube contact model (CONTACTS; default = jax_sim's); --patch: EXPERIMENT chain constants
         (PUSH_MOVE, ...), src unchanged. The chain before 2026-11-27: --patch PUSH_MOVE=30 --contact a_mu2.0_c3

Commands (run in the test container; it has mujoco, onnxruntime, pinocchio, cv2):
  map       sweep cells x yaws x modes -> <out>/runs.csv (appends, skips rows already there)
  report    <out>/runs.csv -> cellmap*.png, cells.csv, REPORT.md
  trace     one cube pose -> per-step trace, grasp motion, summary JSON, rendered key frames (--render)
  contacts  contact models x cells x trials -> contacts.csv with the failure class (never-gripped / pivot /
            roll-out / slip), motion series of the failures
  compare   a trace vs ROS recordings (scripts/cell_map_ros.py) at chain times
  replay    a recorded ROS command stream into MuJoCo (optionally with the AK45 slew)
  figure    key frames of rendered traces side by side

  JAX_BUILD_VOLUME=jax_build_robust docker compose -f docker/compose.yaml run --rm -v <out>:/out test \
    python3 scripts/cell_map.py map --out /out --sensing ideal live --trials 2
"""
import argparse
import csv
import json
import math
import multiprocessing as mp
import os
import sys
import time
import zlib

os.environ.setdefault("MUJOCO_GL", "egl")

REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
for pkg in ("jax_policy", "jax_sim", "jax_common"):
    p = os.path.join(REPO, "src", pkg)
    if p not in sys.path:
        sys.path.insert(0, p)

import cv2  # noqa: E402
import numpy as np  # noqa: E402

DEPLOY = os.path.join(REPO, "models", "deploy")
URDF = os.path.join(REPO, "models", "robot_v3", "urdf", "JAXV3_Assembly.urdf")
ROBOT_DIR = os.path.join(REPO, "models", "robot_v3")
JOINTS_YAML = os.path.join(REPO, "src", "jax_common", "config", "joints.yaml")

YAWS = (-30.0, 0.0, 30.0)
CMD_DELAY_S = 0.008          # ros sensing: robot_service -> device node -> can_node -> vcan -> sim (a few ms)
# live sensing = ros + the control timing of the live stack: robot_service's 60 Hz timer measured 58.6 Hz in the ROS
# cross-check (scripts/cell_map_ros.py, chain time vs wall), so each control step lets LIVE_TICK_S of physics pass,
# with jitter; the command delay varies per step. Raise / push are open loop, so only timing can vary them.
AK45_SPEED_RAD_S = 1.0       # jax_sim.ak45_emu.Ak45Emulator max_speed_rad_s (sim_node default)
# Tick intervals of robot_service's commands as received over DDS in the ROS cross-check (4 runs, 3800 ticks):
# p10 13.5-14.3 ms, p50 16.6, p90 19-20, p99 33-38, max 55-82; ~5 % > 25 ms (late), ~3 % < 8 ms (catch-up).
# Mixture: LIVE_LATE_P late U(LIVE_LATE_S), LIVE_BUNCH_P bunched U(LIVE_BUNCH_S), else N(LIVE_TICK_S, LIVE_TICK_JITTER_S).
LIVE_TICK_S = 0.0160
LIVE_TICK_JITTER_S = 0.0018
LIVE_LATE_P, LIVE_LATE_S = 0.05, (0.025, 0.065)
LIVE_BUNCH_P, LIVE_BUNCH_S = 0.03, (0.003, 0.008)
LIVE_CMD_DELAY_S = (0.003, 0.015)
LIVE_PRESSURE_DELAY_S = (0.003, 0.020)    # STM frame -> can_node -> finger_node -> robot_service
PRESSURE_SAMPLE_S = 0.010    # sim_node PRESSURE_EVERY = 5 physics steps
PRESSURE_SEND_S = 0.100      # STM frame 0x006 every 100 ms (can_feeder)
TRUTH_S = 1.0 / 30.0         # sim_node truth_hz
MAX_T = 30.0
SLIP_MM = 5.0                # cube moved this far in the hand frame after it first rose 1 cm -> slip
DIGITS = ("f1", "f2", "thumb")
PAD_BODIES = ("Finger_1_1", "Finger_2_1", "Finger_3_1", "Finger_1_2", "Finger_2_2", "Finger_3_2")
TIP_BODIES = ("Finger_1_2", "Finger_2_2", "Finger_3_2")
LIVE_CELLS = {(-0.295, 0.27): "reference (live 4/4 @ yaw 0)", (-0.375, 0.43): "live 3/4 @ yaw 30",
              (-0.415, 0.17): "weak (live vision 0/4, truth 1/2 @ yaw 15)"}


# finger-cube contact models (finger pad bodies x cube pairs only; World keeps everything else). Until 2026-11-27
# jax_sim.world built them with condim 3 (variant a: the torsional coefficient friction[2] is ignored, a point pinch
# can pivot freely); since then its default is variant b 0.005 (WorldParams.finger_cube_*).
DEFAULT_CONTACT = "b_mu2.0_c4_t0.005"
CONTACTS = {
    "a_mu2.0_c3": dict(mu=2.0, condim=3, torsion=0.005),       # jax_sim default before 2026-11-27
    "b_mu2.0_c4_t0.005": dict(mu=2.0, condim=4, torsion=0.005),  # jax_sim default since 2026-11-27
    "b_mu2.0_c4_t0.010": dict(mu=2.0, condim=4, torsion=0.010),
    "c_mu2.5_c3": dict(mu=2.5, condim=3, torsion=0.005),
}
DIGIT_OF = {"Finger_1_1": 0, "Finger_1_2": 0, "Finger_2_1": 1, "Finger_2_2": 1, "Finger_3_1": 2, "Finger_3_2": 2}


def apply_contact(world, variant):
    """Override the finger-pad x cube contact pairs (model fields, this process only). None = World's default.
    Returns the pair count."""
    if variant in (None, ""):
        return 0
    c = CONTACTS[variant]
    m = world.model
    n = 0
    for i in range(m.npair):
        name = m.pair(i).name
        if name.endswith("__cube") and name.split("_col")[0] in PAD_BODIES:
            m.pair_dim[i] = c["condim"]
            m.pair_friction[i, :3] = (c["mu"], c["mu"], c["torsion"])
            n += 1
    if n == 0:
        raise RuntimeError("no finger-cube pairs found")
    return n


# ----------------------------------------------------------------------------------------------- cells
def reach_cells():
    """(dx, dy) cell centres /sim/reset random_cube samples from (jax_sim.cube.sample_cube), with the bounds."""
    from jax_sim.cube import DX_RANGE, DY_RANGE
    with np.load(os.path.join(DEPLOY, "reach_mask_v65.npz")) as m:
        gx, gy, v = m["gx"].astype(float), m["gy"].astype(float), m["valid"]
    cells = []
    for i in range(len(gx) - 1):
        for j in range(len(gy) - 1):
            if not (v[i, j] and v[i + 1, j] and v[i, j + 1] and v[i + 1, j + 1]):
                continue
            if (gx[i + 1] <= DX_RANGE[0] + 1e-6 or gx[i] >= DX_RANGE[1] - 1e-6
                    or gy[j + 1] <= DY_RANGE[0] + 1e-6 or gy[j] >= DY_RANGE[1] - 1e-6):
                continue
            cells.append(dict(dx=round((gx[i] + gx[i + 1]) / 2, 4), dy=round((gy[j] + gy[j + 1]) / 2, 4),
                              x0=gx[i], x1=gx[i + 1], y0=gy[j], y1=gy[j + 1]))
    return cells


# ----------------------------------------------------------------------------------------------- one run
class _Ctx:
    """Per-process heavy objects (tables, kinematics, ONNX session)."""

    def __init__(self):
        from jax_common.joints import JointTable
        from jax_policy.kinematics import Kinematics
        from jax_policy.policy import OnnxPolicy
        from jax_policy.tables import Tables
        self.table = JointTable.load(JOINTS_YAML)
        self.tables = Tables.load(DEPLOY)
        self.kin = Kinematics(URDF)
        self.policy = OnnxPolicy(os.path.join(DEPLOY, "grasp_lift_25550.onnx"))


class _RecPolicy:
    """Pass-through policy that keeps the last raw action and observation (no change to the chain)."""

    def __init__(self, policy):
        self.policy, self.raw, self.obs = policy, None, None

    def __call__(self, obs):
        self.obs = np.asarray(obs, float).copy()
        self.raw = self.policy(obs)
        return self.raw


def _quat_R(q):
    w, x, y, z = q
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
                     [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
                     [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)]])


def _cube_tilt_deg(q):
    return math.degrees(math.acos(min(1.0, abs(_quat_R(q)[2, 2]))))


def _cube_yaw_deg(q):
    w, x, y, z = q
    return math.degrees(math.atan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z)))


class _Probe:
    """Contact / body readouts from the MuJoCo world (read only)."""

    def __init__(self, world):
        import mujoco
        self.mj = mujoco
        m = world.model
        self.w = world
        self.cube_geom = m.geom("cube_box").id
        self.table_geom = m.geom("table").id
        self.body_name = {b: m.body(b).name for b in range(m.nbody)}
        self.tip_ids = [m.body(b).id for b in TIP_BODIES]
        self.hand_id = m.body("MG996R").id
        self.pad_ids = {m.body(b).id for b in PAD_BODIES}
        self.c6 = np.zeros(6)

    def tip_mid(self):
        return np.mean([self.w.data.xpos[i] for i in self.tip_ids], axis=0)

    def hand_pos(self):
        return self.w.data.xpos[self.hand_id].copy()

    def hand_R(self):
        return self.w.data.xmat[self.hand_id].reshape(3, 3).copy()

    def digit_points(self):
        """Per digit (f1, f2, thumb): force-weighted contact point on the cube (world), normal force N, contacts."""
        m, d = self.w.model, self.w.data
        acc = [[np.zeros(3), 0.0, 0] for _ in range(3)]
        for i in range(d.ncon):
            c = d.contact[i]
            g1, g2 = c.geom1, c.geom2
            if self.cube_geom not in (g1, g2):
                continue
            other = g2 if g1 == self.cube_geom else g1
            k = DIGIT_OF.get(self.body_name[int(m.geom_bodyid[other])])
            if k is None:
                continue
            self.mj.mj_contactForce(m, d, i, self.c6)
            fn = abs(float(self.c6[0]))
            acc[k][0] += fn * c.pos
            acc[k][1] += fn
            acc[k][2] += 1
        return [(a[0] / a[1] if a[1] > 1e-9 else None, a[1], a[2]) for a in acc]

    def cube_contacts(self):
        """{robot body name: normal force N} on the cube, and the cube-table normal force."""
        m, d = self.w.model, self.w.data
        out, table = {}, 0.0
        for i in range(d.ncon):
            c = d.contact[i]
            g1, g2 = c.geom1, c.geom2
            if self.cube_geom not in (g1, g2):
                continue
            other = g2 if g1 == self.cube_geom else g1
            self.mj.mj_contactForce(m, d, i, self.c6)
            fn = abs(float(self.c6[0]))
            if other == self.table_geom:
                table += fn
                continue
            b = self.body_name[int(m.geom_bodyid[other])]
            out[b] = out.get(b, 0.0) + fn
        return out, table


def sim_holder_pose():
    """base_link <- Holder as sim_node places it (jax_description xacro defaults = the placeholder camera mount).
    Needs the built workspace (source /build/install/setup.bash)."""
    from ament_index_python.packages import get_package_share_directory
    from jax_sim.camera import model_frames, xacro_mappings
    share = get_package_share_directory("jax_description")
    return model_frames(os.path.join(share, "urdf", "jax.urdf.xacro"), xacro_mappings({}))["Holder"]


def run_one(ctx, x, y, yaw_deg, sensing="ideal", seed=0, trace=None, snap=None, max_t=MAX_T, contact=None,
            holder=None, slew=True):
    """Run the chain once. Returns the summary dict. trace: list to append per-step dicts to.
    snap(name, t) -> called at key moments (for rendering). slew: the AK45 joints (Isaac 0-3) follow their command
    at <= AK45_SPEED_RAD_S in physics time, as sim_node's Ak45Emulator (and the real drive) does; False = targets
    jump to each command like test_chain_mujoco."""
    from jax_common.pressure import adc10_to_force_n, decode_pressure, encode_pressure, force_to_adc10
    from jax_policy.chain import Chain, StepInput
    from jax_policy.constants import CUBE_REF_XY, DT, JOINTS
    from jax_policy.grasp import DONE_RISE_M, TOUCH_N
    from jax_sim.world import TIMESTEP, World

    world = World.build(ROBOT_DIR, ctx.table, holder_pose=holder)
    apply_contact(world, contact)
    world.place_cube(x, y, math.radians(yaw_deg))
    world.settle(1.0)
    world.data.time = 0.0
    probe = _Probe(world)
    cube0, q0 = world.cube_pose()
    pol = _RecPolicy(ctx.policy)
    chain = Chain(ctx.tables, ctx.kin, pol, cube_pos=cube0, cube_yaw_deg=yaw_deg)
    rng = np.random.default_rng(seed)

    ros = sensing in ("ros", "live")
    live = sensing == "live"
    t_phys = 0.0
    # ros sensing state
    p_phase = float(rng.uniform(0.0, PRESSURE_SEND_S)) if ros else 0.0
    c_phase = float(rng.uniform(0.0, TRUTH_S)) if ros else 0.0
    next_sample, next_send, next_truth = 0.0, p_phase, c_phase
    frame = encode_pressure([0.0] * 6)
    seen_adc = [0] * 6
    seen_cube = (0.0, cube0.copy())
    pending = []                     # (apply_at, targets)
    pads_q = []                      # (visible_at, adc) pressure frames on their way
    ak = [JOINTS[i] for i in range(4)]
    q_start = world.q()
    slew_q = {j: q_start[j] for j in ak}
    cmd = {"now": None, "dirty": False}
    lim = AK45_SPEED_RAD_S * TIMESTEP

    def apply(targets):
        cmd["now"], cmd["dirty"] = targets, True

    def physics_until(t_end):
        nonlocal next_sample, next_send, next_truth, frame, seen_adc, seen_cube
        while world.data.time < t_end - 1e-9:
            if pending and world.data.time >= pending[0][0] - 1e-9:
                apply(pending.pop(0)[1])
            if cmd["now"] is not None:
                if slew:
                    tg = dict(cmd["now"]) if cmd["dirty"] else {}
                    for j in ak:
                        slew_q[j] += max(-lim, min(lim, cmd["now"][j] - slew_q[j]))
                        tg[j] = slew_q[j]
                    world.set_targets(tg)
                elif cmd["dirty"]:
                    world.set_targets(cmd["now"])
                cmd["dirty"] = False
            world.step()
            if ros:
                t = world.data.time
                if t >= next_sample - 1e-9:
                    frame = encode_pressure(world.pad_forces())
                    next_sample += PRESSURE_SAMPLE_S
                if t >= next_send - 1e-9:
                    lat = float(rng.uniform(*LIVE_PRESSURE_DELAY_S)) if live else 0.0
                    pads_q.append((t + lat, decode_pressure(frame)))
                    next_send += PRESSURE_SEND_S
                while pads_q and t >= pads_q[0][0] - 1e-9:
                    seen_adc = pads_q.pop(0)[1]
                if t >= next_truth - 1e-9:
                    seen_cube = (t, world.cube_pose()[0])
                    next_truth += TRUTH_S

    rec = dict(x=round(x, 4), y=round(y, 4), dx=round(x - CUBE_REF_XY[0], 4), dy=round(y - CUBE_REF_XY[1], 4),
               yaw=yaw_deg, sensing=sensing, seed=seed, contact=contact or DEFAULT_CONTACT, ak45_slew=bool(slew))
    st = dict(stage=None, z0=None, t_grasp=None, xy_grasp=None, grip_t=None, rel_grip=None, slip_t=None,
              first_touch=[None] * 3, max_digit=np.zeros(3), max_rise=0.0, t_rise4=None, t_return=None,
              palm_max=0.0, palm_body="", push_palm_max=0.0, push_palm_body="", drop_t=None, peak_rise_t=None,
              min_table_n_after_grip=None)
    out = None
    stage_t = {}
    for n in range(int(max_t / DT)):
        t = n * DT
        pads = np.array(world.pad_forces())
        cube, cq = world.cube_pose()
        if ros:
            adc = np.array(seen_adc, float)
            pads_in = np.array([adc10_to_force_n(int(a)) for a in seen_adc])
            stamp, cube_in = seen_cube
        else:
            adc = np.array([force_to_adc10(f) for f in pads], float)
            pads_in, stamp, cube_in = pads, t, cube.copy()
        out = chain.step(StepInput(stamp, np.asarray(cube_in, float).copy(), adc / 1023.0, pads_in))
        if out.stage != st["stage"]:
            st["stage"] = out.stage
            stage_t[out.stage] = round(out.t, 3)
            if snap:
                snap(f"{out.stage}_start", out.t)
            if out.stage == "grasp":
                st["z0"], st["t_grasp"], st["xy_grasp"] = cube[2], out.t, cube[:2].copy()
                R = probe.hand_R()
                rec["push_cube_travel_mm"] = round(1000 * float(np.linalg.norm(cube[:2] - cube0[:2])), 1)
                rec["push_cube_dyaw_deg"] = round(((_cube_yaw_deg(cq) - _cube_yaw_deg(q0)) + 45) % 90 - 45, 1)
                rel = R.T @ (cube - probe.tip_mid())
                rec["pregrasp_cube_minus_tip_hand_mm"] = [round(1000 * float(v), 1) for v in rel]
                rec["pregrasp_cube_minus_tip_world_mm"] = [round(1000 * float(v), 1) for v in cube - probe.tip_mid()]
            if out.stage == "return":
                st["t_return"] = out.t
        contacts, table_n = probe.cube_contacts()
        palm = {b: f for b, f in contacts.items() if b not in PAD_BODIES}
        palm_b = max(palm, key=palm.get) if palm else ""
        palm_f = palm.get(palm_b, 0.0) if palm else 0.0
        if out.stage in ("raise", "settle", "push") and palm_f > st["push_palm_max"]:
            st["push_palm_max"], st["push_palm_body"] = palm_f, palm_b
        digits = pads[:3] + pads[3:]
        if st["z0"] is not None:
            rise = float(cube[2] - st["z0"])
            if rise > st["max_rise"]:
                st["max_rise"], st["peak_rise_t"] = rise, out.t
            if st["t_rise4"] is None and rise >= DONE_RISE_M:
                st["t_rise4"] = out.t
            if st["max_rise"] >= DONE_RISE_M and rise < 0.5 * st["max_rise"] and st["drop_t"] is None:
                st["drop_t"] = out.t
            st["max_digit"] = np.maximum(st["max_digit"], digits)
            for i in range(3):
                if st["first_touch"][i] is None and digits[i] >= TOUCH_N:
                    st["first_touch"][i] = out.t
            if palm_f > st["palm_max"]:
                st["palm_max"], st["palm_body"] = palm_f, palm_b
            grip = digits[2] >= TOUCH_N and (digits[0] >= TOUCH_N or digits[1] >= TOUCH_N)
            if grip and st["grip_t"] is None:
                st["grip_t"] = out.t
                if snap:
                    snap("grip", out.t)
            # slip: once the cube is 1 cm up, its position in the hand (MG996R) frame drifts > SLIP_MM
            rel = probe.hand_R().T @ (cube - probe.hand_pos())
            if st["rel_grip"] is None and rise >= 0.01:
                st["rel_grip"] = rel.copy()
            if st["rel_grip"] is not None and st["slip_t"] is None \
                    and 1000 * float(np.linalg.norm(rel - st["rel_grip"])) > SLIP_MM:
                st["slip_t"] = out.t
                if snap:
                    snap("slip", out.t)
        if trace is not None:
            a = chain.afilter.a.copy() if hasattr(chain, "afilter") else np.zeros(11)
            tip = probe.tip_mid()
            relw = cube - tip
            relh = probe.hand_R().T @ relw
            row = dict(t=round(out.t, 4), stage=out.stage, cube=cube.round(5).tolist(),
                       cube_tilt_deg=round(_cube_tilt_deg(cq), 2), cube_yaw_deg=round(_cube_yaw_deg(cq), 2),
                       tip_mid=tip.round(5).tolist(), cube_minus_tip_hand_mm=(1000 * relh).round(1).tolist(),
                       pads=np.round(pads, 3).tolist(), pads_in=np.round(pads_in, 3).tolist(),
                       digits=np.round(digits, 3).tolist(), palm_contacts={k: round(v, 3) for k, v in palm.items()},
                       table_n=round(table_n, 3),
                       q_cmd_deg=np.degrees(out.q_cmd).round(2).tolist(),
                       q_deg=[round(math.degrees(world.q()[j]), 2) for j in JOINTS],
                       raw_action=(np.round(pol.raw, 3).tolist() if pol.raw is not None and out.stage in
                                   ("grasp", "return", "done", "failed") else None),
                       action=np.round(a, 3).tolist())
            if hasattr(chain, "close"):
                row["finger_q_deg"] = np.degrees(chain.close.q).round(2).tolist()
            row["cube_quat"] = np.round(cq, 5).tolist()
            row["hand_pos"] = probe.hand_pos().round(5).tolist()
            row["hand_R"] = probe.hand_R().round(5).flatten().tolist()
            row["digit_pts"] = [None if p_ is None else np.round(p_, 5).tolist() for p_, _, _ in probe.digit_points()]
            row["contact_dims"] = sorted({int(world.data.contact[i].dim) for i in range(world.data.ncon)})
            trace.append(row)
        if out.stage in ("done", "failed"):
            if snap:
                snap(out.stage, out.t)
            break
        if st["t_grasp"] is not None and snap and abs(out.t - (st["t_grasp"] + 1.5)) < DT / 2:
            snap("grasp+1.5s", out.t)
        targets = {j: float(v) for j, v in zip(JOINTS, out.q_cmd)}
        if live:
            now = world.data.time
            pending.append((now + float(rng.uniform(*LIVE_CMD_DELAY_S)), targets))
            pending.sort(key=lambda p_: p_[0])
            u = rng.uniform()
            if u < LIVE_LATE_P:
                dt_tick = rng.uniform(*LIVE_LATE_S)
            elif u < LIVE_LATE_P + LIVE_BUNCH_P:
                dt_tick = rng.uniform(*LIVE_BUNCH_S)
            else:
                dt_tick = np.clip(rng.normal(LIVE_TICK_S, LIVE_TICK_JITTER_S), 0.010, 0.025)
            t_phys = now + float(dt_tick)
            physics_until(t_phys)
            continue
        if ros:
            pending.append((t + CMD_DELAY_S, targets))
        else:
            apply(targets)
        physics_until((n + 1) * DT)
    cube, cq = world.cube_pose()
    tg = st["t_grasp"]
    rel_t = lambda v: None if v is None or tg is None else round(v - tg, 3)
    rec.update(stage=out.stage if out.stage in ("done", "failed") else "timeout", reason=out.reason,
               t_end=round(out.t, 3), max_rise_cm=round(100 * st["max_rise"], 2),
               t_grasp=stage_t.get("grasp"), t_return=stage_t.get("return"),
               first_touch_s=[rel_t(v) for v in st["first_touch"]], grip_s=rel_t(st["grip_t"]),
               slip_s=rel_t(st["slip_t"]), rise4_s=rel_t(st["t_rise4"]), drop_s=rel_t(st["drop_t"]),
               max_digit_n=[round(float(v), 2) for v in st["max_digit"]],
               palm_max_n=round(st["palm_max"], 2), palm_body=st["palm_body"],
               push_palm_max_n=round(st["push_palm_max"], 2), push_palm_body=st["push_palm_body"],
               end_cube_tilt_deg=round(_cube_tilt_deg(cq), 1),
               end_cube_rise_cm=round(100 * float(cube[2] - (st["z0"] or cube0[2])), 2))
    if out.handover:
        rec["handover_rise_cm"] = round(100 * out.handover["cube_rise_m"], 2)
        rec["handover_pad_n"] = [round(v, 2) for v in out.handover["pad_N"]]
    return rec


def failure_mode(rec):
    if rec["stage"] == "done":
        return "done"
    r = rec.get("reason", "")
    if rec["stage"] == "timeout":
        return "timeout (no chain end)"
    if r.startswith("no lift"):
        return "no lift"
    if r.startswith("cube lost during the return"):
        return "cube lost during the return"
    return r.split(":")[0] or rec["stage"]


# ----------------------------------------------------------------------------------------------- map
CSV_FIELDS = ("x", "y", "dx", "dy", "yaw", "sensing", "seed", "ak45_slew", "contact", "stage", "mode", "reason", "t_end", "max_rise_cm",
              "handover_rise_cm", "t_grasp", "t_return", "grip_s", "slip_s", "rise4_s", "drop_s",
              "first_touch_s", "max_digit_n", "palm_max_n", "palm_body", "push_palm_max_n", "push_palm_body",
              "push_cube_travel_mm", "push_cube_dyaw_deg", "pregrasp_cube_minus_tip_hand_mm",
              "pregrasp_cube_minus_tip_world_mm", "end_cube_tilt_deg", "end_cube_rise_cm", "handover_pad_n",
              "wall_s")

_CTX = None


def _init_worker():
    global _CTX
    try:
        os.nice(10)
    except OSError:
        pass
    _CTX = _Ctx()


def _job(args):
    x, y, yaw, sensing, seed, slew, contact = args
    t0 = time.time()
    try:
        rec = run_one(_CTX, x, y, yaw, sensing, seed, slew=slew, contact=contact)
    except Exception as e:                 # keep the sweep going; the row says what broke
        rec = dict(x=round(x, 4), y=round(y, 4), yaw=yaw, sensing=sensing, seed=seed, ak45_slew=slew,
                   stage="error", reason=repr(e))
    rec["mode"] = failure_mode(rec) if rec["stage"] != "error" else "script error"
    rec["wall_s"] = round(time.time() - t0, 1)
    return rec


def _seed(dx, dy, yaw, trial):
    return zlib.crc32(f"{dx:.4f},{dy:.4f},{yaw:.1f},{trial}".encode()) & 0x7FFFFFFF


def _key(x, y, yaw, sensing, seed, slew):
    return (round(float(x), 4), round(float(y), 4), round(float(yaw), 1), sensing, int(seed), bool(slew))


def _cell_val(v):
    if isinstance(v, (list, tuple)):
        return json.dumps(v)
    return "" if v is None else v


def read_runs(path):
    rows = []
    if not os.path.exists(path):
        return rows
    with open(path) as f:
        for r in csv.DictReader(f):
            for k in ("x", "y", "dx", "dy", "yaw", "max_rise_cm"):
                if r.get(k) not in (None, ""):
                    r[k] = float(r[k])
            r["seed"] = int(r["seed"])
            r["ak45_slew"] = str(r.get("ak45_slew")) == "True"
            rows.append(r)
    return rows


def cmd_map(a):
    from jax_policy.constants import CUBE_REF_XY
    os.makedirs(a.out, exist_ok=True)
    path = os.path.join(a.out, "runs.csv")
    done = {_key(r["x"], r["y"], r["yaw"], r["sensing"], r["seed"], r["ak45_slew"]) for r in read_runs(path)}
    slew = a.ak45_slew == "on"
    cells = reach_cells()
    if a.limit:
        cells = cells[:: max(1, len(cells) // a.limit)][:a.limit]
    jobs = []
    for sensing in a.sensing:
        trials = 1 if sensing == "ideal" else a.trials
        for c in cells:
            for yaw in a.yaws:
                for trial in range(trials):
                    x, y = CUBE_REF_XY[0] + c["dx"], CUBE_REF_XY[1] + c["dy"]
                    seed = 0 if sensing == "ideal" else _seed(c["dx"], c["dy"], yaw, trial)
                    if _key(x, y, yaw, sensing, seed, slew) not in done:
                        jobs.append((x, y, float(yaw), sensing, seed, slew, a.contact))
    print(f"{len(cells)} cells, yaws {a.yaws}, sensing {a.sensing}: {len(jobs)} runs to do "
          f"({len(done)} already in {path}), {a.workers} workers", flush=True)
    new = not os.path.exists(path)
    t0 = time.time()
    with open(path, "a", newline="") as f, mp.get_context("fork").Pool(a.workers, _init_worker) as pool:
        w = csv.DictWriter(f, CSV_FIELDS, extrasaction="ignore")
        if new:
            w.writeheader()
        for k, rec in enumerate(pool.imap_unordered(_job, jobs), 1):
            w.writerow({kk: _cell_val(rec.get(kk)) for kk in CSV_FIELDS})
            f.flush()
            if k % 10 == 0 or k == len(jobs) or rec["stage"] != "done":
                el = time.time() - t0
                print(f"[{k}/{len(jobs)} {el:.0f}s eta {el / k * (len(jobs) - k):.0f}s] "
                      f"({rec['x']:.3f}, {rec['y']:.3f}) yaw {rec['yaw']:+.0f} {rec['sensing']}: {rec['stage']} "
                      f"{rec.get('reason', '')[:70]} rise {rec.get('max_rise_cm')} cm ({rec['wall_s']} s)", flush=True)


# ----------------------------------------------------------------------------------------------- grasp kinematics
def _log_rot(R):
    c = max(-1.0, min(1.0, (np.trace(R) - 1) / 2))
    a = math.acos(c)
    if a < 1e-6:
        return np.zeros(3)
    v = np.array([R[2, 1] - R[1, 2], R[0, 2] - R[2, 0], R[1, 0] - R[0, 1]])
    return a * v / (2 * math.sin(a)) if a < math.pi - 1e-4 else a * np.sqrt(np.maximum(np.diag(R) + 1, 0) / 2)


def grasp_motion(trace, touch_n=0.3):
    """Cube motion in the hand (MG996R) frame from the grip on: translation (mm), rotation about the pinch axis
    (thumb contact -> finger 1/2 contact centroid, fixed in the hand at the grip) and about the other axes (deg),
    and how far the thumb / finger contact points walked on the cube surface (mm, cube frame).
    Returns (summary dict, per-row series list)."""
    g = None
    for k, r in enumerate(trace):
        d = r["digits"]
        if r["stage"] in ("grasp", "return") and d[2] >= touch_n and (d[0] >= touch_n or d[1] >= touch_n) \
                and r["digit_pts"][2] is not None and (r["digit_pts"][0] or r["digit_pts"][1]):
            g = k
            break
    if g is None:
        return dict(gripped=False), []

    def frame(r):
        Rh = np.asarray(r["hand_R"]).reshape(3, 3)
        Rc = _quat_R(r["cube_quat"])
        return Rh, Rc, np.asarray(r["hand_pos"]), np.asarray(r["cube"])

    Rh, Rc, hp, cp = frame(trace[g])
    d = trace[g]["digits"]
    pts = trace[g]["digit_pts"]
    fw = [(np.asarray(pts[i]), d[i]) for i in (0, 1) if pts[i] is not None]
    pf = sum(p_ * w for p_, w in fw) / sum(w for _, w in fw)
    pt = np.asarray(pts[2])
    axis_h = Rh.T @ (pf - pt)
    width_mm = 1000 * float(np.linalg.norm(axis_h))
    axis_h /= np.linalg.norm(axis_h)
    Rch0 = Rh.T @ Rc
    pch0 = Rh.T @ (cp - hp)
    thumb_c0 = Rc.T @ (pt - cp)
    fing_c0 = Rc.T @ (pf - cp)
    series = []
    for r in trace[g:]:
        Rh, Rc, hp, cp = frame(r)
        dR = (Rh.T @ Rc) @ Rch0.T
        v = _log_rot(dR)
        piv = float(np.degrees(v @ axis_h))
        other = float(np.degrees(np.linalg.norm(v - (v @ axis_h) * axis_h)))
        tr = 1000 * float(np.linalg.norm(Rh.T @ (cp - hp) - pch0))
        p = r["digit_pts"]
        tw = None if p[2] is None else 1000 * float(np.linalg.norm(Rc.T @ (np.asarray(p[2]) - cp) - thumb_c0))
        fpts = [(np.asarray(p[i]), r["digits"][i]) for i in (0, 1) if p[i] is not None and r["digits"][i] > 0]
        fwk = None
        if fpts:
            pf_ = sum(a * w for a, w in fpts) / sum(w for _, w in fpts)
            fwk = 1000 * float(np.linalg.norm(Rc.T @ (pf_ - cp) - fing_c0))
        series.append(dict(t=r["t"], stage=r["stage"], pivot_deg=round(piv, 2), other_rot_deg=round(other, 2),
                           trans_mm=round(tr, 2), thumb_walk_mm=None if tw is None else round(tw, 2),
                           finger_walk_mm=None if fwk is None else round(fwk, 2), digits=r["digits"],
                           rise_cm=None, cube_tilt_deg=r["cube_tilt_deg"]))
    return dict(gripped=True, t_grip=trace[g]["t"], pinch_width_mm=round(width_mm, 1),
                pinch_axis_hand=np.round(axis_h, 3).tolist()), series


def classify(rec, motion, series, rot_deg=20.0, slip_mm=10.0):
    """Failure class from the grasp_motion series up to the failure (the drop for a return loss, the end for no lift):
      never-gripped  no grip formed (pre-grasp misalignment), or a grip held < 30 % of the time with no big motion
      pivot          the cube turned >= rot_deg about the pinch axis first (what torsional friction resists)
      roll-out       it turned >= rot_deg about an axis across the pinch axis first (tips out of an edge pinch)
      slip           it translated >= slip_mm in the hand first (sliding along the pads)
    The first threshold crossed wins; on the same step the largest value / threshold."""
    if not motion.get("gripped"):
        return ("done" if rec["stage"] == "done" else "never-gripped"), {}
    end_t = rec["t_end"]
    if rec.get("drop_s") not in (None, ""):
        end_t = float(rec["t_grasp"]) + float(rec["drop_s"])
    upto = [r for r in series if r["t"] <= end_t + 1e-9] or series[:1]
    first = {}
    for r in upto:
        for k, v, thr in (("pivot", abs(r["pivot_deg"]), rot_deg), ("roll-out", r["other_rot_deg"], rot_deg),
                          ("slip", r["trans_mm"], slip_mm)):
            if k not in first and v >= thr:
                first[k] = (r["t"], v / thr)
    gripped_rows = [r for r in upto if r["thumb_walk_mm"] is not None and r["finger_walk_mm"] is not None]
    info = dict(max_pivot_deg=max(abs(r["pivot_deg"]) for r in upto),
                max_other_rot_deg=max(r["other_rot_deg"] for r in upto), max_trans_mm=max(r["trans_mm"] for r in upto),
                t_pivot=first.get("pivot", (None,))[0], t_roll=first.get("roll-out", (None,))[0],
                t_slip=first.get("slip", (None,))[0],
                max_thumb_walk_mm=max((r["thumb_walk_mm"] or 0) for r in upto),
                max_finger_walk_mm=max((r["finger_walk_mm"] or 0) for r in upto),
                walk_before_release_mm=(round(max(gripped_rows[-1]["thumb_walk_mm"], gripped_rows[-1]["finger_walk_mm"]), 1)
                                        if gripped_rows else None))
    if rec["stage"] == "done":
        return "done", info
    if not first:
        held = sum(1 for r in upto if r["digits"][2] >= 0.3 and max(r["digits"][:2]) >= 0.3) / max(1, len(upto))
        info["grip_fraction"] = round(held, 2)
        return ("never-gripped" if held < 0.3 else "held-no-lift"), info
    cls = min(first, key=lambda k: (first[k][0], -first[k][1]))
    return cls, info


# ----------------------------------------------------------------------------------------------- contact variants
CONTACT_FIELDS = ("x", "y", "yaw", "sensing", "seed", "ak45_slew", "contact", "stage", "mode", "class", "reason", "max_rise_cm",
                  "grip_s", "slip_s", "drop_s", "t_grasp", "pinch_width_mm", "max_pivot_deg", "max_other_rot_deg",
                  "max_trans_mm", "t_pivot", "t_roll", "t_slip", "max_thumb_walk_mm", "max_finger_walk_mm",
                  "walk_before_release_mm", "grip_fraction",
                  "max_digit_n", "push_cube_travel_mm", "pregrasp_cube_minus_tip_hand_mm", "first_touch_s",
                  "wall_s")


def _contact_job(args):
    x, y, yaw, sensing, seed, contact, trace_dir, slew = args
    t0 = time.time()
    trace = []
    try:
        rec = run_one(_CTX, x, y, yaw, sensing, seed, trace=trace, contact=contact, slew=slew)
        rec["mode"] = failure_mode(rec)
        motion, series = grasp_motion(trace)
        cls, info = classify(rec, motion, series)
        rec.update(motion)
        rec.update(info)
        rec["class"] = cls
        if trace_dir and rec["stage"] != "done":
            tag = f"x{x:+.3f}_y{y:+.3f}_yaw{yaw:+.0f}_{sensing}{seed}_{contact}"
            with open(os.path.join(trace_dir, tag + "_motion.jsonl"), "w") as f:
                for r in series:
                    f.write(json.dumps(r) + "\n")
    except Exception as e:
        import traceback
        rec = dict(x=x, y=y, yaw=yaw, sensing=sensing, seed=seed, contact=contact, stage="error",
                   reason=repr(e) + traceback.format_exc()[-300:], mode="script error")
    rec["wall_s"] = round(time.time() - t0, 1)
    return rec


def cmd_contacts(a):
    os.makedirs(a.out, exist_ok=True)
    tdir = os.path.join(a.out, "motion")
    os.makedirs(tdir, exist_ok=True)
    cells = [tuple(float(v) for v in c.split(",")) for c in a.cell]
    jobs = []
    for x, y, yaw in cells:
        for contact in a.contacts:
            slew = a.ak45_slew == "on"
            jobs.append((x, y, yaw, "ideal", 0, contact, tdir, slew))
            for k in range(a.ros_trials):
                jobs.append((x, y, yaw, a.trial_sensing, 1000 + k, contact, tdir, slew))
    print(f"{len(cells)} cells x {len(a.contacts)} contact models x (1 ideal + {a.ros_trials} {a.trial_sensing}): "
          f"{len(jobs)} runs",
          flush=True)
    path = os.path.join(a.out, "contacts.csv")
    with open(path, "w", newline="") as f, mp.get_context("fork").Pool(a.workers, _init_worker) as pool:
        w = csv.DictWriter(f, CONTACT_FIELDS, extrasaction="ignore")
        w.writeheader()
        for k, rec in enumerate(pool.imap_unordered(_contact_job, jobs), 1):
            w.writerow({kk: _cell_val(rec.get(kk)) for kk in CONTACT_FIELDS})
            f.flush()
            print(f"[{k}/{len(jobs)}] ({rec['x']:.3f}, {rec['y']:.3f}) yaw {rec['yaw']:+.0f} {rec['sensing']}"
                  f"{rec['seed']} {rec['contact']}: {rec['stage']} {rec.get('class', '')} "
                  f"{str(rec.get('reason', ''))[:60]} rise {rec.get('max_rise_cm')} piv {rec.get('max_pivot_deg')} "
                  f"tr {rec.get('max_trans_mm')}", flush=True)


# ----------------------------------------------------------------------------------------------- report
PX = 2600                    # px per m in the map
VIEW_DX = (-0.15, 0.03)
VIEW_DY = (-0.29, 0.29)


def _px(dx, dy):
    return int(round((dy - VIEW_DY[0]) * PX)), int(round((VIEW_DX[1] - dx) * PX))


def _colour(f):
    """success fraction -> BGR (red 0 .. yellow .. green 1)."""
    if f is None:
        return (235, 235, 235)
    f = float(f)
    if f >= 1.0:
        return (70, 185, 70)
    if f <= 0.0:
        return (60, 60, 215)
    return (40, int(120 + 110 * f), int(240 - 40 * f))


def _panel(title, cells, frac, counts, marks):
    W = int(round((VIEW_DY[1] - VIEW_DY[0]) * PX))
    H = int(round((VIEW_DX[1] - VIEW_DX[0]) * PX))
    img = np.full((H + 40, W + 70, 3), 255, np.uint8)
    pl = img[40:, 70:]
    for c in cells:
        k = (round(c["dx"], 3), round(c["dy"], 3))
        p0, p1 = _px(c["x1"], c["y0"]), _px(c["x0"], c["y1"])
        cv2.rectangle(pl, (p0[0] + 1, p0[1] + 1), (p1[0] - 1, p1[1] - 1), _colour(frac.get(k)), -1)
        if k in counts:
            s, n = counts[k]
            txt = f"{s}/{n}"
            ts = cv2.getTextSize(txt, cv2.FONT_HERSHEY_SIMPLEX, 0.36, 1)[0]
            cx, cy = (p0[0] + p1[0]) // 2, (p0[1] + p1[1]) // 2
            cv2.putText(pl, txt, (cx - ts[0] // 2, cy + ts[1] // 2), cv2.FONT_HERSHEY_SIMPLEX, 0.36,
                        (0, 0, 0), 1, cv2.LINE_AA)
    for (mx, my), label in marks.items():
        p = _px(mx, my)
        cv2.rectangle(pl, (p[0] - 25, p[1] - 25), (p[0] + 25, p[1] + 25), (0, 0, 0), 2)
    # axes: doc x / y labels (document frame, absolute)
    from jax_policy.constants import CUBE_REF_XY
    for dy in np.arange(-0.28, 0.29, 0.04):
        p = _px(VIEW_DX[0], dy)
        cv2.putText(img, f"{CUBE_REF_XY[1] + dy:.2f}", (70 + p[0] - 14, 34),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.38, (80, 80, 80), 1, cv2.LINE_AA)
    for dx in np.arange(-0.14, 0.021, 0.02):
        p = _px(dx, VIEW_DY[0])
        cv2.putText(img, f"{CUBE_REF_XY[0] + dx:.3f}", (4, 40 + p[1] + 4), cv2.FONT_HERSHEY_SIMPLEX, 0.36,
                    (80, 80, 80), 1, cv2.LINE_AA)
    cv2.putText(img, title, (8, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 2, cv2.LINE_AA)
    return img


def _stack(imgs, footer):
    w = max(i.shape[1] for i in imgs)
    out = [np.pad(i, ((0, 6), (0, w - i.shape[1]), (0, 0)), constant_values=255) for i in imgs]
    foot = np.full((26 * len(footer) + 10, w, 3), 255, np.uint8)
    for k, line in enumerate(footer):
        cv2.putText(foot, line, (8, 22 + 26 * k), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 1, cv2.LINE_AA)
    return np.vstack(out + [foot])


def _norm_reason(r):
    import re
    r = re.sub(r"\(rise -?[0-9.]+ cm\)", "(rise x cm)", r)
    return r


def cmd_report(a):
    from jax_policy.constants import CUBE_REF_XY
    rows = read_runs(os.path.join(a.out, "runs.csv"))
    for r in rows:
        r["sensing"] = r["sensing"] + ("+slew" if r["ak45_slew"] else "")
    cells = reach_cells()
    ck = lambda r: (round(r["dx"], 3), round(r["dy"], 3))
    order = ("ideal", "ros", "live", "ideal+slew", "ros+slew", "live+slew")
    sens = sorted({r["sensing"] for r in rows}, key=lambda s: order.index(s) if s in order else 9)
    yaws = sorted({r["yaw"] for r in rows})
    lines = ["# Grasp-chain success map (direct chain + MuJoCo, sim-truth cube, no ROS)", "",
             f"Generated {time.strftime('%Y-%m-%d %H:%M')} by `scripts/cell_map.py` from `runs.csv` "
             f"({len(rows)} runs). Chain = jax_policy.Chain at bitbyte08/main (pre-grasp lowered 1.0 cm, motor "
             "targets <= 1 rad/s), jax_sim World (noslip 10), cube at each reach-cell centre (164 cells, "
             "reach_mask_v65 as /sim/reset random_cube).", "",
             "Modes: **ideal** = as test_chain_mujoco (pads + cube every 60 Hz step, unquantized, targets applied at "
             "once; deterministic, 1 trial). **live** = as the live stack: STM pressure byte sampled 10 ms / sent "
             "100 ms (+3-20 ms), force from the byte (finger_node), truth cube 30 Hz with its stamp, command delay "
             "3-15 ms, robot_service tick intervals from the ROS cross-check (16 ms +- 1.8, 5 % late 25-65 ms, 3 % "
             "bunched 3-8 ms); seeded per trial. **ros** = live sensing without the tick / delay variation. **+slew** = "
             "the AK45 joints follow their command at <= 1 rad/s in physics time, as sim_node's Ak45Emulator does "
             "(test_chain_mujoco has no slew). The ROS cross-check matches +slew, not the plain runs.", "",
             "## Overall success", "", "| sensing | yaw | runs | done | rate |", "|---|---|---|---|---|"]
    for s in sens:
        for yv in yaws + ["all"]:
            rr = [r for r in rows if r["sensing"] == s and (yv == "all" or r["yaw"] == yv)]
            if not rr:
                continue
            d = sum(r["stage"] == "done" for r in rr)
            ys = "all" if yv == "all" else f"{yv:+.0f}"
            lines.append(f"| {s} | {ys} | {len(rr)} | {d} | {100 * d / len(rr):.1f}% |")
    rr = rows
    d = sum(r["stage"] == "done" for r in rr)
    lines.append(f"| **all** | all | {len(rr)} | {d} | **{100 * d / max(1, len(rr)):.1f}%** |")
    lines += ["", "## Failure modes (chain stage / message)", "", "| sensing | mode | runs | example message |",
              "|---|---|---|---|"]
    for s in sens:
        modes = {}
        for r in rows:
            if r["sensing"] == s and r["stage"] != "done":
                modes.setdefault(r["mode"], []).append(r)
        for m, rr in sorted(modes.items(), key=lambda kv: -len(kv[1])):
            lines.append(f"| {s} | {m} | {len(rr)} | {_norm_reason(rr[0]['reason'])[:140]} |")
    # per cell
    per = {}
    for r in rows:
        per.setdefault(ck(r), []).append(r)
    frac_all = {k: sum(r["stage"] == "done" for r in v) / len(v) for k, v in per.items()}
    worst = sorted(per.items(), key=lambda kv: (frac_all[kv[0]], kv[0]))
    nfull = sum(1 for k in per if frac_all[k] >= 1.0)
    nzero = sum(1 for k in per if frac_all[k] <= 0.0)
    lines += ["", f"## Cells", "", f"{len(per)} cells: {nfull} succeed in every run, {nzero} fail in every run, "
              f"{len(per) - nfull - nzero} mixed.", "",
              "Worst cells (all runs; doc x/y = cube centre in the document frame):", "",
              "| doc x | doc y | dx | dy | done | failing runs (yaw sensing: mode, max rise cm) |", "|---|---|---|---|---|---|"]
    for k, v in worst:
        if frac_all[k] >= 1.0:
            break
        s = sum(r["stage"] == "done" for r in v)
        fails = "; ".join(f"{r['yaw']:+.0f} {r['sensing']}: {r['mode']}, {r['max_rise_cm']:.1f}"
                          for r in sorted(v, key=lambda r: (r["yaw"], r["sensing"])) if r["stage"] != "done")
        lines.append(f"| {CUBE_REF_XY[0] + k[0]:.3f} | {CUBE_REF_XY[1] + k[1]:.3f} | {k[0]:+.2f} | {k[1]:+.2f} | "
                     f"{s}/{len(v)} | {fails} |")
    # cells.csv
    with open(os.path.join(a.out, "cells.csv"), "w", newline="") as f:
        w = csv.writer(f)
        hdr = ["doc_x", "doc_y", "dx", "dy", "runs", "done", "frac"]
        for s in sens:
            for yv in yaws:
                hdr.append(f"done_{s}_yaw{yv:+.0f}")
        w.writerow(hdr)
        for c in cells:
            k = (round(c["dx"], 3), round(c["dy"], 3))
            v = per.get(k, [])
            row = [round(CUBE_REF_XY[0] + c["dx"], 4), round(CUBE_REF_XY[1] + c["dy"], 4), c["dx"], c["dy"], len(v),
                   sum(r["stage"] == "done" for r in v), round(frac_all.get(k, float("nan")), 3)]
            for s in sens:
                for yv in yaws:
                    vv = [r for r in v if r["sensing"] == s and r["yaw"] == yv]
                    row.append(f"{sum(r['stage'] == 'done' for r in vv)}/{len(vv)}" if vv else "")
            w.writerow(row)
    # PNG: one panel per yaw (all sensing modes) + all
    marks = {(mx - CUBE_REF_XY[0], my - CUBE_REF_XY[1]): l for (mx, my), l in LIVE_CELLS.items()}
    panels = []
    for yv in yaws + ["all"]:
        sel = [r for r in rows if yv == "all" or r["yaw"] == yv]
        pc = {}
        for r in sel:
            pc.setdefault(ck(r), []).append(r["stage"] == "done")
        frac = {k: sum(v) / len(v) for k, v in pc.items()}
        counts = {k: (sum(v), len(v)) for k, v in pc.items()}
        dd = sum(sum(v) for v in pc.values())
        nn = sum(len(v) for v in pc.values())
        t = (f"cube yaw {yv:+.0f} deg" if yv != "all" else "all yaws") + \
            f"  ({'+'.join(sens)})  success {dd}/{nn} = {100 * dd / max(1, nn):.1f}%"
        panels.append(_panel(t, cells, frac, counts, marks))
    footer = ["Top view, document frame: rows = doc x (down = away from the stand), columns = doc y. Cell text = "
              "done/runs. Green all, yellow-orange some, red none.",
              "Black squares: live-demo cells (-0.295, 0.27) ref, (-0.375, 0.43), (-0.415, 0.17) weak."]
    cv2.imwrite(os.path.join(a.out, "cellmap.png"), _stack(panels, footer))
    for s in sens:
        panels = []
        for yv in yaws:
            sel = [r for r in rows if r["yaw"] == yv and r["sensing"] == s]
            pc = {}
            for r in sel:
                pc.setdefault(ck(r), []).append(r["stage"] == "done")
            frac = {k: sum(v) / len(v) for k, v in pc.items()}
            counts = {k: (sum(v), len(v)) for k, v in pc.items()}
            dd = sum(sum(v) for v in pc.values())
            nn = sum(len(v) for v in pc.values())
            panels.append(_panel(f"{s}: yaw {yv:+.0f} deg  success {dd}/{nn}", cells, frac, counts, marks))
        cv2.imwrite(os.path.join(a.out, f"cellmap_{s}.png"), _stack(panels, footer))
    lines += ["", "## Files", "", "- `cellmap.png`: success fraction per cell, one panel per yaw + all (all sensing "
              "modes pooled); `cellmap_<sensing>.png` per sensing mode.",
              "- `runs.csv`: one row per run (stage, message, max rise, grip / slip / first-touch times after the "
              "grasp start, pad maxima, palm contacts, cube travel during the push, cube - fingertip midpoint at the "
              "grasp start in the hand frame).", "- `cells.csv`: per cell and per yaw / sensing.", ""]
    with open(os.path.join(a.out, "REPORT.md"), "w") as f:
        f.write("\n".join(lines))
    print("\n".join(lines[:40]))


# ----------------------------------------------------------------------------------------------- trace
class _Renderer:
    def __init__(self, world, w=640, h=480):
        import mujoco
        self.mj, self.world = mujoco, world
        world.model.vis.map.force = 0.02          # contact force arrows: 2 cm per N (render only)
        world.model.vis.scale.forcewidth = 0.03
        world.model.vis.scale.contactwidth = 0.05
        world.model.vis.scale.contactheight = 0.01
        self.r = mujoco.Renderer(world.model, h, w)
        self.cam = mujoco.MjvCamera()
        self.opt = mujoco.MjvOption()

    def shot(self, lookat, azimuth, elevation, distance, contacts=True):
        self.cam.lookat[:] = lookat
        self.cam.azimuth, self.cam.elevation, self.cam.distance = azimuth, elevation, distance
        self.opt.flags[self.mj.mjtVisFlag.mjVIS_CONTACTPOINT] = contacts
        self.opt.flags[self.mj.mjtVisFlag.mjVIS_CONTACTFORCE] = contacts
        self.r.update_scene(self.world.data, self.cam, self.opt)
        return cv2.cvtColor(self.r.render(), cv2.COLOR_RGB2BGR)


def cmd_trace(a):
    ctx = _Ctx()
    os.makedirs(a.out, exist_ok=True)
    tag = a.tag or (f"x{a.x:+.3f}_y{a.y:+.3f}_yaw{a.yaw:+.0f}_{a.sensing}{'' if a.sensing == 'ideal' else a.seed}"
                    f"{'' if a.ak45_slew == 'on' else '_noslew'}"
                    f"{'' if a.contact in (None, DEFAULT_CONTACT) else '_' + a.contact}")
    trace, frames = [], []
    import jax_sim.world as jw
    holder = {}
    orig_build = jw.World.build

    def build(*args, **kw):                 # keep the world to render it
        w = orig_build(*args, **kw)
        holder["w"] = w
        if a.render:
            holder["r"] = _Renderer(w)
        return w

    jw.World.build = staticmethod(build)

    def snap(name, t):
        if not a.render or "r" not in holder:
            return
        w = holder["w"]
        cube = w.cube_pose()[0]
        imgs = []
        for az, el in ((a.azimuth, -20.0), (a.azimuth + 90.0, -15.0), (a.azimuth, -70.0)):
            im = holder["r"].shot(cube, az, el, 0.32)
            cv2.putText(im, f"{name} t={t:.2f}s az {az:.0f} el {el:.0f}", (8, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.6,
                        (255, 255, 255), 2, cv2.LINE_AA)
            imgs.append(im)
        frames.append((name, np.hstack(imgs)))

    hpose = sim_holder_pose() if a.holder == "sim" else None
    rec = run_one(ctx, a.x, a.y, a.yaw, a.sensing, a.seed, trace=trace, snap=snap, contact=a.contact, holder=hpose,
                  slew=a.ak45_slew == "on")
    rec["holder"] = a.holder
    rec["mode"] = failure_mode(rec)
    motion, series = grasp_motion(trace)
    cls, info = classify(rec, motion, series)
    rec.update(motion)
    rec.update(info)
    rec["class"] = cls
    with open(os.path.join(a.out, f"{tag}_motion.jsonl"), "w") as f:
        for r in series:
            f.write(json.dumps(r) + "\n")
    jw.World.build = orig_build
    with open(os.path.join(a.out, f"{tag}.json"), "w") as f:
        json.dump(rec, f, indent=1)
    with open(os.path.join(a.out, f"{tag}_trace.jsonl"), "w") as f:
        for r in trace:
            f.write(json.dumps(r) + "\n")
    if frames:
        cv2.imwrite(os.path.join(a.out, f"{tag}_frames.png"), np.vstack([f for _, f in frames]))
        with open(os.path.join(a.out, f"{tag}_frames.json"), "w") as f:
            json.dump([n for n, _ in frames], f)
    print(json.dumps(rec))


# ----------------------------------------------------------------------------------------------- compare
def _load_ros_series(path):
    """scripts/cell_map_ros.py series -> {kind: [(chain t, data)]}, joint dicts converted to Isaac-order deg."""
    from jax_policy.constants import JOINTS
    out = {"cube": [], "q": [], "cmd": [], "pads": []}
    cmd = {}
    for line in open(path):
        r = json.loads(line)
        k, d = r["kind"], r["data"]
        if k == "q":
            out["q"].append((r["t"], [math.degrees(d[j]) for j in JOINTS]))
        elif k == "cmd":                   # three device messages per tick: merge into the latest full command
            cmd.update(d)
            if all(j in cmd for j in JOINTS):
                out["cmd"].append((r["t"], [math.degrees(cmd[j]) for j in JOINTS]))
        else:
            out[k].append((r["t"], d))
    return out


def _at(series, t):
    """Latest sample at or before chain time t (None if none)."""
    best = None
    for tt, d in series:
        if tt <= t + 1e-6:
            best = (tt, d)
        else:
            break
    return best


def cmd_compare(a):
    """Direct trace (cmd_trace *_trace.jsonl) vs a ROS series (cell_map_ros.py series/*.jsonl) at chain times."""
    tr = [json.loads(l) for l in open(a.direct)]
    ros = [(name, _load_ros_series(p_)) for name, p_ in zip(a.label, a.ros)]
    tg = a.t_grasp or grasp_start_s()
    times = a.times or [4.0, 8.0, 8.65, 9.0, tg, tg + 0.3, tg + 0.6, tg + 1.0, tg + 1.5, tg + 2.0, tg + 2.6]
    names = ("sh_pitch", "sh_roll", "sh_yaw", "elbow", "fore_roll", "wr_pitch", "wr_yaw", "f1_1", "f2_1", "rotB",
             "f1_2", "f2_2", "th_1", "th_2")
    for t in times:
        d = min(tr, key=lambda r: abs(r["t"] - t))
        print(f"--- chain t {t:.2f}  direct: stage {d['stage']} cube {np.round(1000 * np.asarray(d['cube']), 1)} mm "
              f"yaw {d['cube_yaw_deg']:+.1f} tilt {d['cube_tilt_deg']:.1f} digits {d['digits']}")
        for name, s in ros:
            c = _at(s["cube"], t)
            q = _at(s["q"], t)
            cm = _at(s["cmd"], t)
            pd = _at(s["pads"], t)
            line = f"    {name:>8}:"
            if c:
                cq = c[1][3:]
                line += (f" cube {np.round(1000 * np.asarray(c[1][:3]), 1)} mm yaw {_cube_yaw_deg(cq):+.1f} "
                         f"tilt {_cube_tilt_deg(cq):.1f}")
            if pd:
                p6 = np.asarray(pd[1])
                line += f" digits {np.round(p6[:3] + p6[3:], 2).tolist()}"
            print(line)
            if q:
                dq = np.asarray(q[1]) - np.asarray(d["q_deg"])
                i = int(np.argmax(np.abs(dq)))
                print(f"              q - direct q: max {dq[i]:+.2f} deg ({names[i]}), "
                      + " ".join(f"{n} {v:+.1f}" for n, v in zip(names, dq) if abs(v) > 0.5))
            if cm:
                dc = np.asarray(cm[1]) - np.asarray(d["q_cmd_deg"])
                i = int(np.argmax(np.abs(dc)))
                print(f"              cmd - direct cmd: max {dc[i]:+.2f} deg ({names[i]}), "
                      + " ".join(f"{n} {v:+.1f}" for n, v in zip(names, dc) if abs(v) > 0.5))


# ----------------------------------------------------------------------------------------------- replay
def cmd_replay(a):
    """Open-loop replay of a recorded ROS command stream (cell_map_ros.py series) into the MuJoCo world: each
    /ak45|finger|servo/command applies at its recorded wall time (+ --delay-ms). --ak45-slew adds sim_node's AK45
    emulator rate limit (1 rad/s on Isaac 0-3, physics time). Prints the cube at the grasp start and its max rise."""
    from jax_common.joints import JointTable
    from jax_policy.constants import JOINTS
    from jax_sim.world import TIMESTEP, World
    table = JointTable.load(JOINTS_YAML)
    cmds, acc, t_grasp_wall = [], {}, None
    fb_pairs = []
    for line in open(a.ros):
        r = json.loads(line)
        if r["kind"] == "cmd":
            acc.update(r["data"])
            cmds.append((r["wall"], dict(acc)))
        fb_pairs.append((r["t"], r["wall"]))
    # wall time of the grasp start (chain time of the recording's chain: --t-grasp, default this chain's)
    tg = a.t_grasp or grasp_start_s()
    for t, w in fb_pairs:
        if t >= tg:
            t_grasp_wall = w
            break
    world = World.build(ROBOT_DIR, table)
    world.place_cube(a.x, a.y, math.radians(a.yaw))
    world.settle(1.0)
    world.data.time = 0.0
    ak = [JOINTS[i] for i in range(4)]
    slew = {j: 0.0 for j in ak}
    z0 = world.cube_pose()[0][2]
    k, cur = 0, {}
    max_rise, at_grasp = 0.0, None
    t_end = cmds[-1][0] + 1.0
    delay = a.delay_ms / 1000.0
    while world.data.time < t_end:
        t = world.data.time
        while k < len(cmds) and cmds[k][0] + delay <= t + 1e-9:
            cur = cmds[k][1]
            k += 1
        if cur:
            tg = {j: float(v) for j, v in cur.items() if j in JOINTS}
            if a.ak45_slew:
                for j in ak:
                    if j in tg:
                        e = tg[j] - slew[j]
                        slew[j] += max(-TIMESTEP, min(TIMESTEP, e))      # 1 rad/s
                        tg[j] = slew[j]
            world.set_targets(tg)
        world.step()
        c, q = world.cube_pose()
        max_rise = max(max_rise, float(c[2] - z0))
        if at_grasp is None and t_grasp_wall is not None and world.data.time >= t_grasp_wall:
            at_grasp = (np.round(1000 * c, 1).tolist(), round(_cube_yaw_deg(q), 1))
    c, q = world.cube_pose()
    print(json.dumps(dict(ros=os.path.basename(a.ros), delay_ms=a.delay_ms, ak45_slew=a.ak45_slew,
                          cube_at_grasp_mm=at_grasp[0] if at_grasp else None,
                          cube_yaw_at_grasp=at_grasp[1] if at_grasp else None,
                          max_rise_cm=round(100 * max_rise, 2), end_rise_cm=round(100 * float(c[2] - z0), 2))))


# ----------------------------------------------------------------------------------------------- figure
def cmd_figure(a):
    """Side-by-side key frames of several traces (cmd_trace --render): one column per trace, rows = moments."""
    cols = []
    for tag, label in zip(a.tags, a.labels):
        img = cv2.imread(os.path.join(a.dir, f"{tag}_frames.png"))
        names = json.load(open(os.path.join(a.dir, f"{tag}_frames.json")))
        h = img.shape[0] // len(names)
        rows = []
        for want in a.moments:
            k = next((i for i, n in enumerate(names) if n == want), None)
            if want == "end":
                k = len(names) - 1
            if k is None:
                rows.append(np.full((h // 2, 640, 3), 255, np.uint8))
                continue
            row = img[k * h:(k + 1) * h]
            view = row[:, 640 * a.view:640 * (a.view + 1)]
            rows.append(cv2.resize(view, (640, h)))
        col = np.vstack(rows)
        head = np.full((40, col.shape[1], 3), 255, np.uint8)
        cv2.putText(head, label, (8, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 0), 2, cv2.LINE_AA)
        cols.append(np.vstack([head, col]))
    hmax = max(c.shape[0] for c in cols)
    cols = [np.pad(c, ((0, hmax - c.shape[0]), (0, 6), (0, 0)), constant_values=255) for c in cols]
    out = np.hstack(cols)
    cv2.imwrite(a.out, cv2.resize(out, None, fx=a.scale, fy=a.scale, interpolation=cv2.INTER_AREA))


def grasp_start_s():
    """Chain time of the grasp start: handover + push move + push hold (reads jax_policy.chain now, so --patch
    applies)."""
    import jax_policy.chain as ch
    from jax_policy.constants import DT
    return (ch.N_HANDOVER + ch.PUSH_MOVE + ch.PUSH_HOLD) * DT


# ----------------------------------------------------------------------------------------------- experiments
PATCHABLE = {"PUSH_MOVE": ("jax_policy.chain", int), "PUSH_HOLD": ("jax_policy.chain", int),
             "PREGRASP_LOWER_M": ("jax_policy.raise_path", float)}


def apply_patches(items):
    """EXPERIMENT ONLY (this process and its forked workers; src unchanged): override chain constants, e.g.
    PUSH_MOVE=60. Returns {name: value}."""
    import importlib
    out = {}
    for it in items or []:
        name, val = it.split("=", 1)
        mod, typ = PATCHABLE[name]
        setattr(importlib.import_module(mod), name, typ(val))
        out[name] = typ(val)
    if out:
        print(f"EXPERIMENT patches (not the shipped chain): {out}", flush=True)
    return out


# ----------------------------------------------------------------------------------------------- main
def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    m = sub.add_parser("map")
    m.add_argument("--out", required=True)
    m.add_argument("--patch", action="append", help="EXPERIMENT: NAME=VALUE (PUSH_MOVE, PUSH_HOLD, PREGRASP_LOWER_M)")
    m.add_argument("--workers", type=int, default=6)
    m.add_argument("--yaws", type=float, nargs="+", default=list(YAWS))
    m.add_argument("--sensing", nargs="+", default=["ideal", "live"], choices=["ideal", "ros", "live"])
    m.add_argument("--trials", type=int, default=2, help="trials (seeds) per cell and yaw for ros / live sensing")
    m.add_argument("--ak45-slew", default="on", choices=["on", "off"],
                   help="AK45 joints follow at <= 1 rad/s like sim_node's emulator (on) or jump (off, test_chain_mujoco)")
    m.add_argument("--limit", type=int, default=0, help="only this many cells (spread out; smoke run)")
    m.add_argument("--contact", default=None, choices=list(CONTACTS),
                   help="finger-cube contact model (one per output dir: rows are keyed without it)")
    c = sub.add_parser("contacts", help="finger-cube contact model comparison on given cells")
    c.add_argument("--out", required=True)
    c.add_argument("--patch", action="append", help="EXPERIMENT: NAME=VALUE (PUSH_MOVE, PUSH_HOLD, PREGRASP_LOWER_M)")
    c.add_argument("--cell", action="append", required=True, help="x,y,yaw (document frame m, deg); repeat")
    c.add_argument("--contacts", nargs="+", default=list(CONTACTS), choices=list(CONTACTS))
    c.add_argument("--ros-trials", type=int, default=3, help="trials (seeds) per cell and contact model")
    c.add_argument("--trial-sensing", default="live", choices=["ros", "live"])
    c.add_argument("--ak45-slew", default="on", choices=["on", "off"])
    c.add_argument("--workers", type=int, default=6)
    cp = sub.add_parser("compare", help="direct trace vs ROS series (cell_map_ros.py) at chain times")
    cp.add_argument("--direct", required=True, help="*_trace.jsonl from the trace command")
    cp.add_argument("--ros", nargs="+", required=True, help="series/*.jsonl from cell_map_ros.py")
    cp.add_argument("--label", nargs="+", required=True)
    cp.add_argument("--times", type=float, nargs="*")
    cp.add_argument("--t-grasp", type=float, help="grasp start (chain s) of the recorded chain; default this chain's")
    rp = sub.add_parser("replay", help="open-loop replay of a recorded ROS command stream into MuJoCo")
    rp.add_argument("--ros", required=True)
    rp.add_argument("--x", type=float, required=True)
    rp.add_argument("--y", type=float, required=True)
    rp.add_argument("--yaw", type=float, required=True)
    rp.add_argument("--delay-ms", type=float, default=0.0)
    rp.add_argument("--ak45-slew", action="store_true")
    rp.add_argument("--t-grasp", type=float, help="grasp start (chain s) of the recorded chain (9.4 before the "
                    "60-step push); default this chain's")
    fg = sub.add_parser("figure", help="key frames of rendered traces side by side")
    fg.add_argument("--dir", required=True)
    fg.add_argument("--tags", nargs="+", required=True)
    fg.add_argument("--labels", nargs="+", required=True)
    fg.add_argument("--moments", nargs="+", default=["grasp_start", "grip", "grasp+1.5s", "end"])
    fg.add_argument("--view", type=int, default=2, help="0 side (az), 1 side (az+90), 2 top-down")
    fg.add_argument("--scale", type=float, default=0.6)
    fg.add_argument("--out", required=True)
    r = sub.add_parser("report")
    r.add_argument("--out", required=True)
    t = sub.add_parser("trace")
    t.add_argument("--out", required=True)
    t.add_argument("--patch", action="append", help="EXPERIMENT: NAME=VALUE (PUSH_MOVE, PUSH_HOLD, PREGRASP_LOWER_M)")
    t.add_argument("--x", type=float, required=True, help="cube centre, document frame (m)")
    t.add_argument("--y", type=float, required=True)
    t.add_argument("--yaw", type=float, default=0.0)
    t.add_argument("--sensing", default="ideal", choices=["ideal", "ros", "live"])
    t.add_argument("--seed", type=int, default=0)
    t.add_argument("--render", action="store_true")
    t.add_argument("--azimuth", type=float, default=0.0)
    t.add_argument("--tag", default="")
    t.add_argument("--contact", default=None, choices=list(CONTACTS), help="default: jax_sim's (b 0.005)")
    t.add_argument("--ak45-slew", default="on", choices=["on", "off"])
    t.add_argument("--holder", default="urdf", choices=["urdf", "sim"],
                   help="camera holder body: robot_v3 URDF pose (as test_chain_mujoco) or as sim_node places it")
    a = p.parse_args(argv)
    if getattr(a, "patch", None):
        apply_patches(a.patch)
    {"map": cmd_map, "report": cmd_report, "trace": cmd_trace, "contacts": cmd_contacts,
     "compare": cmd_compare, "replay": cmd_replay,
     "figure": cmd_figure}[a.cmd](a)


if __name__ == "__main__":
    main()
