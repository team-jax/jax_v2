"""Plan 4 Task 6: the whole grasp chain with the real ONNX policy against the MuJoCo world (jax_sim.world,
no ROS). Cube position = sim truth (instead of the camera), pads = World.pad_forces() -> RA12P ADC.
The record follows MUJOCO_SIM2SIM.md 3.6 (stage times, first touch, rise, cube travel, failure reason).

The AK45 joints (Isaac 0-3) follow their targets at <= 1 rad/s in physics time, as sim_node's Ak45Emulator and the
real drive do. Without that follow the direct test is optimistic: it misses how the speed limit bends the push at
edge cells (scripts/cell_map.py, 2026-11-27: 99.3 % vs 97.1 % of the reach map; only the version with the follow
reproduces the ROS stack)."""
import json
import math
import os

import numpy as np
import pytest
from conftest import DEPLOY, REPO, URDF

from jax_common.joints import JointTable
from jax_common.pressure import force_to_adc10
from jax_policy.chain import Chain, StepInput
from jax_policy.constants import CUBE_REF_XY, DT, JOINTS
from jax_policy.kinematics import Kinematics
from jax_policy.policy import OnnxPolicy
from jax_policy.tables import Tables
from jax_sim.world import TIMESTEP, World

JOINTS_YAML = os.path.join(REPO, "src", "jax_common", "config", "joints.yaml")
ROBOT_DIR = os.path.join(REPO, "models", "robot_v3")
AK45_JOINTS = JOINTS[:4]               # Isaac 0-3
AK45_SPEED_RAD_S = 1.0                 # jax_sim.ak45_emu.Ak45Emulator max_speed_rad_s


def _yaw_deg(q):
    w, x, y, z = q
    return math.degrees(math.atan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z)))


def run_chain_in_world(dx, dy, yaw_deg, max_t=25.0):
    world = World.build(ROBOT_DIR, JointTable.load(JOINTS_YAML))
    x, y = CUBE_REF_XY[0] + dx, CUBE_REF_XY[1] + dy
    world.place_cube(x, y, math.radians(yaw_deg))
    world.settle(1.0)
    world.data.time = 0.0
    cube0, quat0 = world.cube_pose()
    chain = Chain(Tables.load(DEPLOY), Kinematics(URDF), OnnxPolicy(os.path.join(DEPLOY, "grasp_lift_25550.onnx")),
                  cube_pos=cube0, cube_yaw_deg=yaw_deg)
    rec = {"cube": [dx, dy, yaw_deg], "stages": {}, "first_touch_s": [None, None, None], "max_rise_m": 0.0}
    stage, z0 = None, None
    q_now = world.q()
    slew = {j: q_now[j] for j in AK45_JOINTS}
    lim = AK45_SPEED_RAD_S * TIMESTEP
    for n in range(int(max_t / DT)):
        pads = np.array(world.pad_forces())
        cube, quat = world.cube_pose()
        out = chain.step(StepInput(n * DT, cube.copy(), np.array([force_to_adc10(f) / 1023 for f in pads]), pads))
        if out.stage != stage:
            stage = out.stage
            rec["stages"][stage] = round(out.t, 3)
            if stage == "grasp":
                z0 = cube[2]
                rec["cube_travel_before_grasp_mm"] = round(1000 * float(np.linalg.norm(cube[:2] - cube0[:2])), 1)
                rec["cube_turn_before_grasp_deg"] = round((_yaw_deg(quat) - _yaw_deg(quat0) + 45) % 90 - 45, 1)
        if z0 is not None:
            rec["max_rise_m"] = max(rec["max_rise_m"], float(cube[2] - z0))
            digits = pads[:3] + pads[3:]
            for i in range(3):
                if rec["first_touch_s"][i] is None and digits[i] >= 0.3:
                    rec["first_touch_s"][i] = round(out.t, 3)
        if out.stage in ("done", "failed"):
            break
        target = {j: float(v) for j, v in zip(JOINTS, out.q_cmd)}
        world.set_targets({j: v for j, v in target.items() if j not in slew})
        while world.data.time < (n + 1) * DT - 1e-9:
            for j in AK45_JOINTS:                     # the AK45 follows its target at <= 1 rad/s
                slew[j] += max(-lim, min(lim, target[j] - slew[j]))
            world.set_targets(slew)
            world.step()
    rec.update(stage=out.stage, reason=out.reason, t=round(out.t, 3), max_rise_m=round(rec["max_rise_m"], 4))
    if out.handover:
        rec["handover"] = {k: out.handover[k] for k in ("cube_rise_m", "pad_N", "t_after_handover_s")}
    print(json.dumps(rec))
    return out, rec


@pytest.mark.parametrize("dx,dy,yaw_deg", [(0.0, 0.0, 0.0), (-0.06, 0.0, 0.0), (0.0, 0.0, 30.0), (0.0, -0.10, 0.0)])
def test_chain_grasps_in_mujoco(dx, dy, yaw_deg):
    out, rec = run_chain_in_world(dx, dy, yaw_deg)
    assert out.stage == "done", rec
    assert out.handover["cube_rise_m"] >= 0.04, rec


def test_push_leaves_the_cube_at_the_live_weak_cell():
    """Live weak cell doc (-0.415, 0.17) yaw 15 (live demo 2026-11-27: vision 0/4, sim_truth 1/2; ROS cross-check
    1/9). With the README 7.3 push (30 steps, 0.5 s) the elbow needs 1.43 rad/s, the 1 rad/s motor limit bends the
    hand path and the fingers shove the cube 29 mm (and turn it 15 deg) before the policy starts. The policy then
    pinches an edge and the cube walks out (ROS: "no lift"). The 60-step push (1.0 s, user decision 2026-11-27)
    stays under the limit: the cube moves 8 mm (it still turns ~12 deg; the turn does not separate the two)."""
    out, rec = run_chain_in_world(-0.13, -0.09, 15.0)
    assert rec["cube_travel_before_grasp_mm"] <= 12.0, rec
    assert out.stage == "done", rec
    assert out.handover["cube_rise_m"] >= 0.04, rec
