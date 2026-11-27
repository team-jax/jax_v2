"""Plan 4 Task 6: the whole grasp chain with the real ONNX policy against the MuJoCo world (jax_sim.world,
no ROS). Cube position = sim truth (instead of the camera), pads = World.pad_forces() -> RA12P ADC.
The record follows MUJOCO_SIM2SIM.md 3.6 (stage times, first touch, rise, cube travel, failure reason)."""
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
from jax_sim.world import World

JOINTS_YAML = os.path.join(REPO, "src", "jax_common", "config", "joints.yaml")
ROBOT_DIR = os.path.join(REPO, "models", "robot_v3")


def run_chain_in_world(dx, dy, yaw_deg, max_t=25.0):
    world = World.build(ROBOT_DIR, JointTable.load(JOINTS_YAML))
    x, y = CUBE_REF_XY[0] + dx, CUBE_REF_XY[1] + dy
    world.place_cube(x, y, math.radians(yaw_deg))
    world.settle(1.0)
    world.data.time = 0.0
    cube0, _ = world.cube_pose()
    chain = Chain(Tables.load(DEPLOY), Kinematics(URDF), OnnxPolicy(os.path.join(DEPLOY, "grasp_lift_25550.onnx")),
                  cube_pos=cube0, cube_yaw_deg=yaw_deg)
    rec = {"cube": [dx, dy, yaw_deg], "stages": {}, "first_touch_s": [None, None, None], "max_rise_m": 0.0}
    stage, z0, xy_grasp = None, None, None
    for n in range(int(max_t / DT)):
        pads = np.array(world.pad_forces())
        cube, _ = world.cube_pose()
        out = chain.step(StepInput(n * DT, cube.copy(), np.array([force_to_adc10(f) / 1023 for f in pads]), pads))
        if out.stage != stage:
            stage = out.stage
            rec["stages"][stage] = round(out.t, 3)
            if stage == "grasp":
                z0, xy_grasp = cube[2], cube[:2].copy()
                rec["cube_travel_before_grasp_mm"] = round(1000 * float(np.linalg.norm(cube[:2] - cube0[:2])), 1)
        if z0 is not None:
            rec["max_rise_m"] = max(rec["max_rise_m"], float(cube[2] - z0))
            digits = pads[:3] + pads[3:]
            for i in range(3):
                if rec["first_touch_s"][i] is None and digits[i] >= 0.3:
                    rec["first_touch_s"][i] = round(out.t, 3)
        if out.stage in ("done", "failed"):
            break
        world.set_targets({j: float(v) for j, v in zip(JOINTS, out.q_cmd)})
        while world.data.time < (n + 1) * DT - 1e-9:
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
