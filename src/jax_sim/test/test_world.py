"""MuJoCo world (headless). Values: model README 4/5/7.8/10, MUJOCO_SIM2SIM.md section 0."""
import json
import math
import os

import mujoco
import numpy as np
import pytest
from ament_index_python.packages import get_package_share_directory

from jax_sim.world import World

ROBOT_DIR = os.path.join(get_package_share_directory("jax_description"), "robot_v3")
EXAMPLE = os.path.join(os.path.dirname(__file__), "..", "..", "..", "models", "deploy",
                       "handover_state_25550_example.json")
ARM = ["shoulder_pitch_to_shoulder_roll", "shoulder_roll_to_shoulder_yaw", "shoulder_yaw_to_upper_arm",
       "upper_arm_to_under_arm", "under_arm_to_wrist_pitch", "wrist_pitch_to_wrist_yaw",
       "wrist_yaw_to_hand_base", "hand_base_to_rotation_base"]
FINGERS = ["hand_base_to_finger_1_1", "hand_base_to_finger_2_1", "rotation_base_to_finger_3_1",
           "finger_1_1_to_finger_1_2", "finger_1_2_to_finger_2_2", "finger_3_1_to_finger_3_2"]
ISAAC_Z_TO_DOC = 0.0525        # model README 4: doc z = Isaac record z + 0.0525


@pytest.fixture
def world(table):
    return World.build(ROBOT_DIR, table)


def deg(names, values):
    return {n: math.radians(v) for n, v in zip(names, values)}


def run(w, seconds):
    for _ in range(int(round(seconds / w.model.opt.timestep))):
        w.step()


def test_joints_and_shoulder_height(world, table):
    assert set(world.joint_names) == {j.joint for j in table.joints}
    m, d = world.model, world.data
    mujoco.mj_kinematics(m, d)
    jid = m.joint("shoulder_pitch_to_shoulder_roll").id
    assert abs(d.xanchor[jid][2] - 1.2075) < 0.001


def test_handover_fk_matches_readme(world):
    world.set_q({**deg(ARM, [-0.22, 0, 7.20, 89.71, 0.11, -2.65, 0.14, -169.41]),
                 **deg(FINGERS, [10.47, 11.09, -30.27, 0, 0, 25.51])})
    pos = world.data.body("MG996R").xpos
    assert np.allclose(pos, [-0.2636, 0.2956, 0.9448], atol=0.002), pos


def test_cube_rests_on_table(world):
    world.place_cube(-0.285, 0.26, 0.0)
    run(world, 1.0)
    p, _ = world.cube_pose()
    assert abs(p[2] - 0.760) < 0.001
    assert np.linalg.norm(p[:2] - [-0.285, 0.26]) < 0.001


def test_powered_joint_holds_target(world):
    t = {n: 0.0 for n in world.joint_names}
    t["upper_arm_to_under_arm"] = math.radians(30)
    world.set_targets(t)
    run(world, 2.0)
    assert abs(math.degrees(world.q()["upper_arm_to_under_arm"]) - 30) < 0.5


def test_limp_joint_falls(world):
    t = {n: 0.0 for n in world.joint_names}
    t["shoulder_pitch_to_shoulder_roll"] = math.radians(-30)
    world.set_targets(t)
    run(world, 2.0)
    q0 = math.degrees(world.q()["shoulder_pitch_to_shoulder_roll"])
    assert abs(q0 + 30) < 0.5
    t["shoulder_pitch_to_shoulder_roll"] = None
    world.set_targets(t)
    run(world, 1.0)
    assert abs(math.degrees(world.q()["shoulder_pitch_to_shoulder_roll"])) < abs(q0) - 10


def test_finger_torque_limit(world):
    t = {n: 0.0 for n in world.joint_names}
    for n in FINGERS:
        t[n] = math.radians(90)
    world.set_targets(t)
    worst = 0.0
    for _ in range(1000):
        world.step()
        worst = max(worst, max(abs(world.tau()[n]) for n in FINGERS))
    assert worst <= 0.177 + 1e-6


def test_pad_forces_zero_without_contact(world):
    world.place_cube(-0.285, 0.26, 0.0)
    run(world, 0.2)
    assert world.pad_forces() == [0.0] * 6


def test_pad_forces_when_squeezing_cube(world):
    ex = json.load(open(EXAMPLE))["envs"][0]
    arm = deg(ARM, ex["arm_q_deg"])
    fingers = deg(FINGERS, ex["finger_q_deg"])
    world.set_q({**arm, **fingers})
    cube = np.array(ex["cube_pos_m"]) + [0, 0, ISAAC_Z_TO_DOC]
    world.place_cube_pose(cube, np.array(ex["cube_quat_wxyz"]))
    cid = world.model.body("cube").id         # test only: hold the cube up against gravity
    world.data.xfrc_applied[cid, 2] = world.model.body_subtreemass[cid] * 9.81   # (runtime body_gravcomp
                                                                                # is ignored unless compiled in)
    squeeze = dict(fingers, **deg(FINGERS[3:], [30, 30, 45]))      # bend distal joints further
    world.set_targets({**arm, **squeeze})
    run(world, 1.0)
    f = world.pad_forces()
    assert sum(1 for x in f if x > 0.05) >= 2, f
    assert all(x < 5.0 for x in f), f


AK45_JOINTS = ARM[:4]


def limp_ak45(w):
    t = {n: 0.0 for n in w.joint_names}
    for n in AK45_JOINTS:
        t[n] = None
    w.set_targets(t)


def test_limp_arm_is_still_after_settle(world):
    limp_ak45(world)
    world.settle()
    q0 = world.q()
    run(world, 6.0)
    q1 = world.q()
    for n in AK45_JOINTS:
        assert abs(math.degrees(q1[n] - q0[n])) < 0.5, (n, math.degrees(q1[n] - q0[n]))


def test_limp_elbow_comes_to_rest(world):
    t = {n: 0.0 for n in world.joint_names}
    t["upper_arm_to_under_arm"] = math.radians(20)
    world.set_targets(t)
    run(world, 2.0)
    t["upper_arm_to_under_arm"] = None
    world.set_targets(t)
    run(world, 2.0)
    a = world.q()["upper_arm_to_under_arm"]
    run(world, 0.5)
    assert abs(math.degrees(world.q()["upper_arm_to_under_arm"] - a)) < 1.0


@pytest.mark.parametrize("joint,deg", [("under_arm_to_wrist_pitch", 30.0), ("wrist_pitch_to_wrist_yaw", 30.0),
                                       ("wrist_yaw_to_hand_base", 30.0), ("hand_base_to_rotation_base", -30.0),
                                       ("upper_arm_to_under_arm", 20.0), ("hand_base_to_finger_1_1", 20.0),
                                       ("rotation_base_to_finger_3_1", -20.0)])
def test_powered_joint_settles_without_oscillation(world, joint, deg):
    """Light distal links must not limit-cycle at the torque limit (AK45s limp, like after power-on)."""
    t = {n: 0.0 for n in world.joint_names}
    for n in AK45_JOINTS:
        t[n] = None
    world.set_targets(t)
    world.settle()
    t[joint] = math.radians(deg)
    world.set_targets(t)
    run(world, 1.5)
    worst = 0.0
    for _ in range(250):                       # last 0.5 s
        world.step()
        worst = max(worst, abs(math.degrees(world.q()[joint]) - deg))
    assert worst < 1.0, (joint, worst)


def test_noslip_enabled(world):
    """Plan 4 Task 6: without the noslip pass MuJoCo's soft contacts let a pinched cube creep down the pads
    (~1 cm/s at mu 2.0, 1-2 N squeeze) and the policy drops it; PhysX (training) and real pads do not creep."""
    assert world.model.opt.noslip_iterations == 10


def test_finger_cube_contacts_resist_twisting(world):
    """Finger pad x cube pairs are condim 4 with torsion 0.005 m (rubber-wrapped cube on 12 mm pads = contact patch,
    user decision 2026-11-27); every other pair stays condim 3 (sliding only)."""
    m = world.model
    pads = ("Finger_1_1", "Finger_2_1", "Finger_3_1", "Finger_1_2", "Finger_2_2", "Finger_3_2")
    finger_cube = 0
    for i in range(m.npair):
        name = m.pair(i).name
        if name.endswith("__cube") and name.split("_col")[0] in pads:
            finger_cube += 1
            assert m.pair_dim[i] == 4, name
            assert np.allclose(m.pair_friction[i, :3], [2.0, 2.0, 0.005]), (name, m.pair_friction[i])
        else:
            assert m.pair_dim[i] == 3, name
    assert finger_cube >= 6


def head_parts():
    from jax_sim import head
    from jax_sim.camera import model_frames
    share = get_package_share_directory("jax_description")
    return head.parts(share, model_frames(os.path.join(share, "urdf", "jax.urdf.xacro"), {}, frames=head.LINKS))


def test_head_is_drawn_at_the_model_pose_and_touches_nothing(table):
    """robot_v4's neck and head (head=): drawn where jax.urdf.xacro has them; no contact, no mass, so the physics is the
    same with and without it."""
    parts = head_parts()
    assert [p.link for p in parts] == ["Neck_base_1_1", "Neck_base_2_1", "NECK", "Head_1"]
    with_head, without = World.build(ROBOT_DIR, table, head=parts), World.build(ROBOT_DIR, table)
    a, b = with_head.model, without.model
    assert (a.npair, a.nbody, a.nq, a.nv) == (b.npair, b.nbody, b.nq, b.nv) and a.ngeom == b.ngeom + len(parts)
    assert np.allclose(a.body_mass, b.body_mass) and np.allclose(a.body_inertia, b.body_inertia)
    mujoco.mj_kinematics(a, with_head.data)
    base = with_head.data.body("base_link")
    R, t = base.xmat.reshape(3, 3), base.xpos
    for p in parts:
        g = a.geom(f"head_{p.link}")
        assert a.geom_contype[g.id] == 0 and a.geom_conaffinity[g.id] == 0
        mesh = a.geom_dataid[g.id]
        v = a.mesh_vert[a.mesh_vertadr[mesh]:a.mesh_vertadr[mesh] + a.mesh_vertnum[mesh]]
        drawn = v @ with_head.data.geom_xmat[g.id].reshape(3, 3).T + with_head.data.geom_xpos[g.id]
        want = (p.verts @ p.T[:3, :3].T + p.T[:3, 3]) @ R.T + t
        assert np.allclose(drawn.min(axis=0), want.min(axis=0), atol=1e-4), p.link
        assert np.allclose(drawn.max(axis=0), want.max(axis=0), atol=1e-4), p.link


def test_head_mesh_of_a_renamed_link_is_named():
    """A wrong or missing mesh / link name must say which one (team note: suspect the link name first)."""
    from jax_sim import head
    with pytest.raises(ValueError, match="Head_1"):
        head.parts(get_package_share_directory("jax_description"), {n: np.eye(4) for n in head.LINKS[:3]})
