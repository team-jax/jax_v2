import math
import os

import numpy as np
import pytest

from jax_robot.init_logic import (Sample, analyze_window, at_hanging, effective_blocks, let_go, plan_presets,
                                  table_d_from_depth)


def window(n=50, pos=(10.0, -20.0, 30.0, -40.0), drift=None, age=0.02, err=0, temp=30, erpm=0.0, rng=None):
    rng = rng or np.random.default_rng(0)
    out = []
    for k in range(n):
        p = [v + rng.uniform(-0.05, 0.05) for v in pos]
        if drift:
            m, total = drift
            p[m - 1] += total * k / (n - 1)
        out.append(Sample(position_deg=p, speed_erpm=[erpm] * 4, age_s=[age] * 4, error=[err] * 4,
                          temperature_c=[temp] * 4))
    return out


def test_window_ok_averages():
    preset, why = analyze_window(window())
    assert why == "" and np.allclose(preset, [10.0, -20.0, 30.0, -40.0], atol=0.02)


def test_window_moving_rejected():
    assert analyze_window(window(drift=(3, 0.3))) == (None, "motor 3: moving")
    assert analyze_window(window(erpm=150.0))[1] == "motor 1: moving"


def test_window_errors():
    assert analyze_window(window(n=10))[1].startswith("too few")
    w = window()
    w[-1].age_s[1] = 0.5
    assert analyze_window(w)[1] == "motor 2: no feedback"
    w = window()
    w[5].error[0] = 7
    assert analyze_window(w)[1] == "motor 1: error 7"
    w = window()
    w[5].temperature_c[3] = 99
    assert analyze_window(w)[0] is not None          # 99 °C 는 통과 (한계 100, 2026-11-28)
    w[5].temperature_c[3] = 100
    assert analyze_window(w)[1] == "motor 4: temperature 100"


def test_plan_presets():
    m, o = [1.0, 2.0, 3.0, 4.0], {1: 11.0, 2: 12.0, 3: 13.0, 4: 14.0}
    assert plan_presets({i: "NotArmed" for i in range(1, 5)}, None, m) == (m, [1, 2, 3, 4], "")
    assert plan_presets({i: "None" for i in range(1, 5)}, o, None) == ([11.0, 12.0, 13.0, 14.0], [], "")
    assert plan_presets({1: "None", 2: "NeedsRearm", 3: "None", 4: "None"}, o, m) == ([11.0, 2.0, 13.0, 14.0], [2], "")
    for bad in ("MotorError", "NoFeedback", "OverTemp"):
        assert plan_presets({1: "None", 2: bad, 3: "None", 4: "None"}, o, m) == (None, [], f"motor 2: {bad}")
    assert plan_presets({1: "None", 2: "NeedsRearm", 3: "None", 4: "None"}, o, None) == (
        None, [], "motor 2 needs a new preset but the arm is not still")


def _sim_depth():
    from ament_index_python.packages import get_package_share_directory as g
    from jax_common.joints import JointTable, default_table_path
    from jax_sim.camera import SimCamera, optical_pose_world
    from jax_sim.world import BASE_POS, BASE_QUAT, World
    import mujoco
    share = g("jax_description")
    w = World.build(os.path.join(share, "robot_v3"), JointTable.load(default_table_path()))
    pos_w, R_w = optical_pose_world(os.path.join(share, "urdf", "jax.urdf.xacro"))
    cam = SimCamera(w, pos_w, R_w)
    _, depth = cam.render()
    Rb = np.zeros(9)
    mujoco.mju_quat2Mat(Rb, np.array(BASE_QUAT))
    Rb = Rb.reshape(3, 3)
    T = np.eye(4)                                   # base_link -> optical (from the world poses)
    T[:3, :3] = Rb.T @ R_w
    T[:3, 3] = Rb.T @ (pos_w - np.array(BASE_POS))
    return depth, T


K = np.array([[615.0, 0, 424.0], [0, 615.0, 240.0], [0, 0, 1]])


def test_table_d_from_sim_depth():
    from jax_sim.camera import CX, CY, FX, FY       # the simulator's intrinsics (D415), as in its camera_info
    depth, T = _sim_depth()
    d, why = table_d_from_depth(depth, np.array([[FX, 0, CX], [0, FY, CY], [0, 0, 1]]), T)
    assert why == "" and abs(d - 0.4725) < 0.005, (d, why)


def test_table_not_seen():
    d, why = table_d_from_depth(np.zeros((480, 848), np.uint16), K, np.eye(4))
    assert d is None and why.startswith("table not seen")


# ---------------------------------------------------------------- final-review fixes
def test_estop_uses_hold_state():
    """Final review #1: can_node reports EStop before NeedsRearm; a motor rebooted during an e-stop must
    be measured again, so init reads the hold state (ak45_<id>_hold) when the motor is e-stopped."""
    kv = {"ak45_1": "EStop", "ak45_1_hold": "NeedsRearm", "ak45_2": "EStop", "ak45_2_hold": "None",
          "ak45_3": "None", "ak45_4": "NotArmed"}
    assert effective_blocks(kv) == {1: "NeedsRearm", 2: "None", 3: "None", 4: "NotArmed"}
    assert effective_blocks({"ak45_1": "EStop"})[1] not in ("None", "EStop", "NotArmed", "NeedsRearm")


def test_armed_motor_with_unknown_preset_rejected():
    """Final review #4: init_service restarted while can_node still holds the arm: the current pose is not
    robot 0, so measuring it would give a wrong preset."""
    p, new, why = plan_presets({1: "None", 2: "None", 3: "None", 4: "None"}, None, [1.0, 2.0, 3.0, 4.0])
    assert p is None and "does not know" in why, why
    p, new, why = plan_presets({1: "None", 2: "NotArmed", 3: "None", 4: "None"}, {1: 0.0, 3: 0.0, 4: 0.0}, [1.0, 2, 3, 4])
    assert p == [0.0, 2, 0.0, 0.0] and new == [2], (p, new, why)


def test_hold_targets_forgive_a_flicker_at_the_limit():
    """AK45_2's limit starts at 0: measured 0.1 deg below it, the hold command was refused and /init failed after arm."""
    from jax_common.joints import JointTable, default_table_path
    from jax_robot.init_logic import hold_targets
    table = JointTable.load(default_table_path())
    ak = [table.by_motor("ak45", i) for i in (1, 2, 3, 4)]
    pre = [10.0, -20.0, 30.0, 0.0]
    q, why = hold_targets(ak, [10.0, -20.0, 30.1, 0.0], pre)
    assert why == "" and np.allclose(np.degrees(q), [0, 0, 0.1, 0])
    q, why = hold_targets(ak, [10.0, -19.9, 30.0, 0.0], pre)          # sign -1: motor +0.1 = joint -0.1, outside [0, 50]
    assert why == "" and np.degrees(q[1]) == 0.0
    q, why = hold_targets(ak, [10.0, -19.4, 30.0, 0.0], pre)          # 0.6 deg: not a flicker
    assert q is None and "AK45_2" in why and "0.6" in why


def test_servos_stay_when_a_reinit_finds_the_arm_up():
    assert at_hanging([0.0, 0.02, -0.03, 0.05])
    assert not at_hanging([-0.5, 0.0, 0.0, 1.1])


OLD = {1: 1.0, 2: 2.0, 3: 3.0, 4: 4.0}
LIMP = {m: "Released" for m in (1, 2, 3, 4)}


def test_a_limp_arm_that_hangs_gets_a_new_zero():
    """User 2026-11-30: straighten the limp arm by hand, Init, that is 0 (before: only after a restart of the stack)."""
    measured = [-5.0, 8.0, 20.0, 12.0]
    assert plan_presets(LIMP, OLD, measured) == (measured, [1, 2, 3, 4], "")


def test_one_limp_joint_far_from_its_zero_keeps_all_zeros():
    for far in ([12.0, 2.0, 3.0, 4.0], [1.0, -9.0, 3.0, 4.0], [1.0, 2.0, 24.0, 4.0], [1.0, 2.0, 3.0, 14.5]):
        assert plan_presets(LIMP, OLD, far) == ([1.0, 2.0, 3.0, 4.0], [], "")


def test_a_held_motor_keeps_its_zero_even_next_to_it():
    assert plan_presets({m: "None" for m in (1, 2, 3, 4)}, OLD, [1.5, 2.5, 3.5, 4.5]) == ([1.0, 2.0, 3.0, 4.0], [], "")


def test_init_lets_go_only_of_an_arm_that_is_held_where_it_hangs():
    held = {m: "None" for m in (1, 2, 3, 4)}
    assert let_go(held, OLD, [1.2, 2.0, 7.5, 4.0])
    assert not let_go(held, OLD, [1.0, 2.0, 3.0, 9.5])                    # up: it would drop
    assert not let_go(LIMP, OLD, [1.0, 2.0, 3.0, 4.0])                    # already limp
    assert not let_go({m: "NotArmed" for m in (1, 2, 3, 4)}, None, [1.0, 2.0, 3.0, 4.0])
    assert not let_go(held, None, [1.0, 2.0, 3.0, 4.0])                   # zero unknown: so is the pose
    assert not let_go({**held, 2: "MotorError"}, OLD, [1.0, 2.0, 3.0, 4.0])


def test_a_released_motor_keeps_its_zero_wherever_the_arm_lies():
    """/can/release keeps the motors powered: measuring anew with the arm on the table would move robot 0 (sim check
    2026-11-29: the elbow 61 deg off)."""
    old = {1: 1.0, 2: 2.0, 3: 3.0, 4: 4.0}
    st = {1: "Released", 2: "Released", 3: "NotArmed", 4: "Released"}
    assert plan_presets(st, old, [10.0, 20.0, 30.0, 40.0]) == ([1.0, 2.0, 30.0, 4.0], [3], "")
    presets, _, why = plan_presets(st, None, [10.0, 20.0, 30.0, 40.0])
    assert presets is None and "does not know" in why
