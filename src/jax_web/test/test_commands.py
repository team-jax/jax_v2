"""CommandGate: what the browser may ask for (plan 8 Task 2). No ROS; time is passed in."""
import pytest

from jax_web.commands import CommandGate

T0 = 50.0


@pytest.fixture
def g():
    gate = CommandGate()
    gate.client_connected("a", T0)
    gate.client_connected("b", T0)
    return gate


def grasp(g, client="a", mode="SIM", **kw):
    return g.check(dict({"cmd": "grasp", "source": "sim_truth"}, **kw), mode, client, T0)


def test_unknown_command_rejected(g):
    for cmd in ({"cmd": "arm"}, {"cmd": ""}, {}, {"cmd": 3}, "stop", None):
        d = g.check(cmd, "SIM", "a", T0)
        assert not d.ok and "not allowed" in d.reason, (cmd, d)


def test_allowed_commands_map_to_actions(g):
    assert g.check({"cmd": "stop"}, "SIM", "a", T0).action == "stop"
    d = g.check({"cmd": "reset"}, "SIM", "a", T0)
    assert d.ok and d.action == "reset"
    d = g.check({"cmd": "init"}, "REAL", "a", T0)
    assert d.ok and d.action == "init"
    d = grasp(g, source="vision")
    assert d.ok and d.action == "grasp" and d.args == {"source": "vision", "dx": 0.0, "dy": 0.0, "yaw": 0.0}


def test_reset_rejected_in_real(g):
    d = g.check({"cmd": "reset"}, "REAL", "a", T0)
    assert not d.ok and "SIM" in d.reason


def test_sim_truth_rejected_in_real(g):
    d = grasp(g, mode="REAL")
    assert not d.ok and "SIM" in d.reason
    assert grasp(g, mode="REAL", source="vision").ok          # nothing was reserved by the rejected one


def test_bad_source_rejected(g):
    d = grasp(g, source="magic")
    assert not d.ok and "source" in d.reason


def test_second_grasp_rejected(g):
    assert grasp(g).ok                       # double click: the second arrives before the goal is accepted
    d = grasp(g, client="b")
    assert not d.ok and d.reason == "grasp already running"
    g.grasp_started("a")
    d = grasp(g)
    assert not d.ok and d.reason == "grasp already running"
    g.grasp_ended()
    assert grasp(g, client="b").ok


def test_init_and_reset_rejected_while_grasping(g):
    assert grasp(g).ok
    g.grasp_started("a")
    assert not g.check({"cmd": "init"}, "SIM", "b", T0).ok
    assert not g.check({"cmd": "reset"}, "SIM", "b", T0).ok


def test_manual_needs_numbers_in_range(g):
    ok = grasp(g, source="manual", dx=0.05, dy=-0.1, yaw=30)
    assert ok.ok and ok.args == {"source": "manual", "dx": 0.05, "dy": -0.1, "yaw": 30.0}
    g.grasp_ended()
    for bad in ({"dx": 0.5}, {"dy": -0.31}, {"yaw": 46}, {"dx": "0.1"}, {"dx": float("nan")}, {"yaw": True},
                {"dx": None}):
        d = grasp(g, source="manual", **bad)
        assert not d.ok, (bad, d)
    assert grasp(g, source="manual").ok      # nothing reserved by the rejected ones; absent = reference


def test_stop_always_allowed(g):
    assert grasp(g, mode="REAL", source="vision").ok
    g.grasp_started("a")
    for client in ("a", "b", "c"):
        d = g.check({"cmd": "stop"}, "REAL", client, T0)
        assert d.ok and d.action == "stop"


def test_cancel_needs_a_grasp(g):
    assert not g.check({"cmd": "cancel"}, "SIM", "a", T0).ok
    assert grasp(g).ok
    g.grasp_started("a")
    d = g.check({"cmd": "cancel"}, "SIM", "b", T0)        # any client may cancel
    assert d.ok and d.action == "cancel"


def test_disconnect_cancels_after_2s(g):
    assert grasp(g).ok
    g.grasp_started("a")
    g.client_disconnected("a", T0 + 1.0)
    assert not g.due_cancel(T0 + 2.9)
    assert g.due_cancel(T0 + 3.0)
    assert not g.due_cancel(T0 + 3.1)          # once
    assert not g.due_cancel(T0 + 10.0)


def test_other_client_disconnect_does_not_cancel(g):
    assert grasp(g).ok
    g.grasp_started("a")
    g.client_disconnected("b", T0)
    assert not g.due_cancel(T0 + 5.0)


def test_reconnect_within_2s_keeps_goal(g):
    assert grasp(g).ok
    g.grasp_started("a")
    g.client_disconnected("a", T0)
    g.client_connected("a", T0 + 1.5)
    assert not g.due_cancel(T0 + 2.0)
    assert not g.due_cancel(T0 + 10.0)


def test_second_tab_of_same_client_keeps_goal(g):
    g.client_connected("a", T0)              # same client id, two connections
    assert grasp(g).ok
    g.grasp_started("a")
    g.client_disconnected("a", T0)
    assert not g.due_cancel(T0 + 5.0)
    g.client_disconnected("a", T0 + 5.0)
    assert g.due_cancel(T0 + 7.0)


def test_no_cancel_after_grasp_ended(g):
    assert grasp(g).ok
    g.grasp_started("a")
    g.client_disconnected("a", T0)
    g.grasp_ended()
    assert not g.due_cancel(T0 + 5.0)


# ------------------------------------------------------------------ control page (2026-11-29): can0, stack, manual joints
from jax_common.joints import JointTable, default_table_path   # noqa: E402

TABLE = JointTable.load(default_table_path())


@pytest.fixture
def gt():
    gate = CommandGate(joint_table=TABLE)
    gate.client_connected("a", T0)
    return gate


def test_control_commands_allowed(gt):
    for name in ("can_up", "stack_start", "stack_stop"):
        d = gt.check({"cmd": name}, "REAL", "a", T0)
        assert d.ok and d.action == name, (name, d)


def test_joint_command_maps_to_device_and_radians(gt):
    d = gt.check({"cmd": "joint", "joint": "upper_arm_to_under_arm", "deg": 20.0}, "REAL", "a", T0)
    assert d.ok and d.action == "joint"
    assert d.args["dev"] == "ak45" and d.args["joint"] == "upper_arm_to_under_arm"
    assert abs(d.args["rad"] - 0.3490658503988659) < 1e-12
    finger = TABLE.by_motor("servo", 3).joint                   # servo 0-5 -> finger_node
    assert gt.check({"cmd": "joint", "joint": finger, "deg": 10}, "REAL", "a", T0).args["dev"] == "finger"
    wrist = TABLE.by_motor("servo", 9).joint                    # servo 6-9 -> servo_node
    assert gt.check({"cmd": "joint", "joint": wrist, "deg": -5}, "REAL", "a", T0).args["dev"] == "servo"


def test_joint_outside_limit_refused_not_clamped(gt):
    j = TABLE.by_joint("shoulder_roll_to_shoulder_yaw")          # 0..50 deg
    for deg in (j.limit_deg[1] + 0.5, j.limit_deg[0] - 0.5, 1e9):
        d = gt.check({"cmd": "joint", "joint": j.joint, "deg": deg}, "REAL", "a", T0)
        assert not d.ok and "limit" in d.reason, (deg, d)
    assert gt.check({"cmd": "joint", "joint": j.joint, "deg": j.limit_deg[1]}, "REAL", "a", T0).ok   # edge is in


def test_joint_bad_values_refused(gt):
    for cmd in ({"cmd": "joint", "joint": "nope", "deg": 1}, {"cmd": "joint", "deg": 1},
                {"cmd": "joint", "joint": "upper_arm_to_under_arm", "deg": "5"},
                {"cmd": "joint", "joint": "upper_arm_to_under_arm", "deg": True},
                {"cmd": "joint", "joint": "upper_arm_to_under_arm", "deg": float("nan")},
                {"cmd": "joint", "joint": "upper_arm_to_under_arm"}):
        assert not gt.check(cmd, "REAL", "a", T0).ok, cmd


def test_joint_without_table_refused(g):
    d = g.check({"cmd": "joint", "joint": "upper_arm_to_under_arm", "deg": 1.0}, "REAL", "a", T0)
    assert not d.ok and "table" in d.reason


def test_manual_and_stack_stop_refused_while_grasping(gt):
    assert gt.check({"cmd": "grasp", "source": "manual"}, "REAL", "a", T0).ok
    for cmd in ({"cmd": "joint", "joint": "upper_arm_to_under_arm", "deg": 1.0}, {"cmd": "stack_stop"},
                {"cmd": "stack_start"}, {"cmd": "can_up"}):
        d = gt.check(cmd, "REAL", "a", T0)
        assert not d.ok and "grasp" in d.reason, cmd
    assert gt.check({"cmd": "stop"}, "REAL", "a", T0).ok       # stop always


# ------------------------------------------------------------------ stack from the page (2026-11-29)
def test_stack_restart_and_camera_choice(gt):
    d = gt.check({"cmd": "stack_restart"}, "REAL", "a", T0)
    assert d.ok and d.action == "stack_restart" and d.args == {"camera": None}     # None: web_node's default
    for name in ("stack_start", "stack_restart"):
        assert gt.check({"cmd": name, "camera": False}, "REAL", "a", T0).args == {"camera": False}
        for bad in ("false", 0, 1, None):                          # a real bool only
            d = gt.check({"cmd": name, "camera": bad}, "REAL", "a", T0)
            assert not d.ok and "camera" in d.reason, (name, bad)
    assert gt.check({"cmd": "grasp", "source": "manual"}, "REAL", "a", T0).ok
    d = gt.check({"cmd": "stack_restart"}, "REAL", "a", T0)
    assert not d.ok and "grasp" in d.reason


def test_init_may_skip_the_table_check(gt):
    # 2026-11-29: "table not seen" while the camera mount is not set yet (JAX_XACRO_ARGS): Init without the table check
    assert gt.check({"cmd": "init"}, "REAL", "a", T0).args == {"skip_table": False, "skip_servos": False}   # default: check
    assert gt.check({"cmd": "init", "skip_table": True}, "REAL", "a", T0).args == {"skip_table": True, "skip_servos": False}
    for bad in ("true", 1, None):
        d = gt.check({"cmd": "init", "skip_table": bad}, "REAL", "a", T0)
        assert not d.ok and "skip_table" in d.reason, bad


# ---------------------------------------------------------------------- servo calibration
def cal_gate():
    import os
    from jax_common.joints import JointTable
    from jax_web.servo_cal import ServoCal
    t = JointTable.load(os.path.join(os.path.dirname(__file__), "..", "..", "jax_common", "config", "joints.yaml"))
    cal = ServoCal(t, "")
    gate = CommandGate(joint_table=t, servo_cal=cal)
    gate.client_connected("a", T0)
    return gate, cal


def test_init_skip_servos():
    g, _ = cal_gate()
    assert g.check({"cmd": "init"}, "REAL", "a", T0).args == {"skip_table": False, "skip_servos": False}
    d = g.check({"cmd": "init", "skip_servos": True, "skip_table": True}, "REAL", "a", T0)
    assert d.ok and d.args == {"skip_table": True, "skip_servos": True}
    assert not g.check({"cmd": "init", "skip_servos": 1}, "REAL", "a", T0).ok


def test_servo_power_and_trim():
    g, cal = cal_gate()
    d = g.check({"cmd": "servo", "id": 2, "zero": 90}, "REAL", "a", T0)                  # power: the zero as it is
    assert d.ok and d.args == {"id": 2, "zero": 90.0}
    assert g.check({"cmd": "servo", "id": 2, "zero": 95}, "REAL", "a", T0).ok
    d = g.check({"cmd": "servo", "id": 2, "zero": 95.5}, "REAL", "a", T0)                # more than 5 deg at once
    assert not d.ok and "5" in d.reason
    cal.zeros[2] = 95.0
    assert g.check({"cmd": "servo", "id": 2, "zero": 100}, "REAL", "a", T0).ok
    assert not g.check({"cmd": "servo", "id": 3, "zero": -0.5}, "REAL", "a", T0).ok      # tip: table zero 0, servo 0..180
    for bad in ({"id": 10}, {"id": -1}, {"id": True}, {"id": "2"}, {"id": 2, "zero": "90"}, {"id": 2, "zero": None},
                {"id": 2, "zero": float("nan")}, {"zero": 90}):
        assert not g.check(dict({"cmd": "servo"}, **bad), "REAL", "a", T0).ok, bad


def test_servo_commands_wait_for_the_grasp_and_save_is_real_only():
    g, _ = cal_gate()
    assert g.check({"cmd": "preset_save"}, "REAL", "a", T0).ok
    d = g.check({"cmd": "preset_save"}, "SIM", "a", T0)
    assert not d.ok and "SIM" in d.reason
    g.grasp_started("a")
    assert not g.check({"cmd": "servo", "id": 2, "zero": 90}, "REAL", "a", T0).ok
    assert not g.check({"cmd": "preset_save"}, "REAL", "a", T0).ok


def test_cal_vectors_rows_and_file(tmp_path):
    import os
    from jax_common.joints import JointTable
    from jax_web.servo_cal import ServoCal
    t = JointTable.load(os.path.join(os.path.dirname(__file__), "..", "..", "jax_common", "config", "joints.yaml"))
    p = str(tmp_path / "preset.json")
    cal = ServoCal(t, p)
    assert cal.device(5) == ("finger", [90.0, 90.0, 90.0, 0.0, 0.0, 0.0]) and cal.device(6) == ("servo", [175.0, 90.0, 90.0, 90.0])
    assert cal.device(1, zero=91.0)[1][1] == 91.0 and cal.zeros[1] == 90.0         # asking does not change anything
    cal.set(1, 91.0)
    assert cal.snapshot()["unsaved"] == [1]
    ok, msg = cal.save()
    assert ok and os.path.isfile(p) and cal.snapshot()["unsaved"] == []
    assert ServoCal(t, p).zeros[1] == 91.0                                         # the next start reads it
    cal.set(6, 168.0)
    row = [r for r in cal.snapshot()["rows"] if r["id"] == 6][0]
    assert row["lo"] == -168.0 and "-172.2" in row["warn"]                         # the policy turns F_ROT that far
    cal.set(9, 65.0)                                                               # measured 2026-11-29: 3.6 deg short
    warns = {r["id"]: r["warn"] for r in cal.snapshot()["rows"]}
    assert "-68.6" in warns[9] and not any(w for i, w in warns.items() if i not in (6, 9))
    cal.reload()
    assert cal.zeros[6] == 175.0
    ok, msg = ServoCal(t, "").save()
    assert not ok and "JAX_PRESET" in msg
