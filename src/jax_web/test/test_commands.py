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
