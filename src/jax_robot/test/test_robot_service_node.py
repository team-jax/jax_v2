"""robot_service pieces that need a node or the run object but no running stack (plan 5 final-review fixes)."""
import threading
import time

from types import SimpleNamespace

import numpy as np
import pytest
import rclpy
from diagnostic_msgs.msg import DiagnosticArray, DiagnosticStatus, KeyValue
from rclpy.action import GoalResponse
from rclpy.experimental import EventsExecutor

from jax_interfaces.action import Grasp
from jax_interfaces.msg import CubeState
from jax_policy.constants import JOINTS
from jax_robot.grasp_logic import GraspError
from jax_robot.robot_service import PRESSURE_LOST_S, PRESSURE_STALE_S, RobotService, _Run


@pytest.fixture(scope="module")
def node():
    rclpy.init()
    n = RobotService()
    yield n
    n.destroy_node()
    rclpy.shutdown()


def test_no_send_after_finish():
    """Final review #1: a result callback can finish the run while a tick is about to publish."""
    run = _Run(None, None, None, "sim_truth")
    out = []
    assert run.send_if_running(lambda: out.append("tick 1"))
    run.finish("aborted", "estop")
    assert not run.send_if_running(lambda: out.append("tick 2"))
    assert out == ["tick 1"]


def test_finish_waits_for_a_send_in_progress():
    run = _Run(None, None, None, "sim_truth")
    out = []

    def slow_send():
        out.append("send start")
        time.sleep(0.2)
        out.append("send end")
    t = threading.Thread(target=lambda: run.send_if_running(slow_send))
    t.start()
    time.sleep(0.05)
    run.finish("aborted", "result callback")
    out.append("finished")
    t.join()
    assert out == ["send start", "send end", "finished"]


def test_final_command_runs_once_inside_finish():
    """User decision 2026-11-27 (item 7): the tracking abort sends one last command, and nothing after it."""
    run = _Run(None, None, None, "sim_truth")
    out = []
    run.finish("aborted", "tracking", final=lambda: out.append("hold measured"))
    run.finish("aborted", "later", final=lambda: out.append("second"))
    assert not run.send_if_running(lambda: out.append("tick"))
    assert out == ["hold measured"] and run.outcome == ("aborted", "tracking")


def test_goal_lock_not_taken_in_goal_callback(node):
    """Final review #2: rclpy may skip execute after ACCEPT; the one-goal lock must not leak."""
    assert node._on_goal(None) == GoalResponse.ACCEPT
    assert node._on_goal(None) == GoalResponse.ACCEPT          # no execute ran: nothing is running
    with node.busy:
        assert node._on_goal(None) == GoalResponse.REJECT


def test_start_waits_for_can_status_without_blocking_the_executor(node):
    """robot_service runs every callback in one thread (EventsExecutor). A goal that comes before the first
    /can/status (DDS discovery) waits up to 2 s for it; that wait must let the /can/status callback run, or the
    goal is refused 'no /can/status' although the status arrived."""
    status = DiagnosticStatus(level=DiagnosticStatus.OK, message="ok",
                              values=[KeyValue(key="armed", value="false"), KeyValue(key="estop", value="false")])
    node.status = node.status_t = None
    ex = EventsExecutor()
    ex.add_node(node)
    timer = node.create_timer(0.3, lambda: node._on_status(DiagnosticArray(status=[status])))
    goal = SimpleNamespace(request=Grasp.Goal(cube_source="sim_truth"))

    async def start():
        try:
            await node._start(goal)
        except GraspError as e:
            return str(e)
    try:
        task = ex.create_task(start)
        ex.spin_until_future_complete(task, timeout_sec=5.0)
    finally:
        node.destroy_timer(timer)
        ex.remove_node(node)
        ex.shutdown()
        node.status = node.status_t = None
    assert task.done() and task.result() == "can_node not armed: call /init first", task.result()


def test_vision_frame_must_be_base_link(node):
    """Final review #3: a CubeState in another frame is not a measurement."""
    m = CubeState(valid=True)
    m.header.frame_id = "camera_color_optical_frame"
    m.header.stamp.sec = 100
    node._on_vision(m)
    assert not node.vision.latest_is_valid
    m.header.frame_id = "base_link"
    node._on_vision(m)
    assert node.vision.latest_is_valid


# ------------------------------------------------------------- late pressure frames (user decision 2026-11-29)
def _running(node, monkeypatch):
    """A run whose chain and bus are stubs: (run, the list of things it did)."""
    did = []
    out = SimpleNamespace(stage="raise", missing_steps=0, q_cmd=np.zeros(14), t=0.0, handover=None, reason="")
    chain = SimpleNamespace(step=lambda inp: did.append("step") or out, track=SimpleNamespace(pos=None))
    cube = SimpleNamespace(sample=lambda *a, **k: (0.0, None))
    goal = SimpleNamespace(is_cancel_requested=False, publish_feedback=lambda fb: None)
    run = _Run(goal, chain, cube, "sim_truth")
    run.tracking, run.yaw_deg = SimpleNamespace(update=lambda q, meas: None), 0.0
    monkeypatch.setattr(node, "_bus_problem", lambda start=False: None)
    monkeypatch.setattr(node, "_send", lambda r, q: did.append("send") or True)
    return run, did


def _pressure(node, age_s):
    node.pressure = (time.monotonic() - age_s, np.zeros(6), np.zeros(6))


def test_a_late_pressure_frame_pauses_the_run_and_it_goes_on(node, monkeypatch):
    """The STM leaves 0x006 out for 0.7-8.5 s on the real bus. The run holds where it is (nothing is sent, the chain
    does not advance) and goes on with the next frame instead of being aborted."""
    run, did = _running(node, monkeypatch)
    _pressure(node, 0.05)
    node._step(run)
    assert did == ["step", "send"]
    for age in (PRESSURE_STALE_S + 0.1, 5.0, 8.5):
        _pressure(node, age)
        node._step(run)
    assert did == ["step", "send"] and run.ticks == 1 and run.outcome is None
    _pressure(node, 0.05)
    node._step(run)
    assert did == ["step", "send"] * 2 and run.ticks == 2 and run.outcome is None


def test_a_lost_pressure_stream_still_aborts(node, monkeypatch):
    run, did = _running(node, monkeypatch)
    _pressure(node, PRESSURE_LOST_S + 0.1)
    node._step(run)
    assert did == [] and run.outcome[0] == "aborted" and "pressure" in run.outcome[1]


def test_paused_run_still_obeys_cancel_bus_and_tracking(node, monkeypatch):
    """Waiting for a pressure frame must not hide the other stop conditions."""
    run, _ = _running(node, monkeypatch)
    _pressure(node, 3.0)
    run.goal_handle.is_cancel_requested = True
    node._step(run)
    assert run.outcome[0] == "canceled"
    run, _ = _running(node, monkeypatch)
    monkeypatch.setattr(node, "_bus_problem", lambda start=False: "estop")
    node._step(run)
    assert run.outcome == ("aborted", "estop")
    run, _ = _running(node, monkeypatch)
    run.ticks, run.tracking = 1, SimpleNamespace(update=lambda q, meas: "tracking error 20 deg")
    monkeypatch.setattr(node, "_publish_ak45_hold", lambda meas: None)
    node._step(run)
    assert run.outcome[0] == "aborted" and "tracking" in run.outcome[1]


@pytest.mark.parametrize("comes_back", [True, False])
def test_start_waits_for_a_pressure_frame(node, monkeypatch, comes_back):
    monkeypatch.setattr("jax_robot.robot_service.PRESSURE_LOST_S", 0.8)
    monkeypatch.setattr(node, "_start_problem", lambda: None)
    node.status = object()
    _pressure(node, 3.0)
    ex = EventsExecutor()
    ex.add_node(node)
    timer = node.create_timer(0.3, lambda: comes_back and _pressure(node, 0.0))
    goal = SimpleNamespace(request=Grasp.Goal(cube_source="sim_truth"))

    async def start():
        try:
            await node._start(goal)
        except GraspError as e:
            return str(e)
    try:
        task = ex.create_task(start)
        ex.spin_until_future_complete(task, timeout_sec=5.0)
    finally:
        node.destroy_timer(timer)
        ex.remove_node(node)
        ex.shutdown()
        node.status = node.status_t = node.pressure = None
    want = "no cube" if comes_back else "finger pressure"
    assert task.done() and want in task.result(), task.result()


def test_a_motion_never_starts_outside_a_joint_limit(node):
    node.joint_q = {j: 0.1 for j in JOINTS}
    node.joint_q[JOINTS[1]] = np.radians(-0.1)                       # AK45_2: limit 0, feedback 0.1 deg below it
    q = node._q_start()
    assert q[1] == 0.0 and q[0] == 0.1 and q[9] == 0.1


def test_the_calibration_is_dropped_only_when_init_moved_a_zero(node):
    """Every Init measures the zeros of a hanging arm (2026-11-30): 0.1 deg of difference keeps the calibration."""
    from std_msgs.msg import Float64MultiArray
    cal = object()
    node._on_presets(Float64MultiArray(data=[1.0, 2.0, 3.0, 4.0]))
    node._set_cal(cal, "ok")
    node._on_presets(Float64MultiArray(data=[1.1, 2.0, 2.8, 4.0]))
    assert node.cal is cal
    node._on_presets(Float64MultiArray(data=[1.1, 2.0, 2.6, 4.0]))       # 0.4 deg since it was measured
    assert node.cal is None


def test_small_moves_of_a_zero_add_up_before_the_calibration_is_dropped(node):
    from std_msgs.msg import Float64MultiArray
    node._on_presets(Float64MultiArray(data=[0.0, 0.0, 0.0, 0.0]))
    node._set_cal(object(), "ok")
    node._on_presets(Float64MultiArray(data=[0.2, 0.0, 0.0, 0.0]))
    assert node.cal is not None
    node._on_presets(Float64MultiArray(data=[0.4, 0.0, 0.0, 0.0]))
    assert node.cal is None
