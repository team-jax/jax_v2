"""robot_service pieces that need a node or the run object but no running stack (plan 5 final-review fixes)."""
import threading
import time

from types import SimpleNamespace

import pytest
import rclpy
from diagnostic_msgs.msg import DiagnosticArray, DiagnosticStatus, KeyValue
from rclpy.action import GoalResponse
from rclpy.experimental import EventsExecutor

from jax_interfaces.action import Grasp
from jax_interfaces.msg import CubeState
from jax_robot.grasp_logic import GraspError
from jax_robot.robot_service import RobotService, _Run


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
