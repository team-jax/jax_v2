"""robot_service /robot/grasp against the simulator + can_node + device nodes + init_service on vcan0
(plan 5 Task 3; same stack as test_init_vcan.py, plus robot_service)."""
import json
import math
import os
import signal
import subprocess
import sys
import threading
import time

import numpy as np
import pytest
import rclpy
from action_msgs.msg import GoalStatus
from ament_index_python.packages import get_package_prefix
from diagnostic_msgs.msg import DiagnosticArray
from geometry_msgs.msg import PoseStamped
from rclpy.action import ActionClient
from rclpy.executors import SingleThreadedExecutor
from rclpy.qos import QoSProfile, ReliabilityPolicy, qos_profile_sensor_data
from sensor_msgs.msg import JointState
from std_srvs.srv import Trigger

from jax_interfaces.action import Grasp
from jax_interfaces.msg import Ak45Feedback, CubeState, Pressure
from jax_interfaces.srv import Init, SimReset

IFACE = "vcan0"
AK = ["shoulder_pitch_to_shoulder_roll", "shoulder_roll_to_shoulder_yaw", "shoulder_yaw_to_upper_arm",
      "upper_arm_to_under_arm"]
CUBE_Z = 0.760

pytestmark = pytest.mark.skipif(not os.path.exists(f"/sys/class/net/{IFACE}"), reason="vcan0 not present")


def exe(pkg, name):
    return os.path.join(get_package_prefix(pkg), "lib", pkg, name)


class Ros:
    def __init__(self):
        rclpy.init()
        self.node = rclpy.create_node("test_grasp_client")
        rel = QoSProfile(depth=50, reliability=ReliabilityPolicy.RELIABLE)
        self.msgs = {"status": [], "truth": [], "feedback": [], "cube": [], "can": []}
        self.node.create_subscription(DiagnosticArray, "/can/status", self.msgs["can"].append, rel)
        self.node.create_subscription(DiagnosticArray, "/sim/status", self.msgs["status"].append, rel)
        self.node.create_subscription(JointState, "/sim/truth/joint_states", self.msgs["truth"].append, rel)
        self.node.create_subscription(PoseStamped, "/sim/truth/cube", self.msgs["cube"].append, rel)
        self.node.create_subscription(Ak45Feedback, "/can/ak45/feedback", self.msgs["feedback"].append,
                                      qos_profile_sensor_data)
        self.commands = []                       # (monotonic arrival, dev, JointState) of robot_service commands
        for d in ("ak45", "finger", "servo"):
            self.node.create_subscription(JointState, f"/{d}/command",
                                          lambda m, d=d: self.commands.append((time.monotonic(), d, m)), rel)
        self.action = ActionClient(self.node, Grasp, "/robot/grasp")
        self.ex = SingleThreadedExecutor()
        self.ex.add_node(self.node)
        threading.Thread(target=self.ex.spin, daemon=True).start()

    def wait(self, cond, timeout):
        end = time.monotonic() + timeout
        while time.monotonic() < end:
            if cond():
                return True
            time.sleep(0.01)
        return False

    def call(self, typ, name, req, timeout=20.0):
        c = self.node.create_client(typ, name)
        assert c.wait_for_service(timeout_sec=15.0), name
        f = c.call_async(req)
        assert self.wait(f.done, timeout), name
        return f.result()

    def truth(self):
        """Latest simulator joint angles, deg, by name."""
        m = self.msgs["truth"][-1]
        return {n: math.degrees(p) for n, p in zip(m.name, m.position)}

    def cube_z(self):
        return self.msgs["cube"][-1].pose.position.z

    def close(self):
        self.ex.shutdown()
        self.node.destroy_node()
        rclpy.shutdown()


@pytest.fixture(scope="module")
def ros():
    r = Ros()
    yield r
    r.close()


def stop(p):
    if p.poll() is None:
        p.send_signal(signal.SIGINT)
        try:
            p.wait(timeout=8)
        except subprocess.TimeoutExpired:
            p.kill()
            p.wait()


@pytest.fixture
def stack(ros, request):
    for v in ros.msgs.values():
        v.clear()
    procs = {"sim": subprocess.Popen([exe("jax_sim", "sim_node"), "--ros-args", "-p", "seed:=1",
                                      "-p", f"can_interface:={IFACE}",
                                      "-p", f"table_d_m:={getattr(request, 'param', 0.4725)}"])}
    assert ros.wait(lambda: len(ros.msgs["status"]) > 0, 20.0)
    procs["can"] = subprocess.Popen([exe("jax_can", "can_node"), "--ros-args", "-p", f"can_interface:={IFACE}"])
    for n in ("ak45_node", "finger_node", "servo_node"):
        procs[n] = subprocess.Popen([exe("jax_devices", n)])
    procs["rsp"] = subprocess.Popen(["ros2", "launch", "jax_description", "description.launch.py"])
    procs["init"] = subprocess.Popen([exe("jax_robot", "init_service")])
    procs["robot"] = subprocess.Popen([exe("jax_robot", "robot_service")])
    assert ros.wait(lambda: len(ros.msgs["feedback"]) > 0, 10.0)
    assert ros.action.wait_for_server(timeout_sec=20.0), "/robot/grasp action server"
    # robot_service needs /can/status (2 Hz) and /sim/truth/cube before a goal; give its subscriptions the same
    # chance the test node had
    assert ros.wait(lambda: ros.msgs["can"] and ros.msgs["cube"], 10.0), "/can/status, /sim/truth/cube"
    time.sleep(1.0)
    yield procs
    for p in reversed(list(procs.values())):
        stop(p)


def init(ros):
    assert ros.wait(lambda: all(a < 0.1 for a in ros.msgs["feedback"][-1].age_s), 15.0), "AK45 feedback"
    r = ros.call(Init, "/init", Init.Request(skip_table_check=True))
    assert r.success, r.message
    time.sleep(0.5)                      # device-node states reach robot_service
    return r


class Run:
    """One goal: accepted flag, feedback list, result (None until it arrives)."""

    def __init__(self, ros, source, dx=0.0, dy=0.0, yaw=0.0, table_d_m=0.0):
        self.ros, self.fb, self.result, self.status, self.t_result = ros, [], None, None, None
        self.fb_t = []                           # monotonic arrival of each feedback
        g = Grasp.Goal(cube_source=source, dx_m=float(dx), dy_m=float(dy), yaw_deg=float(yaw),
                       table_d_m=float(table_d_m))
        f = ros.action.send_goal_async(g, feedback_callback=self._on_feedback)
        assert ros.wait(f.done, 10.0), "goal response"
        self.handle = f.result()
        self.accepted = self.handle.accepted
        if self.accepted:
            self.handle.get_result_async().add_done_callback(self._done)

    def _on_feedback(self, m):
        self.fb_t.append(time.monotonic())
        self.fb.append(m.feedback)

    def _done(self, f):
        self.t_result = time.monotonic()
        self.status, self.result = f.result().status, f.result().result

    def stage(self):
        return self.fb[-1].stage if self.fb else None

    def wait_stage(self, stage, timeout=20.0, min_t=0.0):
        assert self.ros.wait(lambda: self.result is not None or (self.fb and self.fb[-1].stage == stage
                                                                  and self.fb[-1].t >= min_t), timeout), \
            (stage, self.stage())
        assert self.result is None, (self.result.stage, self.result.message)

    def wait_result(self, timeout=40.0):
        assert self.ros.wait(lambda: self.result is not None, timeout), ("no result", self.stage())
        return self.result


def grasp(ros, source, dx=0.0, dy=0.0, yaw=0.0, cancel_after_stage=None):
    run = Run(ros, source, dx, dy, yaw)
    assert run.accepted
    if cancel_after_stage:
        run.wait_stage(cancel_after_stage)
        run.handle.cancel_goal_async()
    return run.wait_result(), run.fb


def stages(fb):
    out = []
    for f in fb:
        if not out or out[-1] != f.stage:
            out.append(f.stage)
    return out


def max_motion_deg(ros, seconds, joints=None):
    t0 = ros.truth()
    joints = joints or list(t0)
    worst, end = 0.0, time.monotonic() + seconds
    while time.monotonic() < end:
        t = ros.truth()
        worst = max(worst, max(abs(t[j] - t0[j]) for j in joints))
        time.sleep(0.02)
    return worst


# ------------------------------------------------------------------ full chain
def test_grasp_sim_truth_reaches_done(stack, ros):
    init(ros)
    res, fb = grasp(ros, "sim_truth")
    assert res.success and res.stage == "done", res.message
    assert stages(fb) == ["raise", "settle", "push", "grasp", "return", "done"], stages(fb)
    assert json.loads(res.handover_state_json)["cube_rise_m"] >= 0.04
    assert ros.cube_z() - CUBE_Z >= 0.10                          # /sim/truth/cube: really held up at the L


def test_grasp_manual_at_reference(stack, ros):
    assert ros.call(SimReset, "/sim/reset", SimReset.Request(random_cube=False, x=-0.285, y=0.26, yaw_deg=0.0,
                                                             seed=-1)).success
    time.sleep(3.5)                                               # the limp arm settles after the power cycle
    init(ros)
    res, fb = grasp(ros, "manual")
    assert res.success and res.stage == "done", res.message
    assert ros.cube_z() - CUBE_Z >= 0.10


def test_second_goal_without_reinit_aborts(stack, ros):
    init(ros)
    res, _ = grasp(ros, "sim_truth")
    assert res.stage == "done", res.message
    res2, fb2 = grasp(ros, "sim_truth")
    assert not res2.success and res2.stage == "aborted" and "hanging pose" in res2.message, res2.message
    assert fb2 == []


# ------------------------------------------------------------------ 내리기, 힘 풀기 (spec 2026-11-29 stop-recovery)
def hanging(ros, tol_deg=3.0):
    return all(abs(v) < tol_deg for v in ros.truth().values())


def test_lower_after_a_grasp_puts_the_cube_down_and_the_arm_hangs(stack, ros):
    init(ros)
    assert grasp(ros, "sim_truth")[0].stage == "done"
    assert ros.cube_z() - CUBE_Z >= 0.10
    res, fb = grasp(ros, "lower")
    assert res.success and res.stage == "done", res.message
    assert stages(fb) == ["lower"]
    time.sleep(1.0)
    assert hanging(ros), {k: round(v, 1) for k, v in ros.truth().items() if abs(v) >= 3}
    assert abs(ros.cube_z() - CUBE_Z) < 0.01                      # on the table again
    res, _ = grasp(ros, "lower")                                  # the way back is used up
    assert not res.success and "nothing to lower" in res.message
    assert grasp(ros, "sim_truth")[0].stage == "done"             # and the next grasp needs no Init


def test_stop_then_lower_and_stop_again_then_lower(stack, ros):
    init(ros)
    run = Run(ros, "sim_truth")
    run.wait_stage("grasp", min_t=10.0)
    assert ros.call(Trigger, "/can/estop", Trigger.Request()).success
    assert run.wait_result(5.0).stage == "aborted"
    time.sleep(0.6)                                               # /can/status (2 Hz) says estop
    low = Run(ros, "lower")                                       # clears the STOP
    low.wait_stage("lower", min_t=2.0)
    assert ros.call(Trigger, "/can/estop", Trigger.Request()).success
    res = low.wait_result(5.0)
    assert res.stage == "aborted" and not hanging(ros, 10.0)
    time.sleep(0.6)
    res, _ = grasp(ros, "lower")                                  # goes on from there
    assert res.success, res.message
    time.sleep(1.0)
    assert hanging(ros), {k: round(v, 1) for k, v in ros.truth().items() if abs(v) >= 3}


def test_release_lets_the_arm_fall_and_init_keeps_the_zero(stack, ros):
    r0 = init(ros)
    run = Run(ros, "sim_truth")
    run.wait_stage("raise", min_t=2.5)                            # still in front of the table: nothing to fall on
    run.handle.cancel_goal_async()
    assert run.wait_result().stage == "canceled"
    assert abs(ros.truth()[AK[0]]) > 12.0, ros.truth()
    assert ros.call(Trigger, "/can/release", Trigger.Request()).success
    assert ros.wait(lambda: all(abs(ros.truth()[j]) < 10.0 for j in AK), 8.0), ros.truth()      # limp
    time.sleep(0.6)
    res, _ = grasp(ros, "lower")
    assert not res.success and "nothing to lower" in res.message, res.message
    time.sleep(1.0)
    r = init(ros)                                                 # the motors kept their power: so does the zero
    assert "measured motors none" in r.message and list(r.ak45_preset_deg) == list(r0.ak45_preset_deg), r.message


def test_lower_without_a_run_is_refused(stack, ros):
    init(ros)
    res, fb = grasp(ros, "lower")
    assert not res.success and res.stage == "aborted" and fb == [] and "nothing to lower" in res.message


# ------------------------------------------------------------------ put down somewhere else (jax_policy.place)
def cube_xy(ros):
    p = ros.msgs["cube"][-1].pose.position
    return np.array([p.x, p.y])


def test_place_puts_the_cube_on_the_chosen_cell(stack, ros):
    assert ros.call(SimReset, "/sim/reset", SimReset.Request(random_cube=False, x=-0.345, y=0.26, yaw_deg=0.0, seed=-1)).success
    time.sleep(3.5)
    init(ros)
    res, _ = grasp(ros, "place", dx=-0.06, dy=0.06)
    assert not res.success and "nothing held" in res.message, res.message
    assert grasp(ros, "sim_truth")[0].stage == "done"
    res, _ = grasp(ros, "place", dx=0.2, dy=0.0)
    assert not res.success and "out of reach" in res.message, res.message         # still held, nothing moved
    res, fb = grasp(ros, "place", dx=-0.02, dy=0.06)
    assert res.success and stages(fb) == ["place"], res.message
    time.sleep(1.0)
    assert np.linalg.norm(cube_xy(ros) - [-0.305, 0.32]) < 0.02, cube_xy(ros)
    assert abs(ros.cube_z() - CUBE_Z) < 0.005 and hanging(ros)
    assert grasp(ros, "sim_truth")[0].stage == "done"                             # and it can be picked up again there


# ------------------------------------------------------------------ another table height (jax_policy.table_shift)
@pytest.mark.parametrize("stack", [0.4425], indirect=True)
def test_grasp_and_lower_on_a_table_3_cm_higher(stack, ros):
    init(ros)
    z = CUBE_Z + 0.03
    assert abs(ros.cube_z() - z) < 0.003
    run = Run(ros, "sim_truth", table_d_m=0.4425)
    res = run.wait_result()
    assert res.success, res.message
    assert ros.cube_z() - z >= 0.06                               # the L pose is the chain's own: 15 - 3 cm over this table
    low, _ = grasp(ros, "lower")
    assert low.success, low.message
    time.sleep(1.0)
    assert hanging(ros) and abs(ros.cube_z() - z) < 0.01


def test_table_height_out_of_range_is_refused_before_moving(stack, ros):
    init(ros)
    for d in (0.42, 0.52):
        res = Run(ros, "sim_truth", table_d_m=d).wait_result()
        assert not res.success and "table height" in res.message, res.message
    assert max_motion_deg(ros, 0.5, AK) < 0.5


# ------------------------------------------------------------------ refused before moving
def test_vision_without_cube_aborts_before_moving(stack, ros):
    init(ros)
    before = ros.truth()
    res, fb = grasp(ros, "vision")
    assert not res.success and res.stage == "aborted" and "no cube" in res.message, res.message
    assert fb == []
    assert max_motion_deg(ros, 1.0, AK) < 0.5
    assert all(abs(ros.truth()[j] - before[j]) < 0.5 for j in AK)


def test_goal_before_init_aborts(stack, ros):
    res, fb = grasp(ros, "sim_truth")
    assert not res.success and res.stage == "aborted" and "armed" in res.message, res.message
    assert fb == []


def test_concurrent_goal_rejected(stack, ros):
    init(ros)
    first = Run(ros, "sim_truth")
    assert first.accepted
    first.wait_stage("raise")
    second = Run(ros, "sim_truth")
    assert not second.accepted
    first.handle.cancel_goal_async()
    assert first.wait_result().stage == "canceled"


# ------------------------------------------------------------------ stops while running
def commands_after(ros, t, settle=0.5):
    """Commands that arrived after monotonic time t (waits `settle` s for stragglers)."""
    time.sleep(settle)
    return [(d, round(a - t, 3)) for a, d, _ in list(ros.commands) if a > t]


def test_cancel_holds_pose(stack, ros):
    init(ros)
    run = Run(ros, "sim_truth")
    run.wait_stage("push")
    run.handle.cancel_goal_async()
    res = run.wait_result()
    assert not res.success and res.stage == "canceled", (res.stage, res.message)
    assert commands_after(ros, run.t_result) == []                # final review #1/#8
    assert max_motion_deg(ros, 1.0) < 1.0


def test_estop_aborts(stack, ros):
    init(ros)
    run = Run(ros, "sim_truth")
    assert run.accepted
    run.wait_stage("raise", min_t=1.0)
    assert ros.call(Trigger, "/can/estop", Trigger.Request()).success
    t_call = time.monotonic()
    res = run.wait_result(5.0)
    assert not res.success and res.stage == "aborted", (res.stage, res.message)
    assert run.t_result - t_call < 0.1, run.t_result - t_call
    assert commands_after(ros, run.t_result) == []


def test_device_node_lost_aborts(stack, ros):
    init(ros)
    run = Run(ros, "sim_truth")
    assert run.accepted
    run.wait_stage("raise", min_t=1.0)
    stack["finger_node"].kill()
    t_kill = time.monotonic()
    res = run.wait_result(5.0)
    assert not res.success and res.stage == "aborted" and "finger" in res.message, res.message
    assert run.t_result - t_kill < 0.6, run.t_result - t_kill
    assert commands_after(ros, run.t_result) == []


def test_failure_after_success_keeps_its_reason(stack, ros):
    """A goal that ends unsuccessfully after a successful one reports its own reason (rclpy forbids switching
    the logger severity at one call site; that raised and became 'internal error')."""
    init(ros)
    res, _ = grasp(ros, "sim_truth")
    assert res.stage == "done", res.message
    assert ros.call(SimReset, "/sim/reset", SimReset.Request(random_cube=False, x=-0.285, y=0.26, yaw_deg=0.0,
                                                             seed=-1)).success
    time.sleep(3.5)                                               # the limp arm settles after the power cycle
    init(ros)
    res2, _ = grasp(ros, "sim_truth", cancel_after_stage="raise")
    assert res2.stage == "canceled" and "internal error" not in res2.message, (res2.stage, res2.message)


def start_vision_relay(ros, valid):
    """/vision/cube from the sim truth (base_link, stamped with the truth stamp) at 30 Hz; valid=valid(truth msg).
    Returns the stop event and the thread."""
    from jax_robot.grasp_logic import doc_to_base
    pub = ros.node.create_publisher(CubeState, "/vision/cube", qos_profile_sensor_data)
    stop_relay = threading.Event()

    def relay():
        while not stop_relay.is_set():
            if ros.msgs["cube"]:
                c = ros.msgs["cube"][-1]
                p = c.pose.position
                m = CubeState()
                m.header.stamp, m.header.frame_id = c.header.stamp, "base_link"
                b = doc_to_base([p.x, p.y, p.z])
                m.position.x, m.position.y, m.position.z = (float(v) for v in b)
                q = c.pose.orientation
                m.yaw_deg = math.degrees(math.atan2(2 * (q.w * q.z + q.x * q.y), 1 - 2 * (q.y * q.y + q.z * q.z)))
                m.yaw_deg = (m.yaw_deg + 45.0) % 90.0 - 45.0
                m.valid = bool(valid(c))
                m.confidence = 1.0 if m.valid else 0.0
                pub.publish(m)
            time.sleep(1 / 30)

    th = threading.Thread(target=relay, daemon=True)
    th.start()
    return stop_relay, th


def test_vision_hidden_while_lifted_is_filled_from_the_hand(stack, ros):
    """Live demo 2026-11-27: the hand hides the cube marker during grasp and lift. Here /vision/cube is the sim
    truth (base_link), valid only while the cube is on the table (z < 0.765): once lifted every frame is
    valid=false. robot_service must fill the cube from the fingertip + latched offset, or the rise check stays 0
    and the chain ends 'no lift'."""
    stop_relay, th = start_vision_relay(ros, lambda c: c.pose.position.z < CUBE_Z + 0.005)
    try:
        init(ros)
        res, fb = grasp(ros, "vision")
        assert res.success and res.stage == "done", res.message
        assert json.loads(res.handover_state_json)["cube_rise_m"] >= 0.04
        assert ros.cube_z() - CUBE_Z >= 0.10                      # really held up at the L
        assert max(f.missing_steps for f in fb) == 0              # hidden steps were filled, not missing
    finally:
        stop_relay.set()
        th.join(1.0)


def test_vision_hidden_before_the_grip_latches_at_grip_onset(stack, ros):
    """Live demo 2026-11-27 (camera on the stand): the closing fingers hid the marker 0.12 s before the grip
    formed, so no gripped frame ever came, nothing was latched, rise stayed 0 and vision grasps failed 'no lift'
    8 of 9. Here /vision/cube (sim truth, camera still running) turns valid=false from the moment the feedback
    reaches stage 'grasp', before any pad touch: the grip forms 0.65-0.75 s later. robot_service must latch at grip
    onset from the last valid frame (the cube rests where it was last seen until the grip lifts it).
    Ruling (ledger): 'no missing steps after the grip' is checked on feedback arriving >= 0.3 s after the first
    grip on /finger/pressure; MuJoCo probe: the grip drops for 1-3 steps within 0.13 s of first forming at 3 of 4
    cells, then holds to done."""
    from jax_policy.grasp import TOUCH_N, digit_forces
    from jax_robot.grasp_logic import gripped
    hidden = {"run": None, "t": None}
    pressure = []                                # (monotonic arrival, force_n); reader only for this test
    pressure_sub = ros.node.create_subscription(
        Pressure, "/finger/pressure", lambda m: pressure.append((time.monotonic(), list(m.force_n))),
        QoSProfile(depth=50, reliability=ReliabilityPolicy.RELIABLE))

    def valid(_):                                # invalid from the first feedback past push (= 'grasp') on
        run = hidden["run"]
        if hidden["t"] is None and run is not None and any(f.stage not in ("raise", "settle", "push")
                                                           for f in list(run.fb)):
            hidden["t"] = time.monotonic()
        return hidden["t"] is None

    stop_relay, th = start_vision_relay(ros, valid)
    try:
        init(ros)
        run = Run(ros, "vision")
        assert run.accepted
        hidden["run"] = run
        res = run.wait_result()
        assert res.success and res.stage == "done", res.message
        assert json.loads(res.handover_state_json)["cube_rise_m"] >= 0.04
        assert ros.cube_z() - CUBE_Z >= 0.10                      # really held up at the L
        t_touch = next(t for t, f in list(pressure) if max(digit_forces(f)) >= TOUCH_N)
        t_grip = next(t for t, f in list(pressure) if gripped(f))
        assert hidden["t"] is not None and hidden["t"] < t_touch, (hidden["t"], t_touch)   # hidden before a touch
        assert max(f.missing_steps for f in run.fb) > 0           # really unseen between the hide and the grip
        after = [f.missing_steps for t, f in zip(run.fb_t, run.fb) if t >= t_grip + 0.3]
        assert after and max(after) == 0, after                   # filled from the hand after the grip
    finally:
        stop_relay.set()
        th.join(1.0)
        ros.node.destroy_subscription(pressure_sub)


def share_one_cpu(pid):
    """Pin every thread of process `pid` and a new busy loop to one CPU, so the process gets about half a core.
    Threads it starts later inherit the pin. Returns the busy loop (kill it)."""
    cpu = sorted(os.sched_getaffinity(0))[-1]
    for tid in os.listdir(f"/proc/{pid}/task"):
        os.sched_setaffinity(int(tid), {cpu})
    return subprocess.Popen([sys.executable, "-c", "while True: pass"],
                            preexec_fn=lambda: os.sched_setaffinity(0, {cpu}))


def test_sim_truth_grasp_runs_in_real_time_on_half_a_core(stack, ros):
    """The 60 Hz loop must keep chain time = wall time with CPU to spare. Here robot_service shares one CPU with a
    busy loop (about half a core), like a host busy with other processes (the full suite runs packages in
    parallel). dds-udp report 2026-11-27: under load the tick ran at 11.5-18.7 Hz (chain/wall 0.20-0.31), so
    grasps ran out of time, and device-lost detection, which runs in the tick, took 0.642 s."""
    init(ros)
    hog = share_one_cpu(stack["robot"].pid)
    try:
        n0 = len(ros.commands)
        run = Run(ros, "sim_truth")
        assert run.accepted
        res = run.wait_result(60.0)
    finally:
        hog.kill()
        hog.wait()
    fb_t, fb = list(run.fb_t), list(run.fb)
    ratio = (fb[-1].t - fb[0].t) / (fb_t[-1] - fb_t[0])
    t0 = fb_t[0]                                                  # first feedback: tick 1, stage raise
    raise_hz = sum(1 for a, d, _ in list(ros.commands)[n0:] if d == "ak45" and t0 <= a < t0 + 5.0) / 5.0
    assert ratio >= 0.95 and raise_hz >= 57.0, (round(ratio, 3), raise_hz, res.stage, res.message)
    assert res.success and res.stage == "done", res.message


def test_sigint_during_goal_exits(stack, ros):
    """Final review #5: Ctrl-C while a goal runs must not hang robot_service."""
    init(ros)
    run = Run(ros, "sim_truth")
    run.wait_stage("raise", min_t=0.5)
    p = stack["robot"]
    p.send_signal(signal.SIGINT)
    try:
        p.wait(timeout=5.0)
    except subprocess.TimeoutExpired:
        p.kill()
        p.wait()
        raise AssertionError("robot_service did not exit within 5 s of SIGINT during a goal")


def test_tracking_abort_holds_measured_ak45(stack, ros):
    """User decision 2026-11-27 (item 7): on a tracking abort robot_service sends ONE /ak45/command with the
    measured AK45 angles, then nothing. ak45_node is replaced by a fake that accepts every command and reports
    the elbow 15 deg away from what was sent once the goal runs (SimFault cannot stall a motor)."""
    from jax_interfaces.msg import CommandResult
    init(ros)
    stop(stack["ak45_node"])
    rel = QoSProfile(depth=50, reliability=ReliabilityPolicy.RELIABLE)
    state_pub = ros.node.create_publisher(JointState, "/ak45/state", rel)
    result_pub = ros.node.create_publisher(CommandResult, "/ak45/command_result", rel)
    ros.node.create_subscription(JointState, "/ak45/command", lambda m: result_pub.publish(
        CommandResult(header=m.header, target="ak45", accepted=True, sent_id=[1, 2, 3, 4], reason="")), rel)
    lag = {"on": False}
    measured = [0.0, 0.0, 0.0, 0.0]
    stop_fake = threading.Event()

    def fake_state():
        while not stop_fake.is_set():
            q = list(measured)
            if lag["on"]:
                q[3] = math.radians(15.0)
            state_pub.publish(JointState(name=AK, position=q))
            time.sleep(0.02)
    th = threading.Thread(target=fake_state, daemon=True)
    th.start()
    try:
        time.sleep(1.0)
        run = Run(ros, "sim_truth")
        assert run.accepted
        run.wait_stage("raise")
        lag["on"] = True
        res = run.wait_result(5.0)
        assert res.stage == "aborted" and "AK45 4 tracking" in res.message, (res.stage, res.message)
        time.sleep(0.5)
        ak = [(a, m) for a, d, m in list(ros.commands) if d == "ak45"]
        last_t, last = ak[-1]
        assert list(last.name) == AK
        assert last.position[3] == pytest.approx(math.radians(15.0)) and list(last.position[:3]) == [0.0] * 3
        assert commands_after(ros, last_t, settle=0.0) == []
        assert not any(d != "ak45" and a > last_t for a, d, _ in list(ros.commands))
    finally:
        stop_fake.set()
        th.join(1.0)
