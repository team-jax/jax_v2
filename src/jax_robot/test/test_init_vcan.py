"""init_service against the simulator + can_node + device nodes + robot_state_publisher on vcan0 (plan 3 Task 2)."""
import math
import os
import signal
import subprocess
import threading
import time

import pytest
import rclpy
from ament_index_python.packages import get_package_prefix
from diagnostic_msgs.msg import DiagnosticArray
from rclpy.executors import SingleThreadedExecutor
from rclpy.qos import DurabilityPolicy, QoSProfile, ReliabilityPolicy, qos_profile_sensor_data
from sensor_msgs.msg import JointState
from std_msgs.msg import Float64MultiArray

from jax_interfaces.msg import Ak45Feedback, CommandResult
from jax_interfaces.srv import Init, SimFault, SimReset
from std_srvs.srv import Trigger

IFACE = "vcan0"
AK = ["shoulder_pitch_to_shoulder_roll", "shoulder_roll_to_shoulder_yaw", "shoulder_yaw_to_upper_arm",
      "upper_arm_to_under_arm"]
ELBOW = AK[3]

pytestmark = pytest.mark.skipif(not os.path.exists(f"/sys/class/net/{IFACE}"), reason="vcan0 not present")


def exe(pkg, name):
    return os.path.join(get_package_prefix(pkg), "lib", pkg, name)


class Ros:
    def __init__(self):
        rclpy.init()
        self.node = rclpy.create_node("test_init_client")
        rel = QoSProfile(depth=50, reliability=ReliabilityPolicy.RELIABLE)
        self.msgs = {"status": [], "truth": [], "feedback": [], "result": [], "can": []}
        self.node.create_subscription(DiagnosticArray, "/sim/status", self.msgs["status"].append, rel)
        self.node.create_subscription(DiagnosticArray, "/can/status", self.msgs["can"].append, rel)
        self.node.create_subscription(JointState, "/sim/truth/joint_states", self.msgs["truth"].append, rel)
        self.node.create_subscription(Ak45Feedback, "/can/ak45/feedback", self.msgs["feedback"].append,
                                      qos_profile_sensor_data)
        self.node.create_subscription(CommandResult, "/ak45/command_result", self.msgs["result"].append, rel)
        self.ak45 = self.node.create_publisher(JointState, "/ak45/command", rel)
        self.ex = SingleThreadedExecutor()
        self.ex.add_node(self.node)
        threading.Thread(target=self.ex.spin, daemon=True).start()

    def wait(self, cond, timeout):
        end = time.monotonic() + timeout
        while time.monotonic() < end:
            if cond():
                return True
            time.sleep(0.02)
        return False

    def call(self, typ, name, req, timeout=20.0):
        c = self.node.create_client(typ, name)
        assert c.wait_for_service(timeout_sec=15.0), name
        f = c.call_async(req)
        assert self.wait(f.done, timeout), name
        return f.result()

    def offsets(self):
        self.msgs["status"].clear()
        assert self.wait(lambda: len(self.msgs["status"]) > 0, 10.0)
        kv = {v.key: v.value for v in self.msgs["status"][-1].status[0].values}
        return [float(kv[f"ak45_{i}_offset_deg"]) for i in (1, 2, 3, 4)]

    def truth_deg(self, joint):
        m = self.msgs["truth"][-1]
        return math.degrees(m.position[list(m.name).index(joint)])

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


def start_devices(procs, device_args=None):
    """ak45/finger/servo nodes; device_args: node -> extra argv."""
    for n in ("ak45_node", "finger_node", "servo_node"):
        procs.append(subprocess.Popen([exe("jax_devices", n)] + list((device_args or {}).get(n, []))))


def start_stack(ros, device_args=None, devices=True):
    """Simulator first (up and publishing), then the stack processes all at once."""
    for v in ros.msgs.values():
        v.clear()
    procs = [subprocess.Popen([exe("jax_sim", "sim_node"), "--ros-args", "-p", "seed:=1", "-p", f"can_interface:={IFACE}"])]
    try:
        assert ros.wait(lambda: len(ros.msgs["status"]) > 0, 20.0)
        procs.append(subprocess.Popen([exe("jax_can", "can_node"), "--ros-args", "-p", f"can_interface:={IFACE}"]))
        if devices:
            start_devices(procs, device_args)
        procs.append(subprocess.Popen(["ros2", "launch", "jax_description", "description.launch.py"]))
        procs.append(subprocess.Popen([exe("jax_robot", "init_service")]))
    except BaseException:
        stop_all(procs)
        raise
    return procs


def stop_all(procs):
    for p in reversed(procs):
        stop(p)


@pytest.fixture
def stack(ros):
    procs = start_stack(ros)
    assert ros.wait(lambda: len(ros.msgs["feedback"]) > 0, 10.0)
    yield procs
    stop_all(procs)


def can_armed(ros):
    """can_node's own answer from a fresh /can/status (2 Hz)."""
    ros.msgs["can"].clear()
    assert ros.wait(lambda: len(ros.msgs["can"]) > 0, 5.0), "no /can/status"
    return {v.key: v.value for v in ros.msgs["can"][-1].status[0].values}["armed"] == "true"


def init(ros, skip=False):
    return ros.call(Init, "/init", Init.Request(skip_table_check=skip))


def send_elbow(ros, deg):
    assert ros.wait(lambda: ros.ak45.get_subscription_count() > 0, 5.0)
    m = JointState()
    m.header.stamp = ros.node.get_clock().now().to_msg()
    m.name, m.position = [ELBOW], [math.radians(deg)]
    ros.ak45.publish(m)
    key = (m.header.stamp.sec, m.header.stamp.nanosec)
    assert ros.wait(lambda: any((r.header.stamp.sec, r.header.stamp.nanosec) == key and list(r.sent_id) == [4]
                                for r in list(ros.msgs["result"])), 2.0)


def test_init_from_power_on(stack, ros):
    off = ros.offsets()
    r = init(ros)
    assert r.success, r.message
    assert all(abs(a - b) < 0.15 for a, b in zip(r.ak45_preset_deg, off)), (list(r.ak45_preset_deg), off)
    assert abs(r.table_d_m - 0.4725) < 0.005, r.table_d_m
    assert ros.wait(lambda: all(ros.msgs["feedback"][-1].commandable), 2.0)
    t0 = time.monotonic()
    while time.monotonic() - t0 < 2.0:
        assert all(abs(ros.truth_deg(j)) < 1.0 for j in AK), [ros.truth_deg(j) for j in AK]
        time.sleep(0.1)


def test_init_refuses_motor_error(stack, ros):
    assert ros.call(SimFault, "/sim/fault", SimFault.Request(motor_id=2, kind="error", value=7.0)).success
    time.sleep(0.3)
    r = init(ros)
    assert not r.success and "motor 2" in r.message, r.message
    time.sleep(0.3)
    assert not any(ros.msgs["feedback"][-1].commandable)


def test_reinit_keeps_presets_without_reboot(stack, ros):
    r1 = init(ros)
    assert r1.success, r1.message
    send_elbow(ros, 20.0)
    assert ros.wait(lambda: abs(ros.truth_deg(ELBOW) - 20.0) < 0.5, 3.0)
    wait_still(ros)                                           # a re-init needs a still arm (final review #2)
    r2 = init(ros)
    assert r2.success, r2.message
    assert list(r2.ak45_preset_deg) == list(r1.ak45_preset_deg)
    time.sleep(1.0)
    assert abs(ros.truth_deg(ELBOW) - 20.0) < 0.5, ros.truth_deg(ELBOW)


def send_ak(ros, joint, deg, motor):
    m = JointState()
    m.header.stamp = ros.node.get_clock().now().to_msg()
    m.name, m.position = [joint], [math.radians(deg)]
    ros.ak45.publish(m)
    key = (m.header.stamp.sec, m.header.stamp.nanosec)
    assert ros.wait(lambda: any((r.header.stamp.sec, r.header.stamp.nanosec) == key and list(r.sent_id) == [motor]
                                for r in list(ros.msgs["result"])), 2.0)


def test_init_of_a_hanging_arm_measures_the_zero_again(stack, ros):
    """User 2026-11-30: every Init takes the hanging pose as the new 0; before, only a restart of the stack did."""
    r1 = init(ros, skip=True)
    assert r1.success, r1.message
    send_ak(ros, AK[2], 4.0, 3)                               # AK45_3 (vertical axis: nothing turns it back) 4 deg off
    assert ros.wait(lambda: abs(ros.truth_deg(AK[2]) - 4.0) < 0.5, 3.0)
    wait_still(ros)
    r2 = init(ros, skip=True)
    assert r2.success and "measured motors [1, 2, 3, 4]" in r2.message, r2.message
    moved = [b - a for a, b in zip(r1.ak45_preset_deg, r2.ak45_preset_deg)]
    assert abs(moved[2] - ros.truth_deg(AK[2])) < 0.5 and 2.0 < moved[2] < 6.0, (moved, ros.truth_deg(AK[2]))
    assert can_armed(ros) and all(ros.msgs["feedback"][-1].commandable)
    before = ros.truth_deg(AK[2])
    time.sleep(1.0)
    assert abs(ros.truth_deg(AK[2]) - before) < 0.5           # and holds it there


def test_init_after_release_takes_the_pose_the_arm_was_put_in(stack, ros):
    r1 = init(ros, skip=True)
    send_ak(ros, AK[2], 12.0, 3)
    assert ros.wait(lambda: abs(ros.truth_deg(AK[2]) - 12.0) < 0.5, 3.0)
    assert ros.call(Trigger, "/can/release", Trigger.Request()).success
    time.sleep(1.0)
    wait_still(ros)
    r2 = init(ros, skip=True)
    assert r2.success and "measured motors [1, 2, 3, 4]" in r2.message, r2.message
    assert abs(r2.ak45_preset_deg[2] - r1.ak45_preset_deg[2] - ros.truth_deg(AK[2])) < 0.5, (r2.message, ros.truth_deg(AK[2]))


def test_init_publishes_the_zeros_it_set(stack, ros):
    """robot_service drops the calibration when they moved."""
    r = init(ros, skip=True)
    got = []
    s = ros.node.create_subscription(Float64MultiArray, "/init/ak45_preset_deg", got.append,
                                     QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL))
    try:
        assert ros.wait(lambda: bool(got), 5.0)
        assert list(got[-1].data) == list(r.ak45_preset_deg)
    finally:
        ros.node.destroy_subscription(s)


def test_reinit_with_the_arm_up_leaves_the_servos(stack, ros):
    """Init also clears a STOP; with the arm up over the table the hand must not jump to its start pose."""
    assert init(ros).success
    send_elbow(ros, 20.0)
    assert ros.wait(lambda: abs(ros.truth_deg(ELBOW) - 20.0) < 0.5, 3.0)
    wait_still(ros)
    r = init(ros)
    assert r.success and "the arm is up" in r.message, r.message


def test_reinit_after_reset_measures(stack, ros):
    assert init(ros).success
    assert ros.call(SimReset, "/sim/reset", SimReset.Request(random_cube=True, seed=-1)).success
    time.sleep(1.5)
    off = ros.offsets()
    r = init(ros)
    assert r.success, r.message
    assert all(abs(a - b) < 0.15 for a, b in zip(r.ak45_preset_deg, off)), (list(r.ak45_preset_deg), off)
    assert ros.wait(lambda: all(ros.msgs["feedback"][-1].commandable), 2.0)


def test_skip_table_check(stack, ros):
    r = init(ros, skip=True)
    assert r.success and math.isnan(r.table_d_m), r.message


def test_skip_servos_arms_and_holds_the_arm_without_one_servo_frame(stack, ros):
    """skip_servos (servo calibration): the arm gets its hold, no servo (0x005) frame goes out; the normal /init after it
    sends all ten."""
    import can
    bus = can.Bus(interface="socketcan", channel=IFACE, can_filters=[{"can_id": 5, "can_mask": 0x7FF, "extended": False}])

    def servo_frames(sec):
        out, end = [], time.monotonic() + sec
        while time.monotonic() < end:
            m = bus.recv(0.1)
            if m is not None:
                out.append(m.data[0])
        return out
    try:
        r = ros.call(Init, "/init", Init.Request(skip_table_check=True, skip_servos=True))
        assert r.success and "servos not moved" in r.message, r.message
        assert servo_frames(1.0) == []
        assert can_armed(ros) and all(ros.msgs["feedback"][-1].commandable)
        assert all(abs(ros.truth_deg(j)) < 1.0 for j in AK)
        wait_still(ros)
        assert init(ros, skip=True).success
        assert sorted(set(servo_frames(1.0))) == list(range(10))
    finally:
        bus.shutdown()


DEPTH_TOPIC = "/camera/camera/aligned_depth_to_color/image_raw"
INFO_TOPIC = "/camera/camera/color/camera_info"
IDLE_TOPICS = ["/can/status", "/tf_static"]
INIT_TOPICS = {DEPTH_TOPIC, INFO_TOPIC, "/tf", "/can/ak45/feedback", "/ak45/command_result", "/finger/command_result",
               "/servo/command_result"}


def init_service_topics(ros):
    """Topics init_service subscribes to, as this node's graph sees them (None before discovery)."""
    try:
        return sorted(t for t, _ in ros.node.get_subscriber_names_and_types_by_node("init_service", "/"))
    except Exception:
        return None


def test_idle_init_service_listens_to_can_status_and_static_tf_only(stack, ros):
    """dds-udp report 2026-11-27: idle init_service took 50-60 % CPU. Every input but /can/status (2 Hz) and
    /tf_static (latched, kept from the start so the camera pose is known at /init) is used only inside /init: camera
    depth image + camera_info (30 Hz), AK45 feedback (50 Hz), command results (180 Hz while robot_service runs),
    /tf (30 Hz with joint_state_merger). They are subscribed only while /init runs."""
    c = ros.node.create_client(Init, "/init")
    assert c.wait_for_service(timeout_sec=15.0)
    time.sleep(2.0)                                       # init_service's endpoints reach this node's graph
    assert init_service_topics(ros) == IDLE_TOPICS, init_service_topics(ros)
    seen = set()
    f = c.call_async(Init.Request(skip_table_check=False))
    assert ros.wait(lambda: seen.update(init_service_topics(ros) or []) or f.done(), 20.0), "/init reply"
    r = f.result()
    assert r.success and abs(r.table_d_m - 0.4725) < 0.005, (r.message, r.table_d_m)
    assert INIT_TOPICS <= seen, sorted(INIT_TOPICS - seen)
    assert ros.wait(lambda: init_service_topics(ros) == IDLE_TOPICS, 3.0), init_service_topics(ros)


# ---------------------------------------------------------------- final-review fixes
def wait_still(ros, seconds=0.5, timeout=5.0):
    """Wait until every AK45 reports |ERPM| < 100 for `seconds`."""
    end, since = time.monotonic() + timeout, None
    while time.monotonic() < end:
        fb = ros.msgs["feedback"][-1]
        if all(abs(v) < 100 for v in fb.speed_erpm):
            since = since or time.monotonic()
            if time.monotonic() - since >= seconds:
                return
        else:
            since = None
        time.sleep(0.02)
    raise AssertionError("arm never settled")


def test_reinit_after_reboot_during_estop_measures(stack, ros):
    """Final review #1: e-stop, then the AK45s reboot (power cycle), then /init must re-measure."""
    assert init(ros).success
    assert ros.call(Trigger, "/can/estop", Trigger.Request()).success
    assert ros.call(SimReset, "/sim/reset", SimReset.Request(random_cube=True, seed=-1)).success
    time.sleep(1.5)
    off = ros.offsets()
    r = init(ros)
    assert r.success, r.message
    assert all(abs(a - b) < 0.15 for a, b in zip(r.ak45_preset_deg, off)), (list(r.ak45_preset_deg), off)


def test_reinit_while_moving_rejected(stack, ros):
    """Final review #2: a re-init that keeps every preset still needs a still arm."""
    r1 = init(ros)
    assert r1.success, r1.message
    send_elbow(ros, 40.0)                                     # ~1 s of motion
    r2 = init(ros)
    assert not r2.success and "moving" in r2.message, r2.message


def test_concurrent_init_rejected(stack, ros):
    """Final review #3: a second /init while one is running is refused, not interleaved."""
    c = ros.node.create_client(Init, "/init")
    assert c.wait_for_service(timeout_sec=10.0)
    f1 = c.call_async(Init.Request(skip_table_check=True))
    time.sleep(0.2)
    f2 = c.call_async(Init.Request(skip_table_check=True))
    assert ros.wait(lambda: f1.done() and f2.done(), 20.0)
    r1, r2 = f1.result(), f2.result()
    assert r1.success, r1.message
    assert not r2.success and "already running" in r2.message, r2.message


# ---------------------------------------------------------------- device nodes still discovering can_node
def ak45_result(ros, deg):
    """Send an elbow command to ak45_node and return its CommandResult."""
    assert ros.wait(lambda: ros.ak45.get_subscription_count() > 0, 5.0)
    m = JointState()
    m.header.stamp = ros.node.get_clock().now().to_msg()
    m.name, m.position = [ELBOW], [math.radians(deg)]
    ros.ak45.publish(m)
    key = (m.header.stamp.sec, m.header.stamp.nanosec)
    found = []
    assert ros.wait(lambda: bool(found.extend(r for r in list(ros.msgs["result"])
                                              if (r.header.stamp.sec, r.header.stamp.nanosec) == key) or found), 2.0)
    return found[0]


def test_init_right_after_start_succeeds_or_refuses_before_arming(ros):
    """/init called as soon as the stack is launched, before anything was discovered; the device nodes (Python,
    slow to start) come up last. Before: a device node could still be discovering can_node after /can/arm and
    rejected init's hold command with 'can_node not connected' (init failed after arming)."""
    procs = start_stack(ros, devices=False)
    try:
        c = ros.node.create_client(Init, "/init")
        assert c.wait_for_service(timeout_sec=15.0)
        f = c.call_async(Init.Request(skip_table_check=True))
        start_devices(procs)
        assert ros.wait(f.done, 30.0), "/init reply"
        r = f.result()
        armed = can_armed(ros)
        assert r.success or not armed, f"failed after arming: {r.message}"
        assert armed == r.success, (r.success, armed, r.message)
    finally:
        stop_all(procs)


def test_init_refused_before_arming_when_a_device_node_never_reaches_can_node(ros):
    """servo_node's /can/servo/command is remapped away from can_node, so it rejects every command with
    'can_node not connected'. /init must refuse with that reason before set_preset and /can/arm."""
    procs = start_stack(ros, {"servo_node": ["--ros-args", "-r", "/can/servo/command:=/can/servo/command_nowhere"]})
    try:
        assert ros.wait(lambda: len(ros.msgs["feedback"]) > 0, 10.0)
        r = init(ros, skip=True)
        assert not r.success and "servo" in r.message and "not connected" in r.message, r.message
        assert not can_armed(ros), f"refused only after arming: {r.message}"
        r2 = ak45_result(ros, 10.0)                       # nothing changed: ak45_node still has no preset
        assert not r2.accepted and "no preset" in r2.reason, r2.reason
    finally:
        stop_all(procs)
