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
from rclpy.qos import QoSProfile, ReliabilityPolicy, qos_profile_sensor_data
from sensor_msgs.msg import JointState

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
        self.msgs = {"status": [], "truth": [], "feedback": [], "result": []}
        self.node.create_subscription(DiagnosticArray, "/sim/status", self.msgs["status"].append, rel)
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


@pytest.fixture
def stack(ros):
    for v in ros.msgs.values():
        v.clear()
    procs = [subprocess.Popen([exe("jax_sim", "sim_node"), "--ros-args", "-p", "seed:=1", "-p", f"can_interface:={IFACE}"])]
    assert ros.wait(lambda: len(ros.msgs["status"]) > 0, 20.0)
    procs.append(subprocess.Popen([exe("jax_can", "can_node"), "--ros-args", "-p", f"can_interface:={IFACE}"]))
    for n in ("ak45_node", "finger_node", "servo_node"):
        procs.append(subprocess.Popen([exe("jax_devices", n)]))
    procs.append(subprocess.Popen(["ros2", "launch", "jax_description", "description.launch.py"]))
    procs.append(subprocess.Popen([exe("jax_robot", "init_service")]))
    assert ros.wait(lambda: len(ros.msgs["feedback"]) > 0, 10.0)
    yield procs
    for p in reversed(procs):
        stop(p)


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
