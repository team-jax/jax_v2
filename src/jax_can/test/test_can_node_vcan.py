"""can_node on vcan0 with a fake AK45 (python-can). Needs vcan0 (scripts/test.sh creates it).

Covers docs/superpowers/plans/2026-11-26-01-foundation-can-node.md Task 5, tests 1-11.
"""
import math
import os
import signal
import struct
import subprocess
import threading
import time

import can
import pytest
import rclpy
from ament_index_python.packages import get_package_prefix
from rclpy.executors import SingleThreadedExecutor
from rclpy.qos import QoSProfile, ReliabilityPolicy, qos_profile_sensor_data
from std_srvs.srv import Trigger

from jax_interfaces.msg import Ak45Feedback, CommandResult, MotorCommand, PressureRaw

IFACE = "vcan0"
CAN_NODE = os.path.join(get_package_prefix("jax_can"), "lib", "jax_can", "can_node")
ALLOWED_TX = {(i, True) for i in (0x401, 0x402, 0x403, 0x404)} | {(0x005, False)}
ALLOWED_BUS = ALLOWED_TX | {(0x2900 | i, True) for i in (1, 2, 3, 4)} | {(0x006, False)}

pytestmark = pytest.mark.skipif(not os.path.exists(f"/sys/class/net/{IFACE}"), reason="vcan0 not present")


def ak45_bytes(deg):
    return struct.pack(">i", round(deg * 10000))


class Recorder:
    """Every frame seen on the bus, with receive time."""

    def __init__(self):
        self.bus = can.Bus(interface="socketcan", channel=IFACE)
        self.frames = []
        self.lock = threading.Lock()
        self.running = True
        self.thread = threading.Thread(target=self._run, daemon=True)
        self.thread.start()

    def _run(self):
        while self.running:
            m = self.bus.recv(0.1)
            if m is not None and not m.is_error_frame:
                with self.lock:
                    self.frames.append((time.monotonic(), m.arbitration_id, m.is_extended_id, bytes(m.data)))

    def between(self, t0, t1, arb_id, ext=True):
        with self.lock:
            return [d for (t, i, e, d) in self.frames if t0 <= t < t1 and i == arb_id and e == ext]

    def close(self):
        self.running = False
        self.thread.join()
        self.bus.shutdown()


class FakeAk45:
    """50 Hz feedback for motors 1-4, position = id * 10 deg, 30 C, no error."""

    def __init__(self):
        self.bus = can.Bus(interface="socketcan", channel=IFACE)
        self.active = {1, 2, 3, 4}
        self.error = {1: 0, 2: 0, 3: 0, 4: 0}
        self.running = True
        self.thread = threading.Thread(target=self._run, daemon=True)
        self.thread.start()

    def _run(self):
        while self.running:
            for i in sorted(self.active):
                data = struct.pack(">hhhbB", i * 100, 0, 0, 30, self.error[i])
                self.bus.send(can.Message(arbitration_id=0x2900 | i, is_extended_id=True, data=data))
            time.sleep(0.02)

    def stop(self, i):
        self.active.discard(i)

    def start(self, i):
        self.active.add(i)

    def stop_all(self):
        self.active = set()

    def start_all(self):
        self.active = {1, 2, 3, 4}

    def close(self):
        self.running = False
        self.thread.join()
        self.bus.shutdown()


class Ros:
    def __init__(self):
        rclpy.init()
        self.node = rclpy.create_node("test_can_node_client")
        rel = QoSProfile(depth=10, reliability=ReliabilityPolicy.RELIABLE)
        self.pub = {
            "ak45": self.node.create_publisher(MotorCommand, "/can/ak45/command", rel),
            "servo": self.node.create_publisher(MotorCommand, "/can/servo/command", rel),
        }
        self.results = []
        self.feedback = []
        self.pressure = []
        self.node.create_subscription(CommandResult, "/can/command_result", self.results.append, rel)
        self.node.create_subscription(Ak45Feedback, "/can/ak45/feedback", self.feedback.append, qos_profile_sensor_data)
        self.node.create_subscription(PressureRaw, "/can/pressure_raw", self.pressure.append, rel)
        self.arm_cli = self.node.create_client(Trigger, "/can/arm")
        self.estop_cli = self.node.create_client(Trigger, "/can/estop")
        self.release_cli = self.node.create_client(Trigger, "/can/release")
        self.executor = SingleThreadedExecutor()
        self.executor.add_node(self.node)
        self.spin = threading.Thread(target=self.executor.spin, daemon=True)
        self.spin.start()

    def wait_for(self, cond, timeout):
        end = time.monotonic() + timeout
        while time.monotonic() < end:
            if cond():
                return True
            time.sleep(0.01)
        return False

    def cmd(self, target, ids, degs):
        """Publish a MotorCommand and return its CommandResult (matched by header.stamp)."""
        pub = self.pub[target]
        assert self.wait_for(lambda: pub.get_subscription_count() > 0, 5.0), "can_node not subscribed"
        m = MotorCommand()
        m.header.stamp = self.node.get_clock().now().to_msg()
        m.id = list(ids)
        m.angle_deg = [float(d) for d in degs]
        pub.publish(m)
        key = (m.header.stamp.sec, m.header.stamp.nanosec)
        found = []

        def match():
            found[:] = [r for r in list(self.results) if (r.header.stamp.sec, r.header.stamp.nanosec) == key]
            return bool(found)

        assert self.wait_for(match, 3.0), f"no CommandResult for {target} {ids} {degs}"
        assert found[0].target == target
        return found[0]

    def call(self, cli):
        assert cli.wait_for_service(timeout_sec=5.0)
        fut = cli.call_async(Trigger.Request())
        assert self.wait_for(fut.done, 3.0)
        return fut.result()

    def close(self):
        self.executor.shutdown()
        self.node.destroy_node()
        rclpy.shutdown()
        self.spin.join(timeout=2.0)


@pytest.fixture(scope="module")
def recorder():
    r = Recorder()
    yield r
    r.close()


@pytest.fixture(scope="module")
def fake():
    f = FakeAk45()
    yield f
    f.close()


@pytest.fixture(scope="module")
def ros():
    r = Ros()
    yield r
    r.close()


def start_node(iface=IFACE):
    return subprocess.Popen([CAN_NODE, "--ros-args", "-p", f"can_interface:={iface}"],
                            stdout=subprocess.PIPE, stderr=subprocess.STDOUT)


@pytest.fixture
def node(fake, ros, recorder):
    fake.start_all()
    p = start_node()
    ros.feedback.clear()
    assert ros.wait_for(lambda: len(ros.feedback) > 0, 10.0), "no /can/ak45/feedback from can_node"
    yield p
    if p.poll() is None:
        p.send_signal(signal.SIGINT)
        p.wait(timeout=5)


def test_no_motion_before_arm(node, ros, recorder):
    t0 = time.monotonic()
    r = ros.cmd("ak45", [1], [10.0])
    assert r.accepted is True
    assert list(r.sent_id) == []
    assert "NotArmed" in r.reason
    time.sleep(0.5)
    assert recorder.between(t0, time.monotonic(), 0x401) == []


def test_feedback_published(node, ros):
    m = ros.feedback[-1]
    assert list(m.id) == [1, 2, 3, 4]
    for got, want in zip(m.position_deg, [10.0, 20.0, 30.0, 40.0]):
        assert abs(got - want) < 0.05
    assert all(a < 0.1 for a in m.age_s)


def test_arm_then_command_and_resend(node, ros, recorder):
    assert ros.call(ros.arm_cli).success
    t0 = time.monotonic()
    r = ros.cmd("ak45", [1], [10.0])
    assert list(r.sent_id) == [1]
    time.sleep(1.0)
    frames = recorder.between(t0, t0 + 1.0, 0x401)
    assert 8 <= len(frames) <= 13, len(frames)
    assert all(d == bytes.fromhex("000186A0") for d in frames)


def test_servo_command(node, ros, recorder):
    assert ros.call(ros.arm_cli).success
    t0 = time.monotonic()
    r = ros.cmd("servo", [3], [80.0])
    assert list(r.sent_id) == [3]
    time.sleep(0.2)
    assert recorder.between(t0, time.monotonic(), 0x005, ext=False) == [bytes.fromhex("030320")]


@pytest.mark.parametrize("ids,degs", [
    ([1, 5], [1.0, 1.0]),      # unknown id
    ([1, 1], [1.0, 2.0]),      # duplicate id
    ([1, 2], [1.0]),           # length mismatch
    ([1], [400.0]),            # out of range (no clamping)
    ([1], [math.nan]),         # not finite
])
def test_whole_message_rejected(node, ros, recorder, ids, degs):
    assert ros.call(ros.arm_cli).success
    assert list(ros.cmd("ak45", [1], [1.5]).sent_id) == [1]
    t0 = time.monotonic()
    r = ros.cmd("ak45", ids, degs)
    assert r.accepted is False
    assert list(r.sent_id) == []
    time.sleep(0.3)
    frames = recorder.between(t0, time.monotonic(), 0x401)
    assert frames, "hold resend of the previous target should continue"
    assert all(d == ak45_bytes(1.5) for d in frames)


def test_estop_holds_last_target(node, ros, recorder):
    assert ros.call(ros.arm_cli).success
    assert list(ros.cmd("ak45", [1], [10.0]).sent_id) == [1]
    assert ros.call(ros.estop_cli).success
    t0 = time.monotonic()
    r = ros.cmd("ak45", [1], [20.0])
    assert list(r.sent_id) == []
    assert "EStop" in r.reason
    rs = ros.cmd("servo", [3], [80.0])
    assert list(rs.sent_id) == []
    time.sleep(1.0)
    frames = recorder.between(t0, t0 + 1.0, 0x401)
    assert len(frames) >= 8
    assert all(d == bytes.fromhex("000186A0") for d in frames)
    assert recorder.between(t0, t0 + 1.0, 0x005, ext=False) == []


def test_release_stops_the_resend_and_disarms(node, ros, recorder):
    """The motors let go: no AK45 frame goes out any more, also not after a new /can/arm (no old target comes back)."""
    assert ros.call(ros.arm_cli).success
    assert list(ros.cmd("ak45", [1], [10.0]).sent_id) == [1]
    assert ros.call(ros.estop_cli).success
    assert ros.call(ros.release_cli).success
    time.sleep(0.1)
    t0 = time.monotonic()
    r = ros.cmd("ak45", [1], [20.0])
    assert list(r.sent_id) == [] and "Released" in r.reason
    time.sleep(0.5)
    assert recorder.between(t0, time.monotonic(), 0x401) == []
    assert ros.call(ros.arm_cli).success
    t1 = time.monotonic()
    time.sleep(0.5)
    assert recorder.between(t1, time.monotonic(), 0x401) == []


def test_feedback_loss_stops_resend_and_needs_rearm(node, ros, recorder, fake):
    assert ros.call(ros.arm_cli).success
    assert list(ros.cmd("ak45", [1], [10.0]).sent_id) == [1]
    fake.stop(1)
    time.sleep(0.4)
    t0 = time.monotonic()
    time.sleep(0.5)
    assert recorder.between(t0, time.monotonic(), 0x401) == []
    fake.start(1)
    time.sleep(0.1)
    t1 = time.monotonic()
    time.sleep(0.5)
    assert recorder.between(t1, time.monotonic(), 0x401) == []
    ros.feedback.clear()
    assert ros.wait_for(lambda: len(ros.feedback) > 0, 2.0)
    assert ros.feedback[-1].commandable[0] is False
    assert ros.feedback[-1].commandable[1] is True


def test_motor_error_then_clear_needs_rearm(node, ros, recorder, fake):
    assert ros.call(ros.arm_cli).success
    assert list(ros.cmd("ak45", [1], [10.0]).sent_id) == [1]
    fake.error[1] = 7  # stall
    time.sleep(0.3)
    fake.error[1] = 0
    time.sleep(0.1)
    t0 = time.monotonic()
    time.sleep(0.5)
    assert recorder.between(t0, time.monotonic(), 0x401) == [], "old target resent after error cleared"
    assert ros.call(ros.arm_cli).success
    t1 = time.monotonic()
    time.sleep(0.3)
    assert recorder.between(t1, time.monotonic(), 0x401) == [], "re-arm must not resurrect the dropped target"


def test_pressure_raw(node, ros):
    ros.pressure.clear()
    with can.Bus(interface="socketcan", channel=IFACE) as b:
        b.send(can.Message(arbitration_id=0x006, is_extended_id=False, data=bytes([1, 2, 3, 4, 5, 6])))
    assert ros.wait_for(lambda: len(ros.pressure) > 0, 2.0)
    assert list(ros.pressure[-1].data) == [1, 2, 3, 4, 5, 6]


def test_second_instance_exits(node):
    second = start_node()
    assert second.wait(timeout=5) == 1
    missing = start_node("nocan9")
    assert missing.wait(timeout=5) == 1


def test_second_instance_exits_even_if_lock_file_removed(node):
    # Each container has its own /tmp, so a lock file cannot stop a second can_node in
    # another container; removing the file simulates that.
    for f in os.listdir("/tmp"):
        if f.startswith("jax_can_"):
            os.remove(os.path.join("/tmp", f))
    second = start_node()
    try:
        assert second.wait(timeout=5) == 1
    finally:
        if second.poll() is None:
            second.kill()
            second.wait()


def test_down_interface_exits():
    subprocess.run(["ip", "link", "del", "vcan9"], stderr=subprocess.DEVNULL)
    subprocess.run(["ip", "link", "add", "dev", "vcan9", "type", "vcan"], check=True)  # left down
    try:
        p = start_node("vcan9")
        assert p.wait(timeout=5) == 1
    finally:
        subprocess.run(["ip", "link", "del", "vcan9"])


def test_sigint_exits_when_bus_silent(node, fake):
    fake.stop_all()
    time.sleep(0.3)
    t = time.monotonic()
    node.send_signal(signal.SIGINT)
    assert node.wait(timeout=2.0) == 0
    assert time.monotonic() - t < 2.0
    fake.start_all()


def test_never_sends_brake_or_unknown_ids(recorder):
    """Runs last: everything seen on the bus during this module."""
    with recorder.lock:
        seen = {(i, e) for (_, i, e, _) in recorder.frames}
    assert seen - ALLOWED_BUS == set()
    assert not any(i in range(0x201, 0x207) for (i, _) in seen)
