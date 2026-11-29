"""ak45/finger/servo nodes against the simulator (sim_node) and can_node on vcan0. Plan 2 Task 2."""
import math
import os
import signal
import subprocess
import threading
import time

import can
import numpy as np
import pytest
import rclpy
from ament_index_python.packages import get_package_prefix
from diagnostic_msgs.msg import DiagnosticArray
from rclpy.executors import SingleThreadedExecutor
from rclpy.qos import QoSProfile, ReliabilityPolicy
from sensor_msgs.msg import JointState
from std_srvs.srv import Trigger

from jax_interfaces.msg import CommandResult, Pressure, PressureRaw
from jax_interfaces.srv import SetPreset

IFACE = "vcan0"
ELBOW = "upper_arm_to_under_arm"


def exe(pkg, name):
    return os.path.join(get_package_prefix(pkg), "lib", pkg, name)


pytestmark = pytest.mark.skipif(not os.path.exists(f"/sys/class/net/{IFACE}"), reason="vcan0 not present")


class Ros:
    def __init__(self):
        rclpy.init()
        self.node = rclpy.create_node("test_devices_client")
        rel = QoSProfile(depth=50, reliability=ReliabilityPolicy.RELIABLE)
        self.msgs = {}
        for topic, typ in [("/sim/status", DiagnosticArray), ("/sim/truth/joint_states", JointState),
                           ("/ak45/state", JointState), ("/servo/state", JointState), ("/finger/state", JointState),
                           ("/ak45/command_result", CommandResult), ("/servo/command_result", CommandResult),
                           ("/finger/command_result", CommandResult), ("/finger/pressure", Pressure)]:
            self.msgs[topic] = []
            self.node.create_subscription(typ, topic, self.msgs[topic].append, rel)
        self.pubs = {d: self.node.create_publisher(JointState, f"/{d}/command", rel) for d in ("ak45", "finger", "servo")}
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

    def call(self, srv_type, name, req):
        c = self.node.create_client(srv_type, name)
        assert c.wait_for_service(timeout_sec=10.0), name
        f = c.call_async(req)
        assert self.wait(f.done, 5.0), name
        return f.result()

    def command(self, dev, names, degs):
        """Publish /{dev}/command (rad) and return the matching /{dev}/command_result."""
        pub = self.pubs[dev]
        assert self.wait(lambda: pub.get_subscription_count() > 0, 5.0)
        topic = f"/{dev}/command_result"
        end = time.monotonic() + 10.0
        tries = 0
        while tries < 3:
            m = JointState()
            m.header.stamp = self.node.get_clock().now().to_msg()
            m.name, m.position = list(names), [math.radians(d) for d in degs]
            pub.publish(m)
            key = (m.header.stamp.sec, m.header.stamp.nanosec)
            found = []
            if self.wait(lambda: bool(found.extend(r for r in list(self.msgs[topic])
                                                   if (r.header.stamp.sec, r.header.stamp.nanosec) == key) or found), 1.0):
                if "not connected" in found[0].reason and time.monotonic() < end:
                    time.sleep(0.1)                              # device node still discovering can_node
                    continue
                return found[0]
            tries += 1
        raise AssertionError(f"no {topic} for {names}")

    def offsets(self):
        assert self.wait(lambda: len(self.msgs["/sim/status"]) > 0, 10.0)
        kv = {v.key: v.value for v in self.msgs["/sim/status"][-1].status[0].values}
        return [float(kv[f"ak45_{i}_offset_deg"]) for i in (1, 2, 3, 4)]

    def deg(self, topic, joint):
        m = self.msgs[topic][-1]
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
            p.wait(timeout=5)
        except subprocess.TimeoutExpired:
            p.kill()
            p.wait()


@pytest.fixture
def stack(ros):
    for v in ros.msgs.values():
        v.clear()
    procs = [subprocess.Popen([exe("jax_sim", "sim_node"), "--ros-args", "-p", "seed:=1", "-p", f"can_interface:={IFACE}"])]
    assert ros.wait(lambda: len(ros.msgs["/sim/status"]) > 0, 20.0)
    procs.append(subprocess.Popen([exe("jax_can", "can_node"), "--ros-args", "-p", f"can_interface:={IFACE}"]))
    for n in ("ak45_node", "finger_node", "servo_node"):
        procs.append(subprocess.Popen([exe("jax_devices", n)]))
    for d in ("ak45", "finger", "servo"):
        assert ros.wait(lambda: ros.pubs[d].get_subscription_count() > 0, 10.0), d
    time.sleep(0.5)
    yield procs
    for p in reversed(procs):
        stop(p)


def arm(ros):
    assert ros.call(Trigger, "/can/arm", Trigger.Request()).success


def test_before_preset_rejected(stack, ros):
    with can.Bus(interface="socketcan", channel=IFACE) as bus:
        r = ros.command("ak45", [ELBOW], [20.0])
        assert r.accepted is False and "preset" in r.reason
        t, seen = time.monotonic(), []
        while time.monotonic() - t < 0.5:
            m = bus.recv(0.05)
            if m is not None and m.is_extended_id and m.arbitration_id == 0x404:
                seen.append(m)
    assert seen == []
    assert ros.msgs["/ak45/state"] == []


def test_preset_arm_and_move_elbow(stack, ros):
    assert ros.call(SetPreset, "/ak45/set_preset", SetPreset.Request(preset_deg=ros.offsets())).success
    arm(ros)
    r = ros.command("ak45", [ELBOW], [20.0])
    assert r.accepted and list(r.sent_id) == [4] and r.target == "ak45", (r.accepted, list(r.sent_id), r.reason)
    assert ros.wait(lambda: abs(ros.deg("/sim/truth/joint_states", ELBOW) - 20.0) < 0.5, 3.0)
    assert ros.wait(lambda: ros.msgs["/ak45/state"] and abs(ros.deg("/ak45/state", ELBOW) - 20.0) < 0.5, 2.0)


def test_out_of_limit_rejected(stack, ros):
    assert ros.call(SetPreset, "/ak45/set_preset", SetPreset.Request(preset_deg=ros.offsets())).success
    r = ros.command("ak45", ["shoulder_roll_to_shoulder_yaw"], [60.0])
    assert r.accepted is False and "limit" in r.reason


def test_servo_and_finger(stack, ros):
    assert ros.call(SetPreset, "/servo/set_preset", SetPreset.Request(preset_deg=[])).success
    assert ros.call(SetPreset, "/finger/set_preset", SetPreset.Request(preset_deg=[])).success
    arm(ros)
    r = ros.command("servo", ["under_arm_to_wrist_pitch"], [30.0])
    assert r.accepted and list(r.sent_id) == [8], (r.accepted, list(r.sent_id), r.reason)
    assert ros.wait(lambda: abs(ros.deg("/sim/truth/joint_states", "under_arm_to_wrist_pitch") - 30.0) < 1.0, 2.0)
    assert ros.wait(lambda: ros.msgs["/servo/state"] and abs(ros.deg("/servo/state", "under_arm_to_wrist_pitch") - 30.0) < 0.1, 2.0)
    r = ros.command("finger", ["hand_base_to_finger_1_1"], [10.0])
    assert r.accepted and list(r.sent_id) == [0]
    assert ros.wait(lambda: abs(ros.deg("/sim/truth/joint_states", "hand_base_to_finger_1_1") - 10.0) < 1.0, 2.0)


def test_servo_state_only_after_sent(stack, ros):
    assert ros.call(SetPreset, "/servo/set_preset", SetPreset.Request(preset_deg=[])).success
    r = ros.command("servo", ["under_arm_to_wrist_pitch"], [30.0])       # not armed: can_node sends nothing
    assert r.accepted is True and list(r.sent_id) == [] and "NotArmed" in r.reason
    time.sleep(0.5)
    assert ros.msgs["/servo/state"] == []


def test_pressure_topic(stack, ros):
    ros.msgs["/finger/pressure"].clear()
    time.sleep(1.0)
    n = len(ros.msgs["/finger/pressure"])
    assert 8 <= n <= 12, n
    p = ros.msgs["/finger/pressure"][-1]
    assert len(p.adc01) == 6 and len(p.force_n) == 6
    assert all(v == 0.0 for v in p.adc01) and all(v == 0.0 for v in p.force_n)


# ---------------------------------------------------------------- final-review fixes
def _publish(ros, dev, names, degs, stamp=None):
    m = JointState()
    if stamp is not None:
        m.header.stamp = stamp
    m.name, m.position = list(names), [math.radians(d) for d in degs]
    ros.pubs[dev].publish(m)


def _alive(procs):
    return all(p.poll() is None for p in procs)


def _probe(ros, dev, timeout=1.0):
    """Publish an empty command (never reaches can_node) and return its /{dev}/command_result reason."""
    ros.msgs[f"/{dev}/command_result"].clear()
    _publish(ros, dev, [], [], ros.node.get_clock().now().to_msg())
    assert ros.wait(lambda: len(ros.msgs[f"/{dev}/command_result"]) >= 1, timeout), dev
    return ros.msgs[f"/{dev}/command_result"][0].reason


def wait_connected(ros, dev, timeout=10.0):
    """Wait until the device node sees can_node (DDS discovery between them is separate from ours)."""
    end = time.monotonic() + timeout
    while "not connected" in _probe(ros, dev):
        assert time.monotonic() < end, f"{dev}_node never connected to can_node"
        time.sleep(0.1)
    ros.msgs[f"/{dev}/command_result"].clear()


def _setup_all(ros):
    assert ros.call(SetPreset, "/ak45/set_preset", SetPreset.Request(preset_deg=ros.offsets())).success
    assert ros.call(SetPreset, "/servo/set_preset", SetPreset.Request(preset_deg=[])).success
    assert ros.call(SetPreset, "/finger/set_preset", SetPreset.Request(preset_deg=[])).success
    arm(ros)
    for d in ("ak45", "finger", "servo"):
        assert ros.wait(lambda: ros.pubs[d].get_subscription_count() > 0, 5.0)
        wait_connected(ros, d)


def test_command_without_can_node_rejected_at_once(stack, ros):
    """Regression: a command published before the device node had matched can_node was lost and only
    timed out 0.5 s later. Now it is rejected at once, before anything is sent."""
    assert ros.call(SetPreset, "/servo/set_preset", SetPreset.Request(preset_deg=[])).success
    stop(stack[1])                                                   # can_node gone
    assert ros.wait(lambda: "not connected" in _probe(ros, "servo"), 5.0)
    ros.msgs["/servo/command_result"].clear()
    t0 = time.monotonic()
    _publish(ros, "servo", ["under_arm_to_wrist_pitch"], [10.0], ros.node.get_clock().now().to_msg())
    assert ros.wait(lambda: len(ros.msgs["/servo/command_result"]) >= 1, 2.0)
    r = ros.msgs["/servo/command_result"][0]
    assert r.accepted is False and list(r.sent_id) == [] and "can_node not connected" in r.reason, r.reason
    assert time.monotonic() - t0 < 0.3


def test_zero_stamp_commands_each_get_own_result(stack, ros):
    _setup_all(ros)
    ros.msgs["/servo/command_result"].clear()
    _publish(ros, "servo", ["under_arm_to_wrist_pitch"], [10.0])     # default (zero) header
    _publish(ros, "servo", ["wrist_pitch_to_wrist_yaw"], [10.0])
    assert ros.wait(lambda: len(ros.msgs["/servo/command_result"]) >= 2, 2.0)
    time.sleep(0.3)
    sent = sorted(list(r.sent_id) for r in ros.msgs["/servo/command_result"])
    assert sent == [[8], [9]], [(list(r.sent_id), r.reason) for r in ros.msgs["/servo/command_result"]]
    assert _alive(stack)


def test_same_stamp_across_devices(stack, ros):
    _setup_all(ros)
    for k in ("/servo/command_result", "/finger/command_result", "/ak45/command_result"):
        ros.msgs[k].clear()
    stamp = ros.node.get_clock().now().to_msg()
    _publish(ros, "servo", ["under_arm_to_wrist_pitch"], [10.0], stamp)
    _publish(ros, "finger", ["hand_base_to_finger_1_1"], [10.0], stamp)
    _publish(ros, "ak45", [ELBOW], [10.0], stamp)
    for k in ("/servo/command_result", "/finger/command_result", "/ak45/command_result"):
        assert ros.wait(lambda: len(ros.msgs[k]) >= 1, 2.0), k
    time.sleep(0.3)
    for k, want in (("/servo/command_result", [[8]]), ("/finger/command_result", [[0]]),
                    ("/ak45/command_result", [[4]])):
        got = [list(r.sent_id) for r in ros.msgs[k]]
        assert got == want, (k, [(list(r.sent_id), r.reason) for r in ros.msgs[k]])
    assert _alive(stack)


def test_no_reply_from_can_node_times_out(stack, ros):
    assert ros.call(SetPreset, "/ak45/set_preset", SetPreset.Request(preset_deg=ros.offsets())).success
    stop(stack[1])                                                   # can_node gone
    ros.msgs["/ak45/command_result"].clear()
    _publish(ros, "ak45", [ELBOW], [10.0], ros.node.get_clock().now().to_msg())
    assert ros.wait(lambda: len(ros.msgs["/ak45/command_result"]) >= 1, 2.0)
    r = ros.msgs["/ak45/command_result"][0]
    assert r.accepted is False and "can_node" in r.reason, r.reason


def test_pressure_order_param(ros):
    """finger_node maps firmware sensor k+1 to model pads with the pressure_order parameter (docs/TODO.md #1:
    wiring not decided; default identity). Raw bytes 16..96 -> distinct counts, so the order is visible."""
    from jax_common.pressure import adc10_to_force_n, byte_to_adc10
    pub = ros.node.create_publisher(PressureRaw, "/can/pressure_raw", QoSProfile(depth=10, reliability=ReliabilityPolicy.RELIABLE))
    raw = [16, 32, 48, 64, 80, 96]
    for order, want_idx in ((None, [0, 1, 2, 3, 4, 5]), ([3, 4, 5, 0, 1, 2], [3, 4, 5, 0, 1, 2])):
        args = [exe("jax_devices", "finger_node")]
        if order is not None:
            args += ["--ros-args", "-p", f"pressure_order:={order}"]
        p = subprocess.Popen(args)
        try:
            ros.msgs["/finger/pressure"].clear()
            assert ros.wait(lambda: pub.get_subscription_count() > 0, 10.0)
            m = PressureRaw()
            m.data = raw
            assert ros.wait(lambda: pub.publish(m) or len(ros.msgs["/finger/pressure"]) > 0, 5.0)
            got = ros.msgs["/finger/pressure"][-1]
            want = [byte_to_adc10(raw[i]) / 1023.0 for i in want_idx]
            assert np.allclose(got.adc01, want, atol=1e-6), (order, list(got.adc01), want)
            assert np.allclose(got.force_n, [adc10_to_force_n(byte_to_adc10(raw[i])) for i in want_idx], rtol=1e-5)
        finally:
            stop(p)


W_PITCH, W_YAW = "wrist_pitch_to_wrist_yaw", "under_arm_to_wrist_pitch"      # servos 9 and 8


def test_servo_zero_change_moves_only_that_servo_and_keeps_the_others_known(stack, ros):
    """The calibration page: set_preset with one value per servo, then joint 0. The other servos' last sent values stay
    in /servo/state (robot_service needs all of them); the changed one is unknown until it is commanded again."""
    arm(ros)
    assert ros.call(SetPreset, "/servo/set_preset", SetPreset.Request(preset_deg=[])).success
    names = ["hand_base_to_rotation_base", "wrist_yaw_to_hand_base", W_YAW, W_PITCH]
    assert ros.command("servo", names, [0.0] * 4).accepted
    bus = can.Bus(interface="socketcan", channel=IFACE, can_filters=[{"can_id": 5, "can_mask": 0x7FF, "extended": False}])
    try:
        assert ros.call(SetPreset, "/servo/set_preset", SetPreset.Request(preset_deg=[175.0, 90.0, 90.0, 93.5])).success
        assert not ros.call(SetPreset, "/servo/set_preset", SetPreset.Request(preset_deg=[175.0, 90.0])).success
        ros.msgs["/servo/state"].clear()
        assert ros.command("servo", [W_YAW], [0.0]).accepted
        assert ros.wait(lambda: len(ros.msgs["/servo/state"]) > 0, 2.0)
        assert W_PITCH not in ros.msgs["/servo/state"][-1].name and names[0] in ros.msgs["/servo/state"][-1].name
        assert ros.command("servo", [W_PITCH], [0.0]).accepted
        seen = [bytes(m.data) for m in iter(lambda: bus.recv(0.3), None)]
        assert bytes([9, 935 >> 8, 935 & 0xFF]) in seen and all(d[0] in (8, 9) for d in seen), seen
        assert ros.wait(lambda: set(names) == set(ros.msgs["/servo/state"][-1].name), 2.0)
    finally:
        bus.shutdown()
