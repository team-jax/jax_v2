"""sim_node + can_node on vcan0 (headless). Plan S Task 6 + Review Focus 1-5."""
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
from diagnostic_msgs.msg import DiagnosticArray
from rclpy.executors import SingleThreadedExecutor
from rclpy.qos import QoSProfile, ReliabilityPolicy, qos_profile_sensor_data
from sensor_msgs.msg import CameraInfo, Image, JointState
from geometry_msgs.msg import PoseStamped
from std_srvs.srv import Trigger

from jax_interfaces.msg import Ak45Feedback, MotorCommand, PressureRaw
from jax_interfaces.srv import SimFault, SimReset

IFACE = "vcan0"
SIM = os.path.join(get_package_prefix("jax_sim"), "lib", "jax_sim", "sim_node")
CAN_NODE = os.path.join(get_package_prefix("jax_can"), "lib", "jax_can", "can_node")
ELBOW = "upper_arm_to_under_arm"

pytestmark = pytest.mark.skipif(not os.path.exists(f"/sys/class/net/{IFACE}"), reason="vcan0 not present")


class Ros:
    def __init__(self):
        rclpy.init()
        self.node = rclpy.create_node("test_sim_client")
        rel = QoSProfile(depth=10, reliability=ReliabilityPolicy.RELIABLE)
        self.msgs = {k: [] for k in ("feedback", "status", "joints", "cube", "color", "depth", "info", "pressure")}
        sub = self.node.create_subscription
        sub(Ak45Feedback, "/can/ak45/feedback", self.msgs["feedback"].append, qos_profile_sensor_data)
        sub(DiagnosticArray, "/sim/status", self.msgs["status"].append, rel)
        sub(JointState, "/sim/truth/joint_states", self.msgs["joints"].append, rel)
        sub(PoseStamped, "/sim/truth/cube", self.msgs["cube"].append, rel)
        sub(Image, "/camera/camera/color/image_raw", self.msgs["color"].append, qos_profile_sensor_data)
        sub(Image, "/camera/camera/aligned_depth_to_color/image_raw", self.msgs["depth"].append, qos_profile_sensor_data)
        sub(CameraInfo, "/camera/camera/color/camera_info", self.msgs["info"].append, qos_profile_sensor_data)
        sub(PressureRaw, "/can/pressure_raw", self.msgs["pressure"].append, rel)
        self.ak45 = self.node.create_publisher(MotorCommand, "/can/ak45/command", rel)
        self.servo = self.node.create_publisher(MotorCommand, "/can/servo/command", rel)
        self.cli = {"arm": self.node.create_client(Trigger, "/can/arm"),
                    "reset": self.node.create_client(SimReset, "/sim/reset"),
                    "fault": self.node.create_client(SimFault, "/sim/fault")}
        self.ex = SingleThreadedExecutor()
        self.ex.add_node(self.node)
        self.th = threading.Thread(target=self.ex.spin, daemon=True)
        self.th.start()

    def clear(self):
        for v in self.msgs.values():
            v.clear()

    def wait(self, cond, timeout):
        end = time.monotonic() + timeout
        while time.monotonic() < end:
            if cond():
                return True
            time.sleep(0.02)
        return False

    def call(self, name, req):
        c = self.cli[name]
        assert c.wait_for_service(timeout_sec=10.0), name
        f = c.call_async(req)
        assert self.wait(f.done, 5.0), name
        return f.result()

    def send(self, pub, ids, degs):
        assert self.wait(lambda: pub.get_subscription_count() > 0, 5.0)
        m = MotorCommand()
        m.header.stamp = self.node.get_clock().now().to_msg()
        m.id, m.angle_deg = list(ids), [float(d) for d in degs]
        pub.publish(m)

    def offsets(self):
        assert self.wait(lambda: len(self.msgs["status"]) > 0, 5.0)
        kv = {v.key: v.value for v in self.msgs["status"][-1].status[0].values}
        return {i: float(kv[f"ak45_{i}_offset_deg"]) for i in (1, 2, 3, 4)}

    def joint_deg(self, name):
        assert self.wait(lambda: len(self.msgs["joints"]) > 0, 5.0)
        m = self.msgs["joints"][-1]
        return math.degrees(m.position[list(m.name).index(name)])

    def close(self):
        self.ex.shutdown()
        self.node.destroy_node()
        rclpy.shutdown()


@pytest.fixture(scope="module")
def ros():
    r = Ros()
    yield r
    r.close()


def start(cmd, env=None):
    return subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, env=env, text=True)


def stop(p, timeout=5):
    if p.poll() is None:
        p.send_signal(signal.SIGINT)
        try:
            p.wait(timeout=timeout)
        except subprocess.TimeoutExpired:
            p.kill()
            p.wait()


@pytest.fixture
def stack(ros):
    ros.clear()
    sim = start([SIM, "--ros-args", "-p", "seed:=1", "-p", f"can_interface:={IFACE}"])
    assert ros.wait(lambda: len(ros.msgs["status"]) > 0, 20.0), "no /sim/status"
    cn = start([CAN_NODE, "--ros-args", "-p", f"can_interface:={IFACE}"])
    assert ros.wait(lambda: len(ros.msgs["feedback"]) > 0 and all(a < 0.1 for a in ros.msgs["feedback"][-1].age_s), 10.0)
    yield sim, cn
    stop(cn)
    stop(sim)


def test_feedback_reports_power_on_offsets(stack, ros):
    off = ros.offsets()
    fb = ros.msgs["feedback"][-1]
    for i, p in zip(fb.id, fb.position_deg):
        assert abs(p - off[i]) < 1.5, (i, p, off[i])


def test_arm_and_command_elbow(stack, ros):
    off = ros.offsets()
    assert ros.call("arm", Trigger.Request()).success
    ros.send(ros.ak45, [4], [off[4] + 20.0])
    assert ros.wait(lambda: abs(ros.joint_deg(ELBOW) - 20.0) < 0.5, 3.0), ros.joint_deg(ELBOW)


def test_hold_lost_when_can_node_dies(stack, ros):
    sim, cn = stack
    off = ros.offsets()
    assert ros.call("arm", Trigger.Request()).success
    ros.send(ros.ak45, [4], [off[4] + 20.0])
    assert ros.wait(lambda: abs(ros.joint_deg(ELBOW) - 20.0) < 0.5, 3.0)
    stop(cn)
    assert ros.wait(lambda: abs(ros.joint_deg(ELBOW)) < 15.0, 1.5), ros.joint_deg(ELBOW)


def test_servo_command(stack, ros):
    assert ros.call("arm", Trigger.Request()).success
    ros.send(ros.servo, [9], [120.0])
    assert ros.wait(lambda: abs(ros.joint_deg("under_arm_to_wrist_pitch") - 30.0) < 1.0, 2.0)


def test_camera_topics(stack, ros):
    assert ros.wait(lambda: len(ros.msgs["color"]) > 0 and len(ros.msgs["depth"]) > 0 and len(ros.msgs["info"]) > 0, 5.0)
    c, d, i = ros.msgs["color"][-1], ros.msgs["depth"][-1], ros.msgs["info"][-1]
    assert (c.width, c.height, c.encoding) == (848, 480, "rgb8")
    assert (d.width, d.height, d.encoding) == (848, 480, "16UC1")
    assert i.k[0] == 615.0 and c.header.frame_id == "camera_color_optical_frame"
    ros.msgs["color"].clear()
    time.sleep(2.0)
    assert 50 <= len(ros.msgs["color"]) <= 70, len(ros.msgs["color"])


def test_pressure_raw_10hz(stack, ros):
    ros.msgs["pressure"].clear()
    time.sleep(1.0)
    n = len(ros.msgs["pressure"])
    assert 8 <= n <= 12, n
    assert len(ros.msgs["pressure"][-1].data) == 6


def test_feedback_rate_wallclock(stack):
    with can.Bus(interface="socketcan", channel=IFACE) as b:
        t, n = time.monotonic(), 0
        while time.monotonic() - t < 2.0:
            m = b.recv(0.1)
            if m is not None and m.is_extended_id and m.arbitration_id == 0x2901:
                n += 1
    assert 90 <= n <= 110, n


def test_fault_silence_blocks_motor(stack, ros):
    assert ros.call("arm", Trigger.Request()).success
    r = ros.call("fault", SimFault.Request(motor_id=2, kind="silence", value=0.0))
    assert r.success
    time.sleep(0.5)
    fb = ros.msgs["feedback"][-1]
    assert fb.commandable[1] is False and fb.commandable[0] is True


def test_reset_forces_rearm(stack, ros):
    off0 = ros.offsets()
    assert ros.call("arm", Trigger.Request()).success
    ros.send(ros.ak45, [4], [off0[4] + 20.0])
    assert ros.wait(lambda: abs(ros.joint_deg(ELBOW) - 20.0) < 0.5, 3.0)
    r = ros.call("reset", SimReset.Request(random_cube=True, seed=7))
    assert r.success and len(r.ak45_offset_deg) == 4
    assert any(abs(a - off0[i + 1]) > 1.0 for i, a in enumerate(r.ak45_offset_deg))
    time.sleep(1.0)
    fb = ros.msgs["feedback"][-1]
    assert not any(fb.commandable), list(fb.commandable)
    assert abs(ros.joint_deg(ELBOW)) < 5.0


def test_reset_recovers_fallen_cube(stack, ros):
    assert ros.call("reset", SimReset.Request(random_cube=False, x=1.0, y=0.26, yaw_deg=0.0, seed=-1)).success
    assert ros.wait(lambda: len(ros.msgs["cube"]) > 0 and ros.msgs["cube"][-1].pose.position.z < 0.5, 2.0)
    assert ros.call("reset", SimReset.Request(random_cube=False, x=-0.285, y=0.26, yaw_deg=30.0, seed=-1)).success
    time.sleep(0.5)
    p = ros.msgs["cube"][-1].pose
    assert abs(p.position.x + 0.285) < 0.002 and abs(p.position.y - 0.26) < 0.002
    assert abs(p.position.z - 0.760) < 0.002
    yaw = math.degrees(2 * math.atan2(p.orientation.z, p.orientation.w))
    assert abs(yaw - 30.0) < 1.0


def test_second_sim_exits(stack):
    p = start([SIM, "--ros-args", "-p", f"can_interface:={IFACE}"])
    try:
        assert p.wait(timeout=20) == 1
    finally:
        stop(p)


def test_viewer_without_display_runs_headless(ros):
    ros.clear()
    env = {k: v for k, v in os.environ.items() if k != "DISPLAY"}
    p = start([SIM, "--ros-args", "-p", "viewer:=true", "-p", f"can_interface:={IFACE}"], env=env)
    try:
        assert ros.wait(lambda: len(ros.msgs["color"]) > 0, 20.0)
    finally:
        stop(p)
        out = p.stdout.read()
    assert "viewer" in out.lower() and "warn" in out.lower(), out[-2000:]


def test_sigint_exits(ros):
    ros.clear()
    p = start([SIM, "--ros-args", "-p", f"can_interface:={IFACE}"])
    assert ros.wait(lambda: len(ros.msgs["status"]) > 0, 20.0)
    t = time.monotonic()
    p.send_signal(signal.SIGINT)
    assert p.wait(timeout=3) == 0
    assert time.monotonic() - t < 3.0
