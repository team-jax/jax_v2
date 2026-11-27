"""Plan 5 Task 2: joint_state_merger merges the device-node states into one 14-joint /joint_states."""
import math
import os
import signal
import subprocess
import threading
import time

import pytest
import rclpy
from ament_index_python.packages import get_package_prefix
from rclpy.executors import SingleThreadedExecutor
from rclpy.qos import QoSProfile, ReliabilityPolicy
from sensor_msgs.msg import JointState

from jax_policy.constants import JOINTS

AK = list(JOINTS[:4])
WRIST = "under_arm_to_wrist_pitch"


@pytest.fixture
def merger():
    p = subprocess.Popen([os.path.join(get_package_prefix("jax_robot"), "lib", "jax_robot", "joint_state_merger")])
    yield p
    p.send_signal(signal.SIGINT)
    try:
        p.wait(timeout=8)
    except subprocess.TimeoutExpired:
        p.kill()


def test_merges_states_and_fills_zeros(merger):
    rclpy.init()
    node = rclpy.create_node("test_merger_client")
    rel = QoSProfile(depth=10, reliability=ReliabilityPolicy.RELIABLE)
    got = []
    node.create_subscription(JointState, "/joint_states", got.append, rel)
    ak = node.create_publisher(JointState, "/ak45/state", rel)
    servo = node.create_publisher(JointState, "/servo/state", rel)
    ex = SingleThreadedExecutor()
    ex.add_node(node)
    threading.Thread(target=ex.spin, daemon=True).start()
    try:
        ak_vals = [0.1, 0.2, -0.3, 0.4]

        def ok():
            if not got:
                return False
            m = got[-1]
            q = dict(zip(m.name, m.position))
            return (sorted(m.name) == sorted(JOINTS) and all(abs(q[j] - v) < 1e-9 for j, v in zip(AK, ak_vals))
                    and abs(q[WRIST] - 0.5) < 1e-9)

        end = time.monotonic() + 5.0
        while time.monotonic() < end and not ok():
            a = JointState(name=AK, position=ak_vals)
            s = JointState(name=[WRIST], position=[0.5])
            ak.publish(a)
            servo.publish(s)
            time.sleep(0.05)
        assert ok(), got[-1] if got else "no /joint_states"
        q = dict(zip(got[-1].name, got[-1].position))
        assert all(q[j] == 0.0 for j in JOINTS if j not in AK + [WRIST])
        assert got[-1].header.stamp.sec > 0
    finally:
        ex.shutdown()
        node.destroy_node()
        rclpy.shutdown()
