"""joint_state_merger: /ak45/state + /finger/state + /servo/state -> /joint_states (plan 5 Task 2).

robot_state_publisher turns /joint_states into TF, which RViz2's RobotModel follows. All 14 model joints are
published at 30 Hz; a joint no device node has reported yet is 0 (the hanging pose).
AK45 states are measurements; servo states are the last sent targets (servos have no position feedback).
"""
import rclpy
from rclpy.executors import ExternalShutdownException
from rclpy.node import Node
from rclpy.qos import QoSProfile, ReliabilityPolicy
from sensor_msgs.msg import JointState

from jax_policy.constants import JOINTS

RATE_HZ = 30.0


class JointStateMerger(Node):
    def __init__(self):
        super().__init__("joint_state_merger")
        self.q = {j: 0.0 for j in JOINTS}
        rel = QoSProfile(depth=10, reliability=ReliabilityPolicy.RELIABLE)
        for dev in ("ak45", "finger", "servo"):
            self.create_subscription(JointState, f"/{dev}/state", self._on_state, rel)
        self.pub = self.create_publisher(JointState, "/joint_states", rel)
        self.create_timer(1.0 / RATE_HZ, self._publish)

    def _on_state(self, msg: JointState):
        for n, p in zip(msg.name, msg.position):
            if n in self.q:
                self.q[n] = float(p)

    def _publish(self):
        m = JointState()
        m.header.stamp = self.get_clock().now().to_msg()
        m.name = list(JOINTS)
        m.position = [self.q[j] for j in JOINTS]
        self.pub.publish(m)


def main():
    rclpy.init()
    node = None
    try:
        node = JointStateMerger()
        rclpy.spin(node)
    except (KeyboardInterrupt, ExternalShutdownException):
        pass
    finally:
        if node is not None:
            node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()
