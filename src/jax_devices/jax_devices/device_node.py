"""ak45_node / finger_node / servo_node (docs/ARCHITECTURE.md §5.2).

/{dev}/command (JointState, URDF joint names, rad) -> DeviceCore.to_motor -> /can/{ak45|servo}/command
(MotorCommand, motor deg, same header.stamp). Every command gets exactly one /{dev}/command_result
(with the caller's header): a rejection by this node, can_node's /can/command_result relayed, or a
timeout rejection if can_node does not answer within RESULT_TIMEOUT_S. The MotorCommand sent to
can_node carries a node-unique key in header.frame_id ("<dev>:<seq>"), which can_node copies into its
result, so shared or zero stamps (e.g. one stamp per robot_service step) can never be confused.
/{dev}/state (rad): ak45 = measured feedback (fresh only); finger/servo = values can_node actually sent.
finger_node also turns /can/pressure_raw into /finger/pressure.
"""
import time
from collections import OrderedDict

import rclpy
from rclpy.executors import ExternalShutdownException
from rclpy.node import Node
from rclpy.qos import QoSProfile, ReliabilityPolicy, qos_profile_sensor_data
from sensor_msgs.msg import JointState

from jax_common import preset
from jax_common.joints import JointTable, default_table_path
from jax_common.pressure import adc10_to_force_n, decode_pressure, reorder_pads
from jax_devices.core import CommandError, DeviceCore, RAMP_HZ, ServoRamp
from jax_interfaces.msg import Ak45Feedback, CommandResult, MotorCommand, Pressure, PressureRaw
from jax_interfaces.srv import SetPreset

PENDING_MAX = 100
RESULT_TIMEOUT_S = 0.5


class DeviceNode(Node):
    def __init__(self, dev: str, kind: str, ids):
        super().__init__(f"{dev}_node")
        self.dev = dev
        path = self.declare_parameter("joints_file", "").value or default_table_path()
        self.table = JointTable.load(path)
        self.core = DeviceCore(self.table, kind, ids)
        # servo zeros measured on the real robot (jax_common.preset); read at every set_preset([]), i.e. every /init
        self.preset_file = str(self.declare_parameter("preset_file", "").value)
        self.kind = kind
        self.seq = 0
        self.pending = OrderedDict()            # key -> (caller header, {motor id: joint rad}, sent time)
        self.last_sent = {}                     # servo: joint -> rad actually sent
        self.ramp = ServoRamp() if kind == "servo" else None
        self.sent_deg = {}                      # key -> {servo id: motor deg} on their way to can_node
        if self.ramp is not None:
            self.create_timer(1.0 / RAMP_HZ, self._walk)
        rel = QoSProfile(depth=10, reliability=ReliabilityPolicy.RELIABLE)

        self.pub_can = self.create_publisher(MotorCommand, f"/can/{kind}/command", rel)
        self.pub_state = self.create_publisher(JointState, f"/{dev}/state", rel)
        self.pub_result = self.create_publisher(CommandResult, f"/{dev}/command_result", rel)
        self.create_subscription(JointState, f"/{dev}/command", self._on_command, rel)
        self.create_subscription(CommandResult, "/can/command_result", self._on_can_result, rel)
        self.create_service(SetPreset, f"/{dev}/set_preset", self._on_set_preset)
        self.create_timer(0.1, self._expire_pending)
        if kind == "ak45":
            self.create_subscription(Ak45Feedback, "/can/ak45/feedback", self._on_feedback, qos_profile_sensor_data)
        if dev == "finger":
            # firmware sensor k+1 -> model pad order (README 6.1); wiring not decided yet (docs/TODO.md #1)
            self.pressure_order = list(self.declare_parameter("pressure_order", [0, 1, 2, 3, 4, 5]).value)
            reorder_pads(range(6), self.pressure_order)          # raises at start on a bad parameter
            self.pub_pressure = self.create_publisher(Pressure, "/finger/pressure", rel)
            self.create_subscription(PressureRaw, "/can/pressure_raw", self._on_pressure, rel)
        self.get_logger().info(f"{dev}_node: joints {[j.joint for j in self.core.joints]}; waiting for set_preset")

    # ------------------------------------------------------------- commands
    def _result(self, header, accepted, sent, reason):
        if header is None:                          # a step of _walk: nobody asked
            return
        r = CommandResult()
        r.header, r.target, r.accepted, r.sent_id, r.reason = header, self.dev, accepted, list(sent), reason
        self.pub_result.publish(r)

    def _on_command(self, msg: JointState):
        try:
            self._handle_command(msg)
        except Exception as e:                      # never let one message kill the node
            self.get_logger().error(f"command handling failed: {e!r}")
            self._result(msg.header, False, [], f"internal error: {e!r}")

    def _can_node_connected(self) -> bool:
        """DDS discovery with can_node is separate from the caller's: a command published before our
        /can/{kind}/command writer has matched can_node's reader is silently lost. Checked first, so
        an empty command is a side-effect-free connection probe."""
        return self.pub_can.get_subscription_count() > 0 and self.count_publishers("/can/command_result") > 0

    def _handle_command(self, msg: JointState):
        if not self._can_node_connected():
            self.get_logger().warn("command rejected: can_node not connected", throttle_duration_sec=2.0)
            self._result(msg.header, False, [], "can_node not connected (not running, or still being discovered)")
            return
        try:
            ids, motor = self.core.to_motor(msg.name, msg.position)
        except CommandError as e:
            if str(e) != "empty command":          # init_service's connection probe
                self.get_logger().warn(f"command rejected: {e}", throttle_duration_sec=2.0)
            self._result(msg.header, False, [], str(e))
            return
        if self.ramp is not None:
            now = time.monotonic()
            motor = [self.ramp.step(i, d, now) for i, d in zip(ids, motor)]
            return self._publish(msg.header, ids, motor, {i: self.core.joint_rad(i, d) for i, d in zip(ids, motor)})
        self._publish(msg.header, ids, motor, {j.id: q for j in self.core.joints for n, q in zip(msg.name, msg.position) if n == j.joint})

    def _walk(self):
        """Servos still on their way to a far target: the next step (50 Hz)."""
        if not self.ramp.goal or not self.core.has_preset:
            return
        now = time.monotonic()
        ids = sorted(self.ramp.goal)
        motor = [self.ramp.step(i, self.ramp.goal[i], now) for i in ids]
        self._publish(None, ids, motor, {i: self.core.joint_rad(i, d) for i, d in zip(ids, motor)})

    def _publish(self, header, ids, motor, by_id):
        """header: the caller's, None for a step of _walk (nobody waits for its result)."""
        self.seq += 1
        key = f"{self.dev}:{self.seq}"
        if self.ramp is not None:
            self.sent_deg[key] = dict(zip(ids, motor))
        self.pending[key] = (header, by_id, time.monotonic())
        while len(self.pending) > PENDING_MAX:
            old, (old_header, _, _) = self.pending.popitem(last=False)
            self.sent_deg.pop(old, None)
            self._result(old_header, False, [], "dropped: too many commands waiting for can_node")
        c = MotorCommand()
        c.header.stamp, c.header.frame_id = self.get_clock().now().to_msg() if header is None else header.stamp, key
        c.id, c.angle_deg = ids, motor
        self.pub_can.publish(c)

    def _expire_pending(self):
        now = time.monotonic()
        for key in [k for k, (_, _, t) in self.pending.items() if now - t > RESULT_TIMEOUT_S]:
            header, _, _ = self.pending.pop(key)
            self.sent_deg.pop(key, None)
            self._result(header, False, [], f"no result from can_node within {RESULT_TIMEOUT_S} s (is it running?)")

    def _on_can_result(self, r: CommandResult):
        try:
            self._handle_can_result(r)
        except Exception as e:
            self.get_logger().error(f"result handling failed: {e!r}")

    def _handle_can_result(self, r: CommandResult):
        entry = self.pending.get(r.header.frame_id)
        if entry is None or r.target != self.kind:
            return                                  # another node's command
        del self.pending[r.header.frame_id]
        header, sent_rad, _ = entry
        mine = [i for i in r.sent_id if i in sent_rad]
        self._result(header, r.accepted, mine, r.reason)
        if self.ramp is not None:
            now = time.monotonic()
            for i, d in self.sent_deg.pop(r.header.frame_id, {}).items():
                self.ramp.sent(i, d, now) if i in mine else self.ramp.refused(i)
        if self.core.kind == "servo" and mine:
            for i in mine:
                j = next(j for j in self.core.joints if j.id == i)
                self.last_sent[j.joint] = sent_rad[i]
            s = JointState()
            s.header.stamp = self.get_clock().now().to_msg()
            s.name = list(self.last_sent)
            s.position = [float(v) for v in self.last_sent.values()]
            self.pub_state.publish(s)

    # ------------------------------------------------------------- state
    def _on_feedback(self, fb: Ak45Feedback):
        names, pos, vel = self.core.state_from_feedback(fb.id, fb.position_deg, fb.speed_erpm, fb.age_s)
        if not names:
            return
        s = JointState()
        s.header = fb.header
        s.name, s.position, s.velocity = names, pos, vel
        self.pub_state.publish(s)

    def _on_pressure(self, raw: PressureRaw):
        try:
            adc = reorder_pads(decode_pressure(bytes(raw.data)), self.pressure_order)
        except ValueError as e:
            self.get_logger().warn(f"pressure frame ignored: {e}", throttle_duration_sec=5.0)
            return
        p = Pressure()
        p.header = raw.header
        p.adc01 = [a / 1023.0 for a in adc]
        p.force_n = [adc10_to_force_n(a) for a in adc]
        self.pub_pressure.publish(p)

    # ------------------------------------------------------------- preset
    def _on_set_preset(self, req, res):
        given = list(req.preset_deg)
        try:
            default = preset.load(self.preset_file, self.table) if self.kind == "servo" and not given else None
            self.core.set_preset(given, default)
        except ValueError as e:
            res.success, res.message = False, str(e)
            return res
        if self.kind == "servo" and given:         # calibration: the other servos stand where they were sent
            for j in self.core.joints:
                if j.id in self.core.changed_zeros:
                    self.last_sent.pop(j.joint, None)
        else:
            self.last_sent.clear()
        res.success = True
        res.message = f"{self.dev} preset set" + (
            f": {[round(v, 2) for v in given]} deg" if given else
            f" ({self.preset_file or 'joints.yaml zero_deg'})" if self.kind == "servo" else "")
        self.get_logger().info(res.message)
        return res


def _main(dev, kind, ids):
    rclpy.init()
    node = None
    try:
        node = DeviceNode(dev, kind, ids)
        rclpy.spin(node)
    except (KeyboardInterrupt, ExternalShutdownException):
        pass
    finally:
        if node is not None:
            node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


def main_ak45():
    _main("ak45", "ak45", [1, 2, 3, 4])


def main_finger():
    _main("finger", "servo", [0, 1, 2, 3, 4, 5])


def main_servo():
    _main("servo", "servo", [6, 7, 8, 9])
