"""init_service: /init (docs/ARCHITECTURE.md §5.4, plan 3).

Order: CAN status -> AK45 feedback window (healthy, still) -> table height (camera depth + TF) ->
device nodes connected to can_node -> a pressure frame (the STM is alive; not with skip_servos) -> presets: measured
again when the arm hangs (one that is held there is let go first), kept when it is up -> set_preset x3 -> /can/arm -> AK45 hold at the current pose
-> servos to the start pose (0 rad; not with skip_servos, and not when a re-init finds the arm up).
Nothing changes if a check before arming fails; a failure after arming triggers /can/estop.
Idle, init_service subscribes to /can/status (2 Hz) and /tf_static (latched; kept from the start like the old
TransformListener, so the camera pose is known at /init). Everything else it reads is subscribed while an /init
runs: AK45 feedback (50 Hz) and the command results (180 Hz while robot_service runs) for the whole /init; the
camera depth image, camera_info (30 Hz) and /tf (30 Hz with joint_state_merger) for the table check. Through a
MultiThreadedExecutor these cost 22-46 % CPU idle in the sim stack (dds-udp report: 50-60 %); now 0.4-8 %.
"""
import math
import threading
import time
from collections import deque

import numpy as np
import rclpy
from diagnostic_msgs.msg import DiagnosticArray, DiagnosticStatus
from rclpy.callback_groups import ReentrantCallbackGroup
from rclpy.executors import ExternalShutdownException, MultiThreadedExecutor
from rclpy.node import Node
from rclpy.qos import DurabilityPolicy, QoSProfile, ReliabilityPolicy, qos_profile_sensor_data
from rclpy.time import Time
from sensor_msgs.msg import CameraInfo, Image, JointState
from std_msgs.msg import Float64MultiArray
from std_srvs.srv import Trigger
from tf2_msgs.msg import TFMessage
from tf2_ros import Buffer

from jax_common.joints import JointTable, default_table_path
from jax_interfaces.msg import Ak45Feedback, CommandResult, PressureRaw
from jax_interfaces.srv import Init, SetPreset
from jax_robot.init_logic import (Sample, analyze_window, at_hanging, effective_blocks, hold_targets, let_go,
                                  plan_presets, table_d_from_depth)

TABLE_D_SPEC_M = 0.4725
TABLE_D_TOL_M = 0.010
WINDOW_S = 1.0
SETTLE_S = 10.0                   # an arm that was let go must hang still within this
SERVICE_TIMEOUT_S = 5.0
RESULT_TIMEOUT_S = 2.0
PROBE_TIMEOUT_S = 0.5
STM_TIMEOUT_S = 10.0              # a pressure frame within this proves the STM is alive (real gaps: up to 8.5 s)
DEVICES = ("ak45", "finger", "servo")
DEPTH_TIMEOUT_S = 2.0
DEPTH_TOPIC = "/camera/camera/aligned_depth_to_color/image_raw"
INFO_TOPIC = "/camera/camera/color/camera_info"
OPTICAL_FRAME = "camera_color_optical_frame"


class InitError(Exception):
    pass


def _level(x):
    """diagnostic_msgs level is a byte field: bytes in rclpy messages, an int constant in some versions."""
    return x[0] if isinstance(x, (bytes, bytearray)) else int(x)


class InitService(Node):
    def __init__(self):
        super().__init__("init_service")
        path = self.declare_parameter("joints_file", "").value or default_table_path()
        self.table = JointTable.load(path)
        self.ak45 = [self.table.by_motor("ak45", i) for i in (1, 2, 3, 4)]
        self.fingers = [self.table.by_motor("servo", i).joint for i in range(0, 6)]
        self.servos = [self.table.by_motor("servo", i).joint for i in range(6, 10)]
        self.presets = None                      # motor id -> deg, the presets this service set last
        self.busy = threading.Lock()             # one /init at a time
        self.cb = ReentrantCallbackGroup()
        rel = QoSProfile(depth=50, reliability=ReliabilityPolicy.RELIABLE)
        self.status = None
        self.samples = deque(maxlen=500)
        self.depth = None
        self.K = None
        self.results = {d: deque(maxlen=200) for d in ("ak45", "finger", "servo")}
        self.init_subs = []                      # feedback + command results, only while /init runs (_listen)
        self.stm_frames = 0                      # 0x006 frames since this /init began
        self.camera_subs = []                    # depth + camera_info + /tf, only while /init measures the table
        self.tf = Buffer()
        self.create_subscription(DiagnosticArray, "/can/status", self._on_status, rel, callback_group=self.cb)
        self.create_subscription(TFMessage, "/tf_static", self._on_tf_static,     # QoS as tf2_ros TransformListener
                                 QoSProfile(depth=100, durability=DurabilityPolicy.TRANSIENT_LOCAL),
                                 callback_group=self.cb)
        self.pubs = {d: self.create_publisher(JointState, f"/{d}/command", rel) for d in ("ak45", "finger", "servo")}
        self.cli = {
            "ak45": self.create_client(SetPreset, "/ak45/set_preset", callback_group=self.cb),
            "finger": self.create_client(SetPreset, "/finger/set_preset", callback_group=self.cb),
            "servo": self.create_client(SetPreset, "/servo/set_preset", callback_group=self.cb),
            "arm": self.create_client(Trigger, "/can/arm", callback_group=self.cb),
            "estop": self.create_client(Trigger, "/can/estop", callback_group=self.cb),
            "release": self.create_client(Trigger, "/can/release", callback_group=self.cb),
        }
        self.preset_pub = self.create_publisher(Float64MultiArray, "/init/ak45_preset_deg", QoSProfile(
            depth=1, reliability=ReliabilityPolicy.RELIABLE, durability=DurabilityPolicy.TRANSIENT_LOCAL))
        self.create_service(Init, "/init", self._on_init, callback_group=self.cb)
        self.get_logger().info("init_service ready: call /init with the arm hanging still")

    # ------------------------------------------------------------- inputs
    def _on_status(self, msg):
        if msg.status:
            self.status = msg.status[0]

    def _on_tf_static(self, msg):
        for t in msg.transforms:
            self.tf.set_transform_static(t, "default_authority")

    def _on_tf(self, msg):
        for t in msg.transforms:
            self.tf.set_transform(t, "default_authority")

    def _on_feedback(self, fb):
        self.samples.append((time.monotonic(), Sample(list(fb.position_deg), list(fb.speed_erpm), list(fb.age_s),
                                                      list(fb.error), list(fb.temperature_c))))

    def _on_pressure_raw(self, _):
        self.stm_frames += 1

    # ------------------------------------------------------------- helpers
    @staticmethod
    def _wait(cond, timeout, what):
        end = time.monotonic() + timeout
        while time.monotonic() < end:
            if cond():
                return
            time.sleep(0.01)
        raise InitError(f"timeout: {what}")

    def _call(self, name, req):
        c = self.cli[name]
        if not c.wait_for_service(timeout_sec=SERVICE_TIMEOUT_S):
            raise InitError(f"service for {name} not available")
        f = c.call_async(req)
        self._wait(f.done, SERVICE_TIMEOUT_S, f"{name} service reply")
        r = f.result()
        if not r.success:
            raise InitError(f"{name}: {r.message}")
        return r

    def _command(self, dev, names, rad, expect_ids):
        pub = self.pubs[dev]
        self._wait(lambda: pub.get_subscription_count() > 0, SERVICE_TIMEOUT_S, f"{dev}_node subscriber")
        m = JointState()
        m.header.stamp = self.get_clock().now().to_msg()
        m.name, m.position = list(names), [float(v) for v in rad]
        pub.publish(m)
        key = (m.header.stamp.sec, m.header.stamp.nanosec)
        found = []

        def got():
            found[:] = [r for r in list(self.results[dev]) if (r.header.stamp.sec, r.header.stamp.nanosec) == key]
            return bool(found)
        self._wait(got, RESULT_TIMEOUT_S, f"/{dev}/command_result")
        r = found[0]
        if not r.accepted or sorted(r.sent_id) != sorted(expect_ids):
            raise InitError(f"{dev} command not sent: accepted={r.accepted} sent={list(r.sent_id)} {r.reason}")

    def _probe(self, dev):
        """Reason of the device node's answer to an empty command, or None without an answer. An empty command
        has no side effect: the node checks its link to can_node first ('not connected' until DDS has matched
        them), then rejects the command itself. The answer also proves our command/result topics are matched."""
        pub = self.pubs[dev]
        if pub.get_subscription_count() == 0:
            return None
        m = JointState()
        m.header.stamp = self.get_clock().now().to_msg()
        pub.publish(m)
        key = (m.header.stamp.sec, m.header.stamp.nanosec)
        end = time.monotonic() + PROBE_TIMEOUT_S
        while time.monotonic() < end:
            for r in list(self.results[dev]):
                if (r.header.stamp.sec, r.header.stamp.nanosec) == key:
                    return r.reason
            time.sleep(0.01)
        return None

    def _wait_devices_connected(self):
        """Before anything changes: every device node must reach can_node, or it would reject init's commands
        after /can/arm (the device nodes are discovered separately from can_node, e.g. right after a launch)."""
        end = time.monotonic() + SERVICE_TIMEOUT_S
        missing = {d: "no answer (not running?)" for d in DEVICES}        # device -> why not yet
        while True:
            for dev in list(missing):
                reason = self._probe(dev)
                if reason is not None and "not connected" not in reason:
                    del missing[dev]
                else:
                    missing[dev] = reason or "no answer (not running?)"
            if not missing:
                return
            if time.monotonic() >= end:
                raise InitError(f"device nodes not connected after {SERVICE_TIMEOUT_S:.0f} s (nothing changed): "
                                + "; ".join(f"{d}_node: {why}" for d, why in missing.items()))
            time.sleep(0.1)

    def _listen(self, table):
        """Subscribe to what /init reads; samples, results and frames from before this call are not used."""
        self.samples.clear()
        for q in self.results.values():
            q.clear()
        self.stm_frames = 0
        sub, rel = self.create_subscription, QoSProfile(depth=50, reliability=ReliabilityPolicy.RELIABLE)
        self.init_subs = [sub(Ak45Feedback, "/can/ak45/feedback", self._on_feedback, qos_profile_sensor_data,
                              callback_group=self.cb)]
        self.init_subs.append(sub(PressureRaw, "/can/pressure_raw", self._on_pressure_raw, rel, callback_group=self.cb))
        for d in self.results:      # rclpy inspects the callback signature: no bare builtin methods
            self.init_subs.append(sub(CommandResult, f"/{d}/command_result", lambda m, q=self.results[d]: q.append(m),
                                      rel, callback_group=self.cb))
        if table:
            self.depth = self.K = None
            qos = qos_profile_sensor_data
            self.camera_subs = [
                sub(Image, DEPTH_TOPIC, lambda m: setattr(self, "depth", m), qos, callback_group=self.cb),
                sub(CameraInfo, INFO_TOPIC, lambda m: setattr(self, "K", np.array(m.k).reshape(3, 3)), qos,
                    callback_group=self.cb),
                sub(TFMessage, "/tf", self._on_tf, 100, callback_group=self.cb)]

    def _unlisten_camera(self):
        for s in self.camera_subs:
            self.destroy_subscription(s)
        self.camera_subs = []
        self.depth = None

    def _unlisten(self):
        self._unlisten_camera()
        for s in self.init_subs:
            self.destroy_subscription(s)
        self.init_subs = []

    def _blocks(self):
        return effective_blocks({v.key: v.value for v in self.status.values})

    def _window(self):
        """analyze_window over the next WINDOW_S, from the first sample on (none in 1 s: too few samples)."""
        end = time.monotonic() + WINDOW_S
        while not self.samples and time.monotonic() < end:
            time.sleep(0.01)
        start = time.monotonic()
        time.sleep(WINDOW_S)
        return analyze_window([s for (t, s) in list(self.samples) if t >= start])

    def _let_go(self):
        """The arm hangs, held by the motors: limp it shows where it really hangs. Returns the measured pose."""
        self._call("release", Trigger.Request())
        self._wait(lambda: "None" not in self._blocks().values(), SERVICE_TIMEOUT_S, "/can/status after the release")
        end = time.monotonic() + SETTLE_S
        while True:
            measured, why = self._window()
            if measured is not None:
                return measured
            if time.monotonic() >= end:
                raise InitError(f"let go to measure the zeros, but the arm does not hang still ({why}): it is limp, Init again")

    def _table_d(self, expect_m):
        self._wait(lambda: self.depth is not None and self.K is not None, DEPTH_TIMEOUT_S, "camera depth image")
        try:
            t = self.tf.lookup_transform("base_link", OPTICAL_FRAME, Time(), timeout=rclpy.duration.Duration(seconds=2.0))
        except Exception as e:
            raise InitError(f"no TF base_link -> {OPTICAL_FRAME}: {e}")
        q, p = t.transform.rotation, t.transform.translation
        x, y, z, w = q.x, q.y, q.z, q.w
        T = np.eye(4)
        T[:3, :3] = [[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                     [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                     [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]]
        T[:3, 3] = [p.x, p.y, p.z]
        img = self.depth
        depth = np.frombuffer(bytes(img.data), dtype=np.uint16).reshape(img.height, img.width)
        d, why = table_d_from_depth(depth, self.K, T)
        if d is None:
            raise InitError(why)
        if abs(d - expect_m) > TABLE_D_TOL_M:
            raise InitError(f"table height: shoulder axis -> table {d * 100:.1f} cm, expected "
                            f"{expect_m * 100:.2f} +- {TABLE_D_TOL_M * 100:.0f} cm (the height that was entered)")
        return d

    # ------------------------------------------------------------- /init
    def _on_init(self, req, res):
        res.table_d_m = math.nan
        if not self.busy.acquire(blocking=False):
            res.success, res.message = False, "init already running"
            return res
        try:
            self._listen(table=not req.skip_table_check)
            return self._run_init(req, res)
        finally:
            self._unlisten()
            self.busy.release()

    def _run_init(self, req, res):
        armed = False
        try:
            # 1. CAN bus
            self._wait(lambda: self.status is not None, SERVICE_TIMEOUT_S, "/can/status (is can_node running?)")
            if _level(self.status.level) >= _level(DiagnosticStatus.ERROR):
                raise InitError(f"CAN bus: {self.status.message}")
            # 2-3. feedback window
            measured, why = self._window()
            if measured is None:                 # also for a re-init that keeps every preset (final review #2)
                raise InitError(why)
            # 4. table height
            if not req.skip_table_check:
                res.table_d_m = self._table_d(req.table_d_m or TABLE_D_SPEC_M)
                self._unlisten_camera()
            # 5. presets
            presets, new, why2 = plan_presets(self._blocks(), self.presets, measured)
            if presets is None:
                raise InitError(why2)
            self._wait_devices_connected()
            if not req.skip_servos:              # servos have no feedback: a dead STM would look like a success
                end = time.monotonic() + STM_TIMEOUT_S
                while self.stm_frames == 0 and time.monotonic() < end:
                    time.sleep(0.02)
                if self.stm_frames == 0:
                    raise InitError(f"STM not answering: no pressure frame (0x006) in {STM_TIMEOUT_S:.0f} s; reset the "
                                    "STM (nothing changed). The arm alone: skip_servos")
            # the last check before something changes: a hanging arm is let go and measured again
            if let_go(self._blocks(), self.presets, measured):
                measured = self._let_go()
                presets, new, why2 = plan_presets(self._blocks(), self.presets, measured)
                if presets is None:
                    raise InitError(why2)
            # 6-7. presets, arm
            self._call("ak45", SetPreset.Request(preset_deg=presets))
            self._call("finger", SetPreset.Request(preset_deg=[]))
            self._call("servo", SetPreset.Request(preset_deg=[]))
            self._call("arm", Trigger.Request())
            armed = True
            # 8. AK45 hold where the arm is now
            self._wait(lambda: len(self.samples) > 0, 1.0, "AK45 feedback")
            pos = self.samples[-1][1].position_deg
            q, why3 = hold_targets(self.ak45, pos, presets)
            if q is None:
                raise InitError(why3)
            self._command("ak45", [j.joint for j in self.ak45], q, [1, 2, 3, 4])
            # 9. servo start pose (jumps: someone must be watching); not while calibrating, one by one from the page then
            servos = not req.skip_servos and at_hanging(q)
            if servos:
                self._command("finger", self.fingers, [0.0] * len(self.fingers), [0, 1, 2, 3, 4, 5])
                self._command("servo", self.servos, [0.0] * len(self.servos), [6, 7, 8, 9])
            self.presets = {i: p for i, p in zip((1, 2, 3, 4), presets)}
            self.preset_pub.publish(Float64MultiArray(data=[float(p) for p in presets]))
            res.success = True
            res.ak45_preset_deg = list(presets)
            res.message = (f"ready: presets {[round(p, 2) for p in presets]} deg "
                           f"(measured motors {new or 'none'}), table "
                           + ("skipped" if req.skip_table_check else f"{res.table_d_m * 100:.1f} cm")
                           + ("" if servos else ", servos not moved" if req.skip_servos
                              else ", servos not moved: the arm is up (lower it)"))
            self.get_logger().info(res.message)
        except Exception as e:                   # InitError, or a bug: never let it escape the service callback
            res.success = False
            res.message = str(e) if isinstance(e, InitError) else f"internal error: {e!r}"
            self.get_logger().error(f"/init failed: {res.message}")
            if armed:
                try:
                    self._call("estop", Trigger.Request())
                except Exception as e2:
                    self.get_logger().error(f"estop after failed init also failed: {e2!r}")
        return res


def main():
    rclpy.init()
    node = None
    try:
        node = InitService()
        ex = MultiThreadedExecutor(num_threads=4)
        ex.add_node(node)
        ex.spin()
    except (KeyboardInterrupt, ExternalShutdownException):
        pass
    finally:
        if node is not None:
            node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()
