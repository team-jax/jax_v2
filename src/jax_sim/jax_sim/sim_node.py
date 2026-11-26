"""sim_node: a MuJoCo robot that looks like the real hardware to the stack.

- vcan0 (parameter can_interface): fake AK45 x4 and STM32 board (ak45_emu, stm_emu).
- RealSense-like topics /camera/camera/... rendered from the jax_description camera pose.
- Ground truth only on /sim/truth/* (the stack must not use it); /sim/reset, /sim/fault.
Runs in wall-clock real time (the stack uses wall time). Threads: physics (0.002 s steps,
catch-up capped), CAN (receive + 50 Hz feedback + 10 Hz pressure by wall clock); rendering,
truth, status and the optional viewer run on the ROS executor (main thread, owns the GL context).
"""
import os

# The camera always renders offscreen with EGL, whatever MUJOCO_GL the environment has: with
# MUJOCO_GL=glfw and no reachable X server MuJoCo aborts the process. The passive viewer uses
# GLFW on its own, independent of this setting. Must be set before mujoco is imported.
os.environ["MUJOCO_GL"] = "egl"

import math  # noqa: E402
import socket  # noqa: E402
import sys
import threading
import time

import can
import numpy as np
import rclpy
from ament_index_python.packages import get_package_share_directory
from diagnostic_msgs.msg import DiagnosticArray, DiagnosticStatus, KeyValue
from geometry_msgs.msg import PoseStamped
from rclpy.executors import ExternalShutdownException
from rclpy.node import Node
from rclpy.qos import QoSProfile, ReliabilityPolicy, qos_profile_sensor_data
from sensor_msgs.msg import CameraInfo, Image, JointState
from std_msgs.msg import Float64MultiArray

from jax_common.joints import JointTable, default_table_path
from jax_interfaces.srv import SimFault, SimReset
from jax_sim.ak45_emu import Ak45Emulator
from jax_sim.camera import CX, CY, FX, FY, HEIGHT, WIDTH, SimCamera, optical_pose_world
from jax_sim.cube import sample_cube
from jax_sim.stm_emu import StmEmulator
from jax_sim.world import TIMESTEP, World, WorldParams

FEEDBACK_PERIOD = 0.02          # AK45 feedback 50 Hz
PRESSURE_PERIOD = 0.1           # STM pressure frame every 100 ms
BOOT_S = 0.5                    # AK45 feedback silent after a power cycle
MAX_CATCH_UP = 50               # physics steps per wake-up before giving up on real time
SETTLE_S = 3.0                  # let the limp arm come to rest at start and after a reset


class SimNode(Node):
    def __init__(self):
        super().__init__("sim_node")
        p = self.declare_parameter
        self.iface = p("can_interface", "vcan0").value
        seed = int(p("seed", 0).value)
        hold = float(p("hold_timeout_s", 0.5).value)
        viewer = bool(p("viewer", False).value)
        render_hz = float(p("render_hz", 30.0).value)
        truth_hz = float(p("truth_hz", 30.0).value)
        joints_file = p("joints_file", "").value or default_table_path()
        random_cube = bool(p("random_cube", True).value)

        # one simulator per CAN interface (same idea as can_node's lock)
        self._lock_sock = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        try:
            self._lock_sock.bind("\0jax_sim_" + self.iface)
        except OSError:
            raise RuntimeError(f"another sim_node already runs on {self.iface}")

        share = get_package_share_directory("jax_description")
        self.table = JointTable.load(joints_file)
        self.rng = np.random.default_rng(seed)
        self.mask = np.load(os.path.join(get_package_share_directory("jax_sim"), "deploy", "reach_mask_v65.npz"))
        self.world = World.build(os.path.join(share, "robot_v3"), self.table, WorldParams())
        self.ak45 = Ak45Emulator(self.table, self._new_offsets(), hold_timeout_s=hold)
        self.stm = StmEmulator(self.table)
        self.camera = SimCamera(self.world, *optical_pose_world(os.path.join(share, "urdf", "jax.urdf.xacro")))
        try:
            self.bus = can.Bus(interface="socketcan", channel=self.iface)
        except (OSError, can.CanError) as e:
            raise RuntimeError(f"cannot open {self.iface}: {e}")

        self.mu = threading.Lock()
        self.running = True
        self.boot_until = {i: time.monotonic() + BOOT_S for i in (1, 2, 3, 4)}   # per AK45
        self.sim_time = 0.0
        self.rtf = 1.0
        if random_cube:
            self._place_random_cube()
        self._power_on_pose()

        rel = QoSProfile(depth=10, reliability=ReliabilityPolicy.RELIABLE)
        self.pub_color = self.create_publisher(Image, "/camera/camera/color/image_raw", qos_profile_sensor_data)
        self.pub_depth = self.create_publisher(Image, "/camera/camera/aligned_depth_to_color/image_raw",
                                               qos_profile_sensor_data)
        self.pub_cinfo = self.create_publisher(CameraInfo, "/camera/camera/color/camera_info", qos_profile_sensor_data)
        self.pub_dinfo = self.create_publisher(CameraInfo, "/camera/camera/aligned_depth_to_color/camera_info",
                                               qos_profile_sensor_data)
        self.pub_cube = self.create_publisher(PoseStamped, "/sim/truth/cube", rel)
        self.pub_joints = self.create_publisher(JointState, "/sim/truth/joint_states", rel)
        self.pub_pads = self.create_publisher(Float64MultiArray, "/sim/truth/pad_force", rel)
        self.pub_status = self.create_publisher(DiagnosticArray, "/sim/status", rel)
        self.create_service(SimReset, "/sim/reset", self._on_reset)
        self.create_service(SimFault, "/sim/fault", self._on_fault)
        self.create_timer(1.0 / render_hz, self._render)
        self.create_timer(1.0 / truth_hz, self._truth)
        self.create_timer(0.5, self._status)

        self.viewer = None
        if viewer:
            try:
                # MuJoCo exits the whole process if GLFW cannot start (no display), so check first
                import glfw
                if not glfw.init():
                    raise RuntimeError("GLFW cannot initialise (no DISPLAY / window system?)")
                import mujoco.viewer
                self.viewer = mujoco.viewer.launch_passive(self.world.model, self.world.data)
                self.create_timer(1.0 / 60.0, self._sync_viewer)
            except Exception as e:      # no display, no GL window system, ...
                self.get_logger().warn(f"viewer disabled, running headless: {e}")

        self.threads = [threading.Thread(target=self._physics_loop, daemon=True),
                        threading.Thread(target=self._can_loop, daemon=True)]
        for t in self.threads:
            t.start()
        self.get_logger().info(f"sim_node on {self.iface}: AK45 power-on offsets "
                               + ", ".join(f"{i}: {o:.1f} deg" for i, o in self.ak45.offsets_deg.items()))

    # --------------------------------------------------------------- helpers
    def _new_offsets(self):
        return {i: float(self.rng.uniform(-180.0, 180.0)) for i in (1, 2, 3, 4)}

    def _place_random_cube(self):
        self.world.place_cube(*sample_cube(self.rng, self.mask))

    def _power_on_pose(self):
        """AK45s limp, servos at their power-on pose, everything at rest."""
        t = {j.joint: None for j in self.table.joints if j.kind == "ak45"}
        t.update(self.stm.targets())
        self.world.set_targets(t)
        self.world.settle(SETTLE_S)

    def _apply_targets(self, now):
        self.ak45.step(TIMESTEP, now, self.world.q())
        t = self.ak45.targets()
        t.update(self.stm.targets())
        self.world.set_targets(t)

    # --------------------------------------------------------------- threads
    def _physics_loop(self):
        start_wall = time.monotonic()
        steps = 0
        window = (start_wall, 0)
        while self.running:
            now = time.monotonic()
            due = int((now - start_wall) / TIMESTEP)
            n = min(due - steps, MAX_CATCH_UP)
            if due - steps > MAX_CATCH_UP:              # cannot keep up: drop the backlog (slower than real time)
                steps = due - MAX_CATCH_UP
            try:
                for _ in range(max(0, n)):
                    with self.mu:                       # per step: never block CAN for long
                        self._apply_targets(now)
                        self.world.step()
                        self.sim_time += TIMESTEP
            except Exception as e:                      # keep the simulator alive, say why
                self.get_logger().error(f"physics step failed: {e!r}", throttle_duration_sec=5.0)
            steps += max(0, n)
            if now - window[0] >= 1.0:
                self.rtf = (self.sim_time - window[1]) / (now - window[0])
                window = (now, self.sim_time)
            time.sleep(max(0.0, start_wall + (steps + 1) * TIMESTEP - time.monotonic()))

    def _can_loop(self):
        next_fb = time.monotonic()
        next_pr = next_fb
        while self.running:
            try:
                next_fb, next_pr = self._can_once(next_fb, next_pr)
            except Exception as e:                      # a bad frame/fault must not kill the bus
                self.get_logger().error(f"CAN loop: {e!r}", throttle_duration_sec=5.0)
                time.sleep(0.01)

    def _can_once(self, next_fb, next_pr):
        msg = self.bus.recv(timeout=0.002)
        now = time.monotonic()
        if msg is not None and not msg.is_error_frame:
            with self.mu:
                booting = self.boot_until.get(msg.arbitration_id & 0xFF, 0.0) > now
                if not (msg.is_extended_id and booting):       # a booting AK45 ignores commands
                    self.ak45.on_frame(msg.arbitration_id, msg.is_extended_id, bytes(msg.data), now)
                self.stm.on_frame(msg.arbitration_id, msg.is_extended_id, bytes(msg.data))
        out = []
        if now >= next_fb:
            next_fb = max(next_fb + FEEDBACK_PERIOD, now - FEEDBACK_PERIOD)
            with self.mu:
                frames = self.ak45.feedback_frames(self.world.q(), self.world.qd(), self.world.tau())
            out += [f for f in frames if self.boot_until[f[0] & 0xFF] <= now]   # silent while booting
        if now >= next_pr:
            next_pr = max(next_pr + PRESSURE_PERIOD, now - PRESSURE_PERIOD)
            with self.mu:
                out.append(self.stm.pressure_frame(self.world.pad_forces()))
        for arb, ext, data in out:
            try:
                self.bus.send(can.Message(arbitration_id=arb, is_extended_id=ext, data=data))
            except can.CanError as e:
                self.get_logger().warn(f"CAN send failed: {e}", throttle_duration_sec=5.0)
        return next_fb, next_pr

    # --------------------------------------------------------------- ROS timers
    def _image(self, stamp, arr, encoding, step):
        m = Image()
        m.header.stamp, m.header.frame_id = stamp, "camera_color_optical_frame"
        m.height, m.width, m.encoding, m.is_bigendian, m.step = HEIGHT, WIDTH, encoding, 0, step
        m.data = arr.tobytes()
        return m

    def _info(self, stamp):
        m = CameraInfo()
        m.header.stamp, m.header.frame_id = stamp, "camera_color_optical_frame"
        m.height, m.width, m.distortion_model = HEIGHT, WIDTH, "plumb_bob"
        m.d = [0.0] * 5
        m.k = [FX, 0.0, CX, 0.0, FY, CY, 0.0, 0.0, 1.0]
        m.r = [1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0]
        m.p = [FX, 0.0, CX, 0.0, 0.0, FY, CY, 0.0, 0.0, 0.0, 1.0, 0.0]
        return m

    def _render(self):
        with self.mu:
            self.camera.capture()               # fast: copies the state into the scenes
        rgb, depth = self.camera.draw()         # slow GPU/llvmpipe work, without the lock
        stamp = self.get_clock().now().to_msg()
        self.pub_color.publish(self._image(stamp, rgb, "rgb8", WIDTH * 3))
        self.pub_depth.publish(self._image(stamp, depth, "16UC1", WIDTH * 2))
        info = self._info(stamp)
        self.pub_cinfo.publish(info)
        self.pub_dinfo.publish(info)

    def _truth(self):
        with self.mu:
            pos, quat = self.world.cube_pose()
            q = self.world.q()
            pads = self.world.pad_forces()
        stamp = self.get_clock().now().to_msg()
        c = PoseStamped()
        c.header.stamp, c.header.frame_id = stamp, "world"
        c.pose.position.x, c.pose.position.y, c.pose.position.z = (float(v) for v in pos)
        c.pose.orientation.w, c.pose.orientation.x, c.pose.orientation.y, c.pose.orientation.z = (float(v) for v in quat)
        self.pub_cube.publish(c)
        j = JointState()
        j.header.stamp = stamp
        j.name = list(q)
        j.position = [float(v) for v in q.values()]
        self.pub_joints.publish(j)
        self.pub_pads.publish(Float64MultiArray(data=[float(v) for v in pads]))

    def _status(self):
        s = DiagnosticStatus(name="sim_node", hardware_id=self.iface)
        kv = [KeyValue(key="realtime_factor", value=f"{self.rtf:.3f}")]
        with self.mu:
            for i, off in self.ak45.offsets_deg.items():
                kv.append(KeyValue(key=f"ak45_{i}_powered", value=str(self.ak45.powered(i)).lower()))
                kv.append(KeyValue(key=f"ak45_{i}_offset_deg", value=f"{off:.4f}"))
        s.values = kv
        if self.rtf < 0.9:
            s.level, s.message = DiagnosticStatus.WARN, f"slower than real time ({self.rtf:.2f}x)"
        else:
            s.level, s.message = DiagnosticStatus.OK, "ok"
        a = DiagnosticArray()
        a.header.stamp = self.get_clock().now().to_msg()
        a.status = [s]
        self.pub_status.publish(a)

    def _sync_viewer(self):
        if self.viewer is not None and self.viewer.is_running():
            with self.mu:
                self.viewer.sync()

    # --------------------------------------------------------------- services
    def _on_reset(self, req, res):
        if not req.random_cube and not all(math.isfinite(v) for v in (req.x, req.y, req.yaw_deg)):
            res.success, res.message = False, "x, y, yaw_deg must be finite"
            return res
        with self.mu:
            if req.seed >= 0:
                self.rng = np.random.default_rng(req.seed)
            self.world.reset_robot()
            for i, off in self._new_offsets().items():
                self.ak45.power_cycle(i, off)
            self.stm = StmEmulator(self.table)
            self.boot_until = {i: time.monotonic() + BOOT_S for i in (1, 2, 3, 4)}
            if req.random_cube:
                self._place_random_cube()
            else:
                self.world.place_cube(req.x, req.y, math.radians(req.yaw_deg))
            self._power_on_pose()
            res.ak45_offset_deg = [self.ak45.offsets_deg[i] for i in (1, 2, 3, 4)]
        res.success, res.message = True, "robot power-cycled, cube placed"
        self.get_logger().info("reset: offsets " + ", ".join(f"{o:.1f}" for o in res.ak45_offset_deg))
        return res

    def _on_fault(self, req, res):
        if req.motor_id not in (1, 2, 3, 4):
            res.success, res.message = False, f"motor_id {req.motor_id} not in 1-4"
            return res
        with self.mu:
            try:
                if req.kind == "power_cycle":
                    self.ak45.power_cycle(req.motor_id, float(self.rng.uniform(-180.0, 180.0)))
                    self.boot_until[req.motor_id] = time.monotonic() + BOOT_S
                else:
                    self.ak45.set_fault(req.motor_id, req.kind, req.value)
            except ValueError as e:
                res.success, res.message = False, str(e)
                return res
        res.success, res.message = True, f"motor {req.motor_id}: {req.kind}"
        return res

    def shutdown(self):
        self.running = False
        for t in self.threads:
            t.join(timeout=1.0)
        self.bus.shutdown()
        if self.viewer is not None:
            self.viewer.close()


def main():
    rclpy.init()
    node = None
    rc = 0
    try:
        node = SimNode()
        rclpy.spin(node)
    except (KeyboardInterrupt, ExternalShutdownException):
        pass
    except RuntimeError as e:
        print(f"[sim_node] FATAL: {e}", file=sys.stderr, flush=True)
        rc = 1
    finally:
        if node is not None:
            node.shutdown()
            node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()
    sys.exit(rc)


if __name__ == "__main__":
    main()
