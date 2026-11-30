"""web_node: the browser dashboard's server (docs/superpowers/specs/2026-11-28-web-dashboard-design.md).

rclpy spins a SingleThreadedExecutor on a daemon thread; aiohttp runs on the main asyncio loop. Measured on the sim
stack (2026-11-28): ~12 % of one core with no browser (Python callbacks for ~180 msg/s; EventsExecutor made no
measurable difference here), ~22 % with one video viewer (the colour image is subscribed only while watched).
  GET /             static/index.html            GET /static/*      the page's files (three.js etc. vendored)
  GET /robot.urdf   jax_description via xacro    GET /meshes/{pkg}/{path}   meshes inside that package's share
  GET /video.mjpg   colour camera, 640x360 JPEG, <= 15 fps (a grey frame while there is no camera)
  GET /scene.json   the table box (jax_sim.world) and cube size, base_link
  GET /ws           state out at 15 Hz ({"type": "state", ...}); commands in; {"type": "reply", ...} out
Control page (2026-11-29): can0 status and bring-up, the robot stack (robot.launch.py) started / stopped from the page
(jax_web.stack, parameters manage_stack and stack_camera), one joint by hand (/ak45|finger|servo/command; the device
nodes apply limits and signs, can_node refuses before /init), AK45 feedback, raw pressure and command results.
Commands pass jax_web.commands.CommandGate first (whitelist, SIM-only ones, one grasp). stop is never queued; the
others run one at a time. A missing service or action server answers ok=false within REACH_S. The goal of a client
that has been gone DISCONNECT_CANCEL_S is canceled (the arm holds). The server only observes and forwards: if it
dies the stack runs on.
"""
import asyncio
import gzip
import json
import math
import os
import signal
import threading
import time
import uuid
from urllib.parse import urlsplit

import cv2
import numpy as np
import rclpy
from action_msgs.srv import CancelGoal
from aiohttp import WSMsgType, web
from ament_index_python.packages import get_package_share_directory
from diagnostic_msgs.msg import DiagnosticArray
from rclpy.action import ActionClient
from rclpy.executors import ExternalShutdownException, SingleThreadedExecutor
from rclpy.node import Node
from rclpy.qos import DurabilityPolicy, QoSProfile, ReliabilityPolicy, qos_profile_sensor_data
from rclpy.signals import SignalHandlerOptions
from rclpy.time import Time
from sensor_msgs.msg import CameraInfo, Image, JointState
from std_msgs.msg import String
from std_srvs.srv import Trigger
from tf2_ros import Buffer, TransformListener
from visualization_msgs.msg import Marker

from jax_common import preset
from jax_common.joints import JointTable, default_table_path
from jax_common.xacro_args import ENV as XACRO_ENV
from jax_interfaces.action import Grasp
from jax_interfaces.msg import Ak45Feedback, CommandResult, CubeState, Pressure, PressureRaw
from jax_interfaces.srv import Init, SetPreset, SimReset
from jax_policy.constants import CUBE_REF_XY
from jax_robot.grasp_logic import base_to_doc, doc_to_base
from jax_web import stack as stack_mod
from jax_web.reach import Reach
from jax_web.servo_cal import FINGER_IDS, SERVO_IDS, ServoCal
from jax_web.commands import CONTROL, CommandGate
from jax_web.state import STALE_S, StateModel
from jax_web.urdf import build_urdf, mesh_path, parse_xacro_args

STATE_HZ = 15.0
CANCEL_CHECK_HZ = 10.0
VIDEO_FPS = 15.0
VIDEO_W, VIDEO_H = 640, 360
IMAGE_TOPIC = "/camera/camera/color/image_raw"
INFO_TOPIC = "/camera/camera/color/camera_info"
BASE_FRAME = "base_link"
TF_HZ = 2.0
CUBE_M = 0.05
POLL_S = 0.02
REACH_S = 2.5            # a service / the action server must be there (and answer a goal / a cancel) within this
REPLY_S = {"stop": 3.0, "reset": 10.0, "init": 30.0}   # once reached: /init measures for several seconds
HOST_POLL_S = 1.0        # control page: can0 link and stack process status
CAN_UP_S = 95.0          # pkexec waits for the password dialog
WS_HEARTBEAT_S = 1.5     # ping every 1.5 s; no pong within 0.75 s -> the client is gone (laptop lid closed)
PLACEHOLDER_EVERY_S = 0.5
FIRST_FRAME_GRACE_S = 0.5


def _level(x):
    return x[0] if isinstance(x, (bytes, bytearray)) else int(x)


def json_safe(v):
    """NaN / inf -> None (the browser's JSON.parse refuses them)."""
    if isinstance(v, float):
        return v if math.isfinite(v) else None
    if isinstance(v, dict):
        return {k: json_safe(x) for k, x in v.items()}
    if isinstance(v, (list, tuple)):
        return [json_safe(x) for x in v]
    return v


def image_to_bgr(msg):
    """sensor_msgs/Image (rgb8, bgr8, rgba8, bgra8, mono8) -> HxWx3 BGR uint8, else None."""
    ch = {"rgb8": 3, "bgr8": 3, "rgba8": 4, "bgra8": 4, "mono8": 1}.get(msg.encoding)
    if ch is None or msg.height == 0 or msg.width == 0:
        return None
    a = np.frombuffer(bytes(msg.data), np.uint8)
    if a.size < msg.height * msg.step:
        return None
    a = a[:msg.height * msg.step].reshape(msg.height, msg.step)[:, :msg.width * ch].reshape(msg.height, msg.width, ch)
    conv = {"rgb8": cv2.COLOR_RGB2BGR, "rgba8": cv2.COLOR_RGBA2BGR, "bgra8": cv2.COLOR_BGRA2BGR,
            "mono8": cv2.COLOR_GRAY2BGR}.get(msg.encoding)
    return cv2.cvtColor(a, conv) if conv is not None else a


def fit(w, h, max_w=VIDEO_W, max_h=VIDEO_H):
    s = min(max_w / w, max_h / h)
    return max(1, round(w * s)), max(1, round(h * s))


def cancel_outcome(return_code, n_canceling):
    """(ok, message, release the grasp gate) for an action_msgs/CancelGoal answer. A goal the server no longer has
    (robot_service restarted mid-goal, or it ended and the result was lost) releases the gate, else 잡기 would stay
    locked until web_node restarts."""
    if n_canceling:
        return True, "canceling", False
    if return_code in (CancelGoal.Response.ERROR_UNKNOWN_GOAL_ID, CancelGoal.Response.ERROR_GOAL_TERMINATED):
        return False, "goal no longer on the server: grasp released", True
    return False, "cancel refused", False


def spin_resilient(ex, log, stopping=None):
    """ex.spin() until the executor or the context shuts down. A callback that raises is logged and the spin goes
    on: web_node only observes, one bad message must not freeze the page. While `stopping` is set an exception ends
    the spin quietly (rclpy's Executor.shutdown() destroys its guard condition under the waiting thread)."""
    while True:
        try:
            ex.spin()
            return
        except ExternalShutdownException:
            return
        except Exception as e:
            if stopping is not None and stopping.is_set():
                return
            log.error(f"callback failed: {e!r}", throttle_duration_sec=5.0)


def gzip_file(path):
    with open(path, "rb") as f:
        return gzip.compress(f.read(), 6)


def encode_jpeg(img, quality=75):
    ok, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, quality])
    return buf.tobytes() if ok else None


class WebNode(Node):
    def __init__(self):
        super().__init__("web_node")
        self.port = int(self.declare_parameter("port", 8080).value)
        self.host = str(self.declare_parameter("host", "0.0.0.0").value)
        xacro_text = str(self.declare_parameter("xacro_args", os.environ.get(XACRO_ENV, "")).value)
        table = JointTable.load(default_table_path())
        self.manage_stack = bool(self.declare_parameter("manage_stack", True).value)
        self.stack_camera = bool(self.declare_parameter("stack_camera", True).value)   # the page may choose per start
        self.stack_autostart = bool(self.declare_parameter("stack_autostart", False).value)   # compose.yaml: real
        state_dir = os.path.join(os.environ.get("ROS_HOME", os.path.expanduser("~/.ros")), "jax_web")
        os.makedirs(state_dir, exist_ok=True)
        self.stack = stack_mod.StackProcess(
            self._stack_cmd(self.stack_camera),
            os.path.join(state_dir, "stack.log"), os.path.join(state_dir, "stack.pid"),
            env=stack_mod.stack_env(os.environ))      # UDP for the stack, SHM only for the camera path
        try:                                  # manual grasp offsets the model accepts (the page checks before 잡기)
            self.reach = Reach.load()
        except Exception as e:                # never stop the page for this
            self.reach = None
            self.get_logger().warn(f"no reach mask: {e!r}")
        self.lock = threading.Lock()          # StateModel and the latest frame: ROS thread writes, loop reads
        self.state = StateModel([table.by_motor("ak45", i).joint for i in (1, 2, 3, 4)])
        self.frame = None                     # (counter, jpeg bytes), counter increases with each new frame
        self.frame_t = None
        self.frame_enc_t = 0.0
        self.video_clients = 0
        self.placeholder = encode_jpeg(np.full((VIDEO_H, VIDEO_W, 3), 64, np.uint8))
        self.xacro_args = None
        try:                                  # camera mount: env JAX_XACRO_ARGS, as robot_state_publisher / sim_node
            self.xacro_args = parse_xacro_args(xacro_text)
            self.urdf = build_urdf(self.xacro_args)
        except Exception as e:                # bad xacro arguments: the rest still works, /robot.urdf answers 500
            self.urdf = None
            self.get_logger().error(f"robot model (xacro args {xacro_text!r}): {e}")

        sub = self.create_subscription
        sub(DiagnosticArray, "/can/status", self._on_can_status, 10)
        sub(DiagnosticArray, "/sim/status", lambda _: self._with(self.state.on_sim_status, time.monotonic()), 10)
        sub(JointState, "/ak45/state",
            lambda m: self._with(self.state.on_ak45, list(m.name), list(m.position), time.monotonic()), 10)
        sub(Pressure, "/finger/pressure",
            lambda m: self._with(self.state.on_pressure, list(m.force_n), time.monotonic()), 10)
        sub(CubeState, "/vision/cube", self._on_vision, qos_profile_sensor_data)
        sub(JointState, "/joint_states",
            lambda m: self._with(self.state.on_joint_states, list(m.name), list(m.position)), 10)
        self.image_sub = None                 # only while /video.mjpg has a viewer (30 Hz frames cost CPU)
        self.ex = None                        # the executor (main): image subscription changes run in its thread
        sub(CameraInfo, INFO_TOPIC, self._on_camera_info, qos_profile_sensor_data)
        sub(Marker, "/robot/cube_marker", self._on_cube_marker, 10)
        sub(String, "/vision/info", self._on_vision_info, 10)
        sub(String, "/robot/calibration", self._on_calibration, QoSProfile(
            depth=1, reliability=ReliabilityPolicy.RELIABLE, durability=DurabilityPolicy.TRANSIENT_LOCAL))
        # control page
        sub(Ak45Feedback, "/can/ak45/feedback", self._on_feedback_msg, qos_profile_sensor_data)
        for dev in ("finger", "servo"):
            sub(JointState, f"/{dev}/state",
                lambda m: self._with(self.state.on_servo_state, list(m.name), list(m.position), time.monotonic()), 10)
        sub(PressureRaw, "/can/pressure_raw",
            lambda m: self._with(self.state.on_pressure_raw, list(m.data), time.monotonic()), 10)
        for src in ("ak45", "finger", "servo", "can"):
            sub(CommandResult, f"/{src}/command_result",
                lambda m, src=src: self._with(self.state.on_command_result, src, m.accepted, list(m.sent_id),
                                              m.reason, time.monotonic()), 10)
        self.joint_pub = {dev: self.create_publisher(JointState, f"/{dev}/command", 10)
                          for dev in ("ak45", "finger", "servo")}
        self.optical_frame = None             # from camera_info: no camera model name in this node
        self.tf = Buffer()
        self.tf_listener = TransformListener(self.tf, self)

        self.estop = self.create_client(Trigger, "/can/estop")
        self.release = self.create_client(Trigger, "/can/release")
        self.reset = self.create_client(SimReset, "/sim/reset")
        self.init = self.create_client(Init, "/init")
        self.action = ActionClient(self, Grasp, "/robot/grasp")

        # asyncio side (loop thread only)
        self.loop = None
        self.cal = ServoCal(table, str(self.declare_parameter("preset_file", os.environ.get(preset.ENV, "")).value))
        if self.cal.error:
            self.get_logger().error(f"servo preset: {self.cal.error}")
        self.gate = CommandGate(joint_table=table)
        self.set_preset = {dev: self.create_client(SetPreset, f"/{dev}/set_preset") for dev in ("finger", "servo")}
        self.joint_rows = [{"joint": j.joint, "name": j.name, "kind": j.kind, "id": j.id,
                            "dev": "ak45" if j.kind == "ak45" else "finger" if j.id < 6 else "servo",
                            "lo": j.limit_deg[0], "hi": j.limit_deg[1]} for j in table.joints]
        self.cmd_lock = None
        self.goal = None                      # ClientGoalHandle of the running grasp
        self.cancel_pending = False           # due_cancel fired before the goal was accepted
        self.sockets = set()
        self.gz = {}                          # mesh path -> gzip bytes (17 MB of Collada XML -> a few MB)
        self.tasks = set()
        self.stopping = False

    # ------------------------------------------------------------- ROS callbacks (executor thread)
    def _with(self, fn, *args, **kw):
        with self.lock:
            fn(*args, **kw)

    def _on_can_status(self, msg):
        if msg.status:
            s = msg.status[0]
            self._with(self.state.on_can_status, _level(s.level), {v.key: v.value for v in s.values},
                       time.monotonic())

    def _on_calibration(self, msg):
        try:
            self._with(self.state.on_calibration, json.loads(msg.data))
        except ValueError:
            pass

    def _on_vision_info(self, msg):
        try:
            self._with(self.state.on_vision_info, json.loads(msg.data), time.monotonic())
        except ValueError:
            pass

    def _on_vision(self, msg):
        valid = bool(msg.valid) and msg.header.frame_id == BASE_FRAME
        p = msg.position
        doc = base_to_doc([p.x, p.y, p.z]) if valid else None
        self._with(self.state.on_vision, valid, None if doc is None else (doc[0], doc[1]), msg.yaw_deg,
                   time.monotonic(), base_xyz=(p.x, p.y, p.z) if valid else None)

    def _on_feedback_msg(self, m):
        self._with(self.state.on_ak45_feedback, list(m.id), list(m.position_deg), list(m.current_a),
                   list(m.temperature_c), list(m.error), list(m.age_s), list(m.commandable), time.monotonic())

    def _on_camera_info(self, msg):
        self.optical_frame = msg.header.frame_id or None
        k = msg.k
        with self.lock:
            self.state.on_camera(time.monotonic())
            self.state.on_camera_info(msg.width, msg.height, k[0], k[4], k[2], k[5])

    def _on_cube_marker(self, msg):
        if msg.header.frame_id == BASE_FRAME and msg.action == Marker.ADD:
            p, q = msg.pose.position, msg.pose.orientation
            self._with(self.state.on_cube_used, (p.x, p.y, p.z), (q.x, q.y, q.z, q.w), time.monotonic())

    def _sync_image_sub(self):
        """Executor thread (Executor.create_task): subscribe to the colour image while someone watches."""
        want = self.video_clients > 0
        if want and self.image_sub is None:
            self.image_sub = self.create_subscription(Image, IMAGE_TOPIC, self._on_image, qos_profile_sensor_data)
        elif not want and self.image_sub is not None:
            self.destroy_subscription(self.image_sub)
            self.image_sub = None

    def _on_image(self, msg):
        now = time.monotonic()
        if self.video_clients <= 0 or now - self.frame_enc_t < 1.0 / VIDEO_FPS - 0.005:
            return
        img = image_to_bgr(msg)
        if img is None:
            return
        self.frame_enc_t = now
        small = cv2.resize(img, fit(img.shape[1], img.shape[0]), interpolation=cv2.INTER_AREA)
        jpeg = encode_jpeg(small)
        if jpeg is not None:
            with self.lock:
                self.frame = ((self.frame[0] + 1) if self.frame else 1, jpeg)
                self.frame_t = now

    def _on_feedback(self, fb):
        self._with(self.state.on_grasp_feedback, fb.feedback.stage, fb.feedback.t)

    # ------------------------------------------------------------- commands (loop thread)
    def mode(self):
        with self.lock:
            return self.state.snapshot(time.monotonic())["mode"]

    async def _wait(self, cond, timeout):
        end = time.monotonic() + timeout
        while not cond():
            if time.monotonic() >= end:
                return False
            await asyncio.sleep(POLL_S)
        return True

    async def _call(self, client, request, reply_s):
        if not await self._wait(client.service_is_ready, REACH_S):
            return False, f"{client.srv_name} not available"
        f = client.call_async(request)
        if not await self._wait(f.done, reply_s):
            client.remove_pending_request(f)
            return False, f"{client.srv_name}: no reply in {reply_s:g} s"
        r = f.result()
        return bool(r.success), str(r.message)

    async def _grasp(self, client_id, args):
        if not await self._wait(self.action.server_is_ready, REACH_S):
            return False, "/robot/grasp not available"
        goal = Grasp.Goal(cube_source=args["source"], dx_m=args["dx"], dy_m=args["dy"], yaw_deg=args["yaw"],
                          table_d_m=args.get("table_d_m", 0.0), hand_up_m=args.get("hand_up_m", 0.0), no_pressure=args.get("no_pressure", False),
                          grip=args.get("grip", 0.2))
        f = self.action.send_goal_async(goal, feedback_callback=self._on_feedback)
        if not await self._wait(f.done, REACH_S):
            # told the operator it failed: a goal accepted after all is canceled at once
            f.add_done_callback(lambda f: f.result().accepted and f.result().cancel_goal_async())
            return False, "/robot/grasp: no goal response"
        h = f.result()
        if not h.accepted:
            return False, "goal rejected (another goal running?)"
        self.goal = h
        self.gate.grasp_started(client_id)
        h.get_result_async().add_done_callback(
            lambda rf: self.loop.call_soon_threadsafe(self._grasp_finished, h, rf))
        if self.cancel_pending:
            self.cancel_pending = False
            h.cancel_goal_async()
        return True, "accepted"

    def _grasp_finished(self, h, rf):
        if h is not self.goal:                # released by a cancel without answer; the result came late
            return
        try:
            r = rf.result().result
            ok, stage, message = bool(r.success), str(r.stage), str(r.message)
        except Exception as e:
            ok, stage, message = False, "aborted", f"result lost: {e!r}"
        self._with(self.state.on_grasp_result, ok, stage, message)
        self.goal = None
        self.gate.grasp_ended()
        self.get_logger().info(f"grasp {stage}: {message}")
        self._broadcast({"type": "reply", "cmd": "grasp_result", "ok": ok, "stage": stage, "message": message})

    def _release(self, message):
        """Forget the running goal (no result will come): the gate lets a new grasp through."""
        self._with(self.state.on_grasp_result, False, "aborted", message)
        self.goal = None
        self.gate.grasp_ended()

    async def _cancel(self):
        h = self.goal
        if h is None:
            return False, "no goal yet"
        f = h.cancel_goal_async()
        if not await self._wait(f.done, REACH_S):
            # robot_service gone mid-goal: release the gate so a new grasp can be sent after a restart
            self._release("robot_service not answering")
            return False, "no cancel response: grasp released"
        r = f.result()
        ok, msg, release = cancel_outcome(r.return_code, len(r.goals_canceling))
        if release:
            self._release(msg)
        return ok, msg

    def _send_joint(self, args):
        m = JointState()
        m.header.stamp = self.get_clock().now().to_msg()
        m.name, m.position = [args["joint"]], [float(args["rad"])]
        pub = self.joint_pub[args["dev"]]
        if pub.get_subscription_count() < 1:
            return False, f"/{args['dev']}/command: no subscriber ({args['dev']}_node not running)"
        pub.publish(m)
        return True, f"{args['joint']} -> {math.degrees(args['rad']):.1f} deg sent (see command results)"

    async def _zero_here(self):
        """The servos' pose now is 0 from now on: saved, then told to the device nodes, then joint 0 (= the same angle)."""
        with self.lock:
            snap = self.state.snapshot(time.monotonic())
        if snap["stale"]["can"] or not snap["can"]["armed"] or snap["can"]["estop"]:
            return False, "not armed: Init first"
        old = dict(self.cal.zeros)
        zeros, why = self.cal.zeros_here(snap["servo_deg"])
        if zeros is None:
            return False, why
        changed = [i for i in zeros if zeros[i] != old[i]]
        if not changed:
            return True, "nothing to change"
        ok, msg = self.cal.save(zeros)
        if not ok:
            return False, msg
        for dev, ids in (("finger", FINGER_IDS), ("servo", SERVO_IDS)):
            if not any(i in ids for i in changed):
                continue
            ok, m = await self._call(self.set_preset[dev], SetPreset.Request(preset_deg=[zeros[i] for i in ids]), REACH_S)
            if not ok:
                return False, f"saved, but {dev}_node did not take it ({m}): Init again"
        for i in changed:                  # joint 0 is the angle it stands at: the nodes know the servo again
            j = self.cal.joint(i)
            self._with(self.state.servo_deg.pop, j.joint, None)
            self._send_joint({"dev": "finger" if i in FINGER_IDS else "servo", "joint": j.joint, "rad": 0.0})
        return True, "0°로 저장: " + ", ".join(f"{i}번 {zeros[i]:g}°" for i in changed)

    @staticmethod
    def _stack_cmd(camera):
        return ["ros2", "launch", "jax_bringup", "robot.launch.py", f"camera:={'true' if camera else 'false'}"]

    async def _control(self, action, args):
        """can_up / stack_start / stack_stop / stack_restart in a worker thread (they wait for subprocesses).
        stack_stop and stack_restart also stop a stack started outside the page (a terminal), as Ctrl-C would."""
        cam = args.get("camera")
        cmd = self._stack_cmd(self.stack_camera if cam is None else cam)
        if action == "can_up":
            run = stack_mod.can_up
        elif not self.manage_stack:
            return False, "this web_node does not manage the stack (parameter manage_stack false)"
        elif action == "stack_start":
            def run():
                return self.stack.start(cmd=cmd)
        elif action == "stack_restart":
            def run():
                return self.stack.restart(cmd=cmd)
        else:
            run = self.stack.stop
        try:
            return await asyncio.wait_for(self.loop.run_in_executor(None, run), CAN_UP_S)
        except asyncio.TimeoutError:
            return False, f"{action}: no answer in {CAN_UP_S:g} s"

    async def command(self, ws, client_id, cmd):
        name = cmd.get("cmd") if isinstance(cmd, dict) else None
        if name == "stop":                   # never waits behind another command
            ok, msg = await self._call(self.estop, Trigger.Request(), REPLY_S["stop"])
        elif name in CONTROL:                # checked under the lock, run outside it
            async with self.cmd_lock:
                d = self.gate.check(cmd, self.mode(), client_id, time.monotonic())
            ok, msg = (await self._control(d.action, d.args)) if d.ok else (False, d.reason)
        else:
            async with self.cmd_lock:
                d = self.gate.check(cmd, self.mode(), client_id, time.monotonic())
                if not d.ok:
                    ok, msg = False, d.reason
                elif d.action == "reset":
                    ok, msg = await self._call(self.reset, SimReset.Request(random_cube=True, seed=-1),
                                               REPLY_S["reset"])
                elif d.action == "init":
                    ok, msg = await self._call(self.init, Init.Request(skip_table_check=d.args["skip_table"],
                                                                       skip_servos=d.args["skip_servos"],
                                                                       table_d_m=d.args["table_d_m"]),
                                               REPLY_S["init"])
                    if ok:                     # /init puts the preset file's zeros into the device nodes
                        self.cal.reload()
                        if not d.args["skip_servos"] and "servos not moved" not in msg:
                            self._with(self.state.on_servo_init)
                elif d.action == "zero_here":
                    ok, msg = await self._zero_here()
                elif d.action == "joint":
                    ok, msg = self._send_joint(d.args)
                elif d.action == "place":
                    ok, msg = await self._call(self.reset, SimReset.Request(
                        random_cube=False, seed=-1, x=CUBE_REF_XY[0] + d.args["dx"], y=CUBE_REF_XY[1] + d.args["dy"],
                        yaw_deg=d.args["yaw"], keep_robot=True), REPLY_S["reset"])
                elif d.action == "release":
                    ok, msg = await self._call(self.release, Trigger.Request(), REPLY_S["stop"])
                elif d.action in ("grasp", "lower", "put", "calibrate"):
                    ok, msg = await self._grasp(client_id, d.args)
                    if not ok:
                        self.gate.grasp_ended()
                else:
                    ok, msg = await self._cancel()
        name = name if isinstance(name, str) else "?"
        self.get_logger().info(f"[{client_id[:8]}] {name}: {'ok' if ok else 'refused'} {msg}")
        await self._send(ws, {"type": "reply", "cmd": name, "ok": ok, "message": msg})

    # ------------------------------------------------------------- periodic (loop thread)
    async def _state_loop(self):
        while not self.stopping:
            with self.lock:
                snap = self.state.snapshot(time.monotonic())
            self._broadcast(dict(snap, servo_cal=self.cal.snapshot(), type="state"))
            await asyncio.sleep(1.0 / STATE_HZ)

    async def _cancel_loop(self):
        while not self.stopping:
            if self.gate.due_cancel(time.monotonic()):
                self.get_logger().warn("grasping client gone for 2 s: canceling the goal (arm holds)")
                if self.goal is not None:
                    self.goal.cancel_goal_async()
                else:
                    self.cancel_pending = True
            await asyncio.sleep(1.0 / CANCEL_CHECK_HZ)

    def _poll_host(self):
        st = dict(self.stack.status(), camera_default=self.stack_camera) if self.manage_stack else None
        return stack_mod.can_info(), st

    async def _host_loop(self):
        while not self.stopping:
            try:
                can0, st = await self.loop.run_in_executor(None, self._poll_host)
                self._with(self.state.on_host, can0, st)
            except Exception as e:             # never stop the page for this
                self.get_logger().error(f"host status: {e!r}", throttle_duration_sec=10.0)
            await asyncio.sleep(HOST_POLL_S)

    async def _tf_loop(self):
        while not self.stopping:
            frame = self.optical_frame
            if frame:
                try:
                    t = self.tf.lookup_transform(BASE_FRAME, frame, Time()).transform
                    p, q = t.translation, t.rotation
                    self._with(self.state.on_camera_pose, (p.x, p.y, p.z), (q.x, q.y, q.z, q.w))
                except Exception:              # not (yet) in TF: the frustum is not drawn
                    pass
            await asyncio.sleep(1.0 / TF_HZ)

    def _spawn(self, coro):
        t = asyncio.ensure_future(coro)
        self.tasks.add(t)
        t.add_done_callback(self.tasks.discard)
        return t

    async def _send_text(self, ws, text):
        if ws.closed:
            return
        try:
            await asyncio.wait_for(ws.send_str(text), 1.0)
        except (ConnectionError, RuntimeError, asyncio.TimeoutError):
            pass

    async def _send(self, ws, msg):
        await self._send_text(ws, json.dumps(json_safe(msg)))

    def _broadcast(self, msg):
        text = json.dumps(json_safe(msg))
        for ws in list(self.sockets):
            self._spawn(self._send_text(ws, text))

    # ------------------------------------------------------------- HTTP (loop thread)
    def static_dir(self):
        return os.path.join(get_package_share_directory("jax_web"), "static")

    async def index(self, request):
        p = os.path.join(self.static_dir(), "index.html")
        if not os.path.isfile(p):
            raise web.HTTPNotFound()
        return web.FileResponse(p, headers={"Cache-Control": "no-cache"})

    async def robot_urdf(self, request):
        if self.urdf is None:
            raise web.HTTPInternalServerError(text="robot model failed to build (see web_node log)")
        return web.Response(text=self.urdf, content_type="application/xml")

    async def scene(self, request):
        try:                                   # the simulator's table, also drawn for the real robot
            from jax_sim.world import CUBE_HALF, TABLE_CENTER, TABLE_HALF
        except Exception:
            return web.json_response({"table": None, "cube_m": CUBE_M})
        o = doc_to_base(np.zeros(3))
        half = np.abs(doc_to_base(np.asarray(TABLE_HALF, float)) - o)     # base and document differ by 90 deg
        return web.json_response({"table": {"center": [float(v) for v in doc_to_base(TABLE_CENTER)],
                                            "half": [float(v) for v in half]},
                                  "cube_m": 2.0 * float(CUBE_HALF)})

    async def reach_grid(self, request):
        """reach_mask_v65 for the manual panel's map (README 10)."""
        if self.reach is None:
            raise web.HTTPServiceUnavailable(text="no reach mask (jax_policy deploy tables)")
        return web.json_response(self.reach.grid())

    async def reachable(self, request):
        """Would robot_service accept a manual cube at offset (dx, dy) m? The same check (Tables.reachable)."""
        if self.reach is None:
            raise web.HTTPServiceUnavailable(text="no reach mask (jax_policy deploy tables)")
        try:
            dx, dy = float(request.query["dx"]), float(request.query["dy"])
        except (KeyError, ValueError):
            raise web.HTTPBadRequest(text="dx and dy: numbers (m)")
        if not (math.isfinite(dx) and math.isfinite(dy)):
            raise web.HTTPBadRequest(text="dx and dy: finite numbers (m)")
        return web.json_response({"dx": dx, "dy": dy, "ok": self.reach.check(dx, dy)})

    async def joints(self, request):
        """The joint table for the control page's manual sliders (effective limits, robot degrees)."""
        return web.json_response({"joints": self.joint_rows})

    async def mesh(self, request):
        p = mesh_path(request.match_info["pkg"], request.match_info["path"])
        if p is None:
            raise web.HTTPNotFound()
        headers = {"Cache-Control": "max-age=3600"}
        if not p.lower().endswith((".dae", ".obj")) or "gzip" not in request.headers.get("Accept-Encoding", ""):
            return web.FileResponse(p, headers=headers)
        if p not in self.gz:                  # text meshes: compressed once (worker thread), then from memory
            self.gz[p] = await self.loop.run_in_executor(None, gzip_file, p)
        return web.Response(body=self.gz[p], content_type="application/octet-stream",
                            headers=dict(headers, **{"Content-Encoding": "gzip"}))

    async def video(self, request):
        resp = web.StreamResponse(headers={"Content-Type": "multipart/x-mixed-replace; boundary=frame",
                                           "Cache-Control": "no-cache, no-store"})
        await resp.prepare(request)
        self.video_clients += 1
        self.ex.create_task(self._sync_image_sub)
        start, last_id, last_t = time.monotonic(), None, 0.0
        try:
            while not self.stopping:
                now = time.monotonic()
                with self.lock:
                    frame, frame_t = self.frame, self.frame_t
                fresh = frame is not None and frame_t is not None and now - frame_t <= STALE_S
                jpeg = None
                if fresh and frame[0] != last_id:
                    last_id, jpeg = frame[0], frame[1]
                elif not fresh and now - start >= FIRST_FRAME_GRACE_S and now - last_t >= PLACEHOLDER_EVERY_S:
                    jpeg = self.placeholder
                if jpeg is not None:
                    await resp.write(b"--frame\r\nContent-Type: image/jpeg\r\nContent-Length: %d\r\n\r\n"
                                     % len(jpeg) + jpeg + b"\r\n")
                    last_t = now
                await asyncio.sleep(1.0 / VIDEO_FPS / 2)
        except (ConnectionError, RuntimeError):
            pass
        finally:
            self.video_clients -= 1
            self.ex.create_task(self._sync_image_sub)
        return resp

    async def websocket(self, request):
        origin = request.headers.get("Origin")
        if origin and urlsplit(origin).netloc != request.host:
            # a browser sends Origin: another site open in the operator's browser must not drive the robot
            raise web.HTTPForbidden(text="cross-origin WebSocket refused")
        ws = web.WebSocketResponse(heartbeat=WS_HEARTBEAT_S)
        await ws.prepare(request)
        client_id = request.query.get("client") or uuid.uuid4().hex
        self.sockets.add(ws)
        self.gate.client_connected(client_id, time.monotonic())
        try:
            async for msg in ws:
                if msg.type == WSMsgType.TEXT:
                    try:
                        cmd = json.loads(msg.data)
                    except ValueError:
                        cmd = None
                    self._spawn(self.command(ws, client_id, cmd))
        finally:
            self.sockets.discard(ws)
            self.gate.client_disconnected(client_id, time.monotonic())
        return ws

    def app(self):
        app = web.Application()
        app.router.add_get("/", self.index)
        if os.path.isdir(self.static_dir()):
            app.router.add_static("/static/", self.static_dir(), show_index=False)
        app.router.add_get("/robot.urdf", self.robot_urdf)
        app.router.add_get("/scene.json", self.scene)
        app.router.add_get("/joints.json", self.joints)
        app.router.add_get("/reach.json", self.reach_grid)
        app.router.add_get("/reachable", self.reachable)
        app.router.add_get("/meshes/{pkg}/{path:.+}", self.mesh)
        app.router.add_get("/video.mjpg", self.video)
        app.router.add_get("/ws", self.websocket)
        return app

    async def _autostart(self):
        """The stack with the page (compose.yaml: real). Nothing moves before Init."""
        ok, msg = await self._control("stack_start", {})
        self.get_logger().info(f"stack autostart: {'ok' if ok else 'failed'} {msg}")

    async def serve(self):
        self.loop = asyncio.get_running_loop()
        self.cmd_lock = asyncio.Lock()
        done = asyncio.Event()
        for s in (signal.SIGINT, signal.SIGTERM):
            self.loop.add_signal_handler(s, done.set)
        runner = web.AppRunner(self.app(), shutdown_timeout=1.0)
        await runner.setup()
        await web.TCPSite(runner, self.host, self.port).start()
        self.get_logger().info(f"web_node on http://{self.host}:{self.port}")
        periodic = [self._spawn(self._state_loop()), self._spawn(self._cancel_loop()), self._spawn(self._tf_loop()),
                    self._spawn(self._host_loop())]
        if self.stack_autostart and self.manage_stack:
            self._spawn(self._autostart())
        await done.wait()
        self.stopping = True
        for t in periodic:
            t.cancel()
        for ws in list(self.sockets):
            try:
                await asyncio.wait_for(ws.close(), 1.0)
            except (asyncio.TimeoutError, ConnectionError, RuntimeError):
                pass
        await runner.cleanup()


def main(args=None):
    rclpy.init(args=args, signal_handler_options=SignalHandlerOptions.NO)
    node = WebNode()
    ex = node.ex = SingleThreadedExecutor()
    ex.add_node(node)
    stopping = threading.Event()
    spin = threading.Thread(target=spin_resilient, args=(ex, node.get_logger(), stopping), daemon=True)
    spin.start()
    try:
        asyncio.run(node.serve())
    finally:
        # the spin thread must be out of rclpy before the node and context go (else std::terminate at exit)
        stopping.set()
        ex.shutdown()
        spin.join(timeout=2.0)
        node.destroy_node()
        rclpy.try_shutdown()


if __name__ == "__main__":
    main()
