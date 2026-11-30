"""robot_service: /robot/grasp (docs/ARCHITECTURE.md §5.5, plan 5 Task 3).

One goal at a time. The execute callback (async) checks the start conditions, builds a jax_policy Chain and
awaits the run's end; a 60 Hz timer steps the chain, sends the 14 targets to /ak45|finger|servo/command and
checks every /{dev}/command_result. On any stop condition the timer simply stops sending: can_node keeps
re-sending the last AK45 targets and the servos keep their last PWM, so the arm holds where it is (§8 rule 5).

Executor: rclpy EventsExecutor, one thread for every callback. A MultiThreadedExecutor spent most of its time
rebuilding wait sets in Python and handing callbacks between threads; under load the tick fell to 11-19 Hz
(chain time 0.2-0.3x wall time). Nothing here may block: the execute callback awaits, it never sleeps.

Start (else aborted, nothing sent): /can/status OK/WARN, armed, not e-stopped; all 14 joints within 3 deg of 0
(AK45 measured, servos last sent: the chain starts from the hanging pose); fresh /finger/pressure (waited for); a cube from
the goal's source (vision: valid frame <= 0.5 s old; sim_truth: message <= 0.5 s old; manual: in reach_mask).
Stop: cancel -> canceled; /can/status ERROR / estop / not armed, a command rejected or not sent or without a
result within 0.5 s, AK45 tracking error > 10 deg for 0.5 s, pressure older than 10 s, ChainError, cube
missing > 120 steps in raise/settle/push -> aborted; chain failed -> failed; done -> success.
Lower (cube_source "lower"): the sent targets of the last run played backward to the hanging pose (LowerPath), with
the same stop conditions and pause; a STOP is cleared first (/can/arm) when no motor rebooted.
Pause: pressure older than 0.5 s -> nothing is sent and the chain does not advance until the next frame.
"""
import json
import math
import threading
import time

import numpy as np
import rclpy
from diagnostic_msgs.msg import DiagnosticArray, DiagnosticStatus
from geometry_msgs.msg import PoseStamped
from rclpy.action import ActionServer, CancelResponse, GoalResponse
from rclpy.executors import ExternalShutdownException
from rclpy.experimental import EventsExecutor
from rclpy.node import Node
from rclpy.qos import DurabilityPolicy, QoSProfile, ReliabilityPolicy, qos_profile_sensor_data
from rclpy.task import Future
from sensor_msgs.msg import JointState
from std_msgs.msg import Float64MultiArray, String
from std_srvs.srv import Trigger
from visualization_msgs.msg import Marker

from jax_common import preset
from jax_common.joints import JointTable, default_table_path, with_zero
from jax_interfaces.action import Grasp
from jax_interfaces.srv import HandOffset
from jax_interfaces.msg import CommandResult, CubeState, Pressure
from jax_policy.chain import Chain, ChainError, StepInput
from jax_policy.constants import CUBE_REF_XY, DT, D_SPEC, JOINTS, LIMITS_V3_RAD
from jax_policy.kinematics import Kinematics
from jax_policy.paths import default_deploy_dir, default_urdf
from jax_policy.policy import OnnxPolicy
from jax_policy.place import Held, approach, plan_place
from jax_policy.grasp import grip_limit
from jax_policy.table_shift import ShiftedChain
from jax_policy.tables import Tables
from jax_robot.grasp_logic import (CAL_CELLS, CAL_UP_M, Calibration, CarryJudge, GraspError, LowerPath, ManualCube, ResultCheck, SimTruthCube, TrackingMonitor,
                                   VisionCube, can_status_problem, check_start, cube_height_problem, doc_to_base, hand_up,
                                   base_to_doc_vector, zero_lost,
                                   lower_arm_problem, lower_start_problem, table_dz)

RESULT_TIMEOUT_S = 0.5
# 사용자 결정 2026-11-29 (ARCHITECTURE §9 #18): 실물 STM 이 0x006 을 0.7~8.5 s 씩 빼먹는다. 늦으면 잡기를 끊지 않고
# 그 자리에서 기다렸다가(아무것도 보내지 않음) 다음 프레임부터 이어서 한다. LOST 를 넘기면 중단.
PRESSURE_STALE_S = 0.5
PRESSURE_LOST_S = 10.0
PLAN_TIMEOUT_S = 10.0
CAL_STILL_S, CAL_TIMEOUT_S = 1.0, 4.0     # the arm has stopped; /vision/hand_offset answers
CAL_ZERO_DEG = 0.3                        # an AK45 zero that moved more than this since the calibration voids it (3 mm at the hand)
AK45_STALE_S = 0.5
STATUS_WAIT_S = 2.0
MISSING_LIMIT = 120              # 2 s without a cube measurement (raise, settle, push only; TODO #9)
MISSING_STAGES = ("raise", "settle", "push")
FEEDBACK_EVERY = 6               # 10 Hz
DEVICES = ("ak45", "finger", "servo")
CUBE_SIZE_M = 0.05
TABLE_Z_BASE = 0.740             # the trained table top in base_link


def _level(x):
    return x[0] if isinstance(x, (bytes, bytearray)) else int(x)


def _stamp_s(stamp) -> float:
    return stamp.sec + stamp.nanosec * 1e-9


class _Run:
    """State of the goal being executed."""

    def __init__(self, goal_handle, chain, cube, source):
        self.goal_handle = goal_handle
        self.chain = chain
        self.path = None               # LowerPath: this run lowers the arm (no chain, no cube)
        self.cube = cube
        self.source = source
        self.tracking = TrackingMonitor()
        self.results = ResultCheck()
        self.pending = {}              # (dev, sec, nanosec) -> (expected ids, monotonic sent)
        self.ticks = 0
        self.record = True             # targets sent are the way back for "lower"
        self.judge = None              # CarryJudge: no pads
        self.cam = (0.0, 0.0)          # stamp of the last frame with the cube, when it was used
        self.s = np.zeros(3)           # calibration: camera -> joints (document frame), x and y
        self.segments = []             # calibrate: [(waypoints, cell name or None, dy)] still to walk
        self.cell = None               # ... the one being walked / measured
        self.still_t = self.ask = None
        self.found = []                # ... (name, dy, offset or None, message)
        self.held = None               # jax_policy.place.Held, from the end of the lift
        self.waiting = False           # holding until the next pressure frame
        self.last = None               # last StepOutput
        self.q_sent = np.zeros(14)
        self.outcome = None            # (stage, message)
        self.ended = Future()          # done with the outcome; the async execute awaits it
        self.lock = threading.Lock()

    def finish(self, stage, message, final=None):
        """End the run once. `final` (a last publish) runs inside the lock, so no tick can send after it."""
        with self.lock:
            if self.outcome is not None:
                return
            self.outcome = (stage, message)
            if final is not None:
                final()
        self.ended.set_result(self.outcome)

    def send_if_running(self, send) -> bool:
        """Publish only while the run has no outcome; finish() waits for a send in progress (final review #1)."""
        with self.lock:
            if self.outcome is not None:
                return False
            send()
            return True

    @property
    def stopped(self):
        return self.outcome is not None


class RobotService(Node):
    def __init__(self):
        super().__init__("robot_service")
        table = self.table = JointTable.load(self.declare_parameter("joints_file", "").value or default_table_path())
        self.preset_file = self.declare_parameter("preset_file", "").value
        self.ids = {"ak45": [], "finger": [], "servo": []}
        self.names = {"ak45": [], "finger": [], "servo": []}
        for kind, ids, dev in (("ak45", (1, 2, 3, 4), "ak45"), ("servo", range(0, 6), "finger"),
                               ("servo", range(6, 10), "servo")):
            for i in ids:
                self.ids[dev].append(i)
                self.names[dev].append(table.by_motor(kind, i).joint)
        self.dev_idx = {d: [JOINTS.index(n) for n in self.names[d]] for d in DEVICES}
        deploy = self.declare_parameter("deploy_dir", "").value or default_deploy_dir()
        urdf = self.declare_parameter("urdf", "").value or default_urdf()
        self.tables = Tables.load(deploy)
        self.kin = Kinematics(urdf)
        self.plan_kin = Kinematics(urdf)         # for planning in a thread: pinocchio data is not shared
        self.policy = OnnxPolicy(f"{deploy}/grasp_lift_25550.onnx")

        rel = QoSProfile(depth=50, reliability=ReliabilityPolicy.RELIABLE)
        self.status = None
        self.status_t = None
        self.joint_q = {}              # name -> rad (AK45 measured, servos last sent)
        self.ak45_meas_t = None
        self.cal = None                # Calibration
        self.presets = self.cal_presets = None      # AK45 zeros of the last Init, and those the calibration was measured with
        self.held = None               # (Held, table dz, hand up): a finished grasp still holds the cube
        self.trail = []                # targets sent since the hanging pose (the way back for "lower")
        self.pressure = None           # (monotonic, adc01, force_n)
        self.vision = VisionCube()
        self.sim_truth = SimTruthCube()
        self.run = None
        self.busy = threading.Lock()   # one goal at a time (taken in _execute)
        sub = self.create_subscription
        sub(DiagnosticArray, "/can/status", self._on_status, rel)
        for d in DEVICES:
            sub(JointState, f"/{d}/state", lambda m, d=d: self._on_state(d, m), rel)
            sub(CommandResult, f"/{d}/command_result", lambda m, d=d: self._on_result(d, m), rel)
        sub(Pressure, "/finger/pressure", self._on_pressure, rel)
        sub(CubeState, "/vision/cube", self._on_vision, qos_profile_sensor_data)
        sub(PoseStamped, "/sim/truth/cube", self._on_sim_truth, rel)
        sub(Float64MultiArray, "/init/ak45_preset_deg", self._on_presets, QoSProfile(
            depth=1, reliability=ReliabilityPolicy.RELIABLE, durability=DurabilityPolicy.TRANSIENT_LOCAL))
        self.pubs = {d: self.create_publisher(JointState, f"/{d}/command", rel) for d in DEVICES}
        self.marker_pub = self.create_publisher(Marker, "/robot/cube_marker", rel)
        self.arm_cli = self.create_client(Trigger, "/can/arm")
        self.hand_cli = self.create_client(HandOffset, "/vision/hand_offset")
        self.cal_pub = self.create_publisher(String, "/robot/calibration", QoSProfile(
            depth=1, reliability=ReliabilityPolicy.RELIABLE, durability=DurabilityPolicy.TRANSIENT_LOCAL))
        self._set_cal(None, "보정 안 함")
        self.server = ActionServer(self, Grasp, "/robot/grasp", execute_callback=self._execute,
                                   goal_callback=self._on_goal, cancel_callback=lambda _: CancelResponse.ACCEPT)
        self.create_timer(DT, self._tick)
        self.get_logger().info("robot_service ready: /robot/grasp (after /init, arm hanging)")

    # ------------------------------------------------------------- inputs
    def _on_status(self, msg):
        if msg.status:
            self.status = msg.status[0]
            self.status_t = time.monotonic()
            if self.cal is not None and zero_lost(self._status_values()):
                self._set_cal(None, "영점을 새로 잼: 보정을 다시")
            if not self._status_is("armed"):         # released or restarted: the arm is not where it was left
                self.trail, self.held = [], None

    def _on_presets(self, msg):
        self.presets = list(msg.data)
        if self.cal is not None and (self.cal_presets is None or
                                     max(abs(a - b) for a, b in zip(self.presets, self.cal_presets)) > CAL_ZERO_DEG):
            self._set_cal(None, "영점을 새로 잼: 보정을 다시")

    def _on_state(self, dev, msg):
        for n, p in zip(msg.name, msg.position):
            self.joint_q[n] = float(p)
        if dev == "ak45":
            self.ak45_meas_t = time.monotonic()

    def _on_pressure(self, msg):
        self.pressure = (time.monotonic(), np.asarray(msg.adc01, float), np.asarray(msg.force_n, float))

    def _on_vision(self, msg):
        p = msg.position
        valid = msg.valid
        if valid and msg.header.frame_id != "base_link":       # final review #3: not a base_link measurement
            self.get_logger().warn(f"/vision/cube in frame {msg.header.frame_id!r}, expected 'base_link': ignored",
                                   throttle_duration_sec=5.0)
            valid = False
        self.vision.on_msg(_stamp_s(msg.header.stamp), valid, (p.x, p.y, p.z), msg.yaw_deg)

    def _on_sim_truth(self, msg):
        p, q = msg.pose.position, msg.pose.orientation
        self.sim_truth.on_msg(_stamp_s(msg.header.stamp), (p.x, p.y, p.z), (q.w, q.x, q.y, q.z))

    def _on_result(self, dev, r):
        run = self.run
        if run is None:
            return
        key = (dev, r.header.stamp.sec, r.header.stamp.nanosec)
        with run.lock:
            entry = run.pending.pop(key, None)
        if entry is None:
            return
        expect, _ = entry
        with run.lock:
            why = run.results.check(dev, r.accepted, list(r.sent_id), expect, r.reason)
        if why:
            run.finish("aborted", why)

    def _q_start(self):
        """Where the joints are, as a first target: AK45_2 hangs at its limit 0, and 0.1 deg of feedback below it made the
        device node refuse the whole command (real robot 2026-11-30: the arm could not be lowered)."""
        q = np.array([self.joint_q[j] for j in JOINTS])
        lim = np.radians([self.table.by_joint(j).limit_deg for j in JOINTS[:4]])
        q[:4] = np.clip(q[:4], lim[:, 0], lim[:, 1])
        return q

    def _arm_limits(self):
        """(7, 2) rad: the chain's limits cut to what the arm's servos reach with their calibrated zeros (preset.json)."""
        lim = np.array(LIMITS_V3_RAD[:7], float)
        try:
            zeros = preset.load(self.preset_file, self.table)
        except ValueError as e:
            raise GraspError(f"servo preset: {e}")
        for i, name in enumerate(JOINTS[:7]):
            j = self.table.by_joint(name)
            lo, hi = np.radians((with_zero(j, zeros[j.id]) if j.kind == "servo" else j).limit_deg)
            lim[i] = max(lim[i, 0], lo), min(lim[i, 1], hi)
        return lim

    # ------------------------------------------------------------- checks
    def _status_values(self):
        return {v.key: v.value for v in self.status.values} if self.status is not None else {}

    def _status_is(self, key):
        return self._status_values().get(key) == "true"

    def _bus_problem(self, start=False):
        s, t = self.status, self.status_t
        if s is None:
            return can_status_problem(False, "", None, None, start)
        return can_status_problem(_level(s.level) >= _level(DiagnosticStatus.ERROR), s.message,
                                  {v.key: v.value for v in s.values}, time.monotonic() - t, start)

    def _pressure_problem(self, limit_s):
        if self.pressure is None:
            return "no finger pressure (/finger/pressure; is finger_node running?)"
        age = time.monotonic() - self.pressure[0]
        if age > limit_s:
            return f"finger pressure stale: /finger/pressure {age:.2f} s old (finger_node or STM lost?)"
        return None

    def _now_s(self):
        return self.get_clock().now().nanoseconds * 1e-9

    async def _sleep(self, seconds):
        """Wait inside the async execute without blocking the executor (one-shot timer)."""
        f = Future()
        timer = self.create_timer(seconds, lambda: f.done() or f.set_result(None))
        try:
            await f
        finally:
            self.destroy_timer(timer)

    async def _wait_until(self, cond, timeout):
        end = time.monotonic() + timeout
        while not cond() and time.monotonic() < end:
            await self._sleep(0.02)
        return cond()

    async def _start_lower(self, goal_handle):
        """Lower the arm the way it came up. Nothing is sent, and a STOP is not cleared, before every check passes."""
        g = goal_handle.request
        await self._wait_until(lambda: self.status is not None, STATUS_WAIT_S)
        if g.cube_source == "place":
            if self.held is None:
                raise GraspError("nothing held: grasp first (a finished grasp, not lowered or released since)")
            if not self.tables.reachable(g.dx_m, g.dy_m):
                raise GraspError(f"place: ({g.dx_m:+.3f}, {g.dy_m:+.3f}) m is out of reach")
        why = lower_start_problem(dict(self.joint_q), self.trail) or lower_arm_problem(self._status_values())
        if why:
            raise GraspError(why)
        await self._wait_until(lambda: self._pressure_problem(PRESSURE_STALE_S) is None, PRESSURE_LOST_S)
        why = self._pressure_problem(PRESSURE_STALE_S)
        if why:
            raise GraspError(why + "; hold the arm and release it")
        if self._status_is("estop"):
            if not self.arm_cli.service_is_ready():
                raise GraspError("/can/arm not available")
            f = self.arm_cli.call_async(Trigger.Request())
            if not await self._wait_until(f.done, STATUS_WAIT_S):
                self.arm_cli.remove_pending_request(f)
                raise GraspError("/can/arm: no reply")
            await self._wait_until(lambda: not self._status_is("estop"), STATUS_WAIT_S)
        why = self._bus_problem(start=True) or lower_start_problem(dict(self.joint_q), self.trail)
        if why:
            raise GraspError(why)
        run = _Run(goal_handle, None, None, g.cube_source)
        run.record = False
        run.q_sent = self._q_start()
        if g.cube_source == "place":
            run.path = LowerPath.along(await self._plan_place(g.dx_m, g.dy_m, run.q_sent), run.q_sent)
            self.get_logger().info(f"place: at ({g.dx_m:+.3f}, {g.dy_m:+.3f}) m from the reference")
        else:
            run.path = LowerPath(self.trail, run.q_sent)
            self.get_logger().info(f"lower: {len(self.trail)} recorded targets back to the hanging pose")
        self.held = None
        return run

    def _set_cal(self, cal, text):
        self.cal, self.cal_presets = cal, self.presets
        self.cal_pub.publish(String(data=json.dumps({"done": cal is not None, "text": text})))

    def _s(self, dy):
        """The calibration at a place the camera sees (document frame): what to add, x and y."""
        return np.zeros(3) if self.cal is None else self.cal.offset(dy) * [1.0, 1.0, 0.0]

    def _raised(self, dy):
        return 0.0 if self.cal is None else self.cal.raised(dy)

    async def _in_thread(self, work):
        """work() in a thread (about a second of IK): the executor goes on with /can/status, feedback, STOP."""
        out = {}

        def run():
            try:
                out["r"] = work()
            except ChainError as e:
                out["why"] = str(e)
            except Exception as e:
                out["why"] = f"planning failed: {e!r}"
        t = threading.Thread(target=run, daemon=True)
        t.start()
        if not await self._wait_until(lambda: not t.is_alive(), PLAN_TIMEOUT_S):
            raise GraspError(f"planning took more than {PLAN_TIMEOUT_S:g} s")
        if "why" in out:
            raise GraspError(out["why"])
        return out["r"]

    async def _start_calibrate(self, goal_handle):
        g = goal_handle.request
        dz = table_dz(g.table_d_m)
        why = self._start_problem()
        if why:
            raise GraspError(why)
        await self._wait_until(lambda: self._pressure_problem(PRESSURE_STALE_S) is None, PRESSURE_LOST_S)
        why = self._pressure_problem(PRESSURE_STALE_S) or self._start_problem()
        if why:
            raise GraspError(why)
        if not self.hand_cli.service_is_ready():
            raise GraspError("no /vision/hand_offset (vision_node not running?)")
        if self.vision.seen(self._now_s()):
            raise GraspError("calibrate: take the cube off the table first")
        lim = self._arm_limits()
        trails = await self._in_thread(
            lambda: [approach(self.tables, self.plan_kin, dx, dy, dz + CAL_UP_M, lim)[0] for _, dx, dy in CAL_CELLS])
        run = _Run(goal_handle, None, None, "calibrate")
        run.shift = (dz, 0.0)
        run.q_sent = self._q_start()
        # up to the first place, across to the others at the same height, down again from the last
        names = [(n, dy) for n, _, dy in CAL_CELLS]
        run.segments = [(list(trails[0]), *names[0])] + [([(t[-1], 0.6)], *n) for t, n in zip(trails[1:], names[1:])]
        run.segments.append(([*reversed(trails[-1]), np.zeros(14)], None, 0.0))
        self.trail, self.held = [np.zeros(14)], None
        self._next_segment(run)
        self.get_logger().info("calibrate: the hand goes to " + ", ".join(n for n, _ in names))
        return run

    def _next_segment(self, run):
        points, name, dy = run.segments.pop(0)
        run.cell = (name, dy)
        run.record = name is not None            # on the way down the rest of the way is kept instead
        run.path = LowerPath.along(points, run.q_sent)

    def _calibrate_step(self, run, now):
        """At the end of a segment: stand still, ask the camera, then the next one. True: nothing is sent this tick."""
        name, dy = run.cell
        if run.still_t is None:
            run.still_t = now
        if run.ask is None:
            if now - run.still_t < CAL_STILL_S:
                return True
            run.ask = self.hand_cli.call_async(HandOffset.Request(
                q14=[float(self.joint_q.get(j, 0.0)) for j in JOINTS], table_z=TABLE_Z_BASE + run.shift[0]))
            run.still_t = now
            return True
        if not run.ask.done():
            if now - run.still_t < CAL_TIMEOUT_S:
                return True
            self.hand_cli.remove_pending_request(run.ask)
            run.found.append((name, dy, None, "no answer"))
        else:
            r = run.ask.result()
            o = base_to_doc_vector((r.offset.x, r.offset.y, r.offset.z)) if r.success else None
            run.found.append((name, dy, o, r.message))
        self.get_logger().info(f"calibrate {name}: {run.found[-1][3]}")
        run.ask = run.still_t = None
        self._next_segment(run)
        return True

    def _calibrated(self, run):
        ok = [(dy, o) for _, dy, o, _ in run.found if o is not None]
        text = ", ".join(f"{n} {1000 * np.linalg.norm(o[:2]):.0f} mm" if o is not None else f"{n} 못 잼"
                         for n, _, o, _ in run.found)
        if not ok:
            self._set_cal(None, "보정 실패: " + text)
            return run.finish("failed", f"not calibrated: {run.found[-1][3] if run.found else 'nothing measured'}")
        self._set_cal(Calibration(ok), "보정됨: " + text)
        run.finish("done", "done: calibrated, " + text)

    async def _plan_place(self, dx, dy, q_now):
        """plan_place in a thread."""
        held, dz, up = self.held
        lim, s = self._arm_limits(), self._s(dy)     # the target is where the camera would see it
        dx, dy = dx + s[0], dy + s[1]

        def work():
            trail, k = approach(self.tables, self.plan_kin, dx, dy, dz + up, lim)
            return plan_place(self.plan_kin, trail, k, q_now, held, dx, dy, dz, lim)
        return await self._in_thread(work)

    def _start_problem(self):
        why = self._bus_problem(start=True)
        if why:
            return why
        if self.ak45_meas_t is None or time.monotonic() - self.ak45_meas_t > AK45_STALE_S:
            return "no recent /ak45/state (ak45_node or AK45 feedback lost?)"
        return check_start(dict(self.joint_q))

    async def _start(self, goal_handle):
        g = goal_handle.request
        if g.cube_source in ("lower", "place"):
            return await self._start_lower(goal_handle)
        if g.cube_source == "calibrate":
            return await self._start_calibrate(goal_handle)
        dz, up = table_dz(g.table_d_m), hand_up(g.hand_up_m)
        end = time.monotonic() + STATUS_WAIT_S          # like init_service: the first /can/status (2 Hz) may
        while self.status is None and time.monotonic() < end:   # still be in DDS discovery
            await self._sleep(0.02)
        why = self._start_problem()
        if why:
            raise GraspError(why)
        end = time.monotonic() + PRESSURE_LOST_S        # the STM leaves frames out: wait for the next one
        while self._pressure_problem(PRESSURE_STALE_S) and time.monotonic() < end:
            await self._sleep(0.05)
        why = self._pressure_problem(PRESSURE_STALE_S) or self._start_problem()
        if why:
            raise GraspError(why)
        if g.cube_source == "vision":
            cube = self.vision
        elif g.cube_source == "sim_truth":
            cube = self.sim_truth
        elif g.cube_source == "manual":
            cube = ManualCube(g.dx_m, g.dy_m, g.yaw_deg, tables=self.tables, dz=dz)
        else:
            raise GraspError(f"unknown cube_source {g.cube_source!r} (vision | sim_truth | manual | lower | place | calibrate)")
        pos, yaw = cube.start(self._now_s())
        why = cube_height_problem(pos[2], dz) if g.cube_source == "vision" else None
        if why:
            raise GraspError(why)
        s = np.zeros(3)
        if g.cube_source == "vision":            # where the camera sees it -> where the joints must go
            dy = pos[1] - CUBE_REF_XY[1]
            s, up = self._s(dy), up + self._raised(dy)
        try:
            pos = pos + s
            chain = Chain(self.tables, self.kin, self.policy, pos - [0.0, 0.0, dz + up], yaw)
            if abs(dz + up) > 1e-4:
                chain = ShiftedChain(chain, D_SPEC - dz - up, self._arm_limits())
        except ChainError as e:
            raise GraspError(str(e))
        self.get_logger().info(f"grasp: cube {g.cube_source} at {np.round(pos, 3).tolist()} (document frame), "
                               f"yaw {yaw:+.1f} deg, table {100 * (D_SPEC - dz):.2f} cm, hand up {1000 * up:.0f} mm")
        run = _Run(goal_handle, chain, cube, g.cube_source)
        run.yaw_deg = yaw
        self.trail, self.held = [np.zeros(14)], None
        run.shift, run.s = (dz, up), s
        if g.no_pressure and g.cube_source == "vision":
            getattr(chain, "chain", chain).first_max = grip_limit(g.grip)
        run.judge = CarryJudge() if g.no_pressure and g.cube_source == "vision" else None
        return run

    # ------------------------------------------------------------- action
    def _on_goal(self, _goal):
        # the lock is taken in _execute: rclpy may skip execute after ACCEPT (final review #2)
        if self.busy.locked():
            self.get_logger().warn("grasp goal rejected: another goal is running")
            return GoalResponse.REJECT
        return GoalResponse.ACCEPT

    async def _execute(self, goal_handle):
        """Async: awaits the run's end (finish()), so no executor thread is held for the whole goal."""
        res = Grasp.Result()
        if not self.busy.acquire(blocking=False):            # accepted next to a running goal
            res.success, res.stage, res.message = False, "aborted", "another goal is running"
            self.get_logger().warn("grasp goal aborted: another goal is running")
            goal_handle.abort()
            return res
        try:
            try:
                run = await self._start(goal_handle)
            except GraspError as e:
                res.success, res.stage, res.message = False, "aborted", str(e)
                self.get_logger().error(f"grasp refused: {e}")
                goal_handle.abort()
                return res
            self.run = run
            stage, message = await run.ended     # set once by finish(): tick, result callback or shutdown
            if run.path is not None and (stage == "done" or not run.record):
                self.trail = [] if stage == "done" else run.path.rest()
            elif stage == "done" and run.held is not None:
                self.held = (run.held, *run.shift)
            res.stage, res.message = stage, message
            res.success = stage == "done"
            if run.last is not None and run.last.handover is not None:
                res.handover_state_json = json.dumps(run.last.handover)
            if res.success:                      # one call site per severity: rclpy refuses a switch
                self.get_logger().info(f"grasp {stage}: {message}")
            else:
                self.get_logger().error(f"grasp {stage}: {message}")
            if stage == "done":
                goal_handle.succeed()
            elif stage == "canceled":
                goal_handle.canceled()
            else:
                goal_handle.abort()
            return res
        except Exception as e:                   # a bug: report it, never leave the goal hanging
            self.get_logger().error(f"grasp internal error: {e!r}")
            res.success, res.stage, res.message = False, "aborted", f"internal error: {e!r}"
            try:
                goal_handle.abort()
            except Exception:
                pass
            return res
        finally:
            self.run = None
            self.busy.release()

    # ------------------------------------------------------------- 60 Hz loop
    def _tick(self):
        run = self.run
        if run is None or run.stopped:
            return
        try:
            self._step(run)
        except ChainError as e:
            run.finish("aborted", f"chain error (last good targets held): {e}")
        except Exception as e:
            run.finish("aborted", f"internal error: {e!r}")

    def _step(self, run):
        if run.goal_handle.is_cancel_requested:
            return run.finish("canceled", "canceled: holding the last targets")
        why = self._bus_problem() or self._pressure_problem(PRESSURE_LOST_S)
        if why:
            return run.finish("aborted", why)
        now = time.monotonic()
        with run.lock:
            late = [k[0] for k, (_, t) in run.pending.items() if now - t > RESULT_TIMEOUT_S]
        if late:
            return run.finish("aborted", f"no /{late[0]}/command_result within {RESULT_TIMEOUT_S} s "
                                         f"({late[0]}_node lost?)")
        if run.ticks > 0:
            meas = [self.joint_q.get(n, math.nan) for n in self.names["ak45"]]
            why = run.tracking.update(run.q_sent[self.dev_idx["ak45"]], meas)
            if why:                              # user decision 2026-11-27: stop the AK45s where they are
                return run.finish("aborted", why + "; AK45 held at the measured angles",
                                  final=lambda: self._publish_ak45_hold(meas))
        waiting = self._pressure_problem(PRESSURE_STALE_S) is not None
        if waiting != run.waiting:
            run.waiting = waiting
            self.get_logger().warn("grasp: " + ("pressure frame late: holding here until the next one" if waiting
                                                else "pressure is back: going on"))
        if waiting:                              # nothing sent: can_node resends the AK45 targets, servos keep theirs
            return
        if run.path is not None:
            return self._lower_step(run, now)
        _, adc, force = self.pressure
        if run.source == "manual":
            # the manual cube follows the sent targets, which advance one control step per tick: stamp it with
            # chain time so a late timer tick does not show the policy a slower cube
            stamp, pos = run.cube.sample(run.ticks * DT, force, self.kin.fk(run.q_sent).tip_mid)
        elif run.source == "vision":
            # while the hand hides the cube and grips it, the cube is filled in from the fingertip (FK of the sent
            # targets) + an offset latched from the last gripped frame, stamped with chain time
            stamp, pos = run.cube.sample(self._now_s(), force, self.kin.fk(run.q_sent).tip_mid,
                                         chain_t=run.ticks * DT)
        else:
            stamp, pos = run.cube.sample(self._now_s(), force, None)
        if pos is not None:
            pos = np.asarray(pos, float) + run.s
        if run.judge is not None and run.last is not None and run.last.stage in ("grasp", "return"):
            carried, p = run.judge.step(now, pos, self.kin.fk(run.q_sent).tip_mid, self.vision.alive(self._now_s()))
            if pos is not None:
                run.cam = (stamp, now)
            elif p is not None:                  # filled: stamped on from the last camera frame
                stamp = run.cam[0] + now - run.cam[1]
            pos = p
            getattr(run.chain, "chain", run.chain).carried = carried
        out = run.chain.step(StepInput(stamp, pos, adc, force))
        if out.stage == "return" and run.held is None:      # lifted, the hand still turned as it gripped
            run.held = Held.at(self.kin, run.q_sent, run.chain.track.pos)
        run.last = out
        if out.stage in MISSING_STAGES and out.missing_steps > MISSING_LIMIT:
            return run.finish("aborted", f"cube not seen for {out.missing_steps} steps "
                                         f"(> {MISSING_LIMIT}, {MISSING_LIMIT * DT:.0f} s) during {out.stage}")
        if out.stage == "failed":
            return run.finish("failed", out.reason)
        if not self._send(run, out.q_cmd):
            return
        run.ticks += 1
        self._marker(None if run.chain.track.pos is None else run.chain.track.pos - run.s, run.yaw_deg)
        if run.ticks % FEEDBACK_EVERY == 1 or out.stage == "done":
            fb = Grasp.Feedback(stage=out.stage, t=float(out.t), missing_steps=int(out.missing_steps))
            run.goal_handle.publish_feedback(fb)
        if out.stage == "done":
            run.finish("done", f"done: cube held up at the L pose (rise {out.handover['cube_rise_m'] * 100:.1f} cm)")

    def _lower_step(self, run, now):
        if run.path.finished and run.segments:
            self._calibrate_step(run, now)
            return
        if not self._send(run, run.path.step()):
            return
        run.ticks += 1
        if run.ticks % FEEDBACK_EVERY == 1 or run.path.finished:
            run.goal_handle.publish_feedback(Grasp.Feedback(stage=run.source, t=float(run.ticks * DT), missing_steps=0))
        if run.path.finished and run.segments:
            return
        if run.path.finished and run.source == "calibrate":
            return self._calibrated(run)
        if run.path.finished:
            run.finish("done", ("done: the cube is placed, " if run.source == "place" else "done: ") + "the arm hangs again")

    def _send(self, run, q):
        """Publish the three commands unless the run has ended (checked under the run lock, final review #1)."""
        def send():
            stamp = self.get_clock().now().to_msg()
            sent = time.monotonic()
            for d in DEVICES:
                run.pending[(d, stamp.sec, stamp.nanosec)] = (list(self.ids[d]), sent)
            for d in DEVICES:
                m = JointState()
                m.header.stamp = stamp
                m.name = list(self.names[d])
                m.position = [float(q[i]) for i in self.dev_idx[d]]
                self.pubs[d].publish(m)
            run.q_sent = np.asarray(q, float).copy()
            if run.record:
                self.trail.append(run.q_sent)
        return run.send_if_running(send)

    def _publish_ak45_hold(self, meas):
        """One /ak45/command with the measured AK45 angles (tracking abort); its result is not checked."""
        m = JointState()
        m.header.stamp = self.get_clock().now().to_msg()
        m.name = list(self.names["ak45"])
        m.position = [float(v) for v in meas]
        self.pubs["ak45"].publish(m)

    def _marker(self, pos_doc, yaw_deg):
        if pos_doc is None:
            return
        m = Marker()
        m.header.frame_id = "base_link"
        m.header.stamp = self.get_clock().now().to_msg()
        m.ns, m.id, m.type, m.action = "cube", 0, Marker.CUBE, Marker.ADD
        p = doc_to_base(pos_doc)
        m.pose.position.x, m.pose.position.y, m.pose.position.z = (float(v) for v in p)
        m.pose.orientation.w = math.cos(math.radians(yaw_deg) / 2)
        m.pose.orientation.z = math.sin(math.radians(yaw_deg) / 2)
        m.scale.x = m.scale.y = m.scale.z = CUBE_SIZE_M
        m.color.r, m.color.g, m.color.b, m.color.a = 1.0, 0.6, 0.1, 0.8
        self.marker_pub.publish(m)


def main():
    rclpy.init()
    node = None
    try:
        node = RobotService()
        ex = EventsExecutor()
        ex.add_node(node)
        ex.spin()
    except (KeyboardInterrupt, ExternalShutdownException):
        pass
    finally:
        if node is not None:
            run = node.run                       # Ctrl-C: end the run, so no tick sends after this
            if run is not None:
                run.finish("aborted", "robot_service shutting down (holding the last targets)")
                node.get_logger().error(f"grasp {run.outcome[0]}: {run.outcome[1]}")   # the executor has stopped
            node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()
