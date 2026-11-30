"""What the browser may ask web_node to do (spec §4 "브라우저 → 서버", plan 8 Global Constraints). No ROS.

stop, reset, init, grasp and cancel (the main page) plus the control page's can_up, stack_start, stack_stop,
stack_restart (start / restart take an optional bool "camera") and joint (2026-11-29: one joint by hand, robot
degrees; refused outside the joint table's effective limit, never clamped; the device nodes and can_node check
again) and zero_here (REAL only: the servos' pose now becomes their zero, saved to preset.json), lower (the arm goes back the way it came) and release (the arm goes limp). reset and grasp source=sim_truth need SIM mode. One grasp at a time: a grasp is reserved the moment check() lets it through (a double click sends the second one before the first
goal is accepted) and stays until grasp_ended(). When the client that sent the running grasp has no connection for
DISCONNECT_CANCEL_S, due_cancel() says so once and web_node cancels the goal (the arm holds where it is).
Client ids are chosen by the browser and kept across reconnects (sessionStorage).
"""
import math
from dataclasses import dataclass, field

from jax_policy.table_shift import D_MAX_M, D_MIN_M

ALLOWED = ("stop", "reset", "init", "grasp", "cancel", "can_up", "stack_start", "stack_stop", "stack_restart", "joint",
           "zero_here", "lower", "release", "place", "put", "calibrate")
CONTROL = ("can_up", "stack_start", "stack_stop", "stack_restart")
STARTS = ("stack_start", "stack_restart")      # optional "camera": true/false (absent: web_node's stack_camera)
FINGER_SERVO_IDS = range(0, 6)       # finger_node: servo 0-5; servo_node: 6-9 (jax_devices.device_node)
SOURCES = ("vision", "sim_truth", "manual")
MANUAL_XY_MAX_M = 0.3
MANUAL_YAW_MAX_DEG = 45.0
HAND_UP_MAX_MM = 10.0        # jax_robot.grasp_logic HAND_UP_MAX_M
DISCONNECT_CANCEL_S = 2.0
RUNNING = "grasp already running"


@dataclass
class Decision:
    ok: bool
    action: str
    args: dict = field(default_factory=dict)
    reason: str = ""


def _number(v, limit):
    """float(v) when v is a finite real number with |v| <= limit, else None (bools and strings are not numbers)."""
    if isinstance(v, bool) or not isinstance(v, (int, float)):
        return None
    v = float(v)
    return v if math.isfinite(v) and abs(v) <= limit else None


def _table(cmd):
    """(table_d_m, "") from the optional table_cm (shoulder axis -> table top); 0.0 = the trained height. (None, why)."""
    if "table_cm" not in cmd:
        return 0.0, ""
    v = _number(cmd["table_cm"], 1000.0)
    if v is None or not 100 * D_MIN_M - 1e-6 <= v <= 100 * D_MAX_M + 1e-6:
        return None, f"table height: a number within {100 * D_MIN_M:g}..{100 * D_MAX_M:g} cm, not {cmd['table_cm']!r}"
    return v / 100.0, ""


class CommandGate:
    def __init__(self, joint_table=None):
        self.table = joint_table      # jax_common JointTable: the joint command's names and limits
        self.grasp_client = None      # client whose grasp is reserved / running
        self.cancel_sent = False
        self.connections = {}         # client id -> open WebSocket count
        self.gone_since = {}          # client id -> time its last connection closed

    def check(self, cmd, mode, client_id, now):
        name = cmd.get("cmd") if isinstance(cmd, dict) else None
        if not isinstance(name, str) or name not in ALLOWED:
            return Decision(False, "", {}, f"not allowed: {name!r}")
        if name == "stop":
            return Decision(True, "stop")
        if name == "cancel":
            if self.grasp_client is None:
                return Decision(False, "cancel", {}, "no grasp running")
            return Decision(True, "cancel")
        if self.grasp_client is not None:
            return Decision(False, name, {}, RUNNING if name == "grasp" else "grasp running")
        if name == "reset":
            if mode != "SIM":
                return Decision(False, "reset", {}, "reset: SIM only")
            return Decision(True, "reset")
        if name == "init":      # optional "skip_table" (no camera table check) and "skip_servos" (the arm only)
            args = {k: cmd.get(k, False) for k in ("skip_table", "skip_servos")}
            for k, v in args.items():
                if not isinstance(v, bool):
                    return Decision(False, "init", {}, f"{k}: true or false, not {v!r}")
            args["table_d_m"], why = _table(cmd)
            return Decision(False, "init", {}, why) if why else Decision(True, "init", args)
        if name == "zero_here":
            if mode != "REAL":
                return Decision(False, "zero_here", {}, "preset: not in SIM (it is the real robot's)")
            return Decision(True, "zero_here")
        if name == "place":                        # the simulator's cube, at the reference + (dx, dy)
            if mode != "SIM":
                return Decision(False, "place", {}, "place: SIM only")
            args = {k: _number(cmd.get(k, 0.0), lim) for k, lim in (("dx", MANUAL_XY_MAX_M), ("dy", MANUAL_XY_MAX_M),
                                                                      ("yaw", MANUAL_YAW_MAX_DEG))}
            bad = [k for k, v in args.items() if v is None]
            return Decision(False, "place", {}, f"{bad[0]}: bad number") if bad else Decision(True, "place", args)
        if name == "calibrate":                    # the hand shown to the camera: a run like a grasp
            table, why = _table(cmd)
            if why:
                return Decision(False, "calibrate", {}, why)
            self.grasp_client, self.cancel_sent = client_id, False
            return Decision(True, "calibrate", {"source": "calibrate", "dx": 0.0, "dy": 0.0, "yaw": 0.0, "table_d_m": table})
        if name == "put":                          # the held cube to the reference + (dx, dy): a run like a grasp
            xy = [_number(cmd.get(k), MANUAL_XY_MAX_M) for k in ("dx", "dy")]
            if None in xy:
                return Decision(False, "put", {}, "put: dx and dy, numbers within +-0.3")
            self.grasp_client, self.cancel_sent = client_id, False
            return Decision(True, "put", {"source": "place", "dx": xy[0], "dy": xy[1], "yaw": 0.0})
        if name == "release":
            return Decision(True, "release")
        if name == "lower":                        # a run like a grasp: cancel, STOP and a closed page stop it
            self.grasp_client, self.cancel_sent = client_id, False
            return Decision(True, "lower", {"source": "lower", "dx": 0.0, "dy": 0.0, "yaw": 0.0})
        if name in STARTS:
            camera = cmd.get("camera")
            if "camera" in cmd and not isinstance(camera, bool):
                return Decision(False, name, {}, f"camera: true or false, not {camera!r}")
            return Decision(True, name, {"camera": camera})
        if name in CONTROL:
            return Decision(True, name)
        if name == "joint":
            return self._joint(cmd)
        return self._grasp(cmd, mode, client_id)

    def _joint(self, cmd):
        if self.table is None:
            return Decision(False, "joint", {}, "no joint table")
        name = cmd.get("joint")
        try:
            j = self.table.by_joint(name) if isinstance(name, str) else None
        except KeyError:
            j = None
        if j is None:
            return Decision(False, "joint", {}, f"unknown joint: {name!r}")
        deg = _number(cmd.get("deg"), math.inf)
        if deg is None:
            return Decision(False, "joint", {}, "deg: a finite number")
        lo, hi = j.limit_deg
        if not lo <= deg <= hi:
            return Decision(False, "joint", {}, f"{j.joint}: {deg:g} deg outside the limit {lo:g}..{hi:g} (not clamped)")
        dev = "ak45" if j.kind == "ak45" else "finger" if j.id in FINGER_SERVO_IDS else "servo"
        return Decision(True, "joint", {"dev": dev, "joint": j.joint, "rad": math.radians(deg)})

    def _grasp(self, cmd, mode, client_id):
        source = cmd.get("source")
        if source not in SOURCES:
            return Decision(False, "grasp", {}, f"bad source: {source!r}")
        if source == "sim_truth" and mode != "SIM":
            return Decision(False, "grasp", {}, "sim_truth: SIM only")
        table, why = _table(cmd)
        if why:
            return Decision(False, "grasp", {}, why)
        up = _number(cmd.get("hand_up_mm", 0), HAND_UP_MAX_MM)
        if up is None or up < 0:
            return Decision(False, "grasp", {}, f"hand_up_mm: a number within 0..{HAND_UP_MAX_MM:g} mm")
        grip = _number(cmd.get("grip", 20), 100.0)
        if grip is None or grip < 0:
            return Decision(False, "grasp", {}, "grip: 0..100 %")
        no_pressure = cmd.get("no_pressure", False)
        if not isinstance(no_pressure, bool):
            return Decision(False, "grasp", {}, "no_pressure: true or false")
        args = {"source": source, "dx": 0.0, "dy": 0.0, "yaw": 0.0, "table_d_m": table, "hand_up_m": up / 1000.0, "no_pressure": no_pressure,
                "grip": grip / 100.0}
        if source == "manual":
            for key, limit in (("dx", MANUAL_XY_MAX_M), ("dy", MANUAL_XY_MAX_M), ("yaw", MANUAL_YAW_MAX_DEG)):
                if key in cmd:
                    v = _number(cmd[key], limit)
                    if v is None:
                        return Decision(False, "grasp", {}, f"{key}: a number within +-{limit:g}")
                    args[key] = v
        self.grasp_client, self.cancel_sent = client_id, False
        return Decision(True, "grasp", args)

    # ------------------------------------------------------------- grasp lifetime
    def grasp_started(self, client_id):
        self.grasp_client = client_id

    def grasp_ended(self):
        self.grasp_client, self.cancel_sent = None, False

    # ------------------------------------------------------------- connections
    def client_connected(self, client_id, now):
        self.connections[client_id] = self.connections.get(client_id, 0) + 1
        self.gone_since.pop(client_id, None)

    def client_disconnected(self, client_id, now):
        n = self.connections.get(client_id, 0) - 1
        if n > 0:
            self.connections[client_id] = n
            return
        self.connections.pop(client_id, None)
        self.gone_since[client_id] = now

    def due_cancel(self, now):
        c = self.grasp_client
        if c is None or self.cancel_sent or c not in self.gone_since:
            return False
        if now - self.gone_since[c] >= DISCONNECT_CANCEL_S:
            self.cancel_sent = True
            return True
        return False
