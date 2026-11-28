"""What the browser may ask web_node to do (spec §4 "브라우저 → 서버", plan 8 Global Constraints). No ROS.

Only stop, reset, init, grasp and cancel exist. reset and grasp source=sim_truth need SIM mode. One grasp at a
time: a grasp is reserved the moment check() lets it through (a double click sends the second one before the first
goal is accepted) and stays until grasp_ended(). When the client that sent the running grasp has no connection for
DISCONNECT_CANCEL_S, due_cancel() says so once and web_node cancels the goal (the arm holds where it is).
Client ids are chosen by the browser and kept across reconnects (sessionStorage).
"""
import math
from dataclasses import dataclass, field

ALLOWED = ("stop", "reset", "init", "grasp", "cancel")
SOURCES = ("vision", "sim_truth", "manual")
MANUAL_XY_MAX_M = 0.3
MANUAL_YAW_MAX_DEG = 45.0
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


class CommandGate:
    def __init__(self):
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
        if name == "init":
            return Decision(True, "init")
        return self._grasp(cmd, mode, client_id)

    def _grasp(self, cmd, mode, client_id):
        source = cmd.get("source")
        if source not in SOURCES:
            return Decision(False, "grasp", {}, f"bad source: {source!r}")
        if source == "sim_truth" and mode != "SIM":
            return Decision(False, "grasp", {}, "sim_truth: SIM only")
        args = {"source": source, "dx": 0.0, "dy": 0.0, "yaw": 0.0}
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
