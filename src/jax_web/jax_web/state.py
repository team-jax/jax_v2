"""The state web_node pushes to the browser (docs/superpowers/specs/2026-11-28-web-dashboard-design.md §4).

No ROS here: web_node's callbacks hand over plain values and the arrival time (time.monotonic()), and snapshot(now)
returns one JSON-ready dict per WebSocket tick. Cube coordinates are in the model README document frame.
"""
import math

from jax_robot.grasp_logic import gripped

SIM_FRESH_S = 2.0        # /sim/status (sim_node) received within this -> SIM mode, else REAL
STM_LATE_S = 1.5         # no pressure frame (STM) for this long while the bus lives -> "STM not answering"
STM_DEAD_S = 10.0        # ... for this long: after it the hand may stand anywhere until an Init with the servos
STALE_S = 1.0            # an input older than this is stale (shown grey / red in the page)
LEVELS = {0: "ok", 1: "warn", 2: "error", 3: "error"}   # diagnostic_msgs/DiagnosticStatus (3 = STALE)
AK45_IDS = ("1", "2", "3", "4")
RESULTS_KEPT = 8         # control page: last command results shown


def _fresh(t, now, limit):
    return t is not None and now - t <= limit


class StateModel:
    def __init__(self, ak45_joints):
        """ak45_joints: URDF joint names of AK45 1-4 (jax_common joints.yaml)."""
        self.ak45_joints = list(ak45_joints)
        self.sim_t = None
        self.can_t, self.can_level, self.can_values = None, None, {}
        self.ak45_t, self.ak45_rad = None, [None] * 4
        self.pressure_t, self.pressure_n = None, [0.0] * 6
        self.calibration = {"done": False, "text": ""}
        self.info_t, self.info = None, None       # /vision/info
        self.stm_was_dead = False
        self.vision_t, self.cube = None, {"valid": False, "x": 0.0, "y": 0.0, "yaw": 0.0, "base": None}
        self.camera_t = None
        self.joints = {}
        self.grasp = {"running": False, "stage": "", "t": 0.0, "last": None}
        self.camera_p, self.camera_q, self.camera_K = None, None, None
        self.cube_used_t, self.cube_used = None, None
        # control page (2026-11-29)
        self.fb_t, self.fb = None, []             # /can/ak45/feedback rows
        self.servo_deg = {}                       # /finger/state, /servo/state (values can_node sent), degrees
        self.raw_t, self.raw = None, None         # /can/pressure_raw bytes
        self.results = []                         # (t, src, accepted, sent ids, reason)
        self.host = {"can0": None, "stack": None}

    # ------------------------------------------------------------- inputs
    def on_can_status(self, level, values, now):
        self.can_t, self.can_level, self.can_values = now, int(level), dict(values)

    def on_sim_status(self, now):
        self.sim_t = now

    def on_ak45(self, names, pos_rad, now):
        for n, p in zip(names, pos_rad):
            if n in self.ak45_joints:
                self.ak45_rad[self.ak45_joints.index(n)] = float(p)
        self.ak45_t = now

    def on_pressure(self, force_n, now):
        if self.pressure_t is not None and now - self.pressure_t > STM_DEAD_S:
            self.stm_was_dead = True
        self.pressure_t, self.pressure_n = now, [float(v) for v in force_n]

    def on_vision_info(self, d, now):
        self.info_t, self.info = now, dict(d)

    def on_calibration(self, c):
        self.calibration = {"done": bool(c.get("done")), "text": str(c.get("text", ""))}

    def on_servo_init(self):
        """An /init that sent every servo to its start pose: the page's hand is the real one again."""
        self.stm_was_dead = False

    def on_vision(self, valid, doc_xy, yaw_deg, now, base_xyz=None):
        """doc_xy: cube centre in the document frame (shown as numbers); base_xyz: the same in base_link (3D view
        and camera overlay)."""
        self.vision_t = now
        if valid and doc_xy is not None:
            self.cube = {"valid": True, "x": float(doc_xy[0]), "y": float(doc_xy[1]), "yaw": float(yaw_deg),
                         "base": None if base_xyz is None else [float(v) for v in base_xyz]}
        else:
            self.cube = dict(self.cube, valid=False)

    def on_joint_states(self, names, pos_rad):
        for n, p in zip(names, pos_rad):
            self.joints[n] = float(p)

    def on_grasp_feedback(self, stage, t):
        self.grasp.update(running=True, stage=str(stage), t=float(t))

    def on_grasp_result(self, success, stage, message):
        self.grasp.update(running=False, stage=str(stage),
                          last={"success": bool(success), "stage": str(stage), "message": str(message)})

    def on_camera(self, now):
        self.camera_t = now

    def on_camera_pose(self, p, q):
        """TF base_link -> the colour optical frame: position (m), quaternion (x, y, z, w)."""
        self.camera_p, self.camera_q = [float(v) for v in p], [float(v) for v in q]

    def on_camera_info(self, w, h, fx, fy, cx, cy):
        self.camera_K = {"w": int(w), "h": int(h), "fx": float(fx), "fy": float(fy), "cx": float(cx),
                         "cy": float(cy)}

    def on_cube_used(self, p, q, now):
        """/robot/cube_marker (base_link): the cube the chain is using."""
        self.cube_used_t, self.cube_used = now, {"p": [float(v) for v in p], "q": [float(v) for v in q]}

    def on_ak45_feedback(self, ids, pos_deg, cur_a, temp_c, err, age_s, commandable, now):
        self.fb_t = now
        self.fb = [{"id": int(i), "pos": float(p), "cur": float(c), "temp": int(t), "err": int(e),
                    "age": float(a) if math.isfinite(a) else None, "cmd": bool(k)}
                   for i, p, c, t, e, a, k in zip(ids, pos_deg, cur_a, temp_c, err, age_s, commandable)]

    def on_servo_state(self, names, pos_rad, now):
        for n, p in zip(names, pos_rad):
            self.servo_deg[n] = math.degrees(float(p))

    def on_pressure_raw(self, data, now):
        self.raw_t, self.raw = now, [int(b) for b in data]

    def on_command_result(self, src, accepted, sent, reason, now):
        if reason == "empty command":            # init_service asking "are you there?": not somebody's command
            return
        self.results.append((now, str(src), bool(accepted), [int(i) for i in sent], str(reason)))
        del self.results[:-RESULTS_KEPT]

    def on_host(self, can0, stack):
        """can0 link (jax_web.stack.can_info) and the stack process status, polled by web_node."""
        self.host = {"can0": None if can0 is None else dict(can0), "stack": None if stack is None else dict(stack)}

    # ------------------------------------------------------------- output
    def snapshot(self, now):
        v = self.can_values
        stale = {"can": not _fresh(self.can_t, now, STALE_S),
                 "ak45": not _fresh(self.ak45_t, now, STALE_S),
                 "pressure": not _fresh(self.pressure_t, now, STALE_S)}
        bus = not stale["can"] and _fresh(self.fb_t, now, STALE_S) and any(r["age"] is not None and r["age"] < STALE_S
                                                                            for r in self.fb)
        stm = {"lost": bus and not _fresh(self.pressure_t, now, STM_LATE_S),
               "was_lost": self.stm_was_dead or (self.pressure_t is not None and now - self.pressure_t > STM_DEAD_S)}
        return {
            "stm": stm,
            "calibration": dict(self.calibration),
            "vision_info": dict(self.info) if _fresh(self.info_t, now, 3.0) else None,
            "mode": "SIM" if _fresh(self.sim_t, now, SIM_FRESH_S) else "REAL",
            "can": {"level": "none" if self.can_level is None else LEVELS.get(self.can_level, "error"),
                    "armed": v.get("armed") == "true", "estop": v.get("estop") == "true",
                    "motors": {i: v.get("ak45_" + i, "") for i in AK45_IDS}},
            "ak45_deg": [None if r is None else math.degrees(r) for r in self.ak45_rad],
            "pressure_n": list(self.pressure_n),
            "grip": not stale["pressure"] and gripped(self.pressure_n),
            "cube": dict(self.cube, valid=self.cube["valid"] and _fresh(self.vision_t, now, STALE_S)),
            "joints": dict(self.joints),
            "grasp": dict(self.grasp),
            "camera": _fresh(self.camera_t, now, STALE_S),
            "camera_pose": None if self.camera_p is None else {"p": list(self.camera_p), "q": list(self.camera_q),
                                                                "K": None if self.camera_K is None
                                                                else dict(self.camera_K)},
            "cube_used": dict(self.cube_used) if _fresh(self.cube_used_t, now, STALE_S) else None,
            "ak45_fb": [dict(r) for r in self.fb],
            "servo_deg": dict(self.servo_deg),
            "pressure_raw": None if self.raw is None else list(self.raw),
            "results": [{"t_ago": round(now - t, 1), "src": src, "accepted": a, "sent": list(s), "reason": r}
                        for t, src, a, s, r in self.results],
            "host": {"can0": None if self.host["can0"] is None else dict(self.host["can0"]),
                     "stack": None if self.host["stack"] is None else dict(self.host["stack"])},
            "ctl_stale": {"fb": not _fresh(self.fb_t, now, STALE_S), "raw": not _fresh(self.raw_t, now, STALE_S)},
            "stale": stale,
        }
