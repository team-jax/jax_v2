#!/usr/bin/env python3
"""ROS cross-check for scripts/cell_map.py: the same cube cells through the live stack in real time.

Starts sim_node + can_node + device nodes + robot_state_publisher + init_service + robot_service on vcan0 (the stack of
src/jax_robot/test/test_grasp_vcan.py, headless), then per trial: /sim/reset (cube at x, y, yaw; robot
power-cycled), /init, /robot/grasp with cube_source sim_truth. Records the result, the chain time vs wall time
(robot_service tick rate), the sim real-time factor, the cube rise and pad forces seen on /sim/truth.

Run in the test container (own network namespace, creates vcan0):
  JAX_BUILD_VOLUME=jax_build_robust docker compose -f docker/compose.yaml run --rm -e ROS_DOMAIN_ID=89 \\
    -v <out>:/out test bash -c "source /build/install/setup.bash && python3 scripts/cell_map_ros.py --out /out \\
    --cell -0.415,0.17,15 --cell -0.295,0.27,0 --trials 3"
"""
import argparse
import json
import math
import os
import signal
import subprocess
import threading
import time

IFACE = "vcan0"


def sh(cmd):
    return subprocess.run(cmd, shell=True, capture_output=True, text=True)


def exe(pkg, name):
    from ament_index_python.packages import get_package_prefix
    return os.path.join(get_package_prefix(pkg), "lib", pkg, name)


class Ros:
    def __init__(self):
        import rclpy
        from diagnostic_msgs.msg import DiagnosticArray
        from geometry_msgs.msg import PoseStamped
        from rclpy.action import ActionClient
        from rclpy.executors import SingleThreadedExecutor
        from rclpy.qos import QoSProfile, ReliabilityPolicy, qos_profile_sensor_data
        from std_msgs.msg import Float64MultiArray

        from jax_interfaces.action import Grasp
        from jax_interfaces.msg import Ak45Feedback
        self.rclpy = rclpy
        rclpy.init()
        self.node = rclpy.create_node("cell_map_ros")
        rel = QoSProfile(depth=50, reliability=ReliabilityPolicy.RELIABLE)
        self.lock = threading.Lock()
        self.cube = []           # (wall, z, x, y)
        self.pads = []           # (wall, [6])
        self.status = []
        self.can = []
        self.fb = []
        from sensor_msgs.msg import JointState
        self.rec = None          # list while a trial records: (wall, kind, data)
        self.node.create_subscription(PoseStamped, "/sim/truth/cube", self._cube, rel)
        self.node.create_subscription(JointState, "/sim/truth/joint_states", self._joints, rel)
        for d in ("ak45", "finger", "servo"):
            self.node.create_subscription(JointState, f"/{d}/command", lambda m, d=d: self._cmd(d, m), rel)
        self.node.create_subscription(Float64MultiArray, "/sim/truth/pad_force", self._pads, rel)
        self.node.create_subscription(DiagnosticArray, "/sim/status", self.status.append, rel)
        self.node.create_subscription(DiagnosticArray, "/can/status", self.can.append, rel)
        self.node.create_subscription(Ak45Feedback, "/can/ak45/feedback", self.fb.append, qos_profile_sensor_data)
        self.action = ActionClient(self.node, Grasp, "/robot/grasp")
        self.Grasp = Grasp
        self.ex = SingleThreadedExecutor()
        self.ex.add_node(self.node)
        threading.Thread(target=self.ex.spin, daemon=True).start()

    def _cube(self, m):
        p = m.pose.position
        q = m.pose.orientation
        t = time.monotonic()
        with self.lock:
            self.cube.append((t, p.z, p.x, p.y))
            del self.cube[:-20000]
            if self.rec is not None:
                self.rec.append((t, "cube", [p.x, p.y, p.z, q.w, q.x, q.y, q.z]))

    def _joints(self, m):
        if self.rec is not None:
            with self.lock:
                self.rec.append((time.monotonic(), "q", dict(zip(m.name, m.position))))

    def _cmd(self, dev, m):
        if self.rec is not None:
            with self.lock:
                self.rec.append((time.monotonic(), "cmd", dict(zip(m.name, m.position))))

    def _pads(self, m):
        t = time.monotonic()
        with self.lock:
            self.pads.append((t, list(m.data)))
            del self.pads[:-20000]
            if self.rec is not None:
                self.rec.append((t, "pads", list(m.data)))

    def wait(self, cond, timeout):
        end = time.monotonic() + timeout
        while time.monotonic() < end:
            if cond():
                return True
            time.sleep(0.01)
        return False

    def call(self, typ, name, req, timeout=30.0):
        c = self.node.create_client(typ, name)
        if not c.wait_for_service(timeout_sec=15.0):
            raise RuntimeError(f"no service {name}")
        f = c.call_async(req)
        if not self.wait(f.done, timeout):
            raise RuntimeError(f"{name}: no response in {timeout} s")
        return f.result()

    def rtf(self):
        if not self.status:
            return None
        for kv in self.status[-1].status[0].values:
            if kv.key == "realtime_factor":
                return float(kv.value)
        return None

    def close(self):
        self.ex.shutdown()
        self.node.destroy_node()
        self.rclpy.shutdown()


def stop(p):
    if p.poll() is None:
        p.send_signal(signal.SIGINT)
        try:
            p.wait(timeout=8)
        except subprocess.TimeoutExpired:
            p.kill()
            p.wait()


PATCHABLE = {"PUSH_MOVE": ("jax_policy.chain", "int"), "PUSH_HOLD": ("jax_policy.chain", "int"),
             "PREGRASP_LOWER_M": ("jax_policy.raise_path", "float")}


def robot_patch_env(patches, log_dir):
    """EXPERIMENT ONLY: environment for robot_service with chain constants overridden through a sitecustomize.py
    (runs at interpreter start; src and the install are unchanged). None without patches."""
    if not patches:
        return None
    d = os.path.join(log_dir, "robot_patch")
    os.makedirs(d, exist_ok=True)
    lines = ["import importlib"]
    for it in patches:
        name, val = it.split("=", 1)
        mod, typ = PATCHABLE[name]
        lines.append(f"setattr(importlib.import_module({mod!r}), {name!r}, {typ}({val!r}))")
    lines.append(f"print({'EXPERIMENT robot_service patches: ' + ', '.join(patches)!r}, flush=True)")
    with open(os.path.join(d, "sitecustomize.py"), "w") as f:
        f.write("\n".join(lines) + "\n")
    env = dict(os.environ)
    env["PYTHONPATH"] = d + os.pathsep + env.get("PYTHONPATH", "")
    return env


def start_stack(ros, log_dir, robot_env=None):
    procs = {}

    def popen(name, cmd, env=None):
        f = open(os.path.join(log_dir, f"{name}.log"), "w")
        procs[name] = subprocess.Popen(cmd, stdout=f, stderr=subprocess.STDOUT, env=env)

    popen("sim", [exe("jax_sim", "sim_node"), "--ros-args", "-p", "seed:=1", "-p", f"can_interface:={IFACE}"])
    if not ros.wait(lambda: len(ros.status) > 0, 30.0):
        raise RuntimeError("sim_node did not come up")
    popen("can", [exe("jax_can", "can_node"), "--ros-args", "-p", f"can_interface:={IFACE}"])
    for n in ("ak45_node", "finger_node", "servo_node"):
        popen(n, [exe("jax_devices", n)])
    popen("rsp", ["ros2", "launch", "jax_description", "description.launch.py"])
    popen("init", [exe("jax_robot", "init_service")])
    popen("robot", [exe("jax_robot", "robot_service")], env=robot_env)
    if not ros.wait(lambda: len(ros.fb) > 0, 15.0):
        raise RuntimeError("no AK45 feedback")
    if not ros.action.wait_for_server(timeout_sec=30.0):
        raise RuntimeError("no /robot/grasp action server")
    ros.wait(lambda: ros.can and ros.cube, 10.0)
    time.sleep(1.0)
    return procs


def trial(ros, x, y, yaw):
    from jax_interfaces.srv import Init, SimReset
    r = ros.call(SimReset, "/sim/reset", SimReset.Request(random_cube=False, x=x, y=y, yaw_deg=yaw, seed=-1))
    if not r.success:
        return dict(stage="reset failed", message=r.message)
    time.sleep(3.5)                                   # the limp arm settles after the power cycle
    ros.wait(lambda: ros.fb and all(a < 0.1 for a in ros.fb[-1].age_s), 15.0)
    r = ros.call(Init, "/init", Init.Request(skip_table_check=True))
    if not r.success:
        return dict(stage="init failed", message=r.message)
    time.sleep(0.5)
    with ros.lock:
        z0 = ros.cube[-1][1] if ros.cube else math.nan
    fb = []
    with ros.lock:
        ros.rec = []
    t_goal = time.monotonic()
    g = ros.Grasp.Goal(cube_source="sim_truth", dx_m=0.0, dy_m=0.0, yaw_deg=0.0)
    f = ros.action.send_goal_async(g, feedback_callback=lambda m: fb.append((time.monotonic(), m.feedback.stage,
                                                                            float(m.feedback.t))))
    if not ros.wait(f.done, 10.0) or not f.result().accepted:
        return dict(stage="goal rejected", message="")
    rf = f.result().get_result_async()
    rtfs = []
    end = time.monotonic() + 120.0
    while not rf.done() and time.monotonic() < end:
        time.sleep(0.25)
        v = ros.rtf()
        if v is not None:
            rtfs.append(v)
    if not rf.done():
        return dict(stage="no result", message="")
    out = rf.result().result
    t_end = time.monotonic()
    with ros.lock:
        recs, ros.rec = ros.rec, None
    # chain time of every record: interpolate the feedback (wall, chain t) pairs
    import numpy as np
    if len(fb) >= 2:
        fw = np.array([f[0] for f in fb])
        fc = np.array([f[2] for f in fb])
        slope = (fc[-1] - fc[0]) / max(1e-6, fw[-1] - fw[0])
        to_chain = lambda w: float(np.interp(w, fw, fc, left=fc[0] + (w - fw[0]) * slope,
                                             right=fc[-1] + (w - fw[-1]) * slope))
    else:
        to_chain = lambda w: w - t_goal
    series = [dict(wall=round(w - t_goal, 4), t=round(to_chain(w), 4), kind=k, data=d) for w, k, d in recs]
    with ros.lock:
        cz = [(t, z) for t, z, _, _ in ros.cube if t_goal <= t <= t_end + 0.5]
        pads = [(t, p) for t, p in ros.pads if t_goal <= t <= t_end]
    stage_t = {}
    for t, st, ct in fb:
        stage_t.setdefault(st, (round(t - t_goal, 2), round(ct, 2)))
    # tick rate: chain time advanced vs wall time over the run (chain t = ticks / 60)
    rate = None
    if len(fb) >= 2:
        rate = 60.0 * (fb[-1][2] - fb[0][2]) / max(1e-6, fb[-1][0] - fb[0][0])
    rec = dict(stage=out.stage, message=out.message, wall_s=round(t_end - t_goal, 2),
               chain_t_end=fb[-1][2] if fb else None, tick_hz=None if rate is None else round(rate, 1),
               rtf_min=min(rtfs) if rtfs else None, rtf_mean=round(sum(rtfs) / len(rtfs), 3) if rtfs else None,
               max_rise_cm=round(100 * (max(z for _, z in cz) - z0), 2) if cz else None,
               stage_wall_chain=stage_t,
               max_pad_n=[round(max(p[i] for _, p in pads), 2) for i in range(6)] if pads else None)
    rec["series"] = series
    if out.stage == "done":
        try:
            rec["handover_rise_cm"] = round(100 * json.loads(out.handover_state_json)["cube_rise_m"], 2)
        except Exception:
            pass
    return rec


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--out", required=True)
    p.add_argument("--cell", action="append", required=True, help="x,y,yaw (document frame m, deg); repeat")
    p.add_argument("--trials", type=int, default=3)
    p.add_argument("--robot-patch", action="append",
                   help="EXPERIMENT: NAME=VALUE for robot_service's chain (PUSH_MOVE, PUSH_HOLD, PREGRASP_LOWER_M)")
    a = p.parse_args()
    os.makedirs(a.out, exist_ok=True)
    log_dir = os.path.join(a.out, "ros_logs")
    os.makedirs(log_dir, exist_ok=True)
    if sh(f"ip link show {IFACE}").returncode != 0:
        r = sh(f"ip link add dev {IFACE} type vcan && ip link set {IFACE} txqueuelen 1000 up")
        if r.returncode != 0:
            raise SystemExit(f"cannot create {IFACE}: {r.stderr}")
    sh("fastdds shm clean")
    ros = Ros()
    procs = {}
    path = os.path.join(a.out, "ros_runs.jsonl")
    try:
        procs = start_stack(ros, log_dir, robot_patch_env(a.robot_patch, log_dir))
        cells = [tuple(float(v) for v in c.split(",")) for c in a.cell]
        for k in range(a.trials):                        # interleave the cells
            for x, y, yaw in cells:
                t0 = time.time()
                try:
                    rec = trial(ros, x, y, yaw)
                except Exception as e:
                    rec = dict(stage="script error", message=repr(e))
                rec.update(x=x, y=y, yaw=yaw, trial=k, at=time.strftime("%H:%M:%S"), total_s=round(time.time() - t0, 1))
                series = rec.pop("series", None)
                if series:
                    tdir = os.path.join(a.out, "series")
                    os.makedirs(tdir, exist_ok=True)
                    rec["series_file"] = f"series/x{x:+.3f}_y{y:+.3f}_yaw{yaw:+.0f}_t{k}_{time.strftime('%H%M%S')}.jsonl"
                    with open(os.path.join(a.out, rec["series_file"]), "w") as f:
                        for r in series:
                            f.write(json.dumps(r) + "\n")
                print(json.dumps(rec), flush=True)
                with open(path, "a") as f:
                    f.write(json.dumps(rec) + "\n")
                dead = [n for n, pr in procs.items() if pr.poll() is not None and n != "rsp"]
                if dead:
                    raise SystemExit(f"stack process(es) exited: {dead}")
    finally:
        for pr in reversed(list(procs.values())):
            stop(pr)
        ros.close()


if __name__ == "__main__":
    main()
    os._exit(0)          # rclpy's C++ threads abort ("terminate called ...") in interpreter teardown
