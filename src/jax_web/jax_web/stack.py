"""Control page helpers (2026-11-29): the can0 link and the robot stack process. No ROS.

can_info(run)   `ip -details link show can0` -> {exists, up, state, bitrate, sample_point, qlen}
can_up(run)     bring can0 up at 1 Mbit/s (txqueuelen 1000): `sudo -n` first, then `pkexec` (a password dialog on the
                robot PC's screen); else (False, the command to type). An up can0 with a short txqueuelen only gets
                txqueuelen 1000; nothing is done when can0 is up with it.
StackProcess    `ros2 launch jax_bringup robot.launch.py ...` as its own process group, output to a log file. stop()
                sends SIGINT to the launch (it stops its nodes), then SIGTERM, then SIGKILL to the group. A pid file
                lets a restarted web_node find the stack it started (the stack keeps running when web_node stops: stopping can_node lets the arm fall).
                A stack started elsewhere (a terminal, docker compose) shows as "external" and is not started twice;
                stop() / restart() stop it too, as Ctrl-C in its terminal would. status() lists each launch node.
`run` is subprocess.run (tests pass a fake).
"""
import json
import os
import re
import signal
import subprocess
import time

CAN_IF = "can0"
TXQUEUELEN = 1000


def _can_up_sh():
    """Optional env CAN_SAMPLE_POINT (0.5..0.95): the real STM's frames break at the kernel's 75 % (ARCHITECTURE §9 #18)."""
    sp = os.environ.get("CAN_SAMPLE_POINT", "")
    sp = f" sample-point {sp}" if re.fullmatch(r"0\.[5-9]\d{0,2}", sp) else ""
    return (f"ip link set {CAN_IF} type can bitrate 1000000{sp} listen-only off && "
            f"ip link set {CAN_IF} txqueuelen {TXQUEUELEN} up")


QLEN_SH = f"ip link set {CAN_IF} txqueuelen {TXQUEUELEN}"
STACK_EXES = ("can_node", "init_service", "robot_service")      # a running stack has these
STACK_NODES = ("can_node", "robot_state_publisher", "realsense2_camera_node", "vision_node", "ak45_node",
               "finger_node", "servo_node", "init_service", "robot_service", "joint_state_merger")  # robot.launch.py
LAUNCH_FILE = "robot.launch.py"
RESTART_SETTLE_S = 5.0          # restart: the old nodes' exit after their launch stopped
STOP_STEPS = ((signal.SIGINT, 10.0, "SIGINT"), (signal.SIGTERM, 5.0, "SIGTERM"), (signal.SIGKILL, 2.0, "SIGKILL"))
LOG_LINES = 30


def can_info(run=subprocess.run):
    try:
        r = run(["ip", "-details", "link", "show", CAN_IF], capture_output=True, text=True, timeout=3)
    except (OSError, subprocess.SubprocessError):
        r = None
    if r is None or r.returncode != 0 or not r.stdout:
        return {"exists": False, "up": False, "state": None, "bitrate": None, "sample_point": None, "qlen": None,
                "listen_only": False}
    t = r.stdout
    first = t.splitlines()[0]
    flags = re.search(r"<([^>]*)>", first)
    st, br = re.search(r"can state ([A-Z-]+)", t), re.search(r"bitrate (\d+)", t)
    sp, ql = re.search(r"sample-point ([0-9.]+)", t), re.search(r"qlen (\d+)", first)
    return {"exists": True, "up": bool(flags) and "UP" in flags.group(1).split(","),
            "state": st.group(1) if st else None, "bitrate": int(br.group(1)) if br else None,
            "sample_point": float(sp.group(1)) if sp else None, "qlen": int(ql.group(1)) if ql else None,
            "listen_only": bool(re.search(r"can <[^>]*LISTEN-ONLY", t))}


def can_up(run=subprocess.run):
    """(ok, message)."""
    info = can_info(run)
    if not info["exists"]:
        return False, f"{CAN_IF} not found (USB-CAN adapter plugged in?)"
    if info["up"] and (info["qlen"] or 0) >= TXQUEUELEN and not info["listen_only"]:
        return True, f"{CAN_IF} already up"
    if info["up"] and info["listen_only"]:      # a first look at the bus: nothing can be sent, so down is safe
        sh, done = f"ip link set {CAN_IF} down && {_can_up_sh()}", f"{CAN_IF} up (listen-only off)"
        hint = f"sudo sh -c '{sh}'"
    elif info["up"]:                   # up by hand with the default qlen 10: bursts drop frames (bitrate is fixed while up)
        sh, done, hint = QLEN_SH, f"{CAN_IF} txqueuelen {TXQUEUELEN}", f"sudo {QLEN_SH}"
    else:
        sh, done = _can_up_sh(), f"{CAN_IF} up"
        hint = f"sudo ip link set {CAN_IF} type can bitrate 1000000 listen-only off && sudo ip link set {CAN_IF} txqueuelen {TXQUEUELEN} up"
    root = [(["sh", "-c", sh], "root")] if os.geteuid() == 0 else []
    for argv, how in (*root, (["sudo", "-n", "sh", "-c", sh], "sudo -n"),
                      (["pkexec", "sh", "-c", sh], "pkexec")):
        try:
            r = run(argv, capture_output=True, text=True, timeout=90)
        except (OSError, subprocess.SubprocessError):
            continue
        if r.returncode == 0:
            return True, f"{done} ({how})"
    return False, f"no permission: run in a terminal: {hint}"


def stack_env(environ):
    """Environment for the stack started from the page. web_node itself runs with the Fast DDS SHM profile (it takes
    camera frames); the stack must run on UDP (SHM stalled can_node's writes 330-400 ms, ARCHITECTURE §7.1), with
    JAX_SHM_PROFILES_FILE for the camera driver and vision_node only. UDP profile: JAX_UDP_PROFILES_FILE, else
    fastdds_udp.xml next to the current fastdds_shm.xml; anything else is left as it is."""
    env = dict(environ)
    cur = env.get("FASTRTPS_DEFAULT_PROFILES_FILE", "")
    udp = env.get("JAX_UDP_PROFILES_FILE")
    if not udp and os.path.basename(cur) == "fastdds_shm.xml":
        cand = os.path.join(os.path.dirname(cur), "fastdds_udp.xml")
        udp = cand if os.path.isfile(cand) else None
        env.setdefault("JAX_SHM_PROFILES_FILE", cur)
    if udp:
        env["FASTRTPS_DEFAULT_PROFILES_FILE"] = udp
    return env


def _stat(pid):
    """(state letter, start time) of a process, or None."""
    try:
        f = open(f"/proc/{pid}/stat").read().rsplit(")", 1)[1].split()
        return f[0], f[19]
    except (OSError, IndexError):
        return None


def _procs():
    """(pid, pgid, argv) of every process whose command line can be read."""
    for d in os.listdir("/proc"):
        if not d.isdigit():
            continue
        try:
            raw = open(f"/proc/{d}/cmdline", "rb").read().split(b"\0")
            yield int(d), os.getpgid(int(d)), [a.decode("utf-8", "replace") for a in raw if a]
        except (OSError, ProcessLookupError):
            continue


def _exe(argv, names):
    """the name in names that argv runs (a binary, or a python3 script as argv[1]), else None."""
    hit = {os.path.basename(a) for a in argv[:2]} & set(names)
    return hit.pop() if hit else None


def stack_procs(names=STACK_EXES):
    """[(pid, pgid, exe name)] of the running processes named in names."""
    return sorted((pid, pgid, n) for pid, pgid, argv in _procs() if (n := _exe(argv, names)))


def stack_pids_outside(own_pgid=None):
    """pids of stack executables (STACK_EXES) not in the process group own_pgid."""
    return [pid for pid, pgid, _ in stack_procs() if own_pgid is None or pgid != own_pgid]


def stack_exes_present():
    """names of the launch's nodes (STACK_NODES) running anywhere (a launch keeps going when one of them dies)."""
    return {name for _, _, name in stack_procs(STACK_NODES)}


def launch_procs(own_pgid=None):
    """[(pid, pgid)] of `ros2 launch ... robot.launch.py` processes not in the process group own_pgid."""
    return sorted((pid, pgid) for pid, pgid, argv in _procs()
                  if "launch" in argv and LAUNCH_FILE in argv and (own_pgid is None or pgid != own_pgid))


def _camera_in(pid):
    """False when the launch process pid runs with camera:=false; True otherwise (the launch default, or gone)."""
    try:
        argv = open(f"/proc/{pid}/cmdline", "rb").read().split(b"\0")
    except OSError:
        return True
    return b"camera:=false" not in argv


def _running(pid):
    st = _stat(pid)
    return bool(st) and st[0] != "Z"


def _until_gone(send, alive):
    """send(sig) for SIGINT, SIGTERM, SIGKILL in turn until alive() is false: the step's name, or None."""
    for sig, wait, name in STOP_STEPS:
        send(sig)
        end = time.monotonic() + wait
        while time.monotonic() < end and alive():
            time.sleep(0.05)
        if not alive():
            return name
    return None


class StackProcess:
    def __init__(self, cmd, log_path, pid_path, external=None, env=None, present=None, launches=None):
        self.cmd, self.log_path, self.pid_path, self.env = list(cmd), log_path, pid_path, env
        self.external = external if external is not None else (lambda: stack_pids_outside(self._pgid()))
        self.present = present if present is not None else stack_exes_present
        self.launches = launches if launches is not None else (lambda: launch_procs(self._pgid()))
        self.popen, self.pid, self.stime = None, None, None
        try:                                   # adopt the stack a previous web_node started
            d = json.load(open(pid_path))
            st = _stat(d["pid"])
            if st and st[0] != "Z" and st[1] == d["stime"]:
                self.pid, self.stime = int(d["pid"]), d["stime"]
        except (OSError, ValueError, KeyError, TypeError):
            pass

    def _pgid(self):
        return self.pid if self.alive() else None

    def _log(self, line):
        os.makedirs(os.path.dirname(os.path.abspath(self.log_path)), exist_ok=True)
        with open(self.log_path, "ab") as log:
            log.write(f"===== {time.strftime('%H:%M:%S')} {line}\n".encode())

    def alive(self):
        if self.pid is None:
            return False
        if self.popen is not None and self.popen.poll() is not None:
            return False
        st = _stat(self.pid)
        return bool(st) and st[0] != "Z" and st[1] == self.stime

    def start(self, cmd=None):
        """cmd: this start's command line (e.g. another camera:=), else the one given at construction."""
        cmd = list(cmd) if cmd is not None else self.cmd
        if self.alive():
            return False, f"stack already running (pid {self.pid})"
        ext = self.external()
        if ext:
            return False, f"a stack is already running outside this page (pid {', '.join(map(str, ext))})"
        os.makedirs(os.path.dirname(os.path.abspath(self.log_path)), exist_ok=True)
        with open(self.log_path, "ab", buffering=0) as log:
            log.write(f"\n===== {time.strftime('%Y-%m-%d %H:%M:%S')} start: {' '.join(cmd)}\n".encode())
            try:
                self.popen = subprocess.Popen(cmd, stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT,
                                              start_new_session=True, env=self.env)
            except OSError as e:
                return False, f"cannot start: {e}"
        self.pid = self.popen.pid
        st = _stat(self.pid)
        self.stime = st[1] if st else None
        with open(self.pid_path, "w") as f:
            json.dump({"pid": self.pid, "stime": self.stime}, f)
        return True, f"stack started (pid {self.pid})"

    def stop(self):
        """This page's stack, else a stack started outside it (a terminal): SIGINT, then SIGTERM, to the launch
        process (it passes each on to its nodes once; to the whole group too, every node got two and the second one
        during shutdown aborted robot_service), SIGKILL to the launch's process group as the last step. Never
        web_node's own group (one launch file starting both): then the launch pid alone."""
        if self.alive():
            return self._stop_own()
        ext = self.external()
        if not ext:
            return True, "stack not running"
        launches = self.launches()
        if not launches:
            return False, (f"a stack runs outside this page (pid {', '.join(map(str, ext))}) without a "
                           f"`ros2 launch ... {LAUNCH_FILE}` process: stop it where it was started")
        me = os.getpgrp()

        def send(sig):
            for pid, pgid in launches:
                try:
                    os.killpg(pgid, sig) if sig == signal.SIGKILL and pgid != me else os.kill(pid, sig)
                except (ProcessLookupError, PermissionError):
                    pass
        how = _until_gone(send, lambda: any(_running(pid) for pid, _ in launches))
        pids = ", ".join(str(pid) for pid, _ in launches)
        self._log(f"stopped the stack started outside this page (launch pid {pids}, {how or 'still running'})")
        if how is None:
            return False, f"stack outside this page (launch pid {pids}) did not stop"
        return True, f"stack outside this page stopped ({how}, launch pid {pids})"

    def _stop_own(self):
        pid = self.pid

        def send(sig):
            try:
                os.killpg(pid, sig) if sig == signal.SIGKILL else os.kill(pid, sig)
            except (ProcessLookupError, PermissionError):
                pass
        how = _until_gone(send, self.alive) or "?"
        if self.popen is not None:
            try:
                self.popen.wait(1.0)
            except subprocess.TimeoutExpired:
                pass
        try:
            os.remove(self.pid_path)
        except OSError:
            pass
        self._log(f"stopped ({how})")
        return not self.alive(), f"stack stopped ({how})"

    def restart(self, cmd=None, settle_s=RESTART_SETTLE_S):
        """stop (this page's stack or one started outside), wait for its nodes to exit, start (cmd as in start)."""
        ok, msg = self.stop()
        if not ok:
            return False, f"restart: {msg}"
        end = time.monotonic() + settle_s
        while self.external() and time.monotonic() < end:
            time.sleep(0.1)
        ok2, msg2 = self.start(cmd)
        return ok2, f"{msg}; {msg2}"

    def tail(self, n=LOG_LINES):
        try:
            with open(self.log_path, "rb") as f:
                f.seek(0, 2)
                f.seek(max(0, f.tell() - 20000))
                lines = f.read().decode("utf-8", "replace").splitlines()[-n:]
        except OSError:
            return []
        return [re.sub(r"\x1b\[[0-9;]*m", "", ln) for ln in lines]

    def status(self):
        """camera: the launch runs the camera (not camera:=false). nodes: each of the launch's nodes (STACK_NODES)
        running or not; missing: stack executables (STACK_EXES)
        not running while the stack is up (e.g. can_node exited: can0 was down at start)."""
        if self.alive():
            st = {"state": "running", "pid": self.pid, "pids": [self.pid], "camera": _camera_in(self.pid)}
        else:
            ext = self.external()
            if not ext:
                return {"state": "stopped", "pid": None, "pids": [], "log": self.tail(), "missing": [], "nodes": {}}
            launches = self.launches()
            st = {"state": "external", "pid": None, "pids": ext,
                  "camera": all(_camera_in(pid) for pid, _ in launches)}
        present = self.present()
        return dict(st, log=self.tail(), missing=sorted(set(STACK_EXES) - present),
                    nodes={n: n in present for n in STACK_NODES})
