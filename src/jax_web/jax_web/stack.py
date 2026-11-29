"""Control page helpers (2026-11-29): the can0 link and the robot stack process. No ROS.

can_info(run)   `ip -details link show can0` -> {exists, up, state, bitrate, sample_point, qlen}
can_up(run)     bring can0 up at 1 Mbit/s (txqueuelen 1000): `sudo -n` first, then `pkexec` (a password dialog on the
                robot PC's screen); else (False, the command to type). An up can0 with a short txqueuelen only gets
                txqueuelen 1000; nothing is done when can0 is up with it.
StackProcess    `ros2 launch jax_bringup robot.launch.py ...` as its own process group, output to a log file. stop() sends
                SIGINT to the group (as Ctrl-C), then SIGTERM, then SIGKILL. A pid file lets a restarted web_node find
                the stack it started (the stack keeps running when web_node stops: stopping can_node lets the arm fall).
                A stack started elsewhere (a terminal, docker compose) shows as "external" and is not started twice.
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
CAN_UP_SH = f"ip link set {CAN_IF} type can bitrate 1000000 && ip link set {CAN_IF} txqueuelen {TXQUEUELEN} up"
QLEN_SH = f"ip link set {CAN_IF} txqueuelen {TXQUEUELEN}"
STACK_EXES = ("can_node", "init_service", "robot_service")      # a running stack has these
STOP_STEPS = ((signal.SIGINT, 10.0, "SIGINT"), (signal.SIGTERM, 5.0, "SIGTERM"), (signal.SIGKILL, 2.0, "SIGKILL"))
LOG_LINES = 30


def can_info(run=subprocess.run):
    try:
        r = run(["ip", "-details", "link", "show", CAN_IF], capture_output=True, text=True, timeout=3)
    except (OSError, subprocess.SubprocessError):
        r = None
    if r is None or r.returncode != 0 or not r.stdout:
        return {"exists": False, "up": False, "state": None, "bitrate": None, "sample_point": None, "qlen": None}
    t = r.stdout
    first = t.splitlines()[0]
    flags = re.search(r"<([^>]*)>", first)
    st, br = re.search(r"can state ([A-Z-]+)", t), re.search(r"bitrate (\d+)", t)
    sp, ql = re.search(r"sample-point ([0-9.]+)", t), re.search(r"qlen (\d+)", first)
    return {"exists": True, "up": bool(flags) and "UP" in flags.group(1).split(","),
            "state": st.group(1) if st else None, "bitrate": int(br.group(1)) if br else None,
            "sample_point": float(sp.group(1)) if sp else None, "qlen": int(ql.group(1)) if ql else None}


def can_up(run=subprocess.run):
    """(ok, message)."""
    info = can_info(run)
    if not info["exists"]:
        return False, f"{CAN_IF} not found (USB-CAN adapter plugged in?)"
    if info["up"] and (info["qlen"] or 0) >= TXQUEUELEN:
        return True, f"{CAN_IF} already up"
    if info["up"]:                     # up by hand with the default qlen 10: bursts drop frames (bitrate is fixed while up)
        sh, done, hint = QLEN_SH, f"{CAN_IF} txqueuelen {TXQUEUELEN}", f"sudo {QLEN_SH}"
    else:
        sh, done = CAN_UP_SH, f"{CAN_IF} up"
        hint = f"sudo ip link set {CAN_IF} type can bitrate 1000000 && sudo ip link set {CAN_IF} txqueuelen {TXQUEUELEN} up"
    for argv, how in ((["sudo", "-n", "sh", "-c", sh], "sudo -n"),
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


def stack_procs():
    """[(pid, pgid, exe name)] of the running stack executables (STACK_EXES)."""
    out = []
    for d in os.listdir("/proc"):
        if not d.isdigit():
            continue
        try:
            argv = open(f"/proc/{d}/cmdline", "rb").read().split(b"\0")
            names = {os.path.basename(a.decode("utf-8", "replace")) for a in argv[:2] if a} & set(STACK_EXES)
            if names:
                out.append((int(d), os.getpgid(int(d)), names.pop()))
        except (OSError, ProcessLookupError):
            continue
    return sorted(out)


def stack_pids_outside(own_pgid=None):
    """pids of stack executables not in the process group own_pgid."""
    return [pid for pid, pgid, _ in stack_procs() if own_pgid is None or pgid != own_pgid]


def stack_exes_present():
    """names of the stack executables running anywhere (a launch keeps going when one of its nodes dies)."""
    return {name for _, _, name in stack_procs()}


class StackProcess:
    def __init__(self, cmd, log_path, pid_path, external=None, env=None, present=None):
        self.cmd, self.log_path, self.pid_path, self.env = list(cmd), log_path, pid_path, env
        self.external = external if external is not None else (lambda: stack_pids_outside(self._pgid()))
        self.present = present if present is not None else stack_exes_present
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

    def alive(self):
        if self.pid is None:
            return False
        if self.popen is not None and self.popen.poll() is not None:
            return False
        st = _stat(self.pid)
        return bool(st) and st[0] != "Z" and st[1] == self.stime

    def start(self):
        if self.alive():
            return False, f"stack already running (pid {self.pid})"
        ext = self.external()
        if ext:
            return False, f"a stack is already running outside this page (pid {', '.join(map(str, ext))})"
        os.makedirs(os.path.dirname(os.path.abspath(self.log_path)), exist_ok=True)
        with open(self.log_path, "ab", buffering=0) as log:
            log.write(f"\n===== {time.strftime('%Y-%m-%d %H:%M:%S')} start: {' '.join(self.cmd)}\n".encode())
            try:
                self.popen = subprocess.Popen(self.cmd, stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT,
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
        if not self.alive():
            return True, "stack not running"
        pid, how = self.pid, "?"
        for sig, wait, name in STOP_STEPS:
            try:
                os.killpg(pid, sig)
            except (ProcessLookupError, PermissionError):
                pass
            end = time.monotonic() + wait
            while time.monotonic() < end and self.alive():
                time.sleep(0.05)
            if not self.alive():
                how = name
                break
        if self.popen is not None:
            try:
                self.popen.wait(1.0)
            except subprocess.TimeoutExpired:
                pass
        try:
            os.remove(self.pid_path)
        except OSError:
            pass
        with open(self.log_path, "ab") as log:
            log.write(f"===== {time.strftime('%H:%M:%S')} stopped ({how})\n".encode())
        return not self.alive(), f"stack stopped ({how})"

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
        """missing: stack executables not running while the stack is up (e.g. can_node exited: can0 was down)."""
        if self.alive():
            st = {"state": "running", "pid": self.pid, "pids": [self.pid]}
        else:
            ext = self.external()
            if not ext:
                return {"state": "stopped", "pid": None, "pids": [], "log": self.tail(), "missing": []}
            st = {"state": "external", "pid": None, "pids": ext}
        return dict(st, log=self.tail(), missing=sorted(set(STACK_EXES) - self.present()))
