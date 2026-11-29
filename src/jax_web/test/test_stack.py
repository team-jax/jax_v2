"""jax_web.stack: can0 status / bring-up and the robot stack process for the control page (2026-11-29). No ROS."""
import os
import subprocess
import sys
import time

from jax_web.stack import StackProcess, can_info, can_up

IP_UP = """6: can0: <NOARP,UP,LOWER_UP,ECHO> mtu 16 qdisc pfifo_fast state UP mode DEFAULT group default qlen 1000
    link/can  promiscuity 0  allmulti 0 minmtu 16 maxmtu 16
    can state ERROR-ACTIVE restart-ms 0
\t  bitrate 1000000 sample-point 0.875
"""
IP_DOWN = "6: can0: <NOARP,ECHO> mtu 16 qdisc pfifo_fast state DOWN mode DEFAULT group default qlen 10\n    can state STOPPED\n"


def fake_run(table):
    calls = []

    def run(argv, **kw):
        calls.append(argv)
        for key, (code, out) in table.items():
            if key in " ".join(argv):
                return subprocess.CompletedProcess(argv, code, out, "")
        return subprocess.CompletedProcess(argv, 1, "", "no")
    run.calls = calls
    return run


def test_can_info_parses_ip_details():
    i = can_info(fake_run({"ip -details link show can0": (0, IP_UP)}))
    assert i == {"exists": True, "up": True, "state": "ERROR-ACTIVE", "bitrate": 1000000, "sample_point": 0.875, "qlen": 1000, "listen_only": False}
    i = can_info(fake_run({"ip -details link show can0": (0, IP_DOWN)}))
    assert i["exists"] and not i["up"] and i["state"] == "STOPPED" and i["bitrate"] is None and i["qlen"] == 10
    assert can_info(fake_run({}))["exists"] is False


def test_can_up_tries_sudo_then_pkexec_and_skips_when_up():
    run = fake_run({"ip -details link show can0": (0, IP_UP)})
    ok, msg = can_up(run)
    assert ok and "already" in msg and len(run.calls) == 1
    run = fake_run({"ip -details link show can0": (0, IP_DOWN), "sudo -n": (1, ""), "pkexec": (0, "")})
    ok, msg = can_up(run)
    assert ok and "pkexec" in msg
    assert any("sudo" in " ".join(c) for c in run.calls) and any("bitrate 1000000" in " ".join(c) for c in run.calls)
    run = fake_run({"ip -details link show can0": (0, IP_DOWN)})
    ok, msg = can_up(run)
    assert not ok and "sudo ip link set can0" in msg
    assert can_up(fake_run({}))[0] is False


def test_can_up_raises_a_short_txqueuelen_on_an_up_link():
    # seen 2026-11-29: can0 brought up by hand with the default qlen 10 (bursts drop frames: ENOBUFS)
    short = IP_UP.replace("qlen 1000", "qlen 10")
    run = fake_run({"ip -details link show can0": (0, short), "sudo -n": (0, "")})
    ok, msg = can_up(run)
    assert ok and "txqueuelen 1000" in msg
    sent = [" ".join(c) for c in run.calls if c[0] == "sudo"]
    assert sent and "txqueuelen 1000" in sent[0] and "bitrate" not in sent[0]   # bitrate cannot change while up
    run = fake_run({"ip -details link show can0": (0, short)})
    ok, msg = can_up(run)
    assert not ok and "sudo ip link set can0 txqueuelen 1000" in msg


def test_stack_process_start_stop_and_adopt(tmp_path):
    cmd = [sys.executable, "-c", "import time,sys\nprint('stack up', flush=True)\ntime.sleep(60)"]
    s = StackProcess(cmd, str(tmp_path / "stack.log"), str(tmp_path / "stack.pid"), external=lambda: [],
                     present=lambda: set())                       # not the host's
    assert s.status()["state"] == "stopped"
    ok, msg = s.start()
    assert ok and s.status()["state"] == "running"
    assert s.start()[0] is False                                  # one at a time
    for _ in range(50):
        if "stack up" in "\n".join(s.status()["log"]):
            break
        time.sleep(0.05)
    assert "stack up" in "\n".join(s.status()["log"])
    pid = s.status()["pid"]
    s2 = StackProcess(cmd, str(tmp_path / "stack.log"), str(tmp_path / "stack.pid"), external=lambda: [],
                      present=lambda: set())                      # web_node restarted
    assert s2.status()["state"] == "running" and s2.status()["pid"] == pid
    assert s2.status()["missing"] == ["can_node", "init_service", "robot_service"]   # the fake stack runs none
    ok, msg = s2.stop()
    assert ok and "SIGINT" in msg
    assert s2.status()["state"] == "stopped" and s.status()["state"] == "stopped"
    assert not os.path.exists(f"/proc/{pid}") or open(f"/proc/{pid}/stat").read().split()[2] == "Z"


def test_stack_reports_an_external_stack(tmp_path):
    s = StackProcess(["true"], str(tmp_path / "l"), str(tmp_path / "p"), external=lambda: [4242])
    st = s.status()
    assert st["state"] == "external" and st["pids"] == [4242]
    assert s.start()[0] is False


def test_stack_reports_missing_executables(tmp_path):
    # seen 2026-11-29: the stack was launched while can0 was down; can_node exited ("interface is down"), the
    # launch and the other nodes kept running, so the stack looked up with nothing on the bus
    s = StackProcess(["true"], str(tmp_path / "l"), str(tmp_path / "p"), external=lambda: [4242],
                     present=lambda: {"init_service", "robot_service"})
    assert s.status()["missing"] == ["can_node"]
    s = StackProcess(["true"], str(tmp_path / "l"), str(tmp_path / "p"), external=lambda: [],
                     present=lambda: set())
    assert s.status() == {"state": "stopped", "pid": None, "pids": [], "log": [], "missing": [], "nodes": {}}
    full = StackProcess(["true"], str(tmp_path / "l"), str(tmp_path / "p"), external=lambda: [1],
                        present=lambda: {"can_node", "init_service", "robot_service"})
    assert full.status()["missing"] == []


def test_stack_env_uses_the_udp_profile(tmp_path):
    """web_node runs with the SHM profile (camera video); the stack must not: SHM stalled can_node 330-400 ms
    (ARCHITECTURE §7.1). The UDP profile sits next to the SHM one (docker/fastdds_udp.xml)."""
    from jax_web.stack import stack_env
    shm, udp = tmp_path / "fastdds_shm.xml", tmp_path / "fastdds_udp.xml"
    shm.write_text("<x/>")
    udp.write_text("<x/>")
    env = stack_env({"FASTRTPS_DEFAULT_PROFILES_FILE": str(shm), "A": "1"})
    assert env["FASTRTPS_DEFAULT_PROFILES_FILE"] == str(udp) and env["A"] == "1"
    assert env["JAX_SHM_PROFILES_FILE"] == str(shm)          # the camera driver and vision_node keep SHM
    assert stack_env({"JAX_UDP_PROFILES_FILE": "/u.xml"})["FASTRTPS_DEFAULT_PROFILES_FILE"] == "/u.xml"
    env = stack_env({"FASTRTPS_DEFAULT_PROFILES_FILE": str(tmp_path / "other.xml")})
    assert env["FASTRTPS_DEFAULT_PROFILES_FILE"] == str(tmp_path / "other.xml")   # unknown: left as it is


# ------------------------------------------------------------------ the whole stack from the page (2026-11-29)
from jax_web.stack import STACK_NODES, launch_procs   # noqa: E402

FAKE_LAUNCH = [sys.executable, "-c", "import time\ntime.sleep(60)", "ros2", "launch", "jax_bringup", "robot.launch.py"]


def _gone(pid, timeout=5.0):
    end = time.monotonic() + timeout
    while time.monotonic() < end:
        try:
            if open(f"/proc/{pid}/stat").read().rsplit(")", 1)[1].split()[0] == "Z":
                return True
        except OSError:
            return True
        time.sleep(0.05)
    return False


def test_status_lists_every_launch_node(tmp_path):
    s = StackProcess(["true"], str(tmp_path / "l"), str(tmp_path / "p"), external=lambda: [1],
                     present=lambda: {"can_node", "vision_node"})
    nodes = s.status()["nodes"]
    assert list(nodes) == list(STACK_NODES) and "realsense2_camera_node" in nodes
    assert nodes["can_node"] is True and nodes["vision_node"] is True and nodes["init_service"] is False
    assert StackProcess(["true"], str(tmp_path / "l"), str(tmp_path / "p"), external=lambda: [],
                        present=lambda: set()).status()["nodes"] == {}             # stopped: nothing to list


def test_stop_an_external_stack_like_ctrl_c(tmp_path):
    # a stack launched in a terminal: the page stops it as Ctrl-C would (SIGINT to the launch's process group)
    p = subprocess.Popen(FAKE_LAUNCH, start_new_session=True)
    try:
        for _ in range(100):                                       # /proc cmdline is there once python started
            if p.pid in [pid for pid, _ in launch_procs()]:
                break
            time.sleep(0.02)
        assert (p.pid, p.pid) in launch_procs()                    # the real /proc scan finds it
        s = StackProcess(["true"], str(tmp_path / "l"), str(tmp_path / "p"), external=lambda: [p.pid],
                         present=lambda: set(), launches=lambda: [(p.pid, p.pid)])
        ok, msg = s.stop()
        assert ok and "SIGINT" in msg and "outside" in msg, msg
        assert p.wait(5) is not None
    finally:
        if p.poll() is None:
            p.kill()


def test_stop_external_without_a_launch_process(tmp_path):
    s = StackProcess(["true"], str(tmp_path / "l"), str(tmp_path / "p"), external=lambda: [4242],
                     present=lambda: set(), launches=lambda: [])
    ok, msg = s.stop()
    assert not ok and "4242" in msg


def test_stop_never_signals_web_nodes_own_group(tmp_path):
    # a launch in web_node's own process group (both started by one launch file): only that pid, not the group
    # (killpg here would stop pytest itself)
    p = subprocess.Popen(FAKE_LAUNCH)                              # same process group as this test
    try:
        s = StackProcess(["true"], str(tmp_path / "l"), str(tmp_path / "p"), external=lambda: [p.pid],
                         present=lambda: set(), launches=lambda: [(p.pid, os.getpgrp())])
        ok, msg = s.stop()
        assert ok and p.wait(5) is not None
    finally:
        if p.poll() is None:
            p.kill()


def test_restart_and_start_with_another_command(tmp_path):
    cmd = [sys.executable, "-c", "import time,sys\nprint(sys.argv[1:], flush=True)\ntime.sleep(60)"]
    s = StackProcess(cmd + ["a"], str(tmp_path / "stack.log"), str(tmp_path / "stack.pid"), external=lambda: [],
                     present=lambda: set(), launches=lambda: [])
    ok, _ = s.start(cmd=cmd + ["camera:=false"])
    assert ok
    first = s.status()["pid"]
    ok, msg = s.restart(cmd=cmd + ["camera:=true"])
    assert ok and s.status()["state"] == "running" and s.status()["pid"] != first, msg
    assert _gone(first)
    for _ in range(50):
        if "camera:=true" in "\n".join(s.tail()):
            break
        time.sleep(0.05)
    log = "\n".join(s.tail())
    assert "camera:=false" in log and "camera:=true" in log
    assert s.stop()[0]


def test_status_says_whether_the_launch_has_the_camera(tmp_path):
    # camera:=false: the camera node is off on purpose, not missing
    cmd = [sys.executable, "-c", "import time\ntime.sleep(60)", "ros2", "launch", "jax_bringup", "robot.launch.py"]
    s = StackProcess(cmd + ["camera:=false"], str(tmp_path / "l"), str(tmp_path / "p"), external=lambda: [],
                     present=lambda: set(), launches=lambda: [])
    assert s.start()[0]
    try:
        assert s.status()["camera"] is False
    finally:
        s.stop()
    p = subprocess.Popen(cmd + ["camera:=true"], start_new_session=True)       # a stack from a terminal
    try:
        time.sleep(0.3)
        ext = StackProcess(["true"], str(tmp_path / "l2"), str(tmp_path / "p2"), external=lambda: [p.pid],
                           present=lambda: set(), launches=lambda: [(p.pid, p.pid)])
        assert ext.status()["camera"] is True
        p.kill()
        p.wait(5)
        assert ext.status()["camera"] is True                     # launch gone: the launch default (true)
    finally:
        if p.poll() is None:
            p.kill()


def test_stop_signals_the_launch_once_not_its_nodes(tmp_path):
    # ros2 launch forwards SIGINT to each node itself; SIGINT to the whole group as well gave every node two, and the
    # second one during shutdown aborted robot_service (exit -6, seen 2026-11-29). Only SIGKILL goes to the group.
    child = tmp_path / "child_sigints"
    fake = ("import os, signal, subprocess, sys, time\n"
            "kid = subprocess.Popen([sys.executable, '-c', 'import signal, time, sys\\n"
            "n = [0]\\n"
            "def h(*a):\\n    n[0] += 1\\n    open(sys.argv[1], \"w\").write(str(n[0]))\\n"
            "signal.signal(signal.SIGINT, h)\\nwhile True: time.sleep(0.05)', sys.argv[1]])\n"
            "def stop(*a):\n    kid.send_signal(signal.SIGINT); time.sleep(0.5); kid.kill(); kid.wait(); sys.exit(0)\n"
            "signal.signal(signal.SIGINT, stop)\n"
            "while True: time.sleep(0.05)\n")
    s = StackProcess([sys.executable, "-c", fake, str(child)], str(tmp_path / "l"), str(tmp_path / "p"),
                     external=lambda: [], present=lambda: set(), launches=lambda: [])
    assert s.start()[0]
    time.sleep(0.5)                                               # the "node" has its handler
    ok, msg = s.stop()
    assert ok and "SIGINT" in msg, msg
    assert child.read_text() == "1"                               # one SIGINT, from the "launch"


def test_can_info_listen_only_and_up_clears_it(monkeypatch):
    """can0 left in listen-only (a first look at the real bus) would look up while nothing can be sent."""
    from jax_web import stack as st
    monkeypatch.setattr("os.geteuid", lambda: 1000)          # not root: sudo
    text = ("5: can0: <NOARP,UP,LOWER_UP,ECHO> mtu 16 qdisc pfifo_fast state UP mode DEFAULT group default qlen 1000\n"
            "    can <LISTEN-ONLY> state ERROR-ACTIVE restart-ms 0\n      bitrate 1000000 sample-point 0.750\n")

    class R:
        returncode, stdout = 0, text
    assert st.can_info(lambda *a, **k: R())["listen_only"] is True
    assert "listen-only off" in st._can_up_sh()
    seen = []

    def run(argv, **k):
        seen.append(argv)
        return R()
    ok, msg = st.can_up(run)                                          # up, but listen-only: it must be taken down first
    sh = [a[-1] for a in seen if a[0] in ("sudo", "pkexec")][0]
    assert ok and "down" in sh and "listen-only off" in sh


def test_can_up_as_root_needs_no_sudo_and_takes_the_sample_point(monkeypatch):
    """compose.yaml's real container: root with NET_ADMIN, no sudo in the image."""
    monkeypatch.setattr("os.geteuid", lambda: 0)
    monkeypatch.setenv("CAN_SAMPLE_POINT", "0.875")
    run = fake_run({"ip -details link show can0": (0, IP_DOWN), "sh -c": (0, "")})
    ok, msg = can_up(run)
    sent = [c for c in run.calls if c[0] == "sh"]
    assert ok and len(sent) == 1 and "bitrate 1000000 sample-point 0.875" in sent[0][2], (msg, run.calls)
    monkeypatch.setattr("os.geteuid", lambda: 1000)
    monkeypatch.setenv("CAN_SAMPLE_POINT", "; rm -rf /")                       # only a number goes into a shell command
    run = fake_run({"ip -details link show can0": (0, IP_DOWN), "sudo -n": (0, "")})
    assert can_up(run)[0]
    assert not any("rm -rf" in " ".join(c) or c[0] == "sh" for c in run.calls)
