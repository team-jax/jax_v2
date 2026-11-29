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
    assert i == {"exists": True, "up": True, "state": "ERROR-ACTIVE", "bitrate": 1000000, "sample_point": 0.875, "qlen": 1000}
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
    assert s.status() == {"state": "stopped", "pid": None, "pids": [], "log": [], "missing": []}   # stopped: none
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
