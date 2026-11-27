"""can_node's AK45 guard must not notice when its DDS writes stall (docs/ARCHITECTURE.md §7.1).

Demo 2026-11-27: during participant-join storms can_node sat 330-400 ms inside Fast DDS (Fast DDS 2.14 takes one
participant-wide send mutex for every write; the shared-memory transport's Port::healthy_check() sleeps 333 ms under
it). The receive thread published /can/pressure_raw itself, so it waited too, AK45 feedback piled up unprocessed and
the next frame latched NeedsRearm (a gap >= feedback_timeout_ms).

The same stall must not pause the AK45 hold resend either (§5.1): while robot_service holds a pose it publishes
nothing, and can_node keeps resending the last targets at 10 Hz. The motor lets go when the resend stops.

The storm does not stall anything inside an isolated test container, so these tests inject the stall: can_node runs
with an LD_PRELOAD shim that holds one IPv4 send (Fast DDS UDP) for 0.4 s once a second, i.e. inside that same send
mutex. CAN tx (write() on a raw CAN socket) is not touched. sim_node feeds the bus from its own process.
"""
import os
import signal
import struct
import subprocess
import threading
import time

import can
import pytest
import rclpy
from ament_index_python.packages import get_package_prefix
from diagnostic_msgs.msg import DiagnosticArray
from rclpy.executors import SingleThreadedExecutor
from rclpy.qos import QoSProfile, ReliabilityPolicy, qos_profile_sensor_data
from std_srvs.srv import Trigger

from jax_interfaces.msg import Ak45Feedback, CommandResult, MotorCommand, PressureRaw

IFACE = "vcan0"
CAN_NODE = os.path.join(get_package_prefix("jax_can"), "lib", "jax_can", "can_node")
SIM = os.path.join(get_package_prefix("jax_sim"), "lib", "jax_sim", "sim_node")
STALL_S = 0.4
PERIOD_S = 1.0
WINDOW_S = 6.0
BAD = ("NoFeedback", "NeedsRearm")
AK45_IDS = (1, 2, 3, 4)
RESEND_HZ = 10.0
MAX_RESEND_GAP_S = 0.15

pytestmark = pytest.mark.skipif(not os.path.exists(f"/sys/class/net/{IFACE}"), reason="vcan0 not present")

SHIM_C = r"""
#define _GNU_SOURCE
#include <dlfcn.h>
#include <fcntl.h>
#include <pthread.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/socket.h>
#include <time.h>
#include <unistd.h>

static pthread_mutex_t mu = PTHREAD_MUTEX_INITIALIZER;
static double last_stall = -1e9;

static double now_s(void) {
  struct timespec t;
  clock_gettime(CLOCK_MONOTONIC, &t);
  return t.tv_sec + t.tv_nsec * 1e-9;
}

static double env_d(const char* k, double d) {
  const char* v = getenv(k);
  return v ? atof(v) : d;
}

static void maybe_stall(const struct sockaddr* to) {
  if (!to || to->sa_family != AF_INET) return;
  const char* flag = getenv("JAX_STALL_FLAG");
  if (!flag || access(flag, F_OK) != 0) return;
  const double period = env_d("JAX_STALL_PERIOD_S", 1.0), hold = env_d("JAX_STALL_S", 0.4);
  int stall = 0;
  pthread_mutex_lock(&mu);
  const double t = now_s();
  if (t - last_stall >= period) {
    last_stall = t;
    stall = 1;
  }
  pthread_mutex_unlock(&mu);
  if (!stall) return;
  const char* log = getenv("JAX_STALL_LOG");
  if (log) {
    int fd = open(log, O_WRONLY | O_CREAT | O_APPEND, 0644);
    if (fd >= 0) {
      char line[64];
      int n = snprintf(line, sizeof line, "%.4f\n", t);
      if (write(fd, line, n) < 0) {}
      close(fd);
    }
  }
  struct timespec d = {(time_t)hold, (long)((hold - (double)(time_t)hold) * 1e9)};
  nanosleep(&d, NULL);
}

ssize_t sendmsg(int fd, const struct msghdr* m, int flags) {
  static ssize_t (*real)(int, const struct msghdr*, int);
  if (!real) real = (ssize_t (*)(int, const struct msghdr*, int))dlsym(RTLD_NEXT, "sendmsg");
  maybe_stall(m ? (const struct sockaddr*)m->msg_name : NULL);
  return real(fd, m, flags);
}

ssize_t sendto(int fd, const void* b, size_t n, int flags, const struct sockaddr* to, socklen_t tl) {
  static ssize_t (*real)(int, const void*, size_t, int, const struct sockaddr*, socklen_t);
  if (!real) real = (ssize_t (*)(int, const void*, size_t, int, const struct sockaddr*, socklen_t))dlsym(RTLD_NEXT, "sendto");
  maybe_stall(to);
  return real(fd, b, n, flags, to, tl);
}
"""

# The shim only sees socket sends, so can_node must not use shared memory here (it does not by default either).
UDP_XML = """<?xml version="1.0" encoding="UTF-8"?>
<dds xmlns="http://www.eprosima.com/XMLSchemas/fastRTPS_Profiles">
  <profiles>
    <transport_descriptors>
      <transport_descriptor><transport_id>udp</transport_id><type>UDPv4</type></transport_descriptor>
    </transport_descriptors>
    <participant profile_name="stall_test" is_default_profile="true">
      <rtps>
        <userTransports><transport_id>udp</transport_id></userTransports>
        <useBuiltinTransports>false</useBuiltinTransports>
      </rtps>
    </participant>
  </profiles>
</dds>
"""


@pytest.fixture(scope="module")
def shim(tmp_path_factory):
    d = tmp_path_factory.mktemp("shim")
    (d / "shim.c").write_text(SHIM_C)
    (d / "udp.xml").write_text(UDP_XML)
    subprocess.run(["gcc", "-shared", "-fPIC", "-O2", "-Wall", "-Werror", "-o", str(d / "shim.so"), str(d / "shim.c"),
                    "-ldl", "-lpthread"], check=True)
    return d


class Ros:
    def __init__(self):
        rclpy.init()
        self.node = rclpy.create_node("test_can_node_dds_stall")
        rel = QoSProfile(depth=100, reliability=ReliabilityPolicy.RELIABLE)
        self.feedback, self.status, self.pressure = [], [], []     # (monotonic arrival, msg)
        self.results = []
        sub = self.node.create_subscription
        sub(Ak45Feedback, "/can/ak45/feedback", lambda m: self.feedback.append((time.monotonic(), m)),
            qos_profile_sensor_data)
        sub(DiagnosticArray, "/can/status", lambda m: self.status.append((time.monotonic(), m)), rel)
        sub(PressureRaw, "/can/pressure_raw", lambda m: self.pressure.append((time.monotonic(), m)), rel)
        sub(CommandResult, "/can/command_result", self.results.append, rel)
        self.ak45 = self.node.create_publisher(MotorCommand, "/can/ak45/command", rel)
        self.arm = self.node.create_client(Trigger, "/can/arm")
        self.ex = SingleThreadedExecutor()
        self.ex.add_node(self.node)
        self.th = threading.Thread(target=self.ex.spin, daemon=True)
        self.th.start()

    @staticmethod
    def wait(cond, timeout):
        end = time.monotonic() + timeout
        while time.monotonic() < end:
            if cond():
                return True
            time.sleep(0.02)
        return False

    def close(self):
        self.ex.shutdown()
        self.node.destroy_node()
        rclpy.shutdown()


class BusFrames:
    """Every data frame on the bus: (wall-clock kernel timestamp (SO_TIMESTAMP), arbitration id, extended, data)."""

    def __init__(self):
        self.bus = can.Bus(interface="socketcan", channel=IFACE)
        self.frames = []
        self.running = True
        self.th = threading.Thread(target=self._run, daemon=True)
        self.th.start()

    def _run(self):
        while self.running:
            m = self.bus.recv(0.1)
            if m is not None and not m.is_error_frame:
                self.frames.append((m.timestamp, m.arbitration_id, m.is_extended_id, bytes(m.data)))

    def stamps(self, arb_id, ext):
        return [s for s, i, e, _ in self.frames if i == arb_id and e == ext]

    def payloads(self, arb_id, ext, t0, t1):
        return {d for s, i, e, d in self.frames if i == arb_id and e == ext and t0 <= s <= t1}

    def close(self):
        self.running = False
        self.th.join()
        self.bus.shutdown()


def start(cmd, log, env=None):
    return subprocess.Popen(cmd, stdout=open(log, "w"), stderr=subprocess.STDOUT, env=env)


def stop(p):
    if p.poll() is None:
        p.send_signal(signal.SIGINT)
        try:
            p.wait(timeout=5)
        except subprocess.TimeoutExpired:
            p.kill()
            p.wait()


def blocks(status_msg):
    kv = {v.key: v.value for v in status_msg.status[0].values}
    return {k: v for k, v in kv.items() if k.startswith("ak45_")}


def start_nodes(shim, tmp_path):
    """sim_node, and can_node under the stall shim (off until the flag file exists): (sim, can_node, flag, log)."""
    flag, stall_log = tmp_path / "stall_on", tmp_path / "stalls.log"
    sim = start([SIM, "--ros-args", "-p", "seed:=1", "-p", f"can_interface:={IFACE}"], tmp_path / "sim.log")
    env = dict(os.environ, LD_PRELOAD=str(shim / "shim.so"), FASTRTPS_DEFAULT_PROFILES_FILE=str(shim / "udp.xml"),
               JAX_STALL_FLAG=str(flag), JAX_STALL_LOG=str(stall_log), JAX_STALL_S=str(STALL_S),
               JAX_STALL_PERIOD_S=str(PERIOD_S))
    cn = start([CAN_NODE, "--ros-args", "-p", f"can_interface:={IFACE}"], tmp_path / "can_node.log", env=env)
    return sim, cn, flag, stall_log


def arm(ros):
    assert ros.wait(lambda: ros.feedback and all(a < 0.1 for a in ros.feedback[-1][1].age_s), 30.0), \
        "no fresh /can/ak45/feedback (sim_node + can_node)"
    assert ros.arm.wait_for_service(timeout_sec=10.0)
    f = ros.arm.call_async(Trigger.Request())
    assert ros.wait(f.done, 5.0) and f.result().success
    assert ros.wait(lambda: ros.status and all(v == "None" for v in blocks(ros.status[-1][1]).values()), 3.0), \
        "not commandable before the stalls"


def check_stalls_happened(stall_log, ros, t0, t1):
    """The shim fired often enough and really blocked can_node's DDS writes (feedback stopped >= 0.3 s)."""
    stalls = stall_log.read_text().split() if stall_log.exists() else []
    assert len(stalls) >= WINDOW_S / PERIOD_S - 1, f"fault injection stalled can_node's sends only {len(stalls)} times"
    fb_t = [t for t, _ in ros.feedback if t0 <= t <= t1 + 0.5]
    gap = max(b - a for a, b in zip(fb_t, fb_t[1:]))
    assert gap >= STALL_S - 0.1, f"/can/ak45/feedback max gap {gap:.3f} s: the injected stall did not block DDS writes"


def test_ak45_guard_survives_dds_send_stalls(shim, tmp_path):
    ros = Ros()
    sim, cn, flag, stall_log = start_nodes(shim, tmp_path)
    frames = None
    try:
        arm(ros)
        frames = BusFrames()
        time.sleep(0.3)
        t0, t0_wall = time.monotonic(), time.time()
        flag.touch()
        time.sleep(WINDOW_S)
        flag.unlink()
        t1, t1_wall = time.monotonic(), time.time()
        time.sleep(1.5)                                    # queued pressure frames drain, one more status
    finally:
        if frames is not None:
            frames.close()
        stop(cn)
        stop(sim)
        ros.close()

    check_stalls_happened(stall_log, ros, t0, t1)

    bad = [(round(t - t0, 2), k, v) for t, m in ros.status if t >= t0 for k, v in blocks(m).items() if v in BAD]
    assert not bad, f"can_node's guard saw a feedback gap while only DDS stalled: {bad[:6]}"
    bad_fb = [round(t - t0, 2) for t, m in ros.feedback if t >= t0 and not all(m.commandable)]
    assert not bad_fb, f"/can/ak45/feedback not commandable at {bad_fb[:6]} s"
    assert sum(1 for t, _ in ros.status if t >= t0) >= 8

    stamps = [m.header.stamp.sec + m.header.stamp.nanosec * 1e-9 for _, m in ros.pressure]
    inner = [s for s in frames.stamps(0x006, False) if t0_wall + 0.3 <= s <= t1_wall - 0.3]
    assert len(inner) >= 10 * (WINDOW_S - 0.6) - 2, len(inner)
    missing = [round(s - t0_wall, 2) for s in inner if not any(abs(s - p) < 0.02 for p in stamps)]
    assert not missing, f"STM pressure frames never published on /can/pressure_raw: {missing}"


def test_ak45_hold_resend_survives_dds_send_stalls(shim, tmp_path, record_property):
    """One AK45 command, then silence (robot_service holding a pose): the 10 Hz resend goes on through DDS stalls."""
    ros = Ros()
    sim, cn, flag, stall_log = start_nodes(shim, tmp_path)
    frames = None
    try:
        arm(ros)
        fb = ros.feedback[-1][1]
        hold = [fb.position_deg[list(fb.id).index(i)] for i in AK45_IDS]
        assert ros.wait(lambda: ros.ak45.get_subscription_count() > 0, 5.0), "can_node not subscribed"
        cmd = MotorCommand()
        cmd.header.stamp = ros.node.get_clock().now().to_msg()
        cmd.id = list(AK45_IDS)
        cmd.angle_deg = [float(d) for d in hold]
        ros.ak45.publish(cmd)
        mine = lambda: [r for r in ros.results if r.header.stamp == cmd.header.stamp]  # noqa: E731
        assert ros.wait(mine, 5.0), "no /can/command_result for the hold command"
        r = mine()[0]
        assert r.accepted and sorted(r.sent_id) == list(AK45_IDS), (r.accepted, list(r.sent_id), r.reason)

        frames = BusFrames()
        time.sleep(0.3)
        t0, t0_wall = time.monotonic(), time.time()
        flag.touch()
        time.sleep(WINDOW_S)
        flag.unlink()
        t1, t1_wall = time.monotonic(), time.time()
        time.sleep(0.5)
    finally:
        if frames is not None:
            frames.close()
        stop(cn)
        stop(sim)
        ros.close()

    check_stalls_happened(stall_log, ros, t0, t1)
    # The guard allowed the resend all along, so a missing frame can only be the resend itself.
    bad = [(round(t - t0, 2), k, v) for t, m in ros.status if t0 <= t <= t1 for k, v in blocks(m).items()
           if k.endswith("_hold") and v != "None"]
    assert not bad, f"hold check blocked the resend: {bad[:6]}"

    target = {i: struct.pack(">i", round(d * 10000)) for i, d in zip(AK45_IDS, hold)}
    wrong = {i: frames.payloads(0x400 | i, True, t0_wall, t1_wall) - {target[i]} for i in AK45_IDS}
    wrong = {i: p for i, p in wrong.items() if p}
    assert not wrong, f"resent AK45 frames do not carry the held target: {wrong}"

    report = {}
    for i in AK45_IDS:
        s = [x for x in frames.stamps(0x400 | i, True) if t0_wall <= x <= t1_wall]
        gaps = [b - a for a, b in zip([t0_wall] + s, s + [t1_wall])]
        report[i] = (len(s), max(gaps))
    record_property("resend_frames_and_max_gap_s", {i: (n, round(g, 3)) for i, (n, g) in report.items()})
    print("AK45 resend (frames, max gap s) per id:", {i: (n, round(g, 3)) for i, (n, g) in report.items()})
    slow = {i: round(g, 3) for i, (n, g) in report.items() if g >= MAX_RESEND_GAP_S}
    assert not slow, f"AK45 hold resend paused during DDS stalls: max gap (s) per id {slow}"
    expected = RESEND_HZ * WINDOW_S
    off = {i: n for i, (n, g) in report.items() if abs(n - expected) > 2}
    assert not off, f"AK45 resend not {RESEND_HZ:.0f} Hz over {WINDOW_S} s (expected {expected:.0f} +- 2): {off}"
