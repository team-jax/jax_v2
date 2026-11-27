"""Join-storm guard on the default Fast DDS profiles (docs/ARCHITECTURE.md §7.1).

8 waves x 4 short-lived rclpy nodes, one wave every 2.5 s (the coordinator's storm.sh), against sim_node (SHM profile,
as the compose sim service runs it), can_node and finger_node (container default). Asserts that can_node's outputs and
a command through finger_node stay on time:
- /can/ak45/feedback (50 Hz timer): max gap between arrivals < 100 ms;
- /can/pressure_raw (10 Hz STM frames, stamped at CAN reception): max reception -> arrival delay < 100 ms;
- /finger/command -> /finger/command_result: every command answered, max latency < 100 ms; no refusal from the
  first accepted answer on. Warm-up probes refused before that ("can_node not connected") are DDS discovery between
  finger_node and can_node, not a stall, and do not count.

Measured 2026-11-27. Host-network demo: 330-400 ms gaps with the old all-SHM default, 38 ms with UDP. This test in
the test container with the old default (docker/fastdds_shm.xml everywhere): feedback gap 348 ms, pressure delay
249 ms, command->result 299 ms. Storms without finger_node and its commands did not stall there (21-29 ms), so the
reproduction depends on timing; test_can_node_dds_stall (jax_can) injects the stall deterministically.
"""
import math
import os
import signal
import subprocess
import threading
import time
from pathlib import Path

import pytest
import rclpy
from ament_index_python.packages import get_package_prefix
from rclpy.executors import SingleThreadedExecutor
from rclpy.qos import QoSProfile, ReliabilityPolicy, qos_profile_sensor_data
from sensor_msgs.msg import JointState
from std_srvs.srv import Trigger

from jax_interfaces.msg import Ak45Feedback, CommandResult, PressureRaw
from jax_interfaces.srv import SetPreset

IFACE = "vcan0"
SHM_PROFILE = Path(__file__).resolve().parents[3] / "docker" / "fastdds_shm.xml"
FINGER = "hand_base_to_finger_1_1"
WAVES, PER_WAVE, WAVE_PERIOD_S = 8, 4, 2.5
STORM_NODE = ("import rclpy, time; rclpy.init(); n = rclpy.create_node('storm_{k}_{j}'); time.sleep(1.0); "
              "n.destroy_node(); rclpy.shutdown()")

pytestmark = pytest.mark.skipif(not os.path.exists(f"/sys/class/net/{IFACE}"), reason="vcan0 not present")


def exe(pkg, name):
    return os.path.join(get_package_prefix(pkg), "lib", pkg, name)


class Ros:
    def __init__(self):
        rclpy.init()
        self.node = rclpy.create_node("test_dds_storm_guard")
        rel = QoSProfile(depth=100, reliability=ReliabilityPolicy.RELIABLE)
        self.feedback, self.pressure, self.results = [], [], []      # (monotonic | wall arrival, msg)
        sub = self.node.create_subscription
        sub(Ak45Feedback, "/can/ak45/feedback", lambda m: self.feedback.append((time.monotonic(), m)),
            qos_profile_sensor_data)
        sub(PressureRaw, "/can/pressure_raw", lambda m: self.pressure.append((time.time(), m)), rel)
        sub(CommandResult, "/finger/command_result", lambda m: self.results.append((time.monotonic(), m)), rel)
        self.cmd = self.node.create_publisher(JointState, "/finger/command", rel)
        self.ex = SingleThreadedExecutor()
        self.ex.add_node(self.node)
        threading.Thread(target=self.ex.spin, daemon=True).start()

    @staticmethod
    def wait(cond, timeout):
        end = time.monotonic() + timeout
        while time.monotonic() < end:
            if cond():
                return True
            time.sleep(0.01)
        return False

    def call(self, srv_type, name, req):
        c = self.node.create_client(srv_type, name)
        assert c.wait_for_service(timeout_sec=10.0), name
        f = c.call_async(req)
        assert self.wait(f.done, 5.0), name
        return f.result()

    def send(self, deg):
        """Publish one finger command; returns (stamp key, monotonic send time)."""
        m = JointState()
        m.header.stamp = self.node.get_clock().now().to_msg()
        m.name, m.position = [FINGER], [math.radians(deg)]
        t = time.monotonic()
        self.cmd.publish(m)
        return (m.header.stamp.sec, m.header.stamp.nanosec), t

    def close(self):
        self.ex.shutdown()
        self.node.destroy_node()
        rclpy.shutdown()


def stop(p):
    if p.poll() is None:
        p.send_signal(signal.SIGINT)
        try:
            p.wait(timeout=5)
        except subprocess.TimeoutExpired:
            p.kill()
            p.wait()


def test_join_storm_keeps_can_node_and_device_path_on_time(tmp_path):
    ros = Ros()
    sim_env = dict(os.environ, FASTRTPS_DEFAULT_PROFILES_FILE=str(SHM_PROFILE))
    procs = [subprocess.Popen([exe("jax_sim", "sim_node"), "--ros-args", "-p", "seed:=1", "-p", f"can_interface:={IFACE}"],
                              stdout=open(tmp_path / "sim.log", "w"), stderr=subprocess.STDOUT, env=sim_env)]
    storm = []
    try:
        procs.append(subprocess.Popen([exe("jax_can", "can_node"), "--ros-args", "-p", f"can_interface:={IFACE}"],
                                      stdout=open(tmp_path / "can.log", "w"), stderr=subprocess.STDOUT))
        procs.append(subprocess.Popen([exe("jax_devices", "finger_node")],
                                      stdout=open(tmp_path / "finger.log", "w"), stderr=subprocess.STDOUT))
        assert ros.wait(lambda: ros.feedback and all(a < 0.1 for a in ros.feedback[-1][1].age_s), 30.0)
        assert ros.call(SetPreset, "/finger/set_preset", SetPreset.Request(preset_deg=[])).success
        assert ros.call(Trigger, "/can/arm", Trigger.Request()).success
        assert ros.wait(lambda: ros.cmd.get_subscription_count() > 0, 10.0)

        def accepted():                                  # finger_node has discovered can_node
            # Probes sent before that are refused ("can_node not connected"); the check below skips them.
            key, _ = ros.send(10.0)
            return ros.wait(lambda: any((r.header.stamp.sec, r.header.stamp.nanosec) == key and r.accepted
                                        for _, r in list(ros.results)), 1.0)
        assert ros.wait(accepted, 10.0), "finger_node never relayed a command to can_node"
        time.sleep(1.0)

        t0 = time.monotonic()
        t0_wall = time.time()
        sent, k, deg = [], 0, 10.0
        next_wave, next_cmd = t0, t0
        end = t0 + WAVES * WAVE_PERIOD_S + 3.0
        while time.monotonic() < end:
            now = time.monotonic()
            if k < WAVES and now >= next_wave:
                k += 1
                storm += [subprocess.Popen(["python3", "-c", STORM_NODE.format(k=k, j=j)],
                                           stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
                          for j in range(1, PER_WAVE + 1)]
                next_wave += WAVE_PERIOD_S
            if now >= next_cmd:
                deg = 22.0 - deg                         # 10 <-> 12 deg
                sent.append(ros.send(deg))
                next_cmd += 0.25
            time.sleep(0.005)
        t1, t1_wall = time.monotonic(), time.time()
        time.sleep(1.0)
    finally:
        for p in storm:
            try:
                p.wait(timeout=10)
            except subprocess.TimeoutExpired:
                p.kill()
        for p in reversed(procs):
            stop(p)
        ros.close()

    assert len(storm) == WAVES * PER_WAVE and all(p.returncode == 0 for p in storm), [p.returncode for p in storm]
    fb = [t for t, _ in ros.feedback if t0 <= t <= t1]
    fb_gap = max(b - a for a, b in zip(fb, fb[1:]))
    delays = [w - (m.header.stamp.sec + m.header.stamp.nanosec * 1e-9) for w, m in ros.pressure if t0_wall <= w <= t1_wall]
    answered = {(r.header.stamp.sec, r.header.stamp.nanosec): t for t, r in ros.results}
    connected = min(t for t, r in ros.results if r.accepted)       # first accepted answer: warm-up is over
    refused = [(round(t - t0, 2), r.reason) for t, r in ros.results
               if t >= connected and (not r.accepted or list(r.sent_id) != [0])]
    assert not refused, f"refused after the path was connected (s from storm start, reason): {refused[:5]}"
    lost = [round(t - t0, 2) for key, t in sent if key not in answered]
    lat = [answered[key] - t for key, t in sent if key in answered]
    report = (f"feedback max gap {fb_gap * 1000:.0f} ms, pressure max delay {max(delays) * 1000:.0f} ms "
              f"({len(delays)} frames), finger command->result max {max(lat) * 1000:.0f} ms ({len(lat)}/{len(sent)})")
    print(report)
    assert len(delays) >= 10 * (t1_wall - t0_wall) - 3, report
    assert not lost, f"commands without /finger/command_result at {lost} s; {report}"
    assert fb_gap < 0.1, report
    assert max(delays) < 0.1, report
    assert max(lat) < 0.1, report
