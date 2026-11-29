"""camera_check against the MuJoCo simulator, which publishes the driver's topics. NOT the real camera.

The simulator renders from another tilt (camera_rpy parameter) than TF has (robot_state_publisher, model default), as
with an unknown mount: the stream, marker and tilt rows must pass all the same, the tilt must be the rendered one
(/sim/status camera_rot), and the printed JAX_XACRO_ARGS must give it back. The device and IMU rows have no simulator
equivalent: N/A, so the exit code is 1. ROS domain 85, vcan_chk: next to the other packages' sim tests.
--min-hz 10: a busy test host renders below 30 Hz (18-30 seen); 25 Hz is for the camera.
"""
import json
import os
import signal
import subprocess
import threading
import time

import numpy as np
import pytest
import rclpy
from ament_index_python.packages import get_package_prefix, get_package_share_directory
from diagnostic_msgs.msg import DiagnosticArray
from rclpy.executors import SingleThreadedExecutor
from rclpy.qos import QoSProfile, ReliabilityPolicy

from jax_interfaces.msg import CubeState
from jax_interfaces.srv import SimReset
from jax_vision import tilt

DOMAIN, IFACE = 85, "vcan_chk"
os.environ["ROS_AUTOMATIC_DISCOVERY_RANGE"] = "LOCALHOST"      # as test_vision_sim
SHM = os.path.join(os.path.dirname(os.path.abspath(__file__)), "fastdds_shm.xml")
os.environ["FASTRTPS_DEFAULT_PROFILES_FILE"] = SHM
TRUE_RPY = "0.035 0.925 -1.5708"         # roll 2.0, pitch 53.0 deg (TF: model default, roll 0, pitch 55)
CUBE = (-0.285 - 0.09, 0.26 - 0.03, 0.0)


def exe(pkg, name):
    return os.path.join(get_package_prefix(pkg), "lib", pkg, name)


def _have_iface():
    if os.path.exists(f"/sys/class/net/{IFACE}"):
        return True
    return subprocess.run(f"ip link add dev {IFACE} type vcan && ip link set up {IFACE}", shell=True,
                          capture_output=True).returncode == 0


def wait(cond, timeout):
    end = time.monotonic() + timeout
    while time.monotonic() < end:
        if cond():
            return True
        time.sleep(0.05)
    return False


def stop(p):
    if p.poll() is None:
        p.send_signal(signal.SIGINT)
        try:
            p.wait(timeout=8)
        except subprocess.TimeoutExpired:
            p.kill()
            p.wait()


@pytest.mark.skipif(not _have_iface(), reason=f"cannot create {IFACE} (needs NET_ADMIN)")
def test_camera_check_on_the_simulator(tmp_path):
    env = dict(os.environ, ROS_DOMAIN_ID=str(DOMAIN), JAX_SHM_PROFILES_FILE=SHM)
    env.pop("JAX_XACRO_ARGS", None)
    rclpy.init(domain_id=DOMAIN)
    node = rclpy.create_node("test_camera_check")
    rot, cubes = [], []

    def on_status(m):
        for kv in m.status[0].values:
            if kv.key == "camera_rot":
                rot[:] = [np.array([float(v) for v in kv.value.split()]).reshape(3, 3)]
    rel = QoSProfile(depth=10, reliability=ReliabilityPolicy.RELIABLE)
    node.create_subscription(DiagnosticArray, "/sim/status", on_status, rel)
    node.create_subscription(CubeState, "/vision/cube", cubes.append, rel)
    ex = SingleThreadedExecutor()
    ex.add_node(node)
    threading.Thread(target=ex.spin, daemon=True).start()
    procs = []
    try:
        procs.append(subprocess.Popen([exe("jax_sim", "sim_node"), "--ros-args", "-p", "seed:=1", "-p",
                                       f"can_interface:={IFACE}", "-p", "random_cube:=false", "-p",
                                       f"camera_rpy:='{TRUE_RPY}'"], env=env))
        procs.append(subprocess.Popen(["ros2", "launch", "jax_description", "description.launch.py"], env=env))
        procs.append(subprocess.Popen(["ros2", "launch", "jax_vision", "vision.launch.py"], env=env))
        reset = node.create_client(SimReset, "/sim/reset")
        assert reset.wait_for_service(timeout_sec=30.0)
        f = reset.call_async(SimReset.Request(random_cube=False, x=CUBE[0], y=CUBE[1], yaw_deg=CUBE[2], seed=-1))
        assert wait(f.done, 30.0) and f.result().success
        assert wait(lambda: rot and cubes, 30.0), "no /sim/status or /vision/cube"
        r = subprocess.run([exe("jax_vision", "camera_check"), "--duration", "6", "--min-hz", "10", "--png",
                            "--out", str(tmp_path)], env=env, capture_output=True, text=True, timeout=90)
    finally:
        for p in reversed(procs):
            stop(p)
        ex.shutdown()
        node.destroy_node()
        rclpy.shutdown()
    print(r.stdout, r.stderr)
    with open(tmp_path / "camera_check.json") as f:
        rep = json.load(f)
    status = {i["name"]: i["status"] for i in rep["items"]}
    assert rep["source"] == "simulator" and "SIMULATOR run" in r.stdout
    na = ("device", "usb", "imu", "profile", "tilt (imu)")
    assert [status[k] for k in na] == ["N/A"] * len(na)
    assert r.returncode == rep["exit_code"] == 1
    for k in ("colour", "aligned depth", "camera_info", "pairs", "sizes", "intrinsics", "depth", "marker",
              "marker depth", "marker side", "marker height", "tilt (depth)"):
        assert status[k] == "PASS", (k, r.stdout)
    assert "frames" not in status                                                     # no unreadable frame
    true_up = tilt.up_of(rot[0])
    assert tilt.angle_deg(rep["tilt"]["up"], true_up) < 0.5, (rep["tilt"], tilt.pitch_roll(true_up))
    assert status["tilt vs TF"] == "WARN"                                             # about 2.8 deg away on purpose
    from jax_common import xacro_args
    from jax_sim.camera import OPTICAL_FRAME, model_frames
    path = os.path.join(get_package_share_directory("jax_description"), "urdf", "jax.urdf.xacro")
    T = model_frames(path, xacro_args.parse(rep["jax_xacro_args"]), frames=(OPTICAL_FRAME,))[OPTICAL_FRAME]
    assert tilt.angle_deg(tilt.up_of(T[:3, :3]), rep["tilt"]["up"]) < 0.1
    assert tilt.angle_deg(tilt.up_of(T[:3, :3]), true_up) < 0.6
    assert (tmp_path / "camera_check.png").stat().st_size > 10000
    with open("/build/camera_check_sim.txt", "w") as f:
        f.write(r.stdout + f"\ntrue pitch, roll (/sim/status): {tilt.pitch_roll(true_up)}; error "
                f"{tilt.angle_deg(rep['tilt']['up'], true_up):.3f} deg\n")
