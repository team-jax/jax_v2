"""JAX_XACRO_ARGS is the stack's one camera-mount setting (jax_common.xacro_args).

With a non-default mount in the env alone, the three readers of the model put camera_color_optical_frame at the same
place (1e-6 m / 1e-6 in the rotation matrix):
- robot_state_publisher from description.launch.py: TF base_link <- camera_color_optical_frame (what vision_node uses);
- sim_node: the camera it renders, read back from MuJoCo (/sim/status camera_xyz / camera_rot);
- web_node: GET /robot.urdf (the browser's 3D view).
Each runs as its own process, as in the containers. Own vcan and ROS domain, container-local discovery (other
packages' stacks run in parallel in the test container).
"""
import math
import os
import signal
import subprocess
import threading
import time
import urllib.request

import numpy as np
import pytest
import rclpy
from ament_index_python.packages import get_package_prefix
from diagnostic_msgs.msg import DiagnosticArray
from rclpy.executors import SingleThreadedExecutor
from rclpy.qos import QoSProfile, ReliabilityPolicy
from rclpy.time import Time
from urdf_parser_py.urdf import URDF

DOMAIN, PORT, IFACE = 83, 18083, "vcan_mount"
os.environ["ROS_AUTOMATIC_DISCOVERY_RANGE"] = "LOCALHOST"
OPTICAL = "camera_color_optical_frame"
MOUNTS = {   # far from the default (head placeholder) pose, so a reader that ignored the env would fail
    "custom": "camera_mount:=custom camera_parent:=base_link camera_xyz:=0.05 -0.31 1.28 camera_rpy:=0.07 0.82 -1.35",
    "holder": "camera_mount:=holder camera_pitch_deg:=62",
}
TOL = 1e-6


def _have_iface():
    if os.path.exists(f"/sys/class/net/{IFACE}"):
        return True
    r = subprocess.run(f"ip link add dev {IFACE} type vcan && ip link set up {IFACE}", shell=True,
                       capture_output=True)
    return r.returncode == 0


pytestmark = pytest.mark.skipif(not _have_iface(), reason=f"{IFACE} not available (needs NET_ADMIN)")


def exe(pkg, name):
    return os.path.join(get_package_prefix(pkg), "lib", pkg, name)


def rpy_matrix(r, p, y):
    cr, sr, cp, sp, cy, sy = math.cos(r), math.sin(r), math.cos(p), math.sin(p), math.cos(y), math.sin(y)
    return np.array([[cy * cp, cy * sp * sr - sy * cr, cy * sp * cr + sy * sr],
                     [sy * cp, sy * sp * sr + cy * cr, sy * sp * cr - cy * sr],
                     [-sp, cp * sr, cp * cr]])


def urdf_pose(xml):
    """base_link <- OPTICAL (position, rotation) from the joint origins of a URDF (all fixed on this chain)."""
    robot = URDF.from_xml_string(xml)
    T = np.eye(4)
    for name in robot.get_chain("base_link", OPTICAL, links=False):
        o = robot.joint_map[name].origin
        step = np.eye(4)
        step[:3, :3] = rpy_matrix(*(o.rpy if o is not None and o.rpy else (0, 0, 0)))
        step[:3, 3] = o.xyz if o is not None and o.xyz else (0, 0, 0)
        T = T @ step
    return T[:3, 3], T[:3, :3]


def quat_matrix(x, y, z, w):
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                     [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                     [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])


def wait(cond, timeout):
    end = time.monotonic() + timeout
    while time.monotonic() < end:
        v = cond()
        if v is not None and v is not False:
            return v
        time.sleep(0.05)
    return None


def stop(p):
    if p.poll() is None:
        p.send_signal(signal.SIGINT)
        try:
            p.wait(timeout=10)
        except subprocess.TimeoutExpired:
            p.kill()
            p.wait()


def default_pose():
    import xacro
    from ament_index_python.packages import get_package_share_directory
    path = os.path.join(get_package_share_directory("jax_description"), "urdf", "jax.urdf.xacro")
    return urdf_pose(xacro.process_file(path).toxml())


class Client:
    def __init__(self):
        from tf2_ros import Buffer, TransformListener
        rclpy.init(domain_id=DOMAIN)
        self.node = rclpy.create_node("test_camera_mount")
        self.tf = Buffer()
        self.listener = TransformListener(self.tf, self.node)
        self.status = None
        self.node.create_subscription(DiagnosticArray, "/sim/status", self._on_status,
                                      QoSProfile(depth=10, reliability=ReliabilityPolicy.RELIABLE))
        self.ex = SingleThreadedExecutor()
        self.ex.add_node(self.node)
        self.th = threading.Thread(target=self.ex.spin, daemon=True)
        self.th.start()

    def _on_status(self, msg):
        for s in msg.status:
            kv = {v.key: v.value for v in s.values}
            if "camera_xyz" in kv:
                self.status = kv

    def tf_pose(self):
        try:
            t = self.tf.lookup_transform("base_link", OPTICAL, Time()).transform
        except Exception:
            return None
        return (np.array([t.translation.x, t.translation.y, t.translation.z]),
                quat_matrix(t.rotation.x, t.rotation.y, t.rotation.z, t.rotation.w))

    def sim_pose(self):
        if self.status is None:
            return None
        return (np.array([float(v) for v in self.status["camera_xyz"].split()]),
                np.array([float(v) for v in self.status["camera_rot"].split()]).reshape(3, 3))

    def close(self):
        self.ex.shutdown()
        self.node.destroy_node()
        rclpy.shutdown()


def web_pose():
    try:
        with urllib.request.urlopen(f"http://127.0.0.1:{PORT}/robot.urdf", timeout=2) as r:
            return urdf_pose(r.read().decode())
    except OSError:
        return None


@pytest.mark.parametrize("mount", sorted(MOUNTS))
def test_rsp_sim_and_web_agree_on_the_camera(mount, tmp_path):
    env = dict(os.environ, ROS_DOMAIN_ID=str(DOMAIN), JAX_XACRO_ARGS=MOUNTS[mount])
    cmds = {
        "rsp": ["ros2", "launch", "jax_description", "description.launch.py"],
        "sim": [exe("jax_sim", "sim_node"), "--ros-args", "-p", f"can_interface:={IFACE}",
                "-p", "random_cube:=false", "-p", "render_hz:=2.0"],
        "web": [exe("jax_web", "web_node"), "--ros-args", "-p", f"port:={PORT}", "-p", "host:=127.0.0.1"],
    }
    procs, logs = {}, {}
    client = Client()
    try:
        for name, cmd in cmds.items():
            logs[name] = tmp_path / f"{name}.log"
            procs[name] = subprocess.Popen(cmd, env=env, stdin=subprocess.DEVNULL, stdout=open(logs[name], "w"),
                                           stderr=subprocess.STDOUT)
        poses = {"rsp": wait(client.tf_pose, 60.0), "sim": wait(client.sim_pose, 60.0), "web": wait(web_pose, 60.0)}
        missing = [n for n, v in poses.items() if v is None]
        assert not missing, f"no pose from {missing}: " + " | ".join(
            f"{n}: {logs[n].read_text()[-1500:]}" for n in missing)
        p0, R0 = default_pose()
        p, R = poses["rsp"]
        assert np.linalg.norm(p - p0) > 0.01 or np.abs(R - R0).max() > 0.01, "the env mount did not reach the model"
        for name in ("sim", "web"):
            pn, Rn = poses[name]
            assert np.abs(pn - p).max() < TOL and np.abs(Rn - R).max() < TOL, (name, pn, p, Rn, R)
    finally:
        for p in procs.values():
            stop(p)
        client.close()
