"""vision_node against the MuJoCo simulator: /vision/cube vs /sim/truth/cube (plan 6 Task 3).

ROS domain 79 and its own CAN interface vcan_vis, so it can run next to the other packages' sim tests
(sim_node runs once per interface, domain 77 / vcan0 belong to them).
"""
import math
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
from geometry_msgs.msg import PoseStamped
from rclpy.executors import SingleThreadedExecutor
from rclpy.qos import QoSProfile, ReliabilityPolicy

from jax_interfaces.msg import CubeState
from jax_interfaces.srv import SimReset
from jax_vision.detect import fold_yaw_deg

DOMAIN = 79
# Container-local discovery: all test containers share one docker network, and another lane's run used this
# domain id too (its sim_node / robot_state_publisher reached vision_node; plan 6 ledger, Task 3). Read by
# rclpy.init and inherited by the launched processes.
os.environ["ROS_AUTOMATIC_DISCOVERY_RANGE"] = "LOCALHOST"
# Whole frames through shared memory (fastdds_shm.xml): over UDP loopback best-effort frames were lost when
# the host was oversubscribed (40/100 delivered at load 25), which would test the machine, not vision_node.
os.environ["FASTRTPS_DEFAULT_PROFILES_FILE"] = os.path.join(os.path.dirname(os.path.abspath(__file__)), "fastdds_shm.xml")
IFACE = "vcan_vis"
REPORT = "/build/vision_sim_errors.txt"
REF_X, REF_Y = -0.285, 0.26
POSES = [(-0.09, -0.03, 0.0), (-0.13, 0.05, 30.0), (-0.01, -0.21, 15.0), (-0.07, 0.07, -30.0), (-0.05, -0.19, -45.0)]
# (dx, dy, yaw_deg): middle, far row, near row (left), right side, wrap edge. All in view from the default camera pose
# (robot_v4's head: dy <= +0.09 is in the image, 107/164 cells at every yaw with the head's shadow; the old placeholder saw dy +0.13 too) and
# from the holder at 45 deg, where the nearest row (dx > 0) and dy > +0.16 are outside the image
# (scripts/camera_coverage.py, TODO #3). Reach cell centres, valid at all 7 tested yaws, errors <= 2 mm there.
HOME = POSES[0]                                            # a pose the camera sees, for (re)starting


def _have_iface():
    if os.path.exists(f"/sys/class/net/{IFACE}"):
        return True
    r = subprocess.run(f"ip link add dev {IFACE} type vcan && ip link set up {IFACE}", shell=True,
                       capture_output=True)
    return r.returncode == 0


def exe(pkg, name):
    return os.path.join(get_package_prefix(pkg), "lib", pkg, name)


def xyz(m):
    return np.array([m.position.x, m.position.y, m.position.z])


def quat_wxyz_to_mat(w, x, y, z):
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                     [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                     [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])


def stop(p):
    if p.poll() is None:
        p.send_signal(signal.SIGINT)
        try:
            p.wait(timeout=8)
        except subprocess.TimeoutExpired:
            p.kill()
            p.wait()


class Stack:
    def __init__(self):
        from jax_sim.camera import optical_pose_world
        from jax_sim.world import BASE_POS, BASE_QUAT
        self.base_pos = np.array(BASE_POS)
        self.base_R = quat_wxyz_to_mat(*BASE_QUAT)
        xacro_path = os.path.join(get_package_share_directory("jax_description"), "urdf", "jax.urdf.xacro")
        self.cam_pos, self.cam_R = optical_pose_world(xacro_path)

        rclpy.init(domain_id=DOMAIN)
        self.node = rclpy.create_node("test_vision_sim")
        rel = QoSProfile(depth=100, reliability=ReliabilityPolicy.RELIABLE)
        self.lock = threading.Lock()
        self.cubes, self.truth, self.status = [], [], []
        self.node.create_subscription(CubeState, "/vision/cube", self._on_cube, rel)
        self.node.create_subscription(PoseStamped, "/sim/truth/cube", self._on_truth, rel)
        self.node.create_subscription(DiagnosticArray, "/sim/status", self.status.append, rel)
        self.ex = SingleThreadedExecutor()
        self.ex.add_node(self.node)
        threading.Thread(target=self.ex.spin, daemon=True).start()

        env = dict(os.environ, ROS_DOMAIN_ID=str(DOMAIN))
        self.procs = [subprocess.Popen([exe("jax_sim", "sim_node"), "--ros-args", "-p", "seed:=1",
                                        "-p", f"can_interface:={IFACE}", "-p", "random_cube:=false"], env=env)]
        self.procs.append(subprocess.Popen(["ros2", "launch", "jax_description", "description.launch.py"], env=env))
        self.procs.append(subprocess.Popen(["ros2", "launch", "jax_vision", "vision.launch.py"], env=env))
        with open(REPORT, "w") as f:
            f.write(f"# vision_node vs simulator truth, {time.strftime('%Y-%m-%d %H:%M:%S')}\n"
                    "# dx dy yaw_deg | frames | max_pos_err_mm max_yaw_err_deg\n")

    def _on_cube(self, m):
        with self.lock:
            self.cubes.append((time.monotonic(), m))

    def _on_truth(self, m):
        with self.lock:
            self.truth.append(m)
            del self.truth[:-10]

    @staticmethod
    def wait(cond, timeout):
        end = time.monotonic() + timeout
        while time.monotonic() < end:
            if cond():
                return True
            time.sleep(0.02)
        return False

    def wait_valid(self, timeout):
        t0 = time.monotonic()

        def ok():
            with self.lock:
                return any(t >= t0 and m.valid for t, m in self.cubes)
        return self.wait(ok, timeout)

    def reset_cube(self, x, y, yaw_deg):
        c = self.node.create_client(SimReset, "/sim/reset")
        assert c.wait_for_service(timeout_sec=15.0)
        f = c.call_async(SimReset.Request(random_cube=False, x=float(x), y=float(y), yaw_deg=float(yaw_deg), seed=-1))
        assert self.wait(f.done, 30.0), "/sim/reset timed out"
        assert f.result().success, f.result().message
        self.node.destroy_client(c)

    def collect_cubes(self, seconds, skip):
        time.sleep(skip)
        t0 = time.monotonic()
        time.sleep(seconds)
        with self.lock:
            return [m for t, m in self.cubes if t0 <= t < t0 + seconds]

    def truth_base(self):
        """Latest /sim/truth/cube: (cube centre in base_link (3,), world yaw (deg))."""
        with self.lock:
            m = self.truth[-1]
        p = np.array([m.pose.position.x, m.pose.position.y, m.pose.position.z])
        q = m.pose.orientation
        yaw = math.degrees(math.atan2(2 * (q.w * q.z + q.x * q.y), 1 - 2 * (q.y * q.y + q.z * q.z)))
        return self.base_R.T @ (p - self.base_pos), yaw

    def cube_in_image(self, x, y, margin=20.0):
        from jax_sim.camera import CX, CY, FX, HEIGHT, WIDTH
        for z in (0.735, 0.785):
            for dx in (-0.025, 0.025):
                for dy in (-0.025, 0.025):
                    p = self.cam_R.T @ (np.array([x + dx, y + dy, z]) - self.cam_pos)
                    if p[2] <= 0:
                        continue
                    u, v = FX * p[0] / p[2] + CX, FX * p[1] / p[2] + CY
                    if -margin <= u <= WIDTH + margin and -margin <= v <= HEIGHT + margin:
                        return True
        return False

    def report(self, dx, dy, yaw, msgs, p_true, yaw_true):
        e_mm = max(1000 * np.linalg.norm(xyz(m) - p_true) for m in msgs)
        e_deg = max(abs(fold_yaw_deg(m.yaw_deg - yaw_true)) for m in msgs)
        with open(REPORT, "a") as f:
            f.write(f"{dx:+.3f} {dy:+.3f} {yaw:+6.1f} | {len(msgs):3d} | {e_mm:.2f} {e_deg:.2f}\n")

    def close(self):
        for p in reversed(self.procs):
            stop(p)
        self.ex.shutdown()
        self.node.destroy_node()
        rclpy.shutdown()


@pytest.fixture(scope="module")
def stack():
    if not _have_iface():
        pytest.skip(f"cannot create {IFACE} (needs NET_ADMIN)")
    s = Stack()
    try:
        assert s.wait(lambda: len(s.status) > 0, 20.0), "no /sim/status"
        s.reset_cube(REF_X + HOME[0], REF_Y + HOME[1], HOME[2])   # start from a pose known to be in view
        assert s.wait_valid(30.0), "no valid /vision/cube"
        yield s
    finally:
        s.close()


@pytest.mark.parametrize("dx,dy,yaw", POSES)
def test_cube_matches_truth(stack, dx, dy, yaw):
    stack.reset_cube(REF_X + dx, REF_Y + dy, yaw)          # /sim/reset random_cube=False, seed=-1 -> success
    msgs = stack.collect_cubes(seconds=1.5, skip=0.5)      # skip 0.5 s after the reset returns
    p_true, yaw_true = stack.truth_base()                  # latest /sim/truth/cube in base_link, world yaw (deg)
    assert len(msgs) >= 5
    for m in msgs:
        e_mm = 1000 * np.linalg.norm(xyz(m) - p_true)
        e_deg = abs(fold_yaw_deg(m.yaw_deg - yaw_true))
        assert m.valid and m.header.frame_id == "base_link" and e_mm <= 3.0 and e_deg <= 1.5, (dx, dy, yaw, e_mm, e_deg)
    stack.report(dx, dy, yaw, msgs, p_true, yaw_true)      # appends max errors to /build/vision_sim_errors.txt


def test_cube_out_of_view_is_invalid(stack):
    x, y = 1.0, 0.26                                       # behind the stand (falls to the floor): the default camera
                                                           # pose sees the whole table, so no table spot is out of view
    assert not stack.cube_in_image(x, y)                   # precondition from jax_description pose (camera may move, TODO #3)
    stack.reset_cube(x, y, 0.0)
    msgs = stack.collect_cubes(seconds=1.5, skip=0.5)
    assert len(msgs) >= 5 and not any(m.valid for m in msgs) and all(m.confidence == 0.0 for m in msgs)
    stack.reset_cube(REF_X + HOME[0], REF_Y + HOME[1], HOME[2])
    assert stack.wait_valid(timeout=3.0)                   # back in view -> valid again, no restart
