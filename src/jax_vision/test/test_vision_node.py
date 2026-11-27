"""vision_node with synthetic frames over ROS (plan 6 Task 2). ROS domain 78, no simulator."""
import os
import signal
import subprocess
import threading
import time

import numpy as np
import pytest
import rclpy
from geometry_msgs.msg import TransformStamped
from rclpy.executors import SingleThreadedExecutor
from rclpy.qos import QoSProfile, ReliabilityPolicy
from sensor_msgs.msg import CameraInfo, Image
from tf2_ros import StaticTransformBroadcaster

from jax_interfaces.msg import CubeState
from synth import K, REF, T_BASE_OPT, doc_to_base, render_scene

DOMAIN = 78
# Container-local discovery: all test containers share one docker network, and another lane's run used this
# domain id too (its sim_node / robot_state_publisher reached vision_node; plan 6 ledger, Task 3). Read by
# rclpy.init and inherited by the launched processes.
os.environ["ROS_AUTOMATIC_DISCOVERY_RANGE"] = "LOCALHOST"
# Whole frames through shared memory (fastdds_shm.xml): over UDP loopback best-effort frames were lost when
# the host was oversubscribed (40/100 delivered at load 25), which would test the machine, not vision_node.
os.environ["FASTRTPS_DEFAULT_PROFILES_FILE"] = os.path.join(os.path.dirname(os.path.abspath(__file__)), "fastdds_shm.xml")
OPTICAL = "camera_color_optical_frame"
REF_SCENE, EMPTY_SCENE = [(REF, 0.0, 0)], []


def xyz(m):
    return np.array([m.position.x, m.position.y, m.position.z])


def stamp(m):
    return (m.header.stamp.sec, m.header.stamp.nanosec)


def stop(p):
    if p.poll() is None:
        p.send_signal(signal.SIGINT)
        try:
            p.wait(timeout=8)
        except subprocess.TimeoutExpired:
            p.kill()
            p.wait()


def vision_procs():
    r = subprocess.run(["pgrep", "-f", "lib/jax_vision/vision_node"], capture_output=True, text=True)
    return r.stdout.split()


def matrix_to_transform(T, parent, child):
    t = TransformStamped()
    t.header.frame_id, t.child_frame_id = parent, child
    t.transform.translation.x, t.transform.translation.y, t.transform.translation.z = (float(v) for v in T[:3, 3])
    R = T[:3, :3]
    w = np.sqrt(max(0.0, 1.0 + R[0, 0] + R[1, 1] + R[2, 2])) / 2
    x = np.copysign(np.sqrt(max(0.0, 1.0 + R[0, 0] - R[1, 1] - R[2, 2])) / 2, R[2, 1] - R[1, 2])
    y = np.copysign(np.sqrt(max(0.0, 1.0 - R[0, 0] + R[1, 1] - R[2, 2])) / 2, R[0, 2] - R[2, 0])
    z = np.copysign(np.sqrt(max(0.0, 1.0 - R[0, 0] - R[1, 1] + R[2, 2])) / 2, R[1, 0] - R[0, 1])
    r = t.transform.rotation
    r.x, r.y, r.z, r.w = float(x), float(y), float(z), float(w)
    return t


class Ros:
    def __init__(self):
        rclpy.init(domain_id=DOMAIN)
        self.node = rclpy.create_node("test_vision_feeder")
        rel = QoSProfile(depth=10, reliability=ReliabilityPolicy.RELIABLE)
        self.color = self.node.create_publisher(Image, "/camera/camera/color/image_raw", rel)
        self.depth = self.node.create_publisher(Image, "/camera/camera/aligned_depth_to_color/image_raw", rel)
        self.info = self.node.create_publisher(CameraInfo, "/camera/camera/color/camera_info", rel)
        self.cubes = []
        self.node.create_subscription(CubeState, "/vision/cube", self.cubes.append,
                                      QoSProfile(depth=100, reliability=ReliabilityPolicy.RELIABLE))
        self.ex = SingleThreadedExecutor()
        self.ex.add_node(self.node)
        threading.Thread(target=self.ex.spin, daemon=True).start()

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


@pytest.fixture(scope="module")
def ros():
    r = Ros()
    yield r
    r.close()


_SCENES = {}


def scene_images(scene):
    key = repr(scene)
    if key not in _SCENES:
        _SCENES[key] = render_scene(scene)
    return _SCENES[key]


class Feed:
    def __init__(self, ros):
        self.ros = ros
        self.tf_node = None
        env = dict(os.environ, ROS_DOMAIN_ID=str(DOMAIN))
        self.proc = subprocess.Popen(["ros2", "launch", "jax_vision", "vision.launch.py"], env=env)
        ok = ros.wait(lambda: ros.color.get_subscription_count() > 0 and ros.depth.get_subscription_count() > 0
                      and ros.info.get_subscription_count() > 0
                      and ros.node.count_publishers("/vision/cube") > 0, 20.0)
        # Graph counts only say the peer exists; frames sent before both data paths match are lost. Warm up with
        # empty frames (no camera_info, so K stays unset) until vision_node answers, then start clean.
        ok = ok and self._warm_up(10.0)
        if not ok:
            self.close()
            raise AssertionError("vision_node did not subscribe / answer on /vision/cube")
        ros.cubes.clear()

    def _warm_up(self, timeout):
        gray, depth = scene_images(EMPTY_SCENE)
        end = time.monotonic() + timeout
        while time.monotonic() < end:
            self._send(gray, depth, False)
            time.sleep(0.1)
            if self.ros.cubes:
                time.sleep(0.3)                       # let the last warm-up answers arrive before clearing
                return True
        return False

    def static_tf(self, T):
        self.tf_node = rclpy.create_node("test_vision_tf")
        self.tf_br = StaticTransformBroadcaster(self.tf_node)
        t = matrix_to_transform(T, "base_link", OPTICAL)
        t.header.stamp = self.tf_node.get_clock().now().to_msg()
        self.tf_br.sendTransform(t)

    def _send(self, gray, depth, info):
        st = self.ros.node.get_clock().now().to_msg()
        h, w = gray.shape
        c = Image()
        c.header.stamp, c.header.frame_id = st, OPTICAL
        c.height, c.width, c.encoding, c.is_bigendian, c.step = h, w, "rgb8", 0, w * 3
        c.data = np.repeat(gray[:, :, None], 3, axis=2).tobytes()
        d = Image()
        d.header.stamp, d.header.frame_id = st, OPTICAL
        d.height, d.width, d.encoding, d.is_bigendian, d.step = h, w, "16UC1", 0, w * 2
        d.data = depth.astype(np.uint16).tobytes()
        if info:
            i = CameraInfo()
            i.header.stamp, i.header.frame_id = st, OPTICAL
            i.height, i.width, i.distortion_model = h, w, "plumb_bob"
            i.d = [0.0] * 5
            i.k = [float(v) for v in K.ravel()]
            self.ros.info.publish(i)
        self.ros.color.publish(c)
        self.ros.depth.publish(d)
        return (st.sec, st.nanosec)

    def frames(self, scene, n, info):
        gray, depth = scene_images(scene)
        out = []
        for _ in range(n):
            out.append(self._send(gray, depth, info))
            time.sleep(0.1)
        return out

    def cubes_for(self, stamps):
        s = set(stamps)
        return [m for m in list(self.ros.cubes) if stamp(m) in s]

    def until_valid(self, scene, timeout):
        gray, depth = scene_images(scene)
        sent = []
        end = time.monotonic() + timeout
        while time.monotonic() < end:
            sent.append(self._send(gray, depth, True))
            time.sleep(0.1)
            good = [m for m in self.cubes_for(sent) if m.valid]
            if good:
                return good[-1]
        raise AssertionError(f"no valid /vision/cube within {timeout} s")

    def close(self):
        stop(self.proc)
        if self.tf_node is not None:
            self.tf_node.destroy_node()
            self.tf_node = None


@pytest.fixture
def feed(ros):
    ros.cubes.clear()
    f = Feed(ros)
    yield f
    f.close()
    assert Ros.wait(lambda: not vision_procs(), 5.0), vision_procs()


def test_invalid_until_info_and_tf_then_valid(feed):
    s1 = feed.frames(REF_SCENE, n=5, info=False)          # color + depth only
    s2 = feed.frames(REF_SCENE, n=5, info=True)           # + camera_info, still no TF
    time.sleep(0.5)
    got = feed.cubes_for(s1 + s2)
    missing = [i for i, s in enumerate(s1 + s2) if s not in {stamp(m) for m in got}]
    assert len(got) >= 6 and not any(m.valid for m in got) and all(m.confidence == 0.0 for m in got), missing
    feed.static_tf(T_BASE_OPT)                            # base_link -> camera_color_optical_frame
    m = feed.until_valid(REF_SCENE, timeout=3.0)          # keeps sending frames
    assert np.linalg.norm(xyz(m) - doc_to_base(REF)) <= 0.002 and feed.proc.poll() is None


def test_one_message_per_frame_with_its_stamp(feed):
    feed.static_tf(T_BASE_OPT)
    feed.until_valid(REF_SCENE, 3.0)
    sent = feed.frames(REF_SCENE, n=10, info=True)
    time.sleep(0.5)
    got = [stamp(m) for m in feed.cubes_for(sent)]
    missing = [i for i, s in enumerate(sent) if s not in set(got)]
    assert len(got) == len(set(got)) and len(got) >= 8, missing   # one per frame, no duplicates (best-effort may drop one)
    assert all(m.header.frame_id == "base_link" and m.valid for m in feed.cubes_for(sent))


def test_marker_gone_is_invalid_at_once(feed):            # no stale value after the marker disappears
    feed.static_tf(T_BASE_OPT)
    feed.until_valid(REF_SCENE, 3.0)
    gone = feed.frames(EMPTY_SCENE, n=5, info=True)
    time.sleep(0.5)
    after = feed.cubes_for(gone)
    assert after and all(not m.valid and m.confidence == 0.0 and xyz(m).tolist() == [0.0, 0.0, 0.0] for m in after)
