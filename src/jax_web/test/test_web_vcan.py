"""web_node against the simulator stack on its own vcan (plan 8 Task 4).

Stack as src/jax_robot/test/test_grasp_vcan.py (sim_node + can_node + device nodes + robot_state_publisher +
init_service + robot_service) plus joint_state_merger and web_node on port 18080, driven through web_node's HTTP /
WebSocket API with aiohttp's client. sim_node and web_node use the shared-memory profile (camera frames, as the
compose sim / web services); the rest UDP. A second web_node alone in another domain (nothing else there) on
port 18081 checks the answers without a stack.
"""
import asyncio
import json
import os
import signal
import subprocess
import threading
import time
import xml.etree.ElementTree as ET

import aiohttp
import cv2
import numpy as np
import pytest
import rclpy
from ament_index_python.packages import get_package_prefix, get_package_share_directory
from diagnostic_msgs.msg import DiagnosticArray
from geometry_msgs.msg import PoseStamped
from rclpy.action import ActionClient
from rclpy.executors import SingleThreadedExecutor
from rclpy.qos import QoSProfile, ReliabilityPolicy, qos_profile_sensor_data

from jax_interfaces.action import Grasp
from jax_interfaces.msg import Ak45Feedback, CubeState

DOMAIN, ALONE_DOMAIN = 80, 81
# Container-local discovery and own domains, as jax_vision's tests: other packages' stacks run in parallel in this
# container on vcan0 / the suite's domain. Read by rclpy.init and inherited by the launched processes.
os.environ["ROS_AUTOMATIC_DISCOVERY_RANGE"] = "LOCALHOST"
IFACE = "vcan_web"
PORT, ALONE_PORT = 18080, 18081
SHM_PROFILE = os.environ.get("JAX_SHM_PROFILES_FILE") or os.path.normpath(
    os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "..", "docker", "fastdds_shm.xml"))


def _have_iface():
    if os.path.exists(f"/sys/class/net/{IFACE}"):
        return True
    r = subprocess.run(f"ip link add dev {IFACE} type vcan && ip link set up {IFACE}", shell=True,
                       capture_output=True)
    return r.returncode == 0


pytestmark = pytest.mark.skipif(not _have_iface(), reason=f"{IFACE} not available (needs NET_ADMIN)")


def exe(pkg, name):
    return os.path.join(get_package_prefix(pkg), "lib", pkg, name)


def stop(p):
    if p.poll() is None:
        p.send_signal(signal.SIGINT)
        try:
            p.wait(timeout=8)
        except subprocess.TimeoutExpired:
            p.kill()
            p.wait()


def wait(cond, timeout):
    end = time.monotonic() + timeout
    while time.monotonic() < end:
        if cond():
            return True
        time.sleep(0.02)
    return False


def http_up(port, timeout=30.0):
    async def probe():
        try:
            async with aiohttp.ClientSession() as s, s.get(f"http://127.0.0.1:{port}/robot.urdf",
                                                           timeout=aiohttp.ClientTimeout(total=1.0)) as r:
                return r.status == 200
        except (aiohttp.ClientError, asyncio.TimeoutError):
            return False
    return wait(lambda: asyncio.run(probe()), timeout)


def start_web(port, domain, shm=True):
    env = dict(os.environ, ROS_DOMAIN_ID=str(domain))
    if shm:
        env["FASTRTPS_DEFAULT_PROFILES_FILE"] = SHM_PROFILE
    p = subprocess.Popen([exe("jax_web", "web_node"), "--ros-args", "-p", f"port:={port}"], env=env)
    if not http_up(port):
        stop(p)
        raise AssertionError(f"web_node not serving on {port}")
    return p


class Ros:
    """Test-side node: only to know when the stack is ready (as test_grasp_vcan's fixture)."""

    def __init__(self):
        rclpy.init(domain_id=DOMAIN)
        self.node = rclpy.create_node("test_web_client")
        rel = QoSProfile(depth=50, reliability=ReliabilityPolicy.RELIABLE)
        self.msgs = {"status": [], "cube": [], "can": [], "feedback": []}
        self.node.create_subscription(DiagnosticArray, "/sim/status", self.msgs["status"].append, rel)
        self.node.create_subscription(DiagnosticArray, "/can/status", self.msgs["can"].append, rel)
        self.node.create_subscription(PoseStamped, "/sim/truth/cube", self.msgs["cube"].append, rel)
        self.node.create_subscription(Ak45Feedback, "/can/ak45/feedback", self.msgs["feedback"].append,
                                      qos_profile_sensor_data)
        self.action = ActionClient(self.node, Grasp, "/robot/grasp")
        self.ex = SingleThreadedExecutor()
        self.ex.add_node(self.node)
        threading.Thread(target=self.ex.spin, daemon=True).start()

    def close(self):
        self.ex.shutdown()
        self.node.destroy_node()
        rclpy.shutdown()


@pytest.fixture(scope="module")
def stack():
    ros = Ros()
    env = dict(os.environ, ROS_DOMAIN_ID=str(DOMAIN))
    procs = {}
    try:
        procs["sim"] = subprocess.Popen([exe("jax_sim", "sim_node"), "--ros-args", "-p", "seed:=1",
                                         "-p", f"can_interface:={IFACE}"],
                                        env=dict(env, FASTRTPS_DEFAULT_PROFILES_FILE=SHM_PROFILE), cwd="/tmp")
        assert wait(lambda: len(ros.msgs["status"]) > 0, 30.0), "/sim/status"
        procs["can"] = subprocess.Popen([exe("jax_can", "can_node"), "--ros-args", "-p", f"can_interface:={IFACE}"],
                                        env=env)
        for n in ("ak45_node", "finger_node", "servo_node"):
            procs[n] = subprocess.Popen([exe("jax_devices", n)], env=env)
        procs["rsp"] = subprocess.Popen(["ros2", "launch", "jax_description", "description.launch.py"], env=env)
        procs["merger"] = subprocess.Popen([exe("jax_robot", "joint_state_merger")], env=env)
        procs["init"] = subprocess.Popen([exe("jax_robot", "init_service")], env=env)
        procs["robot"] = subprocess.Popen([exe("jax_robot", "robot_service")], env=env)
        procs["web"] = start_web(PORT, DOMAIN)
        assert wait(lambda: len(ros.msgs["feedback"]) > 0, 15.0), "/can/ak45/feedback"
        assert ros.action.wait_for_server(timeout_sec=30.0), "/robot/grasp action server"
        assert wait(lambda: ros.msgs["can"] and ros.msgs["cube"], 10.0), "/can/status, /sim/truth/cube"
        time.sleep(1.0)
        yield ros
    finally:
        for p in reversed(list(procs.values())):
            stop(p)
        ros.close()


@pytest.fixture(scope="module")
def alone():
    p = start_web(ALONE_PORT, ALONE_DOMAIN)
    yield
    stop(p)


class Client:
    """One WebSocket client: collects state and reply messages in the background of an asyncio test."""

    def __init__(self, session, port, client_id, autoping=True):
        self.session, self.port, self.id, self.autoping = session, port, client_id, autoping
        self.states, self.replies, self.ws, self.task = [], [], None, None

    async def __aenter__(self):
        self.ws = await self.session.ws_connect(f"http://127.0.0.1:{self.port}/ws?client={self.id}",
                                                autoping=self.autoping)
        if self.autoping:
            self.task = asyncio.ensure_future(self._read())
        return self

    async def __aexit__(self, *exc):
        if self.task:
            self.task.cancel()
        await self.ws.close()

    async def _read(self):
        async for msg in self.ws:
            if msg.type == aiohttp.WSMsgType.TEXT:
                m = json.loads(msg.data)
                (self.states if m["type"] == "state" else self.replies).append((time.monotonic(), m))

    async def send(self, **cmd):
        await self.ws.send_str(json.dumps(cmd))

    async def reply(self, cmd, timeout, since=0.0):
        end = time.monotonic() + timeout
        while time.monotonic() < end:
            for t, m in self.replies:
                if t >= since and m["cmd"] == cmd:
                    return m
            await asyncio.sleep(0.02)
        raise AssertionError(f"no {cmd!r} reply in {timeout} s; replies {[m for _, m in self.replies]}")

    async def until_state(self, cond, timeout):
        end = time.monotonic() + timeout
        while time.monotonic() < end:
            if self.states and cond(self.states[-1][1]):
                return self.states[-1][1]
            await asyncio.sleep(0.02)
        raise AssertionError(f"state condition not met in {timeout} s; last {self.states[-1][1] if self.states else None}")

    async def command(self, timeout, **cmd):
        t = time.monotonic()
        await self.send(**cmd)
        return await self.reply(cmd["cmd"], timeout, since=t), time.monotonic() - t


def run(coro):
    return asyncio.run(coro)


async def read_jpeg_parts(port, n, timeout, keep=lambda img: True):
    """First n JPEG parts of /video.mjpg for which keep(decoded image) holds, within timeout."""
    out = []
    async with aiohttp.ClientSession() as s:
        async with s.get(f"http://127.0.0.1:{port}/video.mjpg") as r:
            assert r.status == 200 and r.headers["Content-Type"].startswith("multipart/x-mixed-replace")
            buf, end = b"", time.monotonic() + timeout
            while len(out) < n:
                left = end - time.monotonic()
                assert left > 0, f"{len(out)} of {n} JPEG parts in {timeout} s"
                buf += await asyncio.wait_for(r.content.read(65536), left)
                while True:
                    a = buf.find(b"\xff\xd8")
                    b = buf.find(b"\xff\xd9", a + 2) if a >= 0 else -1
                    if b < 0:
                        break
                    img = cv2.imdecode(np.frombuffer(buf[a:b + 2], np.uint8), cv2.IMREAD_COLOR)
                    buf = buf[b + 2:]
                    if img is not None and keep(img):
                        out.append((time.monotonic(), img))
    return out


# ------------------------------------------------------------------ without a stack
def test_video_without_camera(alone):
    t0 = time.monotonic()
    (t, img), = run(read_jpeg_parts(ALONE_PORT, 1, 2.0))
    assert t - t0 <= 2.0
    assert img.shape == (360, 640, 3) and float(img.std()) < 1.0          # grey placeholder

    async def go():
        async with aiohttp.ClientSession() as s, Client(s, ALONE_PORT, "cam") as c:
            st = await c.until_state(lambda m: True, 2.0)
            assert st["camera"] is False and st["mode"] == "REAL"
    run(go())


def test_command_without_stack_fails_fast(alone):
    async def go():
        async with aiohttp.ClientSession() as s, Client(s, ALONE_PORT, "nostack") as c:
            for cmd in ({"cmd": "init"}, {"cmd": "stop"}, {"cmd": "grasp", "source": "vision"},
                        {"cmd": "grasp", "source": "vision"}):
                r, dt = await c.command(3.5, **cmd)
                assert r["ok"] is False and r["message"] and dt <= 3.5, (cmd, r, dt)
                assert r["message"] != "grasp already running", r          # a failed grasp releases the gate
            for cmd, why in (({"cmd": "reset"}, "SIM"), ({"cmd": "cancel"}, "no grasp"), ({"cmd": "arm"}, "not allowed")):
                r, dt = await c.command(1.0, **cmd)
                assert r["ok"] is False and why in r["message"], (cmd, r)
    run(go())


def test_sigint_exits_cleanly():
    p = start_web(ALONE_PORT + 1, ALONE_DOMAIN)
    p.send_signal(signal.SIGINT)
    try:
        assert p.wait(timeout=5.0) == 0, p.returncode
    finally:
        stop(p)


def test_cross_origin_websocket_refused(alone):
    """Another web page open in the operator's browser must not drive the robot (cross-site WebSocket)."""
    async def go():
        async with aiohttp.ClientSession() as s:
            with pytest.raises(aiohttp.WSServerHandshakeError) as e:
                await s.ws_connect(f"http://127.0.0.1:{ALONE_PORT}/ws?client=x", origin="http://evil.example")
            assert e.value.status == 403
            ws = await s.ws_connect(f"http://127.0.0.1:{ALONE_PORT}/ws?client=y",
                                    origin=f"http://127.0.0.1:{ALONE_PORT}")      # the page itself
            msg = await ws.receive(timeout=2.0)
            assert json.loads(msg.data)["type"] == "state"
            await ws.close()
    run(go())


def test_page_and_modules_served(alone):
    """index.html, and every module it reaches through the import map, served as JavaScript (offline: no CDN)."""
    import re

    async def go():
        async with aiohttp.ClientSession() as s:
            async with s.get(f"http://127.0.0.1:{ALONE_PORT}/") as r:
                assert r.status == 200
                html = await r.text()
            assert "http://" not in html and "https://" not in html
            imap = json.loads(re.search(r'<script type="importmap">(.*?)</script>', html, re.S).group(1))["imports"]
            todo, seen = ["/static/app.js"], set()
            while todo:
                url = todo.pop()
                if url in seen:
                    continue
                seen.add(url)
                async with s.get(f"http://127.0.0.1:{ALONE_PORT}{url}") as r:
                    assert r.status == 200, url
                    assert r.headers["Content-Type"].split(";")[0] in ("text/javascript", "application/javascript"), \
                        (url, r.headers["Content-Type"])
                    src = await r.text()
                for spec in re.findall(r"""^\s*import\b[^'"]*['"]([^'"]+)['"]""", src, re.M):
                    if spec in imap:
                        todo.append(imap[spec])
                    elif any(spec.startswith(k) for k in imap if k.endswith("/")):
                        k = next(k for k in imap if k.endswith("/") and spec.startswith(k))
                        todo.append(imap[k] + spec[len(k):])
                    elif spec.startswith("/"):
                        todo.append(spec)
                    else:
                        todo.append(url.rsplit("/", 1)[0] + "/" + spec)
            assert len(seen) >= 8, sorted(seen)                    # app, view3d, three, controls, loaders, urdf
            async with s.get(f"http://127.0.0.1:{ALONE_PORT}/static/style.css") as r:
                assert r.status == 200
    run(go())


# ------------------------------------------------------------------ with the simulator stack
def test_state_stream_10hz(stack):
    async def go():
        async with aiohttp.ClientSession() as s, Client(s, PORT, "rate") as c:
            await c.until_state(lambda m: True, 3.0)
            n0 = len(c.states)
            await asyncio.sleep(2.0)
            assert len(c.states) - n0 >= 20, len(c.states) - n0
            st = c.states[-1][1]
            # /ak45/state starts with /init (the power-on offsets); before it the angles are unknown
            assert st["mode"] == "SIM" and st["can"]["level"] != "none" and not st["stale"]["can"], st
            assert st["ak45_deg"] == [None] * 4 and st["stale"]["ak45"], st
            assert len(st["joints"]) == 14, sorted(st["joints"])
    run(go())


def test_urdf_and_one_mesh_served(stack):
    async def go():
        async with aiohttp.ClientSession() as s:
            async with s.get(f"http://127.0.0.1:{PORT}/robot.urdf") as r:
                assert r.status == 200
                root = ET.fromstring(await r.text())
            uri = next(m.get("filename") for m in root.iter("mesh"))
            async with s.get(f"http://127.0.0.1:{PORT}{uri}") as r:
                assert r.status == 200 and len(await r.read()) > 100, uri
            dae = next(m.get("filename") for m in root.iter("mesh") if m.get("filename").endswith(".dae"))
            pkg, rel = dae[len("/meshes/"):].split("/", 1)
            size = os.path.getsize(os.path.join(get_package_share_directory(pkg), rel))
            for _ in range(2):                                   # compressed once, then from memory
                async with s.get(f"http://127.0.0.1:{PORT}{dae}", headers={"Accept-Encoding": "gzip"}) as r:
                    assert r.status == 200 and r.headers.get("Content-Encoding") == "gzip", dict(r.headers)
                    assert len(await r.read()) == size              # aiohttp's client inflates it
            async with s.get(f"http://127.0.0.1:{PORT}/meshes/jax_description/../../../etc/passwd") as r:
                assert r.status == 404
            async with s.get(f"http://127.0.0.1:{PORT}/meshes/jax_description/package.xml") as r:
                assert r.status == 404
    run(go())


def test_camera_pose_and_scene(stack):
    """3D view inputs: camera pose from TF (frame from camera_info), intrinsics from camera_info, table box."""
    async def go():
        async with aiohttp.ClientSession() as s, Client(s, PORT, "scene") as c:
            st = await c.until_state(lambda m: m["camera_pose"] and m["camera_pose"]["K"], 5.0)
            cp = st["camera_pose"]
            assert cp["K"]["w"] > 0 and cp["K"]["fx"] > 0 and abs(sum(v * v for v in cp["q"]) - 1.0) < 1e-3, cp
            assert 0.5 < cp["p"][2] < 2.0, cp                      # above the table, in base_link
            async with s.get(f"http://127.0.0.1:{PORT}/scene.json") as r:
                assert r.status == 200
                scene = await r.json()
            t = scene["table"]
            # jax_sim.world table (document frame centre (-0.625, 0, 0.715), half (0.40, 0.60, 0.02)) in base_link
            assert t["center"] == pytest.approx([0.01, -0.625, 0.72], abs=1e-6), t
            assert t["half"] == pytest.approx([0.60, 0.40, 0.02], abs=1e-6), t
            assert scene["cube_m"] == pytest.approx(0.05)
    run(go())


def test_vision_cube_in_state(stack):
    """/vision/cube (base_link) -> cube in the document frame + base_link position; the ROS side keeps running."""
    from jax_robot.grasp_logic import base_to_doc
    pub = stack.node.create_publisher(CubeState, "/vision/cube", qos_profile_sensor_data)
    base = (0.26, -0.295, 0.765)
    stop_pub = threading.Event()

    def relay():
        while not stop_pub.is_set():
            m = CubeState(valid=True, yaw_deg=12.0, confidence=1.0)
            m.header.frame_id = "base_link"
            m.position.x, m.position.y, m.position.z = base
            pub.publish(m)
            time.sleep(0.05)
    th = threading.Thread(target=relay, daemon=True)
    th.start()

    async def go():
        async with aiohttp.ClientSession() as s, Client(s, PORT, "vision") as c:
            st = await c.until_state(lambda m: m["cube"]["valid"], 5.0)
            doc = base_to_doc(base)
            assert (st["cube"]["x"], st["cube"]["y"]) == pytest.approx((doc[0], doc[1]), abs=1e-6), st["cube"]
            assert st["cube"]["base"] == pytest.approx(list(base)) and st["cube"]["yaw"] == pytest.approx(12.0)
            n = len(c.states)
            await asyncio.sleep(1.0)
            assert not c.states[-1][1]["stale"]["can"] and len(c.states) > n, "ROS side stopped"
    try:
        run(go())
    finally:
        stop_pub.set()
        th.join(1.0)
        stack.node.destroy_publisher(pub)


def web_topics(ros):
    try:
        return {t for t, _ in ros.node.get_subscriber_names_and_types_by_node("web_node", "/")}
    except Exception:
        return None


def test_camera_image_only_while_watched(stack):
    """Idle web_node does not take the 30 Hz colour frames (measured 14 % of a core idle with them); camera_info
    still says whether the camera runs."""
    image = "/camera/camera/color/image_raw"
    assert wait(lambda: web_topics(stack) and "/can/status" in web_topics(stack), 10.0), web_topics(stack)
    assert image not in web_topics(stack)

    async def go():
        async with aiohttp.ClientSession() as s, Client(s, PORT, "idle") as c:
            st = await c.until_state(lambda m: True, 2.0)
            assert st["camera"] is True                              # from camera_info
            async with s.get(f"http://127.0.0.1:{PORT}/video.mjpg") as r:
                await r.content.read(1000)
                assert await asyncio.to_thread(wait, lambda: image in (web_topics(stack) or ()), 5.0)
        assert await asyncio.to_thread(wait, lambda: image not in (web_topics(stack) or {image}), 5.0)
    run(go())


def test_video_frames(stack):
    t0 = time.monotonic()
    parts = run(read_jpeg_parts(PORT, 2, 5.0, keep=lambda img: float(img.std()) > 5.0))   # camera, not grey
    assert len(parts) == 2 and parts[-1][0] - t0 <= 5.0
    # fit into 640x360, aspect kept: the simulated 848x480 camera -> 636x360
    assert all(img.shape == (360, 636, 3) for _, img in parts), [img.shape for _, img in parts]


def test_init_then_grasp_sim_truth_done(stack):
    async def go():
        async with aiohttp.ClientSession() as s, Client(s, PORT, "op") as c:
            await c.until_state(lambda m: not m["stale"]["can"] and m["mode"] == "SIM", 10.0)
            r, _ = await c.command(30.0, cmd="init")
            assert r["ok"], r
            await c.until_state(lambda m: not m["stale"]["ak45"] and None not in m["ak45_deg"], 3.0)
            await asyncio.sleep(0.5)                     # device-node states reach robot_service
            r, _ = await c.command(5.0, cmd="grasp", source="sim_truth")
            assert r["ok"], r
            await c.until_state(lambda m: m["grasp"]["running"], 5.0)
            res = await c.reply("grasp_result", 40.0)
            assert res["ok"] and "done" in res["message"], res
            assert any(m["cube_used"] for _, m in c.states), "no /robot/cube_marker in the state during the grasp"
            st = await c.until_state(lambda m: not m["grasp"]["running"], 2.0)
            assert st["grasp"]["last"]["success"] and st["grasp"]["stage"] == "done", st["grasp"]
    run(go())


def test_disconnect_during_grasp_cancels(stack):
    """The operator's laptop goes away mid-grasp (no close frame, no pong): the goal is canceled ~2 s later."""
    async def go():
        async with aiohttp.ClientSession() as s, Client(s, PORT, "watch") as w:
            r, _ = await w.command(15.0, cmd="reset")       # arm in the L pose after the last test
            assert r["ok"], r
            await asyncio.sleep(5.0)                        # AK45 boot silence, then feedback again
            r, _ = await w.command(30.0, cmd="init")
            assert r["ok"], r
            await asyncio.sleep(0.5)
            async with Client(s, PORT, "laptop", autoping=False) as lap:     # never answers the server's pings
                t = time.monotonic()
                await lap.send(cmd="grasp", source="sim_truth")
                await w.until_state(lambda m: m["grasp"]["running"], 5.0)
                res = await w.reply("grasp_result", 10.0, since=t)
                assert not res["ok"] and "canceled" in res["message"], res
                assert time.monotonic() - t >= 2.0
    run(go())
