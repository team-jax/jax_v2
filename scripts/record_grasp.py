#!/usr/bin/env python3
"""Demo videos of real /robot/grasp runs in the simulator (record live, render offline).

  record  inside a container that runs sim_node + the stack (scripts/record_grasp_stack.sh starts both):
          per cell up to --tries x (/sim/reset at the cell -> /init -> /robot/grasp cube_source), stopping at the
          first success (--all-tries: every try). While a try runs it records /sim/truth/joint_states,
          /sim/truth/cube, /sim/truth/pad_force, the RealSense colour image (JPEG), /vision/cube, /robot/cube_marker,
          the action feedback / result and the service replies, one pickle per try plus manifest.json.
  render  offline, from the recordings: per try <clip>.webm (VP8) + <clip>.gif (+ <clip>.mp4 if H.264 encodes)
          and combined.webm / combined.mp4 of the successful tries, README.md.

Frame: left a third-person MuJoCo view (960x540) of the recorded state, right the recorded RealSense colour frame with
the ArUco detection, vision_node's /vision/cube and the chain's cube (/robot/cube_marker) drawn on it, bottom a
text bar (stage, chain time, true cube height above the table, result).

Why offline: the third-person view is drawn after the run from the recorded truth state, so recording adds no
GPU work to the simulator process and no load beyond a few subscriptions to the stack under test, the timeline is
an even 30 fps, and the view can be changed later without re-running the robot. The left view re-renders the
same robot_v3 URDF and joint angles the simulator ran; by default with the URDF's visual meshes (.dae, which
the simulator cannot load and so draws the collision meshes); --look sim draws exactly the simulator's geometry.
"""
import argparse
import json
import math
import os
import pickle
import re
import struct
import sys
import tempfile
import threading
import time
import xml.etree.ElementTree as ET

os.environ.setdefault("MUJOCO_GL", "egl")

import cv2  # noqa: E402
import numpy as np  # noqa: E402

FPS = 30
LEFT_W, LEFT_H = 960, 540
BAR_H = 124
FRAME_W, FRAME_H = 2 * LEFT_W, LEFT_H + BAR_H
TABLE_TOP_Z = 0.735                     # jax_sim.world: TABLE_CENTER z + TABLE_HALF z
CUBE_HALF = 0.025
STAGES = ("reset", "init", "raise", "settle", "push", "grasp", "return", "done")
LEAD_S, TAIL_S = 1.5, 3.0               # clip: from LEAD_S before /init to TAIL_S after the result


# ====================================================================== record
def cmd_record(a):
    import rclpy
    from geometry_msgs.msg import PoseStamped
    from rclpy.action import ActionClient
    from rclpy.executors import SingleThreadedExecutor
    from rclpy.qos import QoSProfile, ReliabilityPolicy, qos_profile_sensor_data
    from sensor_msgs.msg import Image, JointState
    from std_msgs.msg import Float64MultiArray
    from visualization_msgs.msg import Marker

    from jax_interfaces.action import Grasp
    from jax_interfaces.msg import CubeState
    from jax_interfaces.srv import Init, SimReset

    os.makedirs(a.out, exist_ok=True)
    rclpy.init()
    node = rclpy.create_node("record_grasp")
    lock = threading.Lock()
    state = {"rec": None, "seen": {}}
    now = time.time

    def stamp(h):
        return h.stamp.sec + 1e-9 * h.stamp.nanosec

    def put(key, item):
        with lock:
            state["seen"][key] = state["seen"].get(key, 0) + 1
            if state["rec"] is not None:
                state["rec"][key].append(item)

    def on_joints(m):
        with lock:
            if state["rec"] is not None and not state["rec"]["joint_names"]:
                state["rec"]["joint_names"] = list(m.name)
        put("joints", (stamp(m.header), np.asarray(m.position, np.float64)))

    def on_cube(m):
        p, q = m.pose.position, m.pose.orientation
        put("cube", (stamp(m.header), (p.x, p.y, p.z), (q.w, q.x, q.y, q.z)))

    def on_pads(m):
        put("pads", (now(), tuple(m.data)))

    def on_color(m):
        if state["rec"] is None:
            put("color_idle", None)
            return
        px = np.frombuffer(bytes(m.data), np.uint8).reshape(m.height, m.step)[:, :m.width * 3]
        px = px.reshape(m.height, m.width, 3)
        bgr = cv2.cvtColor(px, cv2.COLOR_RGB2BGR) if m.encoding == "rgb8" else px
        ok, jpg = cv2.imencode(".jpg", bgr, [cv2.IMWRITE_JPEG_QUALITY, a.jpeg_quality])
        if ok:
            put("color", (stamp(m.header), jpg.tobytes()))

    def on_vision(m):
        put("vision", (stamp(m.header), bool(m.valid), (m.position.x, m.position.y, m.position.z),
                       float(m.yaw_deg), float(m.confidence), now()))

    def on_marker(m):
        p, q = m.pose.position, m.pose.orientation
        put("marker", (stamp(m.header), (p.x, p.y, p.z), (q.w, q.x, q.y, q.z), now()))

    rel = QoSProfile(depth=50, reliability=ReliabilityPolicy.RELIABLE)
    node.create_subscription(JointState, "/sim/truth/joint_states", on_joints, rel)
    node.create_subscription(PoseStamped, "/sim/truth/cube", on_cube, rel)
    node.create_subscription(Float64MultiArray, "/sim/truth/pad_force", on_pads, rel)
    node.create_subscription(Image, "/camera/camera/color/image_raw", on_color, qos_profile_sensor_data)
    node.create_subscription(CubeState, "/vision/cube", on_vision, rel)
    node.create_subscription(Marker, "/robot/cube_marker", on_marker, rel)
    action = ActionClient(node, Grasp, "/robot/grasp")
    reset_cli = node.create_client(SimReset, "/sim/reset")
    init_cli = node.create_client(Init, "/init")
    ex = SingleThreadedExecutor()
    ex.add_node(node)
    threading.Thread(target=ex.spin, daemon=True).start()

    def wait(cond, timeout):
        end = time.monotonic() + timeout
        while time.monotonic() < end:
            if cond():
                return True
            time.sleep(0.02)
        return False

    def call(cli, req, timeout):
        f = cli.call_async(req)
        if not wait(f.done, timeout):
            raise TimeoutError(f"{cli.srv_name}: no reply in {timeout} s")
        return f.result()

    def log(msg):
        print(f"[record_grasp {time.strftime('%H:%M:%S')}] {msg}", flush=True)

    # the stack must be up: services, action server, truth, colour frames, vision
    for what, ok in (("/sim/reset", lambda: reset_cli.wait_for_service(timeout_sec=0.5)),
                     ("/init", lambda: init_cli.wait_for_service(timeout_sec=0.5)),
                     ("/robot/grasp", lambda: action.wait_for_server(timeout_sec=0.5)),
                     ("/sim/truth/joint_states", lambda: state["seen"].get("joints", 0) > 0),
                     ("colour frames", lambda: state["seen"].get("color_idle", 0) > 0),
                     ("/vision/cube", lambda: state["seen"].get("vision", 0) > 0)):
        if not wait(ok, a.wait_stack):
            log(f"stack not ready: {what} missing after {a.wait_stack} s")
            return 2
    log("stack ready")

    man_path = os.path.join(a.out, "manifest.json")
    manifest = json.load(open(man_path)) if os.path.exists(man_path) else {"tries": []}
    rc = 0
    for ci, spec in enumerate(a.cell):
        name, x, y, yaw = parse_cell(spec, ci)
        for k in range(1, a.tries + 1):
            tag = f"{name}_try{k}"
            log(f"{tag}: reset cube at doc ({x:+.3f}, {y:+.3f}) yaw {yaw:+.0f} deg")
            rec = {"joints": [], "joint_names": [], "cube": [], "pads": [], "color": [], "vision": [], "marker": [],
                   "feedback": [], "events": [], "cell": {"name": name, "x": x, "y": y, "yaw_deg": yaw},
                   "try": k, "source": a.source, "result": None, "init": None}
            ev = rec["events"]
            ev.append((now(), "reset_call"))
            r = call(reset_cli, SimReset.Request(random_cube=False, x=x, y=y, yaw_deg=yaw, seed=-1), 60.0)
            ev.append((now(), "reset_done"))
            if not r.success:
                log(f"{tag}: /sim/reset failed: {r.message}")
                return 2
            with lock:
                state["rec"] = rec            # record from here: the arm hangs limp, the cube is on the table
            time.sleep(a.settle_s)            # AK45 boot silence + feedback back (as _coord/dbg/demo_grasp.sh)
            ev.append((now(), "init_call"))
            ir = call(init_cli, Init.Request(skip_table_check=a.skip_table_check), 60.0)
            ev.append((now(), "init_done"))
            rec["init"] = {"success": bool(ir.success), "message": ir.message,
                           "table_d_m": float(ir.table_d_m), "preset_deg": list(ir.ak45_preset_deg)}
            log(f"{tag}: /init success={ir.success} {ir.message!r}")
            result = None
            if ir.success:
                time.sleep(0.5)               # device-node states reach robot_service (as the vcan tests)
                goal = Grasp.Goal(cube_source=a.source)

                def on_fb(f, ev=ev):
                    fb = f.feedback
                    rec["feedback"].append((now(), fb.stage, float(fb.t), int(fb.missing_steps)))

                ev.append((now(), "goal_sent"))
                gf = action.send_goal_async(goal, feedback_callback=on_fb)
                if not wait(gf.done, 10.0):
                    result = {"success": False, "stage": "no_goal_reply", "message": "no goal response in 10 s"}
                else:
                    gh = gf.result()
                    ev.append((now(), "goal_accepted" if gh.accepted else "goal_rejected"))
                    if not gh.accepted:
                        result = {"success": False, "stage": "rejected", "message": "goal rejected"}
                    else:
                        rf = gh.get_result_async()
                        if not wait(rf.done, a.grasp_timeout):
                            gh.cancel_goal_async()
                            wait(rf.done, 10.0)
                        if rf.done():
                            res = rf.result().result
                            result = {"success": bool(res.success), "stage": res.stage, "message": res.message,
                                      "handover_state_json": res.handover_state_json}
                        else:
                            result = {"success": False, "stage": "timeout",
                                      "message": f"no result in {a.grasp_timeout} s"}
            else:
                result = {"success": False, "stage": "init_failed", "message": f"/init: {ir.message}"}
            ev.append((now(), "result"))
            rec["result"] = result
            time.sleep(TAIL_S + 0.5)          # the hold after the result (L pose with the cube, or the failure)
            with lock:
                state["rec"] = None
            ok = bool(result["success"]) and result["stage"] == "done"
            fn = f"{tag}.pkl"
            with open(os.path.join(a.out, fn), "wb") as fh:
                pickle.dump(rec, fh, protocol=pickle.HIGHEST_PROTOCOL)
            fb = rec["feedback"]
            wall = (fb[-1][0] - fb[0][0]) if len(fb) > 1 else float("nan")
            ratio = (fb[-1][2] - fb[0][2]) / wall if len(fb) > 1 and wall > 0 else float("nan")
            entry = {"file": fn, "cell": rec["cell"], "try": k, "source": a.source, "success": ok,
                     "stage": result["stage"], "message": result["message"], "init": rec["init"],
                     "chain_t_s": fb[-1][2] if fb else None, "chain_wall_s": wall, "chain_per_wall": ratio,
                     "frames": len(rec["color"]), "recorded_at": time.strftime("%Y-%m-%d %H:%M:%S")}
            manifest["tries"] = [t for t in manifest["tries"] if t["file"] != fn] + [entry]
            with open(man_path, "w") as fh:
                json.dump(manifest, fh, indent=1)
            log(f"{tag}: {'SUCCESS' if ok else 'FAILED'} stage={result['stage']} {result['message']!r} "
                f"(chain {entry['chain_t_s']} s in {wall:.1f} s wall, ratio {ratio:.2f}, {len(rec['color'])} frames)")
            if ok and not a.all_tries:
                break
            time.sleep(1.0)
    ex.shutdown()
    node.destroy_node()
    rclpy.try_shutdown()
    return rc


def parse_cell(spec, i):
    """'x,y,yaw' or 'name=x,y,yaw' (document frame, m / deg)."""
    name = None
    if "=" in spec:
        name, spec = spec.split("=", 1)
    x, y, yaw = (float(v) for v in spec.split(","))
    if name is None:
        name = f"cell{i + 1}_x{x:+.3f}_y{y:+.3f}_yaw{yaw:+.0f}"
    return name, x, y, yaw


# ====================================================================== geometry helpers
def quat_to_mat(q):
    w, x, y, z = q
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                     [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                     [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])


def rpy_to_quat(r, p, y):
    cr, sr, cp, sp, cy, sy = (math.cos(r / 2), math.sin(r / 2), math.cos(p / 2), math.sin(p / 2),
                              math.cos(y / 2), math.sin(y / 2))
    return [cr * cp * cy + sr * sp * sy, sr * cp * cy - cr * sp * sy, cr * sp * cy + sr * cp * sy,
            cr * cp * sy - sr * sp * cy]


def box_corners(center, R, half):
    s = np.array([[sx, sy, sz] for sx in (-1, 1) for sy in (-1, 1) for sz in (-1, 1)], float) * half
    return np.asarray(center, float) + s @ np.asarray(R, float).T


BOX_EDGES = [(0, 1), (2, 3), (4, 5), (6, 7), (0, 2), (1, 3), (4, 6), (5, 7), (0, 4), (1, 5), (2, 6), (3, 7)]


# ====================================================================== render: models
def read_dae(path):
    """COLLADA from the Fusion URDF exporter: one mesh, <triangles> per material. -> [(verts, faces, rgba)]."""
    ns = {"c": "http://www.collada.org/2005/11/COLLADASchema"}
    root = ET.parse(path).getroot()
    eff = {}
    for e in root.iterfind(".//c:library_effects/c:effect", ns):
        col = e.find(".//c:diffuse/c:color", ns)
        eff[e.get("id")] = [float(v) for v in col.text.split()] if col is not None else [0.7, 0.7, 0.7, 1.0]
    mats = {m.get("id"): eff.get(m.find("c:instance_effect", ns).get("url")[1:], [0.7, 0.7, 0.7, 1.0])
            for m in root.iterfind(".//c:library_materials/c:material", ns)}
    binds = {im.get("symbol"): im.get("target")[1:] for im in root.iterfind(".//c:instance_material", ns)}
    node = root.find(".//c:library_visual_scenes//c:node", ns)
    M = np.eye(4)
    if node is not None and node.find("c:matrix", ns) is not None:
        M = np.array(node.find("c:matrix", ns).text.split(), float).reshape(4, 4)
    out = []
    for mesh in root.iterfind(".//c:library_geometries/c:geometry/c:mesh", ns):
        src = {}
        for s in mesh.iterfind("c:source", ns):
            acc = s.find(".//c:accessor", ns)
            src[s.get("id")] = np.array(s.find("c:float_array", ns).text.split(), float).reshape(-1, int(acc.get("stride")))
        vin = mesh.find("c:vertices", ns)
        pos = src[vin.find("c:input[@semantic='POSITION']", ns).get("source")[1:]]
        pos = pos @ M[:3, :3].T + M[:3, 3]
        for tri in mesh.iterfind("c:triangles", ns):
            inputs = tri.findall("c:input", ns)
            stride = max(int(i.get("offset")) for i in inputs) + 1
            voff = int(next(i for i in inputs if i.get("semantic") == "VERTEX").get("offset"))
            idx = np.array(tri.find("c:p", ns).text.split(), np.int64).reshape(-1, stride)[:, voff].reshape(-1, 3)
            rgba = list(mats.get(binds.get(tri.get("material"), tri.get("material")), [0.7, 0.7, 0.7, 1.0]))
            used, inv = np.unique(idx, return_inverse=True)
            out.append((pos[used], inv.reshape(-1, 3), rgba))
    return out


def write_stl(path, verts, faces):
    tri = verts[faces].astype(np.float32)
    n = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
    n /= np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-12)
    rec = np.zeros(len(faces), dtype=[("n", "<f4", 3), ("v", "<f4", (3, 3)), ("a", "<u2")])
    rec["n"], rec["v"] = n, tri
    with open(path, "wb") as f:
        f.write(b"jax record_grasp visual mesh".ljust(80, b" "))
        f.write(struct.pack("<I", len(faces)))
        f.write(rec.tobytes())


def build_visual_model(robot_dir, holder_T):
    """robot_v3 with its visual (.dae) meshes, no collision, + table, floor and the ArUco cube, as the simulator
    (jax_sim.world) places them. Render only: no physics is run on it."""
    import mujoco
    from jax_sim import world as W
    urdf = os.path.join(robot_dir, "urdf", "JAXV3_Assembly.urdf")
    meshdir = os.path.join(robot_dir, "meshes", "JAXV3_Assembly")
    text = open(urdf).read()
    links = ET.fromstring(text).findall("link")
    text = re.sub(r"<visual>.*?</visual>", "", text, flags=re.S)
    text = re.sub(r"<collision>.*?</collision>", "", text, flags=re.S)
    text = re.sub(r"(<robot\b[^>]*>)", r'\1<mujoco><compiler fusestatic="false" discardvisual="false" '
                  r'balanceinertia="true"/></mujoco>',
                  text, count=1)
    spec = mujoco.MjSpec.from_string(text)
    base = spec.body("base_link")
    base.pos, base.quat = W.BASE_POS, W.BASE_QUAT
    tmp = tempfile.mkdtemp(prefix="jax_rec_")
    for link in links:
        body = spec.body(link.get("name"))
        for k, vis in enumerate(link.findall("visual")):
            mesh = vis.find("geometry/mesh")
            if mesh is None:
                continue
            org = vis.find("origin")
            xyz = [float(v) for v in (org.get("xyz", "0 0 0") if org is not None else "0 0 0").split()]
            rpy = [float(v) for v in (org.get("rpy", "0 0 0") if org is not None else "0 0 0").split()]
            scale = [float(v) for v in mesh.get("scale", "1 1 1").split()]
            for g, (v, f, rgba) in enumerate(read_dae(os.path.join(meshdir, os.path.basename(mesh.get("filename"))))):
                if len(f) == 0:
                    continue
                name = f"{link.get('name')}_v{k}_{g}"
                stl = os.path.join(tmp, name + ".stl")
                write_stl(stl, v, f)
                m = spec.add_mesh(name=name, file=stl)
                m.scale = scale
                m.inertia = mujoco.mjtMeshInertia.mjMESH_INERTIA_SHELL
                rgba = list(rgba[:3]) + [1.0]
                if max(rgba[:3]) < 0.15:                     # black paint: lift it a little so shapes read
                    rgba = [0.21, 0.21, 0.23, 1.0]
                body.add_geom(name=name, type=mujoco.mjtGeom.mjGEOM_MESH, meshname=name, pos=xyz,
                              quat=rpy_to_quat(*rpy), rgba=rgba, contype=0, conaffinity=0, mass=0.0, density=0.0)
    wb = spec.worldbody
    spec.add_texture(name="sky", type=mujoco.mjtTexture.mjTEXTURE_SKYBOX, builtin=mujoco.mjtBuiltin.mjBUILTIN_GRADIENT,
                     rgb1=[0.50, 0.58, 0.68], rgb2=[0.08, 0.09, 0.11], width=512, height=3072)
    spec.add_texture(name="grid", type=mujoco.mjtTexture.mjTEXTURE_2D, builtin=mujoco.mjtBuiltin.mjBUILTIN_CHECKER,
                     rgb1=[0.36, 0.37, 0.40], rgb2=[0.30, 0.31, 0.34], width=512, height=512)
    fm = spec.add_material(name="floor_mat", texrepeat=[12, 12], reflectance=0.05)
    fm.textures[mujoco.mjtTextureRole.mjTEXROLE_RGB] = "grid"
    wb.add_geom(name="floor", type=mujoco.mjtGeom.mjGEOM_PLANE, size=[3, 3, 0.1], contype=0, conaffinity=0,
                material="floor_mat")
    wb.add_geom(name="table", type=mujoco.mjtGeom.mjGEOM_BOX, size=list(W.TABLE_HALF), pos=list(W.TABLE_CENTER),
                rgba=[0.30, 0.24, 0.19, 1.0], contype=0, conaffinity=0)
    cube = wb.add_body(name="cube", pos=[-0.285, 0.26, W.CUBE_Z])
    cube.add_freejoint(name="cube_free")
    p = W.WorldParams()
    cube.add_geom(name="cube_box", type=mujoco.mjtGeom.mjGEOM_BOX, size=[W.CUBE_HALF] * 3, mass=W.CUBE_MASS,
                  rgba=[0.85, 0.85, 0.85, 1.0], contype=0, conaffinity=0)
    png = os.path.join(tmp, "aruco.png")
    W._aruco_png(p, png)
    spec.add_texture(name="aruco_tex", type=mujoco.mjtTexture.mjTEXTURE_2D, file=png)
    mat = spec.add_material(name="aruco_mat")
    mat.textures[mujoco.mjtTextureRole.mjTEXROLE_RGB] = "aruco_tex"
    cube.add_geom(name="cube_marker", type=mujoco.mjtGeom.mjGEOM_BOX, size=[W.CUBE_HALF, W.CUBE_HALF, 0.0002],
                  pos=[0, 0, W.CUBE_HALF + 0.0002], material="aruco_mat", contype=0, conaffinity=0, mass=0.0,
                  density=0.0)
    wb.add_light(pos=[0.0, 0.0, 3.0], dir=[0.0, 0.0, -1.0], diffuse=[0.7, 0.7, 0.7])
    wb.add_light(pos=[-1.5, 1.5, 2.5], dir=[0.5, -0.5, -0.7], diffuse=[0.35, 0.35, 0.35], castshadow=False)
    model = spec.compile()
    b = model.body("Holder").id
    q = np.zeros(4)
    mujoco.mju_mat2Quat(q, np.ascontiguousarray(holder_T[:3, :3], float).flatten())
    model.body_pos[b], model.body_quat[b] = holder_T[:3, 3], q
    return model


class ThirdPerson:
    """The recorded state drawn from a free camera, + the RealSense (box and view frustum) at its mounted pose."""

    def __init__(self, look, view):
        import mujoco
        from ament_index_python.packages import get_package_share_directory
        from jax_sim.camera import OPTICAL_FRAME, model_frames, world_pose
        self.mj = mujoco
        share = get_package_share_directory("jax_description")
        frames = model_frames(os.path.join(share, "urdf", "jax.urdf.xacro"), {})
        self.T_base_opt = frames[OPTICAL_FRAME]                     # what robot_state_publisher gives vision_node
        self.cam_pos, self.cam_R = world_pose(self.T_base_opt)      # world <- optical (x right, y down, z fwd)
        if look == "sim":
            from jax_common.joints import JointTable, default_table_path
            from jax_sim.world import World, WorldParams
            w = World.build(os.path.join(share, "robot_v3"), JointTable.load(default_table_path()), WorldParams(),
                            holder_pose=frames["Holder"])
            self.model = w.model
        else:
            self.model = build_visual_model(os.path.join(share, "robot_v3"), frames["Holder"])
        m = self.model
        m.vis.global_.offwidth = max(m.vis.global_.offwidth, LEFT_W)
        m.vis.global_.offheight = max(m.vis.global_.offheight, LEFT_H)
        m.vis.quality.shadowsize = 4096
        m.vis.headlight.ambient[:] = (0.35, 0.35, 0.35)
        m.vis.headlight.diffuse[:] = (0.45, 0.45, 0.45)
        self.data = mujoco.MjData(m)
        self.qadr = {m.joint(j).name: m.jnt_qposadr[j] for j in range(m.njnt) if m.joint(j).name != "cube_free"}
        self.cube_adr = m.jnt_qposadr[m.joint("cube_free").id]
        self.r = mujoco.Renderer(m, LEFT_H, LEFT_W)
        self.cam = mujoco.MjvCamera()
        self.cam.type = mujoco.mjtCamera.mjCAMERA_FREE
        self.cam.azimuth, self.cam.elevation, self.cam.distance = view["azimuth"], view["elevation"], view["distance"]
        self.cam.lookat[:] = view["lookat"]

    def set_state(self, q, cube_pos, cube_quat):
        d = self.data
        for n, v in q.items():
            if n in self.qadr:
                d.qpos[self.qadr[n]] = v
        d.qpos[self.cube_adr:self.cube_adr + 3] = cube_pos
        d.qpos[self.cube_adr + 3:self.cube_adr + 7] = cube_quat
        self.mj.mj_kinematics(self.model, d)

    def _add(self, scn, gtype, size, pos, mat, rgba):
        if scn.ngeom >= scn.maxgeom:
            return
        g = scn.geoms[scn.ngeom]
        self.mj.mjv_initGeom(g, gtype, np.asarray(size, float), np.asarray(pos, float),
                             np.asarray(mat, float).flatten(), np.asarray(rgba, np.float32))
        scn.ngeom += 1

    def _line(self, scn, a, b, rgba, width=2.0):
        if scn.ngeom >= scn.maxgeom:
            return
        g = scn.geoms[scn.ngeom]
        self.mj.mjv_initGeom(g, self.mj.mjtGeom.mjGEOM_LINE, np.zeros(3), np.zeros(3), np.eye(3).flatten(),
                             np.asarray(rgba, np.float32))
        self.mj.mjv_connector(g, self.mj.mjtGeom.mjGEOM_LINE, width, np.asarray(a, float), np.asarray(b, float))
        scn.ngeom += 1

    def render(self):
        self.r.update_scene(self.data, camera=self.cam)
        scn = self.r.scene
        R, p = self.cam_R, self.cam_pos
        # camera case (jax_sim.camera.CASE_*: size, centre from the colour lens in the optical frame); frustum of the
        # colour image out to 0.12 m
        from jax_sim.camera import CASE_CENTRE_FROM_LENS, CASE_SIZE_M, CX, CY, FX, FY
        body_c = p + R @ np.asarray(CASE_CENTRE_FROM_LENS)
        w_, h_, d_ = CASE_SIZE_M
        self._add(scn, self.mj.mjtGeom.mjGEOM_BOX, [w_ / 2, h_ / 2, d_ / 2], body_c, R, [0.12, 0.12, 0.14, 1])
        self._add(scn, self.mj.mjtGeom.mjGEOM_SPHERE, [0.006, 0, 0], p, R, [0.25, 0.5, 1.0, 1])
        d, tu, tv = 0.12, CX / FX, CY / FY
        corners = [p + d * (R[:, 2] + su * tu * R[:, 0] + sv * tv * R[:, 1]) for su, sv in ((-1, -1), (1, -1), (1, 1), (-1, 1))]
        for i in range(4):
            self._line(scn, p, corners[i], [0.3, 0.6, 1.0, 0.9])
            self._line(scn, corners[i], corners[(i + 1) % 4], [0.3, 0.6, 1.0, 0.9])
        return cv2.cvtColor(self.r.render(), cv2.COLOR_RGB2BGR)


# ====================================================================== render: one try
class Track:
    """Latest-before lookups and interpolation over a recorded stream sorted by time."""

    def __init__(self, items, key=lambda it: it[0]):
        self.items = sorted(items, key=key)
        self.t = np.array([key(i) for i in self.items], float)

    def latest(self, t, max_age=None):
        i = int(np.searchsorted(self.t, t, side="right")) - 1
        if i < 0 or (max_age is not None and t - self.t[i] > max_age):
            return None
        return self.items[i]


def text(img, s, org, scale=0.6, color=(235, 235, 235), thick=1, shadow=True):
    if shadow:
        cv2.putText(img, s, (org[0] + 1, org[1] + 1), cv2.FONT_HERSHEY_SIMPLEX, scale, (0, 0, 0), thick + 2, cv2.LINE_AA)
    cv2.putText(img, s, org, cv2.FONT_HERSHEY_SIMPLEX, scale, color, thick, cv2.LINE_AA)


def text_w(s, scale, thick=1):
    return cv2.getTextSize(s, cv2.FONT_HERSHEY_SIMPLEX, scale, thick)[0][0]


def chip(img, s, x, y, active, done, scale=0.55, bg=None):
    (w, h), _ = cv2.getTextSize(s, cv2.FONT_HERSHEY_SIMPLEX, scale, 1)
    custom = bg is not None
    if not custom:
        bg = (60, 160, 255) if active else ((90, 90, 90) if done else (45, 45, 45))
    fg = (255, 255, 255) if custom else ((20, 20, 20) if active else ((225, 225, 225) if done else (130, 130, 130)))
    cv2.rectangle(img, (x, y - h - 8), (x + w + 14, y + 6), bg, -1)
    cv2.putText(img, s, (x + 7, y), cv2.FONT_HERSHEY_SIMPLEX, scale, fg, 1, cv2.LINE_AA)
    return x + w + 20


def slopes(ts, ys):
    """Finite-difference tangents for hermite() (the truth topics come at ~10 Hz; the video is 30 fps)."""
    m = np.zeros_like(ys)
    if len(ts) > 2:
        m[1:-1] = (ys[2:] - ys[:-2]) / np.maximum(ts[2:] - ts[:-2], 1e-6)[:, None]
    if len(ts) > 1:
        m[0] = (ys[1] - ys[0]) / max(ts[1] - ts[0], 1e-6)
        m[-1] = (ys[-1] - ys[-2]) / max(ts[-1] - ts[-2], 1e-6)
    return m


def hermite(t, ts, ys, ms):
    """Cubic Hermite interpolation of the rows of ys (times ts, tangents ms) at t, clamped at the ends."""
    if t <= ts[0]:
        return ys[0]
    if t >= ts[-1]:
        return ys[-1]
    i = int(np.searchsorted(ts, t))
    h = ts[i] - ts[i - 1]
    s = (t - ts[i - 1]) / h
    h00, h10, h01, h11 = 2 * s**3 - 3 * s**2 + 1, s**3 - 2 * s**2 + s, -2 * s**3 + 3 * s**2, s**3 - s**2
    return h00 * ys[i - 1] + h10 * h * ms[i - 1] + h01 * ys[i] + h11 * h * ms[i]


class TryRenderer:
    def __init__(self, rec, tp, entry):
        from jax_sim.camera import CX, CY, FX, FY
        self.rec, self.tp, self.entry = rec, tp, entry
        self.K = (FX, FY, CX, CY)
        ev = {}
        for t, n in rec["events"]:
            ev.setdefault(n, t)
        self.ev = ev
        self.names = rec["joint_names"]
        jt = sorted(rec["joints"], key=lambda it: it[0])
        self.jt = np.array([j[0] for j in jt])
        self.jq = np.array([j[1] for j in jt])
        cb = sorted(rec["cube"], key=lambda it: it[0])
        self.ct = np.array([c[0] for c in cb])
        self.cp = np.array([c[1] for c in cb])
        self.cq = np.array([c[2] for c in cb])
        self.jm, self.cm = slopes(self.jt, self.jq), slopes(self.ct, self.cp)
        self.color = Track(rec["color"])
        self.vision = Track(rec["vision"])
        self.marker = Track(rec["marker"])
        self.fb = Track(rec["feedback"])
        self.pads = Track(rec["pads"])
        self._jpg_cache = (None, None)
        self.T_opt_base = np.linalg.inv(tp.T_base_opt)
        t_init = ev.get("init_call", ev.get("reset_done"))
        t_res = ev.get("result", self.jt[-1])
        self.t0 = max(t_init - LEAD_S, self.jt[0])
        self.t1 = min(t_res + TAIL_S, self.jt[-1])
        self.t_goal = ev.get("goal_accepted", ev.get("goal_sent"))
        self.t_result = ev.get("result")
        self.max_h = 0.0

    def times(self):
        return np.arange(self.t0, self.t1, 1.0 / FPS)

    def state_at(self, t):
        qv = hermite(t, self.jt, self.jq, self.jm)
        q = {n: float(qv[i]) for i, n in enumerate(self.names)}
        pos = hermite(t, self.ct, self.cp, self.cm)
        i = int(np.clip(np.searchsorted(self.ct, t), 1, len(self.ct) - 1))
        a, b = self.cq[i - 1], self.cq[i]
        if np.dot(a, b) < 0:
            b = -b
        f = float(np.clip((t - self.ct[i - 1]) / max(self.ct[i] - self.ct[i - 1], 1e-9), 0, 1))
        quat = (1 - f) * a + f * b
        return q, pos, quat / np.linalg.norm(quat)

    def stage_at(self, t):
        ev = self.ev
        if self.t_result is not None and t >= self.t_result:
            return self.rec["result"]["stage"]
        fb = self.fb.latest(t)
        if fb is not None and self.t_goal is not None and t >= self.t_goal:
            return fb[1]
        if t >= ev.get("init_done", 1e18):
            return "ready"
        if t >= ev.get("init_call", 1e18):
            return "init"
        return "reset"

    def _project(self, p_base):
        fx, fy, cx, cy = self.K
        p = self.T_opt_base[:3, :3] @ np.asarray(p_base, float).T + self.T_opt_base[:3, 3:4]
        z = np.maximum(p[2], 1e-6)
        return np.stack([fx * p[0] / z + cx, fy * p[1] / z + cy], axis=1)

    def _draw_box(self, img, center_base, quat_base, color, thick):
        R = quat_to_mat(quat_base)
        uv = self._project(box_corners(center_base, R, CUBE_HALF))
        for i, j in BOX_EDGES:
            cv2.line(img, tuple(int(round(v)) for v in uv[i]), tuple(int(round(v)) for v in uv[j]), color, thick,
                     cv2.LINE_AA)
        return uv

    def camera_panel(self, t):
        c = self.color.latest(t + 0.5 / FPS)
        if c is None:
            img = np.zeros((480, 848, 3), np.uint8)
            text(img, "no colour frame yet", (300, 240), 0.8)
            return cv2.resize(img, (LEFT_W, LEFT_H), interpolation=cv2.INTER_LINEAR)
        if self._jpg_cache[0] != c[0]:
            self._jpg_cache = (c[0], cv2.imdecode(np.frombuffer(c[1], np.uint8), cv2.IMREAD_COLOR))
        img = self._jpg_cache[1].copy()
        # ArUco marker found in this very frame (DICT_4X4_50 id 0, as vision_node)
        d = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50)
        corners, ids, _ = cv2.aruco.detectMarkers(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY), d)
        seen = False
        if ids is not None:
            for cs, i in zip(corners, ids.flatten()):
                if i == 0:
                    seen = True
                    cv2.polylines(img, [cs.astype(np.int32)], True, (255, 255, 0), 2, cv2.LINE_AA)
        v = self.vision.latest(c[0] + 1e-3, max_age=0.25)
        if v is not None and v[1]:
            pos, yaw = v[2], v[3]
            self._draw_box(img, pos, (math.cos(math.radians(yaw) / 2), 0, 0, math.sin(math.radians(yaw) / 2)),
                           (60, 230, 60), 2)
        mk = self.marker.latest(t, max_age=0.3)
        if mk is not None and self.t_goal is not None and t >= self.t_goal:
            self._draw_box(img, mk[1], mk[2], (40, 150, 255), 1)
        out = cv2.resize(img, (LEFT_W, LEFT_H), interpolation=cv2.INTER_LINEAR)
        from jax_sim.camera import CAMERA_MODEL
        text(out, f"{CAMERA_MODEL} colour  /camera/camera/color/image_raw", (12, 26), 0.6)
        y = 52
        text(out, "ArUco marker (this frame)" + ("" if seen else ": not visible"), (12, y), 0.5,
             (255, 255, 0) if seen else (150, 150, 150))
        y += 22
        if v is not None and v[1]:
            vp = doc_of_base(v[2])
            text(out, f"vision_node /vision/cube: doc ({vp[0]:+.3f}, {vp[1]:+.3f}) m  yaw {v[3]:+.1f} deg",
                 (12, y), 0.5, (60, 230, 60))
        else:
            text(out, "vision_node /vision/cube: valid=false (no cube in this frame)", (12, y), 0.5, (80, 80, 255))
        y += 22
        if mk is not None and self.t_goal is not None and t >= self.t_goal:
            text(out, "cube the chain uses (/robot/cube_marker)", (12, y), 0.5, (40, 150, 255))
        return out

    def bar(self, t):
        bar = np.full((BAR_H, FRAME_W, 3), 24, np.uint8)
        cell = self.rec["cell"]
        res = self.rec["result"] or {}
        ent = self.entry
        title = (f"JAX v2 sim  |  /robot/grasp cube_source={self.rec['source']}  |  cube cell doc ({cell['x']:+.3f}, "
                 f"{cell['y']:+.3f}) m, yaw {cell['yaw_deg']:+.0f} deg  |  try {self.rec['try']}")
        text(bar, title, (16, 28), 0.62, (235, 235, 235), shadow=False)
        wall = t - (self.t_goal if self.t_goal is not None else self.ev.get("init_call", self.t0))
        text(bar, f"wall {wall:+6.1f} s", (FRAME_W - 175, 28), 0.62, (170, 170, 170), shadow=False)
        stage = self.stage_at(t)
        x = 16
        order = list(STAGES)
        cur = stage if stage in order else None
        idx = order.index(cur) if cur else (order.index("init") + 0.5 if stage == "ready" else len(order))
        for i, s in enumerate(order):
            x = chip(bar, s, x, 66, active=(s == cur), done=(i < idx))
        if stage not in order:                                  # failed / aborted / ... : a red chip
            x = chip(bar, stage, x + 10, 66, active=False, done=False, bg=(60, 60, 220))
        fb = self.fb.latest(t) if self.t_goal is not None and t >= self.t_goal else None
        chain_t = f"{fb[2]:5.2f} s" if fb is not None else "  -  "
        q, pos, _ = self.state_at(t)
        h = (pos[2] - CUBE_HALF - TABLE_TOP_Z) * 100.0
        self.max_h = max(self.max_h, h)
        x += 14
        s = f"chain t {chain_t}"
        text(bar, s, (x, 66), 0.62, (235, 235, 235), shadow=False)
        x += max(text_w(s, 0.62), text_w("chain t 00.00 s", 0.62)) + 36
        s = f"cube height above table (true): {h:5.1f} cm"
        text(bar, s, (x, 66), 0.62, (90, 230, 90) if h > 4.0 else (235, 235, 235), shadow=False)
        x += text_w(s, 0.62) + 36
        pd = self.pads.latest(t, max_age=0.5)
        if pd is not None:
            text(bar, "pad forces (N) " + " ".join(f"{f:.1f}" for f in pd[1]), (x, 66), 0.5, (170, 170, 170),
                 shadow=False)
        if self.t_result is not None and t >= self.t_result:
            ok = ent["success"]
            s = ("RESULT: SUCCESS" if ok else "RESULT: FAILED") + f"  stage={res.get('stage')}  {res.get('message', '')}"
            text(bar, s[:150], (16, 106), 0.66, (90, 230, 90) if ok else (80, 80, 255), 2, shadow=False)
        else:
            init = self.rec.get("init") or {}
            if t >= self.ev.get("init_done", 1e18):
                s = f"/init: success={init.get('success')}  {init.get('message', '')}"
            elif t >= self.ev.get("init_call", 1e18):
                s = "/init running (checks, presets, arm, servo start pose, table height from depth)"
            else:
                s = "/sim/reset: robot power-cycled (arm limp), cube placed"
            text(bar, s[:150], (16, 106), 0.58, (190, 190, 190), shadow=False)
        return bar

    def frame(self, t):
        q, pos, quat = self.state_at(t)
        self.tp.set_state(q, pos, quat)
        left = self.tp.render()
        text(left, "MuJoCo third-person view (re-rendered from /sim/truth)", (12, 26), 0.6)
        out = np.empty((FRAME_H, FRAME_W, 3), np.uint8)
        out[:LEFT_H, :LEFT_W] = left
        out[:LEFT_H, LEFT_W:] = self.camera_panel(t)
        out[LEFT_H:] = self.bar(t)
        cv2.line(out, (LEFT_W, 0), (LEFT_W, LEFT_H), (24, 24, 24), 2)
        return out


def doc_of_base(p):
    """base_link -> document (world) frame: Rz(-pi/2) p + (0, 0.01, -0.005) (robot_service.doc_to_base inverse)."""
    x, y, z = p
    return np.array([y, -x, z]) + np.array([0.0, 0.01, -0.005])


# ====================================================================== GIF (no Pillow in the image)
def _lzw(indices, min_size=8):
    clear, eoi = 1 << min_size, (1 << min_size) + 1
    out = bytearray()
    acc = nbits = 0
    size = min_size + 1
    table = {}
    nxt = eoi + 1

    def emit(code):
        nonlocal acc, nbits
        acc |= code << nbits
        nbits += size
        while nbits >= 8:
            out.append(acc & 0xFF)
            acc >>= 8
            nbits -= 8

    emit(clear)
    data = indices.tobytes()
    prefix = data[0]
    for b in data[1:]:
        key = (prefix << 8) | b
        c = table.get(key)
        if c is not None:
            prefix = c
            continue
        emit(prefix)
        if nxt < 4096:
            table[key] = nxt
            nxt += 1
            if nxt > (1 << size) and size < 12:
                size += 1
        else:
            emit(clear)
            table.clear()
            nxt = eoi + 1
            size = min_size + 1
        prefix = b
    emit(prefix)
    emit(eoi)
    if nbits:
        out.append(acc & 0xFF)
    blocks = bytearray()
    for i in range(0, len(out), 255):
        chunk = out[i:i + 255]
        blocks.append(len(chunk))
        blocks += chunk
    blocks.append(0)
    return bytes(blocks)


class GifWriter:
    """Animated GIF: one 255-colour palette for the clip (k-means), frame = changed rectangle, unchanged pixels
    transparent (index 255)."""

    def __init__(self, path, width, fps):
        self.path, self.width, self.fps = path, width, fps
        self.frames = []

    def add(self, bgr):
        h = int(round(bgr.shape[0] * self.width / bgr.shape[1])) // 2 * 2
        self.frames.append(cv2.resize(bgr, (self.width, h), interpolation=cv2.INTER_AREA))

    def close(self):
        if not self.frames:
            return
        H, W = self.frames[0].shape[:2]
        pick = self.frames[::max(1, len(self.frames) // 24)]
        rng = np.random.default_rng(0)
        sample = np.concatenate([f.reshape(-1, 3)[rng.choice(H * W, 4000, replace=False)] for f in pick]).astype(np.float32)
        crit = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 20, 0.5)
        _, _, centers = cv2.kmeans(sample, 255, None, crit, 2, cv2.KMEANS_PP_CENTERS)
        pal = np.clip(np.round(centers), 0, 255).astype(np.uint8)            # BGR
        grid = (np.arange(32) * 8 + 4).astype(np.float32)
        g = np.stack(np.meshgrid(grid, grid, grid, indexing="ij"), -1).reshape(-1, 3)
        lut = np.empty(len(g), np.uint8)
        for i in range(0, len(g), 4096):
            d = ((g[i:i + 4096, None, :] - pal[None, :, :].astype(np.float32)) ** 2).sum(-1)
            lut[i:i + 4096] = d.argmin(1)
        delay = int(round(100 / self.fps))
        with open(self.path, "wb") as f:
            f.write(b"GIF89a" + struct.pack("<HHBBB", W, H, 0xF7, 0, 0))
            rgb = np.zeros((256, 3), np.uint8)
            rgb[:255] = pal[:, ::-1]
            f.write(rgb.tobytes())
            f.write(b"\x21\xFF\x0BNETSCAPE2.0\x03\x01\x00\x00\x00")          # loop forever
            prev = None
            for fr in self.frames:
                q = fr >> 3
                idx = lut[(q[..., 0].astype(np.int32) << 10) | (q[..., 1].astype(np.int32) << 5) | q[..., 2]]
                if prev is None:
                    x0, y0, x1, y1 = 0, 0, W, H
                    sub = idx
                else:
                    ch = idx != prev
                    if not ch.any():
                        ch[0, 0] = True
                    ys, xs = np.nonzero(ch)
                    x0, y0, x1, y1 = xs.min(), ys.min(), xs.max() + 1, ys.max() + 1
                    sub = np.where(ch[y0:y1, x0:x1], idx[y0:y1, x0:x1], 255).astype(np.uint8)
                prev = idx
                f.write(b"\x21\xF9\x04" + struct.pack("<BHBB", 0x05, delay, 255, 0))   # disposal 1, transparent 255
                f.write(b"\x2C" + struct.pack("<HHHHB", x0, y0, x1 - x0, y1 - y0, 0))
                f.write(b"\x08" + _lzw(np.ascontiguousarray(sub)))
            f.write(b"\x3B")


# ====================================================================== render: all tries
def open_writer(path, fourcc, size):
    w = cv2.VideoWriter(path, cv2.VideoWriter_fourcc(*fourcc), FPS, size)
    return w if w.isOpened() else None


def title_card(lines, colors, seconds=1.5):
    img = np.full((FRAME_H, FRAME_W, 3), 18, np.uint8)
    y = FRAME_H // 2 - 30 * (len(lines) - 1)
    for s, c in zip(lines, colors):
        (w, _), _ = cv2.getTextSize(s, cv2.FONT_HERSHEY_SIMPLEX, 1.1, 2)
        cv2.putText(img, s, ((FRAME_W - w) // 2, y), cv2.FONT_HERSHEY_SIMPLEX, 1.1, c, 2, cv2.LINE_AA)
        y += 60
    return [img] * int(seconds * FPS)


def clip_name(e):
    return os.path.splitext(e["file"])[0] + ("_success" if e["success"] else "_FAILED")


def cmd_render(a):
    os.makedirs(a.out, exist_ok=True)
    view = {"azimuth": a.azimuth, "elevation": a.elevation, "distance": a.distance,
            "lookat": [float(v) for v in a.lookat.split(",")]}
    tp = ThirdPerson(a.look, view)
    entries = []
    for d in a.rec:
        man = json.load(open(os.path.join(d, "manifest.json")))
        for e in man["tries"]:
            if a.only and not any(s in e["file"] for s in a.only):
                continue
            entries.append((d, e))
    mp4_ok = not a.no_mp4
    comb = {}
    if not a.no_combined:
        comb["webm"] = open_writer(os.path.join(a.out, "combined.webm"), "VP80", (FRAME_W, FRAME_H))
        if mp4_ok:
            comb["mp4"] = open_writer(os.path.join(a.out, "combined.mp4"), "avc1", (FRAME_W, FRAME_H))
    done = []
    for n, (d, e) in enumerate(entries):
        rec = pickle.load(open(os.path.join(d, e["file"]), "rb"))
        tr = TryRenderer(rec, tp, e)
        name = clip_name(e)
        t_start = time.monotonic()
        ws = {"webm": open_writer(os.path.join(a.out, name + ".webm"), "VP80", (FRAME_W, FRAME_H))}
        if mp4_ok:
            ws["mp4"] = open_writer(os.path.join(a.out, name + ".mp4"), "avc1", (FRAME_W, FRAME_H))
        gif = GifWriter(os.path.join(a.out, name + ".gif"), a.gif_width, a.gif_fps)
        step = max(1, int(round(FPS * a.gif_speed / a.gif_fps)))
        to_comb = [w for w in comb.values() if w is not None] if e["success"] else []
        if to_comb:
            cell = rec["cell"]
            for img in title_card([f"doc ({cell['x']:+.3f}, {cell['y']:+.3f}) m, yaw {cell['yaw_deg']:+.0f} deg - "
                                   f"try {rec['try']}", "/robot/grasp cube_source=vision: SUCCESS"],
                                  [(235, 235, 235), (90, 230, 90)]):
                for w in to_comb:
                    w.write(img)
        ts = tr.times()
        for i, t in enumerate(ts):
            fr = tr.frame(t)
            for w in ws.values():
                if w is not None:
                    w.write(fr)
            for w in to_comb:
                w.write(fr)
            if i % step == 0:
                gif.add(fr)
        for w in ws.values():
            if w is not None:
                w.release()
        gif.close()
        e2 = dict(e, clip=name, clip_s=len(ts) / FPS, max_height_cm=tr.max_h, rec_dir=d,
                  truth_hz=rate(rec["joints"]), color_hz=rate(rec["color"]))
        done.append(e2)
        print(f"[render] {name}: {len(ts)} frames ({len(ts) / FPS:.1f} s) in {time.monotonic() - t_start:.0f} s, "
              f"max cube height {tr.max_h:.1f} cm", flush=True)
    for w in comb.values():
        if w is not None:
            w.release()
    write_readme(a, done, view)
    return 0


def rate(items):
    ts = [it[0] for it in items]
    return (len(ts) - 1) / (ts[-1] - ts[0]) if len(ts) > 1 and ts[-1] > ts[0] else float("nan")


def write_readme(a, done, view):
    lines = ["# JAX v2 vision grasp demo videos (simulator)", "",
             f"Rendered {time.strftime('%Y-%m-%d %H:%M %Z')} by `scripts/record_grasp.py render` "
             f"(look `{a.look}`, view azimuth {view['azimuth']}, elevation {view['elevation']}, distance "
             f"{view['distance']}, lookat {view['lookat']}).", "",
             "Every clip is one real run through the full ROS stack in a headless test container (sim_node on vcan0, "
             "can_node, device nodes, init_service, robot_service, vision_node, robot_state_publisher): "
             "`/sim/reset` with the cube at the cell, `/init`, then the `/robot/grasp` action with "
             "`cube_source: vision`. Nothing is staged or edited; failed tries are kept as their own clips "
             "(`_FAILED` in the name).", "",
             "Frame: left = third-person MuJoCo view re-rendered offline from the recorded `/sim/truth/joint_states` "
             "and `/sim/truth/cube` (the URDF's visual meshes; the simulator itself draws the coarser collision "
             "meshes); right = the recorded RealSense colour frame with the ArUco detection (cyan), vision_node's "
             "`/vision/cube` (green box) and the cube the chain uses (`/robot/cube_marker`, orange, during the "
             "grasp); bottom = stage, chain time, true cube height above the table, pad forces, result.", "",
             "`combined.webm` (and `combined.mp4`) = the successful clips back to back, each after a title card. "
             "Clips: `.webm` (VP8) for Chrome, `.mp4` (H.264) where present, `.gif` = preview "
             f"({a.gif_width} px wide, {a.gif_speed:g}x speed).", "",
             "Rates: the simulator publishes `/sim/truth/*` and the camera from one executor; in the test "
             "container they came at the rates in the last column (nominal 30 Hz each). The left view interpolates "
             "the truth state (cubic Hermite) to 30 fps; the right view shows each colour frame until the next one. "
             "The camera frame is the simulator's own render, which draws the robot's collision meshes.", "",
             "| clip | cell doc (x, y) m | yaw | try | result | stage | message | chain t (s) / wall (s) | "
             "max cube height (cm) | truth / colour Hz |",
             "|---|---|---|---|---|---|---|---|---|---|"]
    for e in done:
        c = e["cell"]
        ratio = (f"{e['chain_t_s']:.1f} / {e['chain_wall_s']:.1f}" if e.get("chain_t_s") is not None
                 and e.get("chain_wall_s") == e.get("chain_wall_s") else "-")
        lines.append(f"| `{e['clip']}.webm` ([gif]({e['clip']}.gif)) | ({c['x']:+.3f}, {c['y']:+.3f}) | "
                     f"{c['yaw_deg']:+.0f} | {e['try']} | {'**success**' if e['success'] else '**FAILED**'} | "
                     f"{e['stage']} | {e['message']} | {ratio} | {e['max_height_cm']:.1f} | "
                     f"{e['truth_hz']:.0f} / {e['color_hz']:.0f} |")
    ok = sum(e["success"] for e in done)
    lines += ["", f"{ok} of {len(done)} tries succeeded.", "",
              "## Record another video", "",
              "From the repo root on the host (any cells: `--cell=[name=]x,y,yaw_deg` in the document frame; "
              "up to `--tries` per cell, stopping at the first success unless `--all-tries`):", "",
              "```",
              "OUT=/home/bit/orca/workspaces/jax/_coord/videos",
              "JAX_BUILD_VOLUME=jax_build_dds docker compose -f docker/compose.yaml run --rm -e ROS_DOMAIN_ID=88 \\",
              "  -v \"$OUT\":/videos test scripts/record_grasp_stack.sh /videos/recordings /videos \\",
              "  --cell=-0.295,0.27,0 --tries 3",
              "```", "",
              "Re-render only (other view): add `-e RENDER_ONLY=1 -e RENDER_ARGS=\"--azimuth 240 --distance 1.2\"`. "
              "Details: `scripts/record_grasp.py --help`, docs/ARCHITECTURE.md §7 (시연 영상 녹화).", ""]
    with open(os.path.join(a.out, "README.md"), "w") as f:
        f.write("\n".join(lines))


# ====================================================================== main
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("record", help="run and record tries (stack must be running)")
    r.add_argument("--out", required=True, help="recording directory (pickles + manifest.json)")
    r.add_argument("--cell", action="append", required=True,
                   help="[name=]x,y,yaw_deg in the document frame (repeat for more cells)")
    r.add_argument("--tries", type=int, default=3, help="max tries per cell (default 3)")
    r.add_argument("--all-tries", action="store_true", help="do every try, not only until the first success")
    r.add_argument("--source", default="vision", choices=("vision", "sim_truth", "manual"))
    r.add_argument("--settle-s", type=float, default=5.0, help="wait after /sim/reset before /init (s)")
    r.add_argument("--skip-table-check", action="store_true")
    r.add_argument("--grasp-timeout", type=float, default=240.0)
    r.add_argument("--wait-stack", type=float, default=90.0)
    r.add_argument("--jpeg-quality", type=int, default=92)
    v = sub.add_parser("render", help="render clips from recordings")
    v.add_argument("rec", nargs="+", help="recording directories")
    v.add_argument("--out", required=True, help="output directory for the clips")
    v.add_argument("--only", action="append", help="render only tries whose file name contains this")
    v.add_argument("--look", default="visual", choices=("visual", "sim"))
    v.add_argument("--azimuth", type=float, default=258.0)
    v.add_argument("--elevation", type=float, default=-16.0)
    v.add_argument("--distance", type=float, default=1.0)
    v.add_argument("--lookat", default="-0.16,0.25,0.99")
    v.add_argument("--gif-width", type=int, default=800)
    v.add_argument("--gif-fps", type=float, default=10.0)
    v.add_argument("--gif-speed", type=float, default=3.0)
    v.add_argument("--no-mp4", action="store_true")
    v.add_argument("--no-combined", action="store_true")
    a = ap.parse_args()
    return cmd_record(a) if a.cmd == "record" else cmd_render(a)


if __name__ == "__main__":
    sys.exit(main())
