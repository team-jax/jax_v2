#!/usr/bin/env python3
r"""Which cube positions the D455 can see, per camera mount (docs/TODO.md #3).

Mounts (jax.urdf.xacro args): the stand holder at a pitch (camera_mount holder, camera_pitch_deg; the holder only
tilts) or a custom pose (camera_mount custom, camera_parent / camera_xyz / camera_rpy: the later head mount).
The robot stands in its hanging start pose (as after /sim/reset settles: AK45s limp, servos at their power-on
targets, 3 s of physics). For every cell /sim/reset random_cube samples from (reach_mask_v65 cells with four valid
corners inside the training box, jax_sim.cube) and every cube yaw in YAWS the cube is placed at the cell centre,
the simulator renders colour + aligned depth (jax_sim.camera, D455 model) and the real detector runs on it
(vision_node's image conversion, then jax_vision.detect: marker, depth, gates). A cell is visible when the
detection is valid at every yaw.

Runs in the container with the workspace built and sourced (it imports jax_sim, jax_vision), on the GPU:
  docker run --rm --gpus all -e NVIDIA_DRIVER_CAPABILITIES=all -e ROS_DOMAIN_ID=86 \
      --user "$(id -u):$(id -g)" -e HOME=/tmp -v "$PWD":/ws -v jax_build_d455:/build -v <out dir>:/out -w /ws jax:jazzy \
      bash -c "source /build/install/setup.bash && python3 scripts/camera_coverage.py sweep --out /out"

  sweep  the model default + holder pitches (--pitches, default PITCHES): summary.md / summary.csv / cells.csv, a
         top view per setting, topview_grid.png, camera renders (RENDER_CUBES) of the model default, the holder at
         its default pitch and the best setting
  one    one mount: the model default (no options), --mount holder --pitch P, or --mount custom --parent LINK
         --xyz "x y z" --rpy "r p y" [--name head] (the sensor_d455 origin in LINK, as in the xacro); --renders
  rviz   publish one mount (same options) as a MarkerArray (/camera_coverage/cells, frame base_link: green = every
         yaw, yellow = some, red = none) from cells.csv (--csv; rows of that setting) or computed; --publish-model
         also runs robot_state_publisher with the same xacro args and the hanging pose on /joint_states (standalone
         viewing, not next to the stack). Needs --network host --ipc host to reach an RViz on the host.

Also per setting: clearance of the D455 body (its URDF collision box, 124 x 26 x 29 mm) to the holder (as drawn:
the whole Holder link turned with the pitch; and as built: only the arm + plate turn, the clamp stays), the stand
and the hanging arm (visual meshes, surface sampled, ~1 mm resolution); how far the drawn holder cuts into the stand;
whether any holder / stand surface is in front of the lens inside the image (the simulator does not draw them), and
how much of the image the simulator's holder collision box would cover if it were drawn.
A camera on a moving link (camera_parent past a revolute joint) is refused, as in sim_node: both place the camera
fixed in the world. vision_node itself takes the camera pose from TF.
"""
import argparse
import csv
import json
import math
import os
import subprocess
import sys
import tempfile
import time
from dataclasses import dataclass

os.environ["MUJOCO_GL"] = "egl"          # offscreen, like sim_node; before mujoco is imported

import cv2  # noqa: E402
import mujoco  # noqa: E402
import numpy as np  # noqa: E402
import trimesh  # noqa: E402
import xacro  # noqa: E402
from ament_index_python.packages import get_package_share_directory  # noqa: E402
from sensor_msgs.msg import Image  # noqa: E402
from urdf_parser_py.urdf import URDF  # noqa: E402

from jax_common.joints import JointTable, default_table_path  # noqa: E402
from jax_sim import head  # noqa: E402
from jax_sim.camera import (CAMERA_NAME, CX, CY, DEPTH_HFOV_DEG, DEPTH_MIN_M, DEPTH_VFOV_DEG, FX, FY,  # noqa: E402
                            HEIGHT, OPTICAL_FRAME, WIDTH, SimCamera, model_frames, world_pose)
from jax_sim.cube import DX_RANGE, DY_RANGE, REF_X, REF_Y  # noqa: E402
from jax_sim.stm_emu import StmEmulator  # noqa: E402
from jax_sim.world import (BASE_POS, BASE_QUAT, CUBE_HALF, CUBE_Z, HIDDEN_GROUP, TABLE_CENTER, TABLE_HALF,  # noqa: E402
                           World)
from jax_vision.detect import MarkerSpec, find_marker, fold_yaw_deg, invalid, locate_cube  # noqa: E402
from jax_vision.vision_node import depth_to_mm, image_to_gray  # noqa: E402

PITCHES = (45, 55, 60, 65, 70, 75)      # deg below horizontal, holder mount
DEFAULT_PITCH = 45.0                    # jax.urdf.xacro default (user, 2026-11-27: back from 65)
HEAD_LINKS = head.LINKS                 # robot_v4's neck and head (static; drawn by the simulator)
EXPORTED_PITCH = 45.0                   # the holder plate as robot_v3 exports it
OVERLAP_PITCHES = (35, 45, 55, 65, 75)  # drawn holder vs stand, geometry only
YAWS = (-45, -30, -15, 0, 15, 30, 45)   # deg, cube yaw in the document frame
SETTLE_S = 3.0                          # sim_node.SETTLE_S
ACCEPT_MM, ACCEPT_DEG = 3.0, 1.5        # vision_node acceptance in the simulator (docs/ARCHITECTURE.md §5.3)
# Camera renders: (doc x, doc y, yaw deg). The coordinator's demo cell, the cube reference, a far right one.
RENDER_CUBES = ((-0.405, 0.16, 15.0), (-0.285, 0.26, 0.0), (-0.425, 0.48, 30.0))

SPEC = MarkerSpec()
K = np.array([[FX, 0.0, CX], [0.0, FY, CY], [0.0, 0.0, 1.0]])


# ----------------------------------------------------------------------------------------------- frames
def _quat_mat(q):
    m = np.zeros(9)
    mujoco.mju_quat2Mat(m, np.asarray(q, float))
    return m.reshape(3, 3)


RB = _quat_mat(BASE_QUAT)               # world (document frame) <- base_link


def world_to_base(p):
    return (np.asarray(p, float) - np.asarray(BASE_POS)) @ RB         # rows: R^T (p - t)


def base_to_world(p):
    return np.asarray(p, float) @ RB.T + np.asarray(BASE_POS)


def _rpy(r, p, y):
    cr, sr, cp, sp, cy, sy = math.cos(r), math.sin(r), math.cos(p), math.sin(p), math.cos(y), math.sin(y)
    return np.array([[cy * cp, cy * sp * sr - sy * cr, cy * sp * cr + sy * sr],
                     [sy * cp, sy * sp * sr + cy * cr, sy * sp * cr - cy * sr],
                     [-sp, cp * sr, cp * cr]])


def _tf(origin):
    T = np.eye(4)
    if origin is not None:
        T[:3, :3] = _rpy(*(origin.rpy or (0, 0, 0)))
        T[:3, 3] = origin.xyz or (0, 0, 0)
    return T


def chain(robot, root, tip):
    T = np.eye(4)
    for name in robot.get_chain(root, tip, links=False):
        T = T @ _tf(robot.joint_map[name].origin)
    return T


def transform(T, pts):
    return pts @ T[:3, :3].T + T[:3, 3]


@dataclass(frozen=True)
class Mount:
    """A camera mount: the model's default (no xacro args), the stand holder at a pitch, or a custom sensor_d455 origin
    (xacro camera_mount custom)."""
    kind: str = "holder"                # default | holder | custom
    pitch: float = DEFAULT_PITCH
    parent: str = "base_link"
    xyz: str = "0 0 0"
    rpy: str = "0 0 0"
    name: str = "custom"

    def mappings(self):
        if self.kind == "default":
            return {}
        if self.kind == "holder":
            return {"camera_mount": "holder", "camera_pitch_deg": f"{self.pitch:g}"}
        return {"camera_mount": "custom", "camera_parent": self.parent, "camera_xyz": self.xyz,
                "camera_rpy": self.rpy}

    @property
    def tag(self):
        return {"default": "default", "holder": f"p{self.pitch:g}"}.get(self.kind, self.name)

    @property
    def label(self):
        if self.kind == "default":
            return "model default (jax.urdf.xacro)"
        if self.kind == "holder":
            return f"holder, pitch {self.pitch:g} deg"
        return f"{self.name}: in {self.parent} xyz ({self.xyz}) rpy ({self.rpy})"


# ----------------------------------------------------------------------------------------------- world
class Scene:
    """Simulator world in the hanging start pose + the reach cells + the meshes for the clearance check."""

    def __init__(self):
        self.share = get_package_share_directory("jax_description")
        self.xacro = os.path.join(self.share, "urdf", "jax.urdf.xacro")
        table = JointTable.load(default_table_path())
        frames = model_frames(self.xacro, {}, frames=HEAD_LINKS)
        self.world = World.build(os.path.join(self.share, "robot_v3"), table, head=head.parts(self.share, frames))
        # sim_node._power_on_pose after /sim/reset: AK45s limp, servos at their power-on targets, at rest
        t = {j.joint: None for j in table.joints if j.kind == "ak45"}
        t.update(StmEmulator(table).targets())
        self.world.set_targets(t)
        self.world.settle(SETTLE_S)
        self.q = self.world.q()
        mask = np.load(os.path.join(get_package_share_directory("jax_sim"), "deploy", "reach_mask_v65.npz"))
        self.cells = reach_cells(mask)
        self.cam = None
        self._meshes = None

    def camera(self, pos, R):
        if self.cam is not None:                # free the GL contexts of the previous setting
            for r in (self.cam._rgb, self.cam._depth):
                r.close()
        self.cam = SimCamera(self.world, pos, R)
        return self.cam

    def robot(self, mount):
        return URDF.from_xml_string(xacro.process_file(self.xacro, mappings=mount.mappings()).toxml())

    # ------------------------------------------------------------------ clearance meshes (hanging pose)
    def meshes(self):
        """Surface points of the visual meshes: "holder_local" in the Holder link frame, the stand ("base_link") and
        the arm links in base_link; "stand_tris" (base_link triangles); the holder pivot; the holder's tilting arm +
        plate (mask over holder_local) and its exported pose."""
        if self._meshes is not None:
            return self._meshes
        exported = Mount(pitch=EXPORTED_PITCH)
        robot = self.robot(exported)
        frames = model_frames(self.xacro, exported.mappings(), frames=("Holder", "camera_holder_tilt"))
        rng = np.random.default_rng(0)
        out = {}
        m, d = self.world.model, self.world.data
        for link in robot.links:
            for vis in link.visuals:
                fn = getattr(vis.geometry, "filename", None)
                if fn is None or not fn.startswith("package://jax_description/"):
                    continue                    # the camera itself (realsense2_description)
                mesh = trimesh.load(os.path.join(self.share, fn[len("package://jax_description/"):]), force="mesh")
                if vis.geometry.scale:
                    mesh.apply_scale(vis.geometry.scale)
                if link.name == "Holder":
                    T_link = np.eye(4)                                     # link frame; placed per setting
                elif link.name == "base_link":
                    T_link = np.eye(4)
                elif link.name in HEAD_LINKS:                              # fixed; no body of its own in the sim
                    T_link = chain(robot, "base_link", link.name)
                else:                                                      # hanging pose from the simulator
                    b = m.body(link.name).id
                    T_link = np.eye(4)
                    T_link[:3, :3] = RB.T @ d.xmat[b].reshape(3, 3)
                    T_link[:3, 3] = world_to_base(d.xpos[b])
                mesh.apply_transform(T_link @ _tf(vis.origin))
                n = int(min(400_000, max(2_000, mesh.area / 0.25e-6)))   # ~0.5 mm mean spacing
                pts, _ = trimesh.sample.sample_surface(mesh, n, seed=int(rng.integers(1 << 30)))
                if link.name in HEAD_LINKS:
                    out["head"] = np.vstack([out.get("head", np.empty((0, 3))), pts, mesh.vertices])
                    continue
                out["holder_local" if link.name == "Holder" else link.name] = np.vstack([pts, mesh.vertices])
                if link.name == "base_link":
                    out["stand_tris"] = mesh.triangles.copy()
        pivot = frames["camera_holder_tilt"][:3, 3]
        out["T_holder_exported"] = frames["Holder"]
        out["tilt_mask"] = split_holder(transform(frames["Holder"], out["holder_local"]), pivot)
        out["pivot"] = pivot
        self._meshes = out
        return out


def split_holder(pts, pivot):
    """Mask of the holder's tilting arm + camera plate (they turn with the pitch on the real bracket) for holder points
    at the exported pose (pitch 45), vs the rest (clamp plate on the stand, pivot disc; hub: round, turns or not).
    The arm lies at base x > 11.5 mm, the plate more than 45 mm out along the plate normal from the pivot axis, both
    in front of the clamp plate (y < -60 mm)."""
    n45 = np.array([0.0, -1.0, -1.0]) / math.sqrt(2)
    out = (pts - pivot) @ n45
    return (pts[:, 1] < -0.060) & ((pts[:, 0] > 0.0115) | (out > 0.045))


def inside_mesh(tris, pts, chunk=200_000):
    """Points inside a closed triangle mesh (ray parity along a skewed direction, Moller-Trumbore)."""
    d = np.array([0.1234, 0.4567, 1.0])
    d /= np.linalg.norm(d)
    inside = np.zeros(len(pts), bool)
    for s0 in range(0, len(pts), chunk):
        p = pts[s0:s0 + chunk]
        cnt = np.zeros(len(p), int)
        for v0, v1, v2 in tris:
            e1, e2 = v1 - v0, v2 - v0
            h = np.cross(d, e2)
            a = e1 @ h
            if abs(a) < 1e-12:
                continue
            sv = p - v0
            u = (sv @ h) / a
            qv = np.cross(sv, e1)
            v = (qv @ d) / a
            t = (qv @ e2) / a
            cnt += (u >= 0) & (v >= 0) & (u + v <= 1) & (t > 0)
        inside[s0:s0 + chunk] = cnt % 2 == 1
    return inside


def depth_inside(tris, pts, chunk=2_000):
    """Distance (m) from points inside a mesh to its surface (max over the points = penetration depth)."""
    if len(pts) == 0:
        return np.zeros(0)
    out = []
    for s0 in range(0, len(pts), chunk):
        p = pts[s0:s0 + chunk]
        tt = np.repeat(tris[None], len(p), axis=0).reshape(-1, 3, 3)
        pp = np.repeat(p, len(tris), axis=0)
        c = trimesh.triangles.closest_point(tt, pp)
        out.append(np.linalg.norm(c - pp, axis=1).reshape(len(p), len(tris)).min(axis=1))
    return np.concatenate(out)


def holder_overlap(meshes, T_holder):
    """How far the drawn holder (Holder link at T_holder) cuts into the stand: (max depth mm, base z range or None)."""
    pts = transform(T_holder, meshes["holder_local"])
    ins = inside_mesh(meshes["stand_tris"], pts)
    if not ins.any():
        return 0.0, None
    dep = depth_inside(meshes["stand_tris"], pts[ins])
    return 1000 * float(dep.max()), (float(pts[ins][:, 2].min()), float(pts[ins][:, 2].max()))


def box_signed_distance(T_base_box, half, pts):
    """Signed distance (m) of points to a box (negative = inside the box)."""
    q = (pts - T_base_box[:3, 3]) @ T_base_box[:3, :3]
    d = np.abs(q) - half
    return np.linalg.norm(np.maximum(d, 0.0), axis=1) + np.minimum(d.max(axis=1), 0.0)


def camera_body(robot):
    """(T base_link <- D455 collision box centre, half extents): the aluminium case, 124 x 26 x 29 mm."""
    link = robot.link_map["camera_link"]
    col = link.collisions[0]
    return chain(robot, "base_link", "camera_link") @ _tf(col.origin), np.asarray(col.geometry.size, float) / 2


def reach_cells(mask):
    """Cells /sim/reset random_cube samples from (jax_sim.cube.sample_cube): reach_mask_v65 grid cells whose four
    corners are valid, inside the training box DX_RANGE x DY_RANGE. (dx, dy) of the cell centre and its bounds."""
    gx, gy, v = mask["gx"].astype(float), mask["gy"].astype(float), mask["valid"]
    cells = []
    for i in range(len(gx) - 1):
        for j in range(len(gy) - 1):
            if not (v[i, j] and v[i + 1, j] and v[i, j + 1] and v[i + 1, j + 1]):
                continue
            if (gx[i + 1] <= DX_RANGE[0] + 1e-6 or gx[i] >= DX_RANGE[1] - 1e-6
                    or gy[j + 1] <= DY_RANGE[0] + 1e-6 or gy[j] >= DY_RANGE[1] - 1e-6):
                continue
            cells.append(dict(dx=(gx[i] + gx[i + 1]) / 2, dy=(gy[j] + gy[j + 1]) / 2,
                              x0=gx[i], x1=gx[i + 1], y0=gy[j], y1=gy[j + 1]))
    return cells


# ----------------------------------------------------------------------------------------------- detection
def _image_msg(arr, encoding, step):
    m = Image()
    m.height, m.width, m.encoding, m.is_bigendian, m.step = arr.shape[0], arr.shape[1], encoding, 0, step
    m.data = arr.tobytes()
    return m


def detect(rgb, depth, T_base_opt):
    """vision_node's path: Image -> grey / mm (image_to_gray, depth_to_mm) -> jax_vision.detect.detect_cube
    (find_marker + locate_cube, called here one by one to keep the corners for the pixel size)."""
    gray = image_to_gray(_image_msg(rgb, "rgb8", WIDTH * 3))
    mm = depth_to_mm(_image_msg(depth, "16UC1", WIDTH * 2))
    corners, why = find_marker(gray, SPEC)
    if corners is None:
        return invalid(why), None
    return locate_cube(corners, mm, K, T_base_opt, SPEC), corners


class Setting:
    """One camera mount: poses (world, base_link) of the camera and the Holder link, image footprint helpers. Puts the
    simulator's Holder where the model draws it (as sim_node does)."""

    def __init__(self, scene, mount):
        self.mount = mount
        self.robot = scene.robot(mount)
        frames = model_frames(scene.xacro, mount.mappings(), frames=(OPTICAL_FRAME, "Holder"))
        self.T_base_opt, self.T_holder = frames[OPTICAL_FRAME], frames["Holder"]
        self.pos, self.R = world_pose(self.T_base_opt)
        scene.world.set_holder_pose(self.T_holder)
        self.cam = scene.camera(self.pos, self.R)

    def to_optical(self, p_world):
        return (np.asarray(p_world, float) - self.pos) @ self.R          # rows: R^T (p - c)

    def view_masks(self, p_world):
        """For world points: (in the colour image, in the depth FOV, nearer than Min-Z) as bool arrays."""
        q = self.to_optical(p_world)
        z = q[..., 2]
        zs = np.where(z > 1e-6, z, np.nan)
        with np.errstate(invalid="ignore"):
            u, v = FX * q[..., 0] / zs + CX, FY * q[..., 1] / zs + CY
            in_img = (z > 1e-6) & (u >= 0) & (u <= WIDTH - 1) & (v >= 0) & (v <= HEIGHT - 1)
            in_depth = (in_img & (np.abs(q[..., 0] / zs) <= math.tan(math.radians(DEPTH_HFOV_DEG / 2)))
                        & (np.abs(q[..., 1] / zs) <= math.tan(math.radians(DEPTH_VFOV_DEG / 2))))
        return in_img, in_depth, in_img & (z < DEPTH_MIN_M)


def run_setting(scene, mount, log=print):
    st = Setting(scene, mount)
    w = scene.world
    rows = []
    t0 = time.monotonic()
    opt_base = st.T_base_opt[:3, 3]
    for c in scene.cells:
        x, y = REF_X + c["dx"], REF_Y + c["dy"]
        # a cube that cannot touch the image at any yaw (its yaw-free bounding square + 1 cm, all off the image) is
        # not rendered: the detector could not see it
        h = CUBE_HALF * math.sqrt(2) + 0.01
        box = np.array([[x + sx * h, y + sy * h, z] for sx in (-1, 1) for sy in (-1, 1) for z in (CUBE_Z - CUBE_HALF,
                                                                                               TOP_Z)])
        off_image = not st.view_masks(box)[0].any()
        for yaw in YAWS:
            if off_image:
                det, corners = invalid("outside the image (not rendered)"), None
            else:
                w.place_cube(x, y, math.radians(yaw))
                rgb, depth = st.cam.render()
                det, corners = detect(rgb, depth, st.T_base_opt)
            centre = world_to_base([x, y, CUBE_Z])
            top = centre + np.array([0.0, 0.0, CUBE_HALF])
            r = dict(setting=mount.tag, dx=round(c["dx"], 3), dy=round(c["dy"], 3), x=round(x, 4),
                     y=round(y, 4), yaw=yaw, valid=int(det.valid), reason=det.reason,
                     dist_m=round(float(np.linalg.norm(top - opt_base)), 4),
                     optical_z_m=round(float(st.to_optical(base_to_world(top))[2]), 4),
                     marker_px="", pos_err_mm="", yaw_err_deg="")
            if corners is not None:
                r["marker_px"] = round(float(np.mean([np.linalg.norm(corners[(k + 1) % 4] - corners[k])
                                                      for k in range(4)])), 1)
            if det.valid:
                r["pos_err_mm"] = round(1000 * float(np.linalg.norm(det.position - centre)), 2)
                r["yaw_err_deg"] = round(abs(fold_yaw_deg(det.yaw_deg - yaw)), 2)
            rows.append(r)
    log(f"  {mount.label}: {len(rows)} renders in {time.monotonic() - t0:.1f} s")
    return st, rows


# ----------------------------------------------------------------------------------------------- summaries
def per_cell(rows):
    cells = {}
    for r in rows:
        cells.setdefault((r["dx"], r["dy"]), []).append(r)
    return {k: sum(r["valid"] for r in v) / len(v) for k, v in cells.items()}


def clearance(scene, st):
    """Per part, the minimum signed distance (mm, negative = overlap) of the D455 body to: the holder's camera plate
    (the pads it rests on), the rest of the holder as drawn (whole link turned) and as built (clamp not turned), the
    stand and the arm; how far the drawn holder cuts into the stand; holder / stand surface inside the image."""
    me = scene.meshes()
    T_box, half = camera_body(st.robot)
    drawn = transform(st.T_holder, me["holder_local"])
    built_rest = transform(me["T_holder_exported"], me["holder_local"][~me["tilt_mask"]])
    on_holder = st.mount.kind == "holder"
    parts = {"stand": me["base_link"]}
    if on_holder:                                   # the real robot has no holder otherwise (2026-11-29)
        parts["holder rest (drawn)"] = drawn[~me["tilt_mask"]]
        parts["holder clamp (built)"] = built_rest
    # "head" is not a clearance part: the default camera sits in the head's pocket, whose rounded corners cut the
    # case's bounding box (the real case does not touch them, docs/ARCHITECTURE.md 5.3). It counts for the view below.
    arm = [k for k in me if k not in ("holder_local", "base_link", "stand_tris", "T_holder_exported", "tilt_mask",
                                      "pivot", "head")]
    parts["arm"] = np.vstack([me[k] for k in arm])
    res = {name: 1000 * float(box_signed_distance(T_box, half, pts).min()) for name, pts in parts.items()}
    res["plate_mm"] = (1000 * float(box_signed_distance(T_box, half, drawn[me["tilt_mask"]]).min())
                       if on_holder else None)
    res["min_mm"], res["min_to"] = min((v, k) for k, v in res.items() if k != "plate_mm" and v is not None)
    res["overlap_mm"], res["overlap_z"] = holder_overlap(me, st.T_holder)
    none = np.empty((0, 3))
    holder_w = base_to_world(drawn) if on_holder else none
    built_w = base_to_world(np.vstack([built_rest, drawn[me["tilt_mask"]]])) if on_holder else none
    stand_w = base_to_world(me["base_link"])
    res["holder_in_view"] = int(st.view_masks(holder_w)[0].sum() + st.view_masks(built_w)[0].sum())
    res["stand_in_view"] = int(st.view_masks(stand_w)[0].sum())
    head_w = base_to_world(me["head"])
    res["head_in_view"] = int(st.view_masks(head_w)[0].sum())
    res["hidden_cells"] = len(occluded_cells(scene, st, np.vstack([holder_w, built_w, stand_w, head_w])))
    return res


def holder_box_in_image(scene, st):
    """Share of image pixels that change when the simulator's holder collision box (hidden geom group) is drawn too,
    and whether the lens is inside that box."""
    w = scene.world
    opt = mujoco.MjvOption()
    opt.geomgroup[HIDDEN_GROUP] = 1
    st.cam._rgb.update_scene(w.data, camera=CAMERA_NAME, scene_option=opt)
    shown = st.cam._rgb.render().copy()
    st.cam._rgb.update_scene(w.data, camera=CAMERA_NAME)
    hidden = st.cam._rgb.render().copy()
    diff = np.any(shown != hidden, axis=2)
    changed = float(diff.mean())
    rows_, cols_ = np.nonzero(diff)
    where = "" if not diff.any() else f"u {cols_.min()}-{cols_.max()}, v {rows_.min()}-{rows_.max()}"
    g = w.model.geom("Holder_col0").id
    mesh = w.model.geom_dataid[g]
    vadr, vnum = w.model.mesh_vertadr[mesh], w.model.mesh_vertnum[mesh]
    verts = w.model.mesh_vert[vadr:vadr + vnum]                      # in the geom frame
    lens = w.data.geom_xmat[g].reshape(3, 3).T @ (st.pos - w.data.geom_xpos[g])
    inside = bool(np.all(lens >= verts.min(axis=0)) and np.all(lens <= verts.max(axis=0)))
    return changed, inside, where


def occluded_cells(scene, st, pts_world):
    """Cells whose cube top (50 mm square, in the image) has a holder / stand point in front of it: the simulator
    does not draw those parts, so it would wrongly see such a cell."""
    in_img = st.view_masks(pts_world)[0]
    if not in_img.any():
        return []
    q = st.to_optical(pts_world[in_img])
    u, v, z = FX * q[:, 0] / q[:, 2] + CX, FY * q[:, 1] / q[:, 2] + CY, q[:, 2]
    hidden = []
    for c in scene.cells:
        x, y = REF_X + c["dx"], REF_Y + c["dy"]
        sq = np.array([[x + sx * CUBE_HALF, y + sy * CUBE_HALF, TOP_Z] for sx in (-1, 1) for sy in (-1, 1)])
        cq = st.to_optical(sq)
        if (cq[:, 2] <= 0).any():
            continue
        cu, cv = FX * cq[:, 0] / cq[:, 2] + CX, FY * cq[:, 1] / cq[:, 2] + CY
        hit = ((u >= cu.min()) & (u <= cu.max()) & (v >= cv.min()) & (v <= cv.max()) & (z < cq[:, 2].max()))
        if hit.any():
            hidden.append((c["dx"], c["dy"]))
    return hidden


def summarize(st, rows, clr, box):
    frac = per_cell(rows)
    valid = [r for r in rows if r["valid"]]
    px = [r["marker_px"] for r in valid]
    dist = [r["dist_m"] for r in valid]
    reasons = {}
    for r in rows:
        if not r["valid"]:
            key = _reason(r["reason"])
            reasons[key] = reasons.get(key, 0) + 1
    m = st.mount
    return dict(setting=m.tag, mount=m.label, pitch=m.pitch if m.kind == "holder" else "",
                cells=len(frac), visible=sum(f == 1.0 for f in frac.values()),
                any_yaw=sum(f > 0 for f in frac.values()), yaw_fraction=round(float(np.mean(list(frac.values()))), 3),
                marker_px_min=min(px, default=""), marker_px_max=max(px, default=""),
                marker_px_median=round(float(np.median(px)), 1) if px else "",
                dist_min=min(dist, default=""), dist_max=max(dist, default=""),
                max_pos_err_mm=max((r["pos_err_mm"] for r in valid), default=""),
                max_yaw_err_deg=max((r["yaw_err_deg"] for r in valid), default=""),
                over_accept=sum(r["pos_err_mm"] > ACCEPT_MM or r["yaw_err_deg"] > ACCEPT_DEG for r in valid),
                optical_x=round(float(st.T_base_opt[0, 3]), 4), optical_y=round(float(st.T_base_opt[1, 3]), 4),
                optical_z=round(float(st.T_base_opt[2, 3]), 4),
                plate_mm="" if clr["plate_mm"] is None else round(clr["plate_mm"], 2),
                clearance_mm=round(clr["min_mm"], 1), clearance_to=clr["min_to"],
                clearance_parts="; ".join(f"{k} {v:.1f}" for k, v in clr.items()
                                          if k not in ("plate_mm", "min_mm", "min_to", "overlap_mm", "overlap_z",
                                                       "holder_in_view", "stand_in_view", "head_in_view", "hidden_cells")),
                holder_into_stand_mm=round(clr["overlap_mm"], 1),
                holder_in_view=clr["holder_in_view"], stand_in_view=clr["stand_in_view"],
                cells_hidden_by_holder_stand=clr["hidden_cells"],
                holder_box_image_pct=round(100 * box[0], 2), lens_in_holder_box=box[1], holder_box_pixels=box[2],
                reasons="; ".join(f"{k} {v}" for k, v in sorted(reasons.items(), key=lambda kv: -kv[1])))


def _reason(text):
    key = text.split(":")[0]
    return "no depth on the marker" if key.startswith("no depth") else key


def missing_cells(st, rows):
    """Cells not valid at every yaw: [(dx, dy, x, y, n_valid, {reason: [yaws]}, where the cube top is)]."""
    cells = {}
    for r in rows:
        cells.setdefault((r["dx"], r["dy"]), []).append(r)
    out = []
    for (dx, dy), rs in sorted(cells.items()):
        bad = [r for r in rs if not r["valid"]]
        if bad:
            why = {}
            for r in bad:
                why.setdefault(_reason(r["reason"]), []).append(r["yaw"])
            x, y = rs[0]["x"], rs[0]["y"]
            sq = np.array([[x + sx * CUBE_HALF, y + sy * CUBE_HALF, TOP_Z] for sx in (-1, 1) for sy in (-1, 1)])
            n_in = int(st.view_masks(sq)[0].sum())
            where = "outside the image" if n_in == 0 else "at the image edge" if n_in < 4 else "in the image"
            out.append((dx, dy, x, y, len(rs) - len(bad), why, where))
    return out


def _rng(a, b, fmt):
    return "-" if a == "" else f"{fmt.format(a)}-{fmt.format(b)}"


def markdown(summaries, cells_total, overlap, missing):
    lines = [
        "# D455: which cube cells the camera sees",
        "",
        f"Generated {time.strftime('%Y-%m-%d %H:%M %Z')} by `scripts/camera_coverage.py` (simulator + real detector).",
        f"Cells: the {cells_total} reach_mask_v65 cells /sim/reset random_cube samples from (2 cm, cube at the cell "
        f"centre); yaws {', '.join(str(y) for y in YAWS)} deg; robot in the hanging start pose.",
        "A cell is **visible** when `detect_cube` is valid at every yaw. Marker size = mean side of the detected "
        "marker (px, 848x480, fx 424); distance = colour lens to the marker centre (m); both over valid detections.",
        "",
        "| mount | visible (all 7 yaws) | any yaw | mean yaw fraction | marker (px) | distance (m) "
        "| max error (mm / deg) | body clearance (mm) | main invalid reasons |",
        "|---|---|---|---|---|---|---|---|---|",
    ]
    for s in summaries:
        err = "-" if s["max_pos_err_mm"] == "" else f"{s['max_pos_err_mm']:.2f} / {s['max_yaw_err_deg']:.2f}"
        lines.append(
            f"| {s['mount']} | **{s['visible']}/{s['cells']}** ({100 * s['visible'] / s['cells']:.0f} %) "
            f"| {s['any_yaw']}/{s['cells']} | {s['yaw_fraction']:.2f} "
            f"| {_rng(s['marker_px_min'], s['marker_px_max'], '{:.0f}')} "
            f"| {_rng(s['dist_min'], s['dist_max'], '{:.2f}')} | {err} | {s['clearance_mm']:.1f} ({s['clearance_to']}) "
            f"| {s['reasons'] or '-'} |")
    best = max(summaries, key=lambda s: (s["visible"], s["any_yaw"]))
    lines += [
        "",
        f"Best: {best['mount']}: {best['visible']}/{best['cells']} cells at every yaw.",
        "",
        "## Clearance (D455 case = URDF collision box; visual meshes sampled ~1 mm; negative = overlap)",
        "",
        "| mount | case to plate pads | per part (mm) | drawn holder into the stand (mm) |",
        "|---|---|---|---|",
    ]
    for s in summaries:
        lines.append(f"| {s['mount']} | {'-' if s['plate_mm'] == '' else format(s['plate_mm'], '+.2f')} "
                     f"| {s['clearance_parts']} | {s['holder_into_stand_mm']:.1f} |")
    lines += [
        "",
        "Holder as drawn = robot_v3's Holder link turned about the pivot by (pitch - 45) (jax.urdf.xacro); the mesh is "
        "one piece, so its clamp turns too. As built only the arm and plate turn; 'holder clamp (built)' is the clamp "
        "left where robot_v3 has it.",
        "",
    ]
    if overlap:
        lines += [
            "Drawn holder cutting into the stand (top bar) by pitch, geometry only: "
            + ", ".join(f"{p} deg: {d:.1f} mm" + (f" (z {z[0]:.3f}-{z[1]:.3f})" if z else "")
                        for p, (d, z) in overlap.items()) + ".",
            ""]
    lines += [
        "",
        "## Simulator view checks",
        "",
        "The simulator draws neither the real holder (its collision mesh is a bounding box, hidden geom group) nor the "
        "stand (no collision mesh). Holder surface (drawn or built) inside the image: "
        + ("none at any setting" if all(s["holder_in_view"] == 0 for s in summaries) else
           ", ".join(f"{s['setting']}: {s['holder_in_view']} pts" for s in summaries if s["holder_in_view"]))
        + ". Stand surface inside the image (table occlusion ignored): "
        + (", ".join(s["setting"] for s in summaries if s["stand_in_view"]) or "none")
        + ". Cells a holder / stand part would hide (in front of the cube top in the image): "
        + str(sum(s["cells_hidden_by_holder_stand"] for s in summaries)) + ".",
        "",
        "Holder collision box, if it were drawn: "
        + ", ".join(f"{s['setting']}: {s['holder_box_image_pct']:.2f} % of the image"
                    + (f" ({s['holder_box_pixels']})" if s["holder_box_pixels"] else "")
                    + (", lens inside the box" if s["lens_in_holder_box"] else "") for s in summaries)
        + " (it is in a hidden geom group, so the simulator's images never show it).",
        "",
        "Valid detections above the simulator acceptance (3 mm / 1.5 deg): "
        + str(sum(s["over_accept"] for s in summaries)) + ".",
        "",
        "Depth model (jax_sim.camera): no depth nearer than Min-Z 0.345 m and outside the 87 x 58 deg depth FOV "
        "(about the colour axis). The real band also shifts with distance (depth origin 59 mm from the colour lens) "
        "- not modelled.",
    ]
    for tag_, label, cells in missing:
        lines += ["", f"## Cells not visible at every yaw: {label} ({len(cells)})", "",
                  "| dx | dy | doc x | doc y | valid yaws | cube top (yaw 0) | why (yaws) |",
                  "|---|---|---|---|---|---|---|"]
        for dx, dy, x, y, n, why, where in cells:
            lines.append(f"| {dx:+.2f} | {dy:+.2f} | {x:.3f} | {y:.3f} | {n}/{len(YAWS)} | {where} | "
                         + "; ".join(f"{k} ({', '.join(f'{v:+d}' for v in ys)})" for k, ys in why.items()) + " |")
    return "\n".join(lines) + "\n"


def write_csv(path, rows):
    with open(path, "w", newline="") as f:
        wr = csv.DictWriter(f, fieldnames=list(rows[0]))
        wr.writeheader()
        wr.writerows(rows)


# ----------------------------------------------------------------------------------------------- top view
PX_PER_M = 900
VIEW_X = (-0.66, 0.14)                  # document x (image down = -x: away from the stand)
VIEW_Y = (-0.32, 0.66)                  # document y (image right = +y = camera right)
TOP_Z = CUBE_Z + CUBE_HALF              # cube top / marker plane


def _tv_px(x, y):
    return (int(round((y - VIEW_Y[0]) * PX_PER_M)), int(round((VIEW_X[1] - x) * PX_PER_M)))


def _frac_colour(f):
    if f >= 1.0:
        return (60, 190, 60)            # BGR green
    if f <= 0.0:
        return (60, 60, 210)            # red
    return (40, int(150 + 80 * f), 230)  # orange -> yellow


def topview(scene, st, rows, summ):
    W = int(round((VIEW_Y[1] - VIEW_Y[0]) * PX_PER_M))
    H = int(round((VIEW_X[1] - VIEW_X[0]) * PX_PER_M))
    img = np.full((H + 120, W, 3), 255, np.uint8)
    # table-plane shading: off the table / table out of view / colour image / depth FOV / nearer than Min-Z
    jj, ii = np.meshgrid(np.arange(W), np.arange(H))
    xs, ys = VIEW_X[1] - (ii + 0.5) / PX_PER_M, VIEW_Y[0] + (jj + 0.5) / PX_PER_M
    pts = np.stack([xs, ys, np.full_like(xs, TOP_Z)], axis=-1)
    in_img, in_depth, near = st.view_masks(pts)
    on_table = ((np.abs(xs - TABLE_CENTER[0]) <= TABLE_HALF[0]) & (np.abs(ys - TABLE_CENTER[1]) <= TABLE_HALF[1]))
    plane = img[:H]
    plane[on_table] = (70, 70, 70)
    plane[on_table & in_img] = (120, 120, 120)
    plane[on_table & in_depth] = (165, 165, 165)
    plane[on_table & near & ((ii + jj) % 8 < 3)] = (200, 120, 60)      # hatched: nearer than Min-Z
    for mask, col in ((in_img, (255, 255, 255)), (in_depth, (220, 200, 0))):
        cnts, _ = cv2.findContours(mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(plane, cnts, -1, col, 1, cv2.LINE_AA)
    # grid
    for gx in np.arange(math.ceil(VIEW_X[0] * 10) / 10, VIEW_X[1], 0.1):
        cv2.line(plane, _tv_px(gx, VIEW_Y[0]), _tv_px(gx, VIEW_Y[1]), (215, 215, 215), 1)
        cv2.putText(plane, f"x {gx:+.1f}", (_tv_px(gx, VIEW_Y[0])[0] + 3, _tv_px(gx, 0)[1] - 3),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.38, (90, 90, 90), 1, cv2.LINE_AA)
    for gy in np.arange(math.ceil(VIEW_Y[0] * 10) / 10, VIEW_Y[1], 0.1):
        cv2.line(plane, _tv_px(VIEW_X[0], gy), _tv_px(VIEW_X[1], gy), (215, 215, 215), 1)
        cv2.putText(plane, f"y {gy:+.1f}", (_tv_px(0, gy)[0] + 2, H - 6), cv2.FONT_HERSHEY_SIMPLEX, 0.38,
                    (90, 90, 90), 1, cv2.LINE_AA)
    # reach cells
    frac = per_cell(rows)
    for c in scene.cells:
        f = frac[(round(c["dx"], 3), round(c["dy"], 3))]
        p0 = _tv_px(REF_X + c["x1"], REF_Y + c["y0"])
        p1 = _tv_px(REF_X + c["x0"], REF_Y + c["y1"])
        cv2.rectangle(plane, (p0[0] + 1, p0[1] + 1), (p1[0] - 1, p1[1] - 1), _frac_colour(f), -1)
    # cube reference
    cv2.drawMarker(plane, _tv_px(REF_X, REF_Y), (0, 0, 0), cv2.MARKER_TILTED_CROSS, 10, 1)
    # stand, holder, robot base, shoulder, camera
    me = scene.meshes()
    for pts, col in ((me["base_link"][me["base_link"][:, 2] > 1.0], (150, 110, 80)),
                     (transform(st.T_holder, me["holder_local"]), (110, 70, 40))):
        w = base_to_world(pts)
        hull = cv2.convexHull(np.array([_tv_px(x, y) for x, y in w[:, :2]], np.int32))
        cv2.fillConvexPoly(plane, hull, col, cv2.LINE_AA)
    T_box, half = camera_body(st.robot)
    corners = np.array([[sx, sy, sz] for sx in (-1, 1) for sy in (-1, 1) for sz in (-1, 1)]) * half
    cw = base_to_world(transform(T_box, corners))
    cv2.fillConvexPoly(plane, cv2.convexHull(np.array([_tv_px(x, y) for x, y in cw[:, :2]], np.int32)),
                       (0, 140, 255), cv2.LINE_AA)
    base_w = base_to_world([0.0, 0.0, 0.0])
    cv2.drawMarker(plane, _tv_px(*base_w[:2]), (0, 0, 0), cv2.MARKER_CROSS, 14, 2)
    cv2.putText(plane, "base_link", (_tv_px(*base_w[:2])[0] + 8, _tv_px(*base_w[:2])[1] + 16),
                cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 0, 0), 1, cv2.LINE_AA)
    sh = scene.world.data.xpos[scene.world.model.body("Shoulder_Pitch").id]
    cv2.circle(plane, _tv_px(*sh[:2]), 6, (0, 0, 0), 1, cv2.LINE_AA)
    cv2.putText(plane, "shoulder", (_tv_px(*sh[:2])[0] - 70, _tv_px(*sh[:2])[1] + 4), cv2.FONT_HERSHEY_SIMPLEX,
                0.4, (0, 0, 0), 1, cv2.LINE_AA)
    a = st.R[:, 2]
    if a[2] < -1e-6:
        hit = st.pos + a * (TOP_Z - st.pos[2]) / a[2]
        cv2.arrowedLine(plane, _tv_px(*st.pos[:2]), _tv_px(*hit[:2]), (0, 110, 230), 2, cv2.LINE_AA, tipLength=0.04)
    # captions
    pct = 100 * summ["visible"] / summ["cells"]
    cv2.putText(img, st.mount.label, (10, H + 26),
                cv2.FONT_HERSHEY_SIMPLEX, 0.75, (0, 0, 0), 2, cv2.LINE_AA)
    cv2.putText(img, f"visible at all 7 yaws: {summ['visible']}/{summ['cells']} ({pct:.0f}%)   any yaw: "
                     f"{summ['any_yaw']}/{summ['cells']}", (10, H + 52), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 0, 0), 1,
                cv2.LINE_AA)
    x = 10
    for label, col in (("all yaws", _frac_colour(1)), ("some", _frac_colour(0.5)), ("none", _frac_colour(0)),
                       ("in image", (120, 120, 120)), ("depth FOV", (165, 165, 165)), ("< Min-Z", (200, 120, 60)),
                       ("camera", (0, 140, 255)), ("holder", (110, 70, 40)), ("stand top", (150, 110, 80))):
        cv2.rectangle(img, (x, H + 70), (x + 14, H + 84), col, -1)
        cv2.rectangle(img, (x, H + 70), (x + 14, H + 84), (0, 0, 0), 1)
        cv2.putText(img, label, (x + 18, H + 82), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (0, 0, 0), 1, cv2.LINE_AA)
        x += 24 + int(cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.42, 1)[0][0]) + 10
    cv2.putText(img, "top view from above, document frame (m): down = -x (away from the stand), right = +y; shading "
                     "on the cube-top plane", (10, H + 108), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (60, 60, 60), 1,
                cv2.LINE_AA)
    return img


def holder_geometry_mount(xacro_path, pitch, raise_m=0.0, dy=0.0, dx=0.0):
    """A custom mount at the holder's camera seat for this pitch, moved by raise_m (base z), dy (base y, + = back
    toward the stand) and dx (base x, - = toward the shoulder / the reach area's middle): what a head mount near the
    stand top could look like. The yaw stays the holder's (looking along base -y)."""
    T = model_frames(xacro_path, Mount(pitch=pitch).mappings(), frames=("camera_bottom_screw_frame",))[
        "camera_bottom_screw_frame"].copy()
    T[0, 3] += dx
    T[1, 3] += dy
    T[2, 3] += raise_m
    R = T[:3, :3]
    rpy = (math.atan2(R[2, 1], R[2, 2]), math.asin(-R[2, 0]), math.atan2(R[1, 0], R[0, 0]))
    return Mount(kind="custom", xyz=" ".join(f"{v:.7f}" for v in T[:3, 3]), rpy=" ".join(f"{v:.8f}" for v in rpy),
                 name=f"g{pitch:g}_z{raise_m:.2f}_y{dy:+.2f}" + (f"_x{dx:+.2f}" if dx else ""))


def neck_pivot(scene):
    """Top of the shoulder housing (robot_v3 Shoulder_Pitch + Shoulder_Roll visual meshes, hanging pose), base_link:
    the highest point's height, at the centroid of the mesh points within 2 mm of it."""
    me = scene.meshes()
    pts = np.vstack([me["Shoulder_Pitch"], me["Shoulder_Roll"]])
    top = pts[:, 2].max()
    near = pts[pts[:, 2] > top - 0.002]
    return np.array([near[:, 0].mean(), near[:, 1].mean(), top])


def head_mount(pivot, pitch, neck_tilt=25.0, head_length=0.09, yaw=None, name=None):
    """A head on a neck: the neck leaves the pivot tilted neck_tilt deg from upright toward the table (base -y); the
    D415 origin sits head_length m up the neck; its optical axis is pitch deg below horizontal, facing base -y
    (yaw None) or yaw (rad, URDF z rotation; -pi/2 = base -y)."""
    t = math.radians(neck_tilt)
    o = np.asarray(pivot, float) + head_length * np.array([0.0, -math.sin(t), math.cos(t)])
    yaw = -math.pi / 2 if yaw is None else yaw
    return Mount(kind="custom", xyz=" ".join(f"{v:.7f}" for v in o),
                 rpy=f"0 {math.radians(pitch):.8f} {yaw:.8f}", name=name or f"head_p{pitch:g}")


def yaw_toward(scene, origin):
    """URDF yaw from origin (base_link) toward the reach cells' centroid on the table."""
    c = np.array([world_to_base([REF_X + cl["dx"], REF_Y + cl["dy"], TOP_Z]) for cl in scene.cells]).mean(axis=0)
    return math.atan2(c[1] - origin[1], c[0] - origin[0])


def rank_key(s):
    """Best placeholder: all cells at all yaws first, then the largest smallest marker, then the largest median."""
    return (s["visible"], s["marker_px_min"] or 0.0, s["marker_px_median"] or 0.0)


def grid_png_2d(tiles, rows, cols, path, scale=0.3):
    """tiles: {(row, col): image}; rows / cols: [(key, label)]."""
    th, tw = [int(round(v * scale)) for v in next(iter(tiles.values())).shape[:2]]
    pad = 28
    out = np.full((pad + len(rows) * th, pad + len(cols) * tw, 3), 255, np.uint8)
    for c, (ck, cl) in enumerate(cols):
        cv2.putText(out, cl, (pad + c * tw + 8, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 0, 0), 2, cv2.LINE_AA)
        for r, (rk, _) in enumerate(rows):
            if (rk, ck) in tiles:
                out[pad + r * th:pad + (r + 1) * th, pad + c * tw:pad + (c + 1) * tw] = cv2.resize(
                    tiles[(rk, ck)], (tw, th), interpolation=cv2.INTER_AREA)
    for r, (rk, rl) in enumerate(rows):
        lab = np.full((24, th, 3), 255, np.uint8)
        cv2.putText(lab, rl, (8, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 0, 0), 2, cv2.LINE_AA)
        out[pad + r * th:pad + (r + 1) * th, 2:26] = cv2.rotate(lab, cv2.ROTATE_90_COUNTERCLOCKWISE)
    cv2.imwrite(path, out)


def grid_png(tiles, path, scale=0.5):
    """tiles: [(title, image)] side by side."""
    th, tw = [int(round(v * scale)) for v in tiles[0][1].shape[:2]]
    pad = 30
    out = np.full((pad + th, len(tiles) * tw, 3), 255, np.uint8)
    for c, (title, img) in enumerate(tiles):
        cv2.putText(out, title, (c * tw + 10, 21), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 2, cv2.LINE_AA)
        out[pad:pad + th, c * tw:(c + 1) * tw] = cv2.resize(img, (tw, th), interpolation=cv2.INTER_AREA)
    cv2.imwrite(path, out)


# ----------------------------------------------------------------------------------------------- camera renders
def render_cube(scene, st, x, y, yaw, path):
    """Colour (with the detection drawn) | depth, for one cube pose; returns the detection."""
    scene.world.place_cube(x, y, math.radians(yaw))
    rgb, depth = st.cam.render()
    det, corners = detect(rgb, depth, st.T_base_opt)
    col = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
    if corners is not None:
        cv2.polylines(col, [np.round(corners).astype(np.int32)], True, (0, 255, 0) if det.valid else (0, 0, 255), 2)
    u, v, _ = st.cam.project([x, y, TOP_Z])
    if -50 < u < WIDTH + 50 and -50 < v < HEIGHT + 50:
        cv2.drawMarker(col, (int(u), int(v)), (255, 255, 0), cv2.MARKER_CROSS, 12, 1)
    dep = cv2.applyColorMap(cv2.convertScaleAbs(depth, alpha=255.0 / 1500.0), cv2.COLORMAP_TURBO)
    dep[depth == 0] = 0
    out = np.full((HEIGHT + 60, 2 * WIDTH + 10, 3), 255, np.uint8)
    out[:HEIGHT, :WIDTH], out[:HEIGHT, WIDTH + 10:] = col, dep
    text = (f"valid, {1000 * np.linalg.norm(det.position - world_to_base([x, y, CUBE_Z])):.1f} mm, "
            f"yaw {det.yaw_deg:+.1f}" if det.valid else f"invalid: {det.reason}")
    cv2.putText(out, f"{st.mount.label}: cube doc ({x:.3f}, {y:.3f}) yaw {yaw:+g} -> {text}",
                (8, HEIGHT + 24), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 0, 0), 1, cv2.LINE_AA)
    cv2.putText(out, "colour 848x480 (green = marker, cyan + = true marker centre) | aligned depth 0-1.5 m "
                     "(black = no depth)", (8, HEIGHT + 48), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (60, 60, 60), 1,
                cv2.LINE_AA)
    cv2.imwrite(path, out)
    return det


# ----------------------------------------------------------------------------------------------- commands
def run(mounts, out, renders, layout=None):
    """mounts: [Mount]; renders: mounts to render RENDER_CUBES for (plus the best one), or None.
    layout: for a pose sweep, {mount: (row key, col key)} plus "rows" / "cols" label lists: a 2D top-view grid, the
    table ranked best first and the missing cells of the best pose."""
    os.makedirs(os.path.join(out, "topview"), exist_ok=True)
    print(f"scene: hanging start pose, {SETTLE_S:g} s settle ...", flush=True)
    scene = Scene()
    print(f"  {len(scene.cells)} cells x {len(YAWS)} yaws; arm joints max |q| = "
          f"{max(abs(v) for v in scene.q.values()):.3f} rad", flush=True)
    me = scene.meshes()
    all_rows, summaries, tiles, missing = [], [], [], []
    for mount in mounts:
        st, rows = run_setting(scene, mount, log=lambda s: print(s, flush=True))
        clr = clearance(scene, st)
        box = holder_box_in_image(scene, st)
        s = summarize(st, rows, clr, box)
        print(f"    visible {s['visible']}/{s['cells']}, any yaw {s['any_yaw']}; clearance {s['clearance_parts']}; "
              f"plate {s['plate_mm'] if s['plate_mm'] != '' else '-'}; holder into stand {s['holder_into_stand_mm']} mm; in view: holder "
              f"{s['holder_in_view']} stand {s['stand_in_view']} pts, hidden cells "
              f"{s['cells_hidden_by_holder_stand']}; "
              f"holder box {s['holder_box_image_pct']} % of the image, lens inside {s['lens_in_holder_box']}",
              flush=True)
        all_rows += rows
        summaries.append(s)
        img = topview(scene, st, rows, s)
        tiles.append((mount.label, img))
        cv2.imwrite(os.path.join(out, "topview", f"{mount.tag}.png"), img)
        if mount in (Mount(kind="default"), Mount()) or len(mounts) == 1:
            missing.append((mount.tag, mount.label, missing_cells(st, rows)))
    overlap = {}
    if any(m.kind == "holder" for m in mounts):
        for p in OVERLAP_PITCHES:
            T = model_frames(scene.xacro, Mount(pitch=p).mappings(), frames=("Holder",))["Holder"]
            overlap[p] = holder_overlap(me, T)
    if layout:
        order = sorted(range(len(summaries)), key=lambda i: rank_key(summaries[i]), reverse=True)
        b = order[0]
        st = Setting(scene, mounts[b])
        missing = [(mounts[b].tag, "best: " + mounts[b].label,
                    missing_cells(st, [r for r in all_rows if r["setting"] == mounts[b].tag]))]
        summaries = [summaries[i] for i in order]
        best = mounts[b]
    else:
        best = mounts[max(range(len(summaries)), key=lambda i: (summaries[i]["visible"], summaries[i]["any_yaw"]))]
    if renders is not None:             # the given mount(s) and the best one of this run
        os.makedirs(os.path.join(out, "renders"), exist_ok=True)
        for mount in dict.fromkeys(list(renders) + [best]):
            st = Setting(scene, mount)
            for k, (x, y, yaw) in enumerate(RENDER_CUBES):
                det = render_cube(scene, st, x, y, yaw, os.path.join(out, "renders", f"{mount.tag}_{k + 1}.png"))
                print(f"  render {mount.label}, cube ({x}, {y}, {yaw}): {'valid' if det.valid else det.reason}")
    write_csv(os.path.join(out, "cells.csv"), all_rows)
    write_csv(os.path.join(out, "summary.csv"), summaries)
    with open(os.path.join(out, "summary.md"), "w") as f:
        f.write(markdown(summaries, len(scene.cells), overlap, missing))
    if layout:
        grid_png_2d({layout[m]: img for m, (_, img) in zip(mounts, tiles)}, layout["rows"], layout["cols"],
                    os.path.join(out, "topview_grid.png"))
    elif len(tiles) > 1:
        grid_png(tiles, os.path.join(out, "topview_grid.png"))
    print(open(os.path.join(out, "summary.md")).read())


def cmd_rviz(args):
    import rclpy
    from rclpy.executors import ExternalShutdownException
    from rclpy.qos import DurabilityPolicy, QoSProfile, ReliabilityPolicy
    from sensor_msgs.msg import JointState
    from geometry_msgs.msg import Point
    from visualization_msgs.msg import Marker, MarkerArray

    mount = mount_from_args(args)
    rows, q = None, None
    if args.csv and os.path.exists(args.csv):
        with open(args.csv) as f:
            rows = [r for r in csv.DictReader(f) if r["setting"] == mount.tag]
        for r in rows:
            r.update(dx=float(r["dx"]), dy=float(r["dy"]), valid=int(r["valid"]))
    xacro_path = os.path.join(get_package_share_directory("jax_description"), "urdf", "jax.urdf.xacro")
    robot_xml = xacro.process_file(xacro_path, mappings=mount.mappings()).toxml()
    robot = URDF.from_xml_string(robot_xml)
    T_opt = model_frames(xacro_path, mount.mappings(), frames=(OPTICAL_FRAME,))[OPTICAL_FRAME]   # fixed mounts only
    if not rows:
        scene = Scene()
        st, rows = run_setting(scene, mount)
        q = scene.q
    frac = per_cell(rows)
    ok = sum(f == 1.0 for f in frac.values())

    rclpy.init()
    node = rclpy.create_node("camera_coverage")
    qos = QoSProfile(depth=1, reliability=ReliabilityPolicy.RELIABLE, durability=DurabilityPolicy.TRANSIENT_LOCAL)
    pub = node.create_publisher(MarkerArray, args.topic, qos)
    arr = MarkerArray()
    for i, ((dx, dy), f) in enumerate(sorted(frac.items())):
        m = Marker()
        m.header.frame_id, m.ns, m.id, m.type, m.action = "base_link", "cells", i, Marker.CUBE, Marker.ADD
        p = world_to_base([REF_X + dx, REF_Y + dy, CUBE_Z])
        m.pose.position.x, m.pose.position.y, m.pose.position.z = (float(v) for v in p)
        m.pose.orientation.w = 1.0
        m.scale.x = m.scale.y = m.scale.z = 2 * CUBE_HALF
        b, g, r = _frac_colour(f)
        m.color.r, m.color.g, m.color.b, m.color.a = r / 255, g / 255, b / 255, 0.85
        arr.markers.append(m)
    t = Marker()
    t.header.frame_id, t.ns, t.id, t.type, t.action = "base_link", "title", 0, Marker.TEXT_VIEW_FACING, Marker.ADD
    c = world_to_base([REF_X - 0.12, REF_Y, CUBE_Z + 0.25])
    t.pose.position.x, t.pose.position.y, t.pose.position.z = (float(v) for v in c)
    t.pose.orientation.w = 1.0
    t.scale.z = 0.04
    t.color.r = t.color.g = t.color.b = t.color.a = 1.0
    t.text = f"{mount.label}: {ok}/{len(frac)} cells visible at all yaws"
    arr.markers.append(t)
    # image footprint on the cube-top plane: lines from the lens to the four image corners
    lines = Marker()
    lines.header.frame_id, lines.ns, lines.id = "base_link", "frustum", 0
    lines.type, lines.action = Marker.LINE_LIST, Marker.ADD
    lines.pose.orientation.w = 1.0
    lines.scale.x = 0.003
    lines.color.r = lines.color.g = lines.color.b = 1.0
    lines.color.a = 0.8
    o = T_opt[:3, 3]
    top_base = world_to_base([0.0, 0.0, TOP_Z])[2]
    pts = []
    for u, v in ((0, 0), (WIDTH - 1, 0), (WIDTH - 1, HEIGHT - 1), (0, HEIGHT - 1)):
        ray = T_opt[:3, :3] @ np.array([(u - CX) / FX, (v - CY) / FY, 1.0])
        s = (top_base - o[2]) / ray[2] if ray[2] < -1e-6 else 2.0 / np.linalg.norm(ray)
        pts.append(o + min(s, 2.0 / np.linalg.norm(ray)) * ray)
    for k in range(4):
        for a, b_ in ((o, pts[k]), (pts[k], pts[(k + 1) % 4])):
            lines.points.append(Point(x=float(a[0]), y=float(a[1]), z=float(a[2])))
            lines.points.append(Point(x=float(b_[0]), y=float(b_[1]), z=float(b_[2])))
    arr.markers.append(lines)

    procs = []
    js_pub = None
    if args.publish_model:
        params = os.path.join(tempfile.mkdtemp(prefix="camera_coverage_"), "rsp.yaml")
        with open(params, "w") as f:
            json.dump({"robot_state_publisher": {"ros__parameters": {"robot_description": robot_xml}}}, f)
        from ament_index_python.packages import get_package_prefix
        rsp = os.path.join(get_package_prefix("robot_state_publisher"), "lib", "robot_state_publisher",
                           "robot_state_publisher")             # directly, not via `ros2 run`: stopped with us
        procs.append(subprocess.Popen([rsp, "--ros-args", "--params-file", params]))
        js_pub = node.create_publisher(JointState, "/joint_states", 10)
        names = [j.name for j in robot.joints if j.type != "fixed"]
        q = q or {}

    def tick():
        now = node.get_clock().now().to_msg()
        for m in arr.markers:
            m.header.stamp = now
        pub.publish(arr)
        if js_pub is not None:
            js = JointState()
            js.header.stamp = now
            js.name = names
            js.position = [float(q.get(n, 0.0)) for n in names]       # hanging start pose (all ~0)
            js_pub.publish(js)

    node.create_timer(0.5, tick)
    tick()
    node.get_logger().info(f"{args.topic}: {t.text} (base_link). Ctrl-C to stop.")
    try:
        rclpy.spin(node)
    except (KeyboardInterrupt, ExternalShutdownException):
        pass
    finally:
        for p in procs:
            p.terminate()
            p.wait(timeout=5)
        node.destroy_node()
        rclpy.try_shutdown()


def run_head_sweep(a):
    """Pitch x (facing base -y | yawed toward the cells' centroid) for a head on a neck at the top of the shoulder
    housing, then camera renders for the two readings of a 25 deg neck: the camera facing head-forward (optical
    axis = neck tilt below horizontal) and the camera looking down along the neck (90 - neck tilt below horizontal)."""
    scene = Scene()
    pivot = neck_pivot(scene)
    origin = pivot + a.head_length * np.array([0.0, -math.sin(math.radians(a.neck_tilt)),
                                               math.cos(math.radians(a.neck_tilt))])
    yc = yaw_toward(scene, origin)
    print(f"neck pivot base_link ({pivot[0]:.4f}, {pivot[1]:.4f}, {pivot[2]:.4f}) = document "
          f"({base_to_world(pivot)[0]:.4f}, {base_to_world(pivot)[1]:.4f}, {base_to_world(pivot)[2]:.4f}); D415 origin "
          f"base ({origin[0]:.4f}, {origin[1]:.4f}, {origin[2]:.4f}); yaw toward the cells {math.degrees(yc):.1f} deg",
          flush=True)
    mounts, layout = [], {"rows": [("fwd", "facing base -y"), ("cen", f"yawed {math.degrees(yc) + 90:+.0f} deg")],
                          "cols": [(p, f"pitch {p:g}") for p in a.pitches]}
    for key, yaw in (("fwd", None), ("cen", yc)):
        for p in a.pitches:
            m = head_mount(pivot, p, a.neck_tilt, a.head_length, yaw, name=f"head_p{p:g}_{key}")
            mounts.append(m)
            layout[m] = (key, p)
    run(mounts, a.out, None, layout=layout)
    # the two readings of the neck tilt, with the cube at the reference cell and the two far corners
    xs = [(c, world_to_base([REF_X + c["dx"], REF_Y + c["dy"], TOP_Z])) for c in scene.cells]
    far = lambda side: max((cb for cb in xs if (cb[1][0] - pivot[0]) * side > 0),       # noqa: E731
                           key=lambda cb: np.hypot(cb[1][0] - pivot[0], cb[1][1] - pivot[1]))[0]
    cubes = [(REF_X, REF_Y, 0.0)] + [(REF_X + c["dx"], REF_Y + c["dy"], 0.0) for c in (far(+1), far(-1))]
    os.makedirs(os.path.join(a.out, "renders"), exist_ok=True)
    for tag_, pitch, label in (("a", a.neck_tilt, f"camera faces forward on a {a.neck_tilt:g} deg neck"),
                               ("b", 90.0 - a.neck_tilt, "camera looks down along the neck")):
        m = head_mount(pivot, pitch, a.neck_tilt, a.head_length, None, name=f"head_{tag_}_p{pitch:g}")
        m = Mount(kind="custom", xyz=m.xyz, rpy=m.rpy, name=f"({tag_}) {label} ({pitch:g} deg below horizontal)")
        st = Setting(scene, m)
        for k, (x, y, yaw) in enumerate(cubes):
            det = render_cube(scene, st, x, y, yaw, os.path.join(a.out, "renders", f"head_{tag_}_{k + 1}.png"))
            print(f"  render ({tag_}) {label}, cube ({x:.3f}, {y:.3f}): {'valid' if det.valid else det.reason}")


def mount_from_args(a):
    if a.mount == "default":
        return Mount(kind="default")
    if a.mount == "holder":
        return Mount(pitch=a.pitch)
    return Mount(kind="custom", parent=a.parent, xyz=a.xyz, rpy=a.rpy, name=a.name)


def _mount_options(p):
    p.add_argument("--mount", choices=("default", "holder", "custom"), default="default",
                   help="default: the model's defaults (no xacro args)")
    p.add_argument("--pitch", type=float, default=DEFAULT_PITCH, help="holder pitch (deg below horizontal)")
    p.add_argument("--parent", default="base_link", help="custom: link the D455 origin is given in")
    p.add_argument("--xyz", default="0 0 0", help='custom: D455 origin (bottom screw face) in --parent, "x y z" m')
    p.add_argument("--rpy", default="0 0 0", help='custom: its orientation, "roll pitch yaw" rad (x fwd, z up)')
    p.add_argument("--name", default="custom", help="custom: name for files and tables")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("sweep", help="holder pitch sweep")
    s.add_argument("--pitches", type=float, nargs="+", default=list(PITCHES))
    s.add_argument("--out", default="camera_coverage")
    s.add_argument("--no-renders", action="store_true", help="skip the camera renders")
    g = sub.add_parser("pose-sweep", help="placeholder search: holder-geometry poses (pitch x raise x base-y shift)")
    g.add_argument("--pitches", type=float, nargs="+", default=[45, 50, 55, 60, 65, 70, 75, 80])
    g.add_argument("--raises", type=float, nargs="+", default=[0.0, 0.04, 0.08, 0.12, 0.16, 0.20, 0.24])
    g.add_argument("--shifts", type=float, nargs="+", default=[0.0], help="base y shifts (m, + = toward the stand)")
    g.add_argument("--lateral", type=float, nargs="+", default=[0.0],
                   help="base x shifts (m, - = toward the shoulder, the reach area's middle)")
    g.add_argument("--out", default="camera_coverage")
    g.add_argument("--no-renders", action="store_true")
    hs = sub.add_parser("head-sweep", help="head-like poses: a neck at the top of the shoulder housing")
    hs.add_argument("--pitches", type=float, nargs="+", default=[25, 35, 45, 55, 65, 75])
    hs.add_argument("--neck-tilt", type=float, default=25.0, help="neck axis from upright toward the table (deg)")
    hs.add_argument("--head-length", type=float, default=0.09, help="D415 origin up the neck from the pivot (m)")
    hs.add_argument("--out", default="camera_coverage")
    o = sub.add_parser("one", help="one mount")
    _mount_options(o)
    o.add_argument("--out", default="camera_coverage")
    o.add_argument("--renders", action="store_true", help="also save camera renders (RENDER_CUBES)")
    r = sub.add_parser("rviz", help="publish one mount as a MarkerArray")
    _mount_options(r)
    r.add_argument("--csv", default="", help="cells.csv from sweep/one (otherwise computed, ~20 s)")
    r.add_argument("--topic", default="/camera_coverage/cells")
    r.add_argument("--publish-model", action="store_true",
                   help="also run robot_state_publisher with these xacro args + hanging pose on /joint_states")
    a = ap.parse_args(argv)
    if a.cmd == "sweep":
        run([Mount(kind="default")] + [Mount(pitch=p) for p in a.pitches], a.out,
            None if a.no_renders else [Mount(kind="default"), Mount()])
    elif a.cmd == "pose-sweep":
        from ament_index_python.packages import get_package_share_directory as share
        xacro_path = os.path.join(share("jax_description"), "urdf", "jax.urdf.xacro")
        mounts, layout = [], {"rows": [], "cols": []}
        for dx in a.lateral:
            for dy in a.shifts:
                for z in a.raises:
                    layout["rows"].append(((z, dy, dx), f"z +{z:.2f}, y {dy:+.2f}, x {dx:+.2f}"))
                    for p in a.pitches:
                        m = holder_geometry_mount(xacro_path, p, z, dy, dx)
                        mounts.append(m)
                        layout[m] = ((z, dy, dx), p)
        layout["cols"] = [(p, f"pitch {p:g}") for p in a.pitches]
        run(mounts, a.out, None if a.no_renders else [], layout=layout)
    elif a.cmd == "head-sweep":
        run_head_sweep(a)
    elif a.cmd == "one":
        m = mount_from_args(a)
        run([m], a.out, [m] if a.renders else None)
    else:
        cmd_rviz(a)


if __name__ == "__main__":
    sys.exit(main())
