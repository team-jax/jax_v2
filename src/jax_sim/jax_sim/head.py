"""The robot's neck and head (robot_v4) for the simulator: drawn only, they touch nothing and weigh nothing.

The simulator's robot is robot_v3 (the arm the policy was made for, read as it is). The neck and head come from the same
model every other reader uses: their poses from jax.urdf.xacro (jax_sim.camera.model_frames), their meshes from
share/jax_description/robot_v4. MuJoCo cannot read .dae, so the meshes are parsed here.
"""
import os
import xml.etree.ElementTree as ET
from dataclasses import dataclass

import numpy as np

LINKS = ("Neck_base_1_1", "Neck_base_2_1", "NECK", "Head_1")
NS = {"c": "http://www.collada.org/2005/11/COLLADASchema"}


@dataclass
class Part:
    link: str
    T: np.ndarray           # 4x4 base_link <- mesh
    verts: np.ndarray       # (n, 3)
    faces: np.ndarray       # (m, 3)
    rgba: list


def read_dae(path):
    """COLLADA from the Fusion URDF exporter: one mesh, <triangles> per material. -> [(verts, faces, rgba)]."""
    root = ET.parse(path).getroot()
    eff = {}
    for e in root.iterfind(".//c:library_effects/c:effect", NS):
        col = e.find(".//c:diffuse/c:color", NS)
        eff[e.get("id")] = [float(v) for v in col.text.split()] if col is not None else [0.7, 0.7, 0.7, 1.0]
    mats = {m.get("id"): eff.get(m.find("c:instance_effect", NS).get("url")[1:], [0.7, 0.7, 0.7, 1.0])
            for m in root.iterfind(".//c:library_materials/c:material", NS)}
    binds = {im.get("symbol"): im.get("target")[1:] for im in root.iterfind(".//c:instance_material", NS)}
    node = root.find(".//c:library_visual_scenes//c:node", NS)
    M = np.eye(4)
    if node is not None and node.find("c:matrix", NS) is not None:
        M = np.array(node.find("c:matrix", NS).text.split(), float).reshape(4, 4)
    out = []
    for mesh in root.iterfind(".//c:library_geometries/c:geometry/c:mesh", NS):
        src = {}
        for s in mesh.iterfind("c:source", NS):
            acc = s.find(".//c:accessor", NS)
            src[s.get("id")] = np.array(s.find("c:float_array", NS).text.split(), float).reshape(-1, int(acc.get("stride")))
        vin = mesh.find("c:vertices", NS)
        pos = src[vin.find("c:input[@semantic='POSITION']", NS).get("source")[1:]]
        pos = pos @ M[:3, :3].T + M[:3, 3]
        for tri in mesh.iterfind("c:triangles", NS):
            inputs = tri.findall("c:input", NS)
            stride = max(int(i.get("offset")) for i in inputs) + 1
            voff = int(next(i for i in inputs if i.get("semantic") == "VERTEX").get("offset"))
            idx = np.array(tri.find("c:p", NS).text.split(), np.int64).reshape(-1, stride)[:, voff].reshape(-1, 3)
            rgba = list(mats.get(binds.get(tri.get("material"), tri.get("material")), [0.7, 0.7, 0.7, 1.0]))
            used, inv = np.unique(idx, return_inverse=True)
            out.append((pos[used], inv.reshape(-1, 3), rgba))
    return out


def _rpy(r, p, y):
    cr, sr, cp, sp, cy, sy = np.cos(r), np.sin(r), np.cos(p), np.sin(p), np.cos(y), np.sin(y)
    return np.array([[cy * cp, cy * sp * sr - sy * cr, cy * sp * cr + sy * sr],
                     [sy * cp, sy * sp * sr + cy * cr, sy * sp * cr - cy * sr],
                     [-sp, cp * sr, cp * cr]])


def parts(share, frames):
    """[Part] of the neck and head: meshes from <share>/robot_v4, poses from frames {link: 4x4 base_link <- link}.

    ValueError naming the link when the model has no frame for it or the URDF / mesh has no such link."""
    root = ET.parse(os.path.join(share, "robot_v4", "urdf", "JAXV4_Assembly.urdf")).getroot()
    out = []
    for name in LINKS:
        link = root.find(f"link[@name='{name}']")
        vis = None if link is None else link.find("visual")
        if vis is None or name not in frames:
            have = sorted(frames) if vis is not None else sorted(e.get("name") for e in root.findall("link"))
            raise ValueError(f"head link {name}: not in {'the model frames' if vis is not None else 'robot_v4'} "
                             f"({', '.join(have)})")
        mesh = vis.find("geometry/mesh")
        scale = np.array([float(v) for v in mesh.get("scale", "1 1 1").split()])
        org = vis.find("origin")
        get = (lambda k: [float(v) for v in org.get(k, "0 0 0").split()]) if org is not None else (lambda k: [0, 0, 0])
        T = np.eye(4)
        T[:3, :3], T[:3, 3] = _rpy(*get("rpy")), get("xyz")
        path = os.path.join(share, "robot_v4", "meshes", "JAXV4_Assembly", os.path.basename(mesh.get("filename")))
        verts, faces, rgba = [], [], None
        for v, f, c in read_dae(path):
            faces.append(f + sum(len(x) for x in verts))
            verts.append(v * scale)
            rgba = rgba or c
        out.append(Part(name, frames[name] @ T, np.vstack(verts), np.vstack(faces), list(rgba[:3]) + [1.0]))
    return out
