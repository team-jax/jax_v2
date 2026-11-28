"""The robot model for the browser's 3D view (spec §4 "3D 뷰").

build_urdf runs xacro on jax_description's model with the stack's arguments and points every mesh at web_node's
/meshes/<pkg>/<path> route; mesh_path resolves such a request inside that package's share directory only.
"""
import os
import re
import xml.etree.ElementTree as ET

import xacro
from ament_index_python.packages import PackageNotFoundError, get_package_share_directory

MESH_EXTS = (".dae", ".stl", ".obj", ".png", ".jpg")
_ARG = re.compile(r"(\w+):=(.*?)(?=\s+\w+:=|\s*$)", re.S)


def parse_xacro_args(text):
    """"k:=v k2:=v2" -> {k: v, k2: v2}. A value runs to the next `name:=`, so it may hold spaces
    ("camera_xyz:=0.1 -0.2 1.3"); surrounding quotes are dropped."""
    return {k: v.strip().strip("'\"") for k, v in _ARG.findall(text or "")}


def _web_uri(uri):
    """package://<pkg>/<path> or file://.../share/<pkg>/<path> -> /meshes/<pkg>/<path>; anything else unchanged."""
    if uri.startswith("package://"):
        return "/meshes/" + uri[len("package://"):]
    if uri.startswith("file://"):
        path = uri[len("file://"):]
        i = path.rfind("/share/")
        if i >= 0:
            return "/meshes/" + path[i + len("/share/"):]
    return uri


def build_urdf(xacro_args):
    path = os.path.join(get_package_share_directory("jax_description"), "urdf", "jax.urdf.xacro")
    root = ET.fromstring(xacro.process_file(path, mappings={str(k): str(v) for k, v in xacro_args.items()}).toxml())
    for el in root.iter():
        uri = el.get("filename")
        if uri is not None:
            el.set("filename", _web_uri(uri))
    return ET.tostring(root, encoding="unicode")


def mesh_path(pkg, rel):
    """Absolute path of share/<pkg>/<rel> when it is an existing mesh/texture file inside that share, else None."""
    if not pkg or "/" in pkg or pkg in (".", ".."):
        return None
    if os.path.isabs(rel) or ".." in rel.replace("\\", "/").split("/"):
        return None
    if os.path.splitext(rel)[1].lower() not in MESH_EXTS:
        return None
    try:
        share = os.path.realpath(get_package_share_directory(pkg))
    except (PackageNotFoundError, ValueError):
        return None
    p = os.path.realpath(os.path.join(share, rel))
    if os.path.commonpath([share, p]) != share or not os.path.isfile(p):
        return None
    return p
