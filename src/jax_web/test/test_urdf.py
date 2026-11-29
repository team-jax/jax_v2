"""URDF and meshes for the browser's 3D view (plan 8 Task 3). Needs xacro and the package shares (test container)."""
import os
import xml.etree.ElementTree as ET

import pytest

from jax_web.urdf import build_urdf, mesh_path, parse_xacro_args

MOVABLE = ("revolute", "continuous", "prismatic")


@pytest.fixture(scope="module")
def urdf():
    return ET.fromstring(build_urdf({}))


def mesh_uris(root):
    return [m.get("filename") for m in root.iter("mesh")]


def test_urdf_has_14_movable_joints(urdf):
    assert sum(1 for j in urdf.iter("joint") if j.get("type") in MOVABLE) == 14


def test_mesh_uris_rewritten(urdf):
    uris = mesh_uris(urdf)
    assert uris
    assert all(u.startswith("/meshes/") for u in uris), [u for u in uris if not u.startswith("/meshes/")]
    assert "package://" not in build_urdf({}) and "file://" not in build_urdf({})


def test_xacro_args_reach_the_model():
    holder = ET.fromstring(build_urdf({"camera_mount": "holder", "camera_pitch_deg": "35"}))
    assert any(link.get("name") == "camera_holder_tilt" for link in holder.iter("link"))


def test_mesh_path_rejects_escape():
    assert mesh_path("jax_description", "../../etc/passwd") is None
    assert mesh_path("jax_description", "/etc/passwd") is None
    assert mesh_path("jax_description", "robot_v3/../../../../etc/passwd") is None


def test_mesh_path_rejects_other_files():
    assert mesh_path("jax_description", "package.xml") is None                 # exists, not a mesh
    assert mesh_path("jax_description", "robot_v3/meshes/nope.dae") is None    # missing
    assert mesh_path("no_such_package_xyz", "a.dae") is None


def test_mesh_path_resolves_one_real_mesh(urdf):
    pkg, rel = mesh_uris(urdf)[0][len("/meshes/"):].split("/", 1)
    p = mesh_path(pkg, rel)
    assert p is not None and os.path.isfile(p), (pkg, rel, p)


def test_parse_xacro_args():
    assert parse_xacro_args("") == {}
    assert parse_xacro_args("camera_mount:=holder camera_pitch_deg:=55") == {"camera_mount": "holder",
                                                                              "camera_pitch_deg": "55"}
    assert parse_xacro_args("camera_xyz:=0.1 -0.2 1.3 camera_parent:=base_link") == {
        "camera_xyz": "0.1 -0.2 1.3", "camera_parent": "base_link"}             # values may hold spaces
    assert parse_xacro_args("camera_rpy:='0 1.13 -1.57'") == {"camera_rpy": "0 1.13 -1.57"}


def test_wrong_camera_parent_is_refused():
    """The page must not get a model with a dangling joint: robot_state_publisher refuses it, the browser would not say."""
    with pytest.raises(ValueError, match="'Head_3'.*'Head_1'"):
        build_urdf({"camera_parent": "Head_3"})
