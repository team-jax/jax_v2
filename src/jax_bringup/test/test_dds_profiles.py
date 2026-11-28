"""Fast DDS transport split (docs/ARCHITECTURE.md §7.1): every process talks UDPv4; shared memory only on the camera
image path (sim_node / the RealSense driver -> vision_node). Zombie shared-memory files are cleaned when containers start."""
import importlib.util
import os
import xml.etree.ElementTree as ET
from pathlib import Path

import yaml
from launch import LaunchContext
from launch.actions import IncludeLaunchDescription
from launch.utilities import perform_substitutions

REPO = Path(__file__).resolve().parents[3]
DOCKER = REPO / "docker"
UDP, SHM = DOCKER / "fastdds_udp.xml", DOCKER / "fastdds_shm.xml"
NS = {"d": "http://www.eprosima.com/XMLSchemas/fastRTPS_Profiles"}
PROFILE = "FASTRTPS_DEFAULT_PROFILES_FILE"


def transports(path):
    """(transport types of the default participant profile, useBuiltinTransports)."""
    root = ET.parse(path).getroot()
    types = {d.findtext("d:transport_id", namespaces=NS): d.findtext("d:type", namespaces=NS)
             for d in root.iterfind(".//d:transport_descriptor", NS)}
    part = [p for p in root.iterfind(".//d:participant", NS) if p.get("is_default_profile") == "true"]
    assert len(part) == 1, path
    used = {types[t.text] for t in part[0].iterfind(".//d:userTransports/d:transport_id", NS)}
    return used, part[0].findtext(".//d:useBuiltinTransports", namespaces=NS)


def compose():
    with open(DOCKER / "compose.yaml") as f:
        return yaml.safe_load(f)["services"]


def env_of(service):
    return dict(e.split("=", 1) for e in compose()[service]["environment"])


def load(path):
    spec = importlib.util.spec_from_file_location(path.stem, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod.generate_launch_description()


def nodes(ld):
    from launch_ros.actions import Node
    out = []
    for e in ld.entities:
        if isinstance(e, IncludeLaunchDescription):
            out += nodes(e.launch_description_source.try_get_launch_description_without_context())
        elif isinstance(e, Node):
            out.append(e)
    return out


def extra_env(node):
    ctx = LaunchContext()
    return {perform_substitutions(ctx, k): perform_substitutions(ctx, v) for k, v in (node.additional_env or [])}


def test_udp_profile_has_no_shared_memory():
    assert UDP.exists(), "docker/fastdds_udp.xml missing"
    assert transports(UDP) == ({"UDPv4"}, "false")


def test_shm_profile_still_holds_whole_camera_frames():
    used, builtin = transports(SHM)
    assert "SHM" in used and builtin == "false"
    seg = ET.parse(SHM).getroot().find(".//d:transport_descriptor[d:type='SHM']/d:segment_size", NS)
    assert int(seg.text) >= 848 * 480 * 3 * 4


def test_compose_defaults_to_udp_and_only_the_sim_uses_shared_memory():
    assert env_of("dev")[PROFILE] == "/ws/docker/fastdds_udp.xml"
    assert env_of("test")[PROFILE] == "/ws/docker/fastdds_udp.xml"
    assert env_of("sim")[PROFILE] == "/ws/docker/fastdds_shm.xml"         # sim_node publishes the camera
    assert env_of("dev")["JAX_SHM_PROFILES_FILE"] == "/ws/docker/fastdds_shm.xml"
    assert env_of("test")["JAX_SHM_PROFILES_FILE"] == "/ws/docker/fastdds_shm.xml"


def test_this_container_defaults_to_udp():
    path = os.environ.get(PROFILE)
    if path:
        assert transports(path)[0] == {"UDPv4"}, f"{PROFILE}={path} uses shared memory"


def test_vision_node_gets_the_shm_profile(monkeypatch):
    monkeypatch.setenv("JAX_SHM_PROFILES_FILE", "/some/fastdds_shm.xml")
    vis = [n for n in nodes(load(REPO / "src/jax_vision/launch/vision.launch.py")) if n.node_executable == "vision_node"]
    assert len(vis) == 1
    assert extra_env(vis[0]) == {PROFILE: "/some/fastdds_shm.xml"}


def test_vision_node_inherits_without_a_shm_profile(monkeypatch):
    monkeypatch.delenv("JAX_SHM_PROFILES_FILE", raising=False)
    vis = [n for n in nodes(load(REPO / "src/jax_vision/launch/vision.launch.py")) if n.node_executable == "vision_node"]
    assert PROFILE not in extra_env(vis[0])


def realsense_driver():
    rs = [n for n in nodes(load(REPO / "src/jax_bringup/launch/robot.launch.py"))
          if n.node_executable == "realsense2_camera_node"]
    assert len(rs) == 1
    return rs[0]


def test_realsense_driver_gets_the_shm_profile(monkeypatch):
    """The real robot's image publisher (RealSense driver) talks to vision_node over SHM, as sim_node does."""
    monkeypatch.setenv("JAX_SHM_PROFILES_FILE", "/some/fastdds_shm.xml")
    assert extra_env(realsense_driver()) == {PROFILE: "/some/fastdds_shm.xml"}
    monkeypatch.delenv("JAX_SHM_PROFILES_FILE")
    assert PROFILE not in extra_env(realsense_driver())


def test_no_other_stack_node_overrides_the_profile(monkeypatch):
    monkeypatch.setenv("JAX_SHM_PROFILES_FILE", "/some/fastdds_shm.xml")
    camera_path = {"vision_node", "realsense2_camera_node"}
    for name in ("sim.launch.py", "robot.launch.py"):
        others = {n.node_executable: extra_env(n) for n in nodes(load(REPO / "src/jax_bringup/launch" / name))
                  if n.node_executable not in camera_path}
        assert "can_node" in others
        assert {k: v for k, v in others.items() if PROFILE in v} == {}, name


def test_containers_clean_zombie_shared_memory_before_starting():
    entry = DOCKER / "entrypoint.sh"
    assert entry.exists() and os.access(entry, os.X_OK), "docker/entrypoint.sh missing or not executable"
    for service in ("dev", "sim"):
        assert compose()[service].get("entrypoint") == ["/ws/docker/entrypoint.sh"], service
    lines = [line.strip() for line in entry.read_text().splitlines()]
    clean = next(i for i, line in enumerate(lines) if line.startswith("fastdds shm clean"))
    assert clean < next(i for i, line in enumerate(lines) if line.startswith("exec "))
    lines = [line.strip() for line in (REPO / "scripts/test.sh").read_text().splitlines()]
    clean = next(i for i, line in enumerate(lines) if line.startswith("fastdds shm clean"))
    assert clean < next(i for i, line in enumerate(lines) if "build.sh" in line)
