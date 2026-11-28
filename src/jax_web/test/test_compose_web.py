"""The compose `web` service and the image's aiohttp (plan 8 Task 6, Global Constraints)."""
import re
from pathlib import Path

import yaml

REPO = Path(__file__).resolve().parents[3]
DOCKER = REPO / "docker"


def web():
    with open(DOCKER / "compose.yaml") as f:
        return yaml.safe_load(f)["services"]["web"]


def test_web_service_runs_web_node_beside_the_stack():
    w = web()
    assert w["image"] == "jax:jazzy"
    assert w["network_mode"] == "host" and w["ipc"] == "host"      # LAN port 8080; camera frames over SHM
    assert w["entrypoint"] == ["/ws/docker/entrypoint.sh"]           # zombie SHM files cleaned first
    env = dict(e.split("=", 1) for e in w["environment"])
    assert env["FASTRTPS_DEFAULT_PROFILES_FILE"] == "/ws/docker/fastdds_shm.xml"   # it takes the camera image
    assert "JAX_XACRO_ARGS" in env                                   # same model arguments as the stack (spec §7.5)
    cmd = w["command"]
    assert cmd.index("scripts/build.sh") < cmd.index("web_node")
    assert "exec " in cmd                                            # web_node is PID 1: docker stop -> SIGTERM


def test_aiohttp_pinned_in_the_image():
    pin = re.search(r"aiohttp==([\d.]+)", (DOCKER / "Dockerfile").read_text())
    assert pin, "aiohttp not pinned in docker/Dockerfile"
    import aiohttp
    assert aiohttp.__version__ == pin.group(1)
