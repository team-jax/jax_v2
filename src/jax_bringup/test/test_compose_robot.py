"""docker/compose.yaml for the real robot: the robot service (dev + the RealSense D415's devices, only on request) and
the camera mount JAX_XACRO_ARGS reaching every container that reads the model."""
from pathlib import Path

import yaml

COMPOSE = Path(__file__).resolve().parents[3] / "docker" / "compose.yaml"


def services():
    with open(COMPOSE) as f:
        return yaml.safe_load(f)["services"]


def env_of(service):
    return dict(e.split("=", 1) for e in services()[service].get("environment", []))


def test_camera_mount_env_reaches_every_reader():
    """dev (robot_state_publisher; robot extends it), sim (sim_node), web (web_node): the host's JAX_XACRO_ARGS."""
    for name in ("dev", "sim", "web"):
        assert env_of(name).get("JAX_XACRO_ARGS") == "${JAX_XACRO_ARGS:-}", name


def test_robot_service_is_dev_plus_the_camera():
    s = services()
    robot = s["robot"]
    assert robot["extends"] == "dev" or robot["extends"] == {"service": "dev"}
    assert robot["profiles"] == ["robot"]                     # a bare `up` / the sim workflow never starts it
    assert "/dev:/dev" in robot["volumes"]
    assert set(robot["device_cgroup_rules"]) == {"c 81:* rmw", "c 189:* rmw"}   # video4linux + USB only
    assert not robot.get("privileged")
    for name in ("dev", "sim", "web", "test"):                # the sim workflow's containers get no host devices
        assert "device_cgroup_rules" not in s[name] and not s[name].get("privileged"), name
        assert not any(str(v).startswith("/dev") for v in s[name].get("volumes", [])), name
