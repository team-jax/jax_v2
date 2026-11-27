"""sim.launch.py uses vcan0, robot.launch.py uses can0; both bring up can_node + the robot model."""
import importlib.util
import os

import pytest
from launch.actions import IncludeLaunchDescription

LAUNCH = os.path.join(os.path.dirname(__file__), "..", "launch")


def load(name):
    spec = importlib.util.spec_from_file_location(name, os.path.join(LAUNCH, name))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod.generate_launch_description()


def executables(ld):
    """Executables of the Node actions inside an (unperformed) LaunchDescription and its includes."""
    from launch_ros.actions import Node
    out = []
    for e in ld.entities:
        if isinstance(e, IncludeLaunchDescription):
            out += executables(e.launch_description_source.try_get_launch_description_without_context())
        elif isinstance(e, Node):
            out.append(e.node_executable)
    return out


@pytest.mark.parametrize("name,iface", [("sim.launch.py", "vcan0"), ("robot.launch.py", "can0")])
def test_includes_can_node_and_description(name, iface):
    ld = load(name)
    assert sorted(executables(ld)) == ["ak45_node", "can_node", "finger_node", "init_service", "joint_state_merger",
                                       "robot_service", "robot_state_publisher", "rviz2", "servo_node", "vision_node"]
    can_args = [dict(e.launch_arguments) for e in ld.entities if isinstance(e, IncludeLaunchDescription)]
    assert {"can_interface": iface} in can_args


@pytest.mark.parametrize("name", ["sim.launch.py", "robot.launch.py"])
def test_rviz_only_on_request(name):
    from launch.actions import DeclareLaunchArgument
    from launch.conditions import IfCondition
    from launch_ros.actions import Node
    ld = load(name)
    args = {e.name: e.default_value for e in ld.entities if isinstance(e, DeclareLaunchArgument)}
    assert "rviz" in args
    assert "".join(s.text for s in args["rviz"]) == "false"
    rviz = [e for e in ld.entities if isinstance(e, Node) and e.node_executable == "rviz2"]
    assert len(rviz) == 1 and isinstance(rviz[0].condition, IfCondition)


def test_rviz_config():
    import yaml
    with open(os.path.join(os.path.dirname(__file__), "..", "rviz", "jax.rviz")) as f:
        cfg = yaml.safe_load(f)
    vm = cfg["Visualization Manager"]
    assert vm["Global Options"]["Fixed Frame"] == "base_link"
    displays = {(d["Class"], (d.get("Topic") or {}).get("Value")) for d in vm["Displays"]}
    classes = {c for c, _ in displays}
    assert {"rviz_default_plugins/RobotModel", "rviz_default_plugins/TF"} <= classes
    assert ("rviz_default_plugins/Image", "/camera/camera/color/image_raw") in displays
    assert ("rviz_default_plugins/Marker", "/robot/cube_marker") in displays
    robot = next(d for d in vm["Displays"] if d["Class"] == "rviz_default_plugins/RobotModel")
    assert robot["Description Source"] == "Topic" and robot["Description Topic"]["Value"] == "/robot_description"
