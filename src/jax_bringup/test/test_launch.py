"""sim.launch.py uses vcan0, robot.launch.py uses can0; both bring up can_node + the robot model; robot.launch.py also
the RealSense D415 driver; camera.launch.py the driver, the robot model and vision_node alone (no camera needed: the
LaunchDescription is only inspected)."""
import importlib.util
import os

import pytest
from launch import LaunchContext
from launch.actions import DeclareLaunchArgument, IncludeLaunchDescription
from launch.utilities import normalize_to_list_of_substitutions, perform_substitutions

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


STACK = ["ak45_node", "can_node", "finger_node", "init_service", "joint_state_merger", "robot_service",
         "robot_state_publisher", "rviz2", "servo_node", "vision_node"]


def context(ld, **args):
    """A LaunchContext with the launch arguments' defaults (and `args` given as on the command line)."""
    ctx = LaunchContext()
    ctx.launch_configurations.update(args)
    for e in ld.entities:
        if isinstance(e, DeclareLaunchArgument):
            e.visit(ctx)
    return ctx


def include_args(ld, ctx):
    """[{arg: value}] of each IncludeLaunchDescription, substitutions performed."""
    def text(v):
        return perform_substitutions(ctx, normalize_to_list_of_substitutions(v))
    return [{text(k): text(v) for k, v in e.launch_arguments}
            for e in ld.entities if isinstance(e, IncludeLaunchDescription)]


def realsense(ld):
    from launch_ros.actions import Node
    nodes = [e for e in ld.entities if isinstance(e, Node) and e.node_package == "realsense2_camera"]
    assert len(nodes) == 1
    return nodes[0]


def realsense_params(ld, **args):
    from launch_ros.utilities import evaluate_parameters
    params = {}
    for d in evaluate_parameters(context(ld, **args), realsense(ld)._Node__parameters):   # no public accessor
        params.update(d)
    return params


@pytest.mark.parametrize("name,iface,extra", [("sim.launch.py", "vcan0", []),
                                              ("robot.launch.py", "can0", ["realsense2_camera_node"])])
def test_includes_can_node_and_description(name, iface, extra):
    ld = load(name)
    assert sorted(executables(ld)) == sorted(STACK + extra)
    assert {"can_interface": iface} in include_args(ld, context(ld))


def test_robot_can_interface_arg():
    ld = load("robot.launch.py")
    assert {"can_interface": "vcan0"} in include_args(ld, context(ld, can_interface="vcan0"))


@pytest.mark.parametrize("name", ["sim.launch.py", "robot.launch.py", "camera.launch.py"])
def test_xacro_args_reach_the_description(name, monkeypatch):
    """The camera mount: launch arg xacro_args (default env JAX_XACRO_ARGS) goes to description.launch.py."""
    monkeypatch.setenv("JAX_XACRO_ARGS", "camera_mount:=holder camera_pitch_deg:=60")
    ld = load(name)
    assert {"xacro_args": "camera_mount:=holder camera_pitch_deg:=60"} in include_args(ld, context(ld))
    monkeypatch.delenv("JAX_XACRO_ARGS")
    assert {"xacro_args": ""} in include_args(ld, context(ld))


def test_realsense_driver():
    """The D415 driver: the simulator's topics (/camera/camera/...), depth aligned to colour, no TF of its own (the
    URDF owns the frames, which carry the driver's names), 848x480x30 unless color_profile says otherwise."""
    ld = load("robot.launch.py")
    node = realsense(ld)
    assert node.node_executable == "realsense2_camera_node"
    ctx = context(ld)
    node._perform_substitutions(ctx)                                    # expands the namespace / name
    assert node.expanded_node_namespace == "/camera" and node.node_name == "/camera/camera"
    p = realsense_params(ld)
    assert p["align_depth.enable"] is True and p["publish_tf"] is False
    assert p["enable_color"] is True and p["enable_depth"] is True
    assert p["rgb_camera.color_profile"] == "848,480,30" and p["depth_module.depth_profile"] == "848,480,30"
    assert realsense_params(ld, color_profile="1280,720,30")["rgb_camera.color_profile"] == "1280,720,30"
    # frame ids <camera_name>_<stream>_optical_frame (realsense2_camera 4.x, tf_prefix unset) = the URDF's frames
    assert p["camera_name"] == "camera" and "tf_prefix" not in p and "base_frame_id" not in p
    import xml.etree.ElementTree as ET
    import xacro
    from ament_index_python.packages import get_package_share_directory
    urdf = xacro.process_file(os.path.join(get_package_share_directory("jax_description"), "urdf", "jax.urdf.xacro"))
    links = {link.get("name") for link in ET.fromstring(urdf.toxml()).iter("link")}
    assert {"camera_link", "camera_color_optical_frame", "camera_depth_optical_frame"} <= links


def test_camera_launch_has_nothing_on_can():
    """camera.launch.py: the driver, TF and vision_node; no can_node, device node, init or robot service."""
    ld = load("camera.launch.py")
    assert sorted(executables(ld)) == ["realsense2_camera_node", "robot_state_publisher", "vision_node"]


def test_both_launches_start_the_same_driver(monkeypatch):
    monkeypatch.setenv("JAX_SHM_PROFILES_FILE", "/some/fastdds_shm.xml")
    robot, cam = load("robot.launch.py"), load("camera.launch.py")
    assert realsense_params(robot) == realsense_params(cam)
    for args in ({"color_profile": "640,480,30"}, {"depth_profile": "640,480,30"}):
        assert realsense_params(robot, **args) == realsense_params(cam, **args)
    assert realsense_params(cam, depth_profile="640,480,30")["depth_module.depth_profile"] == "640,480,30"
    for ld in (robot, cam):
        node = realsense(ld)
        node._perform_substitutions(context(ld))
        assert node.node_name == "/camera/camera"
        assert [perform_substitutions(context(ld), v) for k, v in node.additional_env] == ["/some/fastdds_shm.xml"]
    assert realsense(cam).condition is None


def vision_params(**args):
    from launch_ros.utilities import evaluate_parameters
    from ament_index_python.packages import get_package_share_directory
    path = os.path.join(get_package_share_directory("jax_vision"), "launch", "vision.launch.py")
    spec = importlib.util.spec_from_file_location("vision_launch", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    ld = mod.generate_launch_description()
    node = [e for e in ld.entities if getattr(e, "node_executable", None) == "vision_node"][0]
    out = {}
    for d in evaluate_parameters(context(ld, **args), node._Node__parameters):
        out.update(d)
    return out


def test_marker_arguments_reach_vision_node():
    from jax_vision.detect import MarkerSpec
    ld = load("camera.launch.py")
    default = {"marker_id": str(MarkerSpec.marker_id), "marker_dictionary": MarkerSpec.dictionary}
    assert default in include_args(ld, context(ld))
    assert dict(default, marker_id="1") in include_args(ld, context(ld, marker_id="1"))
    assert vision_params() == {"marker_id": 0, "marker_dictionary": "DICT_4X4_50"}     # the node's own defaults
    assert vision_params(marker_id="1", marker_dictionary="DICT_5X5_50") == {"marker_id": 1,
                                                                              "marker_dictionary": "DICT_5X5_50"}


def test_realsense_parameter_names_are_the_drivers():
    """Every parameter given to the driver is one the installed realsense2_camera's own rs_launch.py declares (the
    names changed between driver versions; a misspelt one would be ignored without a word)."""
    import ast
    from ament_index_python.packages import PackageNotFoundError, get_package_share_directory
    try:
        share = get_package_share_directory("realsense2_camera")
    except PackageNotFoundError:
        pytest.skip("realsense2_camera not installed (docker/Dockerfile installs it)")
    with open(os.path.join(share, "launch", "rs_launch.py")) as f:
        tree = ast.parse(f.read())
    known = {n.value for n in ast.walk(tree) if isinstance(n, ast.Dict)
             for k, n in zip(n.keys, n.values) if isinstance(k, ast.Constant) and k.value == "name"
             and isinstance(n, ast.Constant)}
    assert {"camera_name", "align_depth.enable", "publish_tf"} <= known      # the parse found the table
    assert set(realsense_params(load("robot.launch.py"))) <= known


def test_camera_off_by_argument():
    from launch.conditions import IfCondition
    ld = load("robot.launch.py")
    cond = realsense(ld).condition
    assert isinstance(cond, IfCondition)
    assert cond.evaluate(context(ld)) is True
    assert cond.evaluate(context(ld, camera="false")) is False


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
