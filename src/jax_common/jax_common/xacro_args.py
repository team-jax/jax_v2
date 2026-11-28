"""The camera mount as one setting for the whole stack: env JAX_XACRO_ARGS (docs/ARCHITECTURE.md §5.3).

The value holds jax_description's jax.urdf.xacro arguments, "k:=v k2:=v2". A value runs to the next `name:=`, so it
may hold spaces ("camera_xyz:=0.1 -0.2 1.3"); surrounding quotes are dropped. Every reader of the model takes it
from here, so they cannot disagree:
- jax_description description.launch.py: robot_state_publisher (TF for vision_node, RViz); launch arg xacro_args,
  default this env;
- jax_sim sim_node: the rendered camera and the holder (its camera parameters, when set, go on top);
- jax_web web_node: /robot.urdf for the browser's 3D view.
docker/compose.yaml passes the env to the dev, robot, sim and web services. The mount only moves frames: on the
real robot the intrinsics come from the RealSense driver's camera_info.
"""
import os
import re

ENV = "JAX_XACRO_ARGS"
# the arguments jax.urdf.xacro declares (jax_description test_description checks the two lists agree)
ARGS = ("camera_mount", "camera_pitch_deg", "camera_parent", "camera_xyz", "camera_rpy")
_ARG = re.compile(r"(\w+):=(.*?)(?=\s+\w+:=|\s*$)", re.S)


def parse(text):
    """"k:=v k2:=v2" -> {k: v, k2: v2}; "" -> {} (the model's defaults).

    ValueError for text that is not `name:=value ...` or names an argument the model does not have: a typo would
    otherwise give the defaults without a word, and the camera frames would silently be the wrong ones."""
    text = (text or "").strip()
    if not text:
        return {}
    if not re.match(r"\w+:=", text):
        raise ValueError(f"{ENV} must be 'name:=value name2:=value2 ...', got {text!r}")
    args = {k: v.strip().strip("'\"") for k, v in _ARG.findall(text)}
    unknown = sorted(set(args) - set(ARGS))
    if unknown:
        raise ValueError(f"{ENV}: jax.urdf.xacro has no argument {', '.join(unknown)} (it has {', '.join(ARGS)})")
    return args


def from_env(environ=None):
    """The stack's camera mount: parse(environ[JAX_XACRO_ARGS]) (os.environ by default; unset = defaults)."""
    return parse((os.environ if environ is None else environ).get(ENV, ""))
