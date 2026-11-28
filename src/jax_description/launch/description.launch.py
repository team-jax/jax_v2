"""robot_state_publisher with the JAX model (robot_v3 + RealSense D415).

Launch arg xacro_args: jax.urdf.xacro arguments "k:=v k2:=v2" (the camera mount). Default: env JAX_XACRO_ARGS, the
stack's one camera-mount setting, which sim_node and web_node read too (jax_common.xacro_args). Give the argument on
the command line only for a one-off look: then the simulator and the web view still follow the env."""
import os

import xacro
from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, LogInfo
from launch.substitution import Substitution
from launch.substitutions import EnvironmentVariable, LaunchConfiguration
from launch_ros.actions import Node
from launch_ros.parameter_descriptions import ParameterValue

from jax_common import xacro_args

XACRO = os.path.join(get_package_share_directory("jax_description"), "urdf", "jax.urdf.xacro")


class RobotDescription(Substitution):
    """The URDF of jax.urdf.xacro with the arguments `args` (a substitution giving "k:=v ..."), built at launch time.
    Bad arguments stop the launch with xacro's / jax_common.xacro_args' message."""

    def __init__(self, args):
        super().__init__()
        self.args = args

    def describe(self):
        return f"xacro {XACRO} {self.args.describe()}"

    def perform(self, context):
        return xacro.process_file(XACRO, mappings=xacro_args.parse(self.args.perform(context))).toxml()


def generate_launch_description():
    args = LaunchConfiguration("xacro_args")
    return LaunchDescription([
        DeclareLaunchArgument("xacro_args", default_value=EnvironmentVariable(xacro_args.ENV, default_value=""),
                              description="jax.urdf.xacro arguments 'k:=v k2:=v2' (camera mount); "
                                          "default env JAX_XACRO_ARGS, empty = the model's defaults"),
        LogInfo(msg=["robot_description: jax.urdf.xacro arguments '", args, "'"]),
        Node(package="robot_state_publisher", executable="robot_state_publisher", output="screen",
             parameters=[{"robot_description": ParameterValue(RobotDescription(args), value_type=str)}]),
    ])
