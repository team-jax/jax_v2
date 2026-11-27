"""Installed data locations (share/jax_policy/deploy, share/jax_description/robot_v3)."""
import os


def default_deploy_dir() -> str:
    from ament_index_python.packages import get_package_share_directory
    return os.path.join(get_package_share_directory("jax_policy"), "deploy")


def default_urdf() -> str:
    from ament_index_python.packages import get_package_share_directory
    return os.path.join(get_package_share_directory("jax_description"), "robot_v3", "urdf", "JAXV3_Assembly.urdf")
