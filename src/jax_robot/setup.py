from setuptools import setup

setup(
    name="jax_robot",
    version="0.1.0",
    packages=["jax_robot"],
    data_files=[
        ("share/ament_index/resource_index/packages", ["resource/jax_robot"]),
        ("share/jax_robot", ["package.xml"]),
    ],
    install_requires=["setuptools"],
    zip_safe=True,
    tests_require=["pytest"],
    entry_points={"console_scripts": [
        "init_service = jax_robot.init_service:main",
        "robot_service = jax_robot.robot_service:main",
        "joint_state_merger = jax_robot.joint_state_merger:main",
    ]},
)
