from setuptools import setup

setup(
    name="jax_bringup",
    version="0.1.0",
    packages=["jax_bringup"],
    data_files=[
        ("share/ament_index/resource_index/packages", ["resource/jax_bringup"]),
        ("share/jax_bringup", ["package.xml"]),
        ("share/jax_bringup/launch", ["launch/sim.launch.py", "launch/robot.launch.py", "launch/camera.launch.py"]),
        ("share/jax_bringup/rviz", ["rviz/jax.rviz"]),
    ],
    install_requires=["setuptools"],
    zip_safe=True,
    tests_require=["pytest"],
)
