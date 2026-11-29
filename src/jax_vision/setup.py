from setuptools import setup

setup(
    name="jax_vision",
    version="0.1.0",
    packages=["jax_vision"],
    data_files=[
        ("share/ament_index/resource_index/packages", ["resource/jax_vision"]),
        ("share/jax_vision", ["package.xml"]),
        ("share/jax_vision/launch", ["launch/vision.launch.py"]),
    ],
    install_requires=["setuptools"],
    zip_safe=True,
    tests_require=["pytest"],
    entry_points={"console_scripts": ["vision_node = jax_vision.vision_node:main",
                                      "camera_check = jax_vision.camera_check:main"]},
)
