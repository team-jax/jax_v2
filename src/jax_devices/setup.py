from setuptools import setup

setup(
    name="jax_devices",
    version="0.1.0",
    packages=["jax_devices"],
    data_files=[
        ("share/ament_index/resource_index/packages", ["resource/jax_devices"]),
        ("share/jax_devices", ["package.xml"]),
    ],
    install_requires=["setuptools"],
    zip_safe=True,
    tests_require=["pytest"],
    entry_points={"console_scripts": [
        "ak45_node = jax_devices.device_node:main_ak45",
        "finger_node = jax_devices.device_node:main_finger",
        "servo_node = jax_devices.device_node:main_servo",
    ]},
)
