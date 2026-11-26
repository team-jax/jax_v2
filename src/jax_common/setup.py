from setuptools import setup

setup(
    name="jax_common",
    version="0.1.0",
    packages=["jax_common"],
    data_files=[
        ("share/ament_index/resource_index/packages", ["resource/jax_common"]),
        ("share/jax_common", ["package.xml"]),
        ("share/jax_common/config", ["config/joints.yaml"]),
    ],
    install_requires=["setuptools"],
    zip_safe=True,
    tests_require=["pytest"],
)
