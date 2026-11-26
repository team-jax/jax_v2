from setuptools import setup

setup(
    name="jax_sim",
    version="0.1.0",
    packages=["jax_sim"],
    data_files=[
        ("share/ament_index/resource_index/packages", ["resource/jax_sim"]),
        ("share/jax_sim", ["package.xml"]),
    ],
    install_requires=["setuptools"],
    zip_safe=True,
    tests_require=["pytest"],
)
