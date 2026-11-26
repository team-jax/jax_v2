from setuptools import setup

setup(
    name="jax_sim",
    version="0.1.0",
    packages=["jax_sim"],
    data_files=[
        ("share/ament_index/resource_index/packages", ["resource/jax_sim"]),
        ("share/jax_sim", ["package.xml"]),
        # cube placement range (models/deploy/SOURCE.md)
        ("share/jax_sim/deploy", ["../../models/deploy/reach_mask_v65.npz"]),
    ],
    install_requires=["setuptools"],
    zip_safe=True,
    tests_require=["pytest"],
    entry_points={"console_scripts": ["sim_node = jax_sim.sim_node:main"]},
)
