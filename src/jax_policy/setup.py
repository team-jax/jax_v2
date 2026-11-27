import glob

from setuptools import setup

DEPLOY = "../../models/deploy/"
# models/deploy/SOURCE.md: lookup tables (.npz), policy (.onnx + meta), golden check, handover example
DATA = sorted(glob.glob(DEPLOY + "*.npz") + glob.glob(DEPLOY + "*.onnx") + glob.glob(DEPLOY + "*.json"))

setup(
    name="jax_policy",
    version="0.1.0",
    packages=["jax_policy"],
    data_files=[
        ("share/ament_index/resource_index/packages", ["resource/jax_policy"]),
        ("share/jax_policy", ["package.xml"]),
        ("share/jax_policy/deploy", DATA),
    ],
    install_requires=["setuptools"],
    zip_safe=True,
    tests_require=["pytest"],
)
