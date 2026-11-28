import os

from setuptools import setup


def static_files():
    """jax_web/static/** -> share/jax_web/static/** (web_node serves them from the share directory)."""
    out = []
    for root, _, files in os.walk(os.path.join("jax_web", "static")):
        if files:
            dest = os.path.join("share", "jax_web", os.path.relpath(root, "jax_web"))
            out.append((dest, [os.path.join(root, f) for f in sorted(files)]))
    return out


setup(
    name="jax_web",
    version="0.1.0",
    packages=["jax_web"],
    data_files=[
        ("share/ament_index/resource_index/packages", ["resource/jax_web"]),
        ("share/jax_web", ["package.xml"]),
    ] + static_files(),
    install_requires=["setuptools"],
    zip_safe=True,
    tests_require=["pytest"],
    entry_points={"console_scripts": [
        "web_node = jax_web.web_node:main",
    ]},
)
