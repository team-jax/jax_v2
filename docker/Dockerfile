# JAX v2 ROS 2 Jazzy runtime / dev image (docs/ARCHITECTURE.md §7)
# RealSense D415 (2026-11-28): realsense2_camera (driver node, robot.launch.py) + librealsense2 from the ROS apt repo;
# that librealsense2 uses the kernel's V4L2 backend (compose robot service: /dev/video* and /dev/bus/usb).
FROM ros:jazzy-ros-base

RUN apt-get update && apt-get install -y --no-install-recommends \
        iproute2 \
        can-utils \
        python3-can \
        python3-pytest \
        ros-jazzy-ament-cmake-gtest \
        ros-jazzy-ament-cmake-pytest \
        ros-jazzy-xacro \
        ros-jazzy-realsense2-description \
        ros-jazzy-realsense2-camera \
        ros-jazzy-librealsense2 \
        ros-jazzy-robot-state-publisher \
        ros-jazzy-urdfdom-py \
        ros-jazzy-pinocchio \
        ros-jazzy-rviz2 \
        ros-jazzy-rqt-image-view \
        python3-pip \
        python3-opencv \
        libegl1 \
        libegl-mesa0 \
        libgl1 \
        libgles2 \
        libglfw3 \
    && rm -rf /var/lib/apt/lists/*

# Simulator (src/jax_sim), policy runtime (src/jax_policy: onnxruntime, 2026-11-27) and the web dashboard's server
# (src/jax_web: aiohttp, 2026-11-28). Versions pinned.
RUN pip install --no-cache-dir --break-system-packages \
        mujoco==4.0.1 \
        trimesh==5.2.2 \
        pycollada==0.9.3 \
        onnxruntime==1.20.1 \
        aiohttp==3.10.10
# Headless rendering by default; the sim service switches to glfw for the viewer window.
ENV MUJOCO_GL=egl
# NVIDIA EGL for MuJoCo / RViz when the container runs with --gpus (nvidia-container-toolkit injects
# libEGL_nvidia.so.0 but not this glvnd vendor file). Without a GPU glvnd falls back to Mesa.
RUN mkdir -p /usr/share/glvnd/egl_vendor.d && \
    printf '{"file_format_version": "1.0.0", "ICD": {"library_path": "libEGL_nvidia.so.0"}}\n' \
      > /usr/share/glvnd/egl_vendor.d/10_nvidia.json

WORKDIR /ws
