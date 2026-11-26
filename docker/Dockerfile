# JAX v2 ROS 2 Jazzy runtime / dev image (docs/ARCHITECTURE.md §7)
FROM ros:jazzy-ros-base

RUN apt-get update && apt-get install -y --no-install-recommends \
        iproute2 \
        can-utils \
        python3-can \
        python3-pytest \
        ros-jazzy-ament-cmake-gtest \
        ros-jazzy-ament-cmake-pytest \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /ws
