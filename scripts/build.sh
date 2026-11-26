#!/usr/bin/env bash
# Build the workspace inside the container. Artifacts go to /build (docker volume).
set -eo pipefail
source /opt/ros/jazzy/setup.bash
set -u
colcon --log-base /build/log build \
  --base-paths /ws/src \
  --build-base /build/build \
  --install-base /build/install \
  --cmake-args -DCMAKE_BUILD_TYPE=RelWithDebInfo \
  "$@"
