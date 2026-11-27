#!/usr/bin/env bash
# Create vcan0 (test container has NET_ADMIN), build, run colcon tests, print results.
# Extra args (e.g. --packages-select jax_can) go to both build and test.
set -eo pipefail
ip link show vcan0 >/dev/null 2>&1 || { ip link add dev vcan0 type vcan && ip link set up vcan0; }
# Zombie Fast DDS shared-memory files (owner gone) can hang a new participant forever; only those are removed.
source /opt/ros/jazzy/setup.bash
fastdds shm clean
"$(dirname "$0")/build.sh" "$@"
source /build/install/setup.bash
set -u
colcon --log-base /build/log test \
  --base-paths /ws/src \
  --build-base /build/build \
  --install-base /build/install \
  --test-result-base /build/test_results \
  --event-handlers console_direct+ \
  "$@"
colcon --log-base /build/log test-result --test-result-base /build/test_results --verbose
