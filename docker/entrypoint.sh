#!/bin/bash
# Entrypoint of the dev and sim containers (docker/compose.yaml): ROS environment, then remove Fast DDS shared-memory
# files whose owner is gone (killed containers leave them; a new participant then hung forever in
# SharedMemTransport::OpenInputChannel, 2026-11-27). `fastdds shm clean` removes only such zombie files, never
# those of running participants, so it is safe while the other container runs. Then the command (default: bash).
set -e
source "/opt/ros/$ROS_DISTRO/setup.bash" --
fastdds shm clean || echo "entrypoint: fastdds shm clean failed, continuing" >&2
exec "${@:-bash}"
