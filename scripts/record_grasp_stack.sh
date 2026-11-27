#!/usr/bin/env bash
# Demo videos of real /robot/grasp runs, headless (scripts/record_grasp.py does the recording and rendering).
# Inside the test container: create vcan0, build, start sim_node + the sim stack (jax_bringup sim.launch.py,
# vision_node included), record the tries, stop the stack, render the clips.
#
# From the repo root on the host (OUT is any host folder; it is mounted at /videos):
#   OUT=/home/bit/orca/workspaces/jax/_coord/videos
#   JAX_BUILD_VOLUME=jax_build_dds docker compose -f docker/compose.yaml run --rm -e ROS_DOMAIN_ID=88 \
#     -v "$OUT":/videos test scripts/record_grasp_stack.sh /videos/recordings /videos \
#     --cell=-0.295,0.27,0 --cell=-0.375,0.43,30 --tries 3
# Arguments: REC_DIR OUT_DIR, then `record_grasp.py record` options (--cell [name=]x,y,yaw in the document frame,
# --tries, --all-tries, --source, ...). Render options go in RENDER_ARGS (e.g. -e RENDER_ARGS="--azimuth 240").
# RENDER_ONLY=1 skips the stack and re-renders REC_DIR. Files are handed to the owner of the repo (/ws).
set -eo pipefail
REC=$1
OUT=$2
shift 2
here="$(cd "$(dirname "$0")" && pwd)"
owner="$(stat -c %u:%g /ws)"
mkdir -p "$REC/logs" "$OUT"
give_back() { chown -R "$owner" "$REC" "$OUT" 2>/dev/null || true; }
trap give_back EXIT

source /opt/ros/jazzy/setup.bash
"$here/build.sh" >"$REC/logs/build.log" 2>&1 || { tail -40 "$REC/logs/build.log"; exit 1; }
source /build/install/setup.bash

if [ "${RENDER_ONLY:-0}" != "1" ]; then
  # as scripts/test.sh
  ip link show vcan0 >/dev/null 2>&1 || { ip link add dev vcan0 type vcan && ip link set up vcan0; }
  fastdds shm clean
  export ROS_AUTOMATIC_DISCOVERY_RANGE=LOCALHOST   # container-local discovery (other lanes' test containers)
  cd /tmp
  pids=()
  stop_stack() {
    [ ${#pids[@]} -gt 0 ] || return 0
    kill -INT "${pids[@]}" 2>/dev/null || true
    for p in "${pids[@]}"; do
      for _ in $(seq 100); do kill -0 "$p" 2>/dev/null || break; sleep 0.1; done
      kill -9 "$p" 2>/dev/null || true
    done
    pids=()
  }
  trap 'stop_stack; give_back' EXIT
  # sim_node publishes the camera: shared-memory profile, as the compose sim service
  FASTRTPS_DEFAULT_PROFILES_FILE="$JAX_SHM_PROFILES_FILE" \
    ros2 run jax_sim sim_node --ros-args -p can_interface:=vcan0 >"$REC/logs/sim_node.log" 2>&1 &
  pids+=($!)
  sleep 8
  ros2 launch jax_bringup sim.launch.py >"$REC/logs/stack.log" 2>&1 &
  pids+=($!)
  # the recorder takes the colour frames too: shared-memory profile, as vision_node
  FASTRTPS_DEFAULT_PROFILES_FILE="$JAX_SHM_PROFILES_FILE" python3 "$here/record_grasp.py" record --out "$REC" "$@" \
    2>&1 | tee -a "$REC/logs/record.log"
  stop_stack
fi

# shellcheck disable=SC2086
python3 "$here/record_grasp.py" render "$REC" --out "$OUT" ${RENDER_ARGS:-} 2>&1 | tee -a "$REC/logs/render.log"
