#!/bin/bash
# Everything in one container (compose.yaml at the repository root): run.sh sim | real | camera_check.
set -e
MODE=${1:?sim or real}
export PYTHONDONTWRITEBYTECODE=1
UDP=/ws/docker/fastdds_udp.xml SHM=/ws/docker/fastdds_shm.xml      # why two: docs/ARCHITECTURE.md §7.1
export JAX_SHM_PROFILES_FILE=$SHM FASTRTPS_DEFAULT_PROFILES_FILE=$UDP
source /opt/ros/jazzy/setup.bash
echo "[jax] 빌드 (처음 한 번 1~2분) ..."
scripts/build.sh > /build/build.log 2>&1 || { tail -40 /build/build.log; echo "[jax] 빌드 실패: 위 내용"; exit 1; }
source /build/install/setup.bash
fastdds shm clean > /dev/null 2>&1 || true
WEB=/build/install/jax_web/lib/jax_web/web_node
LOG=/build/logs; mkdir -p $LOG

if [ "$MODE" = sim ]; then
  ip link show vcan0 > /dev/null 2>&1 || ip link add dev vcan0 type vcan ||
    { echo "[jax] vcan 을 만들 수 없음: 호스트에서  sudo modprobe vcan  을 한 번 실행하고 다시"; exit 1; }
  ip link set vcan0 txqueuelen 1000 up
  D=$(python3 -c "print(float('${TABLE_CM:-47.25}') / 100)")
  unset JAX_PRESET
  W=false                                               # the MuJoCo window, when the host has a screen
  if [ "${VIEWER:-0}" != 0 ] && [ -n "$DISPLAY" ]; then
    W=true
    # the host's X cookie names the host: make it match any (family 0xffff), or X refuses this container
    python3 - <<'PY' && export XAUTHORITY=/tmp/.xauth || true
import struct
d, i, out = open("/xauth", "rb").read(), 0, b""
while i < len(d):
    i += 2
    rec = []
    for _ in range(4):
        n = struct.unpack(">H", d[i:i + 2])[0]; rec.append(d[i + 2:i + 2 + n]); i += 2 + n
    out += b"\xff\xff" + b"".join(struct.pack(">H", len(r)) + r for r in rec)
open("/tmp/.xauth", "wb").write(out)
raise SystemExit(0 if out else 1)
PY
  fi
  (cd /tmp; FASTRTPS_DEFAULT_PROFILES_FILE=$SHM MUJOCO_GL=egl LP_NUM_THREADS=${LP_NUM_THREADS:-2} exec nice -n 5 ros2 run jax_sim sim_node --ros-args \
     -p can_interface:=vcan0 -p table_d_m:=$D -p render_hz:=${RENDER_HZ:-8}.0 -p viewer:=$W -p visible_cube:=true > $LOG/sim.log 2>&1) &
  ros2 launch jax_bringup sim.launch.py > $LOG/stack.log 2>&1 &
  echo "[jax] 시뮬 (책상 ${TABLE_CM:-47.25} cm). 잠시 뒤 http://localhost:${HOST_PORT:-8080}"
  FASTRTPS_DEFAULT_PROFILES_FILE=$SHM exec $WEB --ros-args -p manage_stack:=false
fi

if [ "$MODE" = camera_check ]; then                    # camera only, nothing on CAN; its own ROS domain
  export ROS_DOMAIN_ID=94; O=/ws/camera_check; mkdir -p $O; set -m
  ros2 launch jax_bringup camera.launch.py marker_id:=${JAX_MARKER_ID:-0} > $O/launch.log 2>&1 & L=$!
  for i in $(seq 1 40); do grep -q "RealSense Node Is Up" $O/launch.log && break; sleep 0.5; done; sleep 2
  FASTRTPS_DEFAULT_PROFILES_FILE=$SHM ros2 run jax_vision camera_check --out $O --png --marker-id ${JAX_MARKER_ID:-0} || true
  kill -INT $L; sleep 3; chown -R --reference=/ws/README.md $O; exit 0
fi

chown --reference=/ws/README.md /ws/preset.json /ws/preset.json.bak 2> /dev/null || true   # saved as root by the page
if ip link show can0 > /dev/null 2>&1; then
  ip link set can0 down
  ip link set can0 type can bitrate 1000000 ${CAN_SAMPLE_POINT:+sample-point $CAN_SAMPLE_POINT} listen-only off
  ip link set can0 txqueuelen 1000 up
  echo "[jax] can0 켬: $(ip -details link show can0 | grep -o 'bitrate.*')"
else
  echo "[jax] can0 없음: USB-CAN 을 꽂고 웹 제어 탭에서 'can0 올리기' → '다시 켜기'"
fi
echo "[jax] 실물. 잠시 뒤 http://localhost:${WEB_PORT:-8080}  (Init 을 누르기 전에는 모터가 움직이지 않음)"
FASTRTPS_DEFAULT_PROFILES_FILE=$SHM exec $WEB --ros-args -p host:=${WEB_HOST:-127.0.0.1} -p port:=${WEB_PORT:-8080} \
  -p stack_camera:=${CAMERA:-true} -p stack_autostart:=true
