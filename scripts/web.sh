#!/usr/bin/env bash
# web_node 를 명령 하나로 (이 PC 네이티브, install/ 이 빌드된 뒤). 그다음은 전부 웹에서:
#   http://localhost:8080 → 제어 탭 → can0 올리기 → 스택 켜기 → Init
#
#   scripts/web.sh                    켜기 (Ctrl-C 로 끔; 웹에서 켠 스택은 계속 돎 — 끄면 팔이 떨어지므로)
#   scripts/web.sh --autostart on     로그인하면 자동으로 켜짐 (~/.config/autostart/jax-web.desktop)
#   scripts/web.sh --autostart off    자동 켜기 끔
#   scripts/web.sh --ros-args -p port:=8081    web_node 인자는 그대로 넘김
#
# 환경: ROS Jazzy + install/setup.bash + venv(~/.venvs/jax_v2, 있으면; JAX_VENV 로 바꿈) + Fast DDS SHM 프로파일
# (web_node 는 카메라 영상을 받음; 웹에서 켠 스택은 web_node 가 UDP 로 바꿔 띄움, ARCHITECTURE §7.1).
# ROS_DOMAIN_ID·JAX_XACRO_ARGS 는 부른 셸의 것을 그대로 씀. 자동 켜기는 ~/.config/jax/web.env 가 있으면 그것을 읽음
# (예: export JAX_XACRO_ARGS="camera_mount:=holder camera_pitch_deg:=55").
REPO=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
LOG_DIR="${ROS_HOME:-$HOME/.ros}/jax_web"
DESKTOP="$HOME/.config/autostart/jax-web.desktop"
ENV_FILE="$HOME/.config/jax/web.env"

if [ "$1" = "--autostart" ]; then
  case "$2" in
    on)
      mkdir -p "$(dirname "$DESKTOP")"
      cat > "$DESKTOP" <<EOF
[Desktop Entry]
Type=Application
Name=JAX web
Comment=jax_web web_node (http://localhost:8080), log $LOG_DIR/web.log
Exec=/bin/bash -c 'mkdir -p "$LOG_DIR"; exec "$REPO/scripts/web.sh" >> "$LOG_DIR/web.log" 2>&1'
Terminal=false
X-GNOME-Autostart-enabled=true
EOF
      echo "자동 켜기 켬: $DESKTOP (다음 로그인부터; 로그 $LOG_DIR/web.log)"
      exit 0 ;;
    off)
      rm -f "$DESKTOP"
      echo "자동 켜기 끔"
      exit 0 ;;
    *) echo "사용: $0 --autostart on|off" >&2; exit 2 ;;
  esac
fi

# already running: say where, do not start a second one (it would fail: address already in use)
if [ $# -eq 0 ] && pid=$(pgrep -u "$(id -u)" -f "lib/jax_web/web_node" | head -1) && [ -n "$pid" ]; then
  echo "web_node 가 이미 켜져 있음 (pid $pid): http://localhost:8080"
  exit 0
fi

[ -f "$ENV_FILE" ] && . "$ENV_FILE"
. /opt/ros/jazzy/setup.bash
if [ ! -f "$REPO/install/setup.bash" ]; then
  echo "$REPO/install 이 없음: 먼저 빌드 (cd $REPO && colcon build)" >&2
  exit 1
fi
. "$REPO/install/setup.bash"
VENV="${JAX_VENV:-$HOME/.venvs/jax_v2}"
for d in "$VENV"/lib/python3*/site-packages; do
  [ -d "$d" ] && export PYTHONPATH="${PYTHONPATH:+$PYTHONPATH:}$d"
done
export FASTRTPS_DEFAULT_PROFILES_FILE="$REPO/docker/fastdds_shm.xml"
export JAX_PRESET="${JAX_PRESET:-$REPO/preset.json}"   # servo zeros of this robot (saved from the page, read by the stack)
echo "web_node 시작 (ROS_DOMAIN_ID=${ROS_DOMAIN_ID:-0}; 주소는 아래 'web_node on ...' 줄, 기본 http://localhost:8080)"
exec ros2 run jax_web web_node "$@"
