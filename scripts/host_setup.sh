#!/usr/bin/env bash
# Host prerequisites for the JAX v2 stack (docs/SETUP.md §1-5): check only, never changes the host.
# Every missing piece is reported with the exact command to fix it; commands that need root are PRINTED, never run
# (no sudo here). Safe to run any number of times.
#   scripts/host_setup.sh            run the checks; exit 0 when everything required is there, 1 otherwise
#   scripts/host_setup.sh --unit     print the systemd unit that recreates vcan0 at boot (docs/SETUP.md §3)
set -u

UNIT_NAME=jax-vcan0.service

print_unit() {
  cat <<'EOF'
[Unit]
Description=JAX simulator virtual CAN interface vcan0
After=network-pre.target

[Service]
Type=oneshot
RemainAfterExit=yes
ExecStartPre=/usr/sbin/modprobe vcan
ExecStart=/bin/sh -c 'ip link show vcan0 >/dev/null 2>&1 || ip link add dev vcan0 type vcan'
ExecStart=/usr/sbin/ip link set vcan0 txqueuelen 1000 up
ExecStop=/usr/sbin/ip link delete vcan0

[Install]
WantedBy=multi-user.target
EOF
}

case "${1:-}" in
  --unit) print_unit; exit 0 ;;
  "") ;;
  -h|--help) sed -n '2,6p' "$0"; exit 0 ;;
  *) echo "usage: $0 [--unit]" >&2; exit 2 ;;
esac

fail=0                    # a required check failed
todo=()                   # commands for the user, in order
ok()   { printf '  [ok]      %s\n' "$*"; }
warn() { printf '  [warn]    %s\n' "$*"; }
miss() { printf '  [missing] %s\n' "$*"; fail=1; }
need() { local c; for c in "$@"; do [[ " ${todo[*]-} " == *" $c "* ]] || todo+=("$c"); done; }
have() { command -v "$1" >/dev/null 2>&1; }

echo "JAX v2 host check ($(. /etc/os-release 2>/dev/null && echo "$PRETTY_NAME"), kernel $(uname -r))"

echo "1. Docker + compose v2"
if ! have docker; then
  miss "docker is not installed"
  need "sudo apt update && sudo apt install -y docker.io docker-compose-v2" \
       "sudo usermod -aG docker \$USER   # then log out and in"
elif ! docker info >/dev/null 2>&1; then
  if id -nG | tr ' ' '\n' | grep -qx docker; then
    miss "docker daemon not reachable (is it running?)"
    need "sudo systemctl enable --now docker"
  else
    miss "user $USER cannot use docker without sudo (not in group docker)"
    need "sudo usermod -aG docker \$USER   # then log out and in"
  fi
else
  ok "docker $(docker version --format '{{.Server.Version}}' 2>/dev/null)"
fi
if have docker && docker compose version >/dev/null 2>&1; then
  ok "$(docker compose version 2>/dev/null | head -1)"
else
  miss "docker compose v2 plugin (docker compose, no hyphen)"
  need "sudo apt install -y docker-compose-v2"
fi

echo "2. NVIDIA driver + nvidia-container-toolkit"
if have nvidia-smi && nvidia-smi -L >/dev/null 2>&1; then
  ok "$(nvidia-smi --query-gpu=name,driver_version --format=csv,noheader 2>/dev/null | head -1)"
else
  miss "NVIDIA driver (nvidia-smi does not run)"
  need "sudo ubuntu-drivers install && sudo reboot"
fi
if have nvidia-ctk; then
  ok "nvidia-container-toolkit $(nvidia-ctk --version 2>/dev/null | head -1 | grep -o '[0-9][0-9.]*' | head -1)"
else
  miss "nvidia-container-toolkit (see docs/SETUP.md §2 for the NVIDIA apt repository)"
  need "sudo apt install -y nvidia-container-toolkit   # after adding the NVIDIA repository, docs/SETUP.md §2"
fi
if have docker && docker info >/dev/null 2>&1; then
  if docker info --format '{{json .Runtimes}}' 2>/dev/null | grep -q '"nvidia"'; then
    ok "docker knows the nvidia runtime"
  else
    miss "docker has no nvidia runtime"
    need "sudo nvidia-ctk runtime configure --runtime=docker" "sudo systemctl restart docker"
  fi
  if docker image inspect jax:jazzy >/dev/null 2>&1; then
    if out=$(docker run --rm --gpus all -e NVIDIA_DRIVER_CAPABILITIES=all jax:jazzy nvidia-smi -L 2>&1); then
      ok "GPU inside a container: $(echo "$out" | head -1 | cut -c1-60)"
    else
      miss "GPU not visible inside a container: $(echo "$out" | tail -1 | cut -c1-100)"
      need "sudo nvidia-ctk runtime configure --runtime=docker" "sudo systemctl restart docker"
    fi
  else
    warn "image jax:jazzy not built yet: GPU-in-container check skipped (docs/SETUP.md §5)"
  fi
fi

echo "3. vcan0 (only for the windowed sim demo, docs/SETUP.md §7; tests make their own)"
if [ -e /sys/class/net/vcan0 ]; then
  flags=$(cat /sys/class/net/vcan0/flags 2>/dev/null || echo 0)
  qlen=$(cat /sys/class/net/vcan0/tx_queue_len 2>/dev/null || echo 0)
  if (( flags & 1 )); then ok "vcan0 is up (txqueuelen $qlen)"; else
    warn "vcan0 exists but is down"; need "sudo ip link set vcan0 txqueuelen 1000 up"; fi
  if [ "$qlen" -lt 1000 ] 2>/dev/null; then
    warn "vcan0 txqueuelen $qlen < 1000"; need "sudo ip link set vcan0 txqueuelen 1000"; fi
else
  warn "no vcan0"
  need "sudo modprobe vcan" "sudo ip link add dev vcan0 type vcan && sudo ip link set vcan0 txqueuelen 1000 up"
fi
if have systemctl && systemctl is-enabled "$UNIT_NAME" >/dev/null 2>&1; then
  ok "vcan0 comes back at boot ($UNIT_NAME enabled)"
else
  warn "vcan0 is lost on reboot (no $UNIT_NAME)"
  need "scripts/host_setup.sh --unit | sudo tee /etc/systemd/system/$UNIT_NAME" \
       "sudo systemctl daemon-reload && sudo systemctl enable --now $UNIT_NAME"
fi

echo "4. X11 (only for the MuJoCo viewer / RViz windows)"
if [ -z "${DISPLAY:-}" ]; then
  warn "DISPLAY is not set (no window session here: use the headless demo, docs/SETUP.md §8)"
elif ! have xhost; then
  warn "xhost not installed: cannot check X access (sudo apt install -y x11-xserver-utils)"
elif xhost 2>/dev/null | grep -q '^LOCAL:'; then
  ok "X server $DISPLAY accepts local containers"
else
  warn "X server $DISPLAY does not accept containers yet"
  need "xhost +local:docker   # no sudo; lost at logout"
fi

echo "5. Image"
if have docker && docker image inspect jax:jazzy >/dev/null 2>&1; then
  ok "image jax:jazzy ($(docker image inspect jax:jazzy --format '{{.Created}}' | cut -c1-19))"
else
  warn "image jax:jazzy not built"
  need "docker compose -f docker/compose.yaml build dev"
fi

echo
if [ ${#todo[@]} -eq 0 ]; then
  echo "all checks passed"
else
  echo "to do (run these yourself; nothing was changed):"
  printf '  %s\n' "${todo[@]}"
fi
[ "$fail" -eq 0 ]
