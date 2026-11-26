#!/usr/bin/env bash
# Run the JAX image without docker compose (the compose plugin is not installed here).
#   scripts/docker.sh build            build image jax:jazzy
#   scripts/docker.sh dev  [cmd...]    real robot: host network (host's can0 visible). can0 is set up on the host.
#   scripts/docker.sh test [cmd...]    own network namespace + NET_ADMIN (scripts/test.sh creates vcan0)
# Build artifacts live in the docker volume jax_build (/build), not in the repo.
set -euo pipefail
repo="$(cd "$(dirname "$0")/.." && pwd)"
image=jax:jazzy
mode="${1:-}"; shift || true
common=(--rm -v "$repo:/ws" -v jax_build:/build -w /ws -e PYTHONDONTWRITEBYTECODE=1 -e PYTEST_ADDOPTS='-p no:cacheprovider')
[ -t 0 ] && common+=(-it)
case "$mode" in
  build) exec docker build -t "$image" -f "$repo/docker/Dockerfile" "$repo/docker" ;;
  dev)   exec docker run "${common[@]}" --network host "$image" "${@:-bash}" ;;
  test)  exec docker run "${common[@]}" --cap-add NET_ADMIN "$image" "${@:-bash}" ;;
  *) echo "usage: $0 build|dev|test [cmd...]" >&2; exit 2 ;;
esac
