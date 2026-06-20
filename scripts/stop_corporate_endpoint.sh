#!/usr/bin/env bash
set -euo pipefail

CONTAINER_NAME="${CORPORATE_VIRTUOSO_CONTAINER_NAME:-corporate-virtuoso}"
USER_DOCKER_SOCK="/run/user/$(id -u)/docker.sock"

if [[ -z "${DOCKER_HOST:-}" && -S "${USER_DOCKER_SOCK}" ]]; then
  export DOCKER_HOST="unix://${USER_DOCKER_SOCK}"
fi

if docker ps -a --format '{{.Names}}' | grep -qx "${CONTAINER_NAME}"; then
  docker stop "${CONTAINER_NAME}" >/dev/null 2>&1 || true
  echo "Stopped ${CONTAINER_NAME}"
else
  echo "Container not found: ${CONTAINER_NAME}"
fi
