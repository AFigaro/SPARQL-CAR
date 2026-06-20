#!/usr/bin/env bash
set -euo pipefail

export DOCKER_HOST="${DOCKER_HOST:-unix:///run/user/$(id -u)/docker.sock}"

CONTAINER_NAME="${VIRTUOSO_CONTAINER_NAME:-dbpedia-virtuoso}"

if systemctl --user --quiet is-active docker.service; then
  if docker container inspect "$CONTAINER_NAME" >/dev/null 2>&1; then
    running="$(docker inspect -f '{{.State.Running}}' "$CONTAINER_NAME" 2>/dev/null || echo false)"
    if [[ "$running" == "true" ]]; then
      echo "Stopping Virtuoso container cleanly: $CONTAINER_NAME"
      docker stop -t 120 "$CONTAINER_NAME" >/dev/null
    else
      echo "Virtuoso container already stopped: $CONTAINER_NAME"
    fi
  else
    echo "Virtuoso container does not exist: $CONTAINER_NAME"
  fi

  echo "Stopping rootless Docker service..."
  systemctl --user stop docker.service
  echo "Docker service stopped."
else
  echo "Docker user service is already inactive."
fi
