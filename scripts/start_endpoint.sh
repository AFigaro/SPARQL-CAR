#!/usr/bin/env bash
set -euo pipefail

export DOCKER_HOST="${DOCKER_HOST:-unix:///run/user/$(id -u)/docker.sock}"

CONTAINER_NAME="${VIRTUOSO_CONTAINER_NAME:-dbpedia-virtuoso}"
ENDPOINT_URL="${VIRTUOSO_ENDPOINT_URL:-http://127.0.0.1:8890/sparql}"
READY_QUERY='ASK { <http://dbpedia.org/resource/Angela_Merkel> ?p ?o }'

echo "Starting rootless Docker service..."
systemctl --user start docker.service

if ! docker container inspect "$CONTAINER_NAME" >/dev/null 2>&1; then
  echo "Container '$CONTAINER_NAME' does not exist."
  echo "Create or restore a local DBpedia Virtuoso container first, then rerun this script."
  exit 1
fi

running="$(docker inspect -f '{{.State.Running}}' "$CONTAINER_NAME" 2>/dev/null || echo false)"
if [[ "$running" != "true" ]]; then
  echo "Starting Virtuoso container: $CONTAINER_NAME"
  docker start "$CONTAINER_NAME" >/dev/null
else
  echo "Virtuoso container already running: $CONTAINER_NAME"
fi

echo "Waiting for SPARQL endpoint readiness at $ENDPOINT_URL ..."
for _ in $(seq 1 60); do
  if curl -fsG \
    --data-urlencode "query=$READY_QUERY" \
    --data-urlencode "format=application/sparql-results+json" \
    "$ENDPOINT_URL" | grep -q '"boolean"[[:space:]]*:[[:space:]]*true'; then
    echo "Endpoint is ready."
    exit 0
  fi
  sleep 2
done

echo "Endpoint did not become ready in time."
exit 1
