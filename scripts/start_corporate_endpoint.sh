#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
DATA_DIR="${ROOT_DIR}/data/corporate_2026"
DB_DIR="${ROOT_DIR}/corporate_virtuoso_data"
IMPORT_DIR="${DB_DIR}/import"
LOG_DIR="${DB_DIR}"
CONTAINER_NAME="${CORPORATE_VIRTUOSO_CONTAINER_NAME:-corporate-virtuoso}"
HTTP_PORT="${CORPORATE_VIRTUOSO_HTTP_PORT:-8891}"
ISQL_PORT="${CORPORATE_VIRTUOSO_ISQL_PORT:-1112}"
DBA_PASSWORD="${VIRTUOSO_DBA_PASSWORD:-dba}"
IMAGE="${CORPORATE_VIRTUOSO_IMAGE:-openlink/virtuoso-opensource-7:latest}"
USER_DOCKER_SOCK="/run/user/$(id -u)/docker.sock"
INI_PATH="${DB_DIR}/virtuoso.ini"

mkdir -p "${DB_DIR}" "${IMPORT_DIR}"
cp -f "${DATA_DIR}/prod-vocab.ttl" "${IMPORT_DIR}/prod-vocab.ttl"
cp -f "${DATA_DIR}/prod-inst.ttl" "${IMPORT_DIR}/prod-inst.ttl"

if [[ -z "${DOCKER_HOST:-}" && -S "${USER_DOCKER_SOCK}" ]]; then
  export DOCKER_HOST="unix://${USER_DOCKER_SOCK}"
fi

if [[ ! -f "${DATA_DIR}/prod-vocab.ttl" || ! -f "${DATA_DIR}/prod-inst.ttl" ]]; then
  echo "Corporate RDF files not found in ${DATA_DIR}" >&2
  echo "Run: ${ROOT_DIR}/scripts/fetch_corporate_2026_data.sh" >&2
  exit 2
fi

wait_for_virtuoso() {
  local retries=90
  for _ in $(seq 1 "${retries}"); do
    if docker exec "${CONTAINER_NAME}" sh -lc \
      "printf 'status();\n' | /opt/virtuoso-opensource/bin/isql 1111 dba '${DBA_PASSWORD}'" \
      >/dev/null 2>&1; then
      return 0
    fi
    sleep 2
  done
  return 1
}

ensure_dirs_allowed() {
  if [[ ! -f "${INI_PATH}" ]]; then
    return 0
  fi
  if rg -q "/database/import" "${INI_PATH}"; then
    return 0
  fi

  perl -0pi -e "s#DirsAllowed\\s*=\\s*([^\\n]+)#DirsAllowed              = \\1, /database/import#" "${INI_PATH}"
  docker restart "${CONTAINER_NAME}" >/dev/null
  wait_for_virtuoso
}

endpoint_count() {
  local response
  response="$(
    curl -fsSG "http://127.0.0.1:${HTTP_PORT}/sparql" \
      --data-urlencode 'query=SELECT (COUNT(*) AS ?c) WHERE { GRAPH <http://ld.company.org/prod> { ?s ?p ?o } }' \
      --data-urlencode 'format=application/sparql-results+json'
  )"
  RESPONSE_JSON="${response}" python3 - <<'PY'
import json
import os
import sys

try:
    payload = json.loads(os.environ["RESPONSE_JSON"])
    bindings = payload["results"]["bindings"]
    value = bindings[0]["c"]["value"] if bindings else "0"
    print(value)
except Exception:
    print("0")
PY
}

echo "Preparing local corporate Virtuoso endpoint"
echo "  container: ${CONTAINER_NAME}"
echo "  endpoint:  http://127.0.0.1:${HTTP_PORT}/sparql"
echo "  data dir:  ${DATA_DIR}"
echo "  db dir:    ${DB_DIR}"

docker pull "${IMAGE}" >/dev/null

if docker ps --format '{{.Names}}' | grep -qx "${CONTAINER_NAME}"; then
  echo "Container already running: ${CONTAINER_NAME}"
else
  docker rm -f "${CONTAINER_NAME}" >/dev/null 2>&1 || true
  docker run -d \
    --name "${CONTAINER_NAME}" \
    -e DBA_PASSWORD="${DBA_PASSWORD}" \
    -p "127.0.0.1:${HTTP_PORT}:8890" \
    -p "127.0.0.1:${ISQL_PORT}:1111" \
    -v "${DB_DIR}:/database" \
    "${IMAGE}" >/dev/null
fi

echo "Waiting for Virtuoso..."
wait_for_virtuoso
ensure_dirs_allowed

TRIPLE_COUNT="$(endpoint_count)"
if [[ "${TRIPLE_COUNT}" == "0" ]]; then
  echo "Loading corporate RDF files into Virtuoso..."
  docker exec "${CONTAINER_NAME}" sh -lc \
    "printf \"delete from DB.DBA.LOAD_LIST;\nld_dir('/database/import', '*.ttl', 'http://ld.company.org/prod');\nrdf_loader_run();\ncheckpoint;\n\" | /opt/virtuoso-opensource/bin/isql 1111 dba '${DBA_PASSWORD}'" \
    > "${LOG_DIR}/corporate_load.log" 2>&1
  TRIPLE_COUNT="$(endpoint_count)"
fi

echo "Corporate Virtuoso ready."
echo "  endpoint: http://127.0.0.1:${HTTP_PORT}/sparql"
echo "  triples:  ${TRIPLE_COUNT}"
