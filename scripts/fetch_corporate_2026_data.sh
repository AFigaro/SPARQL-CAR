#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
DATA_DIR="${ROOT_DIR}/data/corporate_2026"
BASE_URL="https://raw.githubusercontent.com/AKSW/text2sparql.aksw.org/2026/docs/participation/data"

mkdir -p "${DATA_DIR}"

curl -fL "${BASE_URL}/prod-vocab.ttl" -o "${DATA_DIR}/prod-vocab.ttl"
curl -fL "${BASE_URL}/prod-inst.ttl" -o "${DATA_DIR}/prod-inst.ttl"

echo "Downloaded corporate dataset into ${DATA_DIR}"
ls -lh "${DATA_DIR}/prod-vocab.ttl" "${DATA_DIR}/prod-inst.ttl"
