#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PYTHON_BIN="${PYTHON_BIN:-python}"
BENCHMARK_PATH="${ROOT_DIR}/benchmarks/corporate_2026_sanity.yaml"
BASE_CONFIG="${ROOT_DIR}/configs/corporate_2026_local.yaml"
OVERRIDE_CONFIG="${1:-}"
RESULTS_OUT="${2:-${ROOT_DIR}/runs/corporate_2026_sanity_results.json}"

if ! curl -fsS "http://127.0.0.1:8891/sparql?query=ASK%20%7B%20%3Fs%20%3Fp%20%3Fo%20%7D&format=application%2Fsparql-results%2Bjson" >/dev/null; then
  echo "[run_corporate_sanity] Corporate endpoint is not reachable, starting it first..."
  bash "${ROOT_DIR}/scripts/start_corporate_endpoint.sh"
fi

CMD=(
  "${PYTHON_BIN}"
  "${ROOT_DIR}/tests/evaluate_local_benchmark.py"
  --benchmark "${BENCHMARK_PATH}"
  --results-out "${RESULTS_OUT}"
)

if [[ -n "${OVERRIDE_CONFIG}" ]]; then
  CMD+=(--config "${OVERRIDE_CONFIG}" --base-config "${BASE_CONFIG}")
else
  CMD+=(--config "${BASE_CONFIG}")
fi

echo "[run_corporate_sanity] Using python: ${PYTHON_BIN}"
echo "[run_corporate_sanity] Benchmark: ${BENCHMARK_PATH}"
echo "[run_corporate_sanity] Results: ${RESULTS_OUT}"
if [[ -n "${OVERRIDE_CONFIG}" ]]; then
  echo "[run_corporate_sanity] Override config: ${OVERRIDE_CONFIG}"
  echo "[run_corporate_sanity] Base config: ${BASE_CONFIG}"
else
  echo "[run_corporate_sanity] Config: ${BASE_CONFIG}"
fi

exec "${CMD[@]}"
