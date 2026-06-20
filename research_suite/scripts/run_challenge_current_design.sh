#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
PYTHON_BIN="${PYTHON_BIN:-python}"

if [[ $# -lt 3 ]]; then
  echo "Usage: $0 <qwen|gpt> <db26|ck26> <syntax_only|one_shot|single_judge|parallel_judges|sequential_judges> [--limit N] [--endpoint-source local|public]"
  exit 1
fi

BACKBONE="$1"
DATASET="$2"
CONDITION="$3"
shift 3

LIMIT=""
ENDPOINT_SOURCE="local"
while [[ $# -gt 0 ]]; do
  case "$1" in
    --limit)
      LIMIT="$2"
      shift 2
      ;;
    --endpoint-source)
      ENDPOINT_SOURCE="$2"
      shift 2
      ;;
    *)
      echo "Unknown argument: $1"
      exit 1
      ;;
  esac
done

case "$BACKBONE" in
  qwen|gpt) ;;
  *) echo "Unsupported backbone: $BACKBONE"; exit 1 ;;
esac

case "$DATASET" in
  db26|ck26) ;;
  *) echo "Unsupported dataset: $DATASET"; exit 1 ;;
esac

case "$CONDITION" in
  syntax_only|one_shot|single_judge|parallel_judges|sequential_judges) ;;
  *) echo "Unsupported condition: $CONDITION"; exit 1 ;;
esac

if [[ "$BACKBONE" == "qwen" ]]; then
  BASE_CONFIG="research_suite/configs/paper/qwen32b_fewshot_base.yaml"
  CONFIG_PREFIX="qwen32b_fewshot"
else
  BASE_CONFIG="research_suite/configs/paper/gpt5mini_base.yaml"
  CONFIG_PREFIX="gpt5mini"
fi

case "$DATASET" in
  db26)
    BENCHMARK="research_suite/challenge_sets/benchmarks/db26_en_benchmark.json"
    ;;
  ck26)
    BENCHMARK="research_suite/challenge_sets/benchmarks/ck26_en_benchmark.json"
    ;;
esac

RESULTS_DIR="$ROOT/research_suite/results/$BACKBONE/$DATASET"
mkdir -p "$RESULTS_DIR"
SYNTAX_RESULTS="$RESULTS_DIR/${BACKBONE}_${DATASET}_syntax_only_10.json"

case "$CONDITION" in
  syntax_only)
    RESULTS_JSON="$SYNTAX_RESULTS"
    PIPELINE_MODE="syntax_only"
    ;;
  one_shot)
    RESULTS_JSON="$RESULTS_DIR/${BACKBONE}_${DATASET}_one_shot.json"
    ;;
  single_judge)
    RESULTS_JSON="$RESULTS_DIR/${BACKBONE}_${DATASET}_single_judge_10_10.json"
    CONFIG="research_suite/configs/paper/${CONFIG_PREFIX}_single_judge_10_10.yaml"
    ;;
  parallel_judges)
    RESULTS_JSON="$RESULTS_DIR/${BACKBONE}_${DATASET}_parallel_judges_10_10.json"
    CONFIG="research_suite/configs/paper/${CONFIG_PREFIX}_parallel_judges_10_10.yaml"
    ;;
  sequential_judges)
    RESULTS_JSON="$RESULTS_DIR/${BACKBONE}_${DATASET}_sequential_judges_10_10.json"
    CONFIG="research_suite/configs/paper/${CONFIG_PREFIX}_sequential_judges_10_10.yaml"
    ;;
esac

cd "$ROOT"

echo "[run_challenge_current_design] python: $PYTHON_BIN"
echo "[run_challenge_current_design] backbone: $BACKBONE"
echo "[run_challenge_current_design] dataset: $DATASET"
echo "[run_challenge_current_design] benchmark: $BENCHMARK"
echo "[run_challenge_current_design] condition: $CONDITION"
echo "[run_challenge_current_design] limit: ${LIMIT:-<all>}"
echo "[run_challenge_current_design] endpoint_source: $ENDPOINT_SOURCE"
echo "[run_challenge_current_design] results: $RESULTS_JSON"

BENCHMARK_ARGS=(--benchmark "$BENCHMARK")
if [[ -n "$LIMIT" ]]; then
  BENCHMARK_ARGS+=(--limit "$LIMIT")
fi

BASE_CONFIG_PATH="configs/default.yaml"
ENDPOINT_OVERRIDE_PATH=""
if [[ "$ENDPOINT_SOURCE" == "public" ]]; then
  if [[ "$DATASET" != "db26" ]]; then
    echo "Public endpoint source is supported only for db26."
    exit 1
  fi
  ENDPOINT_OVERRIDE_PATH="research_suite/configs/paper/dbpedia_public_endpoint.yaml"
fi

MERGED_BASE_CONFIG_PATH="$ROOT/research_suite/results/$BACKBONE/$DATASET/.merged_base_${ENDPOINT_SOURCE}.yaml"
mkdir -p "$(dirname "$MERGED_BASE_CONFIG_PATH")"

if [[ -n "$ENDPOINT_OVERRIDE_PATH" ]]; then
  "$PYTHON_BIN" - <<'PY' "$ROOT/$BASE_CONFIG_PATH" "$ROOT/$ENDPOINT_OVERRIDE_PATH" "$MERGED_BASE_CONFIG_PATH"
import sys
from pathlib import Path

import yaml

base_path = Path(sys.argv[1])
override_path = Path(sys.argv[2])
out_path = Path(sys.argv[3])

with base_path.open("r", encoding="utf-8") as f:
    base = yaml.safe_load(f) or {}
with override_path.open("r", encoding="utf-8") as f:
    override = yaml.safe_load(f) or {}

def deep_merge(a, b):
    merged = dict(a)
    for key, value in b.items():
        if key in merged and isinstance(merged[key], dict) and isinstance(value, dict):
            merged[key] = deep_merge(merged[key], value)
        else:
            merged[key] = value
    return merged

merged = deep_merge(base, override)
with out_path.open("w", encoding="utf-8") as f:
    yaml.safe_dump(merged, f, sort_keys=False)
PY
  BASE_CONFIG_PATH="$MERGED_BASE_CONFIG_PATH"
else
  BASE_CONFIG_PATH="$ROOT/$BASE_CONFIG_PATH"
fi

if [[ "$CONDITION" == "syntax_only" ]]; then
  exec "$PYTHON_BIN" tests/evaluate_local_benchmark.py \
    "${BENCHMARK_ARGS[@]}" \
    --config "$BASE_CONFIG" \
    --base-config "$BASE_CONFIG_PATH" \
    --pipeline-mode syntax_only \
    --results-out "$RESULTS_JSON"
fi

if [[ "$CONDITION" == "one_shot" ]]; then
  if [[ ! -f "$SYNTAX_RESULTS" ]]; then
    echo "Syntax master results not found: $SYNTAX_RESULTS"
    echo "Run syntax_only first."
    exit 1
  fi
  exec "$PYTHON_BIN" research_suite/scripts/derive_one_shot_from_syntax.py \
    --syntax-results "$SYNTAX_RESULTS" \
    --results-out "$RESULTS_JSON" \
    --benchmark "$BENCHMARK" \
    --base-config "$BASE_CONFIG_PATH"
fi

if [[ ! -f "$SYNTAX_RESULTS" ]]; then
  echo "Syntax master results not found: $SYNTAX_RESULTS"
  echo "Run syntax_only first."
  exit 1
fi

exec "$PYTHON_BIN" tests/evaluate_local_benchmark.py \
  "${BENCHMARK_ARGS[@]}" \
  --config "$CONFIG" \
  --base-config "$BASE_CONFIG_PATH" \
  --pipeline-mode full \
  --syntax-seed-results "$SYNTAX_RESULTS" \
  --results-out "$RESULTS_JSON"
