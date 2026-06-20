#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
PYTHON_BIN="${PYTHON_BIN:-python}"

if [[ $# -lt 2 ]]; then
  echo "Usage: $0 <qwen|gpt> <syntax_only|one_shot|single_judge|parallel_judges|sequential_judges> [--id-file PATH] [--samples N] [--dataset-scope train|test|full] [--endpoint-source local|public]"
  exit 1
fi

BACKBONE="$1"
CONDITION="$2"
shift 2

ID_FILE=""
SAMPLES=""
DATASET_SCOPE="full"
ENDPOINT_SOURCE="local"
while [[ $# -gt 0 ]]; do
  case "$1" in
    --id-file)
      ID_FILE="$2"
      shift 2
      ;;
    --samples)
      SAMPLES="$2"
      shift 2
      ;;
    --dataset-scope)
      DATASET_SCOPE="$2"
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

RESULTS_DIR="$ROOT/research_suite/results/$BACKBONE/qald"
mkdir -p "$RESULTS_DIR"

SYNTAX_RESULTS="$RESULTS_DIR/${BACKBONE}_qald_syntax_only_10.json"

case "$CONDITION" in
  syntax_only)
    RESULTS_JSON="$SYNTAX_RESULTS"
    PIPELINE_MODE="syntax_only"
    ;;
  one_shot)
    RESULTS_JSON="$RESULTS_DIR/${BACKBONE}_qald_one_shot.json"
    ;;
  single_judge)
    RESULTS_JSON="$RESULTS_DIR/${BACKBONE}_qald_single_judge_10_10.json"
    CONFIG="research_suite/configs/paper/${CONFIG_PREFIX}_single_judge_10_10.yaml"
    ;;
  parallel_judges)
    RESULTS_JSON="$RESULTS_DIR/${BACKBONE}_qald_parallel_judges_10_10.json"
    CONFIG="research_suite/configs/paper/${CONFIG_PREFIX}_parallel_judges_10_10.yaml"
    ;;
  sequential_judges)
    RESULTS_JSON="$RESULTS_DIR/${BACKBONE}_qald_sequential_judges_10_10.json"
    CONFIG="research_suite/configs/paper/${CONFIG_PREFIX}_sequential_judges_10_10.yaml"
    ;;
esac

cd "$ROOT"

echo "[run_qald_current_design] python: $PYTHON_BIN"
echo "[run_qald_current_design] backbone: $BACKBONE"
echo "[run_qald_current_design] condition: $CONDITION"
echo "[run_qald_current_design] id_file: ${ID_FILE:-<none>}"
echo "[run_qald_current_design] samples: ${SAMPLES:-<all>}"
echo "[run_qald_current_design] dataset_scope: $DATASET_SCOPE"
echo "[run_qald_current_design] endpoint_source: $ENDPOINT_SOURCE"
echo "[run_qald_current_design] results: $RESULTS_JSON"

QALD_ARGS=(--language en --dataset-scope "$DATASET_SCOPE")
if [[ -n "$ID_FILE" ]]; then
  QALD_ARGS+=(--id-file "$ID_FILE")
fi
if [[ -n "$SAMPLES" ]]; then
  QALD_ARGS+=(--samples "$SAMPLES")
fi

BASE_CONFIG_PATH="configs/default.yaml"
ENDPOINT_OVERRIDE_PATH=""
if [[ "$ENDPOINT_SOURCE" == "public" ]]; then
  ENDPOINT_OVERRIDE_PATH="research_suite/configs/paper/dbpedia_public_endpoint.yaml"
fi

MERGED_BASE_CONFIG_PATH="$ROOT/research_suite/results/$BACKBONE/qald/.merged_base_${ENDPOINT_SOURCE}.yaml"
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
  exec "$PYTHON_BIN" tests/evaluate_qald.py \
    "${QALD_ARGS[@]}" \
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
    --dataset-scope "$DATASET_SCOPE" \
    --base-config "$BASE_CONFIG_PATH"
fi

if [[ ! -f "$SYNTAX_RESULTS" ]]; then
  echo "Syntax master results not found: $SYNTAX_RESULTS"
  echo "Run syntax_only first."
  exit 1
fi

exec "$PYTHON_BIN" tests/evaluate_qald.py \
  "${QALD_ARGS[@]}" \
  --config "$CONFIG" \
  --base-config "$BASE_CONFIG_PATH" \
  --pipeline-mode full \
  --syntax-seed-results "$SYNTAX_RESULTS" \
  --results-out "$RESULTS_JSON"
