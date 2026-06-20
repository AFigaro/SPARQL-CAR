#!/usr/bin/env python3
"""Evaluate the pipeline against a local benchmark file.

Supports the same experiment pattern used for QALD:
- syntax-only master run
- one-shot derived from the saved initial generation
- semantic runs seeded from saved syntax outputs
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import sys
from collections import Counter
from typing import Any

import yaml

# Ensure src is importable
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from src.ablation_pipelines import GenerateOnceRawPipeline, SyntaxOnlyFeedbackPipeline
from src.config import RuntimeConfig, load_config
from src.datasets import load_dataset_config
from src.models import QueryRequest
from src.pipeline import Text2SPARQLPipeline

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger("local_benchmark_eval")


def load_benchmark(path: str) -> dict[str, Any]:
    with open(path, "r", encoding="utf-8") as handle:
        if path.endswith((".yaml", ".yml")):
            payload = yaml.safe_load(handle)
        else:
            payload = json.load(handle)
    if not isinstance(payload, dict) or "samples" not in payload:
        raise ValueError(f"Unsupported benchmark format at {path}")
    return payload


def load_seed_results_index(path: str) -> dict[str, dict[str, Any]]:
    """Load prior run results and index them by benchmark sample id."""
    with open(path, "r", encoding="utf-8") as f:
        payload = json.load(f)

    if not isinstance(payload, list):
        raise ValueError(f"Seed results at {path} must be a JSON list")

    indexed: dict[str, dict[str, Any]] = {}
    for item in payload:
        if isinstance(item, dict) and "id" in item:
            indexed[str(item["id"])] = item
    return indexed


def load_existing_results(path: str) -> list[dict[str, Any]]:
    """Load an existing results checkpoint if present."""
    if not path or not os.path.exists(path):
        return []
    with open(path, "r", encoding="utf-8") as f:
        payload = json.load(f)
    if not isinstance(payload, list):
        raise ValueError(f"Existing results at {path} must be a JSON list")
    return payload


def is_retryable_existing_result(item: dict[str, Any]) -> bool:
    """Whether an existing result should be recomputed on resume."""
    return item.get("status") in {"runner_error", "missing_syntax_seed"}


def _normalize_binding_value(cell: dict[str, Any]) -> tuple[str, str, str, str]:
    return (
        cell.get("type", ""),
        cell.get("value", ""),
        cell.get("datatype", ""),
        cell.get("xml:lang", ""),
    )


def _normalize_result_set(raw_results: dict[str, Any]) -> tuple[str, Any]:
    if "boolean" in raw_results:
        return ("ask", bool(raw_results["boolean"]))

    bindings = raw_results.get("results", {}).get("bindings", [])
    normalized_rows = Counter()
    for row in bindings:
        normalized_row = tuple(
            sorted((var, _normalize_binding_value(value)) for var, value in row.items())
        )
        normalized_rows[normalized_row] += 1
    return ("bindings", tuple(sorted(normalized_rows.items())))


def execute_query_result_set(
    query: str,
    endpoint_url: str,
    timeout_sec: int,
) -> tuple[bool, dict[str, Any] | None, tuple[str, Any] | None, int | None, str | None]:
    try:
        from SPARQLWrapper import JSON, POST, SPARQLWrapper

        sparql = SPARQLWrapper(endpoint_url)
        sparql.setQuery(query)
        sparql.setReturnFormat(JSON)
        sparql.setTimeout(timeout_sec)
        sparql.setMethod(POST)

        raw_results = sparql.query().convert()
        normalized = _normalize_result_set(raw_results)

        if normalized[0] == "ask":
            result_count = 1
        else:
            result_count = sum(count for _, count in normalized[1])

        return True, raw_results, normalized, result_count, None
    except Exception as exc:
        return False, None, None, None, str(exc)


def result_set_to_client_items(raw_results: dict[str, Any]) -> dict[str, int]:
    items: dict[str, int] = {}

    if "boolean" in raw_results:
        items["true"] = 1 if raw_results["boolean"] else 0
        return items

    bindings = raw_results.get("results", {}).get("bindings", [])
    vars_ = raw_results.get("head", {}).get("vars", [])
    for var in vars_:
        for row in bindings:
            if var in row:
                items[row[var].get("value", "")] = 1
    return items


def compute_set_metrics(gold_items: dict[str, int], pred_items: dict[str, int]) -> dict[str, float]:
    gold_set = set(gold_items.keys())
    pred_set = set(pred_items.keys())

    precision = 0.0 if not pred_set else len(gold_set & pred_set) / len(pred_set)
    recall = 0.0 if not gold_set else len(gold_set & pred_set) / len(gold_set)
    f1 = 0.0 if precision + recall == 0 else 2 * precision * recall / (precision + recall)

    return {
        "set_P": round(precision, 6),
        "set_recall": round(recall, 6),
        "set_F": round(f1, 6),
    }


def write_results_checkpoint(path: str, results: list[dict[str, Any]]) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    tmp_path = f"{path}.tmp"
    with open(tmp_path, "w", encoding="utf-8") as handle:
        json.dump(results, handle, indent=2, ensure_ascii=False)
    os.replace(tmp_path, path)


def collect_all_generated_queries(trace) -> list[dict[str, Any]]:
    seen: set[str] = set()
    collected: list[dict[str, Any]] = []

    def add_entry(
        candidate_id: str,
        query: str,
        source: str,
        repair_iteration: int,
        parent_candidate_id: str | None = None,
    ) -> None:
        key = f"{candidate_id}::{query}"
        if key in seen:
            return
        seen.add(key)
        collected.append(
            {
                "candidate_id": candidate_id,
                "query": query,
                "source": source,
                "repair_iteration": repair_iteration,
                "parent_candidate_id": parent_candidate_id,
            }
        )

    for candidate in getattr(trace, "initial_candidates", []):
        add_entry(
            candidate.candidate_id,
            candidate.query,
            candidate.source,
            candidate.repair_iteration,
            candidate.parent_candidate_id,
        )

    for repair in getattr(trace, "repair_history", []):
        new_candidate = repair.new_candidate
        add_entry(
            new_candidate.candidate_id,
            new_candidate.query,
            new_candidate.source,
            new_candidate.repair_iteration,
            new_candidate.parent_candidate_id,
        )

    return collected


def collect_repair_steps(trace) -> list[dict[str, Any]]:
    steps: list[dict[str, Any]] = []
    for repair in getattr(trace, "repair_history", []):
        steps.append(
            {
                "old_candidate_id": repair.old_candidate_id,
                "new_candidate_id": repair.new_candidate.candidate_id,
                "new_query": repair.new_candidate.query,
                "action_used": repair.action_used,
                "changed": repair.changed,
                "diff_summary": repair.diff_summary,
            }
        )
    return steps


def merge_generated_queries(
    base_entries: list[dict[str, Any]],
    extra_entries: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    """Concatenate candidate histories while de-duplicating by id+query."""
    merged: list[dict[str, Any]] = []
    seen: set[tuple[str | None, str | None]] = set()
    for entry in base_entries + extra_entries:
        key = (entry.get("candidate_id"), entry.get("query"))
        if key in seen:
            continue
        seen.add(key)
        merged.append(entry)
    return merged


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--benchmark",
        type=str,
        required=True,
        help="Path to local benchmark YAML/JSON file.",
    )
    parser.add_argument(
        "--dataset-id",
        type=str,
        default=None,
        help="Optional dataset id override; otherwise the benchmark file value is used.",
    )
    parser.add_argument(
        "--results-out",
        type=str,
        default=None,
        help="Optional output path for detailed JSON results.",
    )
    parser.add_argument(
        "--config",
        type=str,
        default=None,
        help="Optional experiment override config YAML.",
    )
    parser.add_argument(
        "--base-config",
        type=str,
        default=None,
        help="Optional base config YAML to merge under --config.",
    )
    parser.add_argument(
        "--pipeline-mode",
        type=str,
        default="full",
        choices=["full", "generate_once_raw", "syntax_only"],
        help="Which pipeline variant to evaluate.",
    )
    parser.add_argument(
        "--syntax-seed-results",
        type=str,
        default=None,
        help=(
            "Optional prior syntax-only results JSON. When set for --pipeline-mode full, "
            "semantic evaluation starts from the saved syntax output instead of rerunning generation/syntax."
        ),
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Optional limit on the number of benchmark samples to run.",
    )
    args = parser.parse_args()

    if args.syntax_seed_results and args.pipeline_mode != "full":
        raise ValueError("--syntax-seed-results is supported only with --pipeline-mode full")

    benchmark = load_benchmark(args.benchmark)
    samples = benchmark.get("samples", [])
    if not samples:
        raise SystemExit(f"No samples found in benchmark: {args.benchmark}")
    if args.limit is not None:
        samples = samples[: max(args.limit, 0)]

    dataset_id = args.dataset_id or benchmark.get("dataset_id")
    if not dataset_id:
        raise SystemExit("Dataset id must be present in the benchmark file or passed via --dataset-id")

    default_config_path = os.path.join(os.path.dirname(__file__), "..", "configs", "default.yaml")
    if args.config:
        base_config_path = args.base_config or default_config_path
        config = load_config(args.config, base_path=base_config_path)
    else:
        config = load_config(default_config_path) if os.path.exists(default_config_path) else RuntimeConfig()

    pipeline_cls_map = {
        "full": Text2SPARQLPipeline,
        "generate_once_raw": GenerateOnceRawPipeline,
        "syntax_only": SyntaxOnlyFeedbackPipeline,
    }
    pipeline = pipeline_cls_map[args.pipeline_mode](config)
    syntax_seed_index = (
        load_seed_results_index(args.syntax_seed_results)
        if args.syntax_seed_results
        else {}
    )
    dataset_cfg = load_dataset_config(dataset_id, config)

    benchmark_name = benchmark.get("name", os.path.splitext(os.path.basename(args.benchmark))[0])
    out_file = args.results_out or os.path.join(
        os.path.dirname(__file__),
        "..",
        "runs",
        f"{benchmark_name}_{args.pipeline_mode}_results.json",
    )

    existing_results = load_existing_results(out_file)
    results = [item for item in existing_results if not is_retryable_existing_result(item)]
    completed_ids = {str(item.get("id")) for item in results if item.get("id") is not None}
    dropped = len(existing_results) - len(results)
    if completed_ids or dropped:
        logger.info(
            "Resuming from existing results at %s (%d retained, %d retryable dropped)",
            out_file,
            len(completed_ids),
            dropped,
        )

    samples = [sample for sample in samples if str(sample["id"]) not in completed_ids]
    target_total = len(samples) + len(results)

    print(f"\nBenchmark: {benchmark_name}")
    print(f"Dataset:   {dataset_id}")
    print(f"Samples:   {target_total}")
    print("=" * 80)

    answer_matches = sum(1 for item in results if item.get("match") is True)
    gold_execute_ok_count = sum(1 for item in results if item.get("gold_execute_ok") is True)
    pred_execute_ok_count = sum(1 for item in results if item.get("pred_execute_ok") is True)
    valid_parses = sum(1 for item in results if item.get("final_candidate_id"))

    for index, sample in enumerate(samples, start=1):
        q_id = str(sample["id"])
        q_text = sample["question"]
        language = sample.get("language", "en")
        gold_sparql = sample["gold_query"]

        print(f"\n[{index}/{len(samples)}] {q_id} ({language})")
        print(f"Question: {q_text}")

        request = QueryRequest(
            request_id=f"{benchmark_name}_{q_id}",
            dataset_id=dataset_id,
            question=q_text,
            language=language,
        )

        try:
            seed_result = syntax_seed_index.get(q_id)
            seeded_from_syntax = seed_result is not None
            inherited_initial_queries: list[dict[str, Any]] = []
            inherited_all_queries: list[dict[str, Any]] = []
            inherited_validation_history: list[dict[str, Any]] = []
            inherited_repair_steps: list[dict[str, Any]] = []
            inherited_decisions: list[dict[str, Any]] = []
            syntax_seed_status: str | None = None
            trace = None

            if seed_result is not None:
                syntax_seed_status = seed_result.get("status")
                inherited_initial_queries = list(seed_result.get("initial_queries", []))
                inherited_all_queries = list(seed_result.get("all_generated_queries", []))
                inherited_validation_history = list(seed_result.get("validation_history", []))
                inherited_repair_steps = list(seed_result.get("repair_steps", []))
                inherited_decisions = list(seed_result.get("decision_history", []))
                seed_query = seed_result.get("candidate_query") or ""
                seed_candidate_id = seed_result.get("final_candidate_id")
                seed_prior_queries = [
                    entry.get("query", "")
                    for entry in inherited_all_queries
                    if entry.get("query") and entry.get("query") != seed_query
                ]

                if seed_result.get("pred_execute_ok") is True and seed_query:
                    trace = pipeline.run_from_executable_candidate(
                        request,
                        seed_query,
                        seed_candidate_id=seed_candidate_id,
                        seed_prior_queries=seed_prior_queries,
                    )
                else:
                    predicted_query = seed_query
                    final_candidate_id = seed_candidate_id
                    final_status = "syntax_seed_unavailable"
            elif args.syntax_seed_results:
                predicted_query = None
                final_candidate_id = None
                final_status = "missing_syntax_seed"
            else:
                trace = pipeline.run(request)

            if trace is not None:
                predicted_query = trace.final_query
                final_candidate_id = trace.final_candidate_id
                final_status = trace.final_status

            gold_ok, gold_raw_result_set, gold_result_set, gold_result_count, gold_error = execute_query_result_set(
                gold_sparql,
                dataset_cfg.endpoint_url,
                config.request_timeout_sec,
            )
            if predicted_query:
                pred_ok, pred_raw_result_set, pred_result_set, pred_result_count, pred_error = execute_query_result_set(
                    predicted_query,
                    dataset_cfg.endpoint_url,
                    config.request_timeout_sec,
                )
            else:
                pred_ok, pred_raw_result_set, pred_result_set, pred_result_count, pred_error = (
                    False,
                    None,
                    None,
                    None,
                    "No available syntax seed for this question.",
                )

            match = gold_ok and pred_ok and gold_result_set == pred_result_set
            gold_answer_items = result_set_to_client_items(gold_raw_result_set) if gold_ok and gold_raw_result_set else {}
            pred_answer_items = result_set_to_client_items(pred_raw_result_set) if pred_ok and pred_raw_result_set else {}
            metrics = compute_set_metrics(gold_answer_items, pred_answer_items)

            if gold_ok:
                gold_execute_ok_count += 1
            if pred_ok:
                pred_execute_ok_count += 1
            if match:
                answer_matches += 1
            if final_candidate_id:
                valid_parses += 1

            print(
                f"Status: {final_status} | match={'YES' if match else 'NO'} | "
                f"gold_ok={gold_ok} pred_ok={pred_ok} F1={metrics['set_F']:.3f}"
            )

            semantic_initial_queries = [
                {
                    "candidate_id": c.candidate_id,
                    "query": c.query,
                    "source": c.source,
                    "repair_iteration": c.repair_iteration,
                    "parent_candidate_id": c.parent_candidate_id,
                }
                for c in getattr(trace, "initial_candidates", [])
            ] if trace is not None else []
            semantic_all_queries = collect_all_generated_queries(trace) if trace is not None else []
            semantic_loop_queries = [
                {
                    "candidate_id": c.candidate_id,
                    "query": c.query,
                    "source": c.source,
                    "repair_iteration": c.repair_iteration,
                }
                for c in getattr(trace, "semantic_loop_candidates", [])
            ] if trace is not None else []
            validation_history = inherited_validation_history + (
                [v.model_dump() for v in trace.validation_history] if trace is not None else []
            )
            judge_history = [f.model_dump() for f in getattr(trace, "judge_history", [])] if trace is not None else []
            decision_history = inherited_decisions + (
                [d.model_dump() for d in trace.decision_history] if trace is not None else []
            )
            repair_steps = inherited_repair_steps + (
                collect_repair_steps(trace) if trace is not None else []
            )

            results.append(
                {
                    "id": q_id,
                    "language": language,
                    "question": q_text,
                    "expected_answers": sample.get("expected_answers", []),
                    "gold_query": gold_sparql,
                    "candidate_query": predicted_query,
                    "final_candidate_id": final_candidate_id,
                    "initial_queries": inherited_initial_queries or semantic_initial_queries,
                    "all_generated_queries": merge_generated_queries(
                        inherited_all_queries, semantic_all_queries
                    ),
                    "semantic_loop_queries": semantic_loop_queries,
                    "validation_history": validation_history,
                    "judge_history": judge_history,
                    "decision_history": decision_history,
                    "repair_steps": repair_steps,
                    "match": match,
                    "status": final_status,
                    "gold_execute_ok": gold_ok,
                    "pred_execute_ok": pred_ok,
                    "gold_result_count": gold_result_count,
                    "pred_result_count": pred_result_count,
                    "gold_error": gold_error,
                    "pred_error": pred_error,
                    "gold_answer_set_raw": gold_raw_result_set,
                    "candidate_answer_set_raw": pred_raw_result_set,
                    "gold_answer_set_client_items": gold_answer_items,
                    "candidate_answer_set_client_items": pred_answer_items,
                    "metrics": metrics,
                    "pipeline_mode": args.pipeline_mode,
                    "config_path": args.config or default_config_path,
                    "base_config_path": args.base_config,
                    "benchmark_path": args.benchmark,
                    "seeded_from_syntax": seeded_from_syntax,
                    "syntax_seed_status": syntax_seed_status,
                    "syntax_seed_results_path": args.syntax_seed_results,
                }
            )
            write_results_checkpoint(out_file, results)
        except Exception as exc:
            logger.error("Error processing %s: %s", q_id, exc)
            results.append(
                {
                    "id": q_id,
                    "language": language,
                    "question": q_text,
                    "expected_answers": sample.get("expected_answers", []),
                    "gold_query": gold_sparql,
                    "candidate_query": None,
                    "final_candidate_id": None,
                    "initial_queries": [],
                    "all_generated_queries": [],
                    "semantic_loop_queries": [],
                    "repair_steps": [],
                    "match": False,
                    "status": "runner_error",
                    "gold_execute_ok": None,
                    "pred_execute_ok": None,
                    "gold_result_count": None,
                    "pred_result_count": None,
                    "gold_error": None,
                    "pred_error": str(exc),
                    "gold_answer_set_raw": None,
                    "candidate_answer_set_raw": None,
                    "gold_answer_set_client_items": {},
                    "candidate_answer_set_client_items": {},
                    "metrics": {"set_P": 0.0, "set_recall": 0.0, "set_F": 0.0},
                    "pipeline_mode": args.pipeline_mode,
                    "config_path": args.config or default_config_path,
                    "base_config_path": args.base_config,
                    "benchmark_path": args.benchmark,
                    "seeded_from_syntax": False,
                    "syntax_seed_status": None,
                    "syntax_seed_results_path": args.syntax_seed_results,
                }
            )
            write_results_checkpoint(out_file, results)

    total_evaluated = len(results)
    denominator = max(target_total, total_evaluated)
    mean_f1 = (
        sum(item["metrics"]["set_F"] for item in results) / len(results)
        if results
        else 0.0
    )

    print("\n" + "=" * 80)
    print("EVALUATION SUMMARY")
    print(f"Total evaluated: {total_evaluated}/{denominator}")
    print(f"Valid parses returned: {valid_parses}/{denominator}")
    print(f"Gold query executions OK: {gold_execute_ok_count}/{denominator}")
    print(f"Predicted query executions OK: {pred_execute_ok_count}/{denominator}")
    print(f"Exact answer-set matches: {answer_matches}/{denominator}")
    print(f"Mean set F1: {mean_f1:.3f}")
    write_results_checkpoint(out_file, results)
    print(f"\nSaved detailed results to {out_file}")


if __name__ == "__main__":
    main()
