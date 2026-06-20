#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import os
import sys
from typing import Any

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
sys.path.insert(0, ROOT)

from src.config import RuntimeConfig, load_config
from src.datasets import load_dataset_config
from tests.evaluate_local_benchmark import load_benchmark
from tests.evaluate_qald import (
    compute_set_metrics,
    execute_query_result_set,
    is_retryable_existing_result,
    load_existing_results,
    load_qald_questions,
    normalize_gold_query_prefixes,
    result_set_to_client_items,
    write_results_checkpoint,
)


def load_question_map(
    *,
    benchmark_path: str | None,
    dataset_scope: str,
) -> tuple[dict[str, dict[str, Any]], str]:
    if benchmark_path:
        benchmark = load_benchmark(benchmark_path)
        question_map = {str(sample["id"]): sample for sample in benchmark["samples"]}
        dataset_id = benchmark["dataset_id"]
        return question_map, dataset_id

    question_map = {str(q["id"]): q for q in load_qald_questions(dataset_scope)}
    dataset_id = "https://text2sparql.aksw.org/2026/dbpedia/"
    return question_map, dataset_id


def gold_query_for_item(item: dict[str, Any], *, benchmark_mode: bool) -> str:
    if benchmark_mode:
        return item["gold_query"]
    return normalize_gold_query_prefixes(item["query"]["sparql"])


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--syntax-results", required=True, help="Syntax-only master results JSON")
    parser.add_argument("--results-out", required=True, help="Output JSON for derived one-shot results")
    parser.add_argument(
        "--dataset-scope",
        default="full",
        choices=["train", "test", "full"],
        help="Which DBpedia portion of QALD-9-plus the syntax results were produced on.",
    )
    parser.add_argument(
        "--benchmark",
        default=None,
        help="Optional local benchmark JSON/YAML; when set, derive one-shot for benchmark samples instead of QALD.",
    )
    parser.add_argument(
        "--base-config",
        default=os.path.join(ROOT, "configs", "default.yaml"),
        help="Base config used to resolve endpoint and timeout",
    )
    args = parser.parse_args()

    config = load_config(args.base_config) if os.path.exists(args.base_config) else RuntimeConfig()
    question_map, dataset_id = load_question_map(
        benchmark_path=args.benchmark,
        dataset_scope=args.dataset_scope,
    )
    dataset_cfg = load_dataset_config(dataset_id, config)
    benchmark_mode = args.benchmark is not None

    with open(args.syntax_results, "r", encoding="utf-8") as f:
        syntax_results = json.load(f)
    if not isinstance(syntax_results, list):
        raise ValueError("Syntax results JSON must be a list")

    existing_results = load_existing_results(args.results_out)
    derived_results = [item for item in existing_results if not is_retryable_existing_result(item)]
    completed_ids = {str(item.get("id")) for item in derived_results if item.get("id") is not None}

    for item in syntax_results:
        q_id = str(item["id"])
        if q_id in completed_ids:
            continue
        q = question_map[q_id]
        gold_sparql = gold_query_for_item(q, benchmark_mode=benchmark_mode)
        initial_queries = item.get("initial_queries", [])
        initial_query = initial_queries[0]["query"] if initial_queries else ""
        initial_candidate_id = initial_queries[0].get("candidate_id") if initial_queries else None

        gold_ok, gold_raw_result_set, gold_result_set, gold_result_count, gold_error = execute_query_result_set(
            gold_sparql,
            dataset_cfg.endpoint_url,
            config.request_timeout_sec,
        )
        pred_ok, pred_raw_result_set, pred_result_set, pred_result_count, pred_error = execute_query_result_set(
            initial_query,
            dataset_cfg.endpoint_url,
            config.request_timeout_sec,
        )

        match = gold_ok and pred_ok and gold_result_set == pred_result_set
        gold_answer_items = result_set_to_client_items(gold_raw_result_set) if gold_ok and gold_raw_result_set else {}
        pred_answer_items = result_set_to_client_items(pred_raw_result_set) if pred_ok and pred_raw_result_set else {}
        metrics = compute_set_metrics(gold_answer_items, pred_answer_items)

        derived_results.append(
            {
                "id": q_id,
                "question": item.get("question"),
                "gold_query": gold_sparql,
                "candidate_query": initial_query,
                "final_candidate_id": initial_candidate_id,
                "initial_queries": initial_queries[:1],
                "all_generated_queries": initial_queries[:1],
                "semantic_loop_queries": [],
                "validation_history": [],
                "judge_history": [],
                "decision_history": [],
                "repair_steps": [],
                "match": match,
                "status": "raw_generated",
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
                "pipeline_mode": "generate_once_raw_derived",
                "config_path": args.base_config,
                "derived_from_syntax_results": args.syntax_results,
                "dataset_scope": args.dataset_scope,
                "benchmark_path": args.benchmark,
            }
        )

        write_results_checkpoint(args.results_out, derived_results)

    write_results_checkpoint(args.results_out, derived_results)


if __name__ == "__main__":
    main()
