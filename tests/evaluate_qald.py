#!/usr/bin/env python3
"""Evaluate the Text2SPARQL repair pipeline against QALD-9 Plus.

Downloads the QALD-9 Plus dataset (JSON), samples N questions,
runs the full pipeline, and compares the final query against the gold SPARQL.

Usage:
    python tests/evaluate_qald.py --samples 10 --language de
"""

import argparse
import json
import logging
import os
import random
import re
import sys
import urllib.request
from collections import Counter
from typing import Any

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
logger = logging.getLogger("qald_eval")

QALD9_PLUS_TRAIN_URL = "https://raw.githubusercontent.com/KGQA/QALD_9_plus/main/data/qald_9_plus_train_dbpedia.json"
QALD9_PLUS_TEST_URL = "https://raw.githubusercontent.com/KGQA/QALD_9_plus/main/data/qald_9_plus_test_dbpedia.json"


def load_question_ids(path: str) -> list[str]:
    """Load a fixed question-id list from JSON."""
    with open(path, "r", encoding="utf-8") as f:
        payload = json.load(f)

    if isinstance(payload, list):
        return [str(x) for x in payload]

    if isinstance(payload, dict):
        ids = payload.get("question_ids")
        if isinstance(ids, list):
            return [str(x) for x in ids]

    raise ValueError(
        f"Unsupported id file format at {path}. "
        "Expected a JSON list or a dict with key 'question_ids'."
    )


def load_seed_results_index(path: str) -> dict[str, dict[str, Any]]:
    """Load prior run results and index them by QALD question id."""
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
    status = item.get("status")
    if status in {"runner_error", "missing_syntax_seed"}:
        return True
    if item.get("gold_execute_ok") is False:
        return True
    return False

def download_dataset(url: str, cache_path: str) -> dict[str, Any]:
    if os.path.exists(cache_path):
        logger.info(f"Loading cached dataset from {cache_path}")
        with open(cache_path, "r", encoding="utf-8") as f:
            return json.load(f)
            
    logger.info(f"Downloading dataset from {url}...")
    req = urllib.request.urlopen(url)
    data = json.loads(req.read().decode("utf-8"))
    
    with open(cache_path, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)
    return data


def load_qald_questions(scope: str) -> list[dict[str, Any]]:
    """Load QALD-9-plus DBpedia questions for the requested split scope."""
    runs_dir = os.path.join(os.path.dirname(__file__), "..", "runs")
    os.makedirs(runs_dir, exist_ok=True)
    train_data = download_dataset(
        QALD9_PLUS_TRAIN_URL,
        os.path.join(runs_dir, "qald_cache_train_dbpedia.json"),
    )
    test_data = download_dataset(
        QALD9_PLUS_TEST_URL,
        os.path.join(runs_dir, "qald_cache_test_dbpedia.json"),
    )

    train_questions = train_data.get("questions", [])
    test_questions = test_data.get("questions", [])

    if scope == "train":
        return train_questions
    if scope == "test":
        return test_questions
    if scope == "full":
        return train_questions + test_questions
    raise ValueError(f"Unsupported QALD scope: {scope}")


def _normalize_binding_value(cell: dict[str, Any]) -> tuple[str, str, str, str]:
    """Normalize one SPARQL JSON binding cell for comparison."""
    return (
        cell.get("type", ""),
        cell.get("value", ""),
        cell.get("datatype", ""),
        cell.get("xml:lang", ""),
    )


def _normalize_result_set(raw_results: dict[str, Any]) -> tuple[str, Any]:
    """Normalize ASK/SELECT-style SPARQL JSON results for stable comparison."""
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
    """Execute a query and return both raw and normalized result sets."""
    try:
        from SPARQLWrapper import SPARQLWrapper, JSON, POST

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


def normalize_gold_query_prefixes(query: str) -> str:
    """Repair trivial missing prefix declarations in gold QALD queries.

    This is applied only to the benchmark gold query before execution, not to
    model predictions. It fixes obvious benchmark-formatting issues such as a
    missing `PREFIX dbo:` declaration while the query body uses `dbo:...`.
    """
    prefix_map = {
        "dbo": "http://dbpedia.org/ontology/",
        "dbr": "http://dbpedia.org/resource/",
        "dbp": "http://dbpedia.org/property/",
        "yago": "http://dbpedia.org/class/yago/",
        "rdf": "http://www.w3.org/1999/02/22-rdf-syntax-ns#",
        "rdfs": "http://www.w3.org/2000/01/rdf-schema#",
        "xsd": "http://www.w3.org/2001/XMLSchema#",
        "foaf": "http://xmlns.com/foaf/0.1/",
    }
    existing = {
        match.group(1).lower()
        for match in re.finditer(r"PREFIX\s+([A-Za-z][A-Za-z0-9_-]*):", query, flags=re.IGNORECASE)
    }
    missing_lines = []
    for prefix, iri in prefix_map.items():
        if re.search(rf"(?<![A-Za-z0-9_-]){re.escape(prefix)}:", query) and prefix not in existing:
            missing_lines.append(f"PREFIX {prefix}: <{iri}>")
    if not missing_lines:
        return query
    return "\n".join(missing_lines) + "\n" + query


def result_set_to_client_items(raw_results: dict[str, Any]) -> dict[str, int]:
    """Flatten a SPARQL JSON result set in the same spirit as the official client."""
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


def compute_set_metrics(
    gold_items: dict[str, int],
    pred_items: dict[str, int],
) -> dict[str, float]:
    """Compute set precision/recall/F1 like the official client does."""
    gold_set = set(gold_items.keys())
    pred_set = set(pred_items.keys())

    if not pred_set:
        precision = 0.0
    else:
        precision = len(gold_set & pred_set) / len(pred_set)

    if not gold_set:
        recall = 0.0
    else:
        recall = len(gold_set & pred_set) / len(gold_set)

    if precision + recall == 0:
        f1 = 0.0
    else:
        f1 = 2 * precision * recall / (precision + recall)

    return {
        "set_P": round(precision, 6),
        "set_recall": round(recall, 6),
        "set_F": round(f1, 6),
    }


def write_results_checkpoint(path: str, results: list[dict[str, Any]]) -> None:
    """Atomically rewrite the current results checkpoint."""
    os.makedirs(os.path.dirname(path), exist_ok=True)
    tmp_path = f"{path}.tmp"
    with open(tmp_path, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)
    os.replace(tmp_path, path)


def collect_all_generated_queries(trace) -> list[dict[str, Any]]:
    """Collect all query candidates seen during a run in generation order."""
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

    for c in getattr(trace, "initial_candidates", []):
        add_entry(
            c.candidate_id,
            c.query,
            c.source,
            c.repair_iteration,
            c.parent_candidate_id,
        )

    for r in getattr(trace, "repair_history", []):
        nc = r.new_candidate
        add_entry(
            nc.candidate_id,
            nc.query,
            nc.source,
            nc.repair_iteration,
            nc.parent_candidate_id,
        )

    return collected


def collect_repair_steps(trace) -> list[dict[str, Any]]:
    """Collect compact repair-step metadata."""
    steps: list[dict[str, Any]] = []
    for r in getattr(trace, "repair_history", []):
        steps.append(
            {
                "old_candidate_id": r.old_candidate_id,
                "new_candidate_id": r.new_candidate.candidate_id,
                "new_query": r.new_candidate.query,
                "action_used": r.action_used,
                "changed": r.changed,
                "diff_summary": r.diff_summary,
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

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--samples",
        type=int,
        default=None,
        help="Optional random sample size. If omitted, evaluate all selected questions.",
    )
    parser.add_argument("--language", type=str, default="en", help="Target language code (en, de, ru, etc.)")
    parser.add_argument("--seed", type=int, default=42, help="Random seed for sampling when no id file is given")
    parser.add_argument(
        "--dataset-scope",
        type=str,
        default="full",
        choices=["train", "test", "full"],
        help="Which DBpedia portion of QALD-9-plus to evaluate.",
    )
    parser.add_argument(
        "--id-file",
        type=str,
        default=None,
        help="Optional JSON file with fixed QALD question IDs to evaluate in order",
    )
    parser.add_argument(
        "--results-out",
        type=str,
        default=None,
        help="Optional output path for the detailed JSON results",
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
    args = parser.parse_args()

    if args.syntax_seed_results and args.pipeline_mode != "full":
        raise ValueError("--syntax-seed-results is supported only with --pipeline-mode full")

    # Load config and pipeline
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
    dataset_id = "https://text2sparql.aksw.org/2026/dbpedia/"
    dataset_cfg = load_dataset_config(dataset_id, config)

    questions = load_qald_questions(args.dataset_scope)
    if not questions:
        logger.error("No questions found in dataset!")
        sys.exit(1)

    # Sample randomly unless a fixed ID file is provided.
    if args.id_file:
        selected_ids = load_question_ids(args.id_file)
        question_map = {str(q["id"]): q for q in questions}
        sampled = [question_map[qid] for qid in selected_ids if qid in question_map]
        logger.info(
            "Loaded %d fixed questions from %s",
            len(sampled), args.id_file,
        )
    else:
        if args.samples is None:
            sampled = questions
            logger.info(
                "Evaluating the full QALD-9-plus DBpedia %s set (%d questions)",
                args.dataset_scope,
                len(sampled),
            )
        else:
            random.seed(args.seed)
            sampled = random.sample(questions, min(args.samples, len(questions)))
    target_total = len(sampled)
    
    out_file = args.results_out or os.path.join(
        os.path.dirname(__file__), "..", "runs", "qald_eval_results.json"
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

    sampled = [q for q in sampled if str(q["id"]) not in completed_ids]

    answer_matches = sum(1 for item in results if item.get("match") is True)
    valid_parses = sum(1 for item in results if item.get("final_candidate_id"))
    gold_execute_ok_count = sum(1 for item in results if item.get("gold_execute_ok") is True)
    pred_execute_ok_count = sum(1 for item in results if item.get("pred_execute_ok") is True)

    print(
        f"\nEvaluating on {len(sampled)} remaining questions in language '{args.language}' "
        f"(already completed: {len(results)}):"
    )
    print("=" * 80)

    for i, q in enumerate(sampled):
        q_id = q["id"]
        
        # Extract question string for target language
        q_text = None
        for lang_obj in q["question"]:
            if lang_obj["language"] == args.language:
                q_text = lang_obj["string"]
                break
                
        # Fallback to English if target language missing
        if not q_text:
            for lang_obj in q["question"]:
                if lang_obj["language"] == "en":
                    q_text = lang_obj["string"]
                    break
        
        gold_sparql = normalize_gold_query_prefixes(q["query"]["sparql"])
        
        print(f"\n[{i+1}/{len(sampled)}] Auto-Translation & Pipeline Run")
        print(f"Question ({args.language}): {q_text}")
        
        request = QueryRequest(
            request_id=f"qald_{q_id}",
            dataset_id=dataset_id,
            question=q_text,
            language=args.language
        )
        
        try:
            seed_result = syntax_seed_index.get(str(q_id))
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
                
            pred_preview = (predicted_query[:100] + "...") if predicted_query else "<no query>"
            print(f"Predicted: {pred_preview}")
            print(f"Gold:      {gold_sparql[:100]}...")
            print(
                f"Match:     {'YES' if match else 'NO'} "
                f"(Status: {final_status}, gold_ok={gold_ok}, pred_ok={pred_ok}, "
                f"F1={metrics['set_F']:.3f})"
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
            
            results.append({
                "id": q_id,
                "question": q_text,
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
                "seeded_from_syntax": seeded_from_syntax,
                "syntax_seed_status": syntax_seed_status,
                "syntax_seed_results_path": args.syntax_seed_results,
                "dataset_scope": args.dataset_scope,
            })
            write_results_checkpoint(out_file, results)
            
        except Exception as e:
            logger.error(f"Error processing {q_id}: {e}")
            results.append({
                "id": q_id,
                "question": q_text,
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
                "pred_error": str(e),
                "gold_answer_set_raw": None,
                "candidate_answer_set_raw": None,
                "gold_answer_set_client_items": {},
                "candidate_answer_set_client_items": {},
                "metrics": {"set_P": 0.0, "set_recall": 0.0, "set_F": 0.0},
                "pipeline_mode": args.pipeline_mode,
                "config_path": args.config or default_config_path,
                "dataset_scope": args.dataset_scope,
            })
            write_results_checkpoint(out_file, results)

    total_evaluated = len(results)
    denominator = max(target_total, total_evaluated)
    print("\n" + "=" * 80)
    print("EVALUATION SUMMARY")
    print(f"Total evaluated: {total_evaluated}/{denominator}")
    print(f"Valid parses returned: {valid_parses}/{denominator}")
    print(f"Gold query executions OK: {gold_execute_ok_count}/{denominator}")
    print(f"Predicted query executions OK: {pred_execute_ok_count}/{denominator}")
    print(f"Answer matches by execution: {answer_matches}/{denominator}")
    
    # Final save (also useful if nothing was processed).
    write_results_checkpoint(out_file, results)
    print(f"\nSaved detailed results to {out_file}")

if __name__ == "__main__":
    main()
