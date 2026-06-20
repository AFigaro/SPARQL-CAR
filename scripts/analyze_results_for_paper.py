#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
import json
import math
import re
import sys
from collections import Counter, defaultdict
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from statistics import mean, median
from typing import Any

import numpy as np
import yaml


SCRIPT_PATH = Path(__file__).resolve()
ROOT = SCRIPT_PATH.parents[1]
RESULTS_ROOT = ROOT / "research_suite" / "results"
DEFAULT_OUT = ROOT / "results"
PAPER_DRAFT = ROOT / "paper_sections_draft.tex"
QALD_CACHE_PATH = ROOT / "artefacts" / "qald_budget_query_cache.json"

DATASET_ORDER = ["qald", "db26", "ck26"]
MODEL_ORDER = ["qwen", "gpt"]
CONDITION_ORDER = [
    "one_shot",
    "syntax_only",
    "single_judge",
    "parallel_judges",
    "sequential_judges",
]
SEMANTIC_ONLY_ORDER = [
    "single_judge",
    "parallel_judges",
    "sequential_judges",
]

DATASET_LABELS = {
    "qald": "QALD-9-plus",
    "db26": "DBpedia 2026",
    "ck26": "Corporate 2026",
}
MODEL_LABELS = {
    "qwen": "Qwen",
    "gpt": "GPT",
}
MODEL_LONG_LABELS = {
    "qwen": "Qwen2.5-Coder-32B-Instruct-AWQ",
    "gpt": "GPT-5-mini",
}
CONDITION_LABELS = {
    "one_shot": "One-shot",
    "syntax_only": "Syntax-only",
    "single_judge": "Single judge",
    "parallel_judges": "Parallel judges",
    "sequential_judges": "Sequential judges",
}

RESULT_FILE_PATTERNS = {
    "one_shot": "{model}_{dataset}_one_shot.json",
    "syntax_only": "{model}_{dataset}_syntax_only_10.json",
    "single_judge": "{model}_{dataset}_single_judge_10_10.json",
    "parallel_judges": "{model}_{dataset}_parallel_judges_10_10.json",
    "sequential_judges": "{model}_{dataset}_sequential_judges_10_10.json",
}

LOG_PATHS = {
    ("qwen", "qald"): RESULTS_ROOT / "qwen" / "qald" / "qwen_qald_remaining_suite.log",
    ("gpt", "qald"): RESULTS_ROOT / "gpt" / "qald" / "gpt_qald_remaining_suite.log",
    ("qwen", "db26"): RESULTS_ROOT / "qwen" / "db26" / "qwen_db26_suite.log",
    ("gpt", "db26"): RESULTS_ROOT / "gpt" / "db26" / "gpt_db26_suite.log",
    ("qwen", "ck26"): RESULTS_ROOT / "qwen" / "ck26" / "qwen_ck26_suite.log",
    ("gpt", "ck26"): RESULTS_ROOT / "gpt" / "ck26" / "gpt_ck26_suite.log",
}

MERGED_BASE_CONFIGS = {
    ("qwen", "qald"): RESULTS_ROOT / "qwen" / "qald" / ".merged_base_hf.yaml",
    ("gpt", "qald"): RESULTS_ROOT / "gpt" / "qald" / ".merged_base_hf.yaml",
    ("qwen", "db26"): RESULTS_ROOT / "qwen" / "db26" / ".merged_base_hf.yaml",
    ("gpt", "db26"): RESULTS_ROOT / "gpt" / "db26" / ".merged_base_hf.yaml",
    ("qwen", "ck26"): RESULTS_ROOT / "qwen" / "ck26" / ".merged_base_hf.yaml",
    ("gpt", "ck26"): RESULTS_ROOT / "gpt" / "ck26" / ".merged_base_hf.yaml",
}

LOCAL_ENDPOINTS = {
    "qald": "http://localhost:8890/sparql",
    "db26": "http://localhost:8890/sparql",
    "ck26": "http://127.0.0.1:8891/sparql",
}

BOOTSTRAP_REPS = 10_000
BOOTSTRAP_SEED = 20260523
EXACT_TOL = 1e-9

STEP_MARKER_RE = re.compile(
    r"step=(parallel_judges_stop_on_ok|sequential_judges_stop_on_ok|single_judge|parallel_judges|sequential_judges|one_shot|syntax_only)"
)
TIME_PREFIX_RE = re.compile(r"(\d{2}):(\d{2}):(\d{2}) \[")


sys.path.insert(0, str(ROOT))
from tests.evaluate_local_benchmark import compute_set_metrics, execute_query_result_set, result_set_to_client_items  # noqa: E402


@dataclass
class RuntimeStats:
    available: bool
    mean_seconds: float | None
    median_seconds: float | None
    total_minutes: float | None
    duration_source: str
    note: str | None = None


def ensure_dir(path: Path) -> None:
    path.mkdir(parents=True, exist_ok=True)


def norm_query(query: str | None) -> str:
    return re.sub(r"\s+", " ", (query or "").strip())


def load_results(model: str, dataset: str, condition: str, root: Path) -> list[dict[str, Any]]:
    path = root / model / dataset / RESULT_FILE_PATTERNS[condition].format(model=model, dataset=dataset)
    return json.loads(path.read_text())


def write_csv(path: Path, rows: list[dict[str, Any]], fieldnames: list[str]) -> None:
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def question_identity(row: dict[str, Any]) -> tuple[str, str]:
    return (str(row.get("id", "")), (row.get("question") or "").strip())


def aligned_row_pairs(
    left_rows: list[dict[str, Any]],
    right_rows: list[dict[str, Any]],
) -> list[tuple[dict[str, Any], dict[str, Any]]]:
    if len(left_rows) != len(right_rows):
        raise ValueError(f"Unaligned result lengths: {len(left_rows)} vs {len(right_rows)}")
    out: list[tuple[dict[str, Any], dict[str, Any]]] = []
    for idx, (left, right) in enumerate(zip(left_rows, right_rows)):
        if question_identity(left) != question_identity(right):
            raise ValueError(
                "Question alignment mismatch at row "
                f"{idx}: {question_identity(left)!r} vs {question_identity(right)!r}"
            )
        out.append((left, right))
    return out


def observed_mean_f1(rows: list[dict[str, Any]]) -> float:
    return float(mean(float((row.get("metrics") or {}).get("set_F", 0.0)) for row in rows))


def parse_current_table2_expected(path: Path) -> dict[tuple[str, str, str], float]:
    if not path.exists():
        raise FileNotFoundError(f"Paper draft not found: {path}")

    dataset_cols = [
        ("qald", "qwen"),
        ("qald", "gpt"),
        ("db26", "qwen"),
        ("db26", "gpt"),
        ("ck26", "qwen"),
        ("ck26", "gpt"),
    ]
    condition_map = {
        "One-shot": "one_shot",
        "Syntax-only": "syntax_only",
        "Single judge": "single_judge",
        "Parallel judges": "parallel_judges",
        "Sequential judges": "sequential_judges",
    }

    expected: dict[tuple[str, str, str], float] = {}
    for raw_line in path.read_text(encoding="utf-8").splitlines():
        if "&" not in raw_line or "\\\\" not in raw_line:
            continue
        line = raw_line.strip()
        condition_name = None
        for key in condition_map:
            if line.startswith(key):
                condition_name = condition_map[key]
                break
        if condition_name is None:
            continue
        cells = [part.strip() for part in line.split("&")]
        if len(cells) < 7:
            continue
        for (dataset, model), cell in zip(dataset_cols, cells[1:7]):
            cell = cell.replace("\\textbf{", "").replace("}", "")
            match = re.search(r"([0-9]+\.[0-9]+)", cell)
            if not match:
                raise ValueError(f"Failed to parse Table 2 cell: {cell!r}")
            expected[(dataset, model, condition_name)] = float(match.group(1))
    if len(expected) != len(dataset_cols) * len(condition_map):
        raise ValueError(f"Parsed only {len(expected)} Table 2 cells from {path}")
    return expected


def write_reproduction_error(path: Path, mismatches: list[str]) -> None:
    text = "# Table 2 Reproduction Error\n\n"
    text += "The stored result JSONs do not reproduce the current Table 2 point estimates within the allowed tolerance of 0.005.\n\n"
    text += "Mismatches:\n"
    for line in mismatches:
        text += f"- {line}\n"
    path.write_text(text, encoding="utf-8")


def build_bootstrap_index_bank(results_root: Path) -> dict[str, np.ndarray]:
    rng = np.random.default_rng(BOOTSTRAP_SEED)
    bank: dict[str, np.ndarray] = {}
    for dataset in DATASET_ORDER:
        sample_rows = load_results("qwen", dataset, "one_shot", results_root)
        n = len(sample_rows)
        bank[dataset] = rng.integers(0, n, size=(BOOTSTRAP_REPS, n), endpoint=False)
    return bank


def compute_table2(
    results_root: Path,
    out_dir: Path,
) -> tuple[list[dict[str, Any]], str]:
    expected = parse_current_table2_expected(PAPER_DRAFT)
    mismatches: list[str] = []
    observed_means: dict[tuple[str, str, str], float] = {}

    for dataset in DATASET_ORDER:
        for model in MODEL_ORDER:
            for condition in CONDITION_ORDER:
                rows = load_results(model, dataset, condition, results_root)
                value = observed_mean_f1(rows)
                observed_means[(dataset, model, condition)] = value
                ref = expected[(dataset, model, condition)]
                if abs(value - ref) > 0.005:
                    mismatches.append(
                        f"{DATASET_LABELS[dataset]} / {MODEL_LONG_LABELS[model]} / {CONDITION_LABELS[condition]}: "
                        f"observed={value:.6f}, current_table={ref:.6f}"
                    )

    error_path = out_dir / "ERROR_table2_reproduction.md"
    if mismatches:
        write_reproduction_error(error_path, mismatches)
        raise RuntimeError(f"Table 2 reproduction failed; see {error_path}")
    if error_path.exists():
        error_path.unlink()

    bank = build_bootstrap_index_bank(results_root)
    csv_rows: list[dict[str, Any]] = []
    cell_payload: dict[tuple[str, str, str], tuple[float, float, float]] = {}

    for dataset in DATASET_ORDER:
        indices = bank[dataset]
        n = indices.shape[1]
        for model in MODEL_ORDER:
            for condition in CONDITION_ORDER:
                rows = load_results(model, dataset, condition, results_root)
                values = np.asarray([float((row.get("metrics") or {}).get("set_F", 0.0)) for row in rows], dtype=float)
                sample_means = values[indices].mean(axis=1)
                point = float(values.mean())
                low = float(np.quantile(sample_means, 0.025))
                high = float(np.quantile(sample_means, 0.975))
                cell_payload[(dataset, model, condition)] = (point, low, high)
                csv_rows.append(
                    {
                        "dataset": DATASET_LABELS[dataset],
                        "n_questions": n,
                        "model": MODEL_LONG_LABELS[model],
                        "condition": CONDITION_LABELS[condition],
                        "mean_f1": f"{point:.6f}",
                        "ci95_low": f"{low:.6f}",
                        "ci95_high": f"{high:.6f}",
                        "bootstrap_reps": BOOTSTRAP_REPS,
                        "seed": BOOTSTRAP_SEED,
                    }
                )

    best_conditions: dict[tuple[str, str], str] = {}
    for dataset in DATASET_ORDER:
        for model in MODEL_ORDER:
            best_conditions[(dataset, model)] = max(
                CONDITION_ORDER,
                key=lambda cond: cell_payload[(dataset, model, cond)][0],
            )

    latex_lines = [
        "\\begin{table*}[t]",
        "\\centering",
        "\\scriptsize",
        "\\setlength{\\tabcolsep}{4pt}",
        "\\begin{tabular}{lcccccc}",
        "\\toprule",
        "& \\multicolumn{2}{c}{\\textbf{QALD-9-plus}} & \\multicolumn{2}{c}{\\textbf{DBpedia 2026}} & \\multicolumn{2}{c}{\\textbf{Corporate 2026}} \\\\",
        "\\cmidrule(lr){2-3}\\cmidrule(lr){4-5}\\cmidrule(lr){6-7}",
        "\\textbf{Condition} & Qwen & GPT & Qwen & GPT & Qwen & GPT \\\\",
        "\\midrule",
    ]

    for condition in CONDITION_ORDER:
        row_cells = [CONDITION_LABELS[condition]]
        for dataset in DATASET_ORDER:
            for model in MODEL_ORDER:
                point, low, high = cell_payload[(dataset, model, condition)]
                point_str = f"{point:.2f}"
                if best_conditions[(dataset, model)] == condition:
                    point_str = f"\\textbf{{{point_str}}}"
                row_cells.append(f"{point_str} [{low:.2f}, {high:.2f}]")
        latex_lines.append(" & ".join(row_cells) + " \\\\")

    latex_lines.extend(
        [
            "\\bottomrule",
            "\\end{tabular}",
            "\\caption{Table 2 with 95\\% bootstrap confidence intervals over questions. Point estimates are the observed mean per-question F1-on-execution from the saved evaluator outputs; intervals are percentile bootstrap intervals with 10{,}000 resamples. Bold marks the best mean F1 for each dataset--model column.}",
            "\\label{tab:table2-f1-ci}",
            "\\end{table*}",
        ]
    )
    return csv_rows, "\n".join(latex_lines) + "\n"


def verdict_to_accept(verdict: str | None) -> bool | None:
    normalized = (verdict or "").strip().lower()
    if normalized in {"yes", "correct", "true", "ok"}:
        return True
    if normalized in {"no", "incorrect", "false", "bad", "suspicious"}:
        return False
    return None


def load_qald_cache() -> dict[str, dict[str, int]]:
    if not QALD_CACHE_PATH.exists():
        return {}
    return json.loads(QALD_CACHE_PATH.read_text())


def score_query_from_gold_items(
    dataset: str,
    question_row: dict[str, Any],
    query: str,
    endpoint_cache: dict[tuple[str, str, str], float | None],
) -> float | None:
    key = (dataset, str(question_row.get("id")), norm_query(query))
    if key in endpoint_cache:
        return endpoint_cache[key]

    endpoint = LOCAL_ENDPOINTS[dataset]
    ok, raw, _norm, _count, _err = execute_query_result_set(query, endpoint, 60)
    pred_items = result_set_to_client_items(raw) if ok and raw else {}
    gold_items = question_row.get("gold_answer_set_client_items") or {}
    metrics = compute_set_metrics(gold_items, pred_items)
    endpoint_cache[key] = float(metrics["set_F"])
    return endpoint_cache[key]


def compute_single_judge_diagnostics(
    results_root: Path,
) -> tuple[list[dict[str, Any]], str, list[str]]:
    rows_out: list[dict[str, Any]] = []
    missing_notes: list[str] = []
    endpoint_cache: dict[tuple[str, str, str], float | None] = {}

    latex_lines = [
        "\\begin{table}[t]",
        "\\centering",
        "\\scriptsize",
        "\\setlength{\\tabcolsep}{4pt}",
        "\\begin{tabular}{llcccc}",
        "\\toprule",
        "Dataset & Model & $N$ & Incorrect caught $\\uparrow$ & Correct preserved $\\uparrow$ & First repair improved $\\uparrow$ \\\\",
        "\\midrule",
    ]

    for dataset in DATASET_ORDER:
        qald_cache = load_qald_cache() if dataset == "qald" else {}
        for model in MODEL_ORDER:
            syntax_rows = load_results(model, dataset, "syntax_only", results_root)
            single_rows = load_results(model, dataset, "single_judge", results_root)
            pairs = aligned_row_pairs(syntax_rows, single_rows)

            n_entered = 0
            n_correct_first = 0
            n_incorrect_first = 0
            n_rejected_first = 0
            rejected_incorrect = 0
            accepted_correct = 0
            rejected_with_repair = 0
            rejected_without_repair = 0
            improved_after_first_repair = 0
            missing_first_repair_scores = 0

            for syntax_row, single_row in pairs:
                semantic_candidates = single_row.get("semantic_loop_queries") or []
                if not semantic_candidates:
                    continue
                n_entered += 1

                first_query = semantic_candidates[0].get("query") or ""
                first_query_norm = norm_query(first_query)
                syntax_query_norm = norm_query(syntax_row.get("candidate_query"))

                first_f1: float | None = None
                if dataset in {"db26", "ck26"} and first_query_norm == syntax_query_norm:
                    first_f1 = float((syntax_row.get("metrics") or {}).get("set_F", 0.0))
                elif dataset == "qald" and first_query_norm in qald_cache:
                    pred_items = qald_cache[first_query_norm]
                    gold_items = single_row.get("gold_answer_set_client_items") or {}
                    first_f1 = float(compute_set_metrics(gold_items, pred_items)["set_F"])
                else:
                    first_f1 = score_query_from_gold_items(dataset, single_row, first_query, endpoint_cache)

                if first_f1 is None:
                    raise RuntimeError(
                        f"Unable to score first semantic candidate for {dataset}/{model}/{single_row.get('id')}"
                    )

                first_is_correct = abs(first_f1 - 1.0) <= EXACT_TOL
                first_is_incorrect = first_f1 < 1.0 - EXACT_TOL
                if first_is_correct:
                    n_correct_first += 1
                elif first_is_incorrect:
                    n_incorrect_first += 1

                first_feedback = (single_row.get("judge_history") or [None])[0]
                first_verdict = verdict_to_accept(first_feedback.get("verdict") if isinstance(first_feedback, dict) else None)
                if first_verdict is None:
                    raise RuntimeError(
                        f"Unknown first-judge verdict for {dataset}/{model}/{single_row.get('id')}: {first_feedback}"
                    )

                if not first_verdict:
                    n_rejected_first += 1
                    if first_is_incorrect:
                        rejected_incorrect += 1
                elif first_verdict and first_is_correct:
                    accepted_correct += 1

                semantic_steps = [step for step in (single_row.get("repair_steps") or []) if step.get("action_used") != "syntax_fix"]
                if not first_verdict:
                    if semantic_steps:
                        rejected_with_repair += 1
                        repaired_query = semantic_steps[0].get("new_query") or ""
                        repaired_f1: float | None = None

                        if norm_query(repaired_query) == norm_query(single_row.get("candidate_query")):
                            repaired_f1 = float((single_row.get("metrics") or {}).get("set_F", 0.0))
                        elif dataset == "qald" and norm_query(repaired_query) in qald_cache:
                            pred_items = qald_cache[norm_query(repaired_query)]
                            gold_items = single_row.get("gold_answer_set_client_items") or {}
                            repaired_f1 = float(compute_set_metrics(gold_items, pred_items)["set_F"])
                        elif dataset in {"qald", "db26"}:
                            repaired_f1 = score_query_from_gold_items(dataset, single_row, repaired_query, endpoint_cache)
                        else:
                            repaired_f1 = None

                        if repaired_f1 is None:
                            missing_first_repair_scores += 1
                        elif repaired_f1 > first_f1 + EXACT_TOL:
                            improved_after_first_repair += 1
                    else:
                        rejected_without_repair += 1

            incorrect_catch_rate = (
                rejected_incorrect / n_incorrect_first if n_incorrect_first else None
            )
            correct_preservation_rate = (
                accepted_correct / n_correct_first if n_correct_first else None
            )
            if rejected_with_repair and missing_first_repair_scores == 0:
                first_repair_improvement_rate: float | str | None = (
                    improved_after_first_repair / rejected_with_repair
                )
            else:
                first_repair_improvement_rate = None
                if rejected_with_repair:
                    missing_notes.append(
                        f"{DATASET_LABELS[dataset]} / {MODEL_LONG_LABELS[model]}: "
                        f"first repaired candidate F1 unavailable for {missing_first_repair_scores}/{rejected_with_repair} rejected repaired cases."
                    )

            row = {
                "dataset": DATASET_LABELS[dataset],
                "model": MODEL_LONG_LABELS[model],
                "n_questions_entering_semantic_loop": n_entered,
                "n_correct_first_candidates": n_correct_first,
                "n_incorrect_first_candidates": n_incorrect_first,
                "n_rejected_first_candidates": n_rejected_first,
                "error_catch_rate": "" if incorrect_catch_rate is None else f"{incorrect_catch_rate:.6f}",
                "correct_preservation_rate": "" if correct_preservation_rate is None else f"{correct_preservation_rate:.6f}",
                "first_repair_improvement_rate": "" if first_repair_improvement_rate is None else f"{float(first_repair_improvement_rate):.6f}",
                "n_rejected_without_repair_attempt": rejected_without_repair,
            }
            rows_out.append(row)

            def pct_with_counts(num: int, den: int, rate: float | None) -> str:
                if den == 0 or rate is None:
                    return "--"
                return f"{100.0 * rate:.1f}\\% ({num}/{den})"

            first_repair_cell = (
                "--"
                if first_repair_improvement_rate is None
                else f"{100.0 * float(first_repair_improvement_rate):.1f}\\% ({improved_after_first_repair}/{rejected_with_repair})"
            )

            latex_lines.append(
                f"{DATASET_LABELS[dataset]} & {MODEL_LABELS[model]} & {n_entered} & "
                f"{pct_with_counts(rejected_incorrect, n_incorrect_first, incorrect_catch_rate)} & "
                f"{pct_with_counts(accepted_correct, n_correct_first, correct_preservation_rate)} & "
                f"{first_repair_cell} \\\\"
            )

    latex_lines.extend(
        [
            "\\bottomrule",
            "\\end{tabular}",
            "\\caption{Single-judge diagnostics based on the first semantic-judge decision per question. For the first-repair column, CK26 rows are left blank when the immediate repaired candidate could not be rescored exactly from the saved artifacts and currently available endpoints.}",
            "\\label{tab:single-judge-diagnostics}",
            "\\end{table}",
        ]
    )
    return rows_out, "\n".join(latex_lines) + "\n", missing_notes


def parse_hms_prefix(line: str) -> int | None:
    match = TIME_PREFIX_RE.search(line)
    if not match:
        return None
    h, m, s = map(int, match.groups())
    return h * 3600 + m * 60 + s


def extract_condition_segments(log_path: Path) -> dict[str, list[str]]:
    lines = log_path.read_text(errors="ignore").splitlines()
    markers: list[tuple[int, str]] = []
    for idx, line in enumerate(lines):
        marker = STEP_MARKER_RE.search(line)
        if marker:
            markers.append((idx, marker.group(1)))

    segments: dict[str, list[str]] = {}
    for pos, (start_idx, condition) in enumerate(markers):
        end_idx = markers[pos + 1][0] if pos + 1 < len(markers) else len(lines)
        segments[condition] = lines[start_idx:end_idx]
    return segments


def timestamps_for_segment(lines: list[str]) -> list[tuple[str, int]]:
    out: list[tuple[str, int]] = []
    day_offset = 0
    prev: int | None = None
    for line in lines:
        t = parse_hms_prefix(line)
        if t is None:
            continue
        if prev is not None and t < prev:
            day_offset += 24 * 3600
        absolute = t + day_offset
        prev = t
        out.append((line, absolute))
    return out


def compute_runtime_for_condition(
    log_path: Path,
    condition: str,
    rows: list[dict[str, Any]],
) -> RuntimeStats:
    if not log_path.exists():
        return RuntimeStats(False, None, None, None, "missing_log", f"Log not found: {log_path}")

    segments = extract_condition_segments(log_path)
    if condition not in segments:
        return RuntimeStats(False, None, None, None, "missing_segment", f"No log segment for {condition} in {log_path.name}")

    lines = segments[condition]
    timestamped = timestamps_for_segment(lines)
    start_times = [ts for line, ts in timestamped if "Starting pipeline for request" in line]
    expected_starts = sum(1 for row in rows if row.get("status") != "syntax_seed_unavailable")
    if len(start_times) != expected_starts:
        return RuntimeStats(
            False,
            None,
            None,
            None,
            "missing_log_coverage",
            f"{log_path.name}:{condition} has {len(start_times)} question starts, expected {expected_starts}",
        )

    if not timestamped:
        return RuntimeStats(
            False,
            None,
            None,
            None,
            "missing_timestamps",
            f"{log_path.name}:{condition} has no timestamped log lines",
        )

    segment_end = timestamped[-1][1]

    durations_started: list[float] = []
    for idx, start in enumerate(start_times):
        next_boundary = start_times[idx + 1] if idx + 1 < len(start_times) else segment_end
        durations_started.append(float(max(next_boundary - start, 0)))

    skipped = len(rows) - expected_starts
    durations = durations_started + [0.0] * skipped
    return RuntimeStats(
        available=True,
        mean_seconds=float(mean(durations)) if durations else 0.0,
        median_seconds=float(median(durations)) if durations else 0.0,
        total_minutes=float(sum(durations_started) / 60.0),
        duration_source="suite_log_question_boundaries",
    )


def compute_workload_runtime(
    results_root: Path,
) -> tuple[list[dict[str, Any]], str, list[str]]:
    csv_rows: list[dict[str, Any]] = []
    missing_notes: list[str] = []

    latex_lines = [
        "\\begin{table*}[t]",
        "\\centering",
        "\\scriptsize",
        "\\setlength{\\tabcolsep}{4pt}",
        "\\begin{tabular}{llccc}",
        "\\toprule",
        "Dataset & Model & Single (J / R / Time) & Parallel (J / R / Time) & Sequential (J / R / Time) \\\\",
        "\\midrule",
    ]

    runtime_grid: dict[tuple[str, str, str], RuntimeStats] = {}
    workload_grid: dict[tuple[str, str, str], tuple[float, float]] = {}

    for dataset in DATASET_ORDER:
        for model in MODEL_ORDER:
            log_path = LOG_PATHS[(model, dataset)]
            for condition in SEMANTIC_ONLY_ORDER:
                rows = load_results(model, dataset, condition, results_root)
                n = len(rows)
                judge_calls = sum(len(row.get("judge_history") or []) for row in rows) / n if n else 0.0
                repair_calls = (
                    sum(
                        sum(1 for step in (row.get("repair_steps") or []) if step.get("action_used") != "syntax_fix")
                        for row in rows
                    )
                    / n
                    if n
                    else 0.0
                )
                workload_grid[(dataset, model, condition)] = (judge_calls, repair_calls)

                runtime = compute_runtime_for_condition(log_path, condition, rows)
                runtime_grid[(dataset, model, condition)] = runtime
                if not runtime.available and runtime.note:
                    missing_notes.append(runtime.note)

                csv_rows.append(
                    {
                        "dataset": DATASET_LABELS[dataset],
                        "model": MODEL_LONG_LABELS[model],
                        "condition": CONDITION_LABELS[condition],
                        "n_questions": n,
                        "mean_semantic_judge_calls_per_question": f"{judge_calls:.6f}",
                        "mean_semantic_repair_calls_per_question": f"{repair_calls:.6f}",
                        "mean_wall_time_seconds_per_question": "" if runtime.mean_seconds is None else f"{runtime.mean_seconds:.6f}",
                        "median_wall_time_seconds_per_question": "" if runtime.median_seconds is None else f"{runtime.median_seconds:.6f}",
                        "total_wall_time_minutes": "" if runtime.total_minutes is None else f"{runtime.total_minutes:.6f}",
                        "duration_source": runtime.duration_source,
                    }
                )

    def cell(dataset: str, model: str, condition: str) -> str:
        judge_calls, repair_calls = workload_grid[(dataset, model, condition)]
        runtime = runtime_grid[(dataset, model, condition)]
        time_str = "--" if runtime.mean_seconds is None else f"{runtime.mean_seconds:.1f}"
        return f"{judge_calls:.1f} / {repair_calls:.1f} / {time_str}"

    for dataset in DATASET_ORDER:
        for model in MODEL_ORDER:
            latex_lines.append(
                f"{DATASET_LABELS[dataset]} & {MODEL_LABELS[model]} & "
                f"{cell(dataset, model, 'single_judge')} & "
                f"{cell(dataset, model, 'parallel_judges')} & "
                f"{cell(dataset, model, 'sequential_judges')} \\\\"
            )

    latex_lines.extend(
        [
            "\\bottomrule",
            "\\end{tabular}",
            "\\caption{Per-dataset semantic workload and runtime. Each cell reports mean semantic judge calls per question / mean semantic repair calls per question / mean wall-clock seconds per question. Runtime is derived from per-question boundaries in the saved suite logs when complete coverage is available; missing values indicate resumed conditions whose full wall-clock history is no longer recoverable from the current logs.}",
            "\\label{tab:workload-runtime-by-dataset}",
            "\\end{table*}",
        ]
    )
    return csv_rows, "\n".join(latex_lines) + "\n", missing_notes


def load_yaml_if_exists(path: Path) -> dict[str, Any]:
    if not path.exists():
        return {}
    return yaml.safe_load(path.read_text()) or {}


def build_system_config_summary() -> tuple[str, str]:
    not_recorded = "not recorded in released logs"
    default_cfg = load_yaml_if_exists(ROOT / "configs" / "default.yaml")
    qwen_base = load_yaml_if_exists(ROOT / "research_suite" / "configs" / "paper" / "qwen_base.yaml")
    gpt_base = load_yaml_if_exists(ROOT / "research_suite" / "configs" / "paper" / "gpt5mini_base.yaml")
    hf_cfg = load_yaml_if_exists(ROOT / "research_suite" / "configs" / "paper" / "dbpedia_hf_endpoint.yaml")

    requested_gpt = gpt_base.get("generation_model", not_recorded)
    served_gpt = not_recorded
    sample_log = (RESULTS_ROOT / "gpt" / "qald" / "gpt_qald_remaining_suite.log").read_text(errors="ignore")
    served_match = re.search(r"served=(gpt-5-mini-[0-9-]+)", sample_log)
    if served_match:
        served_gpt = served_match.group(1)

    try:
        import subprocess

        commit_hash = subprocess.run(
            ["git", "-C", str(ROOT), "rev-parse", "HEAD"],
            capture_output=True,
            text=True,
            check=True,
        ).stdout.strip()
    except Exception:
        commit_hash = not_recorded

    rows = [
        ("Qwen model name", qwen_base.get("generation_model", not_recorded)),
        ("Qwen quantisation", "awq_marlin (from vLLM logs)"),
        ("Qwen local hardware", not_recorded),
        ("GPT requested model ID", requested_gpt),
        ("GPT served model variant in logs", served_gpt),
        ("GPT provider/API", "OpenAI Chat Completions API via openai Python client"),
        ("GPT API base URL", "https://api.openai.com/v1/chat/completions (from logs)"),
        ("Temperature", "generation=0.0, judges=0.0, repair=0.0"),
        ("Max output tokens", str(default_cfg.get("max_tokens", not_recorded))),
        ("Syntax-loop max attempts", str(default_cfg.get("max_syntax_attempts", not_recorded))),
        ("Semantic-loop max attempts", str(default_cfg.get("max_semantic_attempts", not_recorded))),
        ("Entity candidate top-k", str(default_cfg.get("entity_top_k", not_recorded))),
        ("Relation candidate top-k", str(default_cfg.get("relation_top_k", not_recorded))),
        ("Class candidate top-k", str(default_cfg.get("class_top_k", not_recorded))),
        ("Entity linker / retriever", "DBpedia: DBpedia Spotlight API; Corporate: local spotlight-style lexical retriever over KG profile"),
        ("Relation / class retriever", "Lexical mention matching against KG profile via retrieve_relation_groups / retrieve_class_groups"),
        ("Experiment endpoint source", "HF proxy override via .merged_base_hf.yaml"),
        ("DBpedia endpoint used", hf_cfg.get("datasets", {}).get("https://text2sparql.aksw.org/2026/dbpedia/", {}).get("endpoint_url", not_recorded)),
        ("Corporate endpoint used", hf_cfg.get("datasets", {}).get("https://text2sparql.aksw.org/2026/corporate/", {}).get("endpoint_url", not_recorded)),
        ("Timeout policy", f"SPARQL query timeout {hf_cfg.get('request_timeout_sec', not_recorded)} seconds"),
        ("Retry policy", "LLM calls: up to 3 retries with 1s * attempt backoff; judge JSON parse: one corrective JSON retry"),
        ("Repository commit hash", commit_hash),
        ("Generation prompt file", "research_suite/prompt_bank/generation/base.txt"),
        ("Syntax-repair prompt file", "research_suite/prompt_bank/repair/syntax_fix.txt"),
        ("Single-judge prompt file", "research_suite/prompt_bank/judges/general/base.txt"),
        ("Grounding-judge prompt file", "research_suite/prompt_bank/judges/grounding/base.txt"),
        ("Structure-judge prompt file", "research_suite/prompt_bank/judges/structure/base.txt"),
        ("Constraint-judge prompt file", "research_suite/prompt_bank/judges/constraint/base.txt"),
        ("Semantic-repair prompt file", "research_suite/prompt_bank/repair/local_edit.txt"),
    ]

    md = "# System Configuration Summary\n\n"
    for key, value in rows:
        md += f"- **{key}:** {value}\n"

    tex_lines = [
        "\\begin{table*}[t]",
        "\\centering",
        "\\scriptsize",
        "\\setlength{\\tabcolsep}{4pt}",
        "\\begin{tabular}{p{0.28\\linewidth}p{0.66\\linewidth}}",
        "\\toprule",
        "\\textbf{Field} & \\textbf{Value} \\\\",
        "\\midrule",
    ]
    for key, value in rows:
        safe_key = key.replace("_", "\\_")
        safe_val = str(value).replace("_", "\\_")
        tex_lines.append(f"{safe_key} & {safe_val} \\\\")
    tex_lines.extend(
        [
            "\\bottomrule",
            "\\end{tabular}",
            "\\caption{Reproducibility and system-configuration summary extracted from configs, logs, prompt-bank defaults, and runner scripts.}",
            "\\label{tab:system-config-summary}",
            "\\end{table*}",
        ]
    )
    return md, "\n".join(tex_lines) + "\n"


def build_manifest(
    out_dir: Path,
    modified_scripts: list[Path],
    missing_items: list[str],
    assumptions: list[str],
) -> str:
    inputs = [
        "paper_sections_draft.tex",
        "research_suite/results/qwen/qald/*.json",
        "research_suite/results/gpt/qald/*.json",
        "research_suite/results/qwen/db26/*.json",
        "research_suite/results/gpt/db26/*.json",
        "research_suite/results/qwen/ck26/*.json",
        "research_suite/results/gpt/ck26/*.json",
        "research_suite/results/qwen/qald/qwen_qald_remaining_suite.log",
        "research_suite/results/gpt/qald/gpt_qald_remaining_suite.log",
        "research_suite/results/qwen/db26/qwen_db26_suite.log",
        "research_suite/results/gpt/db26/gpt_db26_suite.log",
        "research_suite/results/qwen/ck26/qwen_ck26_suite.log",
        "research_suite/results/gpt/ck26/gpt_ck26_suite.log",
        "artefacts/qald_budget_query_cache.json",
        "configs/default.yaml",
        "research_suite/configs/paper/*.yaml",
        "research_suite/prompt_bank/**/*",
        "src/prompts.py",
        "src/context.py",
        "src/llm.py",
        "research_suite/scripts/run_qald_current_design.sh",
        "research_suite/scripts/run_challenge_current_design.sh",
    ]
    outputs = sorted(path.name for path in out_dir.iterdir() if path.is_file())
    cmd = "python scripts/analyze_results_for_paper.py --out results/"

    text = "# Analysis Manifest\n\n"
    text += "## Input files used\n"
    for item in inputs:
        text += f"- `{item}`\n"
    text += "\n## Scripts added or modified\n"
    for path in modified_scripts:
        text += f"- `{path.relative_to(ROOT)}`\n"
    text += "\n## Generated output files\n"
    for item in outputs:
        text += f"- `{item}`\n"
    text += "\n## Exact command to reproduce the analysis\n"
    text += f"```bash\n{cmd}\n```\n"
    text += "\n## Assumptions made\n"
    for item in assumptions:
        text += f"- {item}\n"
    text += "\n## Missing fields / limitations\n"
    if missing_items:
        for item in missing_items:
            text += f"- {item}\n"
    else:
        text += "- None.\n"
    return text


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--results-root", type=Path, default=RESULTS_ROOT)
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    args = parser.parse_args()

    out_dir = args.out
    ensure_dir(out_dir)

    assumptions = [
        "Bootstrap resampling uses aligned question rows within each dataset. For QALD full-split results, raw question IDs are not unique across the combined train/test set, so the effective bootstrap unit is the saved question row (stable row order with matching id+question text across conditions).",
        "Table 2 point estimates are reproduced from stored per-question `metrics.set_F` values; no model inference was rerun.",
        "Single-judge first-candidate scoring uses saved syntax/master metrics when the first semantic candidate exactly matches the current syntax-only final query for the same question; otherwise it falls back to saved QALD query cache or exact endpoint execution against the currently available local DBpedia endpoint.",
        "Immediate first-repair scoring for DBpedia/QALD uses exact endpoint execution against the currently available local DBpedia endpoint because intermediate repaired-candidate F1 is not stored in the saved traces.",
        "Runtime is reconstructed from per-question start timestamps in the saved suite logs. Questions with `syntax_seed_unavailable` are counted as zero semantic-phase time because no semantic pipeline run starts for them.",
    ]

    table2_rows, table2_tex = compute_table2(args.results_root, out_dir)
    write_csv(
        out_dir / "table2_f1_ci.csv",
        table2_rows,
        [
            "dataset",
            "n_questions",
            "model",
            "condition",
            "mean_f1",
            "ci95_low",
            "ci95_high",
            "bootstrap_reps",
            "seed",
        ],
    )
    (out_dir / "table2_f1_ci.tex").write_text(table2_tex, encoding="utf-8")

    single_rows, single_tex, single_missing = compute_single_judge_diagnostics(args.results_root)
    write_csv(
        out_dir / "table_single_judge_diagnostics.csv",
        single_rows,
        [
            "dataset",
            "model",
            "n_questions_entering_semantic_loop",
            "n_correct_first_candidates",
            "n_incorrect_first_candidates",
            "n_rejected_first_candidates",
            "error_catch_rate",
            "correct_preservation_rate",
            "first_repair_improvement_rate",
            "n_rejected_without_repair_attempt",
        ],
    )
    (out_dir / "table_single_judge_diagnostics.tex").write_text(single_tex, encoding="utf-8")

    workload_rows, workload_tex, runtime_missing = compute_workload_runtime(args.results_root)
    write_csv(
        out_dir / "table_workload_runtime.csv",
        workload_rows,
        [
            "dataset",
            "model",
            "condition",
            "n_questions",
            "mean_semantic_judge_calls_per_question",
            "mean_semantic_repair_calls_per_question",
            "mean_wall_time_seconds_per_question",
            "median_wall_time_seconds_per_question",
            "total_wall_time_minutes",
            "duration_source",
        ],
    )
    (out_dir / "table_workload_runtime.tex").write_text(workload_tex, encoding="utf-8")

    if runtime_missing:
        missing_runtime_text = "# Missing Runtime Coverage\n\n"
        missing_runtime_text += "The following condition logs do not preserve full question-level runtime coverage, typically because the suite was resumed after part of the result JSON already existed:\n\n"
        for item in runtime_missing:
            missing_runtime_text += f"- {item}\n"
        (out_dir / "MISSING_RUNTIME.md").write_text(missing_runtime_text, encoding="utf-8")

    config_md, config_tex = build_system_config_summary()
    (out_dir / "system_config_summary.md").write_text(config_md, encoding="utf-8")
    (out_dir / "system_config_summary.tex").write_text(config_tex, encoding="utf-8")

    missing_items = []
    missing_items.extend(single_missing)
    missing_items.extend(runtime_missing)
    if "not recorded in released logs" in config_md:
        missing_items.append("Some configuration summary fields are not recoverable from the released configs/logs, such as exact local Qwen hardware.")

    manifest = build_manifest(
        out_dir=out_dir,
        modified_scripts=[SCRIPT_PATH],
        missing_items=missing_items,
        assumptions=assumptions,
    )
    (out_dir / "analysis_manifest.md").write_text(manifest, encoding="utf-8")

    print(f"Wrote analysis outputs to {out_dir}")


if __name__ == "__main__":
    main()
