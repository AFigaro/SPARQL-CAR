"""Ablation pipeline variants for controlled experiments.

These variants are intentionally simpler than the full repair pipeline:

1. GenerateOnceRawPipeline
   - build context
   - generate one query
   - return it immediately

2. SyntaxOnlyFeedbackPipeline
   - build context
   - generate one query
   - run only parse/execute checks
   - if invalid, apply syntax-only repair feedback and retry
"""

from __future__ import annotations

import logging

from .config import RuntimeConfig
from .context import build_context
from .datasets import load_dataset_config, load_kg_profile
from .generation import generate_initial_candidates
from .llm import LLMClient
from .models import CoordinatorDecision, QueryRequest, RunTrace
from .repair import repair_candidate
from .validation import validate_candidate

logger = logging.getLogger(__name__)


class _BaseAblationPipeline:
    """Shared setup for ablation-style pipelines."""

    def __init__(self, runtime: RuntimeConfig) -> None:
        self.runtime = runtime

        llm_kwargs = dict(
            backend=runtime.llm_backend,
            max_tokens=runtime.max_tokens,
            gpu_memory_utilization=runtime.gpu_memory_utilization,
            max_model_len=runtime.max_model_len,
            enforce_eager=runtime.enforce_eager,
            tensor_parallel_size=runtime.tensor_parallel_size,
            disable_custom_all_reduce=runtime.disable_custom_all_reduce,
        )

        self.gen_llm = LLMClient(
            runtime.generation_model,
            runtime.temperature_generation,
            **llm_kwargs,
        )
        self.repair_llm = LLMClient(
            runtime.repair_model,
            runtime.temperature_repair,
            **llm_kwargs,
        )

    def _prepare(self, request: QueryRequest) -> tuple[RunTrace, object, object]:
        dataset = load_dataset_config(request.dataset_id, self.runtime)
        kg_profile = load_kg_profile(dataset)

        trace = RunTrace(
            request=request,
            dataset=dataset,
            context=None,  # type: ignore[arg-type]
        )

        if request.language and request.language.lower() != "en":
            prompt = (
                f"Translate the following question from {request.language} to English. "
                "Reply ONLY with the exact English translation, and nothing else.\n\n"
                f"Question: {request.question}"
            )
            translated = self.gen_llm.generate_text(prompt, max_tokens=256).strip()
            request.question = translated
            request.language = "en"

        context = build_context(request, dataset, self.runtime, kg_profile)
        trace.context = context
        return trace, dataset, context


class GenerateOnceRawPipeline(_BaseAblationPipeline):
    """One-shot generation with no syntactic or semantic post-checks."""

    def run(self, request: QueryRequest) -> RunTrace:
        trace, _dataset, context = self._prepare(request)

        candidates = generate_initial_candidates(
            request, context, self.runtime, self.gen_llm
        )
        trace.initial_candidates = candidates

        if not candidates:
            trace.final_status = "failed"
            trace.final_query = ""
            trace.final_candidate_id = ""
            return trace

        candidate = candidates[0]
        trace.final_candidate_id = candidate.candidate_id
        trace.final_query = candidate.query
        trace.final_status = "raw_generated"
        return trace


class SyntaxOnlyFeedbackPipeline(_BaseAblationPipeline):
    """Generation + syntax/execution-only repair loop.

    This pipeline does not call semantic judges and does not use validation
    scores for selection. A query is accepted as soon as it parses and executes.
    """

    def run(self, request: QueryRequest) -> RunTrace:
        trace, dataset, context = self._prepare(request)

        candidates = generate_initial_candidates(
            request, context, self.runtime, self.gen_llm
        )
        trace.initial_candidates = candidates

        if not candidates:
            trace.final_status = "failed"
            trace.final_query = ""
            trace.final_candidate_id = ""
            return trace

        current_candidate = candidates[0]
        max_attempts = self.runtime.syntax_attempt_limit
        seen_query_norms = {current_candidate.query.strip()}
        prior_queries: list[str] = []

        for attempt_idx in range(max_attempts):
            validation = validate_candidate(
                current_candidate, request, context, dataset, self.runtime
            )
            trace.validation_history.append(validation)

            if validation.parse_ok and validation.execute_ok:
                trace.final_candidate_id = current_candidate.candidate_id
                trace.final_query = current_candidate.query
                trace.final_status = "syntax_only_valid"
                return trace

            if attempt_idx == max_attempts - 1:
                break

            rationale = []
            if not validation.parse_ok:
                rationale.append("Query failed to parse; fix only syntax/parser issues.")
            elif not validation.execute_ok:
                rationale.append(
                    "Query parsed but did not execute; fix only endpoint-validity issues."
                )
            if validation.execution_error:
                rationale.append(f"Execution/parser feedback: {validation.execution_error}")

            decision = CoordinatorDecision(
                candidate_id=current_candidate.candidate_id,
                decision="repair",
                selected_action="syntax_fix",
                rationale=rationale,
            )
            trace.decision_history.append(decision)

            repair_result = repair_candidate(
                request,
                current_candidate,
                validation,
                decision,
                [],
                context,
                attempt_idx,
                self.runtime,
                self.repair_llm,
                prior_queries=prior_queries,
            )
            trace.repair_history.append(repair_result)

            if not repair_result.changed:
                break

            repaired_norm = repair_result.new_candidate.query.strip()
            if repaired_norm in seen_query_norms:
                break

            prior_queries.append(current_candidate.query)
            seen_query_norms.add(repaired_norm)
            current_candidate = repair_result.new_candidate

        trace.final_candidate_id = current_candidate.candidate_id
        trace.final_query = current_candidate.query
        trace.final_status = "syntax_only_best_effort"
        return trace
