"""Pipeline orchestrator for the paper version of the Text2SPARQL pipeline."""

from __future__ import annotations

import logging
from typing import Iterable

from .config import RuntimeConfig
from .context import build_context
from .coordination import decide_action
from .datasets import load_dataset_config, load_kg_profile
from .generation import generate_initial_candidates
from .judges import SPECIALIZED_JUDGE_NAMES, run_judges
from .llm import LLMClient
from .models import CandidateQuery, CoordinatorDecision, QueryRequest, RunTrace
from .repair import repair_candidate
from .validation import validate_candidate

logger = logging.getLogger(__name__)


class Text2SPARQLPipeline:
    """Orchestrates generation, syntax repair, and semantic repair."""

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
            runtime.generation_model, runtime.temperature_generation, **llm_kwargs
        )
        self.judge_llm = LLMClient(
            runtime.judge_model, runtime.temperature_judges, **llm_kwargs
        )
        self.repair_llm = LLMClient(
            runtime.repair_model, runtime.temperature_repair, **llm_kwargs
        )

    def _prepare_request(self, request: QueryRequest) -> tuple[QueryRequest, RunTrace, object, object]:
        logger.info(
            "Starting pipeline for request %s: '%s' (dataset: %s)",
            request.request_id,
            request.question,
            request.dataset_id,
        )
        dataset = load_dataset_config(request.dataset_id, self.runtime)
        kg_profile = load_kg_profile(dataset)
        trace = RunTrace(request=request, dataset=dataset, context=None)

        if request.language and request.language.lower() != "en":
            logger.info("Translating question from %s to English...", request.language)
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
        return request, trace, dataset, context

    def _run_semantic_loop(
        self,
        request: QueryRequest,
        trace: RunTrace,
        dataset,
        context,
        current_candidate: CandidateQuery,
        seen_query_norms: set[str],
        prior_queries: list[str],
    ) -> RunTrace:
        retired_judges: set[str] = set()
        for semantic_iteration in range(self.runtime.semantic_attempt_limit):
            current_validation = validate_candidate(
                current_candidate, request, context, dataset, self.runtime
            )
            trace.validation_history.append(current_validation)

            if not (current_validation.parse_ok and current_validation.execute_ok):
                trace.final_candidate_id = current_candidate.candidate_id
                trace.final_query = current_candidate.query
                trace.final_status = "syntax_failed"
                return trace

            if not trace.semantic_loop_candidates or (
                trace.semantic_loop_candidates[-1].candidate_id != current_candidate.candidate_id
            ):
                trace.semantic_loop_candidates.append(current_candidate)

            feedbacks = run_judges(
                request,
                current_candidate,
                current_validation,
                context,
                self.judge_llm,
                judge_mode=self.runtime.judge_mode,
                stop_judges_on_ok=self.runtime.stop_judges_on_ok,
                retired_judges=retired_judges,
                prompt_files=self.runtime.prompt_files,
            )
            trace.judge_history.extend(feedbacks)

            decision = decide_action(
                current_candidate,
                current_validation,
                feedbacks,
                semantic_iteration,
                self.runtime,
            )
            trace.decision_history.append(decision)

            if self.runtime.stop_judges_on_ok and self.runtime.judge_mode in {
                "parallel_judges",
                "sequential_judges",
            }:
                retired_judges.update(
                    fb.expert_name
                    for fb in feedbacks
                    if fb.expert_name in SPECIALIZED_JUDGE_NAMES and fb.verdict == "ok"
                )

            if decision.decision == "accept":
                trace.final_candidate_id = current_candidate.candidate_id
                trace.final_query = current_candidate.query
                trace.final_status = "accepted"
                return trace

            if semantic_iteration == self.runtime.semantic_attempt_limit - 1:
                break

            repair_result = repair_candidate(
                request,
                current_candidate,
                current_validation,
                decision,
                feedbacks,
                context,
                semantic_iteration,
                self.runtime,
                self.repair_llm,
                prior_queries=prior_queries,
            )
            trace.repair_history.append(repair_result)

            if not repair_result.changed:
                trace.final_candidate_id = current_candidate.candidate_id
                trace.final_query = current_candidate.query
                trace.final_status = "repair_stalled"
                return trace

            repaired_norm = repair_result.new_candidate.query.strip()
            if repaired_norm in seen_query_norms:
                trace.final_candidate_id = current_candidate.candidate_id
                trace.final_query = current_candidate.query
                trace.final_status = "repair_stalled"
                return trace

            prior_queries.append(current_candidate.query)
            seen_query_norms.add(repaired_norm)
            current_candidate = repair_result.new_candidate

        trace.final_candidate_id = current_candidate.candidate_id
        trace.final_query = current_candidate.query
        trace.final_status = "attempt_limit"
        return trace

    def run(self, request: QueryRequest) -> RunTrace:
        request, trace, dataset, context = self._prepare_request(request)

        candidates = generate_initial_candidates(request, context, self.runtime, self.gen_llm)
        trace.initial_candidates = candidates

        if not candidates:
            trace.final_status = "failed"
            trace.final_query = ""
            trace.final_candidate_id = ""
            return trace

        current_candidate = candidates[0]
        seen_query_norms = {current_candidate.query.strip()}
        prior_queries: list[str] = []

        syntax_valid = False
        for syntax_attempt in range(self.runtime.syntax_attempt_limit):
            current_validation = validate_candidate(
                current_candidate, request, context, dataset, self.runtime
            )
            trace.validation_history.append(current_validation)

            if current_validation.parse_ok and current_validation.execute_ok:
                syntax_valid = True
                trace.semantic_loop_candidates.append(current_candidate)
                break

            if syntax_attempt == self.runtime.syntax_attempt_limit - 1:
                trace.final_candidate_id = current_candidate.candidate_id
                trace.final_query = current_candidate.query
                trace.final_status = "syntax_failed"
                return trace

            rationale = []
            if not current_validation.parse_ok:
                rationale.append("Query failed to parse — fix only syntax/parser issues.")
            elif not current_validation.execute_ok:
                rationale.append("Query parsed but did not execute — fix only endpoint-validity issues.")
            if current_validation.execution_error:
                rationale.append(f"Engine feedback: {current_validation.execution_error}")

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
                current_validation,
                decision,
                [],
                context,
                syntax_attempt,
                self.runtime,
                self.repair_llm,
                prior_queries=prior_queries,
            )
            trace.repair_history.append(repair_result)

            if not repair_result.changed:
                trace.final_candidate_id = current_candidate.candidate_id
                trace.final_query = current_candidate.query
                trace.final_status = "syntax_failed"
                return trace

            repaired_norm = repair_result.new_candidate.query.strip()
            if repaired_norm in seen_query_norms:
                trace.final_candidate_id = current_candidate.candidate_id
                trace.final_query = current_candidate.query
                trace.final_status = "syntax_failed"
                return trace

            prior_queries.append(current_candidate.query)
            seen_query_norms.add(repaired_norm)
            current_candidate = repair_result.new_candidate

        if not syntax_valid:
            trace.final_candidate_id = current_candidate.candidate_id
            trace.final_query = current_candidate.query
            trace.final_status = "syntax_failed"
            return trace

        return self._run_semantic_loop(
            request,
            trace,
            dataset,
            context,
            current_candidate,
            seen_query_norms,
            prior_queries,
        )

    def run_from_executable_candidate(
        self,
        request: QueryRequest,
        seed_query: str,
        *,
        seed_candidate_id: str | None = None,
        seed_prior_queries: Iterable[str] | None = None,
    ) -> RunTrace:
        request, trace, dataset, context = self._prepare_request(request)
        seed_candidate = CandidateQuery(
            candidate_id=seed_candidate_id or f"{request.request_id}_syntax_seed",
            query=seed_query,
            source="syntax_seed",
            generation_index=0,
            parent_candidate_id=None,
            repair_iteration=0,
        )
        trace.initial_candidates = [seed_candidate]
        seen_query_norms = {seed_query.strip()}
        prior_queries = [q for q in (seed_prior_queries or []) if q and q.strip()]
        return self._run_semantic_loop(
            request,
            trace,
            dataset,
            context,
            seed_candidate,
            seen_query_norms,
            prior_queries,
        )
