"""Semantic judge layer for the paper version of the Text2SPARQL pipeline."""

from __future__ import annotations

import json
import logging

from .llm import LLMClient
from .models import CandidateQuery, ContextPackage, ExpertFeedback, QueryRequest, ValidationResult
from .prompts import (
    build_constraint_expert_prompt,
    build_general_semantic_expert_prompt,
    build_grounding_expert_prompt,
    build_structure_expert_prompt,
)

logger = logging.getLogger(__name__)

SPECIALIZED_JUDGE_NAMES = [
    "grounding_expert",
    "structure_expert",
    "constraint_expert",
]


def _make_default_feedback(expert_name: str, candidate_id: str, error_msg: str) -> ExpertFeedback:
    return ExpertFeedback(
        expert_name=expert_name,
        candidate_id=candidate_id,
        verdict="suspicious",
        confidence=0.3,
        issue_summary=f"Judge failed: {error_msg}",
        suspected_elements=[],
        suggested_action=None,
        evidence=[f"Judge error: {error_msg}"],
    )


def _make_ok_feedback(expert_name: str, candidate_id: str) -> ExpertFeedback:
    return ExpertFeedback(
        expert_name=expert_name,
        candidate_id=candidate_id,
        verdict="ok",
        confidence=1.0,
        issue_summary="Previously approved.",
        suspected_elements=[],
        suggested_action=None,
        evidence=["This judge returned ok in a previous semantic iteration."],
    )


def _make_actionable_feedback(feedback: ExpertFeedback) -> ExpertFeedback:
    if feedback.verdict == "ok":
        return feedback

    defaults = {
        "general_semantic_expert": "semantic_fix",
        "grounding_expert": "entity_relink",
        "structure_expert": "projection_fix",
        "constraint_expert": "constraint_fix",
    }
    if not feedback.suspected_elements:
        feedback.suspected_elements = ["unspecified local issue"]
    if feedback.suggested_action is None:
        feedback.suggested_action = defaults.get(feedback.expert_name)
    return feedback


def _build_prompt(
    judge_name: str,
    request: QueryRequest,
    candidate: CandidateQuery,
    validation: ValidationResult,
    context: ContextPackage,
    prompt_files: dict[str, str] | None,
) -> str:
    builders = {
        "general_semantic_expert": build_general_semantic_expert_prompt,
        "grounding_expert": build_grounding_expert_prompt,
        "structure_expert": build_structure_expert_prompt,
        "constraint_expert": build_constraint_expert_prompt,
    }
    return builders[judge_name](
        request.question,
        candidate.query,
        context,
        validation,
        prompt_files=prompt_files,
    )


def _parse_feedback(
    judge_name: str,
    candidate_id: str,
    raw_text: str,
    llm: LLMClient,
) -> ExpertFeedback:
    try:
        json_str = llm._extract_json(raw_text)
        parsed = json.loads(json_str)
        feedback = ExpertFeedback.model_validate(parsed)
        feedback.expert_name = judge_name
        feedback.candidate_id = candidate_id
        return _make_actionable_feedback(feedback)
    except Exception as exc:
        logger.error("Failed to parse judge %s output: %s", judge_name, exc)
        return _make_default_feedback(judge_name, candidate_id, f"Parse error: {exc}")


def _parse_feedback_with_retry(
    judge_name: str,
    candidate_id: str,
    prompt: str,
    raw_text: str,
    llm: LLMClient,
) -> ExpertFeedback:
    """Parse a judge answer and, if needed, run one corrective JSON retry."""
    try:
        return _parse_feedback(judge_name, candidate_id, raw_text, llm)
    except Exception:
        # _parse_feedback currently falls back instead of raising, so this path
        # is only for future-proofing.
        pass

    parsed = _parse_feedback(judge_name, candidate_id, raw_text, llm)
    if not parsed.issue_summary.startswith("Judge failed: Parse error:"):
        return parsed

    try:
        retry_prompt = llm._build_json_retry_prompt(
            prompt,
            raw_text,
            parsed.issue_summary,
            ExpertFeedback,
        )
        feedback = llm.generate_json(retry_prompt, ExpertFeedback)
        feedback.expert_name = judge_name
        feedback.candidate_id = candidate_id
        return _make_actionable_feedback(feedback)
    except Exception as exc:
        logger.error("Judge %s retry parse failed: %s", judge_name, exc)
        return _make_default_feedback(judge_name, candidate_id, f"Parse error after retry: {exc}")


def run_judges(
    request: QueryRequest,
    candidate: CandidateQuery,
    validation: ValidationResult,
    context: ContextPackage,
    llm: LLMClient,
    judge_mode: str = "single_judge",
    stop_judges_on_ok: bool = False,
    retired_judges: set[str] | None = None,
    prompt_files: dict[str, str] | None = None,
) -> list[ExpertFeedback]:
    """Run semantic judges in one of the supported execution modes."""
    if not validation.parse_ok:
        logger.info("Candidate %s failed parsing — skipping semantic judges", candidate.candidate_id)
        return []

    retired = retired_judges or set()

    if judge_mode == "single_judge":
        prompt = _build_prompt(
            "general_semantic_expert",
            request,
            candidate,
            validation,
            context,
            prompt_files,
        )
        try:
            feedback = llm.generate_json(prompt, ExpertFeedback)
            feedback.expert_name = "general_semantic_expert"
            feedback.candidate_id = candidate.candidate_id
            return [_make_actionable_feedback(feedback)]
        except Exception as exc:
            logger.error("Single judge failed: %s", exc)
            return [_make_default_feedback("general_semantic_expert", candidate.candidate_id, str(exc))]

    active_judges = [name for name in SPECIALIZED_JUDGE_NAMES if name not in retired]
    approvals = [
        _make_ok_feedback(name, candidate.candidate_id)
        for name in SPECIALIZED_JUDGE_NAMES
        if name in retired and stop_judges_on_ok
    ]

    if not active_judges:
        return approvals

    if judge_mode == "parallel_judges":
        prompts = [
            _build_prompt(name, request, candidate, validation, context, prompt_files)
            for name in active_judges
        ]
        try:
            raw_responses = llm.generate_batch(prompts)
        except Exception as exc:
            logger.error("Parallel judge batch failed: %s", exc)
            return approvals + [
                _make_default_feedback(name, candidate.candidate_id, str(exc))
                for name in active_judges
            ]

        current = [
            _parse_feedback_with_retry(name, candidate.candidate_id, prompt, raw_text, llm)
            for name, prompt, raw_text in zip(active_judges, prompts, raw_responses)
        ]
        return approvals + current

    if judge_mode == "sequential_judges":
        current: list[ExpertFeedback] = []
        for name in active_judges:
            prompt = _build_prompt(name, request, candidate, validation, context, prompt_files)
            try:
                feedback = llm.generate_json(prompt, ExpertFeedback)
                feedback.expert_name = name
                feedback.candidate_id = candidate.candidate_id
                feedback = _make_actionable_feedback(feedback)
            except Exception as exc:
                feedback = _make_default_feedback(name, candidate.candidate_id, str(exc))
            current.append(feedback)
            if feedback.verdict != "ok":
                break
        return approvals + current

    raise ValueError(f"Unsupported judge_mode: {judge_mode}")
