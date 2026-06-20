"""Coordination module for the Text2SPARQL repair pipeline.

Merges validation and expert feedback into one decision:
- accept when all judges approve
- otherwise perform one semantic repair step using the combined reports
"""

from __future__ import annotations

import logging

from .config import RuntimeConfig
from .models import (
    CandidateQuery,
    CoordinatorDecision,
    ExpertFeedback,
    ValidationResult,
)

logger = logging.getLogger(__name__)

def decide_action(
    candidate: CandidateQuery,
    validation: ValidationResult,
    feedbacks: list[ExpertFeedback],
    repair_iteration: int,
    runtime: RuntimeConfig,
) -> CoordinatorDecision:
    """Decide on accept or repair based on validation and expert feedback.

    Fixed decision logic:
    1. If parse_ok is false → repair with syntax_fix
    2. If all applicable experts say "ok" → accept
    3. Otherwise → repair with one generic semantic_fix action, using the
       combined feedback from all non-ok judges

    Args:
        candidate: The candidate under inspection.
        validation: Validation result for this candidate.
        feedbacks: Expert feedback list (may be empty).
        repair_iteration: Current repair iteration (0-indexed).
        runtime: Runtime configuration.

    Returns:
        CoordinatorDecision with decision and optional action.
    """
    rationale: list[str] = []

    # Rule 1: parse failure → syntax fix
    if not validation.parse_ok:
        rationale.append("Query failed to parse — applying syntax fix.")
        return CoordinatorDecision(
            candidate_id=candidate.candidate_id,
            decision="repair",
            selected_action="syntax_fix",
            rationale=rationale,
        )

    # Rule 2: all applicable experts ok → accept
    if feedbacks:
        all_ok = all(f.verdict == "ok" for f in feedbacks)
        if all_ok and validation.parse_ok and validation.execute_ok:
            rationale.append("All applicable judges approved the syntax-valid query.")
            return CoordinatorDecision(
                candidate_id=candidate.candidate_id,
                decision="accept",
                selected_action=None,
                rationale=rationale,
            )

    # Rule 3: otherwise → repair using the combined judge reports
    non_ok_feedbacks = [f for f in feedbacks if f.verdict != "ok"]
    if non_ok_feedbacks:
        judge_summary = ", ".join(
            f"{f.expert_name}={f.verdict}@{f.confidence:.2f}"
            for f in non_ok_feedbacks
        )
        rationale.append(
            "Judges reported semantic issues; applying one semantic repair step "
            f"from the combined reports: {judge_summary}."
        )
    else:
        rationale.append(
            "No judge approved the candidate; applying one semantic repair step."
        )

    return CoordinatorDecision(
        candidate_id=candidate.candidate_id,
        decision="repair",
        selected_action="semantic_fix",
        rationale=rationale,
    )
