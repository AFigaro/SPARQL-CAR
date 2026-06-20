"""Symbolic validation for the paper version of the Text2SPARQL pipeline."""

from __future__ import annotations

import logging
import re

from .config import RuntimeConfig
from .models import CandidateQuery, ContextPackage, DatasetConfig, QueryRequest, ValidationResult

logger = logging.getLogger(__name__)

_HUGE_RESULT_THRESHOLD = 10000


def parse_check(query: str) -> tuple[bool, str | None]:
    """Check whether a SPARQL query parses correctly using rdflib when available."""
    try:
        from rdflib.plugins.sparql.parser import parseQuery

        parseQuery(query)
        return True, None
    except ImportError:
        logger.warning("rdflib not installed — using basic parse check")
        return _basic_parse_check(query)
    except Exception as exc:
        return False, str(exc)


def _basic_parse_check(query: str) -> tuple[bool, str | None]:
    q_upper = query.upper()
    has_keyword = any(kw in q_upper for kw in ("SELECT", "ASK", "CONSTRUCT", "DESCRIBE"))
    if not has_keyword:
        return False, "No SPARQL query keyword found."

    if query.count("{") != query.count("}"):
        return False, "Unbalanced braces."

    if "WHERE" not in q_upper and "ASK" not in q_upper:
        return False, "Missing WHERE clause."

    return True, None


def execute_query(
    query: str, endpoint_url: str, timeout_sec: int
) -> tuple[bool, list[dict], int | None, str | None, bool]:
    """Execute a SPARQL query against an endpoint."""
    try:
        from SPARQLWrapper import JSON, POST, SPARQLWrapper

        sparql = SPARQLWrapper(endpoint_url)
        sparql.setQuery(query)
        sparql.setReturnFormat(JSON)
        sparql.setTimeout(timeout_sec)
        sparql.setMethod(POST)

        raw_results = sparql.query().convert()

        if "boolean" in raw_results:
            return True, [{"boolean": raw_results["boolean"]}], 1, None, False

        if "results" in raw_results and "bindings" in raw_results["results"]:
            bindings = raw_results["results"]["bindings"]
            preview = [
                {k: v.get("value", "") for k, v in row.items()}
                for row in bindings[:5]
            ]
            return True, preview, len(bindings), None, False

        return True, [], 0, None, False
    except ImportError:
        logger.warning("SPARQLWrapper not installed — skipping endpoint execution")
        return False, [], None, "SPARQLWrapper not installed", False
    except Exception as exc:
        error_str = str(exc)
        timed_out = any(
            phrase in error_str.lower()
            for phrase in ("timeout", "timed out", "time out", "deadline")
        )
        return False, [], None, error_str[:500], timed_out


def _detect_query_form(query: str) -> str:
    q_stripped = re.sub(r"PREFIX\s+\S+\s+<[^>]+>", "", query, flags=re.IGNORECASE)
    q_upper = q_stripped.strip().upper()

    if q_upper.startswith("ASK"):
        return "ask"
    if "COUNT(" in q_upper or "COUNT (" in q_upper:
        return "count"
    if q_upper.startswith("SELECT"):
        return "select"
    if q_upper.startswith("CONSTRUCT"):
        return "construct"
    if q_upper.startswith("DESCRIBE"):
        return "describe"
    return "unknown"


def _form_matches_expectation(query: str, answer_type_hint: str) -> bool:
    query_form = _detect_query_form(query)
    if answer_type_hint == "ask":
        return query_form == "ask"
    if answer_type_hint == "count":
        return query_form in {"count", "select"}
    if answer_type_hint == "select":
        return query_form in {"select", "count"}
    return True


def validate_candidate(
    candidate: CandidateQuery,
    request: QueryRequest,
    context: ContextPackage,
    dataset: DatasetConfig,
    runtime: RuntimeConfig,
) -> ValidationResult:
    """Run symbolic checks on one candidate query."""
    flags: list[str] = []
    query = candidate.query

    parse_ok, parse_error = parse_check(query)
    if not parse_ok:
        flags.append("parse_fail")
        return ValidationResult(
            candidate_id=candidate.candidate_id,
            parse_ok=False,
            execute_ok=False,
            timeout=False,
            execution_error=parse_error,
            result_count=None,
            result_preview=[],
            suspicious_flags=flags,
        )

    execute_ok, results, result_count, exec_error, timed_out = execute_query(
        query, dataset.endpoint_url, runtime.request_timeout_sec
    )

    if timed_out:
        flags.append("timeout")
    if not execute_ok:
        flags.append("execute_fail")
    if result_count is not None:
        if result_count == 0:
            flags.append("empty_result")
        elif result_count > _HUGE_RESULT_THRESHOLD:
            flags.append("huge_result")

    answer_type_hint = context.answer_type_hint or "select"
    if not _form_matches_expectation(query, answer_type_hint):
        flags.append("form_mismatch")

    return ValidationResult(
        candidate_id=candidate.candidate_id,
        parse_ok=parse_ok,
        execute_ok=execute_ok,
        timeout=timed_out,
        execution_error=exec_error,
        result_count=result_count,
        result_preview=results,
        suspicious_flags=flags,
    )
