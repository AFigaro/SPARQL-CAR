"""Context building for the paper version of the Text2SPARQL pipeline."""

from __future__ import annotations

import logging
import re
import urllib.parse
import urllib.request
from difflib import SequenceMatcher
from typing import Any

from .config import RuntimeConfig
from .models import ContextPackage, DatasetConfig, MentionCandidateGroup, QueryRequest

logger = logging.getLogger(__name__)

_YES_NO_PATTERNS = [
    r"^(is|are|was|were|do|does|did|has|have|had|can|could|will|would|should)\b",
    r"^(isn't|aren't|wasn't|weren't|don't|doesn't|didn't)\b",
]

_COUNT_PATTERNS = [
    r"\bhow\s+many\b",
    r"\bnumber\s+of\b",
    r"\bcount\s+of\b",
    r"\btotal\s+(number|count)\b",
]

_STOP_WORDS = {
    "who", "what", "which", "when", "how", "many", "the", "a", "an", "is", "are",
    "was", "were", "do", "does", "did", "of", "in", "on", "at", "to", "for",
    "with", "by", "from", "and", "or", "but", "about", "be", "been", "being",
    "all", "give", "me", "there", "any", "into", "as", "same", "than", "both",
    "first", "last", "most", "least", "total",
}

_QUESTION_LEAD_WORDS = {"what", "which", "who", "where", "when", "how", "give", "list", "name"}
_ENTITY_CONNECTORS = {"of", "the", "and", "de", "la", "le", "van", "von", "du", "del"}


def infer_answer_type(question: str) -> str:
    q_lower = question.strip().lower()
    for pattern in _COUNT_PATTERNS:
        if re.search(pattern, q_lower):
            return "count"
    for pattern in _YES_NO_PATTERNS:
        if re.search(pattern, q_lower):
            return "ask"
    return "select"


def _tokenize(text: str, remove_stop_words: bool = False) -> list[str]:
    tokens = re.findall(r"[a-zA-Z0-9]+", text.lower())
    if remove_stop_words:
        return [t for t in tokens if t not in _STOP_WORDS]
    return tokens


def _normalize_text(text: str) -> str:
    if not text:
        return ""
    text = re.sub(r"([a-z])([A-Z])", r"\1 \2", text)
    text = text.replace("_", " ")
    text = re.sub(r"[\(\)\[\]\{\},;:/\\|]+", " ", text)
    text = re.sub(r"\s+", " ", text.lower()).strip()
    return text


def _sequence_similarity(left: str, right: str) -> float:
    if not left or not right:
        return 0.0
    return SequenceMatcher(a=_normalize_text(left), b=_normalize_text(right)).ratio()


def _split_uri_tail(uri: str) -> str:
    if not uri:
        return ""
    tail = uri.rsplit("/", 1)[-1].rsplit("#", 1)[-1]
    return _normalize_text(tail)


def _fuzzy_match_score(query_tokens: list[str], label: str) -> float:
    label_tokens = set(_tokenize(_normalize_text(label)))
    if not label_tokens:
        return 0.0
    query_set = set(query_tokens)
    overlap = query_set & label_tokens
    if not overlap:
        return 0.0
    return len(overlap) / (len(label_tokens) + len(query_set) - len(overlap))


def _simple_stem(token: str) -> str:
    for suffix in ("ing", "ed", "es", "s", "or", "ion"):
        if token.endswith(suffix) and len(token) > len(suffix) + 2:
            return token[: -len(suffix)]
    return token


def _stemmed_tokens(text: str) -> list[str]:
    return [_simple_stem(tok) for tok in _tokenize(_normalize_text(text))]


def _extract_entity_mentions(question: str) -> list[str]:
    mentions: list[str] = []

    for match in re.findall(r'"([^"]+)"|\'([^\']+)\'', question):
        mention = next((m for m in match if m), "").strip()
        if mention:
            mentions.append(mention)

    tokens = re.findall(r"[A-Za-z0-9][A-Za-z0-9._'-]*|,", question)
    current: list[str] = []

    def flush() -> None:
        nonlocal current
        if not current:
            return
        mention = " ".join(current).replace(" ,", ",").strip(" ,.;:!?")
        if mention:
            norm_tokens = _normalize_text(mention).split()
            first = norm_tokens[0] if norm_tokens else ""
            if first not in _QUESTION_LEAD_WORDS and not (len(norm_tokens) == 1 and first in _STOP_WORDS):
                mentions.append(mention)
        current = []

    for tok in tokens:
        clean = tok.strip()
        lower = clean.lower()
        is_number = clean.isdigit()
        is_cap = bool(re.match(r"^[A-Z][A-Za-z0-9._'-]*$", clean))

        if clean == "," and current:
            current.append(clean)
            continue
        if is_cap or is_number:
            current.append(clean)
            continue
        if current and lower in _ENTITY_CONNECTORS:
            current.append(clean)
            continue
        flush()

    flush()

    unique: list[str] = []
    seen: set[str] = set()
    for mention in sorted(mentions, key=lambda x: (-len(_tokenize(x)), -len(x))):
        norm = _normalize_text(mention)
        if not norm or norm in seen:
            continue
        seen.add(norm)
        unique.append(mention)
    return unique[:6]


def _expand_entity_surface_forms(mentions: list[str]) -> list[str]:
    variants: list[str] = []
    for mention in mentions:
        cleaned = mention.strip(" ,.;:!?")
        if not cleaned:
            continue
        variants.append(cleaned)
        no_parens = re.sub(r"\s*\([^)]*\)", "", cleaned).strip()
        if no_parens and no_parens != cleaned:
            variants.append(no_parens)
        if "," in cleaned:
            head = cleaned.split(",", 1)[0].strip()
            if head:
                variants.append(head)

    unique: list[str] = []
    seen: set[str] = set()
    for variant in sorted(variants, key=lambda x: (-len(_tokenize(x)), -len(x))):
        norm = _normalize_text(variant)
        if not norm or norm in seen:
            continue
        seen.add(norm)
        unique.append(variant)
    return unique[:10]


def _http_json(
    url: str,
    *,
    headers: dict[str, str] | None = None,
    data: bytes | None = None,
    timeout_sec: int = 10,
) -> dict[str, Any] | None:
    try:
        request = urllib.request.Request(
            url,
            data=data,
            headers={"User-Agent": "Mozilla/5.0", **(headers or {})},
        )
        with urllib.request.urlopen(request, timeout=timeout_sec) as response:
            import json

            return json.load(response)
    except Exception as exc:
        logger.warning("HTTP JSON lookup failed: %s", exc)
        return None


def _mention_matches(surface: str, mentions: list[str]) -> bool:
    surface_norm = _normalize_text(surface)
    return any(
        surface_norm == _normalize_text(mention)
        or surface_norm in _normalize_text(mention)
        or _normalize_text(mention) in surface_norm
        for mention in mentions
    )


def retrieve_entity_groups_dbpedia_spotlight(
    question: str,
    top_k: int,
    spotlight_base_url: str,
    language: str | None,
) -> list[MentionCandidateGroup]:
    """Retrieve DBpedia entity candidates per detected entity mention.

    Uses the Spotlight `candidates` endpoint and keeps the top-k resources for
    each detected entity surface form.
    """
    lang = (language or "en").lower()
    entity_mentions = _expand_entity_surface_forms(_extract_entity_mentions(question))
    candidates_url = f"{spotlight_base_url.rstrip('/')}/{lang}/candidates"
    payload = _http_json(
        f"{candidates_url}?{urllib.parse.urlencode({'text': question, 'confidence': '0.0'})}",
        headers={"Accept": "application/json"},
        timeout_sec=15,
    )
    if not payload:
        return []

    annotation = payload.get("annotation", {})
    surface_forms = annotation.get("surfaceForm", [])
    if isinstance(surface_forms, dict):
        surface_forms = [surface_forms]

    groups: list[MentionCandidateGroup] = []
    seen_mentions: set[str] = set()
    for row in surface_forms:
        mention = row.get("@name", "").strip()
        if not mention:
            continue
        if entity_mentions and not _mention_matches(mention, entity_mentions):
            continue

        mention_norm = _normalize_text(mention)
        if mention_norm in seen_mentions:
            continue
        seen_mentions.add(mention_norm)

        resources = row.get("resource", [])
        if isinstance(resources, dict):
            resources = [resources]

        ranked: list[dict[str, Any]] = []
        for resource in resources:
            uri_tail = resource.get("@uri", "")
            if not uri_tail:
                continue
            ranked.append(
                {
                    "uri": uri_tail if uri_tail.startswith("http") else f"http://dbpedia.org/resource/{uri_tail}",
                    "label": resource.get("@label", "") or _split_uri_tail(uri_tail),
                    "final_score": float(resource.get("@finalScore", "0") or 0.0),
                    "support": float(resource.get("@support", "0") or 0.0),
                    "contextual_score": float(resource.get("@contextualScore", "0") or 0.0),
                }
            )

        ranked.sort(
            key=lambda item: (
                -item.get("final_score", 0.0),
                -item.get("contextual_score", 0.0),
                -item.get("support", 0.0),
                item.get("label", ""),
            )
        )
        if ranked:
            groups.append(MentionCandidateGroup(mention=mention, candidates=ranked[:top_k]))

    return groups


def _candidate_surface_forms(entity: dict[str, Any]) -> list[str]:
    forms = []
    for key in ("label", "surface_form", "surface", "name"):
        value = entity.get(key)
        if isinstance(value, str) and value.strip():
            forms.append(value.strip())
    for key in ("labels", "aliases", "alt_labels", "surface_forms"):
        values = entity.get(key)
        if isinstance(values, list):
            forms.extend(v.strip() for v in values if isinstance(v, str) and v.strip())
    if not forms and entity.get("uri"):
        forms.append(_split_uri_tail(entity["uri"]))
    unique: list[str] = []
    seen: set[str] = set()
    for form in forms:
        norm = _normalize_text(form)
        if norm and norm not in seen:
            seen.add(norm)
            unique.append(form)
    return unique


def retrieve_entity_groups_local_spotlight_style(
    question: str,
    kg_profile: dict,
    top_k: int,
) -> list[MentionCandidateGroup]:
    """Spotlight-equivalent local linker for non-DBpedia KGs.

    The workflow matches the same high-level function as Spotlight:
    question -> candidate mentions -> entity candidates.
    The difference is only the entity inventory: here it is the local KG profile.
    """
    mentions = _expand_entity_surface_forms(_extract_entity_mentions(question))
    groups: list[MentionCandidateGroup] = []

    for mention in mentions:
        mention_norm = _normalize_text(mention)
        mention_tokens = _tokenize(mention, remove_stop_words=True)
        ranked: list[tuple[tuple[float, float, float, float], dict[str, Any]]] = []
        for entity in kg_profile.get("entities", []):
            best_rank: tuple[float, float, float, float] | None = None
            best_label = entity.get("label", "") or _split_uri_tail(entity.get("uri", ""))
            for surface in _candidate_surface_forms(entity):
                surface_norm = _normalize_text(surface)
                exact = 1.0 if surface_norm == mention_norm else 0.0
                contains = 1.0 if mention_norm and mention_norm in surface_norm else 0.0
                token_overlap = _fuzzy_match_score(mention_tokens, surface)
                sequence = _sequence_similarity(mention, surface)
                rank = (exact, contains, token_overlap, sequence)
                if best_rank is None or rank > best_rank:
                    best_rank = rank
                    best_label = surface

            if best_rank and best_rank > (0.0, 0.0, 0.0, 0.0):
                ranked.append(
                    (
                        best_rank,
                        {
                            "uri": entity.get("uri", ""),
                            "label": best_label,
                        },
                    )
                )

        ranked.sort(
            key=lambda item: (-item[0][0], -item[0][1], -item[0][2], -item[0][3], item[1].get("label", ""))
        )
        if ranked:
            groups.append(MentionCandidateGroup(mention=mention, candidates=[candidate for _, candidate in ranked[:top_k]]))

    return groups


def _build_relation_focus(question: str, entity_mentions: list[str]) -> str:
    focused = question
    for mention in entity_mentions:
        if mention:
            focused = re.sub(re.escape(mention), " ", focused, flags=re.IGNORECASE)
    return re.sub(r"\s+", " ", focused).strip()


def _score_schema_candidate(question_focus: str, label: str, uri: str) -> tuple[float, float, float]:
    focus_tokens = _tokenize(question_focus, remove_stop_words=True)
    label_norm = _normalize_text(label)
    overlap = _fuzzy_match_score(focus_tokens, label_norm)
    stem_overlap = _fuzzy_match_score(_stemmed_tokens(question_focus), " ".join(_stemmed_tokens(label_norm)))
    sequence = max(
        _sequence_similarity(question_focus, label_norm),
        _sequence_similarity(" ".join(_stemmed_tokens(question_focus)), " ".join(_stemmed_tokens(label_norm))),
    )
    uri_tail = max(
        _sequence_similarity(question_focus, _split_uri_tail(uri)),
        _sequence_similarity(" ".join(_stemmed_tokens(question_focus)), " ".join(_stemmed_tokens(_split_uri_tail(uri)))),
    )
    return (max(overlap, stem_overlap), sequence, uri_tail)


def _score_class_candidate(question_focus: str, label: str, uri: str) -> tuple[float, float, float]:
    focus_tokens = _tokenize(question_focus, remove_stop_words=True)
    label_norm = _normalize_text(label)
    overlap = _fuzzy_match_score(focus_tokens, label_norm)
    sequence = _sequence_similarity(question_focus, label_norm)
    uri_tail = _sequence_similarity(question_focus, _split_uri_tail(uri))
    return (overlap, sequence, uri_tail)


def _extract_schema_mentions(
    question_focus: str,
    kg_items: list[dict],
    scorer,
    *,
    min_overlap: float,
    min_sequence: float,
    min_uri_tail: float,
) -> list[str]:
    tokens = _tokenize(question_focus, remove_stop_words=True)
    if not tokens:
        return []

    phrases: list[str] = []
    max_n = min(4, len(tokens))
    for n in range(1, max_n + 1):
        for i in range(0, len(tokens) - n + 1):
            phrases.append(" ".join(tokens[i : i + n]))

    best_matches: list[tuple[tuple[float, float, float], str]] = []
    seen: set[str] = set()
    for phrase in phrases:
        if phrase in seen:
            continue
        seen.add(phrase)
        best_rank = (0.0, 0.0, 0.0)
        for item in kg_items:
            rank = scorer(phrase, item.get("label", ""), item.get("uri", ""))
            if rank > best_rank:
                best_rank = rank
        overlap, sequence, uri_tail = best_rank
        if overlap >= min_overlap or sequence >= min_sequence or uri_tail >= min_uri_tail:
            best_matches.append((best_rank, phrase))

    best_matches.sort(key=lambda item: (-item[0][0], -item[0][1], -item[0][2], -len(item[1]), item[1]))
    selected: list[str] = []
    for _rank, phrase in best_matches:
        if any(phrase in chosen or chosen in phrase for chosen in selected):
            continue
        selected.append(phrase)
    return selected


def _retrieve_schema_groups(
    mentions: list[str],
    kg_items: list[dict],
    top_k: int,
    scorer,
) -> list[MentionCandidateGroup]:
    groups: list[MentionCandidateGroup] = []
    for mention in mentions:
        ranked: list[tuple[tuple[float, float, float], dict[str, Any]]] = []
        for item in kg_items:
            label = item.get("label", "")
            uri = item.get("uri", "")
            rank = scorer(mention, label, uri)
            if rank > (0.0, 0.0, 0.0):
                ranked.append((rank, {"uri": uri, "label": label}))
        ranked.sort(key=lambda item: (-item[0][0], -item[0][1], -item[0][2], item[1].get("label", "")))
        if ranked:
            groups.append(MentionCandidateGroup(mention=mention, candidates=[candidate for _, candidate in ranked[:top_k]]))
    return groups


def retrieve_relation_groups(question: str, kg_profile: dict, top_k: int) -> list[MentionCandidateGroup]:
    properties = kg_profile.get("properties", [])
    if not properties:
        return []
    entity_mentions = _extract_entity_mentions(question)
    question_focus = _build_relation_focus(question, entity_mentions)
    mentions = _extract_schema_mentions(
        question_focus,
        properties,
        _score_schema_candidate,
        min_overlap=0.5,
        min_sequence=0.7,
        min_uri_tail=0.7,
    )
    return _retrieve_schema_groups(mentions, properties, top_k, _score_schema_candidate)


def retrieve_class_groups(question: str, kg_profile: dict, top_k: int) -> list[MentionCandidateGroup]:
    classes = kg_profile.get("classes", [])
    if not classes:
        return []
    entity_mentions = _extract_entity_mentions(question)
    question_focus = _build_relation_focus(question, entity_mentions)
    mentions = _extract_schema_mentions(
        question_focus,
        classes,
        _score_class_candidate,
        min_overlap=0.5,
        min_sequence=0.82,
        min_uri_tail=0.82,
    )
    return _retrieve_schema_groups(mentions, classes, top_k, _score_class_candidate)


def build_context(
    request: QueryRequest,
    dataset: DatasetConfig,
    runtime: RuntimeConfig,
    kg_profile: dict,
) -> ContextPackage:
    """Build the compact context package for generation and semantic judging."""
    question = request.question
    answer_type = infer_answer_type(question)
    relation_groups = retrieve_relation_groups(question, kg_profile, runtime.relation_top_k)
    class_groups = retrieve_class_groups(question, kg_profile, runtime.class_top_k)

    if dataset.mode == "dbpedia":
        entity_groups = retrieve_entity_groups_dbpedia_spotlight(
            question,
            runtime.entity_top_k,
            runtime.dbpedia_spotlight_base_url,
            request.language,
        )
    else:
        entity_groups = retrieve_entity_groups_local_spotlight_style(
            question,
            kg_profile,
            runtime.entity_top_k,
        )

    context = ContextPackage(
        entity_groups=entity_groups,
        relation_groups=relation_groups,
        class_groups=class_groups,
        answer_type_hint=answer_type,
        prefix_hints=dataset.default_prefixes,
    )

    logger.info(
        "Context built: %d entity mentions, %d relation mentions, %d class mentions, type=%s",
        len(entity_groups),
        len(relation_groups),
        len(class_groups),
        answer_type,
    )
    return context
