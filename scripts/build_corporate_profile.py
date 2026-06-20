#!/usr/bin/env python3
from __future__ import annotations

import json
from pathlib import Path
from urllib.parse import unquote

from rdflib import Graph, Literal, RDF, RDFS, URIRef
from rdflib.namespace import OWL, FOAF

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data" / "corporate_2026"
OUTPUT_PATH = ROOT / "kg_profiles" / "corporate_2026.json"

VOCAB_PATH = DATA_DIR / "prod-vocab.ttl"
INST_PATH = DATA_DIR / "prod-inst.ttl"

PV_NAME = URIRef("http://ld.company.org/prod-vocab/name")
INSTANCE_PREFIXES = (
    "http://ld.company.org/prod-instances/",
    "http://dbpedia.org/resource/",
)
SKIP_PREFIXES = (
    "http://creativecommons.org/",
    "https://ns.eccenca.com/",
    "http://purl.org/",
    "http://rdfs.org/",
    "http://xmlns.com/foaf/",
    "http://www.w3.org/",
    "http://ld.company.org/prod-vocab/",
)

PROPERTY_TYPES = {
    RDF.Property,
    OWL.ObjectProperty,
    OWL.DatatypeProperty,
    OWL.AnnotationProperty,
}
CLASS_TYPES = {
    OWL.Class,
    RDFS.Class,
}


def split_uri_tail(uri: str) -> str:
    tail = uri.rsplit("/", 1)[-1].rsplit("#", 1)[-1]
    tail = unquote(tail).replace("_", " ").replace("-", " ")
    return " ".join(tail.split()).strip()


def choose_literal(values: list[Literal]) -> str | None:
    if not values:
        return None

    def rank(lit: Literal) -> tuple[int, int, str]:
        lang = (lit.language or "").lower()
        if lang == "en":
            lang_rank = 0
        elif lang == "":
            lang_rank = 1
        else:
            lang_rank = 2
        return (lang_rank, len(str(lit)), str(lit))

    return str(sorted(values, key=rank)[0]).strip() or None


def get_label(graph: Graph, subject: URIRef) -> str | None:
    labels: list[Literal] = []
    for predicate in (RDFS.label, PV_NAME, FOAF.name):
        labels.extend(obj for obj in graph.objects(subject, predicate) if isinstance(obj, Literal))
    return choose_literal(labels)


def get_comment(graph: Graph, subject: URIRef) -> str | None:
    comments = [obj for obj in graph.objects(subject, RDFS.comment) if isinstance(obj, Literal)]
    return choose_literal(comments)


def main() -> int:
    if not VOCAB_PATH.exists() or not INST_PATH.exists():
        raise SystemExit(
            f"Missing corporate TTL files. Expected {VOCAB_PATH} and {INST_PATH}. "
            "Run scripts/fetch_corporate_2026_data.sh first."
        )

    graph = Graph()
    graph.parse(VOCAB_PATH)
    graph.parse(INST_PATH)

    classes: dict[str, dict] = {}
    properties: dict[str, dict] = {}

    for subject, _, obj in graph.triples((None, RDF.type, None)):
        if not isinstance(subject, URIRef):
            continue
        uri = str(subject)
        label = get_label(graph, subject) or split_uri_tail(uri)
        comment = get_comment(graph, subject)

        if obj in CLASS_TYPES:
            classes[uri] = {"uri": uri, "label": label}
            if comment:
                classes[uri]["comment"] = comment
        elif obj in PROPERTY_TYPES:
            properties[uri] = {"uri": uri, "label": label}
            if comment:
                properties[uri]["comment"] = comment

    entities: dict[str, dict] = {}
    for subject, predicate, obj in graph:
        for term in (subject, obj):
            if not isinstance(term, URIRef):
                continue
            uri = str(term)
            if uri in classes or uri in properties:
                continue
            if any(uri.startswith(prefix) for prefix in SKIP_PREFIXES):
                continue
            if not any(uri.startswith(prefix) for prefix in INSTANCE_PREFIXES):
                continue

            label = get_label(graph, term) or split_uri_tail(uri)
            if not label:
                continue

            entry = entities.setdefault(uri, {"uri": uri, "label": label})
            comment = get_comment(graph, term)
            if comment and "comment" not in entry:
                entry["comment"] = comment

    profile = {
        "entities": sorted(entities.values(), key=lambda item: (item["label"].lower(), item["uri"])),
        "properties": sorted(properties.values(), key=lambda item: (item["label"].lower(), item["uri"])),
        "classes": sorted(classes.values(), key=lambda item: (item["label"].lower(), item["uri"])),
        "metadata": {
            "dataset_id": "https://text2sparql.aksw.org/2026/corporate/",
            "source_files": [str(VOCAB_PATH.relative_to(ROOT)), str(INST_PATH.relative_to(ROOT))],
            "entity_count": len(entities),
            "property_count": len(properties),
            "class_count": len(classes),
        },
    }

    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    OUTPUT_PATH.write_text(json.dumps(profile, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    print(f"Wrote {OUTPUT_PATH}")
    print(
        json.dumps(
            {
                "entities": len(profile["entities"]),
                "properties": len(profile["properties"]),
                "classes": len(profile["classes"]),
            },
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
