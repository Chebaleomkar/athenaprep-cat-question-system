"""Retrieval quality: Precision@3, Recall@3 and MRR on labelled queries.

    python -m eval.retrieval_eval

eval/retrieval_queries.jsonl holds natural-language needs (`text`) and slot-like queries
(`topic`, `difficulty`, `trap_type`). Each lists the reference ids that would be useful
grounding. The dense search is compared with a keyword-overlap baseline over the same text.
With about two references per topic, Precision@3 cannot exceed the ceiling printed below.
"""

from __future__ import annotations

import json
import re
from pathlib import Path

from src.config import ROOT, Settings
from src.retrieval.corpus import load_references
from src.retrieval.index import Retriever, reference_document, slot_query
from src.schemas import ReferenceItem, Slot

QUERIES_PATH = ROOT / "eval" / "retrieval_queries.jsonl"
OUT_PATH = ROOT / "outputs" / "retrieval_eval.json"
K = 3
RANK_DEPTH = 10

_STOPWORDS = frozenset(
    ["a", "an", "the", "of", "to", "in", "on", "for", "and", "or", "is", "are", "be", "by", "with", "from", "at", "as", "that", "this", "which", "what", "how", "question", "questions", "type", "about", "i", "need", "want", "some", "any", "give", "me", "typical", "error", "difficulty"]
)


def _tokens(text: str) -> set[str]:
    return {w.removesuffix("s") for w in re.findall(r"[a-z]+", text.lower()) if w not in _STOPWORDS}


def keyword_rank(query: str, section: str, references: list[ReferenceItem]) -> list[str]:
    q = _tokens(query)
    scored = [
        (-len(q & _tokens(reference_document(r))), r.reference_id)
        for r in references
        if r.section == section
    ]
    return [rid for _, rid in sorted(scored)][:RANK_DEPTH]


def load_queries(path: Path = QUERIES_PATH) -> list[dict]:
    return [
        json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()
    ]


def score(ranked: list[str], relevant: set[str]) -> dict[str, float]:
    hits = sum(r in relevant for r in ranked[:K])
    first = next((i for i, r in enumerate(ranked[:RANK_DEPTH], start=1) if r in relevant), None)
    return {
        "precision": hits / K,
        "recall": hits / len(relevant),
        "rr": 1 / first if first else 0.0,
    }


def summarise(rows: list[dict[str, float]]) -> dict[str, float]:
    n = len(rows)
    return {
        "n": n,
        "precision_at_3": round(sum(r["precision"] for r in rows) / n, 3),
        "recall_at_3": round(sum(r["recall"] for r in rows) / n, 3),
        "mrr": round(sum(r["rr"] for r in rows) / n, 3),
    }


def main() -> None:
    settings = Settings()
    references = load_references(settings)
    retriever = Retriever(settings)
    queries = load_queries()

    per_system: dict[str, list[tuple[dict, dict[str, float], list[str]]]] = {
        "dense": [],
        "dense_no_query_instruction": [],
        "keyword": [],
        "dense_with_difficulty_first": [],
    }
    for q in queries:
        relevant = set(q["relevant_ids"])
        if q["kind"] == "slot":
            slot = Slot(
                question_id=q["query_id"],
                section=q["section"],
                topic=q["topic"],
                target_difficulty=q["difficulty"],
                trap_type=q["trap_type"],
            )
            text = slot_query(slot)
            production = [r.reference_id for r in retriever.retrieve(slot).references]
            per_system["dense_with_difficulty_first"].append(
                (q, score(production, relevant), production)
            )
        else:
            text = q["text"]
        dense = [
            r.reference_id for r, _ in retriever.search_references(text, q["section"], RANK_DEPTH)
        ]
        instruction, retriever.query_prefix = retriever.query_prefix, ""
        plain = [
            r.reference_id for r, _ in retriever.search_references(text, q["section"], RANK_DEPTH)
        ]
        retriever.query_prefix = instruction
        keyword = keyword_rank(text, q["section"], references)
        per_system["dense_no_query_instruction"].append((q, score(plain, relevant), plain))
        per_system["dense"].append((q, score(dense, relevant), dense))
        per_system["keyword"].append((q, score(keyword, relevant), keyword))

    ceiling = {
        "precision_at_3": round(
            sum(min(K, len(q["relevant_ids"])) / K for q in queries) / len(queries), 3
        ),
        "recall_at_3": round(
            sum(min(K, len(q["relevant_ids"])) / len(q["relevant_ids"]) for q in queries)
            / len(queries),
            3,
        ),
    }
    report: dict = {"queries": len(queries), "ceiling": ceiling, "systems": {}}
    for name, results in per_system.items():
        rows = [s for _, s, _ in results]
        report["systems"][name] = {
            "overall": summarise(rows),
            "by_section": {
                sec: summarise([s for q, s, _ in results if q["section"] == sec])
                for sec in ("QUANT", "VARC", "DILR")
                if any(q["section"] == sec for q, _, _ in results)
            },
            "by_kind": {
                kind: summarise([s for q, s, _ in results if q["kind"] == kind])
                for kind in ("natural", "slot")
                if any(q["kind"] == kind for q, _, _ in results)
            },
            "misses": [
                {"query_id": q["query_id"], "relevant": q["relevant_ids"], "top3": ranked[:K]}
                for q, s, ranked in results
                if s["recall"] < 1
            ],
        }
    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    OUT_PATH.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
