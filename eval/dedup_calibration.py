"""Set the Stage 3 thresholds from labelled pairs and report precision and recall.

    python -m eval.dedup_calibration

Labels in eval/dedup_pairs.jsonl:
  duplicate_text       paraphrase of the same question. Both views should flag it.
  duplicate_structure  same template with other numbers or names. The template view should flag it.
  not_duplicate        same topic but a different question, same passage with another question,
                       one generic stem on another passage, or unrelated.
The `splits` section scores embeddings alone. `with_judge` scores the stage as it runs:
embeddings nominate suspects and a model compares each pair.
Thresholds are fitted on the `calibration` split only. The `heldout` split is only scored.
"""

from __future__ import annotations

import itertools
import json
import statistics
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from src.config import ROOT, Settings
from src.llm.client import build_llm
from src.retrieval.embedder import get_embeddings
from src.schemas import BlindQuestion
from src.validator import dedup

PAIRS_PATH = ROOT / "eval" / "dedup_pairs.jsonl"
OUT_PATH = ROOT / "outputs" / "dedup_calibration.json"


def load_pairs(path: Path = PAIRS_PATH) -> list[dict]:
    rows = []
    for n, line in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
        if not line.strip():
            continue
        row = json.loads(line)
        try:
            row["qa"] = BlindQuestion.model_validate(row["a"])
            row["qb"] = BlindQuestion.model_validate(row["b"])
        except ValueError as exc:
            raise ValueError(f"{path}:{n}: {exc}") from exc
        rows.append(row)
    return rows


def confusion(
    scores: list[float], positives: list[bool], threshold: float
) -> tuple[int, int, int, int]:
    tp = sum(s >= threshold and p for s, p in zip(scores, positives, strict=True))
    fp = sum(s >= threshold and not p for s, p in zip(scores, positives, strict=True))
    fn = sum(s < threshold and p for s, p in zip(scores, positives, strict=True))
    tn = sum(s < threshold and not p for s, p in zip(scores, positives, strict=True))
    return tp, fp, fn, tn


def precision_recall(tp: int, fp: int, fn: int) -> tuple[float | None, float | None]:
    return (tp / (tp + fp) if tp + fp else None, tp / (tp + fn) if tp + fn else None)


def fit_threshold(scores: list[float], positives: list[bool]) -> float:
    """Best F1 on the fitting data. Equal-F1 thresholds are contiguous, so take their median."""
    ordered = sorted(set(scores))
    candidates = [(a + b) / 2 for a, b in itertools.pairwise(ordered)]
    best_f1 = -1.0
    best: list[float] = []
    for t in candidates:
        tp, fp, fn, _ = confusion(scores, positives, t)
        f1 = 2 * tp / (2 * tp + fp + fn) if tp else 0.0
        if f1 > best_f1 + 1e-12:
            best_f1, best = f1, [t]
        elif abs(f1 - best_f1) <= 1e-12:
            best.append(t)
    return round(statistics.median(best), 2)


def main() -> None:
    settings = Settings()
    llm = build_llm(settings)
    pairs = load_pairs()
    scored = dedup.pairwise_scores(get_embeddings(settings), [(p["qa"], p["qb"]) for p in pairs])
    with ThreadPoolExecutor(max_workers=6) as pool:
        verdicts = list(
            pool.map(lambda p: dedup.judge_pair(llm, settings, p["qa"], p["qb"]), pairs)
        )
    for p, (text, structure) in zip(pairs, scored, strict=True):
        p["text"], p["structure"] = text, structure
    for p, verdict in zip(pairs, verdicts, strict=True):
        p["judged_same"] = verdict.same_problem
        p["caught"] = verdict.same_problem and (
            max(p["text"], p["structure"]) >= dedup.SUSPECT_THRESHOLD
        )
    with_judge = {}
    for name, part in (
        ("all", pairs),
        ("heldout", [p for p in pairs if p["split"] == "heldout"]),
        ("semantic", [p for p in pairs if p["label"] == "duplicate_semantic"]),
    ):
        duplicates = [p for p in part if p["label"] != "not_duplicate"]
        others = [p for p in part if p["label"] == "not_duplicate"]
        with_judge[name] = {
            "duplicates": len(duplicates),
            "caught": sum(p["caught"] for p in duplicates),
            "not_duplicates": len(others),
            "false_alarms": sum(p["caught"] for p in others),
        }

    # duplicate_semantic pairs (same argument, different wording) are reported, never fitted or counted.
    semantic = [p for p in pairs if p["label"] == "duplicate_semantic"]
    pairs = [p for p in pairs if p["label"] != "duplicate_semantic"]
    cal = [p for p in pairs if p["split"] == "calibration"]
    text_ok = [p for p in cal if p["label"] != "duplicate_structure"]
    text_threshold = fit_threshold(
        [p["text"] for p in text_ok], [p["label"] == "duplicate_text" for p in text_ok]
    )
    structure_threshold = fit_threshold(
        [p["structure"] for p in cal], [p["label"] != "not_duplicate" for p in cal]
    )

    report: dict = {
        "fitted": {"text": text_threshold, "structure": structure_threshold},
        "in_dedup_py": {"text": dedup.TEXT_THRESHOLD, "structure": dedup.STRUCTURE_THRESHOLD},
        "with_judge": with_judge,
        "pairs": len(pairs),
        "splits": {},
        "score_ranges": {},
        "semantic_pairs": [
            {
                "pair_id": p["pair_id"],
                "section": p["section"],
                "split": p["split"],
                "text": round(p["text"], 3),
                "structure": round(p["structure"], 3),
                "flagged": p["text"] >= dedup.TEXT_THRESHOLD
                or p["structure"] >= dedup.STRUCTURE_THRESHOLD,
            }
            for p in semantic
        ],
        "by_kind": {},
    }
    for kind in sorted({p["kind"] for p in pairs}):
        group = [p for p in pairs if p["kind"] == kind]
        report["by_kind"][kind] = {
            "n": len(group),
            "text": [
                round(min(p["text"] for p in group), 3),
                round(max(p["text"] for p in group), 3),
            ],
            "structure": [
                round(min(p["structure"] for p in group), 3),
                round(max(p["structure"] for p in group), 3),
            ],
        }
    for label in ("duplicate_text", "duplicate_structure", "not_duplicate"):
        group = [p for p in pairs if p["label"] == label]
        report["score_ranges"][label] = {
            "n": len(group),
            "text_min": round(min(p["text"] for p in group), 3),
            "text_max": round(max(p["text"] for p in group), 3),
            "structure_min": round(min(p["structure"] for p in group), 3),
            "structure_max": round(max(p["structure"] for p in group), 3),
        }

    for split in ("calibration", "heldout"):
        part = [p for p in pairs if p["split"] == split]
        is_dup = [p["label"] != "not_duplicate" for p in part]
        flagged = [
            p["text"] >= dedup.TEXT_THRESHOLD or p["structure"] >= dedup.STRUCTURE_THRESHOLD
            for p in part
        ]
        tp = sum(f and d for f, d in zip(flagged, is_dup, strict=True))
        fp = sum(f and not d for f, d in zip(flagged, is_dup, strict=True))
        fn = sum(d and not f for f, d in zip(flagged, is_dup, strict=True))
        precision, recall = precision_recall(tp, fp, fn)
        errors = [
            {
                "pair_id": p["pair_id"],
                "kind": p["kind"],
                "label": p["label"],
                "section": p["section"],
                "text": round(p["text"], 3),
                "structure": round(p["structure"], 3),
            }
            for p, f, d in zip(part, flagged, is_dup, strict=True)
            if f != d
        ]
        report["splits"][split] = {
            "pairs": len(part),
            "duplicates": sum(is_dup),
            "tp": tp,
            "fp": fp,
            "fn": fn,
            "precision": precision,
            "recall": recall,
            "errors": errors,
        }

    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    OUT_PATH.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))
    if report["fitted"] != report["in_dedup_py"]:
        print("\nNOTE: dedup.py constants differ from the fitted values. Update them and rerun.")


if __name__ == "__main__":
    main()
