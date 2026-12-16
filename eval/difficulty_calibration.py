"""Fits the Stage 4 cut-offs on seed questions and checks them on held-out ones.

    python -m eval.difficulty_calibration

Each seed item is solved and rated blind once. Because seed keys are verified by code (Quant, DILR) or
by careful reading (VARC), the same solves also measure how accurate the blind solver is.
The labels are the item author's judgement. No student response data exists for them.
"""

from __future__ import annotations

import dataclasses
import json
import logging
from concurrent.futures import ThreadPoolExecutor

from src.config import Settings
from src.llm.client import build_llm
from src.retrieval.corpus import load_references
from src.schemas import DIFFICULTIES, BlindQuestion, ReferenceItem
from src.validator.blind_solver import check_blind
from src.validator.difficulty import (
    CUTOFFS,
    Sample,
    classify,
    extract_features,
    fit_cutoffs,
    rate,
)

log = logging.getLogger(__name__)


def _split(items: list[ReferenceItem]) -> set[str]:
    """Half of every section and difficulty group, so both halves hold all levels."""
    chosen: set[str] = set()
    groups: dict[tuple[str, str], list[str]] = {}
    for item in items:
        groups.setdefault((item.section, item.difficulty), []).append(item.reference_id)
    for ids in groups.values():
        chosen.update(sorted(ids)[::2])
    return chosen


def main() -> None:
    logging.basicConfig(level=logging.INFO)
    settings = dataclasses.replace(Settings(), blind_solves=1)
    llm = build_llm(settings)
    items = load_references(settings)

    def solve(item: ReferenceItem):
        question = BlindQuestion(
            section=item.section,
            stem=item.stem,
            passage_or_set_context=item.passage_or_set_context,
            options=item.options,
        )
        result, solves = check_blind(llm, settings, question, item.correct_option)
        return result, solves, rate(llm, settings, question)

    with ThreadPoolExecutor(max_workers=6) as pool:
        solved = list(pool.map(solve, items))

    samples: dict[str, Sample] = {}
    wrong: list[dict[str, str]] = []
    for item, (result, solves, rating) in zip(items, solved, strict=True):
        if not solves:
            log.warning("%s was not solved: %s", item.reference_id, result.evidence)
            continue
        samples[item.reference_id] = (item.section, extract_features(solves, rating), item.difficulty)
        if solves[0].chosen != item.correct_option:
            wrong.append(
                {
                    "reference_id": item.reference_id,
                    "key": item.correct_option,
                    "solver": solves[0].chosen,
                }
            )

    fit_ids = _split(items)
    half = fit_cutoffs([s for i, s in samples.items() if i in fit_ids])
    final = fit_cutoffs(samples.values())

    def score(ids: set[str], cutoffs) -> dict:
        matrix = {t: dict.fromkeys(DIFFICULTIES, 0) for t in DIFFICULTIES}
        for i in ids & samples.keys():
            section, features, label = samples[i]
            matrix[label][classify(section, features, cutoffs)] += 1
        return {
            "n": len(ids & samples.keys()),
            "agree": sum(matrix[d][d] for d in DIFFICULTIES),
            "matrix_label_by_measured": matrix,
        }

    report = {
        "solver_accuracy_on_seed": {
            "n": len(samples),
            "correct": len(samples) - len(wrong),
            "wrong": wrong,
        },
        "fit_half": score(fit_ids, half),
        "heldout_half": score(samples.keys() - fit_ids, half),
        "cutoffs_from_half": {k: dataclasses.asdict(v) for k, v in half.items()},
        "cutoffs_from_all": {k: dataclasses.asdict(v) for k, v in final.items()},
        "cutoffs_in_use": {k: dataclasses.asdict(v) for k, v in CUTOFFS.items()},
        "features": {
            i: {"section": s, "label": label, **features}
            for i, (s, features, label) in samples.items()
        },
    }
    path = settings.outputs_dir / "difficulty_calibration.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    log.info("Wrote %s", path)


if __name__ == "__main__":
    main()
