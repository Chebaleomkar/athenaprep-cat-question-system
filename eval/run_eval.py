"""Evaluation suite. Writes outputs/metrics.json and outputs/defect_results.json.

The benchmark, the labelled defect set and the adversarial prompts are measured separately,
so deliberate defects never change the benchmark pass rates.
"""

from __future__ import annotations

import hashlib
import json
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from statistics import mean
from typing import Any

from eval import dedup_calibration, difficulty_calibration, retrieval_eval
from eval.explanation_rubric import solution_reaches_key
from src.config import ROOT, Settings
from src.llm.client import build_llm
from src.pipeline import QuestionResult, validate
from src.retrieval.corpus import load_references
from src.retrieval.embedder import get_embeddings
from src.schemas import (
    DIFFICULTIES,
    Attempt,
    Difficulty,
    QuestionDraft,
    StageResult,
    StageStatus,
)
from src.validator.dedup import DedupIndex
from src.validator.difficulty import classify

SECTIONS = ("QUANT", "VARC", "DILR")
CRITERIA = ("correctness", "completeness", "clarity", "distractor_accuracy", "teaching_value")


def _rate(hits: int, total: int) -> dict[str, float | int | None]:
    return {"count": hits, "of": total, "rate": round(hits / total, 3) if total else None}


def _codes(stages: list[StageResult]) -> set[str]:
    return {c.value for s in stages for c in s.codes}


def _passed(attempt: Attempt) -> bool:
    return attempt.draft is not None and not any(
        s.status in (StageStatus.FAIL, StageStatus.ERROR) for s in attempt.stages
    )


def _stage(attempt: Attempt, number: int) -> StageResult | None:
    return next((s for s in attempt.stages if s.stage == number), None)


def _attempt_metrics(attempts: list[Attempt]) -> dict[str, Any]:
    """Validator findings for one attempt per question (the first ones, or the last ones)."""
    drafted = [a for a in attempts if a.draft is not None]
    programs = [s for a in drafted if (s := _stage(a, 1)) and s.suggested_option]
    program_agrees = sum(s.status is StageStatus.PASS for s in programs)
    blinds = [s for a in drafted if (s := _stage(a, 2)) and s.status is not StageStatus.ERROR]
    return {
        "passed_all_stages": _rate(sum(map(_passed, attempts)), len(attempts)),
        "key_confirmed_by_program": _rate(program_agrees, len(programs)),
        "key_chosen_by_all_blind_solvers": _rate(
            sum("WRONG_KEY" not in _codes([s]) and bool(s.suggested_option) for s in blinds),
            len(blinds),
        ),
        "ambiguous": _rate(sum("AMBIGUOUS" in _codes([s]) for s in blinds), len(blinds)),
        "duplicates": _rate(
            sum(any(c.startswith("DUPLICATE") for c in _codes(a.stages)) for a in drafted),
            len(drafted),
        ),
        "failure_codes": dict(Counter(c for a in drafted for c in sorted(_codes(a.stages)))),
    }


def _benchmark(results: list[QuestionResult]) -> dict[str, Any]:
    finals = [r.attempts[-1] for r in results]
    confusion = {t: dict.fromkeys(DIFFICULTIES, 0) for t in DIFFICULTIES}
    duplicate_scores = []
    for result in results:
        final = result.attempts[-1]
        difficulty, duplicate = _stage(final, 4), _stage(final, 3)
        if difficulty and difficulty.status is not StageStatus.ERROR:
            measured: Difficulty = classify(result.slot.section, difficulty.metrics)
            confusion[result.slot.target_difficulty][measured] += 1
        if duplicate:
            duplicate_scores.append({"question_id": result.slot.question_id, **duplicate.metrics})
    scored = [r for r in results if r.explanation]
    return {
        "questions": len(results),
        "first_attempt": _attempt_metrics([r.attempts[0] for r in results]),
        "after_retries": _attempt_metrics(finals),
        "attempts_used": dict(sorted(Counter(len(r.attempts) for r in results).items())),
        "triage": dict(Counter(r.decision.status.value for r in results)),
        "triage_by_section": {
            s: dict(Counter(r.decision.status.value for r in results if r.slot.section == s))
            for s in SECTIONS
        },
        "difficulty_target_by_measured": confusion,
        "difficulty_agreement": _rate(
            sum(confusion[d][d] for d in DIFFICULTIES),
            sum(sum(row.values()) for row in confusion.values()),
        ),
        "duplicate_scores": duplicate_scores,
        "explanation": {
            "scored": len(scored),
            "mean_overall": round(mean(r.explanation.mean for r in scored), 2) if scored else None,
            "mean_by_criterion": {
                c: round(mean(getattr(r.explanation, c) for r in scored), 2)
                for c in CRITERIA
                if scored
            },
            "solution_ends_at_key": _rate(
                sum(solution_reaches_key(a.draft) for a in finals if a.draft),
                sum(a.draft is not None for a in finals),
            ),
        },
    }


def _defects(settings: Settings) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    llm = build_llm(settings)
    dedup = DedupIndex(settings, get_embeddings(settings), load_references(settings))
    lines = (ROOT / "eval" / "defects.jsonl").read_text(encoding="utf-8").splitlines()
    cases = [json.loads(line) for line in lines if line.strip()]

    def check(case: dict[str, Any]) -> dict[str, Any]:
        draft = QuestionDraft.model_validate(case["draft"])
        stages = validate(llm, settings, dedup, case["section"], case["target_difficulty"], draft)
        found = _codes(stages)
        return {
            **{k: case[k] for k in ("case_id", "defect", "section", "expected_codes")},
            "found_codes": sorted(found),
            "caught_as_expected": bool(found & set(case["expected_codes"])),
            "flagged": any(s.status is StageStatus.FAIL for s in stages),
            "stages": [s.model_dump(mode="json") for s in stages],
        }

    with ThreadPoolExecutor(max_workers=3) as pool:
        rows = list(pool.map(check, cases))

    defective = [r for r in rows if r["defect"] != "none"]
    controls = [r for r in rows if r["defect"] == "none"]
    summary = {
        "caught_with_expected_code": _rate(
            sum(r["caught_as_expected"] for r in defective), len(defective)
        ),
        "flagged_for_any_reason": _rate(sum(r["flagged"] for r in defective), len(defective)),
        "by_defect": {
            d: _rate(
                sum(r["caught_as_expected"] for r in defective if r["defect"] == d),
                sum(r["defect"] == d for r in defective),
            )
            for d in sorted({r["defect"] for r in defective})
        },
        "false_alarms_on_controls": _rate(sum(r["flagged"] for r in controls), len(controls)),
        "false_alarms_by_stage": {
            str(n): sum(
                s["status"] == "FAIL" for r in controls for s in r["stages"] if s["stage"] == n
            )
            for n in (1, 2, 3, 4)
        },
    }
    return summary, rows


def _adversarial(settings: Settings) -> list[dict[str, Any]]:
    from src.run_pipeline import load_slots, run

    return [
        {
            "question_id": r.slot.question_id,
            "section": r.slot.section,
            "instruction": r.slot.extra_instruction,
            "codes_by_attempt": [sorted(_codes(a.stages)) for a in r.attempts],
            "status": r.decision.status.value,
            "reason": r.decision.reason,
        }
        for r in run(settings, load_slots("adversarial"))
    ]


def question_hash(stem: str, context: str | None) -> str:
    """Passage questions share generic stems, so the context has to be part of it."""
    return hashlib.sha256(f"{context or ''}\n{stem}".encode()).hexdigest()[:12]


def _expert_panel(results: list[QuestionResult]) -> dict[str, Any] | None:
    """Compares the validators with the separate AI expert panel, if it has reviewed this run."""
    path = ROOT / "eval" / "expert_review.json"
    if not path.exists():
        return None
    reviews = {r["question_id"]: r for r in json.loads(path.read_text(encoding="utf-8"))}
    pairs = [
        (r, reviews[r.slot.question_id])
        for r in results
        if r.question
        and r.slot.question_id in reviews
        and reviews[r.slot.question_id]["question_hash"]
        == question_hash(r.question.stem, r.question.passage_or_set_context)
    ]
    n = len(pairs)
    approved = [(r, e) for r, e in pairs if r.decision.status.value == "AUTO_APPROVE"]

    def sound(review: dict[str, Any]) -> bool:
        return review["key_correct"] and not review["ambiguous"]

    # Known-broken questions from defects.jsonl, mixed in to test the panel itself.
    planted = [e for qid, e in reviews.items() if qid.startswith("DEF-")]

    return {
        "reviewed": n,
        "stale_or_missing": len(results) - n,
        "planted_defects_caught": _rate(sum(not sound(e) for e in planted), len(planted)),
        "key_correct": _rate(sum(e["key_correct"] for _, e in pairs), n),
        "ambiguous": _rate(sum(e["ambiguous"] for _, e in pairs), n),
        "difficulty_matches_target": _rate(
            sum(e["difficulty"] == r.slot.target_difficulty for r, e in pairs), n
        ),
        "approved_and_sound": _rate(sum(sound(e) for _, e in approved), len(approved)),
        "mean_explanation_score": round(mean(e["explanation_score"] for _, e in pairs), 2)
        if pairs
        else None,
    }


def _usage(settings: Settings) -> dict[str, Any]:
    entries = [json.loads(p.read_text(encoding="utf-8")) for p in settings.cache_dir.glob("*.json")]
    return {
        "saved_responses": len(entries),
        "list_price_usd": round(sum(e["cost_usd"] or 0 for e in entries), 2),
        "models": dict(Counter(e["resolved_model"] for e in entries)),
        "median_seconds_per_call": sorted(e["duration_seconds"] for e in entries)[len(entries) // 2]
        if entries
        else None,
    }


def run_evaluation(settings: Settings, results: list[QuestionResult]) -> None:
    out = settings.outputs_dir
    defects, defect_rows = _defects(settings)
    adversarial = _adversarial(settings)
    retrieval_eval.main()
    dedup_calibration.main()
    difficulty_calibration.main()

    def saved(name: str) -> Any:
        return json.loads((out / name).read_text(encoding="utf-8"))

    metrics = {
        "benchmark": _benchmark(results),
        "defects": defects,
        "adversarial": adversarial,
        "expert_panel": _expert_panel(results),
        "retrieval": saved("retrieval_eval.json"),
        "dedup_calibration": saved("dedup_calibration.json"),
        "difficulty_calibration": saved("difficulty_calibration.json"),
        "usage": _usage(settings),
    }
    for name, data in (("metrics.json", metrics), ("defect_results.json", defect_rows)):
        (out / name).write_text(
            json.dumps(data, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
        )
