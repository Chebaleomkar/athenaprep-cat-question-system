"""Writes run results to outputs/ as JSON, JSONL and CSV."""

from __future__ import annotations

import csv
import hashlib
import json
import math
from pathlib import Path
from typing import Any

from src.config import Settings
from src.pipeline import QuestionResult
from src.schemas import OPTION_KEYS, TriageStatus


def audit_sample(results: list[QuestionResult], fraction: float) -> set[str]:
    """Picks approved questions for human audit. Hash order makes the sample repeatable."""
    approved = [
        r.slot.question_id for r in results if r.decision.status is TriageStatus.AUTO_APPROVE
    ]
    ranked = sorted(approved, key=lambda qid: hashlib.sha256(qid.encode()).hexdigest())
    return set(ranked[: math.ceil(len(approved) * fraction)])


def _write_json(path: Path, data: Any) -> None:
    path.write_text(json.dumps(data, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def _write_csv(path: Path, rows: list[dict[str, Any]], columns: list[str]) -> None:
    # utf-8-sig so Excel shows the rupee sign correctly
    with path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns)
        writer.writeheader()
        writer.writerows(rows)


def export_results(settings: Settings, results: list[QuestionResult]) -> None:
    out = settings.outputs_dir
    out.mkdir(parents=True, exist_ok=True)
    audited = audit_sample(results, settings.audit_fraction)
    questions = [r.question for r in results if r.question is not None]

    _write_json(out / "questions.json", [q.model_dump(mode="json") for q in questions])
    flat = [
        {
            "question_id": q.question_id,
            "section": q.section,
            "topic": q.topic,
            "target_difficulty": q.target_difficulty,
            "passage_or_set_context": q.passage_or_set_context or "",
            "stem": q.stem,
            **{f"option_{k}": q.options.get(k) for k in OPTION_KEYS},
            "correct_option": q.correct_option,
            "step_by_step_solution": "\n".join(q.step_by_step_solution),
            "distractor_analysis": "\n".join(
                f"{n.option} [{n.error_type.value}]: {n.explanation}"
                for n in q.option_by_option_distractor_analysis
            ),
            "solving_time_seconds": q.solving_time_seconds,
            "retrieved_reference_ids": ", ".join(q.retrieved_reference_ids),
            "triage_status": q.triage_status.value,
        }
        for q in questions
    ]
    if flat:
        _write_csv(out / "questions.csv", flat, list(flat[0]))

    with (out / "attempts.jsonl").open("w", encoding="utf-8") as handle:
        for result in results:
            for attempt in result.attempts:
                handle.write(attempt.model_dump_json() + "\n")

    _write_json(
        out / "triage.json",
        [
            {
                "question_id": r.slot.question_id,
                "status": r.decision.status.value,
                "reason": r.decision.reason,
                "attempts": len(r.attempts),
                "explanation": r.explanation.model_dump() if r.explanation else None,
                "selected_for_audit": r.slot.question_id in audited,
            }
            for r in results
        ],
    )
    queue = [
        {
            "question_id": r.slot.question_id,
            "queue": r.decision.status.value if r.slot.question_id not in audited else "AUDIT",
            "reason": r.decision.reason,
            "correct_key": "",
            "ambiguous_yes_no": "",
            "true_difficulty": "",
            "decision_approve_edit_reject": "",
            "reviewer_notes": "",
        }
        for r in results
        if r.decision.status is TriageStatus.SME_REVIEW_REQUIRED or r.slot.question_id in audited
    ]
    _write_csv(
        out / "sme_review_queue.csv",
        queue,
        [
            "question_id",
            "queue",
            "reason",
            "correct_key",
            "ambiguous_yes_no",
            "true_difficulty",
            "decision_approve_edit_reject",
            "reviewer_notes",
        ],
    )
