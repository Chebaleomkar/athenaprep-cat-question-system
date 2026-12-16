"""Routes a finished question to approve, human review, or reject. Pure rules, no I/O."""

from __future__ import annotations

from dataclasses import dataclass

from src.config import Settings
from src.schemas import (
    ExplanationScore,
    FailureCode,
    QuestionDraft,
    StageResult,
    StageStatus,
    TriageStatus,
)

_NOT_ANSWERABLE = {FailureCode.NO_VALID_OPTION, FailureCode.MULTIPLE_VALID_OPTIONS}
_DUPLICATE = {FailureCode.DUPLICATE_TEXT, FailureCode.DUPLICATE_STRUCTURE}


@dataclass(frozen=True)
class TriageDecision:
    status: TriageStatus
    reason: str


def triage(
    settings: Settings,
    draft: QuestionDraft | None,
    stages: list[StageResult],
    explanation: ExplanationScore | None,
) -> TriageDecision:
    """Applies the rules in order. The first match wins."""
    reject, review = TriageStatus.AUTO_REJECT, TriageStatus.SME_REVIEW_REQUIRED
    if draft is None:
        return TriageDecision(reject, "No schema-valid draft was produced")

    by_stage = {s.stage: s for s in stages}
    program, blind, duplicate, difficulty = (by_stage[n] for n in (1, 2, 3, 4))

    agreed = program.suggested_option
    if agreed and agreed == blind.suggested_option and agreed != draft.correct_option:
        return TriageDecision(
            reject, f"Wrong key: program and blind solvers both found {agreed}"
        )
    if {program.status, blind.status} == {StageStatus.PASS, StageStatus.FAIL}:
        return TriageDecision(review, "Program and blind solvers disagree")
    if _NOT_ANSWERABLE & set(program.codes):
        return TriageDecision(reject, f"Not exactly one correct option: {program.evidence}")
    if _DUPLICATE & set(duplicate.codes):
        return TriageDecision(reject, f"Duplicate: {duplicate.evidence}")
    if difficulty.metrics.get("levels_off", 0) >= 2:
        return TriageDecision(reject, f"Difficulty is two levels off: {difficulty.evidence}")

    unresolved = [s for s in stages if s.status in (StageStatus.FAIL, StageStatus.ERROR)]
    if unresolved:
        detail = "; ".join(f"stage {s.stage} {s.status}: {s.evidence}" for s in unresolved)
        return TriageDecision(review, detail)

    key_probability = blind.metrics["mean_key_probability"]
    if key_probability < settings.min_key_probability:
        return TriageDecision(review, f"Low solver confidence in the key: {key_probability:.2f}")
    if explanation is None:
        return TriageDecision(review, "Explanation was not scored")
    if explanation.mean < settings.min_explanation_score:
        return TriageDecision(review, f"Weak explanation: {explanation.mean:.1f} of 4")
    return TriageDecision(TriageStatus.AUTO_APPROVE, "All checks passed")
