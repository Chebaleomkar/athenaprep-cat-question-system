"""Generate, validate, retry with feedback, then triage."""

from __future__ import annotations

import logging
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass

from eval.explanation_rubric import score_explanation
from src.config import Settings
from src.generator.generate import DraftError, generate_draft
from src.llm.client import LLM, LLMError
from src.schemas import (
    Attempt,
    Difficulty,
    ExplanationScore,
    Question,
    QuestionDraft,
    Retrieved,
    Section,
    Slot,
    StageResult,
    StageStatus,
)
from src.triage import TriageDecision, triage
from src.validator.blind_solver import check_blind
from src.validator.dedup import DedupIndex
from src.validator.difficulty import check_difficulty
from src.validator.programmatic import check_programmatic

log = logging.getLogger(__name__)


@dataclass(frozen=True)
class QuestionResult:
    slot: Slot
    retrieved: Retrieved
    attempts: list[Attempt]
    explanation: ExplanationScore | None
    decision: TriageDecision

    @property
    def question(self) -> Question | None:
        draft = self.attempts[-1].draft
        if draft is None:
            return None
        return Question(
            **draft.model_dump(),
            question_id=self.slot.question_id,
            section=self.slot.section,
            topic=self.slot.topic,
            target_difficulty=self.slot.target_difficulty,
            retrieved_reference_ids=[
                self.retrieved.blueprint.blueprint_id,
                *(r.reference_id for r in self.retrieved.references),
            ],
            triage_status=self.decision.status,
        )


def validate(
    llm: LLM,
    settings: Settings,
    dedup: DedupIndex,
    section: Section,
    target: Difficulty,
    draft: QuestionDraft,
    exclude_ids: frozenset[str] = frozenset(),
) -> list[StageResult]:
    """Runs all four stages even after a failure, so a retry gets complete feedback."""
    question = draft.blind(section)
    with ThreadPoolExecutor(max_workers=1) as pool:
        pending = pool.submit(
            check_programmatic, llm, settings, question, draft.correct_option
        )
        blind, solves = check_blind(llm, settings, question, draft.correct_option)
        program = pending.result()
    duplicate = dedup.check(llm, question, exclude_ids)
    difficulty = check_difficulty(llm, settings, question, target, solves)
    return [program, blind, duplicate, difficulty]


def run_slot(
    llm: LLM, settings: Settings, retrieved: Retrieved, dedup: DedupIndex, slot: Slot
) -> QuestionResult:
    attempts: list[Attempt] = []
    previous: QuestionDraft | None = None
    failures: list[StageResult] = []

    for number in range(1, settings.max_attempts + 1):
        try:
            draft = generate_draft(llm, settings, slot, retrieved, previous, failures)
        except LLMError as error:
            log.warning("%s attempt %d: generation failed: %s", slot.question_id, number, error)
            attempts.append(
                Attempt(
                    question_id=slot.question_id,
                    attempt=number,
                    draft=None,
                    generation_error=str(error),
                )
            )
            if isinstance(error, DraftError):
                previous = error.draft
            continue
        stages = validate(llm, settings, dedup, slot.section, slot.target_difficulty, draft)
        attempts.append(
            Attempt(question_id=slot.question_id, attempt=number, draft=draft, stages=stages)
        )
        failures = [s for s in stages if s.status is StageStatus.FAIL]
        codes = [c.value for s in failures for c in s.codes]
        log.info("%s attempt %d: %s", slot.question_id, number, codes or "no failures")
        if not failures:
            break
        previous = draft

    final = attempts[-1]
    explanation = None
    if final.draft is not None:
        try:
            explanation = score_explanation(llm, settings, slot.section, final.draft)
        except LLMError as error:
            log.warning("%s: explanation not scored: %s", slot.question_id, error)
    decision = triage(settings, final.draft, final.stages, explanation)
    if final.draft is not None and not failures:
        dedup.add(slot.question_id, final.draft.blind(slot.section))
    log.info("%s: %s (%s)", slot.question_id, decision.status, decision.reason)
    return QuestionResult(slot, retrieved, attempts, explanation, decision)
