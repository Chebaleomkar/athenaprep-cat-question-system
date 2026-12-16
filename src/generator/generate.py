"""Turn a slot and its retrieved references into a question draft."""

from __future__ import annotations

import hashlib
import logging
import re
from itertools import combinations

from src.config import Settings
from src.generator.numbers import same_quantity
from src.generator.prompts import SYSTEM, build_user_prompt
from src.llm.client import LLM, LLMError
from src.schemas import OPTION_KEYS, OptionKey, QuestionDraft, Retrieved, Slot, StageResult
from src.validator.blind_solver import normalise_text

log = logging.getLogger(__name__)

_POSITIONAL_OPTION = re.compile(
    r"\b(?:all|none|both|any|neither) of (?:the )?(?:above|these)\b"
    r"|\b(?:both|either|neither) \(?[A-D]\)? (?:and|or|nor) \(?[A-D]\)?(?!\w)",
    re.IGNORECASE,
)


# Text in quotation marks. Single quotes count only when they are not apostrophes.
_QUOTATION = re.compile(r"(?<!\w)'(.+?)'(?!\w)")
MIN_QUOTATION_WORDS = 3


class DraftError(LLMError):
    """The draft is still unusable after a repair request.

    Pass `draft` as `previous` on the next attempt. Repeating the call with the same
    arguments would replay the same cached responses.
    """

    def __init__(self, problems: list[str], draft: QuestionDraft) -> None:
        super().__init__("; ".join(problems))
        self.draft = draft


def key_position(slot: Slot) -> OptionKey:
    """Where the correct answer goes. Left to itself, the model put 7 of 8 VARC keys at A."""
    digest = hashlib.sha256(f"{slot.question_id}{slot.topic}".encode()).hexdigest()
    return OPTION_KEYS[int(digest, 16) % 4]


def misquotations(draft: QuestionDraft) -> list[str]:
    """Quotations in the solution or notes that appear nowhere in the question."""
    question = [draft.passage_or_set_context or "", draft.stem, *draft.options.model_dump().values()]
    source = normalise_text("\n".join(question))
    notes = [n.explanation for n in draft.option_by_option_distractor_analysis]
    missing = []
    for text in [*draft.step_by_step_solution, *notes]:
        for quotation in _QUOTATION.findall(normalise_text(text)):
            parts = [p.strip(" .,;:") for p in quotation.split("...")]
            if len(quotation.split()) >= MIN_QUOTATION_WORDS and any(p not in source for p in parts):
                missing.append(quotation)
    return missing


def find_problems(slot: Slot, draft: QuestionDraft) -> list[str]:
    """Faults the schema cannot express, each worded as an instruction to the generator."""
    problems = []
    section = slot.section
    position = key_position(slot)
    if draft.correct_option != position:
        problems.append(
            f"The correct answer must be option {position}. Swap it with the option now at "
            f"{position}, and update `correct_option` and every option letter in the solution and "
            "the distractor notes."
        )
    if section == "VARC":
        problems += [
            f"The solution puts '{q}' in quotation marks, but the question does not contain those "
            "words. Copy the exact words, or drop the quotation marks."
            for q in misquotations(draft)
        ]
    if section != "QUANT" and not (draft.passage_or_set_context or "").strip():
        what = "passage" if section == "VARC" else "data set"
        problems.append(
            f"`passage_or_set_context` was empty. Put the full {what} there, not in the stem."
        )
    for a, b in combinations(OPTION_KEYS, 2):
        if same_quantity(draft.options.get(a), draft.options.get(b)):
            problems.append(
                f"Options {a} ({draft.options.get(a)}) and {b} ({draft.options.get(b)}) are the "
                "same value. Rebuild the wrong one from a different student mistake."
            )
    for k in OPTION_KEYS:
        if _POSITIONAL_OPTION.search(draft.options.get(k)):
            problems.append(
                f"Option {k} ({draft.options.get(k)}) refers to other options. Replace it with "
                "an option that stands on its own."
            )
    return problems


def generate_draft(
    llm: LLM,
    settings: Settings,
    slot: Slot,
    retrieved: Retrieved,
    previous: QuestionDraft | None,
    feedback: list[StageResult],
) -> QuestionDraft:
    """One draft. A draft that fails `find_problems` gets one repair request, then DraftError."""

    def ask(
        earlier: QuestionDraft | None, stages: list[StageResult], problems: list[str]
    ) -> QuestionDraft:
        return llm.structured(
            model=settings.generator_model,
            system=SYSTEM,
            user=build_user_prompt(
                slot, retrieved, key_position(slot), earlier, stages, problems
            ),
            schema=QuestionDraft,
        )

    known = find_problems(slot, previous) if previous else []
    draft = ask(previous, feedback, known)
    problems = find_problems(slot, draft)
    if problems:
        log.warning("%s: repairing draft: %s", slot.question_id, "; ".join(problems))
        # The stage feedback stays in, so the repair does not undo those fixes.
        draft = ask(draft, feedback, problems)
        problems = find_problems(slot, draft)
    if problems:
        raise DraftError(problems, draft)
    return draft
