"""Stage 4: difficulty, rated blind and supported by the structure of the blind solves.

A model that does not know the intended level estimates what percentage of serious aspirants
would answer correctly, and cut-offs fitted on the seed questions turn that into a level.
Step count, dependency depth and concept count are reported as evidence. They do not decide,
because on the seed questions they confused Medium and Hard.
"""

from __future__ import annotations

import re
from collections.abc import Iterable
from dataclasses import dataclass
from itertools import combinations, pairwise
from statistics import median

from pydantic import Field

from src.config import Settings
from src.llm.client import LLM, LLMError
from src.schemas import (
    DIFFICULTIES,
    BlindQuestion,
    BlindSolve,
    Difficulty,
    FailureCode,
    Section,
    SolveStep,
    StageResult,
    StageStatus,
    Strict,
)
from src.validator.programmatic import render_question

_RATER_SYSTEM = """\
You set CAT (Common Admission Test, India) papers and calibrate item difficulty. Judge one \
question for a serious CAT aspirant under exam time pressure, without being told the \
intended level.
Estimate the percentage of serious aspirants who would answer it correctly within a normal \
time budget (about 2 minutes for Quant, 2-3 for VARC, 3-5 for a standalone DILR item), then \
label it:
- Easy: a standard method is obvious at once, with few steps and no real trap. Roughly 65% \
or more get it right.
- Medium: the method is familiar, but it needs several linked steps, a careful reading or \
one real trap. Roughly 35-65%.
- Hard: the approach is not obvious, or it needs case analysis, several interacting \
constraints or fine distinctions between close options. Roughly under 35%.
Use the full range. Give a short reason first."""


class DifficultyRating(Strict):
    reason: str
    percent_correct: int = Field(ge=0, le=100)
    difficulty: Difficulty = Field(description="Not used for the decision: it reads too easy")


# The solver prompt quotes this text, because the counts below mean nothing
# unless every solver counts in the same units.
STEP_DEFINITION = """\
How to count steps, so that different solvers produce comparable counts:
- One step is one inference that produces a NEW fact needed for the answer. Examples: setting \
up one equation, solving it for one quantity, placing one person by combining clues, or \
drawing one inference from a line of the passage.
- Routine arithmetic and algebraic simplification belong to the step that needs them.
- These are NOT steps: restating the data, saying what you plan to do, checking your work, \
repeating the conclusion, or matching your result to an option.
- In VARC, rejecting an option counts as a step only if that option is seriously tempting and \
you give a specific reason. Do not count the obviously wrong ones.
- Report only the shortest complete line of reasoning. Leave out false starts.

How to name the concept of a step:
- Give one short textbook name of 1 to 4 words, such as "successive percentage change", \
"relative speed", "circular arrangement", "author's tone" or "scope of claim".
- If two steps use the same concept, repeat the identical name. Do not invent variants.

How to fill depends_on:
- List the 0-based index of EVERY earlier step whose result this step uses directly.
- Leave it empty when the step uses only the question's own data."""


@dataclass(frozen=True)
class Cutoffs:
    """A score at or above `medium` is Medium, and at or above `hard` is Hard."""

    medium: float
    hard: float


# Fitted by `python -m eval.difficulty_calibration` on the seed questions. The score is the
# expected percentage of wrong answers, so a higher score means a harder question.
CUTOFFS: dict[Section, Cutoffs] = {
    "QUANT": Cutoffs(medium=17.5, hard=43.0),
    "VARC": Cutoffs(medium=15.0, hard=23.0),
    "DILR": Cutoffs(medium=16.0, hard=33.0),
}

Features = dict[str, float]
Sample = tuple[Section, Features, Difficulty]

_FILLER = {"a", "an", "the", "of", "and", "in", "for", "to", "s"}


def _normalise_concept(name: str) -> str:
    words = re.sub(r"[^a-z0-9]+", " ", name.casefold()).split()
    return " ".join(
        w[:-1] if len(w) > 3 and w.endswith("s") and not w.endswith("ss") else w
        for w in words
        if w not in _FILLER
    )


def _longest_chain(steps: list[SolveStep]) -> int:
    depths: list[int] = []
    for step in steps:
        depths.append(1 + max((depths[d] for d in step.depends_on), default=0))
    return max(depths)


def extract_features(solves: list[BlindSolve], rating: DifficultyRating) -> Features:
    """The expected percentage correct, plus median step, depth and concept counts."""
    return {
        "percent_correct": float(rating.percent_correct),
        "steps": float(median(len(s.steps) for s in solves)),
        "depth": float(median(_longest_chain(s.steps) for s in solves)),
        "concepts": float(
            median(len({_normalise_concept(step.concept) for step in s.steps}) for s in solves)
        ),
    }


def _score(features: Features) -> float:
    return 100 - features["percent_correct"]


def _label(score: float, cutoffs: Cutoffs) -> Difficulty:
    if score >= cutoffs.hard:
        return "Hard"
    return "Medium" if score >= cutoffs.medium else "Easy"


def classify(
    section: Section, features: Features, cutoffs: dict[Section, Cutoffs] = CUTOFFS
) -> Difficulty:
    return _label(_score(features), cutoffs[section])


def _levels_off(a: Difficulty, b: Difficulty) -> int:
    return abs(DIFFICULTIES.index(a) - DIFFICULTIES.index(b))


def _fit_section(points: list[tuple[float, Difficulty]]) -> Cutoffs:
    scores = sorted({score for score, _ in points})
    between = [(lo + hi) / 2 for lo, hi in pairwise(scores)]
    candidates = [scores[0] - 0.5, *between, scores[-1] + 0.5]

    def quality(pair: tuple[float, float]) -> tuple[int, int, float]:
        misses = [_levels_off(_label(s, Cutoffs(*pair)), label) for s, label in points]
        margin = min(abs(s - cut) for s in scores for cut in pair)
        return misses.count(0), -sum(misses), margin

    return Cutoffs(*max(combinations(candidates, 2), key=quality))


def fit_cutoffs(samples: Iterable[Sample]) -> dict[Section, Cutoffs]:
    """The cut-offs that agree best with the labels. Sections without samples keep CUTOFFS.

    Ties go to the fewest levels off in total, then to the widest margin between a
    cut-off and the nearest sample, then to the lowest cut-offs.
    """
    by_section: dict[Section, list[tuple[float, Difficulty]]] = {}
    for section, features, label in samples:
        by_section.setdefault(section, []).append((_score(features), label))
    return CUTOFFS | {section: _fit_section(points) for section, points in by_section.items()}


def rate(llm: LLM, settings: Settings, question: BlindQuestion) -> DifficultyRating:
    """Blind to the intended level: the prompt holds only the question and its options."""
    return llm.structured(
        model=settings.judge_model,
        system=_RATER_SYSTEM,
        user=render_question(question),
        schema=DifficultyRating,
    )


def check_difficulty(
    llm: LLM,
    settings: Settings,
    question: BlindQuestion,
    target: Difficulty,
    solves: list[BlindSolve],
) -> StageResult:
    if not solves:
        return StageResult(
            stage=4,
            status=StageStatus.ERROR,
            evidence="No blind solve succeeded, so difficulty could not be measured.",
        )
    try:
        rating = rate(llm, settings, question)
    except LLMError as error:
        return StageResult(stage=4, status=StageStatus.ERROR, evidence=f"Rating failed: {error}")
    section = question.section
    features = extract_features(solves, rating)
    level = classify(section, features)
    levels_off = _levels_off(level, target)
    cutoffs = CUTOFFS[section]
    evidence = (
        f"Target {target}, measured {level}: about {rating.percent_correct}% of serious "
        f"aspirants should get it right. In {section}, Medium starts at {100 - cutoffs.medium:g}% "
        f"or lower and Hard at {100 - cutoffs.hard:g}% or lower. Reason: {rating.reason} "
        f"Solvers used a median of {features['steps']:g} steps, a longest dependency chain of "
        f"{features['depth']:g} and {features['concepts']:g} distinct concepts."
    )
    return StageResult(
        stage=4,
        status=StageStatus.FAIL if levels_off else StageStatus.PASS,
        codes=[FailureCode.DIFFICULTY_MISMATCH] if levels_off else [],
        evidence=evidence,
        metrics={**features, "levels_off": float(levels_off)},
    )
