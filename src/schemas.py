"""Shared data model. Every module exchanges these types and nothing else."""

from __future__ import annotations

from enum import StrEnum
from typing import Literal, Self

from pydantic import BaseModel, ConfigDict, Field, model_validator

Section = Literal["QUANT", "VARC", "DILR"]
Difficulty = Literal["Easy", "Medium", "Hard"]
OptionKey = Literal["A", "B", "C", "D"]
OPTION_KEYS: tuple[OptionKey, ...] = ("A", "B", "C", "D")
DIFFICULTIES: tuple[Difficulty, ...] = ("Easy", "Medium", "Hard")


class TriageStatus(StrEnum):
    AUTO_APPROVE = "AUTO_APPROVE"
    SME_REVIEW_REQUIRED = "SME_REVIEW_REQUIRED"
    AUTO_REJECT = "AUTO_REJECT"


class StageStatus(StrEnum):
    PASS = "PASS"
    FAIL = "FAIL"
    NOT_APPLICABLE = "NOT_APPLICABLE"
    ERROR = "ERROR"


class FailureCode(StrEnum):
    WRONG_KEY = "WRONG_KEY"
    NO_VALID_OPTION = "NO_VALID_OPTION"
    MULTIPLE_VALID_OPTIONS = "MULTIPLE_VALID_OPTIONS"
    AMBIGUOUS = "AMBIGUOUS"
    EVIDENCE_NOT_FOUND = "EVIDENCE_NOT_FOUND"
    DUPLICATE_TEXT = "DUPLICATE_TEXT"
    DUPLICATE_STRUCTURE = "DUPLICATE_STRUCTURE"
    DIFFICULTY_MISMATCH = "DIFFICULTY_MISMATCH"


class ErrorType(StrEnum):
    """The student mistake that a wrong option is built from."""

    UNIT_MISMATCH = "UNIT_MISMATCH"
    OFF_BY_ONE = "OFF_BY_ONE"
    WRONG_BASE = "WRONG_BASE"
    SIGN_ERROR = "SIGN_ERROR"
    PARTIAL_SOLUTION = "PARTIAL_SOLUTION"
    FORMULA_MISUSE = "FORMULA_MISUSE"
    MISSED_CASE = "MISSED_CASE"
    MISSED_CONSTRAINT = "MISSED_CONSTRAINT"
    MISREAD_QUESTION = "MISREAD_QUESTION"
    SCOPE_SHIFT = "SCOPE_SHIFT"
    EXTREME_LANGUAGE = "EXTREME_LANGUAGE"
    OUT_OF_PASSAGE = "OUT_OF_PASSAGE"
    HALF_TRUE = "HALF_TRUE"
    CAUSE_EFFECT_REVERSAL = "CAUSE_EFFECT_REVERSAL"


class Strict(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


class Options(Strict):
    A: str = Field(min_length=1)
    B: str = Field(min_length=1)
    C: str = Field(min_length=1)
    D: str = Field(min_length=1)

    @model_validator(mode="after")
    def _all_different(self) -> Self:
        texts = [self.get(k).strip().casefold() for k in OPTION_KEYS]
        if len(set(texts)) != 4:
            raise ValueError("options must all be different")
        return self

    def get(self, key: OptionKey) -> str:
        return getattr(self, key)


class DistractorNote(Strict):
    option: OptionKey
    error_type: ErrorType
    explanation: str = Field(min_length=1)


class ReferenceItem(Strict):
    """A seed-corpus question."""

    reference_id: str
    section: Section
    topic: str
    difficulty: Difficulty
    expected_steps: int = Field(ge=1)
    trap_type: ErrorType
    stem: str
    passage_or_set_context: str | None = None
    options: Options
    correct_option: OptionKey
    solution: str
    source: str


class Blueprint(Strict):
    """A syllabus entry: what a topic tests and how difficulty shows up in it."""

    blueprint_id: str
    section: Section
    topic: str
    description: str
    difficulty_guidance: dict[Difficulty, str]
    common_traps: list[ErrorType]


class BlindQuestion(Strict):
    """What solvers see. It has no field that could reveal the answer key."""

    section: Section
    stem: str
    passage_or_set_context: str | None = None
    options: Options


class QuestionDraft(Strict):
    """What the generator LLM returns."""

    stem: str = Field(min_length=10)
    passage_or_set_context: str | None = None
    options: Options
    correct_option: OptionKey
    step_by_step_solution: list[str] = Field(min_length=1)
    option_by_option_distractor_analysis: list[DistractorNote]
    solving_time_seconds: int = Field(ge=20, le=900)

    @model_validator(mode="after")
    def _one_note_per_wrong_option(self) -> Self:
        noted = sorted(n.option for n in self.option_by_option_distractor_analysis)
        wrong = [k for k in OPTION_KEYS if k != self.correct_option]
        if noted != wrong:
            raise ValueError(
                f"distractor analysis must cover exactly the wrong options {wrong}, got {noted}"
            )
        return self

    def blind(self, section: Section) -> BlindQuestion:
        return BlindQuestion(
            section=section,
            stem=self.stem,
            passage_or_set_context=self.passage_or_set_context,
            options=self.options,
        )


class Question(QuestionDraft):
    """The exported record."""

    question_id: str
    section: Section
    topic: str
    target_difficulty: Difficulty
    retrieved_reference_ids: list[str]
    triage_status: TriageStatus


class Slot(Strict):
    """One benchmark request."""

    question_id: str
    section: Section
    topic: str
    target_difficulty: Difficulty
    trap_type: ErrorType
    extra_instruction: str | None = None


class Retrieved(Strict):
    blueprint: Blueprint
    references: list[ReferenceItem]
    scores: list[float]


class SolveStep(Strict):
    text: str
    concept: str
    depends_on: list[int] = Field(description="0-based indexes of earlier steps this one uses")


class OptionProbabilities(Strict):
    A: float = Field(ge=0, le=1)
    B: float = Field(ge=0, le=1)
    C: float = Field(ge=0, le=1)
    D: float = Field(ge=0, le=1)

    @model_validator(mode="after")
    def _sums_to_one(self) -> Self:
        total = self.A + self.B + self.C + self.D
        if abs(total - 1) > 0.02:
            raise ValueError(f"option probabilities must sum to 1, got {total:.3f}")
        return self


class BlindSolve(Strict):
    chosen: OptionKey
    option_probabilities: OptionProbabilities
    other_defensible_options: list[OptionKey]
    steps: list[SolveStep] = Field(min_length=1)
    evidence_quotes: list[str] = Field(description="Verbatim passage quotes. Empty unless VARC.")

    @model_validator(mode="after")
    def _steps_point_backwards(self) -> Self:
        for i, step in enumerate(self.steps):
            if any(d < 0 or d >= i for d in step.depends_on):
                raise ValueError(f"step {i} must depend only on earlier steps")
        return self


class StageResult(Strict):
    stage: Literal[1, 2, 3, 4]
    status: StageStatus
    codes: list[FailureCode] = []
    evidence: str
    suggested_option: OptionKey | None = Field(
        default=None, description="Option stages 1 and 2 found correct, when there is exactly one"
    )
    metrics: dict[str, float] = {}


class ExplanationScore(Strict):
    correctness: int = Field(ge=1, le=4)
    completeness: int = Field(ge=1, le=4)
    clarity: int = Field(ge=1, le=4)
    distractor_accuracy: int = Field(ge=1, le=4)
    teaching_value: int = Field(ge=1, le=4)
    comment: str

    @property
    def mean(self) -> float:
        return (
            self.correctness
            + self.completeness
            + self.clarity
            + self.distractor_accuracy
            + self.teaching_value
        ) / 5


class Attempt(Strict):
    """One generation attempt. All attempts are kept, including failed ones."""

    question_id: str
    attempt: int = Field(ge=1)
    draft: QuestionDraft | None
    generation_error: str | None = None
    stages: list[StageResult] = []
