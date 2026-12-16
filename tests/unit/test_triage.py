import pytest

from src.config import Settings
from src.schemas import ExplanationScore, FailureCode, QuestionDraft, StageResult, StageStatus
from src.triage import triage

P, F, NA, E = StageStatus.PASS, StageStatus.FAIL, StageStatus.NOT_APPLICABLE, StageStatus.ERROR

DRAFT = QuestionDraft.model_validate(
    {
        "stem": "What is 20% of 50?",
        "options": {"A": "10", "B": "20", "C": "5", "D": "15"},
        "correct_option": "A",
        "step_by_step_solution": ["0.2 x 50 = 10"],
        "option_by_option_distractor_analysis": [
            {"option": o, "error_type": "WRONG_BASE", "explanation": "x"} for o in "BCD"
        ],
        "solving_time_seconds": 30,
    }
)
GOOD = ExplanationScore(
    correctness=4, completeness=4, clarity=3, distractor_accuracy=3, teaching_value=3, comment=""
)
WEAK = GOOD.model_copy(update={"correctness": 1, "completeness": 1})


def stage(n, status=P, codes=(), suggested=None, **metrics):
    return StageResult(
        stage=n,
        status=status,
        codes=list(codes),
        evidence="evidence",
        suggested_option=suggested,
        metrics=metrics,
    )


def decide(s1=None, s2=None, s3=None, s4=None, draft=DRAFT, explanation=GOOD):
    stages = [
        s1 or stage(1, suggested="A"),
        s2 or stage(2, suggested="A", mean_key_probability=0.95),
        s3 or stage(3),
        s4 or stage(4, levels_off=0),
    ]
    return triage(Settings(), draft, stages, explanation).status.value


WRONG1 = stage(1, F, [FailureCode.WRONG_KEY], "B")
WRONG2 = stage(2, F, [FailureCode.WRONG_KEY], "B", mean_key_probability=0.05)
AMBIGUOUS = stage(2, F, [FailureCode.AMBIGUOUS], mean_key_probability=0.5)
MISMATCH = [FailureCode.DIFFICULTY_MISMATCH]


@pytest.mark.parametrize(
    ("expected", "kwargs"),
    [
        ("AUTO_APPROVE", {}),
        ("AUTO_APPROVE", {"s1": stage(1, NA)}),
        ("AUTO_REJECT", {"draft": None}),
        ("AUTO_REJECT", {"s1": WRONG1, "s2": WRONG2}),
        ("SME_REVIEW_REQUIRED", {"s1": WRONG1}),
        ("SME_REVIEW_REQUIRED", {"s1": stage(1, F, [FailureCode.NO_VALID_OPTION])}),
        ("SME_REVIEW_REQUIRED", {"s2": WRONG2}),
        ("AUTO_REJECT", {"s1": stage(1, F, [FailureCode.NO_VALID_OPTION]), "s2": AMBIGUOUS}),
        ("AUTO_REJECT", {"s3": stage(3, F, [FailureCode.DUPLICATE_TEXT])}),
        ("AUTO_REJECT", {"s4": stage(4, F, MISMATCH, levels_off=2)}),
        ("SME_REVIEW_REQUIRED", {"s4": stage(4, F, MISMATCH, levels_off=1)}),
        ("SME_REVIEW_REQUIRED", {"s1": stage(1, NA), "s2": AMBIGUOUS}),
        ("SME_REVIEW_REQUIRED", {"s1": stage(1, E)}),
        ("SME_REVIEW_REQUIRED", {"s2": stage(2, suggested="A", mean_key_probability=0.7)}),
        ("SME_REVIEW_REQUIRED", {"explanation": WEAK}),
        ("SME_REVIEW_REQUIRED", {"explanation": None}),
    ],
)
def test_triage_routes(expected, kwargs):
    assert decide(**kwargs) == expected
