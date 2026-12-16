import pytest

from src.config import Settings
from src.llm.client import LLMError
from src.schemas import (
    BlindQuestion,
    BlindSolve,
    FailureCode,
    OptionProbabilities,
    Options,
    SolveStep,
    StageStatus,
)
from src.validator.difficulty import (
    DifficultyRating,
    check_difficulty,
    classify,
    extract_features,
    fit_cutoffs,
)

RATING = DifficultyRating(reason="r", percent_correct=50, difficulty="Medium")


def solve(steps: list[tuple[str, list[int]]]) -> BlindSolve:
    return BlindSolve(
        chosen="A",
        option_probabilities=OptionProbabilities(A=1, B=0, C=0, D=0),
        other_defensible_options=[],
        steps=[SolveStep(text="t", concept=c, depends_on=d) for c, d in steps],
        evidence_quotes=[],
    )


def chain(length: int) -> BlindSolve:
    return solve([(f"idea {i}", [i - 1] if i else []) for i in range(length)])


def test_features_come_from_the_dependency_graph_and_normalised_concepts():
    graph = solve(
        [
            ("Ratios", []),
            ("ratio", []),
            ("The Relative Speed", [0]),
            ("relative-speed", [1, 2]),
            ("averages", []),
        ]
    )
    features = extract_features([graph], RATING)
    assert features == {"percent_correct": 50, "steps": 5, "depth": 3, "concepts": 3}


def test_one_outlying_solve_does_not_change_the_estimate():
    features = extract_features([chain(2), chain(2), chain(12)], RATING)
    assert features["steps"] == 2


class Rater:
    def __init__(self, percent):
        self.percent, self.prompts = percent, []

    def structured(self, *, model, system, user, schema, sample=0):
        self.prompts.append(system + user)
        if self.percent is None:
            raise LLMError("no reply")
        return schema(reason="r", percent_correct=self.percent, difficulty="Medium")


def check(percent, target, section="QUANT", solves=None):
    question = BlindQuestion(
        section=section, stem="What is 2 + 2?", options=Options(A="4", B="5", C="6", D="7")
    )
    llm = Rater(percent)
    solves = [chain(1)] * 3 if solves is None else solves
    return check_difficulty(llm, Settings(), question, target, solves), llm


@pytest.mark.parametrize("section", ["QUANT", "VARC", "DILR"])
def test_fewer_correct_never_lowers_the_level_and_every_level_is_reachable(section):
    order = ["Easy", "Medium", "Hard"]
    levels = [
        order.index(classify(section, {"percent_correct": p})) for p in range(100, -1, -1)
    ]
    assert levels == sorted(levels)
    assert set(levels) == {0, 1, 2}


def test_matching_level_passes():
    result, _ = check(98, "Easy")
    assert (result.status, result.codes, result.metrics["levels_off"]) == (StageStatus.PASS, [], 0)


def test_mismatch_reports_the_distance_and_both_levels():
    result, _ = check(98, "Hard")
    assert result.status is StageStatus.FAIL
    assert result.codes == [FailureCode.DIFFICULTY_MISMATCH]
    assert result.metrics["levels_off"] == 2
    assert "Hard" in result.evidence and "Easy" in result.evidence


def test_the_target_level_never_reaches_the_rater():
    prompts = {check(50, target)[1].prompts[0] for target in ("Easy", "Medium", "Hard")}
    assert len(prompts) == 1


def test_missing_solves_or_rating_is_an_error_not_a_failure():
    assert check(50, "Hard", solves=[])[0].status is StageStatus.ERROR
    assert check(None, "Hard")[0].status is StageStatus.ERROR


def features(total: float) -> dict[str, float]:
    return {"percent_correct": 100 - total}


def test_fitted_cutoffs_reproduce_separable_labels():
    samples = [
        ("QUANT", features(4), "Easy"),
        ("QUANT", features(5), "Easy"),
        ("QUANT", features(20), "Medium"),
        ("QUANT", features(24), "Medium"),
        ("QUANT", features(40), "Hard"),
    ]
    fitted = fit_cutoffs(samples)
    assert [classify(s, f, fitted) for s, f, _ in samples] == [label for *_, label in samples]


def test_fit_tolerates_a_mislabelled_sample():
    samples = [("DILR", features(t), "Easy") for t in (4, 5, 6)]
    samples += [("DILR", features(t), "Medium") for t in (10, 11, 12)]
    samples += [("DILR", features(t), "Hard") for t in (20, 21, 22)]
    samples.append(("DILR", features(5), "Hard"))
    fitted = fit_cutoffs(samples)
    hits = sum(classify(s, f, fitted) == label for s, f, label in samples)
    assert hits == 9


def test_fit_works_when_a_section_has_one_level_only():
    fitted = fit_cutoffs([("VARC", features(6), "Medium")])
    assert classify("VARC", features(6), fitted) == "Medium"
