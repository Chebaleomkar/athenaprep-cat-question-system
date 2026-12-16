import re
import threading

import pytest

from src.config import Settings
from src.llm.client import LLMError, LLMUnavailable
from src.schemas import (
    BlindQuestion,
    BlindSolve,
    FailureCode,
    OptionProbabilities,
    Options,
    SolveStep,
    StageStatus,
)
from src.validator.blind_solver import check_blind

SETTINGS = Settings(blind_solves=3, min_probability_gap=0.25)
TEXTS = {"A": "apple", "B": "banana", "C": "cherry", "D": "damson"}
QUANT = BlindQuestion(section="QUANT", stem="Which fruit is it?", options=Options(**TEXTS))
PASSAGE = (
    "The “archive” is not a neutral\nstore — it’s a set of choices. "
    "What it leaves out shapes what later readers can ask."
)
VARC = BlindQuestion(
    section="VARC",
    stem="What is implied?",
    passage_or_set_context=PASSAGE,
    options=Options(**TEXTS),
)


class ContentSolver:
    """Answers by option text, reading the letters from the prompt like a real solver."""

    def __init__(self, *answers, others=(), quotes=()):
        self.answers = [dict(zip(TEXTS.values(), a)) for a in answers]
        self.others = others
        self.quotes = quotes or [[]] * len(answers)
        self.prompts = {}

    def structured(self, *, model, system, user, schema, sample=0):
        self.prompts[sample] = system + user
        letter = {t: k for k, t in re.findall(r"^([A-D])\) (\w+)$", user, re.MULTILINE)}
        by_text = self.answers[sample]
        return BlindSolve(
            chosen=letter[max(by_text, key=by_text.get)],
            option_probabilities=OptionProbabilities(**{letter[t]: p for t, p in by_text.items()}),
            other_defensible_options=[
                letter[t] for t in (self.others[sample] if self.others else [])
            ],
            steps=[SolveStep(text="t", concept="c", depends_on=[])],
            evidence_quotes=self.quotes[sample],
        )


def run(llm, question=QUANT, key="B"):
    return check_blind(llm, SETTINGS, question, key)


SURE_B = (0.04, 0.9, 0.05, 0.01)
SURE_C = (0.04, 0.05, 0.9, 0.01)


def test_everything_is_mapped_back_to_the_original_letters():
    llm = ContentSolver(SURE_B, SURE_B, SURE_B, others=[["cherry"], [], []])
    result, solves = run(llm)
    for s in solves:
        assert s.chosen == "B"
        assert s.option_probabilities.model_dump() == dict(zip("ABCD", SURE_B))
    assert [s.other_defensible_options for s in solves] == [["C"], [], []]
    assert result.status is StageStatus.PASS
    assert result.suggested_option == "B"
    assert result.metrics == pytest.approx(
        {"mean_key_probability": 0.9, "probability_gap": 0.85, "key_votes": 3}
    )


def test_each_solver_sees_a_different_order_and_reruns_see_the_same_ones():
    first, second = (ContentSolver(SURE_B, SURE_B, SURE_B) for _ in range(2))
    run(first)
    run(second)
    assert len(set(first.prompts.values())) == 3
    assert first.prompts == second.prompts


def test_the_key_cannot_influence_any_prompt():
    runs = {}
    for key in "ABCD":
        llm = ContentSolver(SURE_B, SURE_B, SURE_B)
        run(llm, key=key)
        runs[key] = llm.prompts
    assert runs["A"] == runs["B"] == runs["C"] == runs["D"]


def test_unanimous_vote_for_another_option_is_a_wrong_key():
    result, _ = run(ContentSolver(SURE_C, SURE_C, SURE_C))
    assert (result.status, result.codes) == (StageStatus.FAIL, [FailureCode.WRONG_KEY])
    assert result.suggested_option == "C"


def test_split_votes_are_ambiguous():
    result, _ = run(ContentSolver(SURE_B, SURE_B, SURE_C))
    assert (result.status, result.codes) == (StageStatus.FAIL, [FailureCode.AMBIGUOUS])
    assert result.suggested_option is None
    assert result.metrics["key_votes"] == 2


@pytest.mark.parametrize(
    ("top", "runner_up", "status"),
    [(0.55, 0.45, StageStatus.FAIL), (0.5, 0.25, StageStatus.PASS), (0.6, 0.3, StageStatus.PASS)],
)
def test_probability_gap_limit(top, runner_up, status):
    answer = (round(1 - top - runner_up, 6), top, runner_up, 0)
    result, _ = run(ContentSolver(answer, answer, answer))
    assert result.status is status
    assert result.codes == ([FailureCode.AMBIGUOUS] if status is StageStatus.FAIL else [])


@pytest.mark.parametrize(("doubters", "status"), [(1, StageStatus.PASS), (2, StageStatus.FAIL)])
def test_second_defensible_option_needs_two_solvers(doubters, status):
    others = [["damson"]] * doubters + [[]] * (3 - doubters)
    result, _ = run(ContentSolver(SURE_B, SURE_B, SURE_B, others=others))
    assert result.status is status


def test_naming_the_chosen_option_as_defensible_is_not_doubt():
    result, _ = run(ContentSolver(SURE_B, SURE_B, SURE_B, others=[["banana"]] * 3))
    assert result.status is StageStatus.PASS


GOOD = ['The "archive" is not a neutral store - it\'s a set of choices']
FAKE = ["The archive is a faithful mirror of the past"]
TINY = ["it leaves out"]


def test_quotes_match_despite_typography():
    result, _ = run(ContentSolver(SURE_B, SURE_B, SURE_B, quotes=[GOOD] * 3), VARC)
    assert result.status is StageStatus.PASS
    assert result.metrics["quotes_verified"] == 3


@pytest.mark.parametrize("bad", [FAKE, TINY, []])
def test_most_solvers_without_a_real_quote_fails(bad):
    result, _ = run(ContentSolver(SURE_B, SURE_B, SURE_B, quotes=[GOOD, bad, bad]), VARC)
    assert result.codes == [FailureCode.EVIDENCE_NOT_FOUND]
    assert result.metrics["quotes_verified"] == 1


def test_one_fabricated_quote_is_tolerated():
    result, _ = run(ContentSolver(SURE_B, SURE_B, SURE_B, quotes=[GOOD, GOOD, FAKE]), VARC)
    assert result.status is StageStatus.PASS


class Failing(ContentSolver):
    def __init__(self, error):
        super().__init__(SURE_B, SURE_B, SURE_B)
        self.error = error

    def structured(self, *, sample=0, **kwargs):
        if sample == 1:
            raise self.error
        return super().structured(sample=sample, **kwargs)


def test_a_failed_solve_is_an_error_and_keeps_the_others():
    result, solves = run(Failing(LLMError("timeout")))
    assert (result.status, result.codes) == (StageStatus.ERROR, [])
    assert [s.chosen for s in solves] == ["B", "B"]


def test_an_unavailable_model_stops_the_run():
    with pytest.raises(LLMUnavailable):
        run(Failing(LLMUnavailable("replay miss")))


def test_solves_run_in_parallel():
    barrier = threading.Barrier(3, timeout=5)

    class Waiting(ContentSolver):
        def structured(self, **kwargs):
            barrier.wait()
            return super().structured(**kwargs)

    result, _ = run(Waiting(SURE_B, SURE_B, SURE_B))
    assert result.status is StageStatus.PASS
