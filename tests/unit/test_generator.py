import pytest

from eval.explanation_rubric import score_explanation, solution_reaches_key
from src.config import Settings
from src.generator.generate import DraftError, generate_draft, key_position
from src.generator.numbers import numbers_in
from src.llm.client import LLMError, LLMUnavailable
from src.schemas import (
    Blueprint,
    DistractorNote,
    ErrorType,
    ExplanationScore,
    FailureCode,
    Options,
    QuestionDraft,
    ReferenceItem,
    Retrieved,
    Slot,
    StageResult,
    StageStatus,
)

SETTINGS = Settings()
RETRIEVED = Retrieved(
    blueprint=Blueprint(
        blueprint_id="bp",
        section="QUANT",
        topic="Percentages",
        description="Successive change",
        difficulty_guidance={"Easy": "one change", "Medium": "two changes", "Hard": "unknown base"},
        common_traps=[ErrorType.WRONG_BASE],
    ),
    references=[
        ReferenceItem(
            reference_id="r1",
            section="QUANT",
            topic="Percentages",
            difficulty="Medium",
            expected_steps=4,
            trap_type=ErrorType.WRONG_BASE,
            stem="A mango seller raises his price twice.",
            options=Options(A="1", B="2", C="3", D="4"),
            correct_option="A",
            solution="Work it out.",
            source="original",
        )
    ],
    scores=[0.9],
)


def slot(section="QUANT", extra=None) -> Slot:
    return Slot(
        question_id="q1",
        section=section,
        topic="Percentages",
        target_difficulty="Medium",
        trap_type=ErrorType.WRONG_BASE,
        extra_instruction=extra,
    )


KEY = key_position(slot())


def draft(
    options=("10", "20", "30", "40"), key=KEY, last="Hence 20.", context=None, stem="What is x?"
):
    return QuestionDraft(
        stem=stem,
        passage_or_set_context=context,
        options=Options(**dict(zip("ABCD", options))),
        correct_option=key,
        step_by_step_solution=["Set up the equation, which gives 10 at first.", last],
        option_by_option_distractor_analysis=[
            DistractorNote(option=k, error_type=ErrorType.WRONG_BASE, explanation="why")
            for k in "ABCD"
            if k != key
        ],
        solving_time_seconds=90,
    )


class FakeLLM:
    def __init__(self, *replies):
        self.replies = list(replies)
        self.calls = []

    def structured(self, **kwargs):
        self.calls.append(kwargs)
        reply = self.replies.pop(0)
        if isinstance(reply, Exception):
            raise reply
        return reply

    def prompt(self, i=0):
        return self.calls[i]["user"]


def generate(llm, slot_=None, previous=None, feedback=()):
    return generate_draft(llm, SETTINGS, slot_ or slot(), RETRIEVED, previous, list(feedback))


def test_the_request_carries_slot_blueprint_references_and_extra_instruction():
    llm = FakeLLM(draft())
    assert generate(llm, slot(extra="Use a cricket setting.")) == draft()
    for text in ("WRONG_BASE", "two changes", "A mango seller", "Use a cricket setting."):
        assert text in llm.prompt()
    assert "unknown base" not in llm.prompt()


@pytest.mark.parametrize("code", list(FailureCode))
def test_retry_feedback_reaches_the_prompt_with_a_fix_for_every_code(code):
    old = draft(stem="The rejected stem of the earlier draft.")
    failed = StageResult(stage=2, status=StageStatus.FAIL, codes=[code], evidence="seen-evidence")
    passed = StageResult(stage=1, status=StageStatus.PASS, evidence="irrelevant-pass")
    llm = FakeLLM(draft())
    generate(llm, previous=old, feedback=[passed, failed])
    prompt = llm.prompt()
    assert old.stem in prompt and code.value in prompt and "seen-evidence" in prompt
    assert len(prompt.split("Fix: ", 1)[1].splitlines()[0]) > 40
    assert "irrelevant-pass" not in prompt


@pytest.mark.parametrize("section", ["VARC", "DILR"])
def test_missing_context_is_repaired(section):
    bad, good = draft(context=" "), draft(context="The full text.")
    llm = FakeLLM(bad, good)
    assert generate(llm, slot(section)) == good
    assert "passage_or_set_context` was empty" in llm.prompt(1)


@pytest.mark.parametrize(
    "options",
    [
        ("₹1,20,000", "1.2 lakh", "5", "6"),
        ("0.5", "1/2", "5", "6"),
        ("12 days", "12", "5", "6"),
        ("5", "6", "7", "None of the above"),
        ("5", "6", "7", "Both A and B"),
    ],
)
def test_option_faults_are_repaired(options):
    llm = FakeLLM(draft(options), draft())
    assert generate(llm) == draft()


@pytest.mark.parametrize(
    "options",
    [
        ("12 km", "12 m", "-12 km", "1.2 km"),
        ("5", "5x", "2√3", "3√2"),
        ("2 : 3", "3 : 2", "1 : 3", "3 : 1"),
    ],
)
def test_distinct_options_are_accepted_without_a_repair(options):
    llm = FakeLLM(draft(options))
    generate(llm)
    assert len(llm.calls) == 1


def test_a_repair_keeps_the_stage_feedback():
    failed = StageResult(
        stage=2, status=StageStatus.FAIL, codes=[FailureCode.AMBIGUOUS], evidence="seen-evidence"
    )
    llm = FakeLLM(draft(("0.5", "1/2", "3", "4")), draft())
    generate(llm, previous=draft(), feedback=[failed])
    assert "seen-evidence" in llm.prompt(1)


def test_an_unrepaired_draft_is_an_llm_error_whose_draft_changes_the_next_request():
    bad = draft(context=None)
    llm = FakeLLM(bad, bad, draft(context="The full text."))
    with pytest.raises(LLMError) as caught:
        generate(llm, slot("DILR"))
    assert isinstance(caught.value, DraftError)
    generate(llm, slot("DILR"), previous=caught.value.draft)
    assert llm.prompt(2) != llm.prompt(0)
    assert "was empty" in llm.prompt(2)


def test_an_unavailable_model_is_not_hidden():
    with pytest.raises(LLMUnavailable):
        generate(FakeLLM(LLMUnavailable("no login")))
    with pytest.raises(LLMUnavailable):
        score_explanation(FakeLLM(LLMUnavailable("no login")), SETTINGS, "QUANT", draft())


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("₹1,20,000 and 1,200.50", ["120000", "1200.5"]),
        ("options (12,15)", ["12", "15"]),
        ("10 - 4 = 6, so x = -6", ["10", "4", "6", "-6"]),
        (r"\frac{3}{4} of 2.5 crore", ["3/4", "25000000"]),
        ("It is 12.", ["12"]),
    ],
)
def test_numbers_are_read_in_indian_formats(text, expected):
    from fractions import Fraction

    assert numbers_in(text) == [Fraction(e) for e in expected]


WORDS = ("the claim is too broad", "the claim is sound", "the tone is bitter", "the tone is mild")


@pytest.mark.parametrize(
    ("options", "last", "reaches"),
    [
        (("₹1,200", "₹1,20,000", "12", "1.2"), "So the cost is Rs. 120000.", True),
        (("₹1,200", "₹1,20,000", "12", "1.2"), "So the cost is ₹1.2 lakh.", True),
        (("₹1,200", "₹1,20,000", "12", "1.2"), "So the cost is ₹1,200.", False),
        (("120", "12", "1.2", "21"), "x = 120", False),
        (("120", "12", "1.2", "21"), "x = 1.2", False),
        (("120", "12", "1.2", "21"), "x = 60/5 = 12 days, not 120.", True),
        (("-5", "5", "1/5", "0"), "x = -5", False),
        (("-5", "5", "1/5", "0"), "x = 1/5", False),
        (("120", "12", "1.2", "21"), "Hence, the answer is option B.", True),
        (("120", "12", "1.2", "21"), "Hence, the answer is option B: 21.", False),
        (("120", "12", "1.2", "21"), "Hence, the answer is option C: 12.", False),
        (("1 : 2", "3 : 2", "2 : 3", "2 : 1"), "The ratio is 3:2.", True),
        (("1 : 2", "3 : 2", "2 : 3", "2 : 1"), "The ratio is 2:3.", False),
        (("₹50 profit", "₹50 loss", "₹5 profit", "₹5 loss"), "A loss of 50, so ₹50 loss.", True),
        (("₹50 profit", "₹50 loss", "₹5 profit", "₹5 loss"), "This gives ₹50 profit.", False),
        (WORDS, "Hence, the answer is option B: the claim is sound.", True),
        (WORDS, "Hence the correct option is (B).", True),
        (WORDS, "Option A is tempting, but the passage shows the claim is sound.", True),
        (WORDS, "Therefore, C is correct.", False),
        (WORDS, "The author dislikes it.", False),
        (WORDS, "Option B is reached by ignoring the last line.", False),
    ],
)
def test_solution_reaches_key(options, last, reaches):
    assert solution_reaches_key(draft(options, key="B", last=last)) is reaches


def test_the_judge_receives_the_key_solution_and_notes():
    score = ExplanationScore(
        correctness=4,
        completeness=3,
        clarity=4,
        distractor_accuracy=2,
        teaching_value=3,
        comment="c",
    )
    llm = FakeLLM(score)
    assert score_explanation(llm, SETTINGS, "VARC", draft(context="The text.")) == score
    for text in ("The text.", f"Stated key: {KEY}", "Hence 20.", "A (WRONG_BASE): why"):
        assert text in llm.prompt()


def test_a_key_at_the_wrong_position_is_repaired():
    other = next(k for k in "ABCD" if k != KEY)
    llm = FakeLLM(draft(key=other), draft())
    assert generate(llm) == draft()
    assert f"must be option {KEY}" in llm.prompt(1)


def test_keys_are_spread_over_all_positions():
    slots = [slot().model_copy(update={"question_id": f"Q{i:02d}"}) for i in range(40)]
    counts = [sum(key_position(s) == k for s in slots) for k in "ABCD"]
    assert min(counts) >= 5


@pytest.mark.parametrize(
    ("last", "calls"),
    [
        ("The text says 'a haat does not decline ... because it is old'.", 1),
        ("The farmers' lender isn't blamed, and the \u201crates\u201d matter.", 1),
        ("The text says \u201ca haat never declines\u201d.", 2),
    ],
)
def test_a_quotation_must_be_in_the_passage(last, calls):
    passage = "A haat does not decline merely because it is old."
    llm = FakeLLM(draft(context=passage, last=last), draft(context=passage))
    generate(llm, slot("VARC"))
    assert len(llm.calls) == calls
