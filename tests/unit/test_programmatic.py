"""Stage 1 tests. The fake LLM returns scripted programs that run in the real sandbox."""

from __future__ import annotations

import dataclasses
import json

import pytest

from src.config import Settings
from src.llm.client import LLMError, LLMUnavailable
from src.schemas import BlindQuestion, Options, StageStatus
from src.validator.programmatic import SolverProgram, check_programmatic

SETTINGS = dataclasses.replace(Settings(), sandbox_timeout_seconds=15)

QUANT = BlindQuestion(
    section="QUANT",
    stem="What is 15% of 240?",
    options=Options(A="32", B="36", C="40", D="24"),
)


def program_printing(valid: list[str], count: int = 1) -> str:
    return f"import json\nprint(json.dumps({{'solution_count': {count}, 'valid_options': {valid!r}}}))\n"


class FakeLLM:
    def __init__(self, *programs: str | Exception):
        self.programs = list(programs)
        self.prompts: list[tuple[str, str]] = []

    def structured(self, *, model, system, user, schema, sample=0):
        assert schema is SolverProgram
        self.prompts.append((system, user))
        item = self.programs.pop(0)
        if isinstance(item, Exception):
            raise item
        return SolverProgram(plan="test", code=item)


def run(llm, key="B", question=QUANT):
    return check_programmatic(llm, SETTINGS, question, key)


def test_correct_key_passes_with_a_real_sympy_program():
    code = (
        "import json\nfrom sympy import Rational\n"
        "ans = Rational(15, 100) * 240\n"
        "opts = {'A': 32, 'B': 36, 'C': 40, 'D': 24}\n"
        "valid = [k for k, v in opts.items() if v == ans]\n"
        "print(json.dumps({'solution_count': 1, 'valid_options': valid}))\n"
    )
    result = run(FakeLLM(code))
    assert result.stage == 1
    assert result.status == StageStatus.PASS
    assert result.suggested_option == "B"
    assert result.codes == []


def test_wrong_key_is_caught_and_the_right_option_suggested():
    result = run(FakeLLM(program_printing(["B"])), key="A")
    assert result.status == StageStatus.FAIL
    assert [c.value for c in result.codes] == ["WRONG_KEY"]
    assert result.suggested_option == "B"


def test_two_valid_options_fail_even_if_the_key_is_one_of_them():
    result = run(FakeLLM(program_printing(["B", "C"])), key="B")
    assert result.status == StageStatus.FAIL
    assert [c.value for c in result.codes] == ["MULTIPLE_VALID_OPTIONS"]
    assert result.suggested_option is None


def test_no_valid_option():
    result = run(FakeLLM(program_printing([])))
    assert [c.value for c in result.codes] == ["NO_VALID_OPTION"]


def test_zero_consistent_arrangements_is_no_valid_option_not_vacuous_truth():
    result = run(FakeLLM(program_printing(["A", "B", "C", "D"], count=0)))
    assert [c.value for c in result.codes] == ["NO_VALID_OPTION"]


def test_dilr_real_constraint_program():
    question = BlindQuestion(
        section="DILR",
        stem="Two numbers a and b, each from 1 to 4, sum to 7 and a > b. Which could be a?",
        passage_or_set_context="a and b are integers.",
        options=Options(A="1", B="2", C="3", D="4"),
    )
    code = (
        "import json\nfrom constraint import Problem\n"
        "p = Problem()\np.addVariables('ab', range(1, 5))\n"
        "p.addConstraint(lambda a, b: a + b == 7 and a > b, 'ab')\n"
        "sols = p.getSolutions()\n"
        "opts = {'A': 1, 'B': 2, 'C': 3, 'D': 4}\n"
        "valid = [k for k, v in opts.items() if any(s['a'] == v for s in sols)]\n"
        "print(json.dumps({'solution_count': len(sols), 'valid_options': valid}))\n"
    )
    result = run(FakeLLM(code), key="D", question=question)
    assert result.status == StageStatus.PASS
    assert result.metrics["solution_count"] == 1


def test_infinite_loop_is_rewritten_once_then_passes():
    llm = FakeLLM("while True:\n    pass\n", program_printing(["B"]))
    result = run(llm)
    assert result.status == StageStatus.PASS
    assert result.metrics["rewrote"] == 1
    assert "timeout" in llm.prompts[1][1]
    assert "while True" in llm.prompts[1][1]


def test_forbidden_import_twice_is_error_not_fail():
    result = run(FakeLLM("import os\n", "import subprocess\n"))
    assert result.status == StageStatus.ERROR
    assert result.codes == []
    assert "subprocess" in result.evidence


def test_malformed_output_gets_one_rewrite_then_error():
    result = run(FakeLLM("print('B')\n", "print('still not json')\n"))
    assert result.status == StageStatus.ERROR


def test_varc_makes_no_llm_call():
    llm = FakeLLM()
    varc = BlindQuestion(
        section="VARC",
        stem="The author's main point is",
        passage_or_set_context="A passage.",
        options=Options(A="a", B="b", C="c", D="d"),
    )
    result = run(llm, question=varc)
    assert result.status == StageStatus.NOT_APPLICABLE
    assert llm.prompts == []


def test_the_key_never_changes_any_prompt():
    prompts = {}
    for key in "ABCD":
        llm = FakeLLM(program_printing(["B"]))
        run(llm, key=key)
        prompts[key] = llm.prompts
    assert len({json.dumps(p) for p in prompts.values()}) == 1
    _system, user = prompts["A"][0]
    assert "36" in user and "15% of 240" in user
    assert "key" not in user.lower()


def test_dilr_prompt_demands_every_arrangement():
    question = BlindQuestion(
        section="DILR", stem="Who sits left?", passage_or_set_context="Seating.",
        options=Options(A="P", B="Q", C="R", D="S"),
    )  # fmt: skip
    llm = FakeLLM(program_printing(["A"]))
    run(llm, key="A", question=question)
    assert "EVERY consistent arrangement" in llm.prompts[0][0]


def test_bad_model_output_becomes_error_result():
    result = run(FakeLLM(LLMError("still invalid after re-asks")))
    assert result.status == StageStatus.ERROR
    assert "still invalid" in result.evidence


def test_llm_unavailable_is_not_swallowed():
    with pytest.raises(LLMUnavailable):
        run(FakeLLM(LLMUnavailable("login expired")))
