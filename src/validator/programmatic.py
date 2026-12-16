"""Stage 1: an LLM writes a program that solves the question blind, then plain code compares.

The answer key is used only in `_judge`, after the sandbox has run. It never reaches a prompt.
"""

from __future__ import annotations

import json
import logging

from pydantic import Field

from src.config import Settings
from src.llm.client import LLM, LLMError
from src.schemas import (
    OPTION_KEYS,
    BlindQuestion,
    FailureCode,
    OptionKey,
    StageResult,
    StageStatus,
    Strict,
)
from src.validator.sandbox import SandboxResult, run_program

log = logging.getLogger(__name__)


class SolverProgram(Strict):
    plan: str = Field(description="Two or three sentences: how the program tests each option")
    code: str = Field(min_length=1, description="The complete Python program")


class ProgramOutput(Strict):
    solution_count: int = Field(ge=0)
    valid_options: list[OptionKey]


SYSTEM_PROMPT = """You are a careful quantitative analyst who checks exam questions by running code.
You will see one multiple-choice question and nothing else. Nobody tells you which option is right.
Write a self-contained Python 3 program that decides, for each option separately, whether it is a
correct answer to the question as written.

Rules for the program:
- Allowed imports only: sympy, constraint (the python-constraint library), math, itertools,
  fractions, collections, functools, json, statistics, decimal, operator, re, typing, bisect.
  No file, network, process or input access. open, exec, eval, compile, getattr and dunder
  attributes are rejected.
- Solve from the stated facts. Prefer exact arithmetic (Fraction, sympy Rational). Use a float
  tolerance only when the question asks for an approximation.
- Parse each option's value by hand into a dict keyed "A".."D". Evaluate every option on its own
  against the solution you derived. Do not pick by elimination and do not assume exactly one
  option is valid. Report what the maths says, even if no option or several options match.
- Options such as "None of these", "All of the above" or "Cannot be determined" are statements
  about the other options or about the stated conditions. Evaluate the ordinary options first.
  "None of these" is valid only if no ordinary option is valid. "Cannot be determined" is valid
  only if the conditions allow more than one distinct value for the asked quantity. "Both A and B"
  style options are valid only if each named option is valid.
- solution_count is the number of distinct complete solutions the stated conditions allow (the
  distinct values of the unknown, or the distinct consistent arrangements). It is NOT the number
  of options. Use 1 for a direct calculation with a single result, and 0 if the conditions are
  contradictory.
- The program must finish in a few seconds. Bound any brute-force search.
- Its last print must be exactly one JSON line and nothing else may be printed:
  print(json.dumps({"solution_count": <int>, "valid_options": ["A"]}))
  valid_options lists every valid option letter, and is [] when none is valid.

Reply with JSON holding "plan" and "code"."""

DILR_GUIDANCE = """
This is a data interpretation / logical reasoning question. Encode the whole situation described
in the data set or conditions, then enumerate EVERY consistent arrangement (constraint library or
itertools). An option is valid only if it holds in every consistent arrangement. If the stem asks
what "could be true" or is "possible", the option is valid if it holds in at least one arrangement.
If the stem asks what "must be false", it is valid if it holds in none. solution_count is the
number of consistent arrangements. If the data set shows more than one question, answer only the
question shown here."""

QUANT_GUIDANCE = """
This is a quantitative aptitude question. Derive the answer symbolically or numerically from the
stated facts, then compare each option with it."""


def render_question(question: BlindQuestion) -> str:
    parts = [f"Section: {question.section}"]
    if question.passage_or_set_context:
        parts.append(f"Data set / context:\n{question.passage_or_set_context}")
    parts.append(f"Question:\n{question.stem}")
    parts.append("Options:\n" + "\n".join(f"{k}) {question.options.get(k)}" for k in OPTION_KEYS))
    return "\n\n".join(parts)


def _parse_output(result: SandboxResult) -> tuple[ProgramOutput | None, str | None]:
    """Return the program's verdict, or a description of why the run is unusable."""
    if not result.ok:
        return None, f"program {result.status}: {result.stderr[-1200:] or result.stdout[-400:]}"
    lines = [ln for ln in result.stdout.splitlines() if ln.strip()]
    if not lines:
        return None, "program printed nothing"
    try:
        return ProgramOutput.model_validate(json.loads(lines[-1])), None
    except ValueError as exc:
        return None, f"last output line is not the required JSON ({exc}): {lines[-1][:200]!r}"


def _judge(output: ProgramOutput, key: OptionKey, rewrote: bool) -> StageResult:
    valid = sorted(set(output.valid_options))
    metrics = {
        "solution_count": float(output.solution_count),
        "valid_option_count": float(len(valid)),
        "rewrote": float(rewrote),
    }
    summary = (
        f"Program found {output.solution_count} solution(s); valid options: {valid or 'none'}."
    )
    suggested = valid[0] if len(valid) == 1 and output.solution_count >= 1 else None

    def result(status: StageStatus, code: FailureCode | None, text: str) -> StageResult:
        return StageResult(
            stage=1, status=status, codes=[code] if code else [], evidence=f"{summary} {text}",
            suggested_option=suggested, metrics=metrics,
        )  # fmt: skip

    if output.solution_count == 0 or not valid:
        return result(StageStatus.FAIL, FailureCode.NO_VALID_OPTION, "No option is correct.")
    if len(valid) > 1:
        return result(
            StageStatus.FAIL, FailureCode.MULTIPLE_VALID_OPTIONS, "More than one option is correct."
        )
    if valid[0] != key:
        return result(StageStatus.FAIL, FailureCode.WRONG_KEY, f"The key is {key}.")
    return result(StageStatus.PASS, None, f"The key {key} is the only valid option.")


def check_programmatic(
    llm: LLM, settings: Settings, question: BlindQuestion, key: OptionKey
) -> StageResult:
    if question.section == "VARC":
        return StageResult(
            stage=1, status=StageStatus.NOT_APPLICABLE,
            evidence="VARC has no program-checkable answer. Stage 2 covers it.",
        )  # fmt: skip
    guidance = DILR_GUIDANCE if question.section == "DILR" else QUANT_GUIDANCE
    system = SYSTEM_PROMPT + guidance
    user = render_question(question)
    problem: str | None = None
    code = ""
    for rewrote in (False, True):
        prompt = user
        if rewrote:
            prompt += (
                f"\n\nYour previous program failed.\nProgram:\n{code}\n"
                f"Problem: {problem}\nWrite a corrected complete program."
            )
        try:
            program = llm.structured(
                model=settings.solver_model, system=system, user=prompt, schema=SolverProgram
            )
        except LLMError as exc:  # LLMUnavailable is not caught here on purpose
            return StageResult(
                stage=1, status=StageStatus.ERROR, evidence=f"Solver model failed: {exc}",
                metrics={"rewrote": float(rewrote)},
            )  # fmt: skip
        code = program.code
        result = run_program(code, settings.sandbox_timeout_seconds)
        output, problem = _parse_output(result)
        if output is not None:
            return _judge(output, key, rewrote)
        log.info("stage 1 program unusable (rewrote=%s): %s", rewrote, problem)
    return StageResult(
        stage=1, status=StageStatus.ERROR,
        evidence=f"Program unusable after one rewrite. {problem}",
        metrics={"rewrote": 1.0},
    )  # fmt: skip
