"""Explanation quality: an LLM judge on an anchored rubric, plus a check in plain code."""

from __future__ import annotations

import re

from src.config import Settings
from src.generator.numbers import numbers_in
from src.llm.client import LLM
from src.schemas import OPTION_KEYS, ExplanationScore, QuestionDraft, Section

RUBRIC: dict[str, dict[int, str]] = {
    "correctness": {
        4: "Every step, calculation and claim is right, and the reasoning proves the key.",
        3: "The key is proved. One minor slip, such as a loose statement, affects nothing.",
        2: "A step is wrong or unjustified, so the key is reached but not proved.",
        1: "The reasoning is wrong, contradicts the key, or supports another option.",
    },
    "completeness": {
        4: "A student can go from the question to the key without filling any gap.",
        3: "One routine step is skipped, and a typical student can supply it.",
        2: "A necessary inference, case or passage reference is missing.",
        1: "It mostly asserts the answer, with little working or evidence.",
    },
    "clarity": {
        4: "The steps are in logical order, one idea each, with every symbol defined.",
        3: "Easy to follow overall, with one step that needs a second reading.",
        2: "Several steps are crowded, out of order or use undefined terms.",
        1: "A typical student could not follow it.",
    },
    "distractor_accuracy": {
        4: "All three notes name a realistic mistake that leads to exactly that option.",
        3: "All three mistakes are realistic, but one does not quite produce its option.",
        2: "One note is wrong, generic or describes a mistake no student would make.",
        1: "Two or more notes are wrong, generic or do not match their options.",
    },
    "teaching_value": {
        4: "It explains why the method works and gives an idea the student can reuse.",
        3: "The method is clear and reusable, but the reason for choosing it is only implied.",
        2: "It solves this question only, and the student learns little for the next one.",
        1: "It gives no insight, or it teaches a misleading method.",
    },
}

_ANCHORS = "\n\n".join(
    f"{criterion}\n" + "\n".join(f"  {level}: {text}" for level, text in levels.items())
    for criterion, levels in RUBRIC.items()
)

_SYSTEM = f"""\
You are a strict academic reviewer of solutions for CAT (Common Admission Test) practice \
questions. You judge the explanation, not the question.

First solve the question yourself and check each line of the solution against your own work. \
The stated key may be wrong. If it is, correctness is 1.

Score each criterion from 1 to 4 on its own, using these descriptions. If a solution falls \
between two levels, give the lower one. Length earns nothing.

{_ANCHORS}

In `comment`, write at most three sentences. Name the weakest point and the exact step or \
option it concerns."""


def score_explanation(
    llm: LLM, settings: Settings, section: Section, draft: QuestionDraft
) -> ExplanationScore:
    steps = "\n".join(f"{i}. {s}" for i, s in enumerate(draft.step_by_step_solution, 1))
    notes = "\n".join(
        f"{n.option} ({n.error_type.value}): {n.explanation}"
        for n in draft.option_by_option_distractor_analysis
    )
    options = "\n".join(f"{k}) {draft.options.get(k)}" for k in OPTION_KEYS)
    context = f"Passage or data:\n{draft.passage_or_set_context}\n\n"
    user = (
        f"Section: {section}\n\n"
        f"{context if draft.passage_or_set_context else ''}"
        f"Question:\n{draft.stem}\n\nOptions:\n{options}\n\n"
        f"Stated key: {draft.correct_option}\n\n"
        f"Solution to review:\n{steps}\n\nNotes on the wrong options:\n{notes}"
    )
    return llm.structured(
        model=settings.judge_model, system=_SYSTEM, user=user, schema=ExplanationScore
    )


_LETTER_ENDS = r"\)?(?=\s*(?:[).,;:=–—-]|$|because\b|since\b|as\b|with\b|\())"
# A letter given as the conclusion: "the answer is option B", "B is correct", "hence, B".
_CONCLUDED = re.compile(
    r"(?i:\b(?:answer|correct (?:option|choice))\s*(?:is|:|=)?\s*(?:option\s*)?)"
    rf"\(?([A-D]){_LETTER_ENDS}"
    r"|\(?\b([A-D])\)?\s+(?i:is (?:the )?(?:correct|right|best)\b)"
    rf"|(?i:\b(?:hence|thus|therefore|so),?\s+(?:option\s*)?)\(?([A-D]){_LETTER_ENDS}"
)


def _plain(text: str) -> str:
    text = re.sub(r"₹|\brs\.?|\binr\b|(?<=\d),(?=\d)", "", text.casefold())
    return " ".join(re.sub(r"[^\w.%/:√π+-]+", " ", text).split()).strip(".")


def solution_reaches_key(draft: QuestionDraft) -> bool:
    """Does the last solution step end at the keyed option?

    Only the last step counts, because earlier steps may mention trap values. A key that is
    a number is compared as a number. Other keys match on their text or on a
    letter given as the conclusion. "Option B is tempting" is not a conclusion.
    """
    last = draft.step_by_step_solution[-1]
    key = draft.correct_option
    concluded = {letter for groups in _CONCLUDED.findall(last) for letter in groups if letter}
    if concluded and concluded != {key}:
        return False

    key_text = draft.options.get(key)
    key_numbers, found = numbers_in(key_text), numbers_in(last)
    mostly_number = len(re.findall(r"[a-z]{3,}", key_text.casefold())) <= 2
    shared = any(numbers_in(draft.options.get(k)) == key_numbers for k in OPTION_KEYS if k != key)
    if key_numbers and found and mostly_number and not shared:
        size = len(key_numbers)
        return any(found[i : i + size] == key_numbers for i in range(len(found) - size + 1))

    states_text = re.search(rf"(?<!\w){re.escape(_plain(key_text))}(?!\w)", _plain(last))
    return bool(states_text) or concluded == {key}
