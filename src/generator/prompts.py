"""Prompt text for the question generator."""

from __future__ import annotations

from src.schemas import (
    FailureCode,
    OptionKey,
    QuestionDraft,
    ReferenceItem,
    Retrieved,
    Section,
    Slot,
    StageResult,
)

SYSTEM = """\
You are a senior question setter for the CAT (Common Admission Test), the entrance exam for the \
Indian Institutes of Management. You write original, rigorous multiple-choice questions.

Work in this order, and settle each part before you start the next:
1. Fix the idea: the concept tested, the reasoning path and the trap.
2. Write the passage, data or stem. State every fact a solver needs.
3. Solve your own question completely. Check the arithmetic, or check each claim against the \
passage. If the answer is awkward or not unique, change the question and solve it again.
4. Only now write the options: the answer from step 3, plus three wrong options.
5. Test all four options against the question. Exactly one must be correct under every \
reasonable reading. If a second one can be defended, rewrite it.

Wrong options:
- Build each one from a specific mistake that a real CAT student makes, and follow that mistake \
through to the value or claim it produces. Never use random or filler values.
- Use three different mistakes. One of them must be the trap the slot asks for.
- In `option_by_option_distractor_analysis`, write one entry for each wrong option and none for \
the correct one. Show how the student arrives at exactly that option.

Options in general:
- Keep all four similar in length, form and precision, so that the correct one does not stand out. \
It must not be the longest option, or the only cautious one among absolute claims.
- Put the correct answer at the position the slot names.
- No two options may mean the same thing. "0.5" and "1/2" are the same option.
- Each option must make sense in any position. Do not write "all of the above", \
"none of the above" or "both A and B".

Solution:
- `step_by_step_solution` has one reasoning step per entry, and shows the working.
- The last entry must state the result in this form: "Hence, the answer is option B: <the text \
of option B>."

Style: Indian English spelling and Indian contexts where they are natural. Use ₹ for money and \
never "Rs". Give fictional people varied Indian names. Do not mention CAT, the slot, the trap \
or these instructions in the question."""

SECTION_RULES: dict[Section, str] = {
    "QUANT": """\
- Put the whole question in `stem` and set `passage_or_set_context` to null.
- State units, and state whether values are integers, distinct, positive and so on when the \
answer depends on it.
- Choose numbers that give a clean answer without a calculator.
- If an answer is rounded, say so in the stem, and keep the options further apart than the \
rounding error.""",
    "VARC": """\
- `passage_or_set_context` is required. Write an original passage in the register of a serious \
essay (humanities, social science, science or business). Do not reproduce or closely paraphrase \
published text.
- For reading comprehension (RC), the passage has 250 to 450 words. Count before you answer. If \
the blueprint gives another length for a paragraph or a short argument, use that length.
- Give the passage an argument with some tension in it, not a list of facts.
- Separate the options by scope, tone or logic. A wrong option should be too broad, too narrow, \
too strong, reversed, or true but not what the question asks. It must not be absurd.
- The passage alone must settle the answer. A specific sentence must support the correct option, \
and a specific phrase must rule out each wrong one.
- Quote the deciding sentences in the solution. Copy them exactly, and do not use quotation \
marks for a paraphrase.""",
    "DILR": """\
- `passage_or_set_context` is required. It holds the complete set: the entities, the rules and \
all the data. A solver must not need to assume anything.
- Write every table as a Markdown table with a header row.
- List the clues as numbered lines, and make each clue necessary.
- The stem asks one question about the set. The clues must fix its answer uniquely, even if \
other details of the arrangement stay open.
- Check the uniqueness by going through every case, and look for a second arrangement before you \
finish.
- State conventions such as "facing the centre", "immediate left" and how ties are treated.""",
}

FIXES: dict[FailureCode, str] = {
    FailureCode.WRONG_KEY: (
        "Solve the question again from scratch, without trusting your earlier solution or the "
        "checkers. If the key was wrong, correct the key, the solution and the distractor notes "
        "together. If the key was right, the wording misled the checkers, so rewrite that part."
    ),
    FailureCode.NO_VALID_OPTION: (
        "No option satisfies the question, or its conditions contradict each other. Solve it "
        "again, repair the data if it is inconsistent, and make sure the true answer is one of "
        "the options."
    ),
    FailureCode.MULTIPLE_VALID_OPTIONS: (
        "More than one option satisfies the conditions. Add or tighten a condition so that only "
        "the key survives, or replace the other valid options with values that break a condition."
    ),
    FailureCode.AMBIGUOUS: (
        "Find the word or condition that allows a second reading and make it precise. Then "
        "rewrite each competing option so that a stated fact rules it out."
    ),
    FailureCode.EVIDENCE_NOT_FOUND: (
        "The passage does not clearly support the answer. Revise it so that at least one full "
        "sentence directly supports the key, without copying the wording of the option."
    ),
    FailureCode.DUPLICATE_TEXT: (
        "The question is too close to an existing one. Discard it and write a new question with "
        "a different scenario, different wording and a different thing to find."
    ),
    FailureCode.DUPLICATE_STRUCTURE: (
        "The question is an existing one with the names or numbers changed. Discard it. Change "
        "the structure: what is given, what is asked, and the order of the reasoning."
    ),
    FailureCode.DIFFICULTY_MISMATCH: (
        "Compare the target level with the measured level in the evidence. If it is too easy, add "
        "an inference that depends on an earlier result, or bring in a second concept. If it is "
        "too hard, remove a dependent inference or a concept. Do not add difficulty through "
        "longer arithmetic, vague wording or more text."
    ),
}


def _reference_block(number: int, item: ReferenceItem) -> str:
    options = "\n".join(f"{k}) {v}" for k, v in item.options.model_dump().items())
    context = f"{item.passage_or_set_context}\n\n" if item.passage_or_set_context else ""
    return (
        f'<reference number="{number}" topic="{item.topic}" difficulty="{item.difficulty}" '
        f'expected_steps="{item.expected_steps}">\n'
        f"{context}{item.stem}\n{options}\n"
        f"Correct: {item.correct_option}\nSolution: {item.solution}\n</reference>"
    )


def _retry_block(
    previous: QuestionDraft | None, feedback: list[StageResult], problems: list[str]
) -> str:
    failures = []
    for result in feedback:
        for code in result.codes:
            failures.append(
                f"- {code.value} (validation stage {result.stage})\n"
                f"  Evidence: {result.evidence}\n"
                f"  Fix: {FIXES[code]}"
            )
    failures += [f"- FORMAT\n  Fix: {problem}" for problem in problems]
    parts = ["# Your previous draft was rejected"]
    if previous is not None:
        parts.append(previous.model_dump_json(indent=2))
    if failures:
        parts.append("Fix every failure below.\n" + "\n".join(failures))
    parts.append(
        "Return a complete new draft, not a list of changes. Keep the parts that were not "
        "faulty, unless a fix tells you to discard the question. Solve the revised question "
        "again and make the options, key, solution and distractor notes agree with each other."
    )
    return "\n\n".join(parts)


def build_user_prompt(
    slot: Slot,
    retrieved: Retrieved,
    key: OptionKey,
    previous: QuestionDraft | None,
    feedback: list[StageResult],
    problems: list[str],
) -> str:
    """`problems` are faults found by plain code in `previous`, outside the four stages."""
    blueprint = retrieved.blueprint
    traps = ", ".join(t.value for t in blueprint.common_traps)
    parts = [
        (
            "# Write one question\n"
            f"Section: {slot.section}\n"
            f"Topic: {slot.topic}\n"
            f"Target difficulty: {slot.target_difficulty}\n"
            f"Required trap: {slot.trap_type.value}\n"
            f"Position of the correct answer: {key}"
        ),
        (
            "# Syllabus blueprint\n"
            f"{blueprint.topic}: {blueprint.description}\n"
            f"{slot.target_difficulty} here means: "
            f"{blueprint.difficulty_guidance.get(slot.target_difficulty, 'not specified')}\n"
            f"Common traps: {traps}"
        ),
        f"# Rules for {slot.section}\n{SECTION_RULES[slot.section]}",
    ]
    if retrieved.references:
        blocks = "\n\n".join(_reference_block(i, r) for i, r in enumerate(retrieved.references, 1))
        parts.append(
            "# Reference questions\n"
            "Use these only to judge style, length and difficulty. Do NOT copy or adapt their "
            "scenario, their structure or their numbers. A question that matches one of these "
            f"with the details changed will be rejected as a duplicate.\n\n{blocks}"
        )
    if slot.extra_instruction:
        parts.append(f"# Extra instruction for this question\n{slot.extra_instruction}")
    if previous is not None or feedback:
        parts.append(_retry_block(previous, feedback, problems))
    return "\n\n".join(parts)
