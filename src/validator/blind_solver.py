"""Stage 2: independent solves that never see the key, then a vote.

Each solver sees the options in a different order. Everything returned from this module,
including the solves, uses the letters of the original question.
"""

from __future__ import annotations

import hashlib
import logging
import re
import unicodedata
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from statistics import mean

from src.config import Settings
from src.llm.client import LLM, LLMError
from src.schemas import (
    OPTION_KEYS,
    BlindQuestion,
    BlindSolve,
    FailureCode,
    OptionKey,
    OptionProbabilities,
    StageResult,
    StageStatus,
)
from src.validator.difficulty import STEP_DEFINITION

log = logging.getLogger(__name__)

# One or two words would match almost any passage, so they prove nothing.
MIN_QUOTE_WORDS = 4

_SYSTEM = f"""\
You are a top-percentile CAT (Common Admission Test, India) candidate and a strict question \
checker. You solve one question from scratch. Nobody has told you the answer, and the question \
itself may be faulty: it may have no correct option, or more than one.

Work like this:
1. Solve from the data or the passage first, without looking at the options for hints.
2. Then test every option against what you found.
3. Put your best answer in `chosen`, even if the question is faulty.
4. In `option_probabilities`, give your honest probability that each option is the correct one. \
The four values must sum to 1. Use a value near 1 only if you would be surprised to be wrong. \
If no option is correct, spread the probability instead of backing one option.
5. In `other_defensible_options`, list every option other than `chosen` that a careful expert \
could defend as correct under a reasonable reading. Leave it empty if there is none. An option \
that is merely tempting does not belong there.

{STEP_DEFINITION}

In step text, refer to an option by its content, such as "the option 24 days". Never use its \
letter: the options are shown to each solver in a different order.

`evidence_quotes`:
- For VARC, copy 1 to 3 passages of text that support your answer, character for character. \
Each must be one continuous span of 5 to 40 words. Do not paraphrase, shorten or use ellipses.
- For QUANT and DILR, return an empty list."""

_CHARACTER_MAP = str.maketrans(
    {c: "'" for c in '"“”„‟‘’‚‛`´«»'} | {c: "-" for c in "‐‑‒–—―−"} | {"\u00ad": None}
)


def normalise_text(text: str) -> str:
    """Ignore differences in case, whitespace, quote marks and dashes."""
    text = unicodedata.normalize("NFKC", text.translate(_CHARACTER_MAP)).casefold()
    text = re.sub(r"\s*-+\s*", "-", text)
    return " ".join(text.split())


def _quote_found(quote: str, passage: str) -> bool:
    quote = normalise_text(quote).strip("' .,;:")
    return len(quote.split()) >= MIN_QUOTE_WORDS and quote in normalise_text(passage)


def _option_order(question: BlindQuestion, index: int) -> list[OptionKey]:
    """Original letters in display order. Rotation moves every option on each solve."""
    text = question.model_dump_json()
    base = sorted(OPTION_KEYS, key=lambda k: hashlib.sha256(f"{k}|{text}".encode()).hexdigest())
    shift = index % len(base)
    return base[shift:] + base[:shift]


def _build_prompt(question: BlindQuestion, order: list[OptionKey]) -> str:
    parts = [f"Section: {question.section}"]
    if question.passage_or_set_context:
        heading = "Passage" if question.section == "VARC" else "Data"
        parts.append(f"{heading}:\n{question.passage_or_set_context}")
    parts.append(f"Question:\n{question.stem}")
    shown = zip(OPTION_KEYS, order)
    parts.append("Options:\n" + "\n".join(f"{s}) {question.options.get(o)}" for s, o in shown))
    return "\n\n".join(parts)


def _restore_letters(solve: BlindSolve, order: list[OptionKey]) -> BlindSolve:
    original = dict(zip(OPTION_KEYS, order))
    chosen = original[solve.chosen]
    others = {original[k] for k in solve.other_defensible_options} - {chosen}
    return BlindSolve(
        chosen=chosen,
        option_probabilities=OptionProbabilities(
            **{original[k]: getattr(solve.option_probabilities, k) for k in OPTION_KEYS}
        ),
        other_defensible_options=sorted(others),
        steps=solve.steps,
        evidence_quotes=solve.evidence_quotes,
    )


def _solve(
    llm: LLM, settings: Settings, question: BlindQuestion, index: int
) -> BlindSolve | LLMError:
    order = _option_order(question, index)
    try:
        solve = llm.structured(
            model=settings.solver_model,
            system=_SYSTEM,
            user=_build_prompt(question, order),
            schema=BlindSolve,
            sample=index,
        )
    except LLMError as error:
        log.warning("blind solve %d failed: %s", index, error)
        return error
    return _restore_letters(solve, order)


def check_blind(
    llm: LLM, settings: Settings, question: BlindQuestion, key: OptionKey
) -> tuple[StageResult, list[BlindSolve]]:
    """Vote on the answer. `key` is compared here in code and never enters a prompt.

    If any solve fails, the status is ERROR and the solves that worked are still returned.
    """
    with ThreadPoolExecutor(max_workers=settings.blind_solves) as pool:
        outcomes = list(
            pool.map(lambda i: _solve(llm, settings, question, i), range(settings.blind_solves))
        )
    solves = [o for o in outcomes if isinstance(o, BlindSolve)]
    errors = [o for o in outcomes if isinstance(o, LLMError)]
    if errors:
        evidence = f"{len(errors)} of {len(outcomes)} blind solves failed: {errors[0]}"
        return StageResult(stage=2, status=StageStatus.ERROR, evidence=evidence), solves
    return _judge(settings, question, key, solves), solves


def _judge(
    settings: Settings, question: BlindQuestion, key: OptionKey, solves: list[BlindSolve]
) -> StageResult:
    total = len(solves)
    votes = Counter(s.chosen for s in solves)
    averaged = {k: mean(getattr(s.option_probabilities, k) for s in solves) for k in OPTION_KEYS}
    first, second = sorted(averaged.values(), reverse=True)[:2]
    gap = first - second
    unanimous = solves[0].chosen if len(votes) == 1 else None
    doubters = [s for s in solves if s.other_defensible_options]

    def name(option: OptionKey) -> str:
        return f"{option} ({question.options.get(option)})"

    tally = ", ".join(f"{name(k)}: {n}" for k, n in sorted(votes.items()))
    evidence = [f"Votes from {total} blind solvers: {tally}."]
    metrics = {
        "mean_key_probability": averaged[key],
        "probability_gap": gap,
        "key_votes": float(votes[key]),
    }
    codes: list[FailureCode] = []

    if unanimous and unanimous != key:
        codes.append(FailureCode.WRONG_KEY)
        evidence.append(f"All chose {name(unanimous)}, but the key is {name(key)}.")

    ambiguity = []
    if not unanimous:
        ambiguity.append("The solvers disagree.")
    # The tolerance keeps float noise from failing a gap that is exactly at the limit.
    if gap < settings.min_probability_gap - 1e-9:
        ambiguity.append(
            f"The top two options are only {gap:.2f} apart in averaged probability "
            f"(minimum {settings.min_probability_gap:.2f})."
        )
    if len(doubters) >= 2:
        named = sorted({o for s in doubters for o in s.other_defensible_options})
        ambiguity.append(
            f"{len(doubters)} solvers found a second defensible option: "
            f"{', '.join(name(o) for o in named)}."
        )
    if ambiguity:
        codes.append(FailureCode.AMBIGUOUS)
        evidence += ambiguity

    if question.section == "VARC":
        passage = question.passage_or_set_context or ""
        verified = sum(any(_quote_found(q, passage) for q in s.evidence_quotes) for s in solves)
        metrics["quotes_verified"] = float(verified)
        evidence.append(f"{verified} of {total} solvers gave a quote that is in the passage.")
        if (total - verified) * 2 > total:
            codes.append(FailureCode.EVIDENCE_NOT_FOUND)

    return StageResult(
        stage=2,
        status=StageStatus.FAIL if codes else StageStatus.PASS,
        codes=codes,
        evidence=" ".join(evidence),
        suggested_option=unanimous,
        metrics=metrics,
    )
