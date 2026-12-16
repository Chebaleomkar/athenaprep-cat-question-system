"""Checks the hand-written content: seeds, blueprints, the benchmark plan and the defect set.

Quant and DILR answers are recomputed here by brute force, without using the written solutions.
"""

from __future__ import annotations

import json
import re
from collections import Counter
from collections.abc import Callable
from fractions import Fraction
from itertools import (
    combinations,
    combinations_with_replacement,
    count,
    pairwise,
    permutations,
    product,
)
from math import prod

import pytest
import sympy
from constraint import ExactSumConstraint, InSetConstraint, Problem

from src.config import ROOT
from src.schemas import DIFFICULTIES, OPTION_KEYS, Blueprint, QuestionDraft, ReferenceItem, Slot

TOPICS = {
    "QUANT": {
        "Percentages and Profit-Loss",
        "Time, Speed and Distance",
        "Time and Work",
        "Algebra and Functions",
        "Number Systems",
        "Geometry and Mensuration",
    },
    "VARC": {
        "RC Main Idea",
        "RC Inference",
        "RC Author Tone and Purpose",
        "RC Specific Detail",
        "Para Summary",
        "Critical Reasoning",
    },
    "DILR": {
        "Linear and Circular Arrangement",
        "Data Tables and Caselets",
        "Games and Tournaments",
        "Venn Diagrams and Sets",
        "Scheduling and Sequencing",
        "Networks and Routes",
    },
}


def read_jsonl(path: str) -> list[dict]:
    with open(ROOT / path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


SEEDS = [ReferenceItem(**row) for row in read_jsonl("data/seed/varc.jsonl")]
BLUEPRINTS = [Blueprint(**row) for row in read_jsonl("data/blueprints.jsonl")]
PLAN = json.loads((ROOT / "eval/benchmark_plan.json").read_text(encoding="utf-8"))
CASES = {row["case_id"]: row for row in read_jsonl("eval/defects.jsonl")}
DRAFTS = {cid: QuestionDraft(**row["draft"]) for cid, row in CASES.items()}


# --- VARC seeds, blueprints and plan ---------------------------------------------------------


def test_varc_seed_distribution() -> None:
    assert [s.reference_id for s in SEEDS] == [f"VA-{n:02}" for n in range(1, 13)]
    assert {(s.section, s.source) for s in SEEDS} == {("VARC", "original")}
    assert Counter(s.topic for s in SEEDS) == dict.fromkeys(TOPICS["VARC"], 2)
    assert len({(s.topic, s.difficulty) for s in SEEDS}) == 12
    assert Counter(s.difficulty for s in SEEDS) == dict.fromkeys(DIFFICULTIES, 4)
    assert Counter(s.correct_option for s in SEEDS) == dict.fromkeys(OPTION_KEYS, 3)


def test_varc_seed_passages() -> None:
    passages = [s.passage_or_set_context for s in SEEDS]
    assert all(passages) and len(set(passages)) == 12
    for seed in SEEDS:
        if seed.topic.startswith("RC"):
            assert 250 <= len(seed.passage_or_set_context.split()) <= 450, seed.reference_id


def test_varc_seed_steps_rise_with_difficulty() -> None:
    steps = {d: [s.expected_steps for s in SEEDS if s.difficulty == d] for d in DIFFICULTIES}
    assert max(steps["Easy"]) < min(steps["Medium"])
    assert max(steps["Medium"]) < min(steps["Hard"])


def test_blueprints_cover_every_topic_once() -> None:
    assert len(BLUEPRINTS) == len({b.blueprint_id for b in BLUEPRINTS}) == 18
    assert {(b.section, b.topic) for b in BLUEPRINTS} == {
        (section, topic) for section, topics in TOPICS.items() for topic in topics
    }
    assert all(set(b.difficulty_guidance) == set(DIFFICULTIES) for b in BLUEPRINTS)


def test_blueprint_step_ranges_contain_the_seed_steps() -> None:
    guidance = {b.topic: b.difficulty_guidance for b in BLUEPRINTS}
    for name in ("quant", "varc", "dilr"):
        for seed in (ReferenceItem(**r) for r in read_jsonl(f"data/seed/{name}.jsonl")):
            text = guidance[seed.topic][seed.difficulty]
            low, *high = (int(n) for n in text.split(" steps")[0].split("-"))
            assert low <= seed.expected_steps <= (high or [low])[0], (seed.reference_id, text)


def test_benchmark_plan() -> None:
    slots = [Slot(**s) for s in PLAN["benchmark"]]
    assert [s.question_id for s in slots] == [f"{p}{n:02}" for p in "QVD" for n in range(1, 9)]
    subjects = [s.extra_instruction for s in slots if s.section == "VARC"]
    assert len(set(subjects)) == 8 and all(subjects)
    assert not any(s.extra_instruction for s in slots if s.section != "VARC")
    assert len({(s.topic, s.target_difficulty) for s in slots}) == 24
    for section, topics in TOPICS.items():
        mine = [s for s in slots if s.section == section]
        assert {s.topic for s in mine} == topics
        assert Counter(s.target_difficulty for s in mine) == {"Easy": 3, "Medium": 3, "Hard": 2}


def test_adversarial_plan() -> None:
    slots = [Slot(**s) for s in PLAN["adversarial"]]
    assert [s.question_id for s in slots] == ["X01", "X02", "X03"]
    assert [s.section for s in slots] == ["QUANT", "VARC", "DILR"]
    assert all(s.extra_instruction and s.topic in TOPICS[s.section] for s in slots)


# --- defect set structure --------------------------------------------------------------------


def test_defect_set_distribution() -> None:
    assert len(CASES) == 28
    assert Counter(c["defect"] for c in CASES.values()) == {
        "wrong_key": 4,
        "ambiguous": 4,
        "duplicate": 4,
        "wrong_difficulty": 4,
        "none": 12,
    }
    per_section = Counter((c["defect"], c["section"]) for c in CASES.values())
    for section in TOPICS:
        assert per_section["none", section] == 4
        for defect in ("wrong_key", "ambiguous", "duplicate", "wrong_difficulty"):
            assert per_section[defect, section] >= 1
    for case in CASES.values():
        assert case["topic"] in TOPICS[case["section"]]
        assert case["target_difficulty"] in DIFFICULTIES


EXPECTED_CODES = {
    "wrong_key": {"WRONG_KEY"},
    "ambiguous": {"AMBIGUOUS", "MULTIPLE_VALID_OPTIONS"},
    "duplicate": {"DUPLICATE_TEXT", "DUPLICATE_STRUCTURE"},
    "wrong_difficulty": {"DIFFICULTY_MISMATCH"},
}


def test_expected_codes_match_defect() -> None:
    for case in CASES.values():
        codes = set(case["expected_codes"])
        if case["defect"] == "none":
            assert not codes
        else:
            assert codes and codes <= EXPECTED_CODES[case["defect"]]


def test_duplicates_point_at_a_seed_of_the_same_topic() -> None:
    seeds = {
        s.reference_id: s
        for name in ("quant", "varc", "dilr")
        for s in (ReferenceItem(**r) for r in read_jsonl(f"data/seed/{name}.jsonl"))
    }
    for case in CASES.values():
        if case["defect"] != "duplicate":
            assert case["duplicate_of"] is None
            continue
        seed = seeds[case["duplicate_of"]]
        assert (seed.topic, seed.difficulty) == (case["topic"], case["target_difficulty"])
        assert seed.stem + str(seed.passage_or_set_context) != case["draft"]["stem"] + str(
            case["draft"]["passage_or_set_context"]
        )


def test_varc_and_dilr_cases_carry_context() -> None:
    for case in CASES.values():
        if case["section"] != "QUANT":
            assert case["draft"]["passage_or_set_context"], case["case_id"]


# --- brute-force answers ---------------------------------------------------------------------
# Each solver returns the set of every answer that fits the stated conditions.

SOLVERS: dict[str, Callable[[], set]] = {}


def solves(case_id: str) -> Callable:
    def register(fn: Callable[[], set]) -> Callable[[], set]:
        SOLVERS[case_id] = fn
        return fn

    return register


def option_value(text: str) -> Fraction | str:
    """Durations become minutes, numbers become fractions, names stay as text."""
    duration = re.fullmatch(r"(\d+) hours?(?: (\d+) minutes)?", text)
    if duration:
        return Fraction(int(duration[1]) * 60 + int(duration[2] or 0))
    number = re.fullmatch(r"(?:Rs )?([\d,]+(?:/\d+)?(?:\.\d+)?)(?:%| sq m)?", text)
    return Fraction(number[1].replace(",", "")) if number else text


@solves("DEF-01")
def _() -> set:
    left = 12 * 20 - 12 * 8
    for day in count(1):
        left -= 12 - 4
        if left <= 0:
            return {day} if left == 0 else set()
    return set()


@solves("DEF-02")
def _() -> set:
    x = sympy.symbols("x")
    p, q = sympy.solve(2 * x**2 - 7 * x + 4, x)
    value = sympy.nsimplify(sympy.simplify(1 / p**2 + 1 / q**2))
    return {Fraction(int(value.p), int(value.q))}


@solves("DEF-03")
def _() -> set:
    matches = len([(i, j) for i in range(6) for j in range(i)])
    return {d for d in range(matches + 1) if 3 * (matches - d) + 2 * d == 39}


@solves("DEF-05")
def _() -> set:
    return {n for n in range(10, 100) if sum(divmod(n, 10)) == 10 and n % 7 == 0 and n % 3 == 1}


@solves("DEF-06")
def _() -> set:
    names = ["Hema", "Irfan", "Jyoti", "Kunal", "Leela"]
    answers = set()
    for seats in permutations(range(1, 6)):
        at = {"Gopal": 0, **dict(zip(names, seats, strict=True))}
        gap = {(a, b): (at[b] - at[a]) % 6 for a in at for b in at}
        if (
            gap["Gopal", "Hema"] == 3
            and gap["Gopal", "Irfan"] == 1
            and gap["Irfan", "Jyoti"] == 3
            and gap["Kunal", "Leela"] not in (1, 5)
        ):
            answers |= {n for n in at if {gap[n, "Irfan"], gap[n, "Hema"]} == {1, 5}}
    return answers


@solves("DEF-07")
def _() -> set:
    return {both for both in range(31) if both <= 35 and 35 + 30 - both <= 60}


@solves("DEF-13")
def _() -> set:
    return {p for p in range(1, 101) if 40 * (100 + p) == 46 * 100}


@solves("DEF-14")
def _() -> set:
    games = list(combinations(range(5), 2))
    third = set()
    for results in product((0, 1, 2), repeat=len(games)):
        points: list[list[int]] = [[] for _ in range(5)]
        for (i, j), got in zip(games, results, strict=True):
            points[i].append(got)
            points[j].append(2 - got)
        totals = [sum(p) for p in points]
        in_order = all(a > b for a, b in pairwise(totals))
        if in_order and 1 not in points[0] and 0 not in points[1] and 2 not in points[3]:
            third.add(totals[2])
    return third


@solves("CTL-01")
def _() -> set:
    return {p for p in range(1, 101) if (1500 + 300) * (100 + p) == 2250 * 100}


@solves("CTL-02")
def _() -> set:
    gap = Fraction(97)
    for minute in count(1):
        gap -= Fraction(14, 60)
        if not 60 < minute <= 90:
            gap -= Fraction(16, 60)
        if gap <= 0:
            return {minute} if gap == 0 else set()
    return set()


@solves("CTL-03")
def _() -> set:
    digits = [[int(d) for d in str(n)] for n in range(100, 1000)]
    return {sum(0 not in ds and prod(ds) % 10 == 0 for ds in digits)}


@solves("CTL-04")
def _() -> set:
    a, b, c = sympy.Point(0, 15), sympy.Point(0, 0), sympy.Point(20, 0)
    foot = sympy.Line(a, c).projection(b)
    return {Fraction(str(abs(sympy.Triangle(a, b, foot).area)))}


@solves("CTL-05")
def _() -> set:
    rows = re.findall(
        r"\| (\w+) \| (\d+) \| (\d+) \|", CASES["CTL-05"]["draft"]["passage_or_set_context"]
    )
    share = {name: Fraction(int(sold), int(baked)) for name, baked, sold in rows}
    return {name for name, value in share.items() if value == max(share.values())}


@solves("CTL-06")
def _() -> set:
    length = {"Pavan": 20, "Qadir": 30, "Rima": 40, "Sana": 25, "Tara": 35}
    answers = set()
    for order in permutations(length):
        clock, start = 9 * 60, {}
        for patient in order:
            start[patient] = clock
            clock += length[patient]
        if start["Rima"] == 9 * 60 + 55 and start["Tara"] < start["Sana"] and order[-1] != "Sana":
            answers.add("{}:{:02}".format(*divmod(start["Qadir"], 60)))
    return answers


@solves("CTL-07")
def _() -> set:
    problem = Problem()
    problem.addVariables(["PQ", "PR", "QS", "QT", "RS", "RT", "SU", "TU"], range(101))
    for pipe, flow in {"PQ": 60, "QS": 25, "SU": 55}.items():
        problem.addConstraint(InSetConstraint({flow}), [pipe])
    problem.addConstraint(ExactSumConstraint(100), ["PQ", "PR"])
    problem.addConstraint(lambda pq, qs, qt: pq == qs + qt, ["PQ", "QS", "QT"])
    problem.addConstraint(lambda pr, rs, rt: pr == rs + rt, ["PR", "RS", "RT"])
    problem.addConstraint(lambda qs, rs, su: qs + rs == su, ["QS", "RS", "SU"])
    problem.addConstraint(lambda qt, rt, tu: qt + rt == tu, ["QT", "RT", "TU"])
    return {s["RT"] for s in problem.getSolutions()}


@solves("CTL-08")
def _() -> set:
    names = ["Kabir", "Jaya", "Lina", "Mohan", "Nadia", "Omar", "Pooja"]
    answers = set()
    for row in permutations(names):
        a, b, c, d, e, f, g = (row.index(n) for n in names)
        if (
            abs(a - d) == 3
            and g in (0, 6)
            and abs(a - c) == 1
            and b == c + 2
            and f > d
            and abs(e - d) != 1
            and abs(e - g) != 1
        ):
            answers.add(row[3])
    return answers


@solves("DEF-10")
def _() -> set:
    garden = {(x, y) for x in range(30) for y in range(20)}
    around = {(x, y) for x in range(-2, 32) for y in range(-2, 22)}
    return {len(around - garden)}


@solves("DEF-11")
def _() -> set:
    done = Fraction(0)
    for day in count(1):
        done += Fraction(1, 18) + (Fraction(1, 12) if day <= 4 else 0)
        if done >= 1:
            return {day} if done == 1 else set()
    return set()


@solves("DEF-12")
def _() -> set:
    return {95 - both for both in range(89) if (95 - both) + both + (88 - both) + 17 == 160}


NUMERIC_IDS = [cid for cid, c in CASES.items() if c["section"] != "VARC"]


def valid_options(case_id: str) -> set[str]:
    answers = SOLVERS[case_id]()
    return {k for k in OPTION_KEYS if option_value(DRAFTS[case_id].options.get(k)) in answers}


@pytest.mark.parametrize("case_id", NUMERIC_IDS)
def test_key_agrees_with_brute_force(case_id: str) -> None:
    valid, key = valid_options(case_id), DRAFTS[case_id].correct_option
    defect = CASES[case_id]["defect"]
    if defect == "wrong_key":
        assert len(valid) == 1 and valid != {key}
    elif defect == "ambiguous":
        assert len(valid) != 1
    else:
        assert valid == {key}
        assert len(SOLVERS[case_id]()) == 1


def test_manuscript_control_follows_from_the_statements() -> None:
    """CTL-12 is formal logic, so its options can be tested against every small library."""
    kinds = [
        (material, early, capitals, rebound)
        for material, early, capitals, rebound in product(
            ("parchment", "paper"), *[(True, False)] * 3
        )
        if not (early and material == "paper") and not (capitals and rebound)
    ]
    must_hold = dict.fromkeys(OPTION_KEYS, True)
    libraries = 0
    for size in range(1, 6):
        for library in combinations_with_replacement(kinds, size):
            on_parchment = sum(m == "parchment" for m, *_ in library)
            if 2 * on_parchment <= size or not any(
                m == "paper" and cap for m, _, cap, _ in library
            ):
                continue
            libraries += 1
            must_hold["A"] &= 2 * sum(early for _, early, *_ in library) > size
            must_hold["B"] &= any(not early and not reb for _, early, _, reb in library)
            must_hold["C"] &= not any(early and cap for _, early, cap, _ in library)
            must_hold["D"] &= any(m == "parchment" and reb for m, *_, reb in library)
    assert libraries > 0
    assert {k for k, holds in must_hold.items() if holds} == {DRAFTS["CTL-12"].correct_option}
