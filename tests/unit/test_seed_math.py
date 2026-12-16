"""Recompute every Quant and DILR seed answer from the facts in the question.

Each solver returns one answer per model consistent with those facts, so a set with several valid
arrangements returns several answers. An option is correct only if it equals the answer in all of
them. Tables are read from the item itself, so a change to the printed numbers changes the result.
"""

from __future__ import annotations

import re
from collections import Counter
from collections.abc import Callable
from fractions import Fraction
from itertools import combinations, pairwise, permutations, product

import pytest
import sympy as sp
from constraint import AllDifferentConstraint, Problem

from src.config import Settings
from src.schemas import DIFFICULTIES, OPTION_KEYS, ErrorType, ReferenceItem

Answer = Fraction | str
Solver = Callable[[ReferenceItem], list[Answer]]

TOPICS = {
    "QUANT": {
        "Percentages and Profit-Loss",
        "Time, Speed and Distance",
        "Time and Work",
        "Algebra and Functions",
        "Number Systems",
        "Geometry and Mensuration",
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
VARC_ONLY_TRAPS = {
    ErrorType.SCOPE_SHIFT,
    ErrorType.EXTREME_LANGUAGE,
    ErrorType.OUT_OF_PASSAGE,
    ErrorType.HALF_TRUE,
    ErrorType.CAUSE_EFFECT_REVERSAL,
}
SOLVERS: dict[str, Solver] = {}


def load(filename: str) -> list[ReferenceItem]:
    lines = (Settings().seed_dir / filename).read_text(encoding="utf-8").splitlines()
    return [ReferenceItem.model_validate_json(line) for line in lines]


SECTIONS = {"QUANT": load("quant.jsonl"), "DILR": load("dilr.jsonl")}
ITEMS = [item for items in SECTIONS.values() for item in items]


def solves(reference_id: str) -> Callable[[Solver], Solver]:
    def register(solver: Solver) -> Solver:
        SOLVERS[reference_id] = solver
        return solver

    return register


def parse_option(text: str) -> Answer:
    """Read an option as an exact number (hours for durations), or as its text if it has none."""
    text = text.replace(",", "")
    if m := re.search(r"(\d+) hours (\d+) minutes", text):
        return int(m[1]) + Fraction(int(m[2]), 60)
    if m := re.search(r"(\d+) (\d+/\d+)", text):
        return int(m[1]) + Fraction(m[2])
    if m := re.search(r"\d+/\d+|\d+\.\d+|\d+", text):
        return Fraction(m[0])
    return text


def correct_options(item: ReferenceItem, answers: list[Answer]) -> set[str]:
    assert answers, "no arrangement is consistent with the stated facts"
    parsed = {key: parse_option(item.options.get(key)) for key in OPTION_KEYS}
    return {key for key, value in parsed.items() if all(value == a for a in answers)}


def table(item: ReferenceItem) -> list[list[str]]:
    """Body rows of the Markdown table in the set."""
    lines = [x for x in (item.passage_or_set_context or "").splitlines() if x.startswith("|")]
    return [[cell.strip() for cell in line.strip("|").split("|")] for line in lines[2:]]


@solves("QA-01")
def _(item):
    cost = sp.symbols("cost", positive=True)
    marked = cost * sp.Rational(140, 100)
    (found,) = sp.solve(sp.Eq(marked * sp.Rational(85, 100) - cost, 228), cost)
    return [Fraction(str(marked.subs(cost, found)))]


@solves("QA-02")
def _(item):
    feasible = [
        (x, y, 120 - x - y)
        for x in range(1, 120)
        for y in range(x + 1, 120 - x)
        if 30 * x + 10 * y - 15 * (120 - x - y) == 12 * 120
    ]
    worst = max(z for _, _, z in feasible)
    return [Fraction(30 * x + 10 * (y + z), 120) for x, y, z in feasible if z == worst]


@solves("QA-03")
def _(item):
    car, distance, meeting = sp.symbols("car distance meeting", positive=True)
    solutions = sp.solve(
        [
            car * (sp.Rational(120, 40) - 1) - 120,
            40 * meeting - (distance - 40),
            car * (meeting - 1) - (distance + 40),
        ],
        [car, distance, meeting],
        dict=True,
    )
    return [Fraction(str(s[distance])) for s in solutions]


@solves("QA-04")
def _(item):
    length, end = 66, Fraction(29 * 60 + 30)

    def legs(speed):
        duration = length / speed
        return [
            (i * duration, (i + 1) * duration, i % 2 * length, -speed if i % 2 else speed)
            for i in range(int(end / duration) + 1)
        ]

    meetings = set()
    for (a0, a1, pa, va), (b0, b1, pb, vb) in product(legs(Fraction(7, 5)), legs(Fraction(4, 5))):
        # Solves pa + va(t - a0) = pb + vb(t - b0). The speeds differ, so va - vb is never 0.
        t = (pb - pa + va * a0 - vb * b0) / (va - vb)
        if max(a0, b0) <= t <= min(a1, b1) and 0 < t <= end:
            meetings.add(t)
    return [Fraction(len(meetings))]


@solves("QA-05")
def _(item):
    done, day = Fraction(0), 0
    while done < 1:
        done += Fraction(1, 30) + (Fraction(1, 20) if day < 6 else 0)
        day += 1
    assert done == 1
    return [Fraction(day)]


@solves("QA-06")
def _(item):
    capacity, level, minute = 3600, 0, 0
    per_minute = (capacity // 600, capacity // 900, -capacity // 1200)
    while level < capacity:
        level += per_minute[minute // 60 % 3]
        minute += 1
    assert level == capacity
    return [Fraction(minute, 60)]


@solves("QA-07")
def _(item):
    # Any solution has |x - 7| <= 15, so this range covers all of them.
    count = sum(abs(x - 2) + abs(x - 7) + abs(x - 11) <= 15 for x in range(-50, 51))
    return [Fraction(count)]


@solves("QA-08")
def _(item):
    x = sp.symbols("x")

    def distinct_roots(k):
        def f(u):
            return u**2 - 6 * u + k

        return len(set(sp.real_roots(sp.Poly(sp.expand(f(f(x)) - f(x)), x))))

    # f(u) = u has no real solution once its discriminant 49 - 4k is negative, from k = 13 on.
    return [Fraction(sum(distinct_roots(k) == 4 for k in range(1, 20)))]


@solves("QA-09")
def _(item):
    return [Fraction(max(n for n in range(100, 1000) if {n % 8, n % 12, n % 15} == {3}))]


@solves("QA-10")
def _(item):
    divisors = sp.divisors(2**3 * 3**5 * 5**2 * 7**4)
    return [Fraction(sum(d % 8 == 2 for d in divisors))]


@solves("QA-11")
def _(item):
    cells = product(range(-2, 32), range(-2, 22))
    return [Fraction(sum(not (0 <= x < 30 and 0 <= y < 20) for x, y in cells))]


@solves("QA-12")
def _(item):
    triangle = sp.Triangle(sss=(14, 15, 13))
    b, c, a = triangle.vertices
    assert (b.distance(c), c.distance(a), a.distance(b)) == (14, 15, 13)
    circle = triangle.incircle
    top = circle.center.y + circle.radius
    line = sp.Line((0, top), (1, top))
    (p,), (q,) = line.intersection(sp.Segment(a, b)), line.intersection(sp.Segment(a, c))
    return [Fraction(str(abs(sp.Polygon(p, b, c, q).area)))]


@solves("DI-01")
def _(item):
    people = ["Anil", "Bina", "Chitra", "Deepa", "Esha", "Farid"]
    problem = Problem()
    problem.addVariables(people, range(1, 7))
    problem.addConstraint(AllDifferentConstraint())
    problem.addConstraint(lambda a: a == 3, ["Anil"])
    problem.addConstraint(lambda a, b: b == a + 1, ["Anil", "Bina"])
    problem.addConstraint(lambda c: c in (1, 6), ["Chitra"])
    problem.addConstraint(lambda c, d: abs(c - d) == 1, ["Chitra", "Deepa"])
    problem.addConstraint(lambda e, f: e < f, ["Esha", "Farid"])
    problem.addConstraint(lambda e: e not in (1, 6), ["Esha"])
    return [next(p for p in people if s[p] == s["Bina"] + 1) for s in problem.getSolutions()]


@solves("DI-02")
def _(item):
    husbands = ["Amit", "Bala", "Chetan", "Dev"]
    wives = ["Priya", "Qadira", "Rhea", "Sara"]

    def clockwise(seat, start, end):
        return (seat[end] - seat[start]) % 8

    def adjacent(seat, x, y):
        return clockwise(seat, x, y) in (1, 7)

    answers = []
    for order in permutations(husbands[1:] + wives):
        seat = {"Amit": 0} | {p: i for i, p in enumerate(order, 1)}
        for matching in permutations(wives):
            wife = dict(zip(husbands, matching))
            if (
                not any(adjacent(seat, h, wife[h]) for h in husbands)
                and clockwise(seat, "Amit", "Bala") == 4
                and clockwise(seat, "Sara", "Dev") == 2
                and adjacent(seat, wife["Dev"], "Qadira")
                and adjacent(seat, wife["Amit"], "Rhea")
                and clockwise(seat, "Qadira", wife["Chetan"]) == 2
            ):
                answers.append(wife["Amit"])
    return answers


@solves("DI-03")
def _(item):
    rows = table(item)
    q1, q2 = (sum(int(row[i]) for row in rows) for i in (1, 2))
    return [Fraction(100 * (q2 - q1), q1)]


@solves("DI-04")
def _(item):
    *days, totals = [row[1:] for row in table(item)]
    column_totals = [int(t) for t in totals]

    def fillings(row):
        *cells, total = row
        choices = [range(int(total) + 1) if c == "?" else [int(c)] for c in cells]
        return [c for c in product(*choices) if sum(c) == int(total)]

    monday, tuesday, wednesday, thursday = map(fillings, days)
    wednesday = [c for c in wednesday if c[1] == c[2] - 10]
    answers = []
    for grid in product(monday, tuesday, wednesday, thursday):
        if [sum(c) for c in zip(*grid)] == column_totals[:3]:
            revenue = [10 * tea + 20 * coffee + 30 * juice for tea, coffee, juice in grid]
            answers.append(Fraction(max(revenue) - min(revenue)))
    return answers


@solves("DI-05")
def _(item):
    answers = []
    for upsets in product((False, True), repeat=7):
        if sum(upsets) != 4:
            continue
        outcome = iter(upsets)

        def play(x, y, outcome=outcome):
            return max(x, y) if next(outcome) else min(x, y)

        semis = [play(1, 8), play(4, 5), play(3, 6), play(2, 7)]
        finalists = [play(*semis[:2]), play(*semis[2:])]
        if sum(semis) == 14 and 1 not in finalists:
            answers.append(Fraction(play(*finalists)))
    return answers


@solves("DI-06")
def _(item):
    rows = {row[0]: tuple(map(int, row[1:])) for row in table(item)}
    teams = list(rows)
    matches = list(combinations(teams, 2))
    asked = matches.index(("Panthers", "Rhinos"))
    answers = []

    def record(team, results):
        tally = [0, 0, 0]
        for match, score in zip(matches, results):
            if team in match:
                own, other = score if match[0] == team else score[::-1]
                tally[0 if own > other else 1 if own == other else 2] += 1
        return tuple(tally)

    def search(results, scored, conceded):
        if len(results) == len(matches):
            if all((*record(t, results), scored[t], conceded[t]) == rows[t] for t in teams):
                answers.append(Fraction(sum(results[asked])))
            return
        home, away = matches[len(results)]
        for x in range(min(rows[home][3] - scored[home], rows[away][4] - conceded[away]) + 1):
            for y in range(min(rows[away][3] - scored[away], rows[home][4] - conceded[home]) + 1):
                search(
                    [*results, (x, y)],
                    scored | {home: scored[home] + x, away: scored[away] + y},
                    conceded | {home: conceded[home] + y, away: conceded[away] + x},
                )

    search([], dict.fromkeys(teams, 0), dict.fromkeys(teams, 0))
    return answers


@solves("DI-07")
def _(item):
    return [
        Fraction(tea_only)
        for tea_only, both, coffee_only in product(range(76), range(65), range(65))
        if tea_only + both == 75
        and coffee_only + both == 64
        and tea_only + both + coffee_only + 15 == 120
    ]


@solves("DI-08")
def _(item):
    exactly_two = []
    for chess_music, drama_music, every in product(range(66), repeat=3):
        chess_drama = 2 * chess_music
        music_only = 65 - chess_music - drama_music - every
        chess_only = 80 - chess_drama - chess_music - every
        drama_only = 75 - chess_drama - drama_music - every
        pairs = chess_drama + chess_music + drama_music
        if (
            music_only == 20
            and min(chess_only, drama_only) >= 0
            and chess_only + drama_only + music_only + pairs + every == 150
            and every > chess_music
        ):
            exactly_two.append(pairs)
    return [Fraction(max(exactly_two))]


@solves("DI-09")
def _(item):
    days = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday"]
    talks = ["Astronomy", "Botany", "Chemistry", "Design", "Economics", "Finance"]
    problem = Problem()
    problem.addVariables(talks, range(6))
    problem.addConstraint(AllDifferentConstraint())
    problem.addConstraint(lambda c, a: c < a, ["Chemistry", "Astronomy"])
    problem.addConstraint(lambda e, f: abs(e - f) == 3, ["Economics", "Finance"])
    problem.addConstraint(lambda b, e: b < e, ["Botany", "Economics"])
    problem.addConstraint(lambda a: days[a] in {"Monday", "Wednesday", "Friday"}, ["Astronomy"])
    problem.addConstraint(lambda a, d: a < d, ["Astronomy", "Design"])
    return [days[s["Design"]] for s in problem.getSolutions()]


@solves("DI-10")
def _(item):
    hours = {row[0]: int(row[1]) for row in table(item)}
    needs = {row[0]: set(re.findall("[A-Z]", row[2])) for row in table(item)}
    best = sum(hours.values())

    def search(finish, free):
        """Try every job order and every choice of cook, starting each job as early as it can."""
        nonlocal best
        if len(finish) == len(hours):
            best = min(best, max(finish.values()))
            return
        for job in hours.keys() - finish.keys():
            if needs[job] <= finish.keys():
                ready = max((finish[n] for n in needs[job]), default=0)
                for cook in (0, 1):
                    end = max(free[cook], ready) + hours[job]
                    if end < best:
                        search(finish | {job: end}, (end, free[1]) if cook == 0 else (free[0], end))

    search({}, (0, 0))
    return [Fraction(best)]


@solves("DI-11")
def _(item):
    roads = {frozenset(row[0].split("-")): int(row[1]) for row in table(item)}
    lengths = []
    for stops in range(5):
        for middle in permutations("PQRS", stops):
            route = ["D", *middle, "M"]
            steps = [frozenset(pair) for pair in pairwise(route)]
            if all(step in roads for step in steps):
                lengths.append(sum(roads[step] for step in steps))
    return [Fraction(min(lengths))]


@solves("DI-12")
def _(item):
    roads = {row[0]: row[1].split(", ") for row in table(item)}

    def routes(path):
        if path[-1] == "T":
            return [path]
        return [r for town in roads[path[-1]] for r in routes([*path, town])]

    return [Fraction(sum(("M" in r) != ("N" in r) for r in routes(["S"])))]


def test_every_item_has_a_solver():
    assert [i.reference_id for i in SECTIONS["QUANT"]] == [f"QA-{n:02}" for n in range(1, 13)]
    assert [i.reference_id for i in SECTIONS["DILR"]] == [f"DI-{n:02}" for n in range(1, 13)]
    assert set(SOLVERS) == {i.reference_id for i in ITEMS}


@pytest.mark.parametrize("item", ITEMS, ids=lambda i: i.reference_id)
def test_exactly_one_option_is_correct_and_it_is_the_key(item):
    assert correct_options(item, SOLVERS[item.reference_id](item)) == {item.correct_option}


def test_checker_rejects_wrong_numbers_and_undetermined_sets():
    by_id = {i.reference_id: i for i in ITEMS}
    item = by_id["DI-11"]
    shorter = item.passage_or_set_context.replace("| D-P | 6 |", "| D-P | 2 |")
    changed = item.model_copy(update={"passage_or_set_context": shorter})
    assert correct_options(changed, SOLVERS["DI-11"](changed)) == set()

    assert correct_options(by_id["QA-01"], [Fraction(1200), Fraction(1680)]) == set()
    with pytest.raises(AssertionError):
        correct_options(by_id["QA-01"], [])


@pytest.mark.parametrize("section", SECTIONS)
def test_distribution(section):
    items = SECTIONS[section]
    assert {i.section for i in items} == {section}
    assert Counter(i.topic for i in items) == dict.fromkeys(TOPICS[section], 2)
    assert len({(i.topic, i.difficulty) for i in items}) == 12
    assert Counter(i.difficulty for i in items) == dict.fromkeys(DIFFICULTIES, 4)
    assert Counter(i.correct_option for i in items) == dict.fromkeys(OPTION_KEYS, 3)


@pytest.mark.parametrize("section", SECTIONS)
def test_harder_items_take_more_steps(section):
    steps = {
        d: [i.expected_steps for i in SECTIONS[section] if i.difficulty == d]
        for d in DIFFICULTIES
    }
    assert max(steps["Easy"]) < min(steps["Medium"])
    assert max(steps["Medium"]) < min(steps["Hard"])


@pytest.mark.parametrize("item", ITEMS, ids=lambda i: i.reference_id)
def test_item_metadata(item):
    assert item.source == "original"
    assert item.trap_type not in VARC_ONLY_TRAPS
    assert len({parse_option(item.options.get(k)) for k in OPTION_KEYS}) == 4
    assert bool(item.passage_or_set_context) == (item.section == "DILR")
