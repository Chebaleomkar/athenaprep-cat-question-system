"""Reading numbers out of option and solution text, so that "₹1,20,000" equals "1.2 lakh"."""

from __future__ import annotations

import re
from fractions import Fraction

_LATEX_FRACTION = re.compile(r"\\[dt]?frac\{(\d+)\}\{(\d+)\}")
_NUMBER = re.compile(
    r"(?<![\d.])(?P<num>\d{1,3}(?:,\d{2,3})*,\d{3}(?!\d)(?:\.\d+)?|\d+(?:\.\d+)?|\.\d+)"
    r"(?:\s*/\s*(?P<den>\d+(?:\.\d+)?))?"
    r"(?:\s*(?P<scale>thousand|lakhs?|lacs?|million|crores?)\b)?",
    re.IGNORECASE,
)
_CURRENCY = re.compile(r"₹|\bRs\.?|\bINR\b", re.IGNORECASE)
_SCALES = {
    "thousand": 10**3,
    "lakh": 10**5,
    "lac": 10**5,
    "million": 10**6,
    "crore": 10**7,
}


def _clean(text: str) -> str:
    text = _LATEX_FRACTION.sub(r"\1/\2", text).replace("−", "-")
    return _CURRENCY.sub("", text)


def _tokens(text: str) -> list[tuple[Fraction, int, int]]:
    """(value, start, end) for each number in text that `_clean` has already processed."""
    found = []
    for m in _NUMBER.finditer(text):
        value = Fraction(m["num"].replace(",", ""))
        if m["den"] and Fraction(m["den"]) != 0:
            value /= Fraction(m["den"])
        if m["scale"]:
            value *= _SCALES[m["scale"].lower().rstrip("s")]
        start = m.start()
        before = text[:start].rstrip()
        # A minus after a digit, letter or bracket is subtraction or a range, not a sign.
        if before.endswith("-") and not re.search(r"[\w)\]]\s*-$", before):
            value, start = -value, len(before) - 1
        found.append((value, start, m.end()))
    return found


def numbers_in(text: str) -> list[Fraction]:
    return [value for value, _, _ in _tokens(_clean(text))]


def quantity(text: str) -> tuple[Fraction, str] | None:
    """(value, unit) when the whole text is one number with an optional unit, else None."""
    text = _clean(text).strip().rstrip(".")
    tokens = _tokens(text)
    if len(tokens) != 1:
        return None
    value, start, end = tokens[0]
    unit = text[end:].strip().casefold()
    if text[:start].strip() or not re.fullmatch(r"[a-z%/. ]*", unit):
        return None
    return value, unit


def same_quantity(a: str, b: str) -> bool:
    """True when two options state one value, even if one of them leaves the unit out."""
    qa, qb = quantity(a), quantity(b)
    if qa is None or qb is None or qa[0] != qb[0]:
        return False
    units = sorted((qa[1], qb[1]))
    # A one- or two-letter suffix may be a variable, as in "5x" against "5".
    return units[0] == units[1] or (units[0] == "" and len(units[1]) > 2)
