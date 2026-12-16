"""Stage 3: duplicate detection against the seed corpus and every accepted question.

Two views of each question are embedded and compared by cosine similarity:
  raw text   catches paraphrases (DUPLICATE_TEXT)
  template   numbers, money, units and names replaced by placeholders by plain code, which
             catches clones that only change the surface values (DUPLICATE_STRUCTURE)
Embeddings alone cannot tell "same problem" from "same topic" on short exam questions, so they
only nominate suspects. A model then compares each suspect pair and decides.
"""

from __future__ import annotations

import logging
import re
from dataclasses import dataclass

import numpy as np
from langchain_core.embeddings import Embeddings

from src.config import Settings
from src.llm.client import LLM, LLMError
from src.schemas import (
    OPTION_KEYS,
    BlindQuestion,
    FailureCode,
    ReferenceItem,
    StageResult,
    StageStatus,
    Strict,
)
from src.validator.programmatic import render_question

log = logging.getLogger(__name__)

# Either view at or above this makes a pair a suspect. It sits below every labelled duplicate
# in eval/dedup_pairs.jsonl (the lowest scores 0.771).
SUSPECT_THRESHOLD = 0.75
MAX_SUSPECTS = 3

# What the embeddings would flag on their own. They now only name the failure code.
# Chosen on the calibration half of eval/dedup_pairs.jsonl for BAAI/bge-small-en-v1.5.
# Re-run `python -m eval.dedup_calibration` after changing the embedding model.
TEXT_THRESHOLD = 0.81
STRUCTURE_THRESHOLD = 0.85

# bge-small reads 512 tokens. 1200 characters is about 300 tokens and leaves room.
CHUNK_CHARS = 1200

_NAMES = frozenset(
    ["aman", "amit", "anil", "anita", "ankit", "anju", "arjun", "asha", "ashok", "ajay", "akash", "bala", "bhavna", "deepa", "dinesh", "divya", "esha", "farah", "fatima", "gita", "gopal", "govind", "hari", "harsh", "hema", "indu", "isha", "jaya", "karan", "kavita", "kamal", "kiran", "krishna", "lalit", "lata", "leela", "madhu", "manoj", "meena", "mira", "mohan", "naveen", "neha", "nikhil", "nisha", "pankaj", "pooja", "prakash", "priya", "radha", "rahul", "rajesh", "ram", "ravi", "rekha", "rita", "rohit", "sachin", "sanjay", "seema", "shyam", "sita", "sunil", "suresh", "tina", "uma", "usha", "varun", "vijay", "vikram", "vinod", "yash", "zoya", "alice", "bob", "carol", "david", "eva", "john", "mary", "peter", "sara", "tom"]
)
_UNITS = (
    "km/h|kmph|km|kms|kilometres|kilometers|metres|meters|cm|mm|miles|mile|kg|kgs|grams|gm|g|"
    "litres|liters|litre|liter|ml|l|hours|hour|hrs|hr|minutes|minute|mins|min|seconds|second|secs|"
    "days|day|weeks|week|months|month|years|year|rupees|rupee|paise|dollars|dollar|cents|"
    "percent|per cent|sq|m"
)
_NUMBER_WORDS = (
    "two|three|four|five|six|seven|eight|nine|ten|eleven|twelve|fifteen|twenty|thirty|forty|"
    "fifty|sixty|seventy|eighty|ninety|hundred|thousand|lakh|crore"
)
_MONEY = re.compile(
    r"(?:rs\.?|inr|₹|\$|€|£|usd)\s*\d[\d,]*(?:\.\d+)?(?:\s*(?:lakh|crore|thousand|million|billion))?",
    re.IGNORECASE,
)
_NUMBER = re.compile(r"\d[\d,]*(?:\.\d+)?")
_NUMBER_WORD = re.compile(rf"\b(?:{_NUMBER_WORDS})\b", re.IGNORECASE)
_UNIT_AFTER_NUMBER = re.compile(rf"\[NUM\]\s*-?\s*(?:{_UNITS})\b", re.IGNORECASE)
_MID_SENTENCE_CAPITAL = re.compile(r"(?<=[a-z0-9,;\]] )[A-Z][a-z]+")
_WORD = re.compile(r"[A-Za-z]+")
_SENTENCE_END = re.compile(r"(?<=[.!?])\s+|\n+")


_JUDGE_SYSTEM = """\
You check a question bank for duplicates. You see two exam questions, A and B. Decide \
whether B is A reworked.

They are the same problem if a student who has just studied the solution of A could answer B \
by repeating the same solution, with only surface changes: new wording, names, numbers, \
units or setting, reordered clues, or different answer options. For a passage question, they \
are the same if the passages make essentially the same argument, or are the same passage, \
and the questions ask the same thing.

They are different problems if B needs a different method, a different chain of reasoning, \
or asks about something else. Sharing a topic, a puzzle type (such as a seating arrangement \
or a route table), a standard formula or a generic question stem does not make them the \
same.

Give a one- or two-sentence reason first, then the verdict."""


class DuplicateVerdict(Strict):
    reason: str
    same_problem: bool


def judge_pair(
    llm: LLM, settings: Settings, a: BlindQuestion, b: BlindQuestion
) -> DuplicateVerdict:
    return llm.structured(
        model=settings.judge_model,
        system=_JUDGE_SYSTEM,
        user=f"Question A\n{render_question(a)}\n\nQuestion B\n{render_question(b)}",
        schema=DuplicateVerdict,
    )


def abstract_template(text: str) -> str:
    """Replace the surface values of a question with placeholders. Plain code, no model."""
    text = _MONEY.sub("[MONEY]", text)
    text = _NUMBER.sub("[NUM]", text)
    text = _NUMBER_WORD.sub("[NUM]", text)
    text = _UNIT_AFTER_NUMBER.sub("[NUM] [UNIT]", text)
    text = _MID_SENTENCE_CAPITAL.sub("[NAME]", text)
    text = _WORD.sub(lambda m: "[NAME]" if m.group(0).lower() in _NAMES else m.group(0), text)
    return re.sub(r"\s+", " ", text).strip().lower()


def chunk_text(text: str, max_chars: int = CHUNK_CHARS) -> list[str]:
    """Split on sentence boundaries into chunks of at most max_chars. Neighbours share a sentence."""
    pieces: list[str] = []
    for sentence in _SENTENCE_END.split(text.strip()):
        sentence = sentence.strip()
        while len(sentence) > max_chars:
            pieces.append(sentence[:max_chars])
            sentence = sentence[max_chars:]
        if sentence:
            pieces.append(sentence)
    chunks: list[str] = []
    current: list[str] = []
    for piece in pieces:
        if current and sum(len(p) + 1 for p in current) + len(piece) > max_chars:
            chunks.append(" ".join(current))
            current = current[-1:] if len(current[-1]) + len(piece) < max_chars else []
        current.append(piece)
    if current:
        chunks.append(" ".join(current))
    return chunks


def _body(question: BlindQuestion) -> str:
    """The text compared next to the passage chunks.

    With a passage, only the stem: a short stem is drowned out when four options are
    embedded with it, so a copy with new options would score low. Without a passage the
    options are part of the question.
    """
    if question.passage_or_set_context:
        return question.stem
    options = "\n".join(f"{k}. {question.options.get(k)}" for k in OPTION_KEYS)
    return f"{question.stem}\n{options}"


@dataclass(frozen=True)
class _Fingerprint:
    section: str
    body: np.ndarray
    chunks: np.ndarray | None
    template_body: np.ndarray
    template_chunks: np.ndarray | None


def _unit(matrix: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(matrix, axis=1, keepdims=True)
    return matrix / np.where(norms == 0, 1.0, norms)


def _fingerprints(embeddings: Embeddings, questions: list[BlindQuestion]) -> list[_Fingerprint]:
    texts: list[str] = []
    layout: list[tuple[int, int]] = []  # first row, number of passage chunks
    for q in questions:
        chunks = chunk_text(q.passage_or_set_context) if q.passage_or_set_context else []
        body = _body(q)
        group = [body, abstract_template(body), *chunks, *(abstract_template(c) for c in chunks)]
        layout.append((len(texts), len(chunks)))
        texts.extend(group)
    vectors = _unit(np.asarray(embeddings.embed_documents(texts), dtype=float))
    prints: list[_Fingerprint] = []
    for q, (start, n) in zip(questions, layout, strict=True):
        rows = vectors[start : start + 2 + 2 * n]
        prints.append(
            _Fingerprint(
                section=q.section,
                body=rows[0],
                template_body=rows[1],
                chunks=rows[2 : 2 + n] if n else None,
                template_chunks=rows[2 + n :] if n else None,
            )
        )
    return prints


def _similarity(
    body_a: np.ndarray, chunks_a: np.ndarray | None, body_b: np.ndarray, chunks_b: np.ndarray | None
) -> float:
    """Cosine similarity of the question body, limited by the best matching passage chunk pair.

    The minimum means a question is a copy only if both its stem and its passage match. Two
    questions with one generic stem on different passages, or different stems on one shared
    passage, are not copies.
    """
    stem = float(body_a @ body_b)
    if chunks_a is None and chunks_b is None:
        return stem
    if chunks_a is None or chunks_b is None:
        return 0.0
    return min(stem, float((chunks_a @ chunks_b.T).max()))


def pairwise_scores(
    embeddings: Embeddings, pairs: list[tuple[BlindQuestion, BlindQuestion]]
) -> list[tuple[float, float]]:
    """(text score, structure score) for each pair. Used to calibrate the thresholds."""
    prints = _fingerprints(embeddings, [q for pair in pairs for q in pair])
    scores: list[tuple[float, float]] = []
    for a, b in zip(prints[0::2], prints[1::2], strict=True):
        scores.append(
            (
                _similarity(a.body, a.chunks, b.body, b.chunks),
                _similarity(a.template_body, a.template_chunks, b.template_body, b.template_chunks),
            )
        )
    return scores


@dataclass(frozen=True)
class _Suspect:
    item_id: str
    text: float
    structure: float


class DedupIndex:
    def __init__(
        self, settings: Settings, embeddings: Embeddings, references: list[ReferenceItem]
    ) -> None:
        self.settings = settings
        self.embeddings = embeddings
        self._questions = {
            r.reference_id: BlindQuestion(
                section=r.section,
                stem=r.stem,
                passage_or_set_context=r.passage_or_set_context,
                options=r.options,
            )
            for r in references
        }
        prints = _fingerprints(embeddings, list(self._questions.values())) if references else []
        self._prints = dict(zip(self._questions, prints, strict=True))

    def add(self, item_id: str, question: BlindQuestion) -> None:
        self._questions[item_id] = question
        self._prints[item_id] = _fingerprints(self.embeddings, [question])[0]

    def nearest(
        self, question: BlindQuestion, exclude_ids: frozenset[str] = frozenset()
    ) -> list[_Suspect]:
        """Every comparable item, most similar first."""
        mine = _fingerprints(self.embeddings, [question])[0]
        scored = [
            _Suspect(
                item_id,
                _similarity(mine.body, mine.chunks, other.body, other.chunks),
                _similarity(
                    mine.template_body,
                    mine.template_chunks,
                    other.template_body,
                    other.template_chunks,
                ),
            )
            for item_id, other in self._prints.items()
            if item_id not in exclude_ids and other.section == mine.section
        ]
        return sorted(scored, key=lambda s: (-max(s.text, s.structure), s.item_id))

    def check(
        self, llm: LLM, question: BlindQuestion, exclude_ids: frozenset[str] = frozenset()
    ) -> StageResult:
        ranked = self.nearest(question, exclude_ids)
        metrics = {
            "text_score": max((s.text for s in ranked), default=0.0),
            "structure_score": max((s.structure for s in ranked), default=0.0),
        }
        suspects = [s for s in ranked if max(s.text, s.structure) >= SUSPECT_THRESHOLD]
        cleared: list[str] = []
        for suspect in suspects[:MAX_SUSPECTS]:
            scores = f"text {suspect.text:.3f}, template {suspect.structure:.3f}"
            try:
                verdict = judge_pair(
                    llm, self.settings, self._questions[suspect.item_id], question
                )
            except LLMError as error:
                return StageResult(
                    stage=3,
                    status=StageStatus.ERROR,
                    evidence=f"Could not compare with {suspect.item_id} ({scores}): {error}",
                    metrics=metrics,
                )
            if verdict.same_problem:
                codes = [FailureCode.DUPLICATE_TEXT] if suspect.text >= TEXT_THRESHOLD else []
                if suspect.structure >= STRUCTURE_THRESHOLD or not codes:
                    codes.append(FailureCode.DUPLICATE_STRUCTURE)
                return StageResult(
                    stage=3,
                    status=StageStatus.FAIL,
                    codes=codes,
                    # No scores here: this text goes into the retry prompt, and a last-digit
                    # difference on another CPU would miss the saved response in replay mode.
                    evidence=f"Same problem as {suspect.item_id}. {verdict.reason}",
                    metrics=metrics,
                )
            cleared.append(f"{suspect.item_id} ({scores}) is a different problem: {verdict.reason}")
        if not cleared:
            top = ranked[0] if ranked else None
            cleared = [
                f"Nothing similar. Closest is {top.item_id} (text {top.text:.3f}, "
                f"template {top.structure:.3f})."
                if top
                else "Nothing to compare with."
            ]
        return StageResult(
            stage=3, status=StageStatus.PASS, evidence=" ".join(cleared), metrics=metrics
        )
