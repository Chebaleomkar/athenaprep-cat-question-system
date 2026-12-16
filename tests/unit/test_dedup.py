import dataclasses
import hashlib
import re

import numpy as np
import pytest
from langchain_core.embeddings import Embeddings

from src.config import Settings
from src.llm.client import LLMError
from src.schemas import BlindQuestion, FailureCode, Options, ReferenceItem, StageStatus
from src.validator.dedup import CHUNK_CHARS, DedupIndex, abstract_template, chunk_text


class FakeEmbeddings(Embeddings):
    """Hashed bag of words. Deterministic, needs no download."""

    def _vector(self, text: str) -> list[float]:
        vec = np.zeros(256)
        for word in re.findall(r"[a-z\[\]]+", text.lower()):
            vec[int(hashlib.md5(word.encode()).hexdigest(), 16) % 256] += 1.0
        norm = np.linalg.norm(vec)
        return (vec / norm if norm else vec).tolist()

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return [self._vector(t) for t in texts]

    def embed_query(self, text: str) -> list[float]:
        return self._vector(text)


class Judge:
    """Gives one fixed verdict and remembers what it was shown."""

    def __init__(self, same: bool | None):
        self.same, self.prompts = same, []

    def structured(self, *, model, system, user, schema, sample=0):
        self.prompts.append(user)
        if self.same is None:
            raise LLMError("no reply")
        return schema(reason="because", same_problem=self.same)


SAME = Judge(True)


def options(*values: str) -> Options:
    return Options(A=values[0], B=values[1], C=values[2], D=values[3])


def blind(section, stem, opts, context=None) -> BlindQuestion:
    return BlindQuestion(section=section, stem=stem, passage_or_set_context=context, options=opts)


def reference(rid: str, q: BlindQuestion) -> ReferenceItem:
    return ReferenceItem(
        reference_id=rid,
        section=q.section,
        topic="t",
        difficulty="Easy",
        expected_steps=1,
        trap_type="PARTIAL_SOLUTION",
        stem=q.stem,
        passage_or_set_context=q.passage_or_set_context,
        options=q.options,
        correct_option="A",
        solution="s",
        source="original",
    )


PROFIT = blind(
    "QUANT",
    "Ravi buys a book for Rs. 200 and sells it at a profit of 25 percent. What is the selling price?",
    options("Rs. 220", "Rs. 240", "Rs. 250", "Rs. 275"),
)
TRAIN = blind(
    "QUANT",
    "A train 150 metres long crosses a pole in 15 seconds. What is its speed in km/h?",
    options("30", "36", "42", "54"),
)
GENERIC_STEM = "Which of the following best captures the main idea of the passage?"
RIVER_OPTIONS = options(
    "Rivers shape settlements", "Floods are avoidable", "Cities ignore water", "Dams always help"
)
RIVERS = blind(
    "VARC",
    GENERIC_STEM,
    RIVER_OPTIONS,
    "Rivers have shaped human settlement for millennia. Early farmers settled on flood plains "
    "because the silt renewed the soil every year. Trade followed the water.",
)
SPACE = blind(
    "VARC",
    GENERIC_STEM,
    RIVER_OPTIONS,
    "Telescopes in orbit avoid the blurring caused by the atmosphere. Engineers must still "
    "correct for tiny vibrations. The resulting images changed how astronomers date the universe.",
)


@pytest.fixture
def index() -> DedupIndex:
    settings = dataclasses.replace(Settings())
    return DedupIndex(
        settings, FakeEmbeddings(), [reference("R-PROFIT", PROFIT), reference("R-RIVERS", RIVERS)]
    )


def test_identical_text_is_a_text_duplicate(index):
    result = index.check(SAME, PROFIT)
    assert result.status is StageStatus.FAIL
    assert FailureCode.DUPLICATE_TEXT in result.codes
    assert "R-PROFIT" in result.evidence
    assert result.metrics["text_score"] == pytest.approx(1.0)


def test_changed_numbers_and_names_are_a_structure_duplicate(index):
    clone = blind(
        "QUANT",
        "Meena buys a pen for Rs. 450 and sells it at a profit of 40 percent. What is the selling price?",
        options("Rs. 600", "Rs. 630", "Rs. 650", "Rs. 700"),
    )
    result = index.check(SAME, clone)
    assert result.status is StageStatus.FAIL
    assert FailureCode.DUPLICATE_STRUCTURE in result.codes
    assert "R-PROFIT" in result.evidence


def test_different_question_passes_with_both_scores_reported(index):
    result = index.check(SAME, TRAIN)
    assert result.status is StageStatus.PASS
    assert result.codes == []
    assert set(result.metrics) == {"text_score", "structure_score"}


def test_generic_stem_on_a_different_passage_is_not_a_duplicate(index):
    result = index.check(SAME, SPACE)
    assert result.status is StageStatus.PASS
    assert result.metrics["text_score"] < 0.9


def test_same_passage_and_stem_is_a_duplicate(index):
    assert index.check(SAME, RIVERS).status is StageStatus.FAIL


def test_exclude_ids_skips_the_item_itself(index):
    assert index.check(SAME, PROFIT, exclude_ids=frozenset({"R-PROFIT"})).status is StageStatus.PASS


def test_accepted_questions_become_comparison_targets(index):
    assert index.check(SAME, TRAIN).status is StageStatus.PASS
    index.add("ACCEPTED-1", TRAIN)
    result = index.check(SAME, TRAIN)
    assert result.status is StageStatus.FAIL
    assert "ACCEPTED-1" in result.evidence


def test_other_sections_are_not_compared(index):
    as_dilr = blind("DILR", PROFIT.stem, PROFIT.options, "Five people sit in a row.")
    assert index.check(SAME, as_dilr).status is StageStatus.PASS


def test_template_replaces_numbers_money_units_and_names():
    out = abstract_template(
        "Ravi pays Rs. 1,200 for 5 kg of rice at 12.5 km/h. Then Meena walks 20 metres."
    )
    assert "1,200" not in out and "ravi" not in out and "meena" not in out
    assert "[money]" in out and "[name]" in out and "[num] [unit]" in out


def test_template_is_the_same_for_a_number_swap():
    a = abstract_template("Amit drives 120 km in 3 hours. Find his speed.")
    b = abstract_template("Kavita drives 450 km in 9 hours. Find his speed.")
    assert a == b


def test_long_passages_are_chunked_inside_the_limit():
    sentence = "The committee reviewed the proposal in detail. "
    chunks = chunk_text(sentence * 200)
    assert len(chunks) > 1
    assert all(len(c) <= CHUNK_CHARS for c in chunks)
    assert chunk_text("x" * (CHUNK_CHARS * 2 + 5))[0] == "x" * CHUNK_CHARS


def test_a_shared_chunk_of_a_long_passage_is_found():
    filler = "Unrelated filler about quarterly budgets and committee minutes. " * 40
    shared = "The glacier retreated four kilometres between 1950 and 2000."
    long_a = blind("VARC", GENERIC_STEM, RIVER_OPTIONS, filler + shared)
    long_b = blind("VARC", GENERIC_STEM, RIVER_OPTIONS, shared)
    idx = DedupIndex(Settings(), FakeEmbeddings(), [reference("LONG", long_a)])
    assert idx.nearest(long_b)[0].text > 0.5


def test_same_passage_and_stem_is_a_duplicate_whatever_the_options(index):
    new_options = options("12%", "15%", "18%", "36%")
    copy = blind("VARC", GENERIC_STEM, new_options, RIVERS.passage_or_set_context)
    result = index.check(SAME, copy)
    assert result.status is StageStatus.FAIL
    assert "R-RIVERS" in result.evidence


def test_a_suspect_the_judge_clears_passes_with_the_reason(index):
    judge = Judge(False)
    result = index.check(judge, PROFIT)
    assert result.status is StageStatus.PASS
    assert "R-PROFIT" in result.evidence and "because" in result.evidence
    assert len(judge.prompts) == 1


def test_dissimilar_questions_never_reach_the_judge(index):
    judge = Judge(True)
    assert index.check(judge, TRAIN).status is StageStatus.PASS
    assert judge.prompts == []


def test_a_failed_comparison_is_an_error_not_a_pass(index):
    assert index.check(Judge(None), PROFIT).status is StageStatus.ERROR
