import dataclasses
import hashlib
import json
import re
from pathlib import Path

import numpy as np
import pytest
from langchain_core.embeddings import Embeddings

from src.config import Settings
from src.retrieval.corpus import CorpusError, load_blueprints, load_references
from src.retrieval.index import Retriever
from src.schemas import Slot


class FakeEmbeddings(Embeddings):
    """Hashed bag of words. Deterministic, needs no download."""

    def _vector(self, text: str) -> list[float]:
        vec = np.zeros(128)
        for word in re.findall(r"[a-z]+", text.lower()):
            vec[int(hashlib.md5(word.encode()).hexdigest(), 16) % 128] += 1.0
        norm = np.linalg.norm(vec)
        return (vec / norm if norm else vec).tolist()

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return [self._vector(t) for t in texts]

    def embed_query(self, text: str) -> list[float]:
        return self._vector(text)


def ref(rid: str, section: str, topic: str, difficulty: str, stem: str, context: str | None = None):
    return {
        "reference_id": rid,
        "section": section,
        "topic": topic,
        "difficulty": difficulty,
        "expected_steps": 2,
        "trap_type": "PARTIAL_SOLUTION",
        "stem": stem,
        "passage_or_set_context": context,
        "options": {"A": "1", "B": "2", "C": "3", "D": "4"},
        "correct_option": "A",
        "solution": "x",
        "source": "original",
    }


def blueprint(bid: str, section: str, topic: str, description: str):
    return {
        "blueprint_id": bid,
        "section": section,
        "topic": topic,
        "description": description,
        "difficulty_guidance": {"Easy": "one step", "Medium": "two steps", "Hard": "three steps"},
        "common_traps": ["PARTIAL_SOLUTION"],
    }


REFERENCES = [
    ref(
        "Q1",
        "QUANT",
        "Percentages",
        "Easy",
        "A shirt price rises by a percentage, find the new price",
    ),
    ref("Q2", "QUANT", "Percentages", "Hard", "Successive percentage change on a population"),
    ref("Q3", "QUANT", "Trains", "Medium", "Two trains cross a platform at a given speed"),
    ref(
        "V1",
        "VARC",
        "Main idea",
        "Easy",
        "Which best states the main idea",
        "A passage about rivers.",
    ),
    ref(
        "D1", "DILR", "Seating", "Easy", "Who sits next to the teacher", "Five people sit in a row."
    ),
]
BLUEPRINTS = [
    blueprint("B-Q-PCT", "QUANT", "Percentages", "Percentage change, profit and discount"),
    blueprint("B-Q-TRN", "QUANT", "Trains", "Relative speed and length problems with trains"),
    blueprint("B-V-MAIN", "VARC", "Main idea", "Identify the central claim of a passage"),
    blueprint("B-D-SEAT", "DILR", "Seating", "Linear and circular seating arrangements"),
]


def write_jsonl(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")


@pytest.fixture
def settings(tmp_path: Path) -> Settings:
    write_jsonl(tmp_path / "seed" / "all.jsonl", REFERENCES)
    write_jsonl(tmp_path / "blueprints.jsonl", BLUEPRINTS)
    return dataclasses.replace(
        Settings(),
        seed_dir=tmp_path / "seed",
        blueprints_path=tmp_path / "blueprints.jsonl",
        chroma_dir=tmp_path / "chroma",
        top_k_references=3,
    )


def slot(section: str, topic: str, difficulty: str) -> Slot:
    return Slot(
        question_id="S1",
        section=section,
        topic=topic,
        target_difficulty=difficulty,
        trap_type="PARTIAL_SOLUTION",
    )


def test_retrieval_filters_by_section_and_matches_topic(settings):
    got = Retriever(settings, FakeEmbeddings()).retrieve(slot("QUANT", "Trains", "Medium"))
    assert got.blueprint.blueprint_id == "B-Q-TRN"
    assert {r.section for r in got.references} == {"QUANT"}
    assert got.references[0].reference_id == "Q3"
    assert len(got.scores) == len(got.references)


def test_the_named_topic_wins_over_a_more_similar_item(settings):
    lure = "Topic Trains difficulty Medium typical error PARTIAL_SOLUTION question"
    write_jsonl(
        settings.seed_dir / "lure.jsonl",
        [ref(f"QL{i}", "QUANT", "Percentages", "Medium", lure) for i in range(3)],
    )
    write_jsonl(
        settings.blueprints_path,
        [*BLUEPRINTS, blueprint("B-Q-LURE", "QUANT", "Lure", lure)],
    )
    got = Retriever(settings, FakeEmbeddings()).retrieve(slot("QUANT", "Trains", "Medium"))
    assert got.blueprint.blueprint_id == "B-Q-TRN"
    assert "Q3" in [r.reference_id for r in got.references]


def test_same_difficulty_references_come_first(settings):
    got = Retriever(settings, FakeEmbeddings()).retrieve(slot("QUANT", "Percentages", "Hard"))
    assert got.references[0].reference_id == "Q2"
    got = Retriever(settings, FakeEmbeddings()).retrieve(slot("QUANT", "Percentages", "Easy"))
    assert got.references[0].reference_id == "Q1"


def test_top_k_limits_references_and_small_sections_return_what_exists(settings):
    retriever = Retriever(dataclasses.replace(settings, top_k_references=2), FakeEmbeddings())
    assert len(retriever.retrieve(slot("QUANT", "Percentages", "Easy")).references) == 2
    assert len(retriever.retrieve(slot("VARC", "Main idea", "Easy")).references) == 1


def test_retrieval_is_deterministic(settings):
    s = slot("QUANT", "Percentages", "Medium")
    first = Retriever(settings, FakeEmbeddings()).retrieve(s)
    second = Retriever(settings, FakeEmbeddings()).retrieve(s)
    assert first == second


def test_index_is_built_once_then_reused(settings):
    assert Retriever(settings, FakeEmbeddings()).rebuilt is True
    assert Retriever(settings, FakeEmbeddings()).rebuilt is False


def test_index_rebuilds_when_the_corpus_changes(settings):
    Retriever(settings, FakeEmbeddings())
    changed = REFERENCES + [ref("Q4", "QUANT", "Averages", "Easy", "Mean of five numbers")]
    write_jsonl(settings.seed_dir / "all.jsonl", changed)
    retriever = Retriever(settings, FakeEmbeddings())
    assert retriever.rebuilt is True
    found = retriever.search_references("Averages mean of numbers", "QUANT", 1)
    assert found[0][0].reference_id == "Q4"


def test_malformed_line_reports_file_and_line(settings):
    path = settings.seed_dir / "bad.jsonl"
    bad = dict(REFERENCES[0], reference_id="Q9", difficulty="Impossible")
    path.write_text(
        json.dumps(REFERENCES[0] | {"reference_id": "Q8"}) + "\n" + json.dumps(bad) + "\n",
        encoding="utf-8",
    )
    with pytest.raises(CorpusError) as err:
        load_references(settings)
    assert "bad.jsonl:2" in str(err.value)


def test_duplicate_ids_are_rejected(settings):
    write_jsonl(settings.seed_dir / "all.jsonl", REFERENCES + [REFERENCES[0]])
    with pytest.raises(CorpusError, match="duplicate reference_id"):
        load_references(settings)


def test_blueprints_load(settings):
    assert len(load_blueprints(settings)) == len(BLUEPRINTS)


def test_public_dataset_parsers_normalise_to_one_layout():
    from src.retrieval.load_public import parse_logiqa, parse_mathqa, parse_race_rows

    logiqa = "\nb\nSome passage.\nWhich follows?\nA.one\nB.two\nC.three\nD.four\n\nc\nP2.\nQ2?\nA.a\nB.b\nC.c\nD.d\n"
    items = parse_logiqa(logiqa, 10)
    assert [i.answer for i in items] == ["B", "C"]
    assert (
        items[0].options == ["one", "two", "three", "four"] and items[0].context == "Some passage."
    )

    mathqa = json.dumps(
        [
            {
                "Problem": "What is 2+2?",
                "options": "a ) 3 , b ) 4 , c ) 5 , d ) 6 , e ) none",
                "correct": "b",
                "Rationale": "add",
                "category": "general",
            }
        ]
    ).encode()
    item = parse_mathqa(mathqa, 10)[0]
    assert item.options == ["3", "4", "5", "6", "none"] and item.answer == "B"

    race = [
        {
            "row_idx": 7,
            "row": {
                "example_id": "h1.txt",
                "article": "Text.",
                "answer": "C",
                "question": "Why?",
                "options": ["w", "x", "y", "z"],
            },
        }
    ]
    assert parse_race_rows(race)[0].dataset == "race"
