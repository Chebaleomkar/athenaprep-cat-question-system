"""Runs the real pipeline, index, sandbox and exporters with a scripted model."""

import csv
import dataclasses
import json
import re
import zlib

import numpy as np
import pytest
from langchain_core.embeddings import Embeddings

from src.config import Settings
from src.export import export_results
from src.generator.generate import key_position
from src.llm.client import LLMError, LLMUnavailable
from src.pipeline import run_slot
from src.retrieval.corpus import load_references
from src.retrieval.index import Retriever
from src.schemas import OPTION_KEYS, ExplanationScore, QuestionDraft, Slot
from src.validator.dedup import DedupIndex

SLOT = Slot(
    question_id="T1",
    section="QUANT",
    topic="Percentages and Profit-Loss",
    target_difficulty="Easy",
    trap_type="WRONG_BASE",
)
STEM = "A kite-maker dyes 36 of her 240 paper squares crimson. What percentage is crimson?"


class HashEmbeddings(Embeddings):
    """Bag-of-words vectors: shared words give high similarity, with no model download."""

    def embed_documents(self, texts):
        rows = []
        for text in texts:
            vector = np.full(512, 1e-6)
            for word in re.findall(r"\w+", text.lower()):
                vector[zlib.crc32(word.encode()) % 512] += 1
            rows.append((vector / np.linalg.norm(vector)).tolist())
        return rows

    def embed_query(self, text):
        return self.embed_documents([text])[0]


KEY = key_position(SLOT)
OTHER = next(k for k in OPTION_KEYS if k != KEY)


def options_with(answer, at, others=("12%", "18%", "36%")):
    rest = iter(others)
    return {k: answer if k == at else next(rest) for k in OPTION_KEYS}


def make_draft(answer_at=KEY, stem=STEM, options=None):
    """The key is always the position the slot asks for, so `answer_at=OTHER` makes it wrong."""
    key, options = KEY, options or options_with("15%", answer_at)
    return QuestionDraft.model_validate(
        {
            "stem": stem,
            "options": options,
            "correct_option": key,
            "step_by_step_solution": ["36 / 240 = 0.15", "So the answer is 15%."],
            "option_by_option_distractor_analysis": [
                {"option": o, "error_type": "WRONG_BASE", "explanation": "Uses the wrong base"}
                for o in OPTION_KEYS
                if o != key
            ],
            "solving_time_seconds": 45,
        }
    )


def stem_of(text):
    return text.split("Question:")[1].split("Options:")[0].strip()


class ScriptedLLM:
    """Returns the queued drafts and always solves the question correctly."""

    def __init__(self, drafts, answer="15%"):
        self.drafts = list(drafts)
        self.answer = answer
        self.generator_prompts = []

    def letter_in(self, user):
        """The options arrive shuffled, so the answer is found by its value."""
        return re.search(rf"\b([A-D])\W+{re.escape(self.answer)}\s*$", user, re.MULTILINE).group(1)

    def structured(self, *, model, system, user, schema, sample=0):
        if schema is QuestionDraft:
            self.generator_prompts.append(user)
            item = self.drafts.pop(0)
            if isinstance(item, Exception):
                raise item
            return item
        if schema is ExplanationScore:
            return ExplanationScore(
                correctness=4,
                completeness=4,
                clarity=4,
                distractor_accuracy=4,
                teaching_value=4,
                comment="",
            )
        if "same_problem" in schema.model_fields:
            first, second = user.split("Question B")
            same = stem_of(first) == stem_of(second)
            return schema.model_validate({"reason": "r", "same_problem": same})
        if "percent_correct" in schema.model_fields:
            return schema.model_validate(
                {"reason": "r", "percent_correct": 95, "difficulty": "Easy"}
            )
        if "code" in schema.model_fields:
            valid = json.dumps({"solution_count": 1, "valid_options": [self.letter_in(user)]})
            code = f"print({valid!r})"
            return schema.model_validate({"plan": "compute", "code": code})
        letter = self.letter_in(user)
        return schema.model_validate(
            {
                "chosen": letter,
                "option_probabilities": {k: 0.97 if k == letter else 0.01 for k in OPTION_KEYS},
                "other_defensible_options": [],
                "steps": [
                    {"text": "36/240", "concept": "percentage", "depends_on": []},
                    {"text": "15%", "concept": "percentage", "depends_on": [0]},
                ],
                "evidence_quotes": [],
            }
        )


@pytest.fixture
def world(tmp_path):
    settings = dataclasses.replace(
        Settings(), chroma_dir=tmp_path / "chroma", outputs_dir=tmp_path / "out"
    )
    embeddings = HashEmbeddings()
    references = load_references(settings)
    retrieved = Retriever(settings, embeddings).retrieve(SLOT)

    def run(llm):
        return run_slot(llm, settings, retrieved, DedupIndex(settings, embeddings, references), SLOT)

    return settings, references, run


def test_sound_question_is_approved_first_time(world):
    _, _, run = world
    result = run(ScriptedLLM([make_draft()]))
    assert result.decision.status.value == "AUTO_APPROVE", result.decision.reason
    assert len(result.attempts) == 1
    assert len(result.question.retrieved_reference_ids) == 4


def test_wrong_key_is_caught_and_feedback_fixes_it(world):
    _, _, run = world
    llm = ScriptedLLM([make_draft(answer_at=OTHER), make_draft()])
    result = run(llm)
    assert [len(a.stages) for a in result.attempts] == [4, 4]
    assert "WRONG_KEY" in llm.generator_prompts[1]
    assert "WRONG_KEY" not in llm.generator_prompts[0]
    assert result.decision.status.value == "AUTO_APPROVE", result.decision.reason


def test_wrong_key_on_every_attempt_is_rejected(world):
    _, _, run = world
    result = run(ScriptedLLM([make_draft(answer_at=OTHER)] * 3))
    assert len(result.attempts) == 3
    assert result.decision.status.value == "AUTO_REJECT"


def test_copy_of_a_seed_question_is_rejected(world):
    _, references, run = world
    seed = next(r for r in references if r.section == "QUANT")
    answer = seed.options.get(seed.correct_option)
    others = [v for k, v in seed.options.model_dump().items() if k != seed.correct_option]
    draft = make_draft(stem=seed.stem, options=options_with(answer, KEY, others))
    result = run(ScriptedLLM([draft] * 3, answer))
    codes = {c.value for c in result.attempts[-1].stages[2].codes}
    assert codes & {"DUPLICATE_TEXT", "DUPLICATE_STRUCTURE"}
    assert result.decision.status.value == "AUTO_REJECT"


def test_failed_generation_is_recorded_and_retried(world):
    _, _, run = world
    result = run(ScriptedLLM([LLMError("bad json"), make_draft()]))
    assert result.attempts[0].generation_error == "bad json"
    assert result.decision.status.value == "AUTO_APPROVE", result.decision.reason


def test_unavailable_model_stops_the_run(world):
    _, _, run = world
    with pytest.raises(LLMUnavailable):
        run(ScriptedLLM([LLMUnavailable("no login")]))


def test_exports_are_complete(world):
    settings, _, run = world
    export_results(settings, [run(ScriptedLLM([make_draft(answer_at=OTHER), make_draft()]))])
    out = settings.outputs_dir
    questions = json.loads((out / "questions.json").read_text(encoding="utf-8"))
    assert questions[0]["options"][KEY] == "15%"
    assert questions[0]["triage_status"] == "AUTO_APPROVE"
    assert len((out / "attempts.jsonl").read_text(encoding="utf-8").splitlines()) == 2
    with (out / "sme_review_queue.csv").open(encoding="utf-8-sig") as handle:
        assert next(csv.DictReader(handle))["queue"] == "AUDIT"
