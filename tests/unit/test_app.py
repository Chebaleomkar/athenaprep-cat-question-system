"""The demo app: what a visitor sees with results, without results, and without a model."""

from __future__ import annotations

import dataclasses
import json
import subprocess
import sys
import threading
import time
from types import SimpleNamespace

import gradio as gr
import pytest

import app
from src.config import Settings
from src.export import export_results
from src.llm.client import LLMUnavailable
from src.pipeline import QuestionResult
from src.schemas import (
    Attempt,
    Blueprint,
    DistractorNote,
    ErrorType,
    FailureCode,
    Options,
    QuestionDraft,
    Retrieved,
    Slot,
    StageResult,
    StageStatus,
    TriageStatus,
)
from src.triage import TriageDecision


def make_result(question_id="Q01", section="QUANT", difficulty="Easy", status="AUTO_APPROVE"):
    draft = QuestionDraft(
        stem="If x<y and x = 3*4*5, what is x?",
        passage_or_set_context=None
        if section == "QUANT"
        else "| Store | Q1 |\n|---|---|\n| North | 200 |",
        options=Options(A="60", B="12", C="20", D="345"),
        correct_option="A",
        step_by_step_solution=["Multiply the numbers.", "Hence, the answer is option A: 60."],
        option_by_option_distractor_analysis=[
            DistractorNote(
                option=k, error_type=ErrorType.PARTIAL_SOLUTION, explanation="Stops early."
            )
            for k in ("B", "C", "D")
        ],
        solving_time_seconds=60,
    )
    failed = StageResult(
        stage=2,
        status=StageStatus.FAIL,
        codes=[FailureCode.AMBIGUOUS],
        evidence="The solvers disagree.",
    )
    passed = [
        StageResult(stage=n, status=StageStatus.PASS, evidence=f"ok {n}") for n in (1, 2, 3, 4)
    ]
    blueprint = Blueprint(
        blueprint_id="B1",
        section=section,
        topic="Number Systems",
        description="",
        difficulty_guidance={},
        common_traps=[ErrorType.OFF_BY_ONE],
    )
    return QuestionResult(
        slot=Slot(
            question_id=question_id,
            section=section,
            topic="Number Systems",
            target_difficulty=difficulty,
            trap_type=ErrorType.OFF_BY_ONE,
        ),
        retrieved=Retrieved(blueprint=blueprint, references=[], scores=[]),
        attempts=[
            Attempt(question_id=question_id, attempt=1, draft=draft, stages=[failed]),
            Attempt(question_id=question_id, attempt=2, draft=draft, stages=passed),
        ],
        explanation=None,
        decision=TriageDecision(TriageStatus(status), "All checks passed"),
    )


@pytest.fixture
def outputs(tmp_path):
    results = [
        make_result("Q01", "QUANT", "Easy", "AUTO_APPROVE"),
        make_result("D01", "DILR", "Hard", "SME_REVIEW_REQUIRED"),
    ]
    export_results(dataclasses.replace(Settings(), outputs_dir=tmp_path), results)
    return tmp_path


def handler(demo: gr.Blocks, name: str):
    return next(f.fn for f in demo.fns.values() if f.fn and f.fn.__name__ == name)


def rate(count, of):
    return {"count": count, "of": of, "rate": count / of if of else None}


def metrics():
    attempt = {
        "passed_all_stages": rate(1, 2),
        "key_confirmed_by_program": rate(0, 0),
        "key_chosen_by_all_blind_solvers": rate(2, 2),
        "ambiguous": rate(0, 2),
        "duplicates": rate(0, 2),
    }
    levels = ("Easy", "Medium", "Hard")
    overall = {"overall": {"precision_at_3": 0.5, "recall_at_3": 0.7, "mrr": 0.9}}
    return {
        "benchmark": {
            "questions": 2,
            "first_attempt": attempt,
            "after_retries": attempt,
            "triage_by_section": {"QUANT": {"AUTO_APPROVE": 2}, "VARC": {}, "DILR": {}},
            "difficulty_agreement": rate(2, 2),
            "difficulty_target_by_measured": {t: dict.fromkeys(levels, 0) for t in levels},
            "explanation": {"mean_overall": None, "scored": 0},
        },
        "defects": {
            "by_defect": {"wrong_key": rate(3, 4)},
            "caught_with_expected_code": rate(3, 4),
            "false_alarms_on_controls": rate(1, 12),
        },
        "retrieval": {"queries": 18, "systems": {"dense": overall, "keyword": overall}},
        "expert_panel": None,
        "usage": {"models": {"model-a": 3, "model-b": 5}},
    }


def test_browse_filters_and_keeps_the_answer_out_of_the_question(outputs):
    demo = app.build_app(outputs, app.DailyLimit(5, 5))
    picker, note = handler(demo, "pick")("DILR", app.ANY, app.ANY)
    assert [value for _, value in picker["choices"]] == ["D01"]
    assert note == "Showing 1 of 2 questions."

    question, hidden, reveal = handler(demo, "show")("D01")
    assert "| North | 200 |" in question
    assert "Answer: A" not in question and "Hence" not in question
    assert "Answer: A" in hidden and "Needs human review" in hidden
    assert "The solvers disagree." in hidden and "ok 4" in hidden
    assert reveal["open"] is False


def test_question_text_is_shown_literally():
    text = app.question_markdown(make_result().attempts[-1].draft)
    assert r"x&lt;y and x = 3\*4\*5" in text


def test_missing_files_are_reported(tmp_path):
    demo = app.build_app(tmp_path, app.DailyLimit(5, 5))
    _, note = handler(demo, "pick")(app.ANY, app.ANY, app.ANY)
    assert "questions.json` does not exist yet" in note
    assert "metrics.json` does not exist yet" in app.evaluation_markdown(tmp_path)


def test_evaluation_shows_counts_and_handles_empty_groups(tmp_path):
    (tmp_path / "metrics.json").write_text(json.dumps(metrics()), encoding="utf-8")
    text = app.evaluation_markdown(tmp_path)
    assert "3 of 4 (75%)" in text and "1 of 12 (8%)" in text
    assert "no cases" in text
    assert "model-a, model-b" in text
    assert "AI expert review" not in text


def test_evaluation_shows_the_ai_expert_review(tmp_path):
    panel = {
        "reviewed": 2,
        "planted_defects_caught": rate(5, 6),
        "key_correct": rate(2, 2),
        "ambiguous": rate(0, 2),
        "difficulty_matches_target": rate(1, 2),
        "approved_and_sound": rate(1, 1),
    }
    saved = json.dumps(metrics() | {"expert_panel": panel})
    (tmp_path / "metrics.json").write_text(saved, encoding="utf-8")
    text = app.evaluation_markdown(tmp_path)
    assert "AI expert review" in text and "not human experts" in text
    assert "5 of 6 (83%)" in text


def visitor(address="1.1.1.1"):
    return SimpleNamespace(headers={"x-forwarded-for": f"{address}, 10.0.0.1"}, client=None)


def start(demo, address="1.1.1.1"):
    """Runs the Generate handler to its end and returns everything it showed."""
    return list(handler(demo, "generate")("QUANT", "Number Systems", "Easy", visitor(address)))


def test_generate_shows_progress_then_every_attempt_and_the_decision(tmp_path, monkeypatch):
    def run(section, topic, difficulty, report):
        report(app.WRITING)
        time.sleep(1)
        return make_result()

    monkeypatch.setattr(app, "run_generation", run)
    updates = start(app.build_app(tmp_path, app.DailyLimit(5, 5)))
    assert any(app.WRITING in update[0] for update in updates[:-1])
    decision, question, checks, answer, _ = updates[-1]
    assert "Approved" in decision
    assert "Attempt 1 of 2" in checks and "Attempt 2 of 2" in checks
    assert checks.count("Show the question this attempt wrote") == 1
    assert "Answer: A" in answer and "Answer: A" not in question


def test_progress_lists_parallel_calls_once_for_each_draft():
    calls = [
        "QuestionDraft",
        "BlindSolve",
        "SolverProgram",
        "BlindSolve",
        "QuestionDraft",
        "BlindSolve",
    ]
    text = app.progress_markdown([app.CALL_LABELS[c] for c in calls], 75)
    assert "1:15" in text
    assert text.count(app.WRITING) == 2
    assert text.count(app.CALL_LABELS["BlindSolve"]) == 2
    assert text.count(app.CALL_LABELS["SolverProgram"]) == 1


def test_visitor_and_total_limits(tmp_path, monkeypatch):
    monkeypatch.setattr(app, "run_generation", lambda *_: make_result())
    demo = app.build_app(tmp_path, app.DailyLimit(total=2, per_visitor=1))
    start(demo, "1.1.1.1")
    with pytest.raises(gr.Error, match="each visitor gets 1"):
        start(demo, "1.1.1.1")
    start(demo, "2.2.2.2")
    with pytest.raises(gr.Error, match="allows 2 runs a day in total"):
        start(demo, "3.3.3.3")


@pytest.mark.parametrize(
    ("error", "shown"),
    [
        (
            "Groq daily rate limit for m. Retry after 900s (about 2026-12-17 14:05 UTC). org_secret",
            "Try again after 2026-12-17 14:05 UTC",
        ),
        (
            "Groq per-minute, still limited after waiting rate limit for m. org_secret",
            "few minutes",
        ),
        ("AuthenticationError: org_secret", "not available right now"),
    ],
)
def test_unavailable_model_is_explained_without_leaking_account_details(
    tmp_path, monkeypatch, error, shown
):
    def unavailable(*_):
        raise LLMUnavailable(error)

    monkeypatch.setattr(app, "run_generation", unavailable)
    last = start(app.build_app(tmp_path, app.DailyLimit(5, 5)))[-1][0]
    assert shown in last and "Browse tab" in last
    assert "org_secret" not in last


def test_second_run_is_refused_until_the_first_ends_even_if_its_visitor_leaves(
    tmp_path, monkeypatch
):
    finish = threading.Event()

    def run(*_):
        finish.wait(10)
        return make_result()

    monkeypatch.setattr(app, "run_generation", run)
    demo = app.build_app(tmp_path, app.DailyLimit(total=2, per_visitor=2))
    generate = handler(demo, "generate")
    first = generate("QUANT", "Number Systems", "Easy", visitor("1.1.1.1"))
    next(first)
    first.close()
    with pytest.raises(gr.Error, match="Another question is being written"):
        start(demo, "2.2.2.2")
    finish.set()
    time.sleep(0.5)
    # The refused click did not use up the second of the two daily runs.
    assert "Approved" in start(demo, "2.2.2.2")[-1][0]


def test_unfinished_check_is_explained_without_raw_error_text():
    failed = StageResult(stage=2, status=StageStatus.ERROR, evidence="413 organization org_secret")
    passed = StageResult(stage=1, status=StageStatus.PASS, evidence="ok")
    reason = "stage 2 ERROR: 413 organization org_secret"
    text = app.decision_markdown(TriageStatus.SME_REVIEW_REQUIRED, reason, [passed, failed])
    text += app.stages_markdown([passed, failed])
    assert "did not finish: 2. Blind solvers" in text and "A person must check it" in text
    assert "org_secret" not in text


@pytest.mark.parametrize(("backend", "free_tier"), [("openai_compat", True), ("claude_cli", False)])
def test_free_tier_limits_are_mentioned_only_where_they_apply(backend, free_tier):
    settings = dataclasses.replace(Settings(), llm_backend=backend, generator_model="writer-model")
    text = app.generate_help(settings, app.DailyLimit(total=9, per_visitor=2))
    assert "usually takes" in text and "writer-model" in text
    assert ("free model service" in text) is free_tier
    assert ("2 a day for each visitor" in text) is free_tier


def test_saved_only_app_has_no_way_to_generate(outputs):
    demo = app.build_app(outputs, app.DailyLimit(5, 5), saved_only=True)

    labels = [b.label for b in demo.blocks.values() if isinstance(b, gr.Tab)]
    assert labels == ["Browse", "Evaluation"]
    assert "generate" not in [fn.api_name for fn in demo.fns.values()]


def test_saved_only_app_needs_no_model_packages():
    """The hosted demo installs only requirements.txt, so which has none of these."""
    code = (
        "import sys, app; from src.config import Settings; "
        "app.build_app(Settings().outputs_dir, app.DailyLimit(1, 1), saved_only=True); "
        "print([m for m in ('torch', 'chromadb', 'langchain_openai', "
        "'sentence_transformers', 'sympy') if m in sys.modules])"
    )
    done = subprocess.run(
        [sys.executable, "-c", code], check=False, capture_output=True, text=True, timeout=120
    )
    assert done.stdout.strip() == "[]", done.stderr
