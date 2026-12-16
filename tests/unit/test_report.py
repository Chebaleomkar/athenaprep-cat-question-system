"""Builds the PDF from a small synthetic run, so no model, network or real result is needed."""

import dataclasses
import json
from types import SimpleNamespace

import pytest
from reportlab.platypus import KeepTogether, Paragraph, Table

from docs import build_report as report
from eval.run_eval import _benchmark, question_hash
from src.config import ROOT, Settings
from src.export import export_results
from src.pipeline import QuestionResult
from src.schemas import (
    Attempt,
    ExplanationScore,
    QuestionDraft,
    Slot,
    StageResult,
    TriageStatus,
)
from src.triage import TriageDecision

STEM = "If x<y & y = 3√4, what is the price in ₹ − tax?"
CONTEXT = "Sales by city:\n\n| City | Units |\n|---|---|\n| Pune | 40 |\n| Surat | 60 |\n\n1. Pune < Surat."


def rate(count, of):
    return {"count": count, "of": of, "rate": round(count / of, 3) if of else None}


def stage_results(section, wrong_key):
    stages = [
        {"stage": 1, "status": "PASS", "evidence": "ok", "suggested_option": "B"},
        {
            "stage": 2,
            "status": "PASS",
            "evidence": "Votes",
            "suggested_option": "B",
            "metrics": {"mean_key_probability": 0.95},
        },
        {
            "stage": 3,
            "status": "PASS",
            "evidence": "far",
            "metrics": {"text_score": 0.6, "structure_score": 0.7},
        },
        {
            "stage": 4,
            "status": "PASS",
            "evidence": "Easy",
            "metrics": {"percent_correct": 95, "levels_off": 0},
        },
    ]
    if section == "VARC":
        stages[0] = {"stage": 1, "status": "NOT_APPLICABLE", "evidence": "VARC"}
    if wrong_key:
        stages[0] = {
            "stage": 1,
            "status": "FAIL",
            "codes": ["WRONG_KEY"],
            "evidence": "Program found A. The key is B.",
            "suggested_option": "A",
        }
    return [StageResult.model_validate(s) for s in stages]


def result(question_id, section, *, wrong_first=False, status="AUTO_APPROVE"):
    draft = QuestionDraft(
        stem=STEM,
        passage_or_set_context=None if section == "QUANT" else CONTEXT,
        options={"A": "₹1 × 2", "B": "₹3", "C": "₹4", "D": "₹5"},
        correct_option="B",
        step_by_step_solution=["x<y, so add.", "Hence, the answer is option B: ₹3."],
        option_by_option_distractor_analysis=[
            {"option": o, "error_type": "WRONG_BASE", "explanation": "Uses a<b & stops"}
            for o in "ACD"
        ],
        solving_time_seconds=60,
    )
    attempts = [
        Attempt(
            question_id=question_id,
            attempt=number,
            draft=draft,
            stages=stage_results(section, wrong_key),
        )
        for number, wrong_key in enumerate([True, False] if wrong_first else [False], 1)
    ]
    slot = Slot(
        question_id=question_id,
        section=section,
        topic="Topic & more",
        target_difficulty="Easy",
        trap_type="WRONG_BASE",
    )
    retrieved = SimpleNamespace(
        blueprint=SimpleNamespace(blueprint_id="BP"), references=[SimpleNamespace(reference_id="R")]
    )
    score = ExplanationScore(
        correctness=4,
        completeness=4,
        clarity=3,
        distractor_accuracy=3,
        teaching_value=2,
        comment="",
    )
    return QuestionResult(
        slot, retrieved, attempts, score, TriageDecision(TriageStatus(status), "x<y & reason")
    )


def write(settings, name, data):
    (settings.outputs_dir / name).write_text(json.dumps(data), encoding="utf-8")


def change_metrics(settings, **changes):
    path = settings.outputs_dir / "metrics.json"
    write(settings, "metrics.json", json.loads(path.read_text(encoding="utf-8")) | changes)


DEFECTS = {
    "caught_with_expected_code": rate(5, 7),
    "flagged_for_any_reason": rate(6, 7),
    "by_defect": {"wrong_key": rate(5, 7)},
    "false_alarms_on_controls": rate(0, 0),
    "false_alarms_by_stage": {"1": 0, "2": 0, "3": 0, "4": 0},
}

WITH_JUDGE = {
    "all": {"duplicates": 31, "caught": 30, "not_duplicates": 21, "false_alarms": 2},
    "heldout": {"duplicates": 9, "caught": 9, "not_duplicates": 10, "false_alarms": 0},
    "semantic": {"duplicates": 4, "caught": 3, "not_duplicates": 0, "false_alarms": 0},
}


@pytest.fixture
def settings(tmp_path):
    settings = dataclasses.replace(Settings(), outputs_dir=tmp_path / "outputs")
    run = [
        result("Q01", "QUANT", wrong_first=True),
        result("V01", "VARC"),
        result("D01", "DILR", status="SME_REVIEW_REQUIRED"),
    ]
    export_results(settings, run)

    def saved(name):
        return json.loads((ROOT / "outputs" / f"{name}.json").read_text(encoding="utf-8"))

    metrics = {
        "benchmark": _benchmark(run),
        "defects": DEFECTS,
        "adversarial": [
            {
                "question_id": "X01",
                "section": "QUANT",
                "instruction": "Contradict x<y",
                "codes_by_attempt": [["NO_VALID_OPTION"], []],
                "status": "AUTO_APPROVE",
                "reason": "ok",
            }
        ],
        "expert_panel": None,
        "retrieval": saved("retrieval_eval"),
        "dedup_calibration": saved("dedup_calibration") | {"with_judge": WITH_JUDGE},
        "difficulty_calibration": saved("difficulty_calibration"),
        "usage": {
            "saved_responses": 11,
            "list_price_usd": 1.5,
            "models": {"claude-test": 11},
            "median_seconds_per_call": 2.0,
        },
    }
    missed = {
        "case_id": "DEF-99",
        "defect": "wrong_key",
        "section": "QUANT",
        "expected_codes": ["WRONG_KEY"],
        "found_codes": [],
        "caught_as_expected": False,
        "flagged": False,
        "stages": [],
    }
    write(settings, "metrics.json", metrics)
    write(settings, "defect_results.json", [missed])
    return settings


def text_of(flowables):
    parts = []
    for item in flowables:
        if isinstance(item, Paragraph):
            parts.append(item.getPlainText())
        elif isinstance(item, Table):
            parts.append(text_of([cell for row in item._cellvalues for cell in row]))
        elif isinstance(item, KeepTogether):
            parts.append(text_of(item._content))
    return "\n".join(parts)


def report_text(settings):
    return text_of(report.build_story(report.load(settings)))


def test_pdf_is_identical_on_a_second_build(settings, tmp_path):
    first, second = tmp_path / "a.pdf", tmp_path / "b.pdf"
    report.build_report(settings, first)
    report.build_report(settings, second)
    assert first.read_bytes().startswith(b"%PDF")
    assert first.read_bytes() == second.read_bytes()


def test_numbers_come_from_the_saved_results(settings):
    text = report_text(settings)
    assert "2 of 3 (67%)" in text  # passed every stage on the first attempt
    assert "3 of 3 (100%)" in text  # after the retry
    assert "5 of 7 (71%)" in text
    assert "30 of 31 duplicates and raised 2 false alarms" in text
    change_metrics(settings, defects=DEFECTS | {"caught_with_expected_code": rate(6, 8)})
    assert "6 of 8 (75%)" in report_text(settings)


def test_failures_are_shown_with_their_evidence(settings):
    text = report_text(settings)
    assert "Case Q01" in text
    assert "Program found A. The key is B." in text
    assert "DEF-99" in text


def test_ai_panel_is_never_presented_as_human_review(settings):
    assert "No AI expert panel result is available" in report_text(settings)
    panel = {
        "reviewed": 3,
        "stale_or_missing": 0,
        "planted_defects_caught": rate(4, 5),
        "key_correct": rate(2, 3),
        "ambiguous": rate(1, 3),
        "difficulty_matches_target": rate(3, 3),
        "approved_and_sound": rate(0, 0),
        "mean_explanation_score": 3.25,
    }
    change_metrics(settings, expert_panel=panel)
    text = report_text(settings)
    assert "3.25" in text
    assert "4 of 5 (80%)" in text  # known faults that the panel caught
    assert "It is not human review" in text


def test_comment_is_dropped_when_the_question_changes(settings, monkeypatch):
    for stem, shown in ((STEM, True), ("another stem", False)):
        monkeypatch.setattr(
            report, "CASE_COMMENTS", {"Q01": (question_hash(stem, None), "A note.")}
        )
        assert ("A note." in report_text(settings)) is shown


def test_run_without_failures_still_builds(settings, tmp_path):
    run = [result("Q01", "QUANT"), result("V01", "VARC"), result("D01", "DILR")]
    export_results(settings, run)
    write(settings, "defect_results.json", [])
    change_metrics(settings, benchmark=_benchmark(run))
    report.build_report(settings, tmp_path / "clean.pdf")
    assert "Every question was approved." in report_text(settings)
