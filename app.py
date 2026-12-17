"""Demo web app: generate one question, browse the benchmark, read the evaluation.

    python app.py

Browse and Evaluation read saved files in outputs/, so they need no model access.
Set DEMO_SAVED_ONLY=1 to leave out Generate, as the hosted demo does.
"""

from __future__ import annotations

import os

# ZeroGPU refuses to start an app that has no @spaces.GPU function, and `spaces` must be
# imported before torch. Everything here runs on CPU, so this one sits on a hidden button.
if os.environ.get("SPACES_ZERO_GPU"):
    import spaces

    @spaces.GPU(duration=1)
    def _zerogpu_startup_check() -> None:
        return None


import dataclasses
import json
import logging
import random
import re
import tempfile
import threading
import time
from collections import Counter
from collections.abc import Callable, Iterator
from concurrent.futures import ThreadPoolExecutor, wait
from datetime import UTC, date, datetime
from functools import lru_cache
from pathlib import Path
from queue import SimpleQueue
from typing import TYPE_CHECKING, Any

import gradio as gr

from src.config import Settings
from src.llm.client import LLM, LLMUnavailable, T, build_llm
from src.retrieval.corpus import load_blueprints
from src.schemas import (
    DIFFICULTIES,
    OPTION_KEYS,
    Attempt,
    Difficulty,
    Question,
    QuestionDraft,
    Section,
    Slot,
    StageResult,
    StageStatus,
    TriageStatus,
)

if TYPE_CHECKING:
    from src.pipeline import QuestionResult

log = logging.getLogger("athenaprep.app")

SECTION_NAMES: dict[Section, str] = {
    "QUANT": "Quantitative Ability",
    "VARC": "Verbal Ability and Reading Comprehension",
    "DILR": "Data Interpretation and Logical Reasoning",
}
STAGE_NAMES = {
    1: "1. Program check",
    2: "2. Blind solvers",
    3: "3. Duplicate check",
    4: "4. Difficulty check",
}
STATUS_NAMES = {
    TriageStatus.AUTO_APPROVE: "Approved",
    TriageStatus.SME_REVIEW_REQUIRED: "Needs human review",
    TriageStatus.AUTO_REJECT: "Rejected",
}
# Two attempts need up to 11 calls on the writing and judging model: for each attempt, 1 draft,
# 3 duplicate comparisons and 1 difficulty rating, then 1 explanation score. Groq's free plan
# allows 100 requests a day per model, so the default total below is 9 runs.
MAX_ATTEMPTS = 2
ANY = "All"
CLAUDE_TIME = "a few minutes"
REPO = "https://github.com/Chebaleomkar/athenaprep-cat-question-system"
BROWSE_INSTEAD = "You can still browse the saved questions in the Browse tab."
# Gradio lets table cells break inside words, which squeezes short columns to "Pa ss".
CSS = """
.prose th, .prose td { word-break: normal !important; overflow-wrap: break-word !important; }
.question-text { max-width: 52rem; }
"""
SAVED_ONLY_NOTE = (
    "This hosted version shows saved results and makes no model calls. "
    f"To write new questions, run the app on your own computer: see the [project page]({REPO})."
)
HOW_TO_CREATE = "Run `python -m src.run_pipeline --count 24 --export-report` to create it."


def on_free_tier(settings: Settings) -> bool:
    return settings.llm_backend == "openai_compat"


# Generation ---------------------------------------------------------------------------------


class DailyLimit:
    """Caps runs per UTC day, for the whole app and for each visitor.

    Every visitor shares one API key. Failed runs count too, because they also use its quota.
    """

    def __init__(self, total: int, per_visitor: int) -> None:
        self.total = total
        self.per_visitor = per_visitor
        self._day: date | None = None
        self._used: Counter[str] = Counter()
        self._lock = threading.Lock()

    def take(self, visitor: str) -> str | None:
        """Uses one run. Returns the reason if none is left."""
        with self._lock:
            today = datetime.now(UTC).date()
            if today != self._day:
                self._day = today
                self._used.clear()
            if self._used.total() >= self.total:
                return f"Daily limit reached: this demo allows {self.total} runs a day in total."
            if self._used[visitor] >= self.per_visitor:
                return f"Daily limit reached: each visitor gets {self.per_visitor} runs a day."
            self._used[visitor] += 1
            return None


def _visitor(request: gr.Request) -> str:
    # Behind the Hugging Face proxy, request.client is the proxy itself.
    forwarded = request.headers.get("x-forwarded-for", "").split(",")[0].strip()
    return forwarded or (request.client.host if request.client else "unknown")


WRITING = "Writing the question"
CALL_LABELS = {
    "QuestionDraft": WRITING,
    "SolverProgram": "Writing and running a program that solves it",
    "BlindSolve": "Three solvers answering without the key",
    "DuplicateVerdict": "Comparing it with similar questions",
    "DifficultyRating": "Rating the difficulty",
    "ExplanationScore": "Scoring the explanation",
}


@dataclasses.dataclass(frozen=True)
class ReportingLLM:
    """Tells the page which kind of model call is starting."""

    inner: LLM
    report: Callable[[str], None]

    def structured(self, *, schema: type[T], **request: Any) -> T:
        self.report(CALL_LABELS.get(schema.__name__, "Checking the question"))
        return self.inner.structured(schema=schema, **request)


def progress_markdown(labels: list[str], seconds: float, pause: str = "") -> str:
    """One line per activity. A repeated label is shown once for each draft."""
    lines: list[str] = []
    current: set[str] = set()
    for label in labels:
        if label == WRITING and current != {WRITING}:
            current = set()
        if label not in current:
            current.add(label)
            lines.append(f"- {label}")
    clock = f"{int(seconds) // 60}:{int(seconds) % 60:02d}"
    return "\n\n".join(p for p in (f"### Working: {clock}", pause, "\n".join(lines)) if p)


def generate_help(settings: Settings, limit: DailyLimit) -> str:
    """What a visitor should know before the click."""
    rewrite = (
        "A question that fails a check is rewritten once, which takes longer. "
        "The app writes one question at a time."
    )
    models = (
        f"Live runs use `{settings.generator_model}` to write and `{settings.solver_model}` to "
        "check. The saved benchmark may come from other models, which the Evaluation tab names."
    )
    if not on_free_tier(settings):
        return f"**One question usually takes {CLAUDE_TIME}.** {rewrite}\n\n{models}"
    return (
        "**One question usually takes 2 to 4 minutes**, because the free model service limits how "
        f"fast this app can work. {rewrite}\n\n"
        f"Limits: {limit.per_visitor} a day for each visitor, {limit.total} a day in total."
        f"\n\n{models}"
    )


def stopped_markdown(error: LLMUnavailable) -> str:
    """Explains a stopped run. The provider's own text can name the account, so it stays out."""
    text = str(error)
    if "daily" in text:
        reset = re.search(r"\(about ([\d-]+ [\d:]+ UTC)\)", text)
        when = f" Try again after {reset.group(1)}." if reset else " Try again tomorrow."
        reason = f"The free daily limit of the language model is used up.{when}"
    elif "rate limit" in text:
        reason = "The language model is too busy right now. Try again in a few minutes."
    else:
        reason = "The language model is not available right now."
    return f"### No question this time\n\n{reason} {BROWSE_INSTEAD}"


@lru_cache(maxsize=1)
def _retriever() -> Any:
    from src.retrieval.index import Retriever

    return Retriever(Settings())


def run_generation(
    section: Section, topic: str, difficulty: Difficulty, report: Callable[[str], None]
) -> QuestionResult:
    from src.pipeline import run_slot
    from src.validator.dedup import DedupIndex

    report("Loading the reference questions")
    retriever = _retriever()
    blueprint = next(
        b for b in retriever.blueprints.values() if (b.section, b.topic) == (section, topic)
    )
    slot = Slot(
        question_id="DEMO",
        section=section,
        topic=topic,
        target_difficulty=difficulty,
        trap_type=random.choice(blueprint.common_traps),
    )
    # A cache per run gives a new question on every click, and keeps demo calls out of
    # data/llm_cache, which the evaluation counts and prices.
    with tempfile.TemporaryDirectory(prefix="athenaprep_") as cache:
        settings = dataclasses.replace(Settings(), cache_dir=Path(cache), max_attempts=MAX_ATTEMPTS)
        dedup = DedupIndex(settings, retriever.embeddings, list(retriever.references.values()))
        llm = ReportingLLM(build_llm(settings), report)
        return run_slot(llm, settings, retriever.retrieve(slot), dedup, slot)


# Rendering ----------------------------------------------------------------------------------


def _plain(text: str) -> str:
    """Shows model text literally, so 3*4*5 and x<y are not read as Markdown or HTML."""
    return re.sub(r"([\\*_`#|~\[\]])", r"\\\1", text).replace("<", "&lt;")


def _cell(text: str) -> str:
    return " ".join(_plain(text).split())


def _table(header: list[str], rows: list[list[Any]]) -> str:
    lines = [header, ["---"] * len(header), *rows]
    return "\n".join("| " + " | ".join(str(c) for c in line) + " |" for line in lines)


def question_markdown(draft: QuestionDraft) -> str:
    # The generator writes passages and data sets as Markdown, including tables.
    context = (draft.passage_or_set_context or "").replace("<", "&lt;")
    options = "\n\n".join(f"**{k}.** {_plain(draft.options.get(k))}" for k in OPTION_KEYS)
    parts = [context, f"**Question.** {_plain(draft.stem)}", options]
    return "\n\n".join(p for p in parts if p)


def answer_markdown(draft: QuestionDraft) -> str:
    key = draft.correct_option
    steps = "\n".join(f"{i}. {_cell(s)}" for i, s in enumerate(draft.step_by_step_solution, 1))
    notes = _table(
        ["Option", "Student mistake", "How a student gets there"],
        [
            [n.option, n.error_type.value.replace("_", " ").capitalize(), _cell(n.explanation)]
            for n in draft.option_by_option_distractor_analysis
        ],
    )
    return (
        f"**Answer: {key}.** {_plain(draft.options.get(key))}\n\n"
        f"Target solving time: {draft.solving_time_seconds} seconds\n\n"
        f"#### Solution\n\n{steps}\n\n#### Why the other options are tempting\n\n{notes}"
    )


# The saved evidence of an unfinished check is raw error text, which can name the account.
UNFINISHED = "This check did not finish, because a model call or its program failed."


def stages_markdown(stages: list[StageResult]) -> str:
    return _table(
        ["Stage", "Result", "Evidence"],
        [
            [
                STAGE_NAMES[s.stage],
                s.status.value.replace("_", " ").capitalize(),
                UNFINISHED if s.status is StageStatus.ERROR else _cell(s.evidence),
            ]
            for s in stages
        ],
    )


def attempts_markdown(attempts: list[Attempt]) -> str:
    blocks = []
    for attempt in attempts:
        title = f"#### Attempt {attempt.attempt} of {len(attempts)}"
        body = (
            stages_markdown(attempt.stages)
            if attempt.draft
            else "The model did not return a usable question."
        )
        if attempt.draft and attempt is not attempts[-1]:
            body += (
                "\n\n<details><summary>Show the question this attempt wrote</summary>\n\n"
                f"{question_markdown(attempt.draft)}\n\n</details>"
            )
        blocks.append(f"{title}\n\n{body}")
    return "\n\n".join(blocks)


def decision_markdown(status: TriageStatus, reason: str, stages: list[StageResult]) -> str:
    unfinished = [STAGE_NAMES[s.stage] for s in stages if s.status is StageStatus.ERROR]
    if unfinished:
        failed = [STAGE_NAMES[s.stage] for s in stages if s.status is StageStatus.FAIL]
        reason = f"These checks did not finish: {', '.join(unfinished)}. " + (
            f"These checks failed: {', '.join(failed)}."
            if failed
            else "No check found a fault, but the question is not fully checked."
        )
        if status is TriageStatus.SME_REVIEW_REQUIRED:
            reason += " A person must check it before anyone uses it."
    return f"### {STATUS_NAMES[status]}\n\n{_plain(reason)}"


# Saved results ------------------------------------------------------------------------------


def _missing(path: Path) -> str:
    return f"**`{path.parent.name}/{path.name}` does not exist yet.** {HOW_TO_CREATE}"


def load_questions(outputs: Path) -> list[Question]:
    path = outputs / "questions.json"
    if not path.exists():
        return []
    return [Question.model_validate(q) for q in json.loads(path.read_text(encoding="utf-8"))]


def load_attempts(outputs: Path, question_id: str) -> list[Attempt]:
    path = outputs / "attempts.jsonl"
    if not path.exists():
        return []
    lines = path.read_text(encoding="utf-8").splitlines()
    attempts = [Attempt.model_validate_json(line) for line in lines if line.strip()]
    return [a for a in attempts if a.question_id == question_id]


def load_reason(outputs: Path, question_id: str) -> str:
    path = outputs / "triage.json"
    if not path.exists():
        return ""
    rows = json.loads(path.read_text(encoding="utf-8"))
    return next((r["reason"] for r in rows if r["question_id"] == question_id), "")


def filter_questions(
    questions: list[Question], section: str, difficulty: str, status: str
) -> list[Question]:
    return [
        q
        for q in questions
        if section in (ANY, q.section)
        and difficulty in (ANY, q.target_difficulty)
        and status in (ANY, q.triage_status.value)
    ]


def _rate(value: dict[str, Any]) -> str:
    """Counts come first, because these samples are small."""
    if value["rate"] is None:
        return "no cases"
    percent = int(value["rate"] * 100 + 0.5)  # ":.0%" would turn 62.5 into 62
    return f"{value['count']} of {value['of']} ({percent}%)"


def evaluation_markdown(outputs: Path) -> str:
    path = outputs / "metrics.json"
    if not path.exists():
        return _missing(path)
    metrics = json.loads(path.read_text(encoding="utf-8"))
    bench, defects = metrics["benchmark"], metrics["defects"]
    first, final = bench["first_attempt"], bench["after_retries"]

    parts = [
        f"### Benchmark: {bench['questions']} questions",
        f"Models used for these saved results: {', '.join(metrics['usage']['models'])}.",
        _table(
            ["Check", "First attempt", "After retries"],
            [
                [label, _rate(first[key]), _rate(final[key])]
                for label, key in (
                    ("Passed every stage", "passed_all_stages"),
                    (
                        "Program confirmed the answer key (not used for VARC)",
                        "key_confirmed_by_program",
                    ),
                    ("All blind solvers chose the answer key", "key_chosen_by_all_blind_solvers"),
                    ("Flagged as ambiguous", "ambiguous"),
                    ("Flagged as duplicate", "duplicates"),
                )
            ],
        ),
        "### Triage decisions",
        _table(
            ["Section", *STATUS_NAMES.values()],
            [
                [section, *(counts.get(s.value, 0) for s in STATUS_NAMES)]
                for section, counts in bench["triage_by_section"].items()
            ],
        ),
        "### Difficulty: target against measured",
        (
            f"Measured difficulty matched the target for {_rate(bench['difficulty_agreement'])}. "
            "This compares questions with a rubric, not with real student results."
        ),
        _table(
            ["Target", *(f"Measured {d}" for d in DIFFICULTIES)],
            [
                [target, *(bench["difficulty_target_by_measured"][target][d] for d in DIFFICULTIES)]
                for target in DIFFICULTIES
            ],
        ),
        "### Deliberately broken questions",
        "The validators also ran on questions with a known fault, and on clean controls.",
        _table(
            ["Fault", "Caught for the right reason"],
            [
                *(
                    [name.replace("_", " ").capitalize(), _rate(rate)]
                    for name, rate in defects["by_defect"].items()
                ),
                ["**All faults**", _rate(defects["caught_with_expected_code"])],
                ["Clean controls flagged by mistake", _rate(defects["false_alarms_on_controls"])],
            ],
        ),
    ]

    explanation = bench["explanation"]
    if explanation["mean_overall"] is not None:
        parts += [
            "### Explanation quality",
            (
                f"A model judge gave the solutions {explanation['mean_overall']} of 4 on average, "
                f"over {explanation['scored']} questions."
            ),
        ]

    systems = metrics["retrieval"]["systems"]
    parts += [
        "### Retrieval",
        f"Measured on {metrics['retrieval']['queries']} labelled queries.",
        _table(
            ["Search", "Precision@3", "Recall@3", "MRR"],
            [
                [
                    label,
                    *(systems[key]["overall"][m] for m in ("precision_at_3", "recall_at_3", "mrr")),
                ]
                for label, key in (("Embeddings (used)", "dense"), ("Keyword baseline", "keyword"))
            ],
        ),
    ]

    panel = metrics["expert_panel"]
    if panel and panel["reviewed"]:
        parts += [
            "### AI expert review",
            f"AI reviewers, not human experts, read {panel['reviewed']} questions.",
            _table(
                ["Finding", "Result"],
                [
                    ["Planted broken questions caught", _rate(panel["planted_defects_caught"])],
                    ["Answer key is correct", _rate(panel["key_correct"])],
                    ["Question is ambiguous", _rate(panel["ambiguous"])],
                    ["Difficulty matches the target", _rate(panel["difficulty_matches_target"])],
                    ["Approved questions that are sound", _rate(panel["approved_and_sound"])],
                ],
            ),
        ]
    return "\n\n".join(parts)


# Interface ----------------------------------------------------------------------------------


def build_app(outputs: Path, limit: DailyLimit, saved_only: bool = False) -> gr.Blocks:
    settings = Settings()
    topics: dict[str, list[str]] = {section: [] for section in SECTION_NAMES}
    for blueprint in load_blueprints(settings):
        topics[blueprint.section].append(blueprint.topic)
    section_choices = [(name, key) for key, name in SECTION_NAMES.items()]
    worker = ThreadPoolExecutor(max_workers=1)
    running = threading.Lock()
    pause = (
        "The free model service often makes the app wait between steps."
        if on_free_tier(settings)
        else ""
    )

    def generate(
        section: str, topic: str, difficulty: str, request: gr.Request
    ) -> Iterator[tuple[Any, ...]]:
        if topic not in topics[section]:
            raise gr.Error("Pick a topic from the list.")
        # Two runs at once would share one rate limit, and both would stall.
        if not running.acquire(blocking=False):
            raise gr.Error(
                "Another question is being written now. Try again in a few minutes. "
                + BROWSE_INSTEAD,
                duration=None,
                title="Busy",
                print_exception=False,
            )
        if refusal := limit.take(_visitor(request)):
            running.release()
            raise gr.Error(
                f"{refusal} It resets at 00:00 UTC. {BROWSE_INSTEAD}",
                duration=None,
                title="Limit reached",
                print_exception=False,
            )

        started: SimpleQueue[str] = SimpleQueue()
        labels: list[str] = []
        start = time.monotonic()
        run = worker.submit(run_generation, section, topic, difficulty, started.put)
        # The run continues if the visitor leaves, so the run itself frees the lock.
        run.add_done_callback(lambda _: running.release())
        while True:
            yield (
                progress_markdown(labels, time.monotonic() - start, pause),
                "",
                "",
                "",
                gr.update(open=False),
            )
            if run.done():
                break
            wait([run], timeout=1)
            while not started.empty():
                labels.append(started.get())
        try:
            result = run.result()
        except LLMUnavailable as error:
            log.error("Generation stopped: %s", error)
            yield stopped_markdown(error), "", "", "", gr.update(open=False)
            return
        draft = result.attempts[-1].draft
        yield (
            decision_markdown(
                result.decision.status, result.decision.reason, result.attempts[-1].stages
            ),
            question_markdown(draft) if draft else "No usable question was produced.",
            attempts_markdown(result.attempts),
            answer_markdown(draft) if draft else "",
            gr.update(open=False),
        )

    def pick(section: str, difficulty: str, status: str):
        path = outputs / "questions.json"
        if not path.exists():
            return gr.update(choices=[], value=None), _missing(path)
        questions = load_questions(outputs)
        shown = filter_questions(questions, section, difficulty, status)
        choices = [
            (f"{q.question_id}: {q.topic} ({q.target_difficulty})", q.question_id) for q in shown
        ]
        return (
            gr.update(choices=choices, value=shown[0].question_id if shown else None),
            f"Showing {len(shown)} of {len(questions)} questions.",
        )

    def show(question_id: str | None):
        question = next((q for q in load_questions(outputs) if q.question_id == question_id), None)
        if question is None:
            return "", "", gr.update(open=False)
        attempts = load_attempts(outputs, question.question_id)
        reason = load_reason(outputs, question.question_id)
        hidden = [
            answer_markdown(question),
            decision_markdown(
                question.triage_status, reason, attempts[-1].stages if attempts else []
            ),
            attempts_markdown(attempts) if attempts else _missing(outputs / "attempts.jsonl"),
        ]
        return question_markdown(question), "\n\n".join(hidden), gr.update(open=False)

    with gr.Blocks(title="AthenaPrep question generator") as demo:
        gr.Markdown(
            "# AthenaPrep question generator\n\n"
            "Writes CAT-style practice questions, checks each one in four stages, then approves "
            "it, sends it to a person, or rejects it."
        )
        if saved_only:
            gr.Markdown(SAVED_ONLY_NOTE)
        else:
            with gr.Tab("Generate"):
                with gr.Row():
                    section = gr.Dropdown(section_choices, value="QUANT", label="Section")
                    topic = gr.Dropdown(topics["QUANT"], value=topics["QUANT"][0], label="Topic")
                    difficulty = gr.Dropdown(list(DIFFICULTIES), value="Medium", label="Difficulty")
                button = gr.Button("Generate question", variant="primary")
                gr.Markdown(generate_help(settings, limit))
                decision = gr.Markdown()
                generated = gr.Markdown(line_breaks=True, elem_classes="question-text")
                with gr.Accordion("Answer and solution", open=False) as answer_box:
                    answer = gr.Markdown()
                checks = gr.Markdown()
                section.change(
                    lambda s: gr.update(choices=topics[s], value=topics[s][0]), section, topic
                )
                button.click(
                    generate,
                    [section, topic, difficulty],
                    [decision, generated, checks, answer, answer_box],
                    concurrency_limit=None,
                    show_progress="hidden",
                )

        with gr.Tab("Browse"):
            with gr.Row():
                by_section = gr.Dropdown([ANY, *section_choices], value=ANY, label="Section")
                by_difficulty = gr.Dropdown([ANY, *DIFFICULTIES], value=ANY, label="Difficulty")
                by_status = gr.Dropdown(
                    [ANY, *((name, s.value) for s, name in STATUS_NAMES.items())],
                    value=ANY,
                    label="Decision",
                )
            note = gr.Markdown()
            picker = gr.Dropdown([], label="Question")
            saved_question = gr.Markdown(line_breaks=True, elem_classes="question-text")
            with gr.Accordion("Reveal the answer and validation results", open=False) as reveal:
                saved_answer = gr.Markdown()
            filters = [by_section, by_difficulty, by_status]
            for control in filters:
                control.change(pick, filters, [picker, note])
            picker.change(show, picker, [saved_question, saved_answer, reveal])

        with gr.Tab("Evaluation"):
            evaluation = gr.Markdown()

        if os.environ.get("SPACES_ZERO_GPU"):
            gr.Button(visible=False).click(_zerogpu_startup_check)

        demo.load(pick, filters, [picker, note])
        demo.load(lambda: evaluation_markdown(outputs), None, evaluation)
    return demo


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s %(message)s")
    # The low defaults protect a shared free-tier key. A local Claude login is not shared.
    total, per_visitor = (9, 2) if on_free_tier(Settings()) else (100, 100)
    limit = DailyLimit(
        total=int(os.environ.get("DEMO_RUNS_PER_DAY") or total),
        per_visitor=int(os.environ.get("DEMO_RUNS_PER_VISITOR") or per_visitor),
    )
    saved_only = os.environ.get("DEMO_SAVED_ONLY") == "1"
    build_app(Settings().outputs_dir, limit, saved_only).launch(css=CSS)
