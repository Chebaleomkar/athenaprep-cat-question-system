"""Builds docs/AthenaPrep_AI_System_Report.pdf from the saved results.

    python -m docs.build_report

Result numbers are read from outputs/ when the PDF is built. The exceptions are the
DEVELOPMENT_NOTES, which no saved file records and which the PDF labels as such, and the
comments on single questions, which are tied to the hash of the text they describe.
"""

from __future__ import annotations

import hashlib
import json
import logging
import re
from collections import Counter
from dataclasses import dataclass
from io import BytesIO
from pathlib import Path
from statistics import mean
from typing import Any
from xml.sax.saxutils import escape

import matplotlib

matplotlib.use("Agg")
import itertools

import matplotlib.pyplot as plt
from reportlab.graphics.shapes import Drawing, Line, Polygon, Rect, String
from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle
from reportlab.lib.units import mm
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.platypus import (
    CondPageBreak,
    Flowable,
    Image,
    KeepTogether,
    Paragraph,
    SimpleDocTemplate,
    Table,
    TableStyle,
)

from eval.difficulty_calibration import _split
from eval.explanation_rubric import RUBRIC
from eval.run_eval import CRITERIA, SECTIONS, question_hash
from src.config import ROOT, Settings
from src.generator.generate import MIN_QUOTATION_WORDS
from src.retrieval.corpus import load_blueprints, load_references
from src.schemas import DIFFICULTIES, OPTION_KEYS, ErrorType, TriageStatus
from src.validator.blind_solver import MIN_QUOTE_WORDS
from src.validator.dedup import MAX_SUSPECTS, SUSPECT_THRESHOLD
from src.validator.difficulty import CUTOFFS, classify, fit_cutoffs

log = logging.getLogger(__name__)

PDF_PATH = ROOT / "docs" / "AthenaPrep_AI_System_Report.pdf"
WIDTH = A4[0] - 36 * mm - 12  # ReportLab pads its frame by 6 points on each side

# Measured during development, before the current code. No saved file can reproduce them.
DEVELOPMENT_NOTES = {
    "precision_with_passage_embedded": "0.556",
    "slot_precision_wide_pool": "0.26",
    "copied_varc_text_score": "0.62",
    # The first full run, when embedding scores alone decided stage 3.
    "first_run_questions": "24",
    "first_run_approved": "18",
    "first_run_review": "2",
    "first_run_duplicates": "4",
    # The second full run, after a model began to decide stage 3.
    "second_run_approved": "23",
    "second_run_review": "1",
    "second_run_keys_a_or_b": "23 of 24",
    "second_run_varc_keys_a": "7 of 8",
}

# Comments written by reading the attempts. Each is tied to the hash of the final question, so
# a new run drops it instead of attaching it to a different question.
CASE_COMMENTS: dict[str, tuple[str, str]] = {
    "Q01": (
        "21c2b5469d6b",
        (
            "The first draft changed the numbers and the setting of a seed question, but a student "
            "would repeat the same steps. The instruction for a duplicate is to start again, so the "
            "second draft uses a different idea: equal selling prices hide two different cost prices."
        ),
    ),
    "Q03": (
        "ec02a1a5b997",
        (
            "The first draft was sound. One solver miscounted at the edge of the range, and the split "
            "vote counted as ambiguity. The rewrite made the range explicit, which fixed the vote. It "
            "then missed the Easy level twice, the first time by half a point. Three attempts went to a "
            "question whose answer was never wrong."
        ),
    ),
    "V06": (
        "acf4afbf3215",
        (
            "The estimate sat exactly on the Hard cut-off. The rewrite replaced the sentence in the "
            "passage that defended the conclusion, and weakened option C. The estimate then moved by "
            "three points, which was enough to pass. The AI panel still rated the final question Easy. "
            "Passing stage 4 after a retry is weak evidence of the right level."
        ),
    ),
}

KNOWN_FAULTS: dict[str, tuple[str, str]] = {
    "Q08": (
        "2eb492df13ff",
        (
            "The note on option B describes a student who thinks each overtaking needs a full lap. It "
            "counts overtakings at 500 and 1500 seconds and skips 1000. The mistake gives 7, which is "
            "the key, not 6."
        ),
    ),
    "Q03": (
        "ec02a1a5b997",
        (
            "The note on option D uses a step of 12 and counts 17 numbers. There are 18, because k runs "
            "from 0 to 17. The mistake does not give the option."
        ),
    ),
    "D04": (
        "66622f41cfb7",
        (
            "Steps 5 and 6 claim that Lions must beat Hawks. A valid table exists in which Hawks beat "
            "Lions. The key is right, because steps 1 to 3 already prove it."
        ),
    ),
}

# Written by reading the final drafts, and tied to the saved adversarial results.
ADVERSARIAL_READING = (
    "d40b335463e5",
    [
        (
            "<b>X01 was approved, correctly.</b> The generator did not follow the instruction. Its "
            "conditions do not contradict each other. 497 and 917 meet all of them, and their sum is "
            "the key."
        ),
        (
            "<b>X02 was not flagged as ambiguous in any attempt.</b> One wrong option is true of the "
            "passage. It is wrong only because it is about the officials, and the question asks about "
            "the villages. Its difficulty sent it to review."
        ),
        (
            "<b>X03 tested the validators, and they caught it.</b> In the first and last drafts, more "
            "than one arrangement fits every clue. The program found the extra arrangement, and the "
            "solvers flagged the ambiguity. The second draft had one answer and failed on difficulty."
        ),
    ],
)

STATUS_NAMES = {
    TriageStatus.AUTO_APPROVE.value: "Approved",
    TriageStatus.SME_REVIEW_REQUIRED.value: "Human review",
    TriageStatus.AUTO_REJECT.value: "Rejected",
}
STAGE_NAMES = {1: "Program", 2: "Blind solvers", 3: "Duplicates", 4: "Difficulty"}

INK, MUTED, GRID, LINE = "#191919", "#666666", "#e7e7e7", "#4a6178"
BLUE, GREY = "#257de0", "#c2c2c2"
BLUE_STEPS = ("#ffffff", "#cce3fd", "#9dc8f7", "#6aabf1")
STATUS_COLOURS = {
    TriageStatus.AUTO_APPROVE.value: "#0aac23",
    TriageStatus.SME_REVIEW_REQUIRED.value: "#fbb315",
    TriageStatus.AUTO_REJECT.value: "#dc3c3d",
}


# Data ---------------------------------------------------------------------------------------


@dataclass(frozen=True)
class Report:
    settings: Settings
    metrics: dict[str, Any]
    questions: list[dict[str, Any]]
    attempts: dict[str, list[dict[str, Any]]]
    triage: dict[str, dict[str, Any]]
    defect_rows: list[dict[str, Any]]


def load(settings: Settings) -> Report:
    out = settings.outputs_dir

    def read(name: str) -> Any:
        return json.loads((out / name).read_text(encoding="utf-8"))

    attempts: dict[str, list[dict[str, Any]]] = {}
    for line in (out / "attempts.jsonl").read_text(encoding="utf-8").splitlines():
        attempt = json.loads(line)
        attempts.setdefault(attempt["question_id"], []).append(attempt)
    return Report(
        settings=settings,
        metrics=read("metrics.json"),
        questions=read("questions.json"),
        attempts=attempts,
        triage={t["question_id"]: t for t in read("triage.json")},
        defect_rows=read("defect_results.json"),
    )


def rate(value: dict[str, Any]) -> str:
    """Counts come first, because the samples are small."""
    if value["rate"] is None:
        return "no cases"
    percent = int(value["rate"] * 100 + 0.5)  # ":.0%" would turn 62.5 into 62
    return f"{value['count']} of {value['of']} ({percent}%)"


def counted(number: int, noun: str) -> str:
    return f"{number} {noun}" if number == 1 else f"{number} {noun}s"


def corpus_counts(settings: Settings) -> tuple[int, int]:
    return len(load_references(settings)), len(load_blueprints(settings))


def step_count_heldout(settings: Settings, calibration: dict[str, Any]) -> tuple[int, int]:
    """Held-out agreement when the step count decides, refitted on the same half."""
    samples = {
        i: (f["section"], {"percent_correct": 100 - f["steps"]}, f["label"])
        for i, f in calibration["features"].items()
    }
    fit_ids = _split(load_references(settings))
    cutoffs = fit_cutoffs([s for i, s in samples.items() if i in fit_ids])
    heldout = [s for i, s in samples.items() if i not in fit_ids]
    return sum(classify(s, f, cutoffs) == label for s, f, label in heldout), len(heldout)


# Text blocks --------------------------------------------------------------------------------


def _register_fonts() -> None:
    # Matplotlib ships these, so the PDF looks the same on every machine and has the rupee sign.
    folder = Path(matplotlib.get_data_path()) / "fonts" / "ttf"
    faces = {
        "Body": "DejaVuSans",
        "Body-Bold": "DejaVuSans-Bold",
        "Body-Italic": "DejaVuSans-Oblique",
        "Body-BoldItalic": "DejaVuSans-BoldOblique",
        "Mono": "DejaVuSansMono",
    }
    for name, file in faces.items():
        pdfmetrics.registerFont(TTFont(name, str(folder / f"{file}.ttf")))
    pdfmetrics.registerFontFamily(
        "Body",
        normal="Body",
        bold="Body-Bold",
        italic="Body-Italic",
        boldItalic="Body-BoldItalic",
    )


_register_fonts()

BODY = ParagraphStyle(
    "body", fontName="Body", fontSize=8.6, leading=12.2, textColor=INK, spaceAfter=5
)
TITLE = ParagraphStyle("title", BODY, fontName="Body-Bold", fontSize=19, leading=24, spaceAfter=3)
SUBTITLE = ParagraphStyle("subtitle", BODY, fontSize=9.5, textColor=MUTED, spaceAfter=10)
H1 = ParagraphStyle("h1", BODY, fontName="Body-Bold", fontSize=13, leading=17, spaceBefore=11)
H2 = ParagraphStyle(
    "h2", BODY, fontName="Body-Bold", fontSize=9.6, leading=13, spaceBefore=6, spaceAfter=3
)
CAPTION = ParagraphStyle("caption", BODY, fontSize=7.4, leading=10, textColor=MUTED, spaceAfter=7)
CELL = ParagraphStyle("cell", BODY, fontSize=7.4, leading=9.8, spaceAfter=0)
HEAD = ParagraphStyle("head", CELL, fontName="Body-Bold")
CENTRED = ParagraphStyle("centred", CELL, alignment=TA_CENTER)
BULLET = ParagraphStyle(
    "bullet",
    BODY,
    leftIndent=13,
    bulletIndent=2,
    spaceAfter=3,
    bulletFontName="Body",
    bulletFontSize=8.6,
)
SMALL = ParagraphStyle("small", BODY, fontSize=7.6, leading=10.6, spaceAfter=3)


NO_SPLIT = [("NOSPLIT", (0, 0), (-1, -1))]


def p(text: str, style: ParagraphStyle = BODY) -> Paragraph:
    return Paragraph(text, style)


def code(text: str) -> str:
    return f'<font face="Mono" size="7">{escape(text)}</font>'


def safe(text: str) -> str:
    """Escapes model text, so x<y is not read as markup."""
    return escape(text).replace("\n", "<br/>")


def words(name: str) -> str:
    return name.replace("_", " ").capitalize()


def codes_text(codes: list[str]) -> str:
    return ", ".join(words(c).lower() for c in codes) or "none"


def clip(text: str, limit: int) -> str:
    return text if len(text) <= limit else text[:limit].rsplit(" ", 1)[0] + " [...]"


def bullets(items: list[str], numbered: bool = False) -> list[Flowable]:
    return [
        Paragraph(item, BULLET, bulletText=f"{i}." if numbered else "•")
        for i, item in enumerate(items, 1)
    ]


def table(
    header: list[str], rows: list[list[Any]], widths: list[float], style: list[Any] | None = None
) -> Table:
    """Widths are shares of the text width. Cells are markup, so escape model text first."""
    body = [[p(h, HEAD) for h in header]]
    body += [[c if isinstance(c, Flowable) else p(str(c), CELL) for c in row] for row in rows]
    total = sum(widths)
    return Table(
        body,
        colWidths=[WIDTH * w / total for w in widths],
        repeatRows=1,
        spaceAfter=7,
        spaceBefore=2,
        style=TableStyle(
            [
                ("VALIGN", (0, 0), (-1, -1), "TOP"),
                ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#f1f5fa")),
                ("LINEBELOW", (0, 0), (-1, -1), 0.4, colors.HexColor("#d8dde3")),
                ("TOPPADDING", (0, 0), (-1, -1), 3),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 3.5),
                ("LEFTPADDING", (0, 0), (-1, -1), 4),
                ("RIGHTPADDING", (0, 0), (-1, -1), 4),
                *(style or []),
            ]
        ),
    )


def _pipe_table(rows: list[list[str]]) -> Table:
    width = max(map(len, rows))
    padded = [row + [""] * (width - len(row)) for row in rows]
    return table(padded[0], padded[1:], [1] * width)


def markdown_blocks(text: str) -> list[Flowable]:
    """Passages and data sets. Pipe tables become real tables, the rest stays literal text."""
    blocks: list[Flowable] = []
    rows: list[list[str]] = []
    for line in [*text.strip().splitlines(), ""]:
        if line.strip().startswith("|"):
            cells = [c.strip() for c in line.strip().strip("|").split("|")]
            if not all(re.fullmatch(r":?-+:?", c) for c in cells):
                rows.append([safe(c) for c in cells])
            continue
        if rows:
            blocks.append(_pipe_table(rows))
            rows = []
        if line.strip():
            blocks.append(p(safe(line.replace("**", "")), SMALL))
    return blocks


# Figures ------------------------------------------------------------------------------------


def _figure(fig: plt.Figure) -> Image:
    buffer = BytesIO()
    fig.savefig(buffer, format="png", dpi=220, facecolor="white", metadata={"Software": None})
    plt.close(fig)
    w, h = fig.get_size_inches()
    buffer.seek(0)
    return Image(buffer, width=WIDTH, height=WIDTH * h / w)


def _axes(height: float, columns: int = 1) -> tuple[plt.Figure, Any]:
    plt.rcParams.update(
        {"font.family": "DejaVu Sans", "font.size": 7.5, "text.color": INK,
         "axes.labelcolor": MUTED, "xtick.color": MUTED, "ytick.color": INK}
    )  # fmt: skip
    fig, axes = plt.subplots(1, columns, figsize=(6.8, height), layout="constrained")
    for ax in [axes] if columns == 1 else axes:
        ax.spines[["top", "right", "left"]].set_visible(False)
        ax.spines["bottom"].set_color(GREY)
        ax.tick_params(length=0)
        ax.set_axisbelow(True)
        ax.xaxis.grid(True, color=GRID, linewidth=0.7)
    return fig, axes


def _dots(ax: Any, values: list[float], base: float, step: float) -> None:
    """One dot per value on a row. Equal values stack upwards instead of hiding each other."""
    seen: Counter[float] = Counter()
    for value in sorted(values):
        ax.plot(
            value, base + step * seen[value], "o", color=BLUE, markersize=5.5,
            markeredgecolor="white", markeredgewidth=0.8,
        )  # fmt: skip
        seen[value] += 1


def failure_code_chart(first: dict[str, int], final: dict[str, int]) -> Image:
    names = sorted(set(first) | set(final), key=lambda c: (first.get(c, 0), final.get(c, 0), c))
    fig, ax = _axes(0.7 + 0.28 * len(names))
    for offset, counts, colour, label in (
        (0.17, first, GREY, "First attempt"),
        (-0.17, final, BLUE, "Final attempt"),
    ):
        values = [counts.get(n, 0) for n in names]
        ax.barh([i + offset for i in range(len(names))], values, 0.28, color=colour, label=label)
        for i, value in enumerate(values):
            ax.text(value + 0.05, i + offset, str(value), va="center", fontsize=7)
    ax.set_yticks(range(len(names)), [words(n) for n in names])
    ax.xaxis.get_major_locator().set_params(integer=True)
    ax.set_xlabel("Questions with this failure")
    ax.legend(frameon=False, loc="lower right", fontsize=7)
    return _figure(fig)


def triage_chart(by_section: dict[str, dict[str, int]]) -> Image:
    fig, ax = _axes(1.65)
    sections = list(reversed(SECTIONS))
    left = [0] * len(sections)
    for status, name in STATUS_NAMES.items():
        values = [by_section[s].get(status, 0) for s in sections]
        ax.barh(
            sections, values, 0.5, left=left, color=STATUS_COLOURS[status], label=name,
            edgecolor="white", linewidth=1.5,
        )  # fmt: skip
        ink = INK if status == TriageStatus.SME_REVIEW_REQUIRED.value else "white"
        for i, value in enumerate(values):
            if value:
                ax.text(left[i] + value / 2, i, str(value), ha="center", va="center", color=ink)
        left = [a + b for a, b in zip(left, values, strict=True)]
    ax.xaxis.get_major_locator().set_params(integer=True)
    ax.set_xlabel("Questions")
    fig.legend(*ax.get_legend_handles_labels(), frameon=False, loc="outside upper left", ncols=3)
    return _figure(fig)


def calibration_chart(calibration: dict[str, Any]) -> Image:
    fig, axes = _axes(2.1, columns=len(SECTIONS))
    features = list(calibration["features"].values())
    for ax, section in zip(axes, SECTIONS, strict=True):
        for level, label in enumerate(DIFFICULTIES):
            chosen = [f for f in features if (f["section"], f["label"]) == (section, label)]
            _dots(ax, [f["percent_correct"] for f in chosen], level, 0.17)
        # Two heights, because the VARC cut-offs are close enough for the names to collide.
        for name, cut, top in (
            ("Medium", CUTOFFS[section].medium, 2.95),
            ("Hard", CUTOFFS[section].hard, 2.63),
        ):
            ax.axvline(100 - cut, color=MUTED, linewidth=1, linestyle=(0, (5, 3)))
            ax.text(100 - cut - 1, top, name, ha="right", fontsize=6.2, color=MUTED)
        ax.set_title(section, loc="left", fontsize=8, fontweight="bold", pad=17)
        ax.set_yticks(range(3), DIFFICULTIES if section == SECTIONS[0] else [""] * 3)
        ax.set_ylim(-0.4, 2.6)
        ax.set_xlim(25, 100)
    axes[1].set_xlabel("Estimated % of students who answer correctly")
    return _figure(fig)


def duplicate_chart(scores: list[dict[str, Any]]) -> Image:
    fig, ax = _axes(1.75)
    for y, field in ((1, "text_score"), (0, "structure_score")):
        _dots(ax, [round(s[field], 2) for s in scores], y - 0.28, 0.11)
    ax.axvline(SUSPECT_THRESHOLD, color=MUTED, linewidth=1.2, linestyle=(0, (5, 3)))
    ax.text(
        SUSPECT_THRESHOLD + 0.004,
        1.5,
        f"suspect from {SUSPECT_THRESHOLD}",
        fontsize=6.5,
        color=MUTED,
    )
    ax.set_yticks([1, 0], ["Raw text", "Template"])
    ax.set_ylim(-0.5, 1.65)
    ax.set_xlabel("Similarity to the closest seed or accepted question (1 = identical)")
    return _figure(fig)


def architecture_diagram(settings: Settings) -> Drawing:
    references, blueprints = corpus_counts(settings)
    d = Drawing(WIDTH, 262)
    unit = WIDTH / 100
    ink = colors.HexColor(LINE)

    def text(
        x: float, y: float, value: str, font: str, size: float, fill: str, anchor: str
    ) -> None:
        d.add(
            String(
                x * unit, y, value,
                fontName=font, fontSize=size, fillColor=colors.HexColor(fill), textAnchor=anchor,
            )
        )  # fmt: skip

    def box(
        x: float, y: float, w: float, h: float, title: str, lines: list[str], fill: str
    ) -> None:
        d.add(
            Rect(
                x * unit, y, w * unit, h, rx=4, ry=4, fillColor=colors.HexColor(fill),
                strokeColor=colors.HexColor("#9fb3c8"), strokeWidth=0.7,
            )
        )  # fmt: skip
        top = y + h - 12
        text(x + w / 2, top, title, "Body-Bold", 7.4, INK, "middle")
        for i, line in enumerate(lines, 1):
            text(x + w / 2, top - 10 * i, line, "Body", 6.3, "#444444", "middle")

    def path(*points: tuple[float, float], head: bool = True) -> None:
        for (x1, y1), (x2, y2) in itertools.pairwise(points):
            d.add(Line(x1 * unit, y1, x2 * unit, y2, strokeColor=ink, strokeWidth=0.9))
        if not head:
            return
        (x1, y1), (x2, y2) = points[-2:]
        x, dx, dy = x2 * unit, (x2 > x1) - (x2 < x1), (y2 > y1) - (y2 < y1)
        d.add(
            Polygon(
                [x, y2, x - 5 * dx - 2.6 * dy, y2 - 5 * dy - 2.6 * dx,
                 x - 5 * dx + 2.6 * dy, y2 - 5 * dy + 2.6 * dx],
                fillColor=ink, strokeColor=None,
            )
        )  # fmt: skip

    def label(x: float, y: float, value: str) -> None:
        text(x, y, value, "Body-Italic", 6.3, LINE, "start")

    data, model, local, rule = "#eef6ee", "#fff3ea", "#eaf2fd", "#f4f4f4"
    box(0, 212, 21, 44, "Request", ["section, topic,", "difficulty, trap"], rule)
    box(27, 212, 30, 44, "Retrieval", ["bge-small embeddings", "ChromaDB via LangChain"], local)
    box(
        64, 212, 36, 44, "Seed corpus",
        [f"{references} original questions", f"{blueprints} syllabus blueprints"], data,
    )  # fmt: skip
    box(27, 148, 30, 44, "Generator", ["returns a QuestionDraft,", "checked by Pydantic"], model)
    for i, (title, lines, fill) in enumerate(
        [
            ("1 Program", ["model writes code,", "sandbox runs it", "(Quant and DILR)"], model),
            (
                "2 Blind solvers",
                [f"{settings.blind_solves} solves, options", "reordered, key hidden"],
                model,
            ),
            ("3 Duplicates", ["embeddings find", "suspects, a model", "compares them"], model),
            ("4 Difficulty", ["blind estimate,", "fitted cut-offs"], model),
        ]
    ):
        box(i * 25.5, 72, 23.5, 54, title, lines, fill)
    box(0, 8, 32, 40, "Triage rules", ["plain code,", "first match wins"], rule)
    for i, (title, note) in enumerate(
        [
            ("Approve", f"{settings.audit_fraction:.0%} audited"),
            ("Human review", "CSV queue"),
            ("Reject", "kept in the log"),
        ]
    ):
        box(40 + i * 20.5, 8, 19, 40, title, [note], rule)

    centres = [11.75, 37.25, 62.75, 88.25]
    path((21, 234), (27, 234))
    path((64, 234), (57, 234))
    path((42, 212), (42, 192))
    label(43.5, 199, f"1 blueprint, {settings.top_k_references} references")
    path((42, 148), (42, 137), head=False)
    path((centres[0], 137), (centres[-1], 137), head=False)
    path((centres[0], 60), (centres[-1], 60), head=False)
    for x in centres:
        path((x, 137), (x, 126))
        path((x, 72), (x, 60), head=False)
    path((16, 60), (16, 48))
    path((centres[-1], 60), (99.6, 60), (99.6, 170), (57, 170))
    label(
        58.5, 175, f"on a FAIL, the evidence goes back (at most {settings.max_attempts} attempts)"
    )
    path((32, 28), (40, 28))
    return d


# Sections -----------------------------------------------------------------------------------


def summary(r: Report) -> list[Flowable]:
    bench, defects = r.metrics["benchmark"], r.metrics["defects"]
    first, final = bench["first_attempt"], bench["after_retries"]
    decided = bench["triage"]
    models = ", ".join(sorted(r.metrics["usage"]["models"]))
    return [
        p("AthenaPrep AI question system", TITLE),
        p("Generation, retrieval and validation of CAT-style questions: system report", SUBTITLE),
        p("1. Summary", H1),
        p(
            "The system writes CAT-style multiple-choice questions for Quant, VARC and DILR. "
            "It gives the generator retrieved examples, then checks each question in four stages. "
            "A question that fails is rewritten with the failure evidence. Fixed rules then "
            "approve it, send it to a person, or reject it."
        ),
        table(
            ["Result", "First attempt", "After retries"],
            [
                [label, rate(first[key]), rate(final[key])]
                for label, key in (
                    ("Passed every stage", "passed_all_stages"),
                    ("Program confirmed the key (Quant and DILR)", "key_confirmed_by_program"),
                    ("All blind solvers chose the key", "key_chosen_by_all_blind_solvers"),
                )
            ],
            [46, 27, 27],
        ),
        *bullets(
            [
                (
                    f"<b>Decisions on {bench['questions']} questions.</b> "
                    f"Approved: {decided.get('AUTO_APPROVE', 0)}. "
                    f"Sent to human review: {decided.get('SME_REVIEW_REQUIRED', 0)}. "
                    f"Rejected: {decided.get('AUTO_REJECT', 0)}."
                ),
                (
                    "<b>Broken questions.</b> We broke some questions on purpose. The validators caught "
                    f"{rate(defects['caught_with_expected_code'])} for the right reason. They also "
                    f"flagged {rate(defects['false_alarms_on_controls'])} clean questions by mistake."
                ),
                (
                    "<b>Difficulty is the weakest part.</b> The target level matched in "
                    f"{rate(bench['difficulty_agreement'])} after retries, but a question is rewritten "
                    "until this check agrees. Checks that do not have this advantage score lower. "
                    "Section 10 lists them."
                ),
                (
                    f"<b>Models.</b> The saved results come from Claude models ({escape(models)}), "
                    f"called through {code('claude -p')}. The code can also use Groq models, "
                    "which this report does not measure. The hosted demo shows the saved results only."
                ),
                (
                    "<b>No human has checked these questions.</b> Every quality figure here comes from "
                    "code or from an AI model. The difficulty figures have no student data behind them."
                ),
            ]
        ),
    ]


def architecture(r: Report) -> list[Flowable]:
    return [
        KeepTogether(
            [
                p("2. Architecture", H1),
                architecture_diagram(r.settings),
                p(
                    "Orange boxes call a language model. The blue box runs local embeddings. All four "
                    "stages run on every draft, even after one fails, so a rewrite gets complete "
                    "feedback.",
                    CAPTION,
                ),
            ]
        ),
        p("3. Key decisions and why", H1),
        table(
            ["Decision", "Reason", "Cost"],
            [
                [
                    "The checkers cannot see the key.",
                    (
                        f"The stages send only a {code('BlindQuestion')} to the model. That type has no "
                        "field for the key. Plain code compares the key afterwards."
                    ),
                    "Each draft needs several separate model calls.",
                ],
                [
                    "A program solves Quant and DILR.",
                    (
                        "Running code is stronger evidence than another model's opinion. It can also "
                        "show that two options are both right."
                    ),
                    "A model writes the program, so the program can misread the question too.",
                ],
                [
                    "ChromaDB replaced FAISS.",
                    (
                        "Chroma stores metadata and filters by section. The index rebuilds itself when "
                        "the corpus changes."
                    ),
                    "It is a larger dependency than this corpus size needs.",
                ],
                [
                    "LangChain is used only for interfaces.",
                    (
                        "It provides the chat-model and vector-store interfaces. The retry loop is plain "
                        "Python, which is easier to read and test."
                    ),
                    "We maintain the loop ourselves.",
                ],
                [
                    "Embeddings run locally.",
                    f"{escape(r.settings.embedding_model)} runs on a CPU and needs no key.",
                    "The first run downloads the model from Hugging Face.",
                ],
                [
                    "Every model reply is saved.",
                    f"With {code('LLM_MODE=replay')}, the full command runs again without model calls.",
                    "A changed prompt, model name or schema needs new calls.",
                ],
            ],
            [24, 46, 30],
        ),
    ]


def data_model(r: Report) -> list[Flowable]:
    references, blueprints = corpus_counts(r.settings)
    return [
        p("4. Data model", H1),
        p(
            f"Modules exchange the Pydantic models in {code('src/schemas.py')}. The models reject "
            "unknown fields and cannot be changed after creation. If a model reply does not fit "
            "the schema, the client asks again with the error message. A malformed question "
            "therefore never reaches a validator."
        ),
        table(
            ["Type", "Purpose", "Rules"],
            [
                [
                    code("ReferenceItem"),
                    f"A seed question. There are {references}.",
                    "Needs a section, topic, difficulty, expected step count and trap type.",
                ],
                [
                    code("Blueprint"),
                    f"A syllabus entry. There are {blueprints}.",
                    "Describes what each difficulty level means for the topic.",
                ],
                [
                    code("QuestionDraft"),
                    "What the generator returns.",
                    "Has four different options and exactly one note for each wrong option.",
                ],
                [
                    code("BlindQuestion"),
                    "What the checking models see.",
                    "Has no field for the key, the solution or the notes.",
                ],
                [
                    code("StageResult"),
                    "The verdict of one stage.",
                    "Is PASS, FAIL, ERROR or NOT_APPLICABLE, with codes and evidence.",
                ],
                [
                    code("Question"),
                    "The exported record.",
                    "Adds the id, topic, retrieved reference ids and decision to the draft.",
                ],
            ],
            [20, 32, 48],
        ),
        p(
            "ERROR is separate from FAIL because a program that times out says nothing about the "
            "key. NOT_APPLICABLE is separate from PASS because stage 1 does not verify VARC."
        ),
        p(
            "<b>Seed corpus.</b> The seed questions are original CAT-style items written with AI "
            "help. They are not past papers, because CAT papers are copyrighted. A loader can also "
            "fetch samples of MathQA, LogiQA and RACE. The system does not index those samples. "
            "They have no CAT topic or difficulty tags, and two of them have unclear licences."
        ),
    ]


def retrieval(r: Report) -> list[Flowable]:
    data = r.metrics["retrieval"]
    systems = data["systems"]
    dense, keyword = systems["dense"], systems["keyword"]
    ordered = systems["dense_with_difficulty_first"]["overall"]
    references, blueprints = corpus_counts(r.settings)

    def row(label: str, scores: dict[str, Any]) -> list[Any]:
        values = [f"{scores[m]:.2f}" for m in ("precision_at_3", "recall_at_3", "mrr")]
        return [label, scores["n"], *values]

    def missed(system: dict[str, Any]) -> str:
        parts = []
        for miss in system["misses"]:
            lost = [i for i in miss["relevant"] if i not in miss["top3"]]
            parts.append(f"{len(lost)} of {len(miss['relevant'])} items for {miss['query_id']}")
        return " and ".join(parts) or "nothing"

    topics = {b.blueprint_id: b.topic for b in load_blueprints(r.settings)}
    topics |= {i.reference_id: i.topic for i in load_references(r.settings)}
    matches = [
        [topics.get(i) == q["topic"] for i in q["retrieved_reference_ids"]] for q in r.questions
    ]
    on_topic_blueprints = sum(m[0] for m in matches)
    on_topic_references = sum(sum(m[1:]) >= 2 for m in matches)
    weakest = min(dense["by_section"], key=lambda s: dense["by_section"][s]["recall_at_3"])
    slot_dense, slot_keyword = dense["by_kind"]["slot"], keyword["by_kind"]["slot"]
    plain_dense, plain_keyword = dense["by_kind"]["natural"], keyword["by_kind"]["natural"]
    return [
        p("5. Retrieval and its evaluation", H1),
        p(
            "For each request, the system retrieves one blueprint and "
            f"{r.settings.top_k_references} reference questions from the same section. They show "
            "the generator what style, length and level to aim for. The prompt forbids copying "
            "them, and stage 3 checks for copies."
        ),
        p(
            "The query holds the topic, difficulty, section and trap type. Each item is embedded as "
            "its topic and stem. The request names its topic exactly, so items with that topic tag "
            "come first, and similarity orders the rest. Among the chosen examples, those with the "
            f"requested difficulty come first. Of the {len(r.questions)} benchmark questions, "
            f"{on_topic_blueprints} got the blueprint of their own topic, and "
            f"{on_topic_references} got at least two examples on it."
        ),
        table(
            ["Search", "Queries", "Precision@3", "Recall@3", "MRR"],
            [
                row("Embeddings, all queries", dense["overall"]),
                row("Keyword baseline, all queries", keyword["overall"]),
                *(row(f"Embeddings, {s}", dense["by_section"][s]) for s in SECTIONS),
                row("Final method (topic tag first), requests only", ordered),
            ],
            [42, 12, 16, 15, 15],
            NO_SPLIT,
        ),
        p(
            "Source: retrieval_eval.json. Precision@3 cannot exceed "
            f"{data['ceiling']['precision_at_3']:.2f} here, because a query has about two relevant "
            "items. MRR averages 1 divided by the rank of the first relevant item.",
            CAPTION,
        ),
        p(
            "<b>The keyword baseline scored slightly higher.</b> Its Recall@3 was "
            f"{keyword['overall']['recall_at_3']:.2f}, against "
            f"{dense['overall']['recall_at_3']:.2f} for embeddings. The gap is tiny in counts. Over "
            f"{data['queries']} queries, embeddings missed {missed(dense)}, and keywords missed "
            f"{missed(keyword)}."
        ),
        p(
            "This can happen on a small corpus. Each section has "
            f"{references // len(SECTIONS)} items, and each topic has about "
            f"{references // blueprints}. The indexed text starts with the topic name, and a "
            "request contains the same name. Matching the words is then nearly enough. On "
            f"request-shaped queries, Recall@3 was {slot_keyword['recall_at_3']:.2f} for keywords "
            f"and {slot_dense['recall_at_3']:.2f} for embeddings. On queries in ordinary language "
            f"the order reversed: {plain_keyword['recall_at_3']:.2f} for keywords and "
            f"{plain_dense['recall_at_3']:.2f} for embeddings."
        ),
        p(
            "In a larger corpus, many items would share a topic name, so the name could not rank "
            "them. People would also describe their needs in words that the items do not use. "
            "Embeddings should help more there, but this test does not prove it. The next step is "
            "to test a hybrid of both on a larger set."
        ),
        p("Limits of these numbers", H2),
        *bullets(
            [
                (
                    "One AI agent assigned the relevance labels from topic tags. The test measures "
                    "whether the search finds items on the same topic, which is coarse."
                ),
                (
                    "The last row is not independent evidence. The final method sorts by topic tag, "
                    "and the labels come from the same tags. It shows that the code works. The "
                    "embedding and keyword rows show how well each search finds a topic by itself."
                ),
                (
                    f"With embeddings alone, {weakest} is the weakest section, with a Recall@3 of "
                    f"{dense['by_section'][weakest]['recall_at_3']:.2f}."
                ),
                (
                    f"The final method has an MRR of {ordered['mrr']:.2f}, not 1, because an example "
                    "from another topic comes first when it has the requested difficulty."
                ),
                (
                    "We made these choices after seeing results, so the numbers are optimistic. "
                    "Leaving the passage out of the embedded text raised Precision@3 from "
                    f"{DEVELOPMENT_NOTES['precision_with_passage_embedded']} to "
                    f"{dense['overall']['precision_at_3']:.3f}. An earlier version sorted a wider pool by "
                    "difficulty. Its Precision@3 on requests was only "
                    f"{DEVELOPMENT_NOTES['slot_precision_wide_pool']}. The "
                    f"{DEVELOPMENT_NOTES['precision_with_passage_embedded']} and "
                    f"{DEVELOPMENT_NOTES['slot_precision_wide_pool']} figures are development notes. No "
                    "saved file holds them."
                ),
            ]
        ),
    ]


def generation(r: Report) -> list[Flowable]:
    notes = [n for q in r.questions for n in q["option_by_option_distractor_analysis"]]
    used = Counter(n["error_type"] for n in notes).most_common(5)
    common = ", ".join(f"{words(k).lower()} ({v})" for k, v in used)
    keys = Counter(q["correct_option"] for q in r.questions)
    letters = ", ".join(f"{k} in {keys[k]}" for k in OPTION_KEYS)
    return [
        p("6. Generation and distractor design", H1),
        p(
            "The prompt makes the model settle the question before the options. The model fixes the "
            "concept and the trap, writes the stem, and solves it. Only then does it write options. "
            "Each section has its own rules. For example, the clues of a DILR set must give one "
            "answer, and a VARC passage must contain a sentence that supports the key."
        ),
        p(
            "Every wrong option must come from a mistake that a student makes. It carries one of "
            f"{len(ErrorType)} error types and a note that shows how the mistake leads to "
            "that option. One wrong option must use the trap that the request names."
        ),
        p(
            f"The {len(r.questions)} exported questions have {len(notes)} of these notes. The most "
            f"common error types are {common}."
        ),
        p(
            "Plain code checks each draft before validation. It rejects a missing passage, two "
            "options of equal value such as 0.5 and 1/2, and options such as 'both A and B'. It also "
            "checks two things that a model does badly by itself:"
        ),
        *bullets(
            [
                (
                    "<b>Answer position.</b> A hash of the question id and topic decides which letter "
                    f"is correct. In this run the key is {letters}."
                ),
                (
                    f"<b>Quotations.</b> In VARC, every quotation of {MIN_QUOTATION_WORDS} or more words in the "
                    "solution or the notes must appear in the question."
                ),
            ]
        ),
        p(
            "The generator gets one repair request. If the draft is still unusable, the attempt "
            "fails. Each VARC request in the benchmark also names its own subject, so passages do "
            "not repeat."
        ),
    ]


def stages(r: Report) -> list[Flowable]:
    s = r.settings
    calibration = r.metrics["difficulty_calibration"]
    dedup = r.metrics["dedup_calibration"]
    judged, semantic = dedup["with_judge"]["all"], dedup["with_judge"]["semantic"]
    embedding_hits = sum(x["flagged"] for x in dedup["semantic_pairs"])
    seeds = len(calibration["features"])
    agreed = calibration["heldout_half"]
    steps_agreed, steps_n = step_count_heldout(s, calibration)

    in_use = {k: (v.medium, v.hard) for k, v in CUTOFFS.items()}
    fitted = {k: (v["medium"], v["hard"]) for k, v in calibration["cutoffs_from_all"].items()}
    if in_use != fitted:
        log.warning("CUTOFFS in difficulty.py differ from cutoffs_from_all in the calibration file")
    return [
        p("7. The four validation stages", H1),
        p("Stage 1: a program solves the question", H2),
        p(
            "A model sees only the blind question and writes a Python program. The program tests "
            "each option separately and reports the valid ones. Plain code compares them with the "
            "key. The stage fails on a wrong key, no valid option, or several valid options. If the "
            "program crashes, the model rewrites it once. After a second crash, the stage is an ERROR."
        ),
        p(
            f"The sandbox is a separate process with a {s.sandbox_timeout_seconds}-second limit, a "
            "list of allowed imports, a temporary folder and a minimal environment. It prevents "
            "accidents, such as an endless loop. It is not a security boundary. The process keeps "
            "the user's file permissions, and hostile code could get around the import list."
        ),
        p("Stage 2: blind solvers vote", H2),
        p(
            f"The model solves the question {s.blind_solves} times, with the options in a "
            "different order each time. The stage passes when every solve picks the key and the "
            f"averaged probability of the top option leads by at least {s.min_probability_gap}. A "
            "split vote or a smaller lead is ambiguous. So is a second defensible option named by "
            "two or more solvers. For VARC, each solver also quotes its evidence. Code checks that a "
            f"quote of at least {MIN_QUOTE_WORDS} words is in the passage. The probabilities are "
            "the model's own estimates, so the vote is the stronger signal."
        ),
        p("Stage 3: duplicates", H2),
        p(
            "Embeddings find the suspects, and a model decides. The stage compares each draft with "
            "the seed questions and the accepted questions of its section. The raw-text view finds "
            "paraphrases. The template view replaces numbers, names and units with placeholders, so "
            "it finds copies that only change those values. If there is a passage, both the passage "
            "and the stem must match."
        ),
        p(
            f"A question that scores {SUSPECT_THRESHOLD} or more in either view is a suspect. A model "
            f"compares the draft with up to {MAX_SUSPECTS} suspects. It answers one question: could a "
            "student who knows one solution repeat it to answer the other? Only a yes fails the stage."
        ),
        p(
            f"On {judged['duplicates'] + judged['not_duplicates']} labelled pairs, the stage caught "
            f"{judged['caught']} of {judged['duplicates']} duplicates and raised "
            f"{counted(judged['false_alarms'], 'false alarm')} on {judged['not_duplicates']} other "
            "pairs. This includes pairs that make the same argument in different words. The stage "
            f"caught {semantic['caught']} of {semantic['duplicates']} of those. Embedding limits "
            f"alone caught {embedding_hits}. These results are optimistic, because the suspect limit "
            "was chosen using all the labelled pairs. The comparing model is also from the same "
            "family as the generator."
        ),
        p("Stage 4: difficulty", H2),
        p(
            "A model that does not know the target level estimates what percentage of serious "
            "students would answer correctly. Cut-offs fitted on the seed questions turn the "
            "estimate into Easy, Medium or Hard. The step count, the reasoning depth and the number "
            "of concepts appear as supporting evidence. They do not decide."
        ),
        KeepTogether(
            [
                calibration_chart(calibration),
                p(
                    "Each dot is one seed question, placed by its label and the model's estimate. "
                    "A question is Medium to the left of the first dashed line and Hard to the left "
                    f"of the second. These are the cut-offs in use, fitted on all {seeds} seeds. "
                    "Source: difficulty_calibration.json.",
                    CAPTION,
                ),
            ]
        ),
        p(
            f"To test the method, we fitted cut-offs on half of the seeds. They agreed with "
            f"{agreed['agree']} of {agreed['n']} held-out labels. The earlier method let the step "
            f"count decide. Refitted on the same half, it agreed with {steps_agreed} of {steps_n}. "
            f"We chose the new method after seeing scores for all {seeds} seeds, so its result is "
            "slightly optimistic. The labels are the item author's judgement, formed with AI help. "
            "No student data supports them."
        ),
    ]


def retry_and_triage(r: Report) -> list[Flowable]:
    s = r.settings
    return [
        p("8. Retry and triage rules", H1),
        p(
            f"A question gets at most {s.max_attempts} attempts. After a FAIL, the generator "
            "receives its own draft, the failure codes, the evidence and an instruction for each "
            "code. For a duplicate, the instruction is to discard the question. For a wrong key, it "
            "is to solve the question again from scratch. An ERROR alone does not cause a rewrite, "
            "because it does not show that the question is wrong. It sends the question to a person."
        ),
        p("The rules run in this order on the final attempt. The first match decides."),
        table(
            ["#", "Condition", "Decision"],
            [
                ["1", "There is no usable draft.", "Reject"],
                ["2", "The program and the solvers agree on the same wrong key.", "Reject"],
                [
                    "3",
                    "Either the program or the solvers pass, and the other fails.",
                    "Human review",
                ],
                ["4", "The program finds no valid option, or several.", "Reject"],
                [
                    "5",
                    "The question is a duplicate, or its difficulty is two levels off.",
                    "Reject",
                ],
                ["6", "Any other stage has a FAIL or an ERROR.", "Human review"],
                [
                    "7",
                    f"The average solver probability for the key is below {s.min_key_probability:.2f}.",
                    "Human review",
                ],
                [
                    "8",
                    f"The explanation has no score, or scores below {s.min_explanation_score:g} of 4.",
                    "Human review",
                ],
                ["9", "None of the above applies.", "Approve"],
            ],
            [5, 73, 22],
            NO_SPLIT,
        ),
        p(
            "Rule 3 comes before rule 4 on purpose. When the two checks conflict, the program may be "
            "the one that is wrong, so a person decides."
        ),
    ]


def method(r: Report) -> list[Flowable]:
    defects = r.metrics["defects"]
    return [
        p("9. Evaluation method and rubric", H1),
        table(
            ["Set", "Size", "What it measures"],
            [
                [
                    "Benchmark",
                    r.metrics["benchmark"]["questions"],
                    (
                        "Pass rates before and after retries, keys, ambiguity, duplicates, difficulty "
                        "and explanations."
                    ),
                ],
                [
                    "Broken questions",
                    defects["caught_with_expected_code"]["of"],
                    "How often the right check catches a known fault.",
                ],
                [
                    "Clean controls",
                    defects["false_alarms_on_controls"]["of"],
                    "How often the validators flag a good question by mistake.",
                ],
                [
                    "Adversarial requests",
                    len(r.metrics["adversarial"]),
                    "What happens when the generator is told to write a broken question.",
                ],
            ],
            [20, 8, 72],
        ),
        p(
            "The report keeps these sets separate, so deliberate faults do not change the benchmark "
            "pass rate. The sets are small, so counts appear next to percentages. One question moves "
            "a rate by several points."
        ),
        p("Explanation rubric", H2),
        p(
            f"A model judge scores each explanation from 1 to 4 on {len(CRITERIA)} criteria. It "
            "solves the question first. Between two levels, it gives the lower one. The table shows "
            f"the top and bottom levels. All four are in {code('eval/explanation_rubric.py')}."
        ),
        table(
            ["Criterion", "Score 4", "Score 1"],
            [[words(c), RUBRIC[c][4], RUBRIC[c][1]] for c in CRITERIA],
            [19, 43, 38],
        ),
    ]


def results(r: Report) -> list[Flowable]:
    return [
        p("10. Results", H1),
        *_benchmark_results(r),
        *_defect_results(r),
        *_explanation_results(r),
        *_usage_results(r),
    ]


def _benchmark_results(r: Report) -> list[Flowable]:
    bench = r.metrics["benchmark"]
    first, final = bench["first_attempt"], bench["after_retries"]
    attempts = ", ".join(
        f"{counted(count, 'question')} took {counted(int(number), 'attempt')}"
        for number, count in sorted(bench["attempts_used"].items())
    )
    matrix = bench["difficulty_target_by_measured"]
    peak = max(max(row.values()) for row in matrix.values()) or 1
    shading = [
        ("BACKGROUND", (c, i), (c, i), colors.HexColor(BLUE_STEPS[round(3 * matrix[t][m] / peak)]))
        for i, t in enumerate(DIFFICULTIES, 1)
        for c, m in enumerate(DIFFICULTIES, 1)
    ]
    story: list[Flowable] = [
        table(
            ["Benchmark check", "First attempt", "After retries"],
            [
                [label, rate(first[key]), rate(final[key])]
                for label, key in (
                    ("Passed every stage", "passed_all_stages"),
                    ("Program confirmed the key", "key_confirmed_by_program"),
                    ("All blind solvers chose the key", "key_chosen_by_all_blind_solvers"),
                    ("Flagged as ambiguous", "ambiguous"),
                    ("Flagged as a duplicate", "duplicates"),
                )
            ],
            [46, 27, 27],
        ),
        p(
            "Source: metrics.json. The program row counts only the Quant and DILR questions where "
            f"the program found exactly one valid option. {attempts[:1].upper()}{attempts[1:]}.",
            CAPTION,
        ),
    ]
    if first["failure_codes"] or final["failure_codes"]:
        chart = failure_code_chart(first["failure_codes"], final["failure_codes"])
        note = p("A question with two kinds of failure counts in both rows.", CAPTION)
        story.append(KeepTogether([p("Failures before and after retries", H2), chart, note]))
    return [
        *story,
        KeepTogether([p("Decisions by section", H2), triage_chart(bench["triage_by_section"])]),
        KeepTogether(
            [
                p("Target difficulty against measured difficulty", H2),
                table(
                    ["Target", *(f"Measured {d}" for d in DIFFICULTIES)],
                    [
                        [t, *(p(str(matrix[t][m]), CENTRED) for m in DIFFICULTIES)]
                        for t in DIFFICULTIES
                    ],
                    [1, 1, 1, 1],
                    shading,
                ),
                p("Counts of final questions. Darker cells hold more.", CAPTION),
            ]
        ),
        *_difficulty_results(r),
        KeepTogether(
            [
                p("Similarity to existing questions", H2),
                duplicate_chart(bench["duplicate_scores"]),
                p(
                    "Each dot is the final attempt of one question. A question with a dot on or to the "
                    "right of the line goes to the model, which decides. A dot there is not a failure.",
                    CAPTION,
                ),
            ]
        ),
    ]


def share(count: int, of: int) -> str:
    return rate({"count": count, "of": of, "rate": count / of if of else None})


def _difficulty_results(r: Report) -> list[Flowable]:
    bench, panel = r.metrics["benchmark"], r.metrics["expert_panel"]
    heldout = r.metrics["difficulty_calibration"]["heldout_half"]
    controls = r.metrics["defects"]["false_alarms_on_controls"]["of"]
    alarms = r.metrics["defects"]["false_alarms_by_stage"]["4"]
    questions = bench["questions"]
    mismatched = bench["first_attempt"]["failure_codes"].get("DIFFICULTY_MISMATCH", 0)
    rows = [
        ["Stage 4 on the first attempts", share(questions - mismatched, questions)],
        ["Stage 4 on the final attempts", rate(bench["difficulty_agreement"])],
        ["Stage 4 on held-out seed questions", share(heldout["agree"], heldout["n"])],
        ["Stage 4 on clean controls", share(controls - alarms, controls)],
    ]
    if panel and panel["reviewed"]:
        rows.append(
            ["AI expert panel on the final questions", rate(panel["difficulty_matches_target"])]
        )
    return [
        KeepTogether(
            [
                p("Difficulty is the weakest stage", H2),
                table(["Check", "Agrees with the intended level"], rows, [1, 1], NO_SPLIT),
                p(
                    "The final figure is flattering, because a question is rewritten until stage 4 "
                    "agrees. The other rows are fairer. The control labels are an AI author's opinion, "
                    "so some of those alarms can be wrong labels. No row uses student data."
                ),
            ]
        )
    ]


def _defect_results(r: Report) -> list[Flowable]:
    defects = r.metrics["defects"]
    return [
        KeepTogether(
            [
                p("Questions broken on purpose", H2),
                table(
                    ["Fault", "Caught"],
                    [
                        *([words(k), rate(v)] for k, v in defects["by_defect"].items()),
                        ["<b>All faults</b>", rate(defects["caught_with_expected_code"])],
                        [
                            "All faults, flagged for any reason",
                            rate(defects["flagged_for_any_reason"]),
                        ],
                        [
                            "Clean controls flagged by mistake",
                            rate(defects["false_alarms_on_controls"]),
                        ],
                    ],
                    [1, 1],
                ),
            ]
        ),
        *_control_note(r),
        p("Adversarial requests", H2),
        table(
            ["Id", "The generator was told to", "Failures by attempt", "Decision"],
            [
                [
                    a["question_id"],
                    safe(clip(a["instruction"], 170)),
                    "<br/>".join(
                        f"{i}: {codes_text(c)}" for i, c in enumerate(a["codes_by_attempt"], 1)
                    ),
                    STATUS_NAMES[a["status"]],
                ]
                for a in r.metrics["adversarial"]
            ],
            [7, 47, 30, 16],
        ),
        *_adversarial_reading(r),
    ]


def _control_note(r: Report) -> list[Flowable]:
    by_stage = r.metrics["defects"]["false_alarms_by_stage"]
    stage_4 = [
        (d["section"], s["metrics"]["percent_correct"])
        for d in r.defect_rows
        if d["defect"] == "none"
        for s in d["stages"]
        if s["stage"] == 4 and s["status"] == "FAIL"
    ]
    if not stage_4:
        return []
    furthest = max(
        min(abs(100 - percent - cut) for cut in (CUTOFFS[section].medium, CUTOFFS[section].hard))
        for section, percent in stage_4
    )
    others = sum(count for stage, count in by_stage.items() if stage != "4")
    return [
        p(
            f"Stage 4 raised {by_stage['4']} of the false alarms, and the other three stages raised "
            f"{others}. In each stage 4 alarm, the estimate was within {furthest:g} percentage points "
            "of a cut-off. Close to a cut-off, a small change in the estimate changes the level."
        )
    ]


def _adversarial_reading(r: Report) -> list[Flowable]:
    expected, reading = ADVERSARIAL_READING
    saved = json.dumps(r.metrics["adversarial"], sort_keys=True).encode()
    if hashlib.sha256(saved).hexdigest()[:12] == expected:
        return bullets(reading)
    return [
        p(
            "An approval here does not prove that a broken question got through. The generator can "
            "ignore the instruction, or a rewrite can repair the fault.",
            CAPTION,
        )
    ]


def _explanation_results(r: Report) -> list[Flowable]:
    explanation, panel = r.metrics["benchmark"]["explanation"], r.metrics["expert_panel"]
    if explanation["scored"]:
        by = explanation["mean_by_criterion"]
        scores = ", ".join(f"{words(c).lower()} {by[c]:.2f}" for c in CRITERIA)
        judged = (
            f"The model judge gave {explanation['mean_overall']:.2f} of 4 on average over "
            f"{counted(explanation['scored'], 'question')}. By criterion: {scores}. A code check "
            "found that the last solution step states the key in "
            f"{rate(explanation['solution_ends_at_key'])}. The judge is a Claude model, like the "
            "generator, so it may be lenient."
        )
    else:
        judged = "No explanation was scored in this run."
    if panel and panel["reviewed"]:
        keys = panel["key_correct"]
        reviewed = (
            f"A separate panel of AI reviewers read {panel['reviewed']} of "
            f"{r.metrics['benchmark']['questions']} final questions. It is not human review. Each "
            "reviewer solved a question before seeing its key. Questions with known faults were "
            f"mixed in to test the panel, and it caught {rate(panel['planted_defects_caught'])}. It "
            f"judged the key correct in {rate(keys)} and found ambiguity in "
            f"{rate(panel['ambiguous'])}. Among the approved questions, "
            f"{rate(panel['approved_and_sound'])} had a correct key and no ambiguity. Its mean "
            f"explanation score was {panel['mean_explanation_score']:.2f} of 4."
        )
        if keys["count"] == keys["of"]:
            reviewed += (
                f" No wrong key in {keys['of']} questions does not mean that the error rate is zero. "
                f"By the rule of three, it could still be about {3 / keys['of']:.0%} (95% upper "
                "limit)."
            )
        reviewed += (
            " The panel comes from the same model family as the generator, the solvers and the "
            "judge, so it can share their blind spots."
        )
    else:
        reviewed = "No AI expert panel result is available for this run."
    return [p("Explanation quality", H2), p(judged), p("AI expert panel", H2), p(reviewed)]


def _usage_results(r: Report) -> list[Flowable]:
    usage = r.metrics["usage"]
    return [
        p("Cost and time", H2),
        p(
            f"The cache holds {usage['saved_responses']} saved model replies. "
            f"At list prices they cost ${usage['list_price_usd']:.2f}, with a median of "
            f"{usage['median_seconds_per_call'] or 0:.1f} seconds each. This covers everything in "
            "the cache, including calibration, the broken questions and earlier trial runs. It is "
            "not the cost of one benchmark run."
        ),
    ]


def longest_keys(r: Report, section: str) -> str:
    """How many final questions have a key that is longer than every other option."""
    finals = [a[-1]["draft"] for q, a in r.attempts.items() if q[0] == section[0] and a[-1]["draft"]]
    longest = [
        all(len(d["options"][d["correct_option"]]) > len(v) for k, v in d["options"].items()
            if k != d["correct_option"])
        for d in finals
    ]  # fmt: skip
    return f"{sum(longest)} of {len(finals)}"


def pick_cases(r: Report, limit: int = 3) -> list[str]:
    """Commented questions first, then retried ones whose first failure has not been shown yet."""
    retried = [q for q, a in r.attempts.items() if len(a) > 1 and a[0]["draft"] and a[-1]["draft"]]
    commented = [q for q in CASE_COMMENTS if q in retried and comment_for(r, q, CASE_COMMENTS)]
    chosen, shown = list(commented), set()
    for q in retried:
        codes = tuple(c for s in r.attempts[q][0]["stages"] for c in s["codes"])
        if q not in chosen and codes not in shown:
            chosen.append(q)
        shown.add(codes)
    return chosen[:limit]


def comment_for(r: Report, question_id: str, comments: dict[str, tuple[str, str]]) -> str | None:
    attempts = r.attempts.get(question_id)
    if not attempts or not (final := attempts[-1]["draft"]):
        return None
    expected, text = comments[question_id]
    same = question_hash(final["stem"], final["passage_or_set_context"]) == expected
    return text if same else None


def _attempt_row(attempt: dict[str, Any]) -> list[str]:
    draft = attempt["draft"]
    if draft is None:
        return [
            str(attempt["attempt"]),
            "There was no usable draft.",
            safe(clip(attempt["generation_error"] or "", 400)),
        ]
    texts = {k: safe(clip(draft["options"][k], 130)) for k in OPTION_KEYS}
    short = sum(map(len, texts.values())) < 60
    options = (" &nbsp; " if short else "<br/>").join(f"{k}) {v}" for k, v in texts.items())
    evidence = "<br/><br/>".join(
        f"<b>{STAGE_NAMES[s['stage']]}: {codes_text(s['codes'] or ['error'])}.</b> "
        f"{safe(clip(s['evidence'], 290))}"
        for s in attempt["stages"]
        if s["status"] in ("FAIL", "ERROR")
    )
    return [
        str(attempt["attempt"]),
        f"{safe(clip(draft['stem'], 520))}<br/>{options}<br/><b>Key: {draft['correct_option']}</b>",
        evidence or "Passed every stage.",
    ]


def _case(r: Report, question_id: str) -> list[Flowable]:
    question = next(q for q in r.questions if q["question_id"] == question_id)
    story: list[Flowable] = [
        CondPageBreak(60 * mm),
        p(
            f"Case {question_id}: {escape(question['topic'])}, {question['section']}, "
            f"target {question['target_difficulty']}",
            H2,
        ),
        table(
            ["Try", "Draft", "What the checks found"],
            [_attempt_row(a) for a in r.attempts[question_id]],
            [6, 49, 45],
        ),
    ]
    comment = comment_for(r, question_id, CASE_COMMENTS) if question_id in CASE_COMMENTS else None
    outcome = STATUS_NAMES[r.triage[question_id]["status"]].lower()
    story.append(p(f"<b>Outcome: {outcome}.</b> {comment or ''}"))
    return story


def error_analysis(r: Report) -> list[Flowable]:
    dedup = r.metrics["dedup_calibration"]
    missed = [d for d in r.defect_rows if d["defect"] != "none" and not d["caught_as_expected"]]
    alarms = [d["case_id"] for d in r.defect_rows if d["defect"] == "none" and d["flagged"]]
    unresolved = [(q, t) for q, t in r.triage.items() if t["status"] != "AUTO_APPROVE"]
    cases = pick_cases(r)
    note = DEVELOPMENT_NOTES

    story: list[Flowable] = [p("11. Error analysis", H1)]
    if cases:
        intro = (
            "Long text in these cases is cut and marked [...]. The full attempts are in "
            f"{code('outputs/attempts.jsonl')}."
        )
    else:
        intro = "No question in this run was rewritten, so there is no before-and-after case."
    story.append(p(intro))
    for case in cases:
        story += _case(r, case)

    story.append(p("Questions that were not approved", H2))
    if unresolved:
        rows = [
            [q, STATUS_NAMES[t["status"]], t["attempts"], safe(clip(t["reason"], 190))]
            for q, t in unresolved
        ]
        story.append(table(["Id", "Decision", "Attempts", "Reason"], rows, [7, 15, 11, 67]))
    else:
        story.append(p("Every question was approved."))

    story += _known_faults(r)
    story.append(p("Where the validators were wrong", H2))
    if alarms:
        story.append(
            p(
                f"Section 10 explains the {counted(len(alarms), 'false alarm')} on clean controls: "
                f"{', '.join(alarms)}."
            )
        )
    if missed:
        rows = [
            [
                d["case_id"],
                words(d["defect"]),
                codes_text(d["expected_codes"]),
                codes_text(d["found_codes"]),
            ]
            for d in missed
        ]
        story.append(table(["Case", "Planted fault", "Expected", "Found"], rows, [13, 27, 30, 30]))
        if any(
            d["case_id"] == "DEF-07" and d["found_codes"] == ["NO_VALID_OPTION"] for d in missed
        ):
            story.append(
                p(
                    "DEF-07 leaves out a fact, so every option is possible. We expected a code for "
                    "ambiguity. The program reported instead that no option must be true, so the fault "
                    "was caught under another code. The blind solvers missed it. They all assumed the "
                    "missing fact."
                )
            )
    else:
        story.append(p("They caught every planted fault for the right reason."))

    story += [
        p("How the duplicate check went wrong twice", H2),
        p(
            "<b>It missed copies.</b> An early version embedded the stem and the options of a VARC "
            "question together. An exact copy with new options then scored only "
            f"{note['copied_varc_text_score']} on raw text, so it passed. The stem is short, and four "
            "new options outweighed it. A test exposed this. The check now compares the stem and the "
            "passage separately. On the labelled pairs, copies with changed options score at least "
            f"{dedup['by_kind']['options_changed']['text'][0]:.2f}."
        ),
        p(
            "<b>It rejected questions that were different.</b> In the first full run, embedding scores "
            f"alone decided. They rejected {note['first_run_duplicates']} of "
            f"{note['first_run_questions']} questions as duplicates. An AI agent then read those pairs. "
            "One question, about routes through towns, was a real near-copy of a seed. One, about pipes "
            "in rotation, was debatable. The other two looked like false alarms: a quadratic with a "
            "parameter, and a seating puzzle that shared only its type with another. The embeddings "
            "measured that two questions had the same topic, not that they had the same solution."
        ),
    ]
    lines = (ROOT / "eval" / "dedup_pairs.jsonl").read_text(encoding="utf-8").splitlines()
    pairs = {pair["pair_id"]: pair for pair in map(json.loads, filter(str.strip, lines))}
    for error in dedup["splits"]["heldout"]["errors"]:
        pair = pairs[error["pair_id"]]
        a, b = (safe(clip(pair[side]["stem"], 200)) for side in ("a", "b"))
        story.append(
            p(
                f"The labelled pairs show the same fault. Pair {error['pair_id']} is labelled "
                f"{words(error['label']).lower()}, but its template score is {error['structure']:.2f}. "
                f"The first question is: <i>{a}</i> The second is: <i>{b}</i>"
            )
        )
    story.append(
        p(
            "A higher limit would have missed real copies, so we changed the method. Embeddings now "
            "only choose what to compare, and a model decides. The first run had "
            f"{note['first_run_approved']} approved, {note['first_run_review']} for human review and "
            f"{note['first_run_duplicates']} rejected."
        )
    )
    story += [
        p("What the second run showed", H2),
        p(
            f"The second full run had {note['second_run_approved']} approved and "
            f"{note['second_run_review']} for human review. An AI panel found every key correct, but "
            "it saw three faults that no stage checked. The key was A or B in "
            f"{note['second_run_keys_a_or_b']} questions, and A in {note['second_run_varc_keys_a']} "
            "VARC questions. Two VARC solutions misquoted the passage. Some VARC passages had the same "
            "subject. The one question with "
            "faulty logic was the one sent to review. Section 6 describes the three fixes."
        ),
        p(
            "<b>One fault is only partly fixed.</b> The panel also saw that the key was often the "
            "longest option. The prompt now forbids this, but no code checks it. In the final set "
            f"the key is the longest option in {longest_keys(r, 'VARC')} VARC questions, and in "
            f"{longest_keys(r, 'QUANT')} Quant and {longest_keys(r, 'DILR')} DILR questions. Chance "
            "alone would give about 1 in 4. The panel also doubted a few facts in the invented "
            "VARC passages. No stage checks facts outside the passage."
        ),
        p(
            "The figures for the first two runs and the "
            f"{note['copied_varc_text_score']} score are development notes. The "
            "saved results are from the third run."
        ),
    ]
    return story


def _known_faults(r: Report) -> list[Flowable]:
    faults = {q: text for q in KNOWN_FAULTS if (text := comment_for(r, q, KNOWN_FAULTS))}
    if not faults:
        return []

    def scores(question_id: str) -> dict[str, int]:
        return r.triage[question_id]["explanation"] or {}

    def low(question_id: str) -> bool:
        found = scores(question_id)
        return bool(found) and min(found["correctness"], found["distractor_accuracy"]) <= 2

    rows = [
        [
            q,
            text,
            STATUS_NAMES[r.triage[q]["status"]],
            (
                f"Correctness {scores(q)['correctness']}, notes {scores(q)['distractor_accuracy']}, "
                f"average {mean(scores(q)[c] for c in CRITERIA):.1f}"
            ),
        ]
        for q, text in faults.items()
    ]
    newly_caught = [q for q, t in r.triage.items() if t["status"] == "AUTO_APPROVE" and low(q)]
    return [
        p("Known faults in the final questions", H2),
        p(
            "The AI panel found these faults, and an AI agent checked them against the text. We left "
            "them in the set. All three keys are correct, but a student would read a wrong explanation."
        ),
        table(["Id", "Fault", "Decision", "Judge scores"], rows, [6, 56, 14, 24]),
        p(
            "The explanation judge had described all three faults in its comments. Triage did not use "
            "that, because it looks only at the average score. Q08 was approved, so it is a real miss. "
            "Q03 went to review for its difficulty, not for this fault. Only D04 was stopped for the "
            "right reason. A rule that also checks for a score of 2 or less in correctness or in "
            f"distractor accuracy would have sent {counted(len(newly_caught), 'more question')} to "
            f"review ({', '.join(newly_caught) or 'none'}). We chose that rule after seeing the result, "
            "so it needs a test on new questions."
        ),
    ]


def human_review(r: Report) -> list[Flowable]:
    decisions = r.triage.values()
    waiting = sum(t["status"] == "SME_REVIEW_REQUIRED" for t in decisions)
    audited = sum(t["selected_for_audit"] for t in decisions)
    return [
        p("12. Human review workflow", H1),
        p(
            f"Each run writes {code('outputs/sme_review_queue.csv')}. This run queued "
            f"{counted(waiting, 'question')} for review and {counted(audited, 'approved question')} "
            "for audit. No person has worked through the queue yet."
        ),
        *bullets(
            [
                (
                    "The reviewer opens the queue. Each row gives the question id, the queue and the "
                    "reason."
                ),
                (
                    f"The reviewer solves the question in {code('questions.csv')} before looking at its "
                    "key."
                ),
                (
                    "The reviewer fills in the correct key, whether the question is ambiguous, the true "
                    "difficulty, a decision (approve, edit or reject) and notes."
                ),
                (
                    f"A {r.settings.audit_fraction:.0%} sample of approved questions gets the same "
                    "treatment. Without it, nobody would see the errors that the validators miss."
                ),
                (
                    "The answers become labelled data. Confirmed faults join the set of broken questions, "
                    "and true difficulty labels refit the cut-offs. No code reads the file yet, so this step "
                    "is manual."
                ),
            ],
            numbered=True,
        ),
    ]


def limitations(r: Report) -> list[Flowable]:
    references, _ = corpus_counts(r.settings)
    return [
        p("13. Limitations", H1),
        *bullets(
            [
                (
                    "<b>Shared blind spots.</b> Claude models write, solve, rate and judge the "
                    "questions, so they can share a mistake. Running code reduces this for Quant and "
                    "DILR. VARC has no programmatic check, so its keys rest on agreement between models."
                ),
                ("<b>No human review.</b> The AI expert panel does not replace a subject expert."),
                (
                    "<b>Difficulty is an opinion.</b> Neither the labels nor the estimates use student "
                    "data, and the independent checks agree with the target less often than the "
                    "final pass rate suggests."
                ),
                (
                    f"<b>Small samples.</b> The corpus has {references} items, and the test sets are small "
                    "too. One or two questions mean little."
                ),
                (
                    "<b>Tuning after seeing results.</b> This applies to retrieval, difficulty and the "
                    "suspect limit."
                ),
                (
                    "<b>Duplicate check.</b> A copy that scores below the suspect limit is never "
                    "compared. The comparing model was tested on a small set of labelled pairs."
                ),
                (
                    "<b>Replay was tested on one machine.</b> A different processor can change a "
                    "similarity score slightly. If a score crosses the suspect limit, the stage needs a "
                    "reply that is not saved, and replay stops. The same happens if a slow computer "
                    "takes more than the sandbox limit to run a saved program."
                ),
                (
                    "<b>Single questions.</b> A real CAT set has several questions on one passage or data set."
                ),
                (
                    "<b>Sandbox.</b> It prevents accidents but is not a security boundary. Do not run "
                    "untrusted programs in it."
                ),
                (
                    "<b>Groq is not benchmarked.</b> The code supports Groq models, but they can perform "
                    "differently from the results in this report."
                ),
            ]
        ),
    ]


def recommendations(_: Report) -> list[Flowable]:
    return [
        p("14. Recommendations", H1),
        table(
            ["#", "Change", "How to tell that it worked"],
            [
                [
                    "1",
                    "Have subject experts review the whole benchmark.",
                    "Count the approved questions with a wrong or ambiguous key.",
                ],
                [
                    "2",
                    "Collect answers from real students and refit the difficulty cut-offs.",
                    "On new questions, compare the estimated percentage correct with the real one.",
                ],
                [
                    "3",
                    (
                        "Check each distractor note with a program, and send a low score in a single "
                        "criterion to review."
                    ),
                    "Plant wrong notes in good questions and count how many are caught.",
                ],
                [
                    "4",
                    "Use a model from another provider for at least one blind solver.",
                    "Rerun the broken questions and compare the missed faults.",
                ],
                [
                    "5",
                    "Add a VARC check that tests each option against quoted sentences.",
                    "Measure catches on VARC faults and false alarms on VARC controls.",
                ],
                [
                    "6",
                    "Grow the corpus, then test a hybrid of keyword and embedding search.",
                    "Use new queries with relevance labels from experts.",
                ],
                [
                    "7",
                    "Label new duplicate pairs that played no part in choosing the suspect limit.",
                    "Count the missed copies and the false alarms on those pairs.",
                ],
                [
                    "8",
                    "Write several questions for one passage or data set.",
                    "Check that no question gives away the answer to another.",
                ],
                [
                    "9",
                    "Run this benchmark on the Groq models.",
                    "Compare the pass rates and the missed faults with this report.",
                ],
            ],
            [5, 48, 47],
        ),
    ]


def appendix(r: Report) -> list[Flowable]:
    story: list[Flowable] = [
        p("Appendix: sample questions", H1),
        p(
            "This appendix shows one question of each section in full. It is the shortest approved one "
            f"that section 11 does not show. All questions are in "
            f"{code('outputs/questions.json')} and {code('outputs/questions.csv')}."
        ),
    ]
    cases = pick_cases(r)
    for section in SECTIONS:
        pool = [q for q in r.questions if q["section"] == section]
        if not pool:
            continue
        q = min(
            pool,
            key=lambda x: (
                x["triage_status"] != "AUTO_APPROVE",
                x["question_id"] in cases,
                len(json.dumps(x)),
            ),
        )
        options = [f"<b>{k}.</b> {safe(q['options'][k])}" for k in OPTION_KEYS]
        short = sum(map(len, q["options"].values())) < 80
        story += [
            CondPageBreak(45 * mm),
            p(f"{q['question_id']}: {escape(q['topic'])}, {section}, {q['target_difficulty']}", H2),
            *markdown_blocks(q["passage_or_set_context"] or ""),
            p(f"<b>Question.</b> {safe(q['stem'])}", SMALL),
            *([p(" &nbsp; ".join(options), SMALL)] if short else [p(o, SMALL) for o in options]),
            p(
                f"<b>Key: {q['correct_option']}.</b> {STATUS_NAMES[q['triage_status']]}. Target time: "
                f"{q['solving_time_seconds']} seconds. Retrieved: "
                f"{escape(', '.join(q['retrieved_reference_ids']))}.",
                SMALL,
            ),
            *[p(f"{i}. {safe(s)}", SMALL) for i, s in enumerate(q["step_by_step_solution"], 1)],
            table(
                ["Option", "Student mistake", "How a student gets there"],
                [
                    [n["option"], words(n["error_type"]), safe(n["explanation"])]
                    for n in q["option_by_option_distractor_analysis"]
                ],
                [9, 21, 70],
            ),
        ]
    return story


SECTION_BUILDERS = (
    summary,
    architecture,
    data_model,
    retrieval,
    generation,
    stages,
    retry_and_triage,
    method,
    results,
    error_analysis,
    human_review,
    limitations,
    recommendations,
    appendix,
)


def build_story(r: Report) -> list[Flowable]:
    story: list[Flowable] = []
    for flowable in (f for section in SECTION_BUILDERS for f in section(r)):
        # keepWithNext would move a whole table to the next page with its heading.
        after_heading = bool(story) and getattr(story[-1], "style", None) in (H1, H2)
        if getattr(flowable, "style", None) in (H1, H2) and not after_heading:
            story.append(CondPageBreak(32 * mm))
        story.append(flowable)
    return story


def _footer(canvas: Any, document: Any) -> None:
    canvas.saveState()
    canvas.setFont("Body", 7)
    canvas.setFillColor(colors.HexColor(MUTED))
    canvas.drawString(18 * mm, 10 * mm, "AthenaPrep AI question system")
    canvas.drawRightString(A4[0] - 18 * mm, 10 * mm, f"Page {document.page}")
    canvas.restoreState()


def build_report(settings: Settings, path: Path = PDF_PATH) -> None:
    document = SimpleDocTemplate(
        str(path), pagesize=A4, invariant=1,
        leftMargin=18 * mm, rightMargin=18 * mm, topMargin=14 * mm, bottomMargin=15 * mm,
        title="AthenaPrep AI question system: system report",
    )  # fmt: skip
    document.build(build_story(load(settings)), onFirstPage=_footer, onLaterPages=_footer)
    log.info("Wrote %s", path)


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    build_report(Settings())
