"""Download small samples of public datasets and normalise them to one JSONL layout.

    python -m src.retrieval.load_public --dataset all --limit 50

These are not ReferenceItems. They carry no CAT topic, difficulty or trap tags, so they are
kept in data/public (gitignored) and are not indexed unless someone opts in.
Downloaded files are untrusted: they are only parsed, never executed or extracted to disk.
"""

from __future__ import annotations

import argparse
import io
import json
import re
import urllib.parse
import urllib.request
import zipfile
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, ConfigDict

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_OUT = ROOT / "data" / "public"

MATHQA_URL = "https://math-qa.github.io/math-QA/data/MathQA.zip"
LOGIQA_URL = "https://raw.githubusercontent.com/lgw863/LogiQA-dataset/master/Test.txt"
RACE_ROWS_URL = "https://datasets-server.huggingface.co/rows"

MAX_DOWNLOAD_BYTES = 64 * 1024 * 1024
RACE_PAGE_ROWS = 25

LICENCE_NOTES = {
    "mathqa": "MathQA: Apache-2.0, as stated on its Hugging Face page.",
    "logiqa": "LogiQA: licence not found. Treat as research-only and do not redistribute.",
    "race": "RACE: the Hugging Face licence tag is 'other'. Treat as research-only and do not redistribute.",
}


class PublicItem(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    dataset: Literal["mathqa", "logiqa", "race"]
    item_id: str
    question: str
    context: str | None = None
    options: list[str]
    answer: str
    rationale: str | None = None
    category: str | None = None


def _fetch(url: str, timeout: int = 180) -> bytes:
    request = urllib.request.Request(url, headers={"User-Agent": "question-corpus-loader"})
    with urllib.request.urlopen(request, timeout=timeout) as response:
        data = response.read(MAX_DOWNLOAD_BYTES + 1)
    if len(data) > MAX_DOWNLOAD_BYTES:
        raise ValueError(f"{url} is larger than {MAX_DOWNLOAD_BYTES} bytes")
    return data


def _spread(items: list, limit: int) -> list:
    """Evenly spaced sample, so the result is not just the first few entries."""
    if limit >= len(items):
        return items
    step = len(items) / limit
    return [items[int(i * step)] for i in range(limit)]


_MATHQA_OPTION = re.compile(r"([a-e]) \) (.*?)(?= , [a-e] \) |$)")


def parse_mathqa(raw_json: bytes, limit: int) -> list[PublicItem]:
    rows = json.loads(raw_json)
    items: list[PublicItem] = []
    for i, row in enumerate(_spread(rows, limit)):
        options = [text.strip() for _, text in _MATHQA_OPTION.findall(row["options"])]
        answer = str(row["correct"]).strip().upper()
        if len(options) < 2 or answer not in "ABCDE":
            continue
        items.append(
            PublicItem(
                dataset="mathqa",
                item_id=f"mathqa-{i}",
                question=row["Problem"].strip(),
                options=options,
                answer=answer,
                rationale=str(row.get("Rationale", "")).strip() or None,
                category=row.get("category"),
            )
        )
    return items


def load_mathqa(limit: int) -> list[PublicItem]:
    with zipfile.ZipFile(io.BytesIO(_fetch(MATHQA_URL))) as archive:
        names = [n for n in archive.namelist() if n.endswith("test.json") and ".." not in n]
        if not names:
            raise ValueError(f"no test.json in MathQA.zip, found {archive.namelist()[:10]}")
        info = archive.getinfo(names[0])
        if info.file_size > MAX_DOWNLOAD_BYTES:
            raise ValueError("test.json is unexpectedly large")
        return parse_mathqa(archive.read(info), limit)


def parse_logiqa(text: str, limit: int) -> list[PublicItem]:
    """Each example is: blank line, answer letter, passage, question, four 'A.' option lines."""
    lines = text.replace("\r\n", "\n").split("\n")
    examples: list[list[str]] = []
    i = 0
    while i + 7 < len(lines):
        if lines[i].strip() == "" and lines[i + 1].strip() in {"a", "b", "c", "d"}:
            examples.append(lines[i + 1 : i + 8])
            i += 8
        else:
            i += 1
    items: list[PublicItem] = []
    for n, block in enumerate(_spread(examples, limit)):
        letter, passage, question, *opts = block
        if not all(re.match(r"^[A-D]\.", o) for o in opts):
            continue
        items.append(
            PublicItem(
                dataset="logiqa",
                item_id=f"logiqa-{n}",
                question=question.strip(),
                context=passage.strip(),
                options=[o[2:].strip() for o in opts],
                answer=letter.strip().upper(),
            )
        )
    return items


def load_logiqa(limit: int) -> list[PublicItem]:
    return parse_logiqa(_fetch(LOGIQA_URL).decode("utf-8", errors="replace"), limit)


def _race_page(offset: int, length: int) -> dict:
    query = urllib.parse.urlencode(
        {
            "dataset": "ehovy/race",
            "config": "all",
            "split": "test",
            "offset": offset,
            "length": length,
        }
    )
    return json.loads(_fetch(f"{RACE_ROWS_URL}?{query}", timeout=60))


def parse_race_rows(rows: list[dict]) -> list[PublicItem]:
    items: list[PublicItem] = []
    for entry in rows:
        row = entry["row"]
        if len(row["options"]) != 4 or row["answer"] not in {"A", "B", "C", "D"}:
            continue
        items.append(
            PublicItem(
                dataset="race",
                item_id=f"race-{row['example_id']}-{entry['row_idx']}",
                question=row["question"].strip(),
                context=row["article"].strip(),
                options=[o.strip() for o in row["options"]],
                answer=row["answer"],
            )
        )
    return items


def load_race(limit: int) -> list[PublicItem]:
    """Uses the datasets-server rows API, so no parquet reader is needed."""
    first = _race_page(0, 1)
    total = int(first["num_rows_total"])
    pages = max(1, -(-limit // RACE_PAGE_ROWS))
    rows: list[dict] = []
    for p in range(pages):
        length = min(RACE_PAGE_ROWS, limit - p * RACE_PAGE_ROWS)
        offset = int(p * (total - RACE_PAGE_ROWS) / max(1, pages - 1)) if pages > 1 else 0
        rows.extend(_race_page(offset, length)["rows"])
    return parse_race_rows(rows)[:limit]


LOADERS = {"mathqa": load_mathqa, "logiqa": load_logiqa, "race": load_race}


def write_jsonl(path: Path, items: list[PublicItem]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        for item in items:
            handle.write(item.model_dump_json() + "\n")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--dataset", choices=[*LOADERS, "all"], default="all")
    parser.add_argument("--limit", type=int, default=50, help="items per dataset")
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    args = parser.parse_args()
    for name in LOADERS if args.dataset == "all" else [args.dataset]:
        items = LOADERS[name](args.limit)
        target = args.out / f"{name}.jsonl"
        write_jsonl(target, items)
        print(f"{name}: wrote {len(items)} items to {target}")
        print(f"  licence: {LICENCE_NOTES[name]}")


if __name__ == "__main__":
    main()
