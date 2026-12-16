"""Read and validate the JSONL corpus. Every line is parsed into its Pydantic type."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import TypeVar

from pydantic import BaseModel, ValidationError

from src.config import Settings
from src.schemas import Blueprint, ReferenceItem

T = TypeVar("T", bound=BaseModel)


class CorpusError(ValueError):
    """A corpus line is malformed. The message names the file and the line."""


def read_jsonl(path: Path, model: type[T]) -> list[T]:
    items: list[T] = []
    with path.open(encoding="utf-8") as handle:
        for line_no, line in enumerate(handle, start=1):
            if not line.strip():
                continue
            try:
                items.append(model.model_validate_json(line))
            except ValidationError as exc:
                raise CorpusError(f"{path}:{line_no}: {exc}") from exc
    return items


def _reject_repeats(items: list[T], id_field: str, source: str) -> None:
    seen: set[str] = set()
    for item in items:
        value = getattr(item, id_field)
        if value in seen:
            raise CorpusError(f"{source}: duplicate {id_field} {value!r}")
        seen.add(value)


def load_references(settings: Settings) -> list[ReferenceItem]:
    items: list[ReferenceItem] = []
    for path in sorted(settings.seed_dir.glob("*.jsonl")):
        items.extend(read_jsonl(path, ReferenceItem))
    _reject_repeats(items, "reference_id", str(settings.seed_dir))
    return items


def load_blueprints(settings: Settings) -> list[Blueprint]:
    items = read_jsonl(settings.blueprints_path, Blueprint)
    _reject_repeats(items, "blueprint_id", str(settings.blueprints_path))
    return items


def corpus_hash(references: list[ReferenceItem], blueprints: list[Blueprint], salt: str) -> str:
    """Stable fingerprint of everything the index is derived from."""
    payload = {
        "salt": salt,
        "references": sorted(
            (r.model_dump(mode="json") for r in references), key=lambda d: d["reference_id"]
        ),
        "blueprints": sorted(
            (b.model_dump(mode="json") for b in blueprints), key=lambda d: d["blueprint_id"]
        ),
    }
    blob = json.dumps(payload, sort_keys=True, ensure_ascii=False)
    return hashlib.sha256(blob.encode("utf-8")).hexdigest()
