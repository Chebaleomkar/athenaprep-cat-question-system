"""Command line: python -m src.run_pipeline --count 24 --export-report"""

from __future__ import annotations

import argparse
import json
import logging
import sys
from concurrent.futures import ThreadPoolExecutor

from src.config import ROOT, Settings
from src.export import export_results
from src.llm.client import LLMUnavailable, build_llm
from src.pipeline import QuestionResult, run_slot
from src.retrieval.corpus import load_references
from src.retrieval.embedder import get_embeddings
from src.retrieval.index import Retriever
from src.schemas import Section, Slot
from src.validator.dedup import DedupIndex

log = logging.getLogger("athenaprep")


def load_slots(key: str) -> list[Slot]:
    plan = json.loads((ROOT / "eval" / "benchmark_plan.json").read_text(encoding="utf-8"))
    return [Slot.model_validate(s) for s in plan[key]]


SECTIONS: tuple[Section, ...] = ("QUANT", "VARC", "DILR")


def pick(slots: list[Slot], count: int) -> list[Slot]:
    """Takes slots from each section in turn, so a small run still covers all three."""
    sections = [[s for s in slots if s.section == name] for name in SECTIONS]
    rounds = max(len(s) for s in sections)
    mixed = [section[i] for i in range(rounds) for section in sections if i < len(section)]
    return mixed[:count]


def run(settings: Settings, slots: list[Slot]) -> list[QuestionResult]:
    """Runs sections in parallel and slots within a section in order.

    Duplicate checks depend on what was accepted earlier, so a fixed order per section
    keeps every prompt, and therefore offline replay, identical between runs.
    """
    llm = build_llm(settings)
    embeddings = get_embeddings(settings)
    retriever = Retriever(settings, embeddings)
    references = load_references(settings)
    retrieved = {slot.question_id: retriever.retrieve(slot) for slot in slots}

    def run_section(section: Section) -> list[QuestionResult]:
        dedup = DedupIndex(settings, embeddings, references)
        return [
            run_slot(llm, settings, retrieved[slot.question_id], dedup, slot)
            for slot in slots
            if slot.section == section
        ]

    with ThreadPoolExecutor(max_workers=len(SECTIONS)) as pool:
        return [result for group in pool.map(run_section, SECTIONS) for result in group]


def main() -> int:
    slots = load_slots("benchmark")
    parser = argparse.ArgumentParser(description="Generate and validate CAT-style questions")
    parser.add_argument("--count", type=int, default=len(slots), help="how many questions")
    parser.add_argument(
        "--export-report", action="store_true", help="also run the evaluation and build the PDF"
    )
    args = parser.parse_args()
    if not 1 <= args.count <= len(slots):
        parser.error(f"--count must be between 1 and {len(slots)}")
    if args.export_report and args.count != len(slots):
        parser.error(f"--export-report needs the full benchmark (--count {len(slots)})")

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s %(message)s")
    for noisy in ("httpx", "chromadb", "sentence_transformers"):
        logging.getLogger(noisy).setLevel(logging.WARNING)

    settings = Settings()
    try:
        results = run(settings, pick(slots, args.count))
        export_results(settings, results)
        if args.export_report:
            from docs.build_report import build_report
            from eval.run_eval import run_evaluation

            run_evaluation(settings, results)
            build_report(settings)
    except LLMUnavailable as error:
        log.error("Stopped: %s", error)
        return 1
    log.info("Results written to %s", settings.outputs_dir)
    return 0


if __name__ == "__main__":
    sys.exit(main())
