# AthenaPrep AI Engineer (Retrieval & Evaluation) — System Specification

## Role & Context
Building a production-grade CAT/OMET question generation, retrieval-grounding, and multi-stage validation pipeline for AthenaPrep (deadline: 23-12-2026).

## Architecture & Deliverables
1. **Repo Structure (`src/`, `data/`, `eval/`, `outputs/`, `docs/`, `tests/`):**
   - Python 3.11+, Pydantic v2, type hints, structured logging, `.env.example` (OpenAI-compatible APIs + local HuggingFace embedding fallback).
   - Single end-to-end CLI entrypoint: `python -m src.run_pipeline --count 24 --export-report`.
2. **Retrieval & Grounding (`src/retrieval/`):**
   - ChromaDB/FAISS vector index with curated CAT-style PYQ seed dataset across **Quant, VARC, DILR** (tagged by `section`, `topic`, `difficulty`, `expected_steps`, `trap_type`), plus loader script for public datasets (MathQA, LogiQA, RACE).
   - Top-k retrieval of syllabus blueprints and reference PYQs to anchor style and difficulty.
3. **Structured Generation (`src/generator/`):**
   - Strict Pydantic schema: `question_id`, `section`, `topic`, `target_difficulty`, `stem`, `passage_or_set_context`, `options` (A-D), `correct_option`, `step_by_step_solution`, `option_by_option_distractor_analysis`, `solving_time_seconds`, `retrieved_reference_ids`, `triage_status`.
   - Intentional distractor engineering mapping each wrong option to realistic CAT student errors (unit mismatch, boundary off-by-one, VARC scope shift).
4. **Multi-Stage Validator + Self-Correction Loop (`src/validator/`):**
   - **Stage 1 (Programmatic Math/Logic):** Sandboxed Python (`sympy`/constraint solver) independently solves Quant/DILR without seeing the answer key.
   - **Stage 2 (Blind Solver Ambiguity Check):** Strip answer key; second verifier pass solves blind. Flag `AMBIGUOUS` if non-unique or close option probabilities.
   - **Stage 3 (Semantic + Structural Deduplication):** Embedding similarity on both raw text and abstracted problem template against reference corpus and prior outputs.
   - **Stage 4 (Difficulty Calibration):** Verify actual step count, reasoning depth, and concept intersection against `Easy / Medium / Hard` label.
   - **Retry Loop:** Auto-regenerate up to N times with structured validator error feedback on failure.
5. **Evaluation Harness (`eval/`):**
   - Generate 24+ benchmark questions (8 Quant, 8 VARC, 8 DILR across Easy/Medium/Hard), including adversarial prompts to showcase validator catches.
   - Export quantitative report (pass rates pre/post retry, math accuracy, ambiguity rate, duplicate distribution, difficulty confusion matrix) + JSON/CSV datasets.
6. **HITL Triage & Docs (`docs/`):**
   - Confidence routing (`AUTO_APPROVE`, `SME_REVIEW_REQUIRED`, `AUTO_REJECT`).
   - `README.md` (Mermaid architecture diagram, setup, CLI usage, sample I/O, assumptions/limitations) + script generating `docs/AthenaPrep_AI_System_Report.pdf` (architecture, evaluation rubric, test results, error analysis, HITL workflow).
