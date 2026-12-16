# Phase 1 design proposal

Status: **approved on 2026-12-16**, before any pipeline code was written. The text below is the original proposal. These parts changed during the build:

| Proposed | Built | Why |
|---|---|---|
| FAISS index per section | ChromaDB on disk, filtered by section | It is free, runs inside the app and stores the metadata with the vectors |
| Retrieval by similarity | Items tagged with the slot's topic first, then similarity | Similarity alone gave one question the syllabus note for a different topic |
| Stage 3 fails a question when a similarity score passes a threshold | Similarity picks suspects and a model compares each pair | Similarity alone confused "same type of puzzle" with "same question" |
| Stage 4 uses step, depth and concept counts | Stage 4 uses a blind estimate of how many aspirants would answer correctly | The counts could not separate Medium from Hard on the seed questions |

`README.md` and the PDF report describe the system as built.

Sources: `spec.md` and the original assignment brief. The brief asks for four things the spec omits, and this design includes them: explanation-quality evaluation, improvement recommendations, sample inputs with test cases, and a short demonstration.

## 1. Directory tree

```
athena-assignment/
├── pyproject.toml              # Python >=3.11, developed on 3.12
├── .env.example
├── README.md
├── src/
│   ├── run_pipeline.py         # CLI: --count 24 --export-report
│   ├── config.py               # settings from .env, all thresholds in one place
│   ├── schemas.py              # every Pydantic model
│   ├── pipeline.py             # generate -> validate -> retry -> triage
│   ├── triage.py               # pure function: stage results -> status
│   ├── llm/
│   │   ├── client.py           # LLMClient protocol, record/replay cache
│   │   ├── claude_cli.py       # `claude -p` backend (development)
│   │   └── openai_compat.py    # Groq / OpenAI backend (later)
│   ├── retrieval/
│   │   ├── embedder.py         # local Hugging Face model
│   │   ├── index.py            # FAISS build and search
│   │   └── load_public.py      # MathQA, LogiQA, RACE download script
│   ├── generator/
│   │   ├── generate.py
│   │   └── prompts.py
│   └── validator/
│       ├── programmatic.py     # Stage 1
│       ├── sandbox.py          # subprocess runner used by Stage 1
│       ├── blind_solver.py     # Stage 2
│       ├── dedup.py            # Stage 3
│       └── difficulty.py       # Stage 4
├── data/
│   ├── seed/{quant,varc,dilr}.jsonl
│   ├── blueprints.jsonl        # syllabus blueprints
│   └── llm_cache/              # committed, so a reviewer can run offline
├── eval/
│   ├── benchmark_plan.json     # the 24 slots
│   ├── defects.jsonl           # labelled bad questions, plus clean controls
│   ├── retrieval_queries.jsonl
│   ├── dedup_pairs.jsonl       # labelled pairs that set the thresholds
│   ├── explanation_rubric.py
│   └── run_eval.py
├── outputs/                    # questions.json/.csv, attempts.jsonl, metrics.json
├── docs/
│   ├── build_report.py
│   └── AthenaPrep_AI_System_Report.pdf
└── tests/{unit,integration}/
```

## 2. Schemas (Pydantic v2)

```python
Section    = Literal["QUANT", "VARC", "DILR"]
Difficulty = Literal["Easy", "Medium", "Hard"]
OptionKey  = Literal["A", "B", "C", "D"]

class TriageStatus(StrEnum):  AUTO_APPROVE; SME_REVIEW_REQUIRED; AUTO_REJECT
class StageStatus(StrEnum):   PASS; FAIL; NOT_APPLICABLE; ERROR

class FailureCode(StrEnum):
    WRONG_KEY; NO_VALID_OPTION; MULTIPLE_VALID_OPTIONS; AMBIGUOUS
    EVIDENCE_NOT_FOUND; DUPLICATE_TEXT; DUPLICATE_STRUCTURE
    DIFFICULTY_MISMATCH

class Strict(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

class Options(Strict):                # exactly four, all different
    A: str; B: str; C: str; D: str

class DistractorNote(Strict):
    option: OptionKey
    error_type: ErrorType             # enum: UNIT_MISMATCH, OFF_BY_ONE, SCOPE_SHIFT, ...
    explanation: str                  # how a student arrives at this option

class ReferenceItem(Strict):          # seed corpus
    reference_id: str; section: Section; topic: str; difficulty: Difficulty
    expected_steps: int; trap_type: ErrorType
    stem: str; passage_or_set_context: str | None
    options: Options; correct_option: OptionKey; solution: str; source: str

class QuestionDraft(Strict):          # what the LLM returns
    stem: str; passage_or_set_context: str | None
    options: Options; correct_option: OptionKey
    step_by_step_solution: list[str]
    option_by_option_distractor_analysis: list[DistractorNote]
    solving_time_seconds: int
    # validator: exactly one note for each wrong option, none for the key
    # validator (given the section): VARC and DILR need context

class Question(QuestionDraft):        # what we export; matches the spec field list
    question_id: str; section: Section; topic: str; target_difficulty: Difficulty
    retrieved_reference_ids: list[str]
    triage_status: TriageStatus

class BlindQuestion(Strict):          # the ONLY type Stages 1 and 2 accept
    section: Section; stem: str
    passage_or_set_context: str | None; options: Options

class SolveStep(Strict):
    text: str; concept: str; depends_on: list[int]

class BlindSolve(Strict):             # one Stage 2 vote
    chosen: OptionKey
    option_probabilities: dict[OptionKey, float]   # sums to 1
    other_defensible_options: list[OptionKey]
    steps: list[SolveStep]
    evidence_quotes: list[str]        # VARC only

class StageResult(Strict):
    stage: Literal[1, 2, 3, 4]; status: StageStatus
    codes: list[FailureCode]; evidence: str; metrics: dict[str, float]

class Attempt(Strict):                # every attempt is saved, not only the last
    question_id: str; attempt: int; draft: QuestionDraft | None
    stages: list[StageResult]; feedback_used: list[StageResult]
```

`ERROR` is separate from `FAIL` because a sandbox timeout doesn't mean the key is wrong. `NOT_APPLICABLE` is separate from `PASS` because a VARC question that skips Stage 1 hasn't been verified by it.

## 3. Retrieval and indexing

| Choice | Decision | Reason |
|---|---|---|
| Embeddings | Local `BAAI/bge-small-en-v1.5` on CPU | `claude -p` has no embeddings, and Groq's model list shows none |
| Index | FAISS `IndexFlatIP`, one per section | Exact search is instant at this size, and per-section indexes make filtering trivial |
| Query | Section, topic, difficulty and trap type | These are the fields a benchmark slot specifies |
| Results | Top 1 blueprint and top 3 references | References with the same difficulty come first |
| Long passages | Split into chunks, score by best chunk | Passages can exceed the model's input limit |

**Seed corpus.** 36 items (12 per section) and 18 blueprints. They're **original CAT-style items, not real past papers**, because CAT papers are copyrighted. I will label them that way everywhere.

**Public datasets.** The loader downloads at run time and nothing is vendored. The Hugging Face repos for MathQA and LogiQA contain only a loading script, which current `datasets` releases reject, so the loader uses upstream files for those two. RACE ships parquet files. Its licence is tagged "other", so I treat it as research-only.

**Retrieval evaluation.** About 18 labelled queries, reporting Precision@3, Recall@3 and MRR.

## 4. Validator

### Stage 1: programmatic check (Quant and DILR)
1. An LLM sees a `BlindQuestion` and writes a SymPy or `python-constraint` program.
2. The program tests **each option independently** and prints `{"solution_count": n, "valid_options": [...]}`.
3. The sandbox runs it, and plain code compares the result with the key.

| Program result | Outcome |
|---|---|
| Exactly one valid option, equal to the key | PASS |
| Exactly one valid option, not the key | FAIL `WRONG_KEY` |
| No valid option, or no consistent arrangement | FAIL `NO_VALID_OPTION` |
| Two or more valid options | FAIL `MULTIPLE_VALID_OPTIONS` |
| Crash, timeout or malformed output | One rewrite, then ERROR |

Sandbox: separate process, `python -I`, temporary directory, stripped environment, 10-second timeout, and an import allowlist checked on the syntax tree. This stops accidents. It isn't a security boundary against hostile code, and the docs will say that.

### Stage 2: blind solver and ambiguity (all sections)
Three independent solves, each with the **options in a different order**. This reduces position bias and adds variation, since `claude -p` exposes no temperature or token probabilities. The solver uses a different model from the generator.

- **PASS:** all three choose the key, and the averaged probability gap between the top two options is at least 0.25.
- **FAIL `WRONG_KEY`:** all three choose the same other option.
- **FAIL `AMBIGUOUS`:** split votes, a gap below 0.25, or two or more solvers naming a second defensible option.
- **VARC only:** solvers quote their evidence, and code checks the quotes appear in the passage. If most don't, FAIL `EVIDENCE_NOT_FOUND`.

The probabilities are self-reported and therefore uncalibrated. Vote agreement is the stronger signal.

### Stage 3: duplicates
Each draft is compared with the seed corpus and every accepted question, in two forms:
- **Raw text** catches paraphrases (`DUPLICATE_TEXT`).
- **Abstracted template**, with numbers, names and units replaced by placeholders using plain code, catches clones that only change the numbers (`DUPLICATE_STRUCTURE`).

Generation is anchored on the same corpus, so some similarity is expected. Both thresholds are therefore set from labelled duplicate and non-duplicate pairs, not guessed.

### Stage 4: difficulty
This reuses the Stage 2 solves, so it costs no extra calls. Code computes three features and takes the median over the solves:
- number of steps
- reasoning depth, meaning the longest `depends_on` chain
- number of distinct concepts

A per-section rubric maps these to Easy, Medium or Hard, with cut-offs set on the seed items. A label that differs from the target is FAIL `DIFFICULTY_MISMATCH`.

## 5. Retry and human review

**Retry.** Up to 2 regenerations (3 attempts). The generator receives its previous draft and each failure's code, evidence and fix instruction. An `ERROR` reruns the stage, not the generation. Questions run one after another, because duplicate checks depend on what was accepted earlier and replay must be deterministic.

**Triage.** Applied in order to the final attempt:

| # | Condition | Status |
|---|---|---|
| 1 | No schema-valid draft | `AUTO_REJECT` |
| 2 | Stages 1 and 2 both reject the key and agree on another option | `AUTO_REJECT` |
| 3 | Stages 1 and 2 disagree with each other | `SME_REVIEW_REQUIRED` |
| 4 | No valid option, or several, from Stage 1 | `AUTO_REJECT` |
| 5 | Duplicate, or difficulty wrong by two levels | `AUTO_REJECT` |
| 6 | Any other FAIL, or any ERROR | `SME_REVIEW_REQUIRED` |
| 7 | Mean solver probability for the key below 0.80, or explanation score below 3 of 4 | `SME_REVIEW_REQUIRED` |
| 8 | Everything else | `AUTO_APPROVE` |

Rule 3 comes before rule 4 because a conflict may mean the checking program is wrong, not the question.

**Human workflow.** Reviewers get a CSV queue with the failure evidence attached. A random 20% of approved questions are also audited, because that's the only way to find errors the validators miss. Reviewer corrections feed the threshold data.

## 6. LLM backend

One interface with two implementations. Responses are validated with Pydantic in our code, so switching to Groq doesn't depend on a CLI feature.

- **Now:** `claude -p` with tools, settings and MCP servers disabled, and the prompt sent on stdin as UTF-8. I tested one structured call: it answered correctly in 6 seconds at a listed cost of $0.006.
- **Later:** Groq through the OpenAI-compatible client. Until you supply a key, that path is tested only against a fake server.
- **Record and replay:** responses are cached by request hash and committed. A reviewer without Claude access can run the exact CLI command offline.

## 7. Evaluation

| Set | Contents | Measures |
|---|---|---|
| Benchmark | 24 questions: per section 3 Easy, 3 Medium, 2 Hard | Pass rate before and after retry, key accuracy, ambiguity, duplicates, difficulty confusion matrix, explanation quality |
| Defects | 16 labelled bad questions (4 each: wrong key, ambiguous, duplicate, wrong difficulty) and 12 clean controls | Catch rate and false-alarm rate per stage |
| Adversarial | 3 prompts designed to produce broken questions | Worked examples for the report |

The sets are reported separately, so deliberate defects don't distort the benchmark pass rate. With samples this small, I will report counts beside every percentage.

**Explanation rubric.** An LLM judge scores 1 to 4 on correctness, completeness, clarity, distractor accuracy and teaching value. Code also checks that the solution reaches the keyed answer.

## 8. Known limitations

- Claude both generates and checks, so the models may share blind spots. Stage 1 execution reduces this for Quant and DILR, but VARC has no equivalent.
- Difficulty labels have no student response data behind them. The confusion matrix measures agreement with a rubric, not real difficulty.
- Each question stands alone. Real CAT sets attach several questions to one passage or data set.

## 9. Build order

1. Schemas, config, triage and tests. Check: tests pass.
2. LLM clients, cache and sandbox. Check: one live call, then an offline replay.
3. Seed data, index and loaders. Check: retrieval metrics.
4. Generator and four stages. Check: defect set results.
5. Three-question pilot to measure cost and time before the full run.
6. Full 24-question run and evaluation. Check: offline rerun gives identical output.
7. README, demo and PDF. Check: every figure comes from `metrics.json`.
