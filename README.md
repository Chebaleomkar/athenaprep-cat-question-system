# AthenaPrep AI question system

This project writes CAT-style multiple-choice questions for Quant, VARC and DILR. It retrieves example questions, generates a new one, and checks it in four stages. If a check fails, the question is rewritten with the failure evidence. Fixed rules then approve the question, send it to a person, or reject it.

The full report is [docs/AthenaPrep_AI_System_Report.pdf](docs/AthenaPrep_AI_System_Report.pdf).

**Demo video (90 seconds):** select the picture to open it. The voices are computer-generated. Their sources and licences are in [docs/video/credits.md](docs/video/credits.md).

[![Demo video: the app runs its checks on a new question](docs/screenshots/video.png)](docs/demo.mp4)

**Live demo:** [AthenaPrep on Hugging Face Spaces](https://huggingface.co/spaces/Agent-Omkar/athenaprep-cat-questions). It shows the 24 saved questions and the evaluation. Generating new questions needs a local setup.

## Results

| Check | First attempt | After retries |
|---|---|---|
| Benchmark: passed every stage | 15 of 24 (63%) | 23 of 24 (96%) |
| Benchmark: program confirmed the key (Quant and DILR) | 16 of 16 (100%) | 16 of 16 (100%) |
| Broken questions caught for the right reason | 15 of 16 (94%) | does not apply |
| Clean questions flagged by mistake | 6 of 12 (50%) | does not apply |
| AI expert panel: correct key | not reviewed | 24 of 24 (100%) |
| AI expert panel: difficulty matches the target | not reviewed | 18 of 24 (75%) |

Source: `outputs/metrics.json`. The benchmark used Claude models, called through `claude -p`. The code can also use Groq models, which have not been benchmarked. The hosted demo shows the saved results only.

This project was built with the help of AI coding agents.

**No human has checked these questions.** Code and AI models produced every quality figure. The expert panel in `eval/expert_review.json` is also AI, not human review.

## Architecture

```mermaid
flowchart TD
    slot["Request: section, topic, difficulty, trap"] --> retrieve
    corpus[("Seed corpus: original questions and syllabus blueprints")] --> retrieve
    retrieve["Retrieval: bge-small embeddings in ChromaDB"] --> generate
    generate["Generator model writes a draft"] --> s1 & s2 & s3 & s4
    s1["Stage 1: a program solves it (Quant, DILR)"] --> check{"Any stage failed?"}
    s2["Stage 2: three blind solvers vote"] --> check
    s3["Stage 3: embeddings find similar questions, a model compares them"] --> check
    s4["Stage 4: blind difficulty estimate"] --> check
    check -- "yes, attempts left: send the evidence" --> generate
    check -- "no, or no attempts left" --> triage["Triage rules"]
    triage --> approve["AUTO_APPROVE (20% audited)"]
    triage --> review["SME_REVIEW_REQUIRED"]
    triage --> reject["AUTO_REJECT"]
```

The checking models never see the answer key. Plain code compares the key after they answer.

## Screens

| Checks on a new question | Answer and solution | Evaluation |
|---|---|---|
| ![Two attempts with the result of each check](docs/screenshots/generate.png) | ![A revealed answer with the mistake behind each wrong option](docs/screenshots/browse.png) | ![Benchmark results](docs/screenshots/evaluation.png) |

## Quick start

You need Python 3.11 or later and [uv](https://docs.astral.sh/uv/). The project was developed on Python 3.12.

1. Install the dependencies.

	```
	uv sync
	```

2. Replay the saved benchmark. This makes no LLM calls and needs no key.

	In bash:

	```bash
	LLM_MODE=replay uv run python -m src.run_pipeline --count 24 --export-report
	```

	In PowerShell:

	```powershell
	$env:LLM_MODE = "replay"; uv run python -m src.run_pipeline --count 24 --export-report
	```

The first run downloads the embedding model from Hugging Face, so it needs an internet connection. Here, "offline" means that no LLM is called. The replay took about 6 minutes on the development laptop.

Replay finds a saved reply by its exact prompt, model name and schema. Keep the default values of `LLM_BACKEND`, `GENERATOR_MODEL`, `SOLVER_MODEL` and `JUDGE_MODEL`. If a reply is missing, the run stops with an error and never calls a model.

## Command line

| Command | Result |
|---|---|
| `python -m src.run_pipeline --count 6` | Generates and checks 6 questions, taking sections in turn. |
| `python -m src.run_pipeline --count 24 --export-report` | Runs the full benchmark, the evaluation and the PDF build. |
| `python -m docs.build_report` | Rebuilds the PDF from the files in `outputs/`. |
| `python -m eval.retrieval_eval` | Measures retrieval. |
| `python -m eval.dedup_calibration` | Measures the duplicate check on labelled pairs. |
| `python -m eval.difficulty_calibration` | Fits and checks the difficulty cut-offs. |
| `python app.py` | Starts the demo app. |

Put `uv run` before each command, or activate `.venv` first. Every run overwrites `outputs/`, so a small `--count` replaces the full results.

## Sample input and output

A request is one entry in `eval/benchmark_plan.json`:

```json
{
	"question_id": "Q01",
	"section": "QUANT",
	"topic": "Percentages and Profit-Loss",
	"target_difficulty": "Easy",
	"trap_type": "WRONG_BASE"
}
```

This is the matching record in `outputs/questions.json`, shortened:

```json
{
	"question_id": "Q01",
	"stem": "Meera sells two sarees at ₹2,400 each. On one saree she makes a profit of 20% on its cost price, and on the other she makes a loss of 20% on its cost price. What is her overall result on the two sarees together?",
	"options": {"A": "A loss of 4%", "B": "Neither profit nor loss", "C": "A loss of 4 1/6%", "D": "A profit of 4%"},
	"correct_option": "A",
	"option_by_option_distractor_analysis": [
		{
			"option": "C",
			"error_type": "WRONG_BASE",
			"explanation": "The student finds the loss of ₹200 correctly but divides it by the total selling price (₹4,800) instead of the total cost price. This gives 200/4,800 = 4 1/6%."
		}
	],
	"triage_status": "AUTO_APPROVE"
}
```

A run writes these files to `outputs/`:

- `questions.json` and `questions.csv` hold the final questions.
- `attempts.jsonl` holds every attempt, with the evidence from each stage.
- `triage.json` holds each decision and its reason.
- `sme_review_queue.csv` is the review queue for a person.
- `metrics.json` and `defect_results.json` hold the evaluation. Only `--export-report` writes them.

## Tests

```
uv run pytest
uv run ruff check .
```

The tests use scripted models and never call an LLM. Test cases for the validators are in `eval/defects.jsonl`, which holds questions with a known fault and clean controls.

## Configuration

Copy `.env.example` to `.env`. Never commit `.env`.

**Claude, used for the benchmark.** Install Claude Code and log in. Then keep these defaults:

```
LLM_BACKEND=claude_cli
GENERATOR_MODEL=sonnet
SOLVER_MODEL=opus
JUDGE_MODEL=opus
```

**Groq, optional.** Any server with an OpenAI-compatible API works the same way.

```
LLM_BACKEND=openai_compat
OPENAI_BASE_URL=https://api.groq.com/openai/v1
OPENAI_API_KEY=<your key>
GENERATOR_MODEL=openai/gpt-oss-120b
SOLVER_MODEL=openai/gpt-oss-20b
JUDGE_MODEL=openai/gpt-oss-120b
```

On Groq's free tier, one question takes about 2 to 5 minutes, because the client waits for the per-minute token limit. Each model also has a daily request limit. The writer and the solver come from one model family here, so they check each other less independently than models from two families would.

`LLM_MODE=auto` uses a saved reply and calls the model only when there is none. `LLM_MODE=replay` never calls a model. Thresholds and attempt limits are in `src/config.py`.

## Public datasets

```
uv run python -m src.retrieval.load_public --dataset all --limit 50
```

The loader downloads small samples to `data/public/`, which git ignores. The system does not index them, because they have no CAT topic or difficulty tags.

| Dataset | Licence note |
|---|---|
| MathQA | Apache-2.0, as stated on its Hugging Face page. |
| LogiQA | No licence found. Treat it as research-only and do not redistribute it. |
| RACE | Its Hugging Face licence tag is "other". Treat it as research-only and do not redistribute it. |

## Repository layout

```
src/retrieval/     corpus loading, embeddings, ChromaDB index, public dataset loader
src/generator/     prompts and draft checks
src/validator/     the four stages and the sandbox
src/llm/           Claude and OpenAI-compatible backends, saved replies
src/pipeline.py    generate, validate and retry
src/triage.py      decision rules
data/seed/         original seed questions
data/llm_cache/    saved model replies for replay
eval/              benchmark plan, labelled test sets, AI panel review, metrics
outputs/           results of the last run
docs/              design proposal, report builder, PDF
tests/             unit and integration tests
app.py             Gradio demo
```

## Assumptions

- Every question has four options and one correct answer.
- Each question stands alone, even when it has a passage or a data set.
- A person makes the final decision on every question in the review queue.

## Limitations

- The seed questions are original CAT-style items written with AI help. They are not past papers.
- Claude models write, check and review the questions, so they can share a mistake. VARC has no programmatic check.
- Difficulty is the weakest stage. The final pass rate is flattering, because a question is rewritten until this check agrees. It caused every false alarm in the table above. No student data supports the labels.
- The checks do not verify the notes on wrong options. At least one approved question, Q08, has a wrong note. The report lists the known faults.
- One AI agent labelled the retrieval queries by topic, which is a coarse test. The settings were chosen after seeing results. With embeddings alone, VARC is the weakest section, and a keyword baseline scored slightly higher on this small corpus.
- The duplicate check compares only questions that embeddings find similar, so it can miss a copy with a low score. Its cut-off was chosen using all the labelled pairs.
- Replay has been tested on one machine only.
- The sandbox prevents accidents. It is not a security boundary, so do not run untrusted programs in it.
- All test sets are small. Read the counts, not only the percentages.

## Dependencies

`pyproject.toml` lists the packages, and `uv.lock` pins them. The main ones are Pydantic, LangChain, ChromaDB, sentence-transformers, PyTorch (CPU), SymPy, python-constraint2, Gradio, Matplotlib and ReportLab. `requirements.txt` is only for the Hugging Face Space.

## Hosted demo

The Space runs `app.py` with `DEMO_SAVED_ONLY=1`, so it makes no model calls and needs no key. It holds these files: `app.py`, `requirements.txt`, `src/`, `outputs/`, `data/blueprints.jsonl`, and `docs/space/README.md` saved as `README.md`.
