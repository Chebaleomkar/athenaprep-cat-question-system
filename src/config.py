"""Settings read from the environment, plus every tunable threshold."""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parent.parent
load_dotenv(ROOT / ".env")


def _env(name: str, default: str) -> str:
    return os.environ.get(name) or default


@dataclass(frozen=True)
class Settings:
    # "claude_cli" or "openai_compat" (Groq, OpenAI, or any compatible server)
    llm_backend: str = field(default_factory=lambda: _env("LLM_BACKEND", "claude_cli"))
    # "auto": use the saved response, call the model on a miss. "replay": never call.
    llm_mode: str = field(default_factory=lambda: _env("LLM_MODE", "auto"))
    generator_model: str = field(default_factory=lambda: _env("GENERATOR_MODEL", "sonnet"))
    solver_model: str = field(default_factory=lambda: _env("SOLVER_MODEL", "opus"))
    judge_model: str = field(default_factory=lambda: _env("JUDGE_MODEL", "opus"))
    openai_base_url: str = field(
        default_factory=lambda: _env("OPENAI_BASE_URL", "https://api.groq.com/openai/v1")
    )
    openai_api_key: str = field(default_factory=lambda: _env("OPENAI_API_KEY", ""))
    embedding_model: str = field(
        default_factory=lambda: _env("EMBEDDING_MODEL", "BAAI/bge-small-en-v1.5")
    )

    cache_dir: Path = ROOT / "data" / "llm_cache"
    chroma_dir: Path = ROOT / "data" / "chroma"
    seed_dir: Path = ROOT / "data" / "seed"
    blueprints_path: Path = ROOT / "data" / "blueprints.jsonl"
    outputs_dir: Path = ROOT / "outputs"

    max_attempts: int = 3
    top_k_references: int = 3
    blind_solves: int = 3
    min_probability_gap: float = 0.25
    min_key_probability: float = 0.80
    min_explanation_score: float = 3.0
    sandbox_timeout_seconds: int = 30
    audit_fraction: float = 0.20
