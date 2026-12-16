"""Local Hugging Face embeddings on CPU. One model instance per process."""

from __future__ import annotations

import os
from functools import lru_cache

from langchain_core.embeddings import Embeddings

from src.config import Settings

os.environ.setdefault("ANONYMIZED_TELEMETRY", "False")

# bge models were trained so that a short search query carries this prefix and the
# passages carry none (model card, "Usage" section). Pairs of similar texts use no prefix.
BGE_QUERY_INSTRUCTION = "Represent this sentence for searching relevant passages: "


def query_prefix(model_name: str) -> str:
    return (
        BGE_QUERY_INSTRUCTION if "bge" in model_name.lower() and "-en" in model_name.lower() else ""
    )


@lru_cache(maxsize=2)
def _load(model_name: str) -> Embeddings:
    from langchain_huggingface import HuggingFaceEmbeddings

    return HuggingFaceEmbeddings(
        model_name=model_name,
        model_kwargs={"device": "cpu"},
        encode_kwargs={"normalize_embeddings": True},
    )


def get_embeddings(settings: Settings) -> Embeddings:
    return _load(settings.embedding_model)
