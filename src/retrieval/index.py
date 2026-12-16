"""ChromaDB index over the seed corpus, accessed through LangChain.

The index is derived data. Its collection name carries a hash of the corpus files and the
embedding model, so a fresh clone builds it, and an edited corpus rebuilds it.
"""

from __future__ import annotations

import logging
import os
from collections import Counter

os.environ.setdefault("ANONYMIZED_TELEMETRY", "False")

import chromadb
from chromadb.config import Settings as ChromaSettings
from langchain_chroma import Chroma
from langchain_core.embeddings import Embeddings

from src.config import Settings
from src.retrieval.corpus import corpus_hash, load_blueprints, load_references
from src.retrieval.embedder import get_embeddings, query_prefix
from src.schemas import Blueprint, ReferenceItem, Retrieved, Section, Slot

log = logging.getLogger(__name__)

COLLECTION_PREFIX = "corpus_"
# Bump when the text that gets embedded changes, so old indexes rebuild.
DOCUMENT_FORMAT = "v2"
# 1500 characters is about 400 tokens, inside the 512-token input limit of bge-small.
MAX_DOCUMENT_CHARS = 1500


def reference_document(item: ReferenceItem) -> str:
    return f"{item.topic}. {item.stem}"[:MAX_DOCUMENT_CHARS]


def blueprint_document(item: Blueprint) -> str:
    guidance = " ".join(f"{k}: {v}" for k, v in item.difficulty_guidance.items())
    return f"{item.topic}. {item.description} {guidance}"[:MAX_DOCUMENT_CHARS]


def slot_query(slot: Slot) -> str:
    trap = slot.trap_type.value.replace("_", " ").lower()
    return f"{slot.topic}. {slot.target_difficulty} difficulty {slot.section} question. Typical error: {trap}."


class RetrievalError(LookupError):
    pass


class Retriever:
    def __init__(self, settings: Settings, embeddings: Embeddings | None = None) -> None:
        self.settings = settings
        self.embeddings = embeddings if embeddings is not None else get_embeddings(settings)
        self.references = {r.reference_id: r for r in load_references(settings)}
        self.blueprints = {b.blueprint_id: b for b in load_blueprints(settings)}
        self._section_counts: Counter[tuple[str, str]] = Counter()
        for r in self.references.values():
            self._section_counts[("reference", r.section)] += 1
        for b in self.blueprints.values():
            self._section_counts[("blueprint", b.section)] += 1
        self.query_prefix = query_prefix(settings.embedding_model)
        self.rebuilt = False
        self._store = self._open_or_build()

    def _expected_count(self) -> int:
        return len(self.references) + len(self.blueprints)

    def _open_or_build(self) -> Chroma:
        fingerprint = corpus_hash(
            list(self.references.values()),
            list(self.blueprints.values()),
            f"{self.settings.embedding_model}|{DOCUMENT_FORMAT}|{MAX_DOCUMENT_CHARS}",
        )
        name = COLLECTION_PREFIX + fingerprint[:16]
        self.settings.chroma_dir.mkdir(parents=True, exist_ok=True)
        client = chromadb.PersistentClient(
            path=str(self.settings.chroma_dir),
            settings=ChromaSettings(anonymized_telemetry=False),
        )

        def open_store() -> Chroma:
            return Chroma(
                client=client,
                collection_name=name,
                embedding_function=self.embeddings,
                collection_metadata={"hnsw:space": "cosine"},
            )

        existing = {c if isinstance(c, str) else c.name for c in client.list_collections()}
        if name in existing:
            store = open_store()
            if store._collection.count() == self._expected_count():
                return store
        for stale in existing:
            if stale.startswith(COLLECTION_PREFIX):
                client.delete_collection(stale)
        store = open_store()
        self._build(store)
        self.rebuilt = True
        return store

    def _build(self, store: Chroma) -> None:
        texts: list[str] = []
        metadatas: list[dict[str, str | int]] = []
        ids: list[str] = []
        for r in sorted(self.references.values(), key=lambda x: x.reference_id):
            texts.append(reference_document(r))
            metadatas.append(
                {
                    "kind": "reference",
                    "section": r.section,
                    "topic": r.topic,
                    "difficulty": r.difficulty,
                    "expected_steps": r.expected_steps,
                    "trap_type": r.trap_type.value,
                }
            )
            ids.append(r.reference_id)
        for b in sorted(self.blueprints.values(), key=lambda x: x.blueprint_id):
            texts.append(blueprint_document(b))
            metadatas.append(
                {
                    "kind": "blueprint",
                    "section": b.section,
                    "topic": b.topic,
                    "difficulty": "",
                    "expected_steps": 0,
                    "trap_type": ",".join(t.value for t in b.common_traps),
                }
            )
            ids.append(b.blueprint_id)
        log.info("building Chroma index with %d documents", len(texts))
        store.add_texts(texts=texts, metadatas=metadatas, ids=ids)

    def _search(self, query: str, kind: str, section: Section, k: int) -> list[tuple[str, float]]:
        k = min(k, self._section_counts[(kind, section)])
        if k == 0:
            return []
        hits = self._store.similarity_search_with_score(
            self.query_prefix + query,
            k=k,
            filter={"$and": [{"kind": kind}, {"section": section}]},
        )
        found = [(doc.id or "", round(1.0 - float(dist), 6)) for doc, dist in hits]
        return sorted(found, key=lambda pair: (-pair[1], pair[0]))

    def search_references(
        self, query: str, section: Section, k: int
    ) -> list[tuple[ReferenceItem, float]]:
        """Plain topic search used by the evaluation. Higher score is more similar."""
        return [(self.references[i], s) for i, s in self._search(query, "reference", section, k)]

    def retrieve(self, slot: Slot) -> Retrieved:
        """Items tagged with the slot's topic first, then the most similar ones.

        The slot names its topic exactly, so similarity alone must not override the tag.
        Within the chosen references, those of the target difficulty come first.
        """
        query = slot_query(slot)

        def on_topic_first(items: dict, kind: str) -> list[tuple[str, float]]:
            hits = self._search(query, kind, slot.section, len(items))
            return sorted(hits, key=lambda hit: items[hit[0]].topic != slot.topic)

        blueprints = on_topic_first(self.blueprints, "blueprint")
        if not blueprints:
            raise RetrievalError(f"no blueprint for section {slot.section}")
        chosen = on_topic_first(self.references, "reference")[: self.settings.top_k_references]
        ranked = sorted(
            chosen,
            key=lambda hit: (
                self.references[hit[0]].difficulty != slot.target_difficulty,
                -hit[1],
                hit[0],
            ),
        )
        return Retrieved(
            blueprint=self.blueprints[blueprints[0][0]],
            references=[self.references[i] for i, _ in ranked],
            scores=[s for _, s in ranked],
        )
