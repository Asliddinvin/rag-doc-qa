"""Ingest documents and answer questions over them."""

from __future__ import annotations

import hashlib
from dataclasses import dataclass, field
from pathlib import Path

from .chunking import chunk_text
from .embeddings import Embedder
from .llm import Answerer
from .loaders import iter_documents
from .store import Hit, VectorStore


@dataclass
class IngestReport:
    files: int = 0
    chunks: int = 0
    skipped: list[str] = field(default_factory=list)
    unchanged: list[str] = field(default_factory=list)


def fingerprint(text: str, max_chars: int) -> str:
    """Identify a document version: same text and chunk size give the same chunks."""
    return hashlib.sha256(f"{max_chars}\n{text}".encode()).hexdigest()


def ingest(
    path: Path,
    store: VectorStore,
    embedder: Embedder,
    max_chars: int = 500,
    batch_size: int = 64,
    force: bool = False,
) -> IngestReport:
    """Index every document under ``path``.

    Documents whose text and chunk size match what is already indexed are left alone,
    unless ``force`` is set.
    """
    report = IngestReport()
    for doc in iter_documents(path):
        fp = fingerprint(doc.text, max_chars)
        if not force and store.fingerprint(doc.source) == fp:
            report.unchanged.append(doc.source)
            continue
        chunks = chunk_text(doc.text, doc.source, max_chars=max_chars)
        if not chunks:
            report.skipped.append(doc.source)
            continue
        store.delete_source(doc.source)
        for start in range(0, len(chunks), batch_size):
            batch = chunks[start : start + batch_size]
            store.add(batch, embedder.embed([c.text for c in batch]), fingerprint=fp)
        report.files += 1
        report.chunks += len(chunks)
    return report


@dataclass
class Answer:
    text: str
    hits: list[Hit]


def ask(
    question: str,
    store: VectorStore,
    embedder: Embedder,
    answerer: Answerer,
    top_k: int = 4,
    min_score: float = 0.0,
) -> Answer:
    vector = embedder.embed([question])[0]
    hits = [h for h in store.search(vector, top_k=top_k) if h.score >= min_score]
    return Answer(text=answerer.answer(question, hits), hits=hits)
