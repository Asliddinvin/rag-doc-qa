"""Measure how often retrieval puts the right document in the top k.

The questions file is JSON Lines, one object per line:
``{"question": "...", "source": "file-name.md"}``. ``source`` is matched against the end
of each hit's path, so a bare file name is enough.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

from .embeddings import Embedder
from .store import VectorStore


@dataclass
class EvalResult:
    total: int
    hits_at_1: int
    hits_at_k: int
    reciprocal_rank_sum: float
    misses: list[str]

    @property
    def hit_rate_at_1(self) -> float:
        return self.hits_at_1 / self.total if self.total else 0.0

    @property
    def hit_rate_at_k(self) -> float:
        return self.hits_at_k / self.total if self.total else 0.0

    @property
    def mrr(self) -> float:
        return self.reciprocal_rank_sum / self.total if self.total else 0.0


def load_questions(path: Path) -> list[dict]:
    items = []
    for line_no, line in enumerate(Path(path).read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        item = json.loads(line)
        if "question" not in item or "source" not in item:
            raise ValueError(f"line {line_no}: needs 'question' and 'source'")
        items.append(item)
    return items


def evaluate(
    questions: list[dict], store: VectorStore, embedder: Embedder, top_k: int = 4
) -> EvalResult:
    result = EvalResult(len(questions), 0, 0, 0.0, [])
    vectors = embedder.embed([q["question"] for q in questions])
    for item, vector in zip(questions, vectors, strict=True):
        sources = [hit.source for hit in store.search(vector, top_k=top_k)]
        rank = next((i for i, src in enumerate(sources, 1) if src.endswith(item["source"])), None)
        if rank is None:
            result.misses.append(item["question"])
            continue
        result.hits_at_k += 1
        result.hits_at_1 += rank == 1
        result.reciprocal_rank_sum += 1.0 / rank
    return result
