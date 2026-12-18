"""A small wrapper around Qdrant in local (embedded) mode."""

from __future__ import annotations

import json
import uuid
from dataclasses import dataclass
from pathlib import Path

from qdrant_client import QdrantClient, models

from .chunking import Chunk

COLLECTION = "docqa"
_NAMESPACE = uuid.UUID("6f1c2d9e-3a57-4b8e-9a0d-2b6f4c1e7d11")


@dataclass(frozen=True)
class Hit:
    source: str
    index: int
    text: str
    score: float


class VectorStore:
    """Stores chunks and their vectors on disk under ``path``.

    Pass ``path=None`` for an in-memory store (used by the tests).
    """

    def __init__(self, path: str | Path | None, embedder_name: str, dim: int) -> None:
        self.path = Path(path) if path is not None else None
        self.embedder_name = embedder_name
        self.dim = dim
        if self.path is None:
            self.client = QdrantClient(location=":memory:")
        else:
            self.path.mkdir(parents=True, exist_ok=True)
            self._check_meta()
            self.client = QdrantClient(path=str(self.path / "qdrant"))
        if not self.client.collection_exists(COLLECTION):
            self.client.create_collection(
                COLLECTION,
                vectors_config=models.VectorParams(size=dim, distance=models.Distance.COSINE),
            )

    @property
    def _meta_file(self) -> Path:
        assert self.path is not None
        return self.path / "index.json"

    def _check_meta(self) -> None:
        meta = {"embedder": self.embedder_name, "dim": self.dim}
        if self._meta_file.exists():
            saved = json.loads(self._meta_file.read_text(encoding="utf-8"))
            if saved != meta:
                raise RuntimeError(
                    f"This index was built with {saved['embedder']} (dim {saved['dim']}), "
                    f"not {self.embedder_name}. Use the same embedder or `docqa reset`."
                )
        else:
            self._meta_file.write_text(json.dumps(meta), encoding="utf-8")

    @staticmethod
    def _point_id(chunk: Chunk) -> str:
        return str(uuid.uuid5(_NAMESPACE, f"{chunk.source}#{chunk.index}"))

    def delete_source(self, source: str) -> None:
        self.client.delete(
            COLLECTION,
            points_selector=models.FilterSelector(filter=self._source_filter(source)),
        )

    @staticmethod
    def _source_filter(source: str) -> models.Filter:
        return models.Filter(
            must=[models.FieldCondition(key="source", match=models.MatchValue(value=source))]
        )

    def fingerprint(self, source: str) -> str | None:
        """Return the content fingerprint stored with ``source``, or None if it is not indexed."""
        points, _ = self.client.scroll(
            COLLECTION,
            scroll_filter=self._source_filter(source),
            limit=1,
            with_payload=["fingerprint"],
        )
        if not points:
            return None
        return points[0].payload.get("fingerprint")

    def add(
        self,
        chunks: list[Chunk],
        vectors: list[list[float]],
        fingerprint: str | None = None,
    ) -> None:
        if len(chunks) != len(vectors):
            raise ValueError("chunks and vectors must have the same length")
        if not chunks:
            return
        points = [
            models.PointStruct(
                id=self._point_id(chunk),
                vector=vector,
                payload={
                    "source": chunk.source,
                    "index": chunk.index,
                    "text": chunk.text,
                    "fingerprint": fingerprint,
                },
            )
            for chunk, vector in zip(chunks, vectors, strict=True)
        ]
        self.client.upsert(COLLECTION, points=points)

    def search(self, vector: list[float], top_k: int = 4) -> list[Hit]:
        result = self.client.query_points(COLLECTION, query=vector, limit=top_k, with_payload=True)
        return [
            Hit(
                source=p.payload["source"],
                index=p.payload["index"],
                text=p.payload["text"],
                score=float(p.score),
            )
            for p in result.points
        ]

    def count(self) -> int:
        return self.client.count(COLLECTION, exact=True).count

    def sources(self) -> list[str]:
        seen: set[str] = set()
        offset = None
        while True:
            points, offset = self.client.scroll(
                COLLECTION, limit=256, offset=offset, with_payload=["source"]
            )
            seen.update(p.payload["source"] for p in points)
            if offset is None:
                return sorted(seen)

    def close(self) -> None:
        self.client.close()
