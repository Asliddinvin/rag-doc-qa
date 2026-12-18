"""Text embedding backends.

``FastEmbedEmbedder`` runs a small multilingual model locally (no API key).
``HashingEmbedder`` needs no download at all; it is lexical only, but handy for tests,
CI and machines without internet access.
"""

from __future__ import annotations

import hashlib
import re
from typing import Protocol

import numpy as np

DEFAULT_MODEL = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"

# Very common English and Uzbek words that carry little meaning for retrieval.
STOPWORDS = frozenset(
    """the and for are was were how what when where who why which can could does did
    has have had this that these those with from into about your you our its not but
    much many will would should there their they them then than also only very
    va bilan uchun ham bu shu nima qanday qancha necha qachon qayerda kim edi emas
    bor yoq lekin yoki agar""".split()
)


class Embedder(Protocol):
    name: str
    dim: int

    def embed(self, texts: list[str]) -> list[list[float]]: ...


class HashingEmbedder:
    """Bag of words and character trigrams hashed into a fixed-size, L2-normalised vector."""

    def __init__(self, dim: int = 512) -> None:
        self.dim = dim
        self.name = f"hashing-{dim}"

    def _features(self, text: str) -> list[str]:
        words = [w for w in re.findall(r"\w+", text.lower()) if len(w) > 2 and w not in STOPWORDS]
        grams = [w[i : i + 3] for w in words if len(w) > 4 for i in range(len(w) - 2)]
        return words + words + grams  # whole words count double

    def _bucket(self, feature: str) -> tuple[int, float]:
        digest = hashlib.blake2b(feature.encode("utf-8"), digest_size=8).digest()
        value = int.from_bytes(digest, "little")
        return value % self.dim, 1.0 if (value >> 63) & 1 else -1.0

    def embed(self, texts: list[str]) -> list[list[float]]:
        out = np.zeros((len(texts), self.dim), dtype=np.float32)
        for row, text in enumerate(texts):
            counts: dict[str, int] = {}
            for feature in self._features(text):
                counts[feature] = counts.get(feature, 0) + 1
            for feature, count in counts.items():
                col, sign = self._bucket(feature)
                out[row, col] += sign * (1.0 + np.log(count))  # sublinear term frequency
        norms = np.linalg.norm(out, axis=1, keepdims=True)
        norms[norms == 0] = 1.0
        return (out / norms).tolist()


class FastEmbedEmbedder:
    """Local sentence-transformer model through fastembed (downloads once, then offline)."""

    def __init__(self, model_name: str = DEFAULT_MODEL) -> None:
        try:
            from fastembed import TextEmbedding
        except ImportError as exc:  # pragma: no cover - depends on optional extra
            raise RuntimeError(
                "fastembed is not installed. Run `pip install -e .[embed]` "
                "or use `--embedder hashing`."
            ) from exc
        self._model = TextEmbedding(model_name)
        self.name = model_name
        self.dim = len(next(iter(self._model.embed(["dimension probe"]))))

    def embed(self, texts: list[str]) -> list[list[float]]:
        return [vector.tolist() for vector in self._model.embed(texts)]


def get_embedder(kind: str = "fastembed", model_name: str | None = None) -> Embedder:
    if kind == "hashing":
        return HashingEmbedder()
    if kind == "fastembed":
        return FastEmbedEmbedder(model_name or DEFAULT_MODEL)
    raise ValueError(f"Unknown embedder: {kind!r} (use 'fastembed' or 'hashing')")
