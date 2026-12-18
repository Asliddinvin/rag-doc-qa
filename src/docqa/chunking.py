"""Split long text into overlapping chunks that fit an embedding model."""

from __future__ import annotations

import re
from dataclasses import dataclass


@dataclass(frozen=True)
class Chunk:
    source: str
    index: int
    text: str


def _paragraphs(text: str) -> list[str]:
    parts = re.split(r"\n\s*\n", text.replace("\r\n", "\n"))
    return [" ".join(p.split()) for p in parts if p.strip()]


def _split_long(paragraph: str, max_chars: int) -> list[str]:
    """Break a paragraph that is longer than ``max_chars`` at sentence or word boundaries."""
    if len(paragraph) <= max_chars:
        return [paragraph]
    sentences = re.split(r"(?<=[.!?])\s+", paragraph)
    pieces: list[str] = []
    current = ""
    for sentence in sentences:
        while len(sentence) > max_chars:
            cut = sentence.rfind(" ", 0, max_chars)
            cut = cut if cut > 0 else max_chars
            if current:
                pieces.append(current)
                current = ""
            pieces.append(sentence[:cut].strip())
            sentence = sentence[cut:].strip()
        candidate = f"{current} {sentence}".strip()
        if len(candidate) > max_chars and current:
            pieces.append(current)
            current = sentence
        else:
            current = candidate
    if current:
        pieces.append(current)
    return pieces


def chunk_text(text: str, source: str, max_chars: int = 500, overlap: int = 1) -> list[Chunk]:
    """Group paragraphs into chunks of at most ``max_chars``.

    ``overlap`` is the number of trailing paragraphs repeated at the start of the next
    chunk, so that an answer split across a boundary is still found.
    """
    if max_chars < 50:
        raise ValueError("max_chars must be at least 50")
    units: list[str] = []
    for paragraph in _paragraphs(text):
        units.extend(_split_long(paragraph, max_chars))

    chunks: list[Chunk] = []
    window: list[str] = []
    for unit in units:
        if window and len(" ".join([*window, unit])) > max_chars:
            chunks.append(Chunk(source, len(chunks), "\n\n".join(window)))
            keep = window[-overlap:] if overlap else []
            window = keep if len(" ".join([*keep, unit])) <= max_chars else []
        window.append(unit)
    if window:
        chunks.append(Chunk(source, len(chunks), "\n\n".join(window)))
    return chunks
