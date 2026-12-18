"""Read documents from disk into plain text."""

from __future__ import annotations

from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path

TEXT_SUFFIXES = {".txt", ".md", ".markdown", ".rst"}


@dataclass(frozen=True)
class Document:
    source: str
    text: str


def supported_suffixes() -> set[str]:
    return set(TEXT_SUFFIXES)


def load_file(path: Path) -> Document:
    suffix = path.suffix.lower()
    if suffix in TEXT_SUFFIXES:
        return Document(source=str(path), text=path.read_text(encoding="utf-8", errors="replace"))
    raise ValueError(f"Unsupported file type: {path.name}")


def iter_documents(root: Path) -> Iterator[Document]:
    """Yield every supported document under ``root`` (a file or a folder)."""
    root = Path(root)
    if root.is_file():
        yield load_file(root)
        return
    if not root.exists():
        raise FileNotFoundError(root)
    for path in sorted(p for p in root.rglob("*") if p.is_file()):
        if path.suffix.lower() in supported_suffixes():
            doc = load_file(path)
            if doc.text.strip():
                yield doc
