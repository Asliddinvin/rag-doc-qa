"""Read documents from disk into plain text."""

from __future__ import annotations

import zipfile
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path
from xml.etree import ElementTree

TEXT_SUFFIXES = {".txt", ".md", ".markdown", ".rst"}
PDF_SUFFIX = ".pdf"
DOCX_SUFFIX = ".docx"

_W = "{http://schemas.openxmlformats.org/wordprocessingml/2006/main}"


@dataclass(frozen=True)
class Document:
    source: str
    text: str


def _pdf_available() -> bool:
    try:
        import pypdf  # noqa: F401
    except ImportError:
        return False
    return True


def supported_suffixes() -> set[str]:
    suffixes = set(TEXT_SUFFIXES) | {DOCX_SUFFIX}
    if _pdf_available():
        suffixes.add(PDF_SUFFIX)
    return suffixes


def read_pdf(path: Path) -> str:
    """Extract the text layer of a PDF, one block per page.

    Scanned PDFs without a text layer come back empty; run OCR on them first.
    """
    try:
        from pypdf import PdfReader
    except ImportError as exc:  # pragma: no cover - depends on optional extra
        raise RuntimeError("Run `pip install -e .[pdf]` to read PDF files.") from exc
    reader = PdfReader(str(path))
    pages = [(page.extract_text() or "").strip() for page in reader.pages]
    return "\n\n".join(page for page in pages if page)


def read_docx(path: Path) -> str:
    """Extract paragraph text from a Word .docx file with the standard library.

    Each paragraph, including paragraphs inside table cells, becomes one line.
    """
    try:
        with zipfile.ZipFile(path) as archive:
            xml = archive.read("word/document.xml")
    except (zipfile.BadZipFile, KeyError) as exc:
        raise ValueError(f"Not a valid .docx file: {path.name}") from exc
    root = ElementTree.fromstring(xml)
    lines = []
    for paragraph in root.iter(f"{_W}p"):
        parts = []
        for node in paragraph.iter():
            if node.tag == f"{_W}t" and node.text:
                parts.append(node.text)
            elif node.tag == f"{_W}tab":
                parts.append("\t")
            elif node.tag in (f"{_W}br", f"{_W}cr"):
                parts.append("\n")
        line = "".join(parts).strip()
        if line:
            lines.append(line)
    return "\n".join(lines)


def load_file(path: Path) -> Document:
    suffix = path.suffix.lower()
    if suffix in TEXT_SUFFIXES:
        return Document(source=str(path), text=path.read_text(encoding="utf-8", errors="replace"))
    if suffix == PDF_SUFFIX:
        return Document(source=str(path), text=read_pdf(path))
    if suffix == DOCX_SUFFIX:
        return Document(source=str(path), text=read_docx(path))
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
