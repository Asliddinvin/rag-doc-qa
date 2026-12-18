import pytest

from docqa.loaders import iter_documents, load_file


def make_pdf(text: str) -> bytes:
    """Build a one-page PDF with a single line of Helvetica text."""
    stream = f"BT /F1 12 Tf 72 720 Td ({text}) Tj ET".encode()
    objects = [
        b"<< /Type /Catalog /Pages 2 0 R >>",
        b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>",
        b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] "
        b"/Resources << /Font << /F1 4 0 R >> >> /Contents 5 0 R >>",
        b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>",
        b"<< /Length %d >>\nstream\n" % len(stream) + stream + b"\nendstream",
    ]
    out = bytearray(b"%PDF-1.4\n")
    offsets = []
    for number, body in enumerate(objects, start=1):
        offsets.append(len(out))
        out += b"%d 0 obj\n" % number + body + b"\nendobj\n"
    xref = len(out)
    out += b"xref\n0 %d\n0000000000 65535 f \n" % (len(objects) + 1)
    out += b"".join(b"%010d 00000 n \n" % offset for offset in offsets)
    out += b"trailer\n<< /Size %d /Root 1 0 R >>\nstartxref\n%d\n%%%%EOF\n" % (
        len(objects) + 1,
        xref,
    )
    return bytes(out)


def test_reads_markdown(tmp_path):
    path = tmp_path / "a.md"
    path.write_text("# Title\n\nBody", encoding="utf-8")
    assert load_file(path).text == "# Title\n\nBody"


def test_reads_pdf_text(tmp_path):
    pytest.importorskip("pypdf")
    path = tmp_path / "policy.pdf"
    path.write_bytes(make_pdf("Refunds are processed within 10 days."))
    assert "Refunds are processed within 10 days." in load_file(path).text


def test_folder_scan_includes_pdf_and_skips_other_files(tmp_path):
    pytest.importorskip("pypdf")
    (tmp_path / "notes.txt").write_text("plain notes", encoding="utf-8")
    (tmp_path / "manual.pdf").write_bytes(make_pdf("Press the red button."))
    (tmp_path / "image.png").write_bytes(b"\x89PNG")
    sources = sorted(d.source.rsplit("/", 1)[-1] for d in iter_documents(tmp_path))
    assert sources == ["manual.pdf", "notes.txt"]


def test_unsupported_file_type(tmp_path):
    path = tmp_path / "data.xlsx"
    path.write_bytes(b"x")
    with pytest.raises(ValueError):
        load_file(path)
