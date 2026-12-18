import zipfile

import pytest

from docqa.loaders import iter_documents, load_file, read_docx, supported_suffixes

W = "http://schemas.openxmlformats.org/wordprocessingml/2006/main"


def make_docx(path, body_xml):
    document = (
        f'<?xml version="1.0" encoding="UTF-8"?><w:document xmlns:w="{W}">'
        f"<w:body>{body_xml}</w:body></w:document>"
    )
    with zipfile.ZipFile(path, "w") as archive:
        archive.writestr("[Content_Types].xml", "<Types/>")
        archive.writestr("word/document.xml", document)
    return path


def para(*runs):
    return "<w:p>" + "".join(f"<w:r><w:t>{r}</w:t></w:r>" for r in runs) + "</w:p>"


def test_read_docx_paragraphs_and_runs(tmp_path):
    path = make_docx(
        tmp_path / "policy.docx", para("Remote work ", "is allowed") + para("Two days a week.")
    )
    assert read_docx(path) == "Remote work is allowed\nTwo days a week."


def test_read_docx_table_cells_become_lines(tmp_path):
    table = (
        f"<w:tbl><w:tr><w:tc>{para('Allowance')}</w:tc><w:tc>{para('50 USD')}</w:tc></w:tr></w:tbl>"
    )
    path = make_docx(tmp_path / "table.docx", table)
    assert read_docx(path) == "Allowance\n50 USD"


def test_docx_is_supported_and_loaded(tmp_path):
    make_docx(tmp_path / "a.docx", para("Library opens at nine."))
    assert ".docx" in supported_suffixes()
    docs = list(iter_documents(tmp_path))
    assert [d.text for d in docs] == ["Library opens at nine."]


def test_broken_docx_raises_clear_error(tmp_path):
    path = tmp_path / "broken.docx"
    path.write_bytes(b"not a zip")
    with pytest.raises(ValueError, match="Not a valid .docx"):
        load_file(path)
