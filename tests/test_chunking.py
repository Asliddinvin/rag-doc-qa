import pytest

from docqa.chunking import chunk_text


def test_short_text_is_one_chunk():
    chunks = chunk_text("Hello there.\n\nSecond paragraph.", "a.md")
    assert len(chunks) == 1
    assert chunks[0].source == "a.md"
    assert "Second paragraph." in chunks[0].text


def test_chunks_respect_max_chars_and_keep_order():
    paragraphs = [f"Paragraph number {i} " + "word " * 30 for i in range(20)]
    chunks = chunk_text("\n\n".join(paragraphs), "b.md", max_chars=400)
    assert len(chunks) > 1
    assert all(len(c.text.replace("\n\n", " ")) <= 400 for c in chunks)
    assert [c.index for c in chunks] == list(range(len(chunks)))
    assert "Paragraph number 0" in chunks[0].text
    assert "Paragraph number 19" in chunks[-1].text


def test_overlap_repeats_last_paragraph():
    paragraphs = [f"P{i} " + "x" * 150 for i in range(6)]
    chunks = chunk_text("\n\n".join(paragraphs), "c.md", max_chars=400, overlap=1)
    first_last = chunks[0].text.split("\n\n")[-1]
    assert chunks[1].text.startswith(first_last)


def test_very_long_paragraph_is_split():
    text = "One long sentence without breaks " * 100
    chunks = chunk_text(text, "d.md", max_chars=200, overlap=0)
    assert len(chunks) > 5
    assert all(len(c.text) <= 200 for c in chunks)


def test_rejects_tiny_max_chars():
    with pytest.raises(ValueError):
        chunk_text("text", "e.md", max_chars=10)
