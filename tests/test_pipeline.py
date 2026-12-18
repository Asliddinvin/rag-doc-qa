import json
from pathlib import Path

import pytest

from docqa.cli import main
from docqa.embeddings import HashingEmbedder
from docqa.llm import ExtractiveAnswerer, build_user_message
from docqa.pipeline import ask, ingest
from docqa.store import VectorStore

DOCS = Path(__file__).resolve().parents[1] / "examples" / "docs"


@pytest.fixture()
def store_and_embedder():
    emb = HashingEmbedder()
    store = VectorStore(None, emb.name, emb.dim)
    yield store, emb
    store.close()


def test_ingest_and_ask_finds_the_right_document(store_and_embedder):
    store, emb = store_and_embedder
    report = ingest(DOCS, store, emb, max_chars=400)
    assert report.files == 2
    assert store.count() == report.chunks

    result = ask("Kitob necha kunga beriladi?", store, emb, ExtractiveAnswerer())
    assert result.hits[0].source.endswith("kutubxona-qoidalari.md")
    assert "14 kunga" in result.text

    result = ask("What are the core hours?", store, emb, ExtractiveAnswerer())
    assert result.hits[0].source.endswith("remote-work-policy.md")


def test_reingest_replaces_old_chunks(tmp_path, store_and_embedder):
    store, emb = store_and_embedder
    doc = tmp_path / "note.md"
    doc.write_text("First version.\n\n" + "filler words " * 80, encoding="utf-8")
    ingest(doc, store, emb, max_chars=200)
    doc.write_text("Second version only.", encoding="utf-8")
    ingest(doc, store, emb, max_chars=200)
    assert store.count() == 1
    assert store.sources() == [str(doc)]


def test_index_rejects_a_different_embedder(tmp_path):
    VectorStore(tmp_path, "hashing-512", 512).close()
    with pytest.raises(RuntimeError, match="built with"):
        VectorStore(tmp_path, "other-model", 384)


def test_prompt_numbers_passages(store_and_embedder):
    store, emb = store_and_embedder
    ingest(DOCS, store, emb)
    result = ask("internet allowance", store, emb, ExtractiveAnswerer(), top_k=2)
    message = build_user_message("internet allowance", result.hits)
    assert "[1] (source:" in message and "[2] (source:" in message
    assert message.endswith("Question: internet allowance")


def test_cli_end_to_end(tmp_path, capsys):
    index = str(tmp_path / "idx")
    assert main(["--index", index, "--embedder", "hashing", "ingest", str(DOCS)]) == 0
    assert "Indexed 2 file(s)" in capsys.readouterr().out
    code = main(
        [
            "--index",
            index,
            "--embedder",
            "hashing",
            "ask",
            "jarima qancha",
            "--llm",
            "none",
            "--show-sources",
        ]
    )
    out = capsys.readouterr().out
    assert code == 0
    assert "2 000 so'm" in out and "Sources:" in out


def test_reingest_skips_unchanged_files(tmp_path, store_and_embedder):
    store, emb = store_and_embedder
    (tmp_path / "a.md").write_text("Alpha document about trains.", encoding="utf-8")
    (tmp_path / "b.md").write_text("Beta document about boats.", encoding="utf-8")
    first = ingest(tmp_path, store, emb)
    assert first.files == 2 and first.unchanged == []

    (tmp_path / "b.md").write_text("Beta document, now about planes.", encoding="utf-8")
    second = ingest(tmp_path, store, emb)
    assert second.files == 1
    assert second.unchanged == [str(tmp_path / "a.md")]
    hits = ask("planes", store, emb, ExtractiveAnswerer(), top_k=1).hits
    assert "planes" in hits[0].text


def test_force_and_new_chunk_size_reindex(tmp_path, store_and_embedder):
    store, emb = store_and_embedder
    (tmp_path / "a.md").write_text("Alpha document about trains.", encoding="utf-8")
    ingest(tmp_path, store, emb)
    assert ingest(tmp_path, store, emb, force=True).files == 1
    assert ingest(tmp_path, store, emb, max_chars=300).files == 1
    assert ingest(tmp_path, store, emb, max_chars=300).unchanged == [str(tmp_path / "a.md")]


def test_cli_reports_unchanged_files(tmp_path, capsys):
    docs = tmp_path / "docs"
    docs.mkdir()
    (docs / "a.md").write_text("Alpha document about trains.", encoding="utf-8")
    args = ["--index", str(tmp_path / "idx"), "--embedder", "hashing", "ingest", str(docs)]
    assert main(args) == 0
    assert main(args) == 0
    out = capsys.readouterr().out
    assert "Unchanged, skipped: 1 file(s)" in out


def test_cli_ask_json_output(tmp_path, capsys):
    index = ["--index", str(tmp_path / "idx"), "--embedder", "hashing"]
    assert main([*index, "ingest", str(DOCS)]) == 0
    capsys.readouterr()
    assert main([*index, "ask", "Kitob necha kunga beriladi?", "--llm", "none", "--json"]) == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["question"] == "Kitob necha kunga beriladi?"
    assert "14 kunga" in payload["answer"]
    first = payload["sources"][0]
    assert first["source"].endswith("kutubxona-qoidalari.md")
    assert set(first) == {"source", "chunk", "score", "text"}
