import json
from pathlib import Path

import pytest

from docqa.cli import main
from docqa.embeddings import HashingEmbedder
from docqa.evaluate import evaluate, load_questions
from docqa.pipeline import ingest
from docqa.store import VectorStore

ROOT = Path(__file__).resolve().parents[1]


def test_sample_questions_all_found():
    emb = HashingEmbedder()
    store = VectorStore(None, emb.name, emb.dim)
    try:
        ingest(ROOT / "examples" / "docs", store, emb)
        result = evaluate(load_questions(ROOT / "examples" / "questions.jsonl"), store, emb)
    finally:
        store.close()
    assert result.total == 10
    assert result.hit_rate_at_k == 1.0
    assert 0.0 < result.mrr <= 1.0


def test_bad_questions_file(tmp_path):
    path = tmp_path / "q.jsonl"
    path.write_text(json.dumps({"question": "only a question"}) + "\n", encoding="utf-8")
    with pytest.raises(ValueError, match="line 1"):
        load_questions(path)


def test_cli_eval(tmp_path, capsys):
    index = str(tmp_path / "idx")
    main(["--index", index, "--embedder", "hashing", "ingest", str(ROOT / "examples" / "docs")])
    capsys.readouterr()
    code = main(
        [
            "--index",
            index,
            "--embedder",
            "hashing",
            "eval",
            str(ROOT / "examples" / "questions.jsonl"),
        ]
    )
    out = capsys.readouterr().out
    assert code == 0
    assert "hit@4" in out and "MRR" in out
