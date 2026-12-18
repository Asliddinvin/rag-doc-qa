from types import SimpleNamespace

import pytest

from docqa import llm
from docqa.store import Hit

HITS = [Hit(source="a.md", index=0, text="Core hours are 10:00 to 16:00.", score=0.9)]


class FakeMessages:
    def __init__(self, response):
        self.response = response
        self.calls = []

    def create(self, **kwargs):
        self.calls.append(kwargs)
        return self.response


def make_answerer(monkeypatch, response):
    anthropic = pytest.importorskip("anthropic")
    fake = FakeMessages(response)
    client = SimpleNamespace(beta=SimpleNamespace(messages=fake))
    monkeypatch.setattr(anthropic, "Anthropic", lambda: client)
    return llm.ClaudeAnswerer(model="test-model"), fake


def test_claude_answer_uses_passages(monkeypatch):
    response = SimpleNamespace(
        stop_reason="end_turn",
        content=[
            SimpleNamespace(type="thinking", thinking=""),
            SimpleNamespace(type="text", text="From 10:00 to 16:00 [1]."),
        ],
    )
    answerer, fake = make_answerer(monkeypatch, response)
    assert answerer.answer("When are core hours?", HITS) == "From 10:00 to 16:00 [1]."
    call = fake.calls[0]
    assert call["model"] == "test-model"
    assert call["system"] == llm.SYSTEM_PROMPT
    assert "[1] (source: a.md)" in call["messages"][0]["content"]


def test_claude_refusal_is_reported(monkeypatch):
    response = SimpleNamespace(stop_reason="refusal", content=[])
    answerer, _ = make_answerer(monkeypatch, response)
    assert "declined" in answerer.answer("q", HITS)


def test_no_hits_skips_the_api(monkeypatch):
    answerer, fake = make_answerer(monkeypatch, None)
    assert "No matching passages" in answerer.answer("q", [])
    assert fake.calls == []


def test_unknown_llm():
    with pytest.raises(ValueError):
        llm.get_answerer("gpt")
