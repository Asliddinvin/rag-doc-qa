"""Turn retrieved passages into an answer."""

from __future__ import annotations

import os
from typing import Protocol

from .store import Hit

SYSTEM_PROMPT = """You answer questions using only the numbered passages the user provides.
Cite the passages you rely on like [1] or [2][3].
If the passages do not contain the answer, say that the documents don't cover it,
and don't fill the gap from general knowledge.
Answer in the same language as the question, briefly and plainly."""

DEFAULT_CLAUDE_MODEL = "claude-sonnet-5-5"


class Answerer(Protocol):
    def answer(self, question: str, hits: list[Hit]) -> str: ...


def format_context(hits: list[Hit]) -> str:
    blocks = [f"[{i}] (source: {h.source})\n{h.text}" for i, h in enumerate(hits, start=1)]
    return "\n\n".join(blocks)


def build_user_message(question: str, hits: list[Hit]) -> str:
    return f"Passages:\n\n{format_context(hits)}\n\nQuestion: {question}"


class ExtractiveAnswerer:
    """No LLM: returns the best matching passage. Works with no API key."""

    def answer(self, question: str, hits: list[Hit]) -> str:
        if not hits:
            return "No matching passages found. Ingest some documents first."
        best = hits[0]
        return f"{best.text}\n\n[1] {best.source}"


class ClaudeAnswerer:
    """Answers with Claude through the official Anthropic SDK.

    Credentials come from the environment (``ANTHROPIC_API_KEY``) or an
    ``ant auth login`` profile. The model can be changed with ``DOCQA_CLAUDE_MODEL``.
    """

    def __init__(self, model: str | None = None) -> None:
        try:
            import anthropic
        except ImportError as exc:  # pragma: no cover - depends on optional extra
            raise RuntimeError("Run `pip install -e .[claude]` to use Claude.") from exc
        self._anthropic = anthropic
        self.client = anthropic.Anthropic()
        self.model = model or os.environ.get("DOCQA_CLAUDE_MODEL", DEFAULT_CLAUDE_MODEL)

    def answer(self, question: str, hits: list[Hit]) -> str:
        if not hits:
            return "No matching passages found. Ingest some documents first."
        response = self.client.beta.messages.create(
            model=self.model,
            max_tokens=16000,
            system=SYSTEM_PROMPT,
            output_config={"effort": "medium"},
            # If a safety classifier declines, the API retries on a fallback model.
            betas=["server-side-fallback-2026-07-01"],
            fallbacks="default",
            messages=[{"role": "user", "content": build_user_message(question, hits)}],
        )
        if response.stop_reason == "refusal":
            return "The model declined to answer this question."
        text = "".join(block.text for block in response.content if block.type == "text")
        return text.strip() or "The model returned an empty answer."


def get_answerer(kind: str) -> Answerer:
    if kind == "none":
        return ExtractiveAnswerer()
    if kind == "claude":
        return ClaudeAnswerer()
    raise ValueError(f"Unknown LLM: {kind!r} (use 'claude' or 'none')")
