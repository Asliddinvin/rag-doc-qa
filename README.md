# docqa: ask questions about your own documents

[![CI](https://github.com/Asliddinvin/rag-doc-qa/actions/workflows/ci.yml/badge.svg)](https://github.com/Asliddinvin/rag-doc-qa/actions/workflows/ci.yml)

`docqa` is a small retrieval-augmented generation (RAG) tool. Point it at a folder of
notes, policies or manuals, then ask questions in plain language. It finds the most
relevant passages with a local [Qdrant](https://qdrant.tech/) index and asks Claude to
answer **only from those passages**, citing each source.

It works in English, Uzbek and other languages, and it runs fully offline when you choose
the no-LLM mode.

## Features

- **Word support:** reads `.docx` files with the standard library, tables included.
- **PDF support:** reads the text layer of PDF files (install the `pdf` extra).
- **Local vector search:** Qdrant in embedded mode, stored in a folder. No server to run.
- **Multilingual embeddings:** a small sentence-transformer model through
  [fastembed](https://github.com/qdrant/fastembed), downloaded once and then used offline.
- **Grounded answers:** the prompt tells the model to cite passages like `[1]` and to say
  so when the documents don't cover the question.
- **Works without an API key:** `--llm none` returns the best matching passage, and
  `--embedder hashing` needs no model download at all (useful for CI).
- **Safe re-indexing:** ingesting a file again replaces its old chunks, and the index
  refuses to mix vectors from different embedding models.
- **Tested:** unit and end-to-end tests with pytest, linted with ruff.

## How it works

```
documents ──> chunking ──> embeddings ──> Qdrant (local folder)
                                              │
question ──> embedding ──> top-k search ──────┘
                               │
                               └──> numbered passages + question ──> Claude ──> answer [1][2]
```

1. `loaders.py` reads `.txt`, `.md`, `.rst`, `.docx` and, with the `pdf` extra, `.pdf` files.
   Scanned PDFs need OCR first, because only the text layer is read.
2. `chunking.py` groups paragraphs into chunks of about 500 characters, repeating one
   paragraph between neighbours so that answers on a boundary aren't lost.
3. `embeddings.py` turns each chunk into a vector.
4. `store.py` saves chunks and vectors in Qdrant and searches them by cosine similarity.
5. `llm.py` sends the numbered passages and the question to Claude.

## Quick start

Requires Python 3.10 or newer.

```bash
git clone https://github.com/Asliddinvin/rag-doc-qa.git
cd rag-doc-qa
python -m venv .venv && source .venv/bin/activate
pip install -e ".[embed,claude,pdf]"
```

Give the Claude client credentials, either by signing in or with an API key:

```bash
ant auth login            # or: export ANTHROPIC_API_KEY=...
```

Index the sample documents and ask a question:

```bash
docqa ingest examples/docs
docqa ask "Kitob necha kunga beriladi?" --show-sources
docqa ask "What are the core hours?"
```

### Fully offline

```bash
docqa --embedder hashing ingest examples/docs
docqa --embedder hashing ask "How much is the internet allowance?" --llm none
```

The hashing embedder matches words and word pieces, so it is weaker than the neural model
on paraphrased questions. Use the same `--embedder` for `ingest` and `ask`.

## Commands

| Command | What it does |
| --- | --- |
| `docqa ingest <path>` | Index a file or every supported file in a folder; unchanged files are skipped (`--force` re-indexes all) |
| `docqa ask "<question>"` | Answer a question (`--llm claude` or `none`, `--top-k`, `--show-sources`, `--json`) |
| `docqa eval <questions.jsonl>` | Measure retrieval: hit@1, hit@k and MRR (`--top-k`) |
| `docqa stats` | Show the embedder, chunk count and indexed files |
| `docqa reset` | Delete the index folder |

Global options: `--index <folder>` (default `.docqa`) and `--embedder fastembed|hashing`.
Set `DOCQA_CLAUDE_MODEL` to use a different Claude model.

## Measuring retrieval

Before tuning chunk sizes or swapping embedders, it helps to know how often the right
document comes back. Write one JSON object per line with the question and the file that
should answer it:

```json
{"question": "How much is the internet allowance?", "source": "remote-work-policy.md"}
```

Then run:

```bash
docqa ingest examples/docs
docqa eval examples/questions.jsonl
```

It prints hit@1 (the right file came first), hit@k (it was in the top k) and MRR, and
lists the questions that missed. With the offline hashing embedder, the ten example
questions all find the right file first.

## Development

```bash
pip install -e ".[dev]"
pytest
ruff check . && ruff format --check .
```

GitHub Actions runs the same checks on Python 3.10, 3.12 and 3.13 for every push and pull request.

The tests use the hashing embedder and an in-memory Qdrant, and they mock the Claude
client, so they need neither internet access nor an API key.

## Project layout

```
src/docqa/
  cli.py         command line interface
  loaders.py     read files into text
  chunking.py    split text into overlapping chunks
  embeddings.py  fastembed and hashing embedders
  store.py       Qdrant wrapper
  llm.py         Claude and no-LLM answerers
  pipeline.py    ingest() and ask()
tests/           pytest suite
examples/docs/   sample documents (English and Uzbek)
```

## License

MIT
