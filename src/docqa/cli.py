"""Command line interface: ``ingest``, ``ask``, ``eval``, ``stats`` and ``reset``."""

from __future__ import annotations

import argparse
import json
import shutil
import sys
from pathlib import Path

from .embeddings import get_embedder
from .evaluate import evaluate, load_questions
from .llm import get_answerer
from .pipeline import ask, ingest
from .store import VectorStore

DEFAULT_INDEX = Path(".docqa")


def _open_store(args: argparse.Namespace):
    embedder = get_embedder(args.embedder)
    return embedder, VectorStore(args.index, embedder.name, embedder.dim)


def cmd_ingest(args: argparse.Namespace) -> int:
    embedder, store = _open_store(args)
    try:
        report = ingest(
            Path(args.path), store, embedder, max_chars=args.max_chars, force=args.force
        )
    finally:
        store.close()
    print(f"Indexed {report.files} file(s), {report.chunks} chunk(s) into {args.index}")
    if report.unchanged:
        print(f"Unchanged, skipped: {len(report.unchanged)} file(s). Use --force to re-index.")
    for source in report.skipped:
        print(f"  skipped (no text): {source}")
    return 0


def cmd_ask(args: argparse.Namespace) -> int:
    embedder, store = _open_store(args)
    try:
        if store.count() == 0:
            print("The index is empty. Run `docqa ingest <folder>` first.", file=sys.stderr)
            return 1
        result = ask(args.question, store, embedder, get_answerer(args.llm), top_k=args.top_k)
    finally:
        store.close()
    if args.json:
        payload = {
            "question": args.question,
            "answer": result.text,
            "sources": [
                {"source": h.source, "chunk": h.index, "score": round(h.score, 4), "text": h.text}
                for h in result.hits
            ],
        }
        print(json.dumps(payload, ensure_ascii=False, indent=2))
        return 0
    print(result.text)
    if args.show_sources:
        print("\nSources:")
        for i, hit in enumerate(result.hits, start=1):
            print(f"  [{i}] {hit.source} (chunk {hit.index}, score {hit.score:.3f})")
    return 0


def cmd_eval(args: argparse.Namespace) -> int:
    questions = load_questions(Path(args.questions))
    embedder, store = _open_store(args)
    try:
        if store.count() == 0:
            print("The index is empty. Run `docqa ingest <folder>` first.", file=sys.stderr)
            return 1
        result = evaluate(questions, store, embedder, top_k=args.top_k)
    finally:
        store.close()
    print(f"Questions: {result.total}")
    print(f"hit@1:     {result.hit_rate_at_1:.0%}")
    print(f"hit@{args.top_k}:     {result.hit_rate_at_k:.0%}")
    print(f"MRR:       {result.mrr:.3f}")
    for question in result.misses:
        print(f"  missed: {question}")
    return 0


def cmd_stats(args: argparse.Namespace) -> int:
    embedder, store = _open_store(args)
    try:
        sources = store.sources()
        print(f"Embedder: {embedder.name}")
        print(f"Chunks:   {store.count()}")
        print(f"Files:    {len(sources)}")
        for source in sources:
            print(f"  - {source}")
    finally:
        store.close()
    return 0


def cmd_reset(args: argparse.Namespace) -> int:
    if args.index.exists():
        shutil.rmtree(args.index)
        print(f"Removed {args.index}")
    else:
        print("Nothing to remove.")
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="docqa", description=__doc__)
    parser.add_argument("--index", type=Path, default=DEFAULT_INDEX, help="index folder")
    parser.add_argument(
        "--embedder",
        choices=["fastembed", "hashing"],
        default="fastembed",
        help="fastembed: local multilingual model; hashing: no download, lexical only",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p = sub.add_parser("ingest", help="index a file or folder")
    p.add_argument("path")
    p.add_argument("--max-chars", type=int, default=500)
    p.add_argument("--force", action="store_true", help="re-index files even if unchanged")
    p.set_defaults(func=cmd_ingest)

    p = sub.add_parser("ask", help="ask a question")
    p.add_argument("question")
    p.add_argument("--llm", choices=["claude", "none"], default="claude")
    p.add_argument("--top-k", type=int, default=4)
    p.add_argument("--show-sources", action="store_true")
    p.add_argument("--json", action="store_true", help="print the answer and sources as JSON")
    p.set_defaults(func=cmd_ask)

    p = sub.add_parser("eval", help="check retrieval against a questions file")
    p.add_argument("questions", help="JSON Lines file with question and source")
    p.add_argument("--top-k", type=int, default=4)
    p.set_defaults(func=cmd_eval)

    p = sub.add_parser("stats", help="show what is indexed")
    p.set_defaults(func=cmd_stats)

    p = sub.add_parser("reset", help="delete the index")
    p.set_defaults(func=cmd_reset)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())
