from __future__ import annotations

import argparse
import json
import logging
import sys

from mama.retrieval.dense_faiss import (
    build_dense_index,
    chunks_stale as dense_chunks_stale,
    read_manifest as read_dense_manifest,
)
from mama.retrieval.hybrid import HybridRetriever
from mama.retrieval.sparse_bm25 import (
    build_sparse_index,
    chunk_stream_meta,
    chunks_stale as sparse_chunks_stale,
    read_manifest as read_sparse_manifest,
)
from mama.retrieval.visual_dense import (
    build_visual_index,
    read_visual_manifest,
    visual_index_stale,
)
from pathlib import Path

from mama.eval.runner import DEFAULT_QUESTIONS, run_eval
from mama.generation.rag import RAGService
from mama.settings import Settings


def _configure_logging(verbose: bool) -> None:
    level = logging.DEBUG if verbose else logging.INFO
    logging.basicConfig(
        level=level,
        format="%(levelname)s: %(message)s",
    )


def cmd_build_sparse(args: argparse.Namespace) -> int:
    settings = Settings.load()
    manifest = build_sparse_index(settings, force=args.force)
    print(json.dumps(manifest, indent=2))
    return 0


def cmd_build_dense(args: argparse.Namespace) -> int:
    settings = Settings.load()
    manifest = build_dense_index(
        settings,
        force=args.force,
        batch_size=args.batch_size,
    )
    print(json.dumps(manifest, indent=2))
    return 0


def cmd_build_visual(args: argparse.Namespace) -> int:
    settings = Settings.load()
    manifest = build_visual_index(
        settings,
        force=args.force,
        batch_size=args.batch_size,
    )
    print(json.dumps(manifest, indent=2))
    return 0


def cmd_index_status(args: argparse.Namespace) -> int:
    settings = Settings.load()
    try:
        chunks = chunk_stream_meta(settings)
    except FileNotFoundError as exc:
        print(exc, file=sys.stderr)
        return 1

    sparse_manifest = read_sparse_manifest(settings)
    dense_manifest = read_dense_manifest(settings)

    report = {
        "chunks": chunks,
        "sparse_index": sparse_manifest,
        "sparse_index_stale": sparse_chunks_stale(settings),
        "dense_index": dense_manifest,
        "dense_index_stale": dense_chunks_stale(settings),
        "embedding_model": settings.embedding_model,
        "visual_index": read_visual_manifest(settings),
        "visual_index_stale": visual_index_stale(settings),
    }
    print(json.dumps(report, indent=2, default=str))
    return 0


def _format_hit(hit) -> dict:
    return {
        "score": hit.score,
        "chunk_id": hit.chunk_id,
        "citation": hit.citation(),
        "section_path": hit.section_path,
        "text": hit.text,
        "retriever": hit.retriever,
        "metadata": hit.metadata,
    }


def cmd_query(args: argparse.Namespace) -> int:
    settings = Settings.load()
    retriever = HybridRetriever(settings)
    hits = retriever.search(
        args.query,
        k=args.k,
        source_pdf=args.pdf,
        mode=args.mode,
        include_visual=args.include_visual,
        k_visual=args.k_visual,
        rerank=False if args.no_rerank else None,
    )

    if args.json:
        print(json.dumps([_format_hit(h) for h in hits], indent=2, ensure_ascii=False))
        return 0

    if not hits:
        print("No results.")
        return 0

    for rank, hit in enumerate(hits, start=1):
        path = " > ".join(hit.section_path) or "(no section)"
        snippet = hit.text.replace("\n", " ")[:240]
        mod = hit.metadata.get("modality", "text")
        img = hit.metadata.get("image_path") or ""
        extra = f" | {img}" if mod == "visual" and img else ""
        print(f"{rank}. score={hit.score:.4f} | {hit.citation()} | {hit.retriever} | {mod}{extra}")
        print(f"   {path}")
        print(f"   {snippet}\n")
    return 0


def cmd_ask(args: argparse.Namespace) -> int:
    settings = Settings.load()
    service = RAGService(settings)
    result = service.ask(
        args.question,
        k=args.k,
        retrieval_mode=args.mode,
        source_pdf=args.pdf,
        temperature=args.temperature,
        max_tokens=args.max_tokens,
        include_visual=not args.no_visual,
        k_visual=args.k_visual,
        rerank=False if getattr(args, "no_rerank", False) else None,
    )

    if args.json:
        print(json.dumps(result.to_dict(), indent=2, ensure_ascii=False))
        return 0

    print(result.answer)
    if args.show_sources and result.sources:
        print("\n--- Retrieved sources ---")
        for src in result.sources + result.visual_sources:
            path = " > ".join(src.get("section_path") or []) or "(no section)"
            extra = ""
            if src.get("image_path"):
                extra = f" | {src['image_path']}"
            print(f"[{src['ref']}] {src['citation']} | {src.get('modality', 'text')}{extra} | {path}")
    return 0


def cmd_eval_run(args: argparse.Namespace) -> int:
    settings = Settings.load()
    questions = Path(args.file) if args.file else DEFAULT_QUESTIONS
    if not questions.is_file():
        print(f"Questions file not found: {questions}", file=sys.stderr)
        return 1

    report = run_eval(
        settings,
        questions_path=questions,
        k=args.k,
        k_visual=args.k_visual,
        mode=args.mode,
        include_visual=not args.no_visual,
        with_ask=args.ask,
    )

    if args.json:
        print(json.dumps(report.to_dict(), indent=2, ensure_ascii=False))
    else:
        s = report.summary
        print(f"Pass rate: {s['passed']}/{s['total']} ({s['pass_rate']:.0%})")
        print(f"Report: {s.get('report_path')}")
        for r in report.results:
            mark = "PASS" if r.passed else "FAIL"
            print(f"  [{mark}] {r.id}: hits={r.retrieval_hit_count} kw={r.keyword_hits}")
            if r.error:
                print(f"         error: {r.error}")

    return 0 if report.summary["failed"] == 0 else 2


def cmd_serve(args: argparse.Namespace) -> int:
    import uvicorn

    uvicorn.run(
        "mama.api.app:app",
        host=args.host,
        port=args.port,
        reload=args.reload,
        log_level="debug" if args.verbose else "info",
    )
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(
        prog="python -m mama",
        description="MAMA hybrid RAG CLI (sparse, dense, hybrid retrieval).",
    )
    parser.add_argument("-v", "--verbose", action="store_true")
    sub = parser.add_subparsers(dest="command", required=True)

    build = sub.add_parser("build", help="Build indexes from chunks.")
    build_sub = build.add_subparsers(dest="target", required=True)

    b_sparse = build_sub.add_parser("sparse", help="Build BM25 index.")
    b_sparse.add_argument("--force", action="store_true")
    b_sparse.set_defaults(handler=cmd_build_sparse)

    b_dense = build_sub.add_parser("dense", help="Build FAISS embedding index.")
    b_dense.add_argument("--force", action="store_true")
    b_dense.add_argument(
        "--batch-size",
        type=int,
        default=64,
        help="Embedding batch size (default 64).",
    )
    b_dense.set_defaults(handler=cmd_build_dense)

    b_visual = build_sub.add_parser(
        "visual",
        help="Build visual-page FAISS index (Phase 5).",
    )
    b_visual.add_argument("--force", action="store_true")
    b_visual.add_argument("--batch-size", type=int, default=64)
    b_visual.set_defaults(handler=cmd_build_visual)

    status = sub.add_parser("status", help="Chunks + index freshness.")
    status.set_defaults(handler=cmd_index_status)

    query = sub.add_parser("query", help="Retrieve chunks (sparse / dense / hybrid).")
    query.add_argument("query", type=str)
    query.add_argument("-k", type=int, default=8)
    query.add_argument("--pdf", type=str, default=None)
    query.add_argument(
        "--mode",
        choices=("hybrid", "sparse", "dense", "visual"),
        default="hybrid",
        help="Retrieval mode (default: hybrid RRF).",
    )
    query.add_argument(
        "--include-visual",
        action="store_true",
        help="Append top visual-page hits (requires visual index).",
    )
    query.add_argument("--k-visual", type=int, default=3)
    query.add_argument(
        "--no-rerank",
        action="store_true",
        help="Skip cross-encoder rerank (hybrid mode only).",
    )
    query.add_argument("--json", action="store_true")
    query.set_defaults(handler=cmd_query)

    ask = sub.add_parser(
        "ask",
        help="Hybrid retrieve + OpenRouter LLM answer with citations (Phase 6).",
    )
    ask.add_argument("question", type=str)
    ask.add_argument("-k", type=int, default=6, help="Chunks passed to LLM (default 6).")
    ask.add_argument("--pdf", type=str, default=None)
    ask.add_argument(
        "--mode",
        choices=("hybrid", "sparse", "dense", "visual"),
        default="hybrid",
    )
    ask.add_argument(
        "--no-visual",
        action="store_true",
        help="Disable visual-page retrieval (default: include up to k-visual pages).",
    )
    ask.add_argument("--k-visual", type=int, default=3)
    ask.add_argument(
        "--no-rerank",
        action="store_true",
        help="Skip cross-encoder rerank (hybrid mode only).",
    )
    ask.add_argument("--temperature", type=float, default=0.2)
    ask.add_argument("--max-tokens", type=int, default=1200)
    ask.add_argument("--json", action="store_true")
    ask.add_argument(
        "--show-sources",
        action="store_true",
        help="Print retrieved chunk citations after the answer.",
    )
    ask.set_defaults(handler=cmd_ask)

    eval_cmd = sub.add_parser("eval", help="Phase 8 evaluation harness.")
    eval_sub = eval_cmd.add_subparsers(dest="eval_target", required=True)
    eval_run = eval_sub.add_parser("run", help="Run retrieval eval on questions.jsonl.")
    eval_run.add_argument(
        "--file",
        type=str,
        default=None,
        help=f"Questions JSONL (default: {DEFAULT_QUESTIONS}).",
    )
    eval_run.add_argument("-k", type=int, default=8)
    eval_run.add_argument("--k-visual", type=int, default=3)
    eval_run.add_argument(
        "--mode",
        choices=("hybrid", "sparse", "dense", "visual"),
        default="hybrid",
    )
    eval_run.add_argument("--no-visual", action="store_true")
    eval_run.add_argument(
        "--ask",
        action="store_true",
        help="Also call LLM per question (uses OpenRouter quota).",
    )
    eval_run.add_argument("--json", action="store_true")
    eval_run.set_defaults(handler=cmd_eval_run)

    serve = sub.add_parser("serve", help="Run FastAPI server (Phase 7).")
    serve.add_argument("--host", default="127.0.0.1")
    serve.add_argument("--port", type=int, default=8000)
    serve.add_argument("--reload", action="store_true", help="Dev auto-reload.")
    serve.set_defaults(handler=cmd_serve)

    args = parser.parse_args()
    _configure_logging(args.verbose)
    return args.handler(args)


def entrypoint() -> None:
    raise SystemExit(main())


if __name__ == "__main__":
    entrypoint()