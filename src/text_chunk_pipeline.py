"""
Phase 1 — layout-aware text chunking (no embeddings yet).

Uses pymupdf4llm.to_chunks() to split each PDF into retrieval-sized pieces
with page numbers, section paths, and content hashes. Output is JSONL under
data/chunks/ for manual inspection before Phase 2 indexing.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
import re
from dataclasses import dataclass
from pathlib import Path

import pymupdf4llm


ROOT = Path(__file__).resolve().parents[1]
RAW_DIR = ROOT / "Raw_data"
OUTPUT_DIR = ROOT / "data" / "chunks"
BY_DOCUMENT_DIR = OUTPUT_DIR / "by_document"

logging.basicConfig(
    level=logging.INFO,
    format="%(levelname)s: %(message)s",
)
logger = logging.getLogger("mama.chunks")

DEFAULT_MAX_TOKENS = 400
DEFAULT_MIN_TOKENS = 120

_INVALID_STEM_CHARS = re.compile(r'[<>:"/\\|?*]')


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def safe_stem(name: str) -> str:
    stem = Path(name).stem
    return _INVALID_STEM_CHARS.sub("_", stem)[:120]


def discover_pdfs() -> list[Path]:
    if not RAW_DIR.is_dir():
        raise FileNotFoundError(f"Raw PDF folder missing: {RAW_DIR}")
    return sorted(RAW_DIR.rglob("*.pdf"), key=lambda p: p.name.lower())


def make_chunk_id(pdf_sha256: str, local_chunk_id: str) -> str:
    raw = f"{pdf_sha256}:{local_chunk_id}".encode("utf-8")
    return hashlib.sha256(raw).hexdigest()


@dataclass
class DocumentChunkResult:
    pdf_path: Path
    pdf_sha256: str
    records: list[dict]
    diagnostics: dict
    chunk_params: dict
    elapsed_seconds: float


def chunk_pdf(
    pdf_path: Path,
    *,
    max_tokens: int,
    min_tokens: int,
    pdf_hash_cache: dict[Path, str] | None = None,
) -> DocumentChunkResult:
    import time

    t0 = time.perf_counter()
    cache = pdf_hash_cache if pdf_hash_cache is not None else {}
    pdf_hash = cache.get(pdf_path)
    if pdf_hash is None:
        pdf_hash = sha256_file(pdf_path)
        cache[pdf_path] = pdf_hash

    chunk_params = {
        "max_tokens": max_tokens,
        "min_tokens": min_tokens,
        "merge_small_chunks": True,
        "respect_section_starts": True,
        "header_footer_mode": "exclude",
        "table_mode": "preserve",
    }

    logger.info("Chunking %s ...", pdf_path.name)
    chunked = pymupdf4llm.to_chunks(str(pdf_path), **chunk_params)

    rel_pdf = str(pdf_path.relative_to(ROOT))
    records: list[dict] = []

    for item in chunked.to_dicts(include_tagged=False):
        meta = item["metadata"]
        local_id = item["id"]
        text = item["text"] or ""

        record = {
            "chunk_id": make_chunk_id(pdf_hash, local_id),
            "local_chunk_id": local_id,
            "source_pdf": pdf_path.name,
            "source_pdf_path": rel_pdf,
            "source_pdf_sha256": pdf_hash,
            "page_start": meta.get("page_start"),
            "page_end": meta.get("page_end"),
            "section_id": meta.get("section_id"),
            "section_path": meta.get("section_path") or [],
            "types": meta.get("types") or [],
            "token_count": meta.get("token_count"),
            "char_count": len(text),
            "content_hash": item.get("content_hash"),
            "table_ids": meta.get("table_ids") or [],
            "figure_ids": meta.get("figure_ids") or [],
            "ocr": bool(meta.get("ocr")),
            "text": text,
        }
        records.append(record)

    elapsed = time.perf_counter() - t0
    diagnostics = dict(chunked.diagnostics)
    diagnostics["elapsed_seconds"] = round(elapsed, 2)

    logger.info(
        "%s | chunks=%d | pages=%s | %.1fs",
        pdf_path.name,
        len(records),
        diagnostics.get("page_count"),
        elapsed,
    )

    return DocumentChunkResult(
        pdf_path=pdf_path,
        pdf_sha256=pdf_hash,
        records=records,
        diagnostics=diagnostics,
        chunk_params=chunk_params,
        elapsed_seconds=elapsed,
    )


def write_jsonl(path: Path, records: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as out:
        for row in records:
            out.write(json.dumps(row, ensure_ascii=False) + "\n")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Phase 1: chunk maternity PDFs for hybrid RAG (text only)."
    )
    parser.add_argument(
        "--pdf",
        type=str,
        default=None,
        help="Process one PDF by filename (must live under Raw_data/).",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=0,
        help="Process at most N PDFs (0 = all).",
    )
    parser.add_argument(
        "--max-tokens",
        type=int,
        default=DEFAULT_MAX_TOKENS,
        help=f"Target chunk size in tokens (default {DEFAULT_MAX_TOKENS}).",
    )
    parser.add_argument(
        "--min-tokens",
        type=int,
        default=DEFAULT_MIN_TOKENS,
        help=f"Merge chunks smaller than this (default {DEFAULT_MIN_TOKENS}).",
    )
    parser.add_argument(
        "--preview",
        type=int,
        default=0,
        metavar="N",
        help="Print first N chunks of the last processed PDF to stdout.",
    )

    args = parser.parse_args()

    if args.max_tokens <= 0:
        parser.error("--max-tokens must be positive")
    if args.min_tokens < 0:
        parser.error("--min-tokens must be non-negative")

    pdf_files = discover_pdfs()
    logger.info("PDFs under Raw_data: %d", len(pdf_files))

    if args.pdf:
        matches = [p for p in pdf_files if p.name.lower() == args.pdf.lower()]
        if not matches:
            sample = "\n".join(p.name for p in pdf_files[:15])
            raise FileNotFoundError(
                f"PDF not found: {args.pdf}\nAvailable (first 15):\n{sample}"
            )
        pdf_files = matches

    if args.limit > 0:
        pdf_files = pdf_files[: args.limit]

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    BY_DOCUMENT_DIR.mkdir(parents=True, exist_ok=True)

    all_records: list[dict] = []
    per_doc_summary: list[dict] = []
    hash_cache: dict[Path, str] = {}
    last_result: DocumentChunkResult | None = None

    for pdf_path in pdf_files:
        try:
            result = chunk_pdf(
                pdf_path,
                max_tokens=args.max_tokens,
                min_tokens=args.min_tokens,
                pdf_hash_cache=hash_cache,
            )
        except Exception as exc:
            logger.exception("Failed on %s: %s", pdf_path.name, exc)
            per_doc_summary.append({
                "source_pdf": pdf_path.name,
                "status": "failed",
                "error": str(exc),
            })
            continue

        last_result = result
        doc_path = BY_DOCUMENT_DIR / f"{safe_stem(pdf_path.name)}.jsonl"
        write_jsonl(doc_path, result.records)
        all_records.extend(result.records)

        per_doc_summary.append({
            "source_pdf": pdf_path.name,
            "source_pdf_sha256": result.pdf_sha256,
            "status": "success",
            "chunk_count": len(result.records),
            "output_jsonl": str(doc_path.relative_to(ROOT)),
            "diagnostics": result.diagnostics,
            "chunk_params": result.chunk_params,
        })

    combined_path = OUTPUT_DIR / "chunks.jsonl"
    write_jsonl(combined_path, all_records)

    token_total = sum(r.get("token_count") or 0 for r in all_records)
    char_total = sum(r.get("char_count") or 0 for r in all_records)

    summary = {
        "phase": 1,
        "pdfs_attempted": len(pdf_files),
        "pdfs_succeeded": sum(1 for s in per_doc_summary if s.get("status") == "success"),
        "pdfs_failed": sum(1 for s in per_doc_summary if s.get("status") == "failed"),
        "total_chunks": len(all_records),
        "total_tokens_reported": token_total,
        "total_characters": char_total,
        "chunking_defaults": {
            "max_tokens": args.max_tokens,
            "min_tokens": args.min_tokens,
        },
        "combined_jsonl": str(combined_path.relative_to(ROOT)),
        "per_document_dir": str(BY_DOCUMENT_DIR.relative_to(ROOT)),
        "documents": per_doc_summary,
    }

    summary_path = OUTPUT_DIR / "chunking_summary.json"
    summary_path.write_text(
        json.dumps(summary, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )

    logger.info("Wrote %s (%d chunks)", combined_path, len(all_records))
    logger.info("Summary: %s", summary_path)

    if args.preview and last_result is not None:
        print("\n--- preview (last PDF) ---\n")
        for row in last_result.records[: args.preview]:
            pages = f"p{row['page_start']}"
            if row["page_end"] != row["page_start"]:
                pages += f"-{row['page_end']}"
            path = " > ".join(row["section_path"]) or "(no section)"
            snippet = row["text"].replace("\n", " ")[:200]
            print(f"[{row['local_chunk_id']}] {pages} | {path}")
            print(f"  {snippet}\n")


if __name__ == "__main__":
    main()