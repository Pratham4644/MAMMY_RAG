"""
Quick stats and spot-checks for Phase 1 chunk JSONL (learning / QA).
"""

from __future__ import annotations

import argparse
import json
import statistics
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_JSONL = ROOT / "data" / "chunks" / "chunks.jsonl"


def load_records(path: Path) -> list[dict]:
    rows = []
    with path.open(encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description="Summarize chunk JSONL.")
    parser.add_argument(
        "--jsonl",
        type=Path,
        default=DEFAULT_JSONL,
        help="Path to chunks.jsonl (default: data/chunks/chunks.jsonl).",
    )
    parser.add_argument(
        "--query",
        type=str,
        default=None,
        help="Case-insensitive substring search in chunk text (show up to 5 hits).",
    )
    args = parser.parse_args()

    if not args.jsonl.is_file():
        raise FileNotFoundError(
            f"Missing {args.jsonl}. Run: python src/text_chunk_pipeline.py"
        )

    rows = load_records(args.jsonl)
    by_pdf = Counter()
    tokens = []
    chars = []

    for r in rows:
        by_pdf[r["source_pdf"]] += 1
        if r.get("token_count") is not None:
            tokens.append(r["token_count"])
        chars.append(r.get("char_count") or 0)

    type_counter: Counter[str] = Counter()
    for r in rows:
        for t in r.get("types") or []:
            type_counter[t] += 1

    print(f"File     : {args.jsonl}")
    print(f"Chunks   : {len(rows)}")
    print(f"PDFs     : {len(by_pdf)}")
    if tokens:
        print(
            f"Tokens   : min={min(tokens)} med={statistics.median(tokens):.0f} "
            f"max={max(tokens)} (sum={sum(tokens)})"
        )
    print(f"Chars    : sum={sum(chars):,}")
    print("\nChunks per PDF:")
    for name, count in by_pdf.most_common():
        print(f"  {count:4d}  {name}")
    if type_counter:
        print("\nElement types seen in chunks (top 10):")
        for name, count in type_counter.most_common(10):
            print(f"  {count:5d}  {name}")

    if args.query:
        needle = args.query.lower()
        hits = [r for r in rows if needle in (r.get("text") or "").lower()]
        print(f"\nSearch '{args.query}': {len(hits)} match(es), showing up to 5\n")
        for r in hits[:5]:
            pages = f"p{r['page_start']}"
            if r["page_end"] != r["page_start"]:
                pages += f"-{r['page_end']}"
            print(f"  {r['source_pdf']} {pages} | {r['chunk_id'][:12]}...")
            idx = (r.get("text") or "").lower().find(needle)
            start = max(0, idx - 60)
            snippet = r["text"][start : start + 160].replace("\n", " ")
            print(f"    ...{snippet}...\n")


if __name__ == "__main__":
    main()