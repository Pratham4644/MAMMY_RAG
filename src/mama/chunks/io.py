from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any, Iterator


REQUIRED_FIELDS = frozenset({
    "chunk_id",
    "source_pdf",
    "page_start",
    "page_end",
    "text",
})


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def iter_chunks(path: Path) -> Iterator[dict[str, Any]]:
    if not path.is_file():
        raise FileNotFoundError(f"Chunk file not found: {path}")

    with path.open(encoding="utf-8") as handle:
        for line_no, line in enumerate(handle, start=1):
            line = line.strip()
            if not line:
                continue
            row = json.loads(line)
            missing = REQUIRED_FIELDS - set(row)
            if missing:
                raise ValueError(
                    f"{path}:{line_no} missing fields: {sorted(missing)}"
                )
            yield row


def load_chunks(path: Path) -> list[dict[str, Any]]:
    rows = list(iter_chunks(path))
    seen: set[str] = set()
    unique: list[dict[str, Any]] = []
    for row in rows:
        cid = row["chunk_id"]
        if cid in seen:
            continue
        seen.add(cid)
        unique.append(row)
    return unique


def index_text_for_sparse(chunk: dict[str, Any]) -> str:
    """Bread crumb + body improves BM25 on section titles not repeated in body."""
    path = chunk.get("section_path") or []
    prefix = " > ".join(path) if path else ""
    body = (chunk.get("text") or "").strip()
    if prefix and body:
        return f"{prefix}\n\n{body}"
    return prefix or body