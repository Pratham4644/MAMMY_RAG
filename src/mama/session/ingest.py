from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass

import fitz

MAX_CHUNK_CHARS = 900
MIN_CHUNK_CHARS = 80


@dataclass(frozen=True)
class ParsedChunk:
    chunk_id: str
    text: str
    page_start: int
    page_end: int
    section_path: list[str]


def _chunk_id(session_id: str, filename: str, page: int, seq: int, text: str) -> str:
    raw = f"{session_id}|{filename}|{page}|{seq}|{text[:120]}".encode("utf-8")
    return hashlib.sha256(raw).hexdigest()


def _split_page_text(text: str) -> list[str]:
    text = re.sub(r"\s+", " ", text).strip()
    if not text:
        return []
    if len(text) <= MAX_CHUNK_CHARS:
        return [text]

    parts: list[str] = []
    start = 0
    while start < len(text):
        end = min(start + MAX_CHUNK_CHARS, len(text))
        if end < len(text):
            space = text.rfind(" ", start, end)
            if space > start + MIN_CHUNK_CHARS:
                end = space
        piece = text[start:end].strip()
        if len(piece) >= MIN_CHUNK_CHARS or not parts:
            parts.append(piece)
        start = end
    return parts


def parse_report_pdf(
    session_id: str,
    filename: str,
    data: bytes,
    *,
    max_pages: int,
) -> tuple[list[ParsedChunk], int]:
    """Extract text chunks from an uploaded PDF (in-memory only)."""
    safe_name = filename.replace("\\", "/").split("/")[-1] or "report.pdf"
    doc = fitz.open(stream=data, filetype="pdf")
    page_count = min(doc.page_count, max_pages)

    chunks: list[ParsedChunk] = []
    for page_idx in range(page_count):
        page = doc.load_page(page_idx)
        page_num = page_idx + 1
        text = page.get_text("text") or ""
        for seq, piece in enumerate(_split_page_text(text)):
            chunks.append(
                ParsedChunk(
                    chunk_id=_chunk_id(session_id, safe_name, page_num, seq, piece),
                    text=piece,
                    page_start=page_num,
                    page_end=page_num,
                    section_path=["Your report", safe_name],
                )
            )
    doc.close()
    return chunks, page_count