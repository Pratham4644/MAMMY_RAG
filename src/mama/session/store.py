from __future__ import annotations

import logging
import re
import threading
import time
import uuid
from dataclasses import dataclass, field
from typing import Any

import bm25s
import Stemmer

from mama.retrieval.types import RetrievalHit
from mama.session.ingest import (
    MIN_CHUNK_CHARS,
    ParsedChunk,
    _chunk_id,
    _split_page_text,
    parse_report_pdf,
)

logger = logging.getLogger("mama.session")

_SESSION_ID_RE = re.compile(
    r"^[0-9a-f]{8}-[0-9a-f]{4}-[1-5][0-9a-f]{3}-[89ab][0-9a-f]{3}-[0-9a-f]{12}$",
    re.I,
)
_STEMMER = Stemmer.Stemmer("english")

_store: "SessionStore | None" = None


def validate_session_id(session_id: str) -> str:
    sid = session_id.strip()
    if not _SESSION_ID_RE.match(sid):
        raise ValueError("Invalid session id (expected UUID v4).")
    return sid


@dataclass
class UploadedDocMeta:
    filename: str
    pages_indexed: int
    chunk_count: int
    uploaded_at: float


@dataclass
class SessionBucket:
    session_id: str
    created_at: float
    last_seen: float
    documents: list[UploadedDocMeta] = field(default_factory=list)
    chunks: list[ParsedChunk] = field(default_factory=list)
    corpus: list[dict[str, Any]] = field(default_factory=list)
    _bm25: Any = field(default=None, repr=False)

    def rebuild_index(self) -> None:
        if not self.chunks:
            self._bm25 = None
            self.corpus = []
            return
        self.corpus = [
            {
                "chunk_id": c.chunk_id,
                "text": c.text,
                "source_pdf": c.section_path[-1] if c.section_path else "your-report.pdf",
                "page_start": c.page_start,
                "page_end": c.page_end,
                "section_path": list(c.section_path),
            }
            for c in self.chunks
        ]
        corpus_tokens = bm25s.tokenize([c.text for c in self.chunks], stemmer=_STEMMER)
        self._bm25 = bm25s.BM25()
        self._bm25.index(corpus_tokens)


class SessionStore:
    """In-memory, per-session uploads. Never written to the main RAG indexes."""

    def __init__(
        self,
        *,
        ttl_seconds: int = 4 * 3600,
        max_bytes: int = 8_000_000,
        max_pages: int = 40,
        max_documents: int = 3,
    ):
        self.ttl_seconds = ttl_seconds
        self.max_bytes = max_bytes
        self.max_pages = max_pages
        self.max_documents = max_documents
        self._lock = threading.RLock()
        self._sessions: dict[str, SessionBucket] = {}

    def purge_expired(self) -> int:
        now = time.time()
        removed = 0
        with self._lock:
            expired = [
                sid
                for sid, bucket in self._sessions.items()
                if now - bucket.last_seen > self.ttl_seconds
            ]
            for sid in expired:
                del self._sessions[sid]
                removed += 1
        if removed:
            logger.info("Purged %s expired chat session(s)", removed)
        return removed

    def _bucket(self, session_id: str) -> SessionBucket:
        sid = validate_session_id(session_id)
        self.purge_expired()
        now = time.time()
        with self._lock:
            bucket = self._sessions.get(sid)
            if bucket is None:
                bucket = SessionBucket(session_id=sid, created_at=now, last_seen=now)
                self._sessions[sid] = bucket
            else:
                bucket.last_seen = now
            return bucket

    def clear(self, session_id: str) -> bool:
        sid = validate_session_id(session_id)
        with self._lock:
            if sid in self._sessions:
                del self._sessions[sid]
                return True
        return False

    def list_documents(self, session_id: str) -> list[UploadedDocMeta]:
        bucket = self._bucket(session_id)
        with self._lock:
            return list(bucket.documents)

    def add_pdf(
        self,
        session_id: str,
        filename: str,
        data: bytes,
    ) -> UploadedDocMeta:
        if len(data) > self.max_bytes:
            raise ValueError(f"File too large (max {self.max_bytes // 1_000_000} MB).")
        if not data.startswith(b"%PDF"):
            raise ValueError("Only PDF medical reports are supported for now.")

        bucket = self._bucket(session_id)
        with self._lock:
            if len(bucket.documents) >= self.max_documents:
                raise ValueError(
                    f"Maximum {self.max_documents} reports per chat session."
                )

        parsed, pages = parse_report_pdf(
            session_id,
            filename,
            data,
            max_pages=self.max_pages,
        )
        if not parsed:
            raise ValueError("No readable text found in this PDF.")

        meta = UploadedDocMeta(
            filename=filename.replace("\\", "/").split("/")[-1],
            pages_indexed=pages,
            chunk_count=len(parsed),
            uploaded_at=time.time(),
        )
        with self._lock:
            bucket.chunks.extend(parsed)
            bucket.documents.append(meta)
            bucket.rebuild_index()
        logger.info(
            "Session %s: added %s (%s chunks)", session_id[:8], meta.filename, meta.chunk_count
        )
        return meta

    def add_eval_text_pages(
        self,
        session_id: str,
        filename: str,
        pages: list[dict[str, Any]],
    ) -> UploadedDocMeta:
        """Inject text pages for eval only (no PDF bytes)."""
        safe_name = filename.replace("\\", "/").split("/")[-1] or "report.pdf"
        bucket = self._bucket(session_id)
        parsed: list[ParsedChunk] = []
        for entry in pages:
            page_num = int(entry["page"])
            text = str(entry.get("text") or "").strip()
            if len(text) < MIN_CHUNK_CHARS and not parsed:
                text = text or "eval placeholder text for indexing"
            for seq, piece in enumerate(_split_page_text(text) if text else []):
                parsed.append(
                    ParsedChunk(
                        chunk_id=_chunk_id(session_id, safe_name, page_num, seq, piece),
                        text=piece,
                        page_start=page_num,
                        page_end=page_num,
                        section_path=["Your report", safe_name],
                    )
                )
        if not parsed:
            raise ValueError("session eval fixture produced no chunks")

        meta = UploadedDocMeta(
            filename=safe_name,
            pages_indexed=len({p.page_start for p in parsed}),
            chunk_count=len(parsed),
            uploaded_at=time.time(),
        )
        with self._lock:
            bucket.chunks.extend(parsed)
            bucket.documents.append(meta)
            bucket.rebuild_index()
        return meta

    def search(
        self,
        session_id: str,
        query: str,
        *,
        k: int = 4,
    ) -> list[RetrievalHit]:
        bucket = self._bucket(session_id)
        with self._lock:
            if not bucket.chunks or bucket._bm25 is None:
                return []
            query_tokens = bm25s.tokenize([query], stemmer=_STEMMER)
            results = bucket._bm25.retrieve(
                query_tokens,
                corpus=bucket.corpus,
                k=min(k, len(bucket.chunks)),
                show_progress=False,
            )

        hits: list[RetrievalHit] = []
        for doc, score in zip(results.documents[0], results.scores[0], strict=True):
            if doc is None:
                continue
            hits.append(
                RetrievalHit(
                    chunk_id=doc["chunk_id"],
                    score=float(score),
                    retriever="session_bm25",
                    text=doc["text"],
                    source_pdf=doc["source_pdf"],
                    page_start=int(doc["page_start"]),
                    page_end=int(doc["page_end"]),
                    section_path=list(doc.get("section_path") or []),
                    metadata={
                        "modality": "private_report",
                        "session_only": True,
                    },
                )
            )
        return hits


def get_session_store() -> SessionStore:
    global _store
    if _store is None:
        import os

        _store = SessionStore(
            ttl_seconds=int(os.environ.get("MAMA_SESSION_TTL_SECONDS", str(4 * 3600))),
            max_bytes=int(os.environ.get("MAMA_SESSION_MAX_BYTES", "8000000")),
            max_pages=int(os.environ.get("MAMA_SESSION_MAX_PAGES", "40")),
            max_documents=int(os.environ.get("MAMA_SESSION_MAX_DOCS", "3")),
        )
    return _store


def new_session_id() -> str:
    return str(uuid.uuid4())