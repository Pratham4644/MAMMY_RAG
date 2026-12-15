from __future__ import annotations

import json
import logging
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import bm25s
import Stemmer

from mama.chunks.io import (
    index_text_for_sparse,
    iter_chunks,
    load_chunks,
    sha256_file,
)
from mama.retrieval.types import RetrievalHit
from mama.settings import Settings

logger = logging.getLogger("mama.sparse")

MANIFEST_NAME = "index_manifest.json"
STEMMER_LANG = "english"


def _utc_now() -> str:
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat()


def _corpus_row(chunk: dict[str, Any], doc_index: int) -> dict[str, Any]:
    return {
        "doc_index": doc_index,
        "chunk_id": chunk["chunk_id"],
        "source_pdf": chunk["source_pdf"],
        "source_pdf_sha256": chunk.get("source_pdf_sha256"),
        "page_start": chunk["page_start"],
        "page_end": chunk["page_end"],
        "section_path": chunk.get("section_path") or [],
        "section_id": chunk.get("section_id"),
        "types": chunk.get("types") or [],
        "token_count": chunk.get("token_count"),
        "content_hash": chunk.get("content_hash"),
        "text": chunk["text"],
        "index_text": index_text_for_sparse(chunk),
    }


def manifest_path(settings: Settings) -> Path:
    return settings.sparse_index_dir / MANIFEST_NAME


def read_manifest(settings: Settings) -> dict[str, Any] | None:
    path = manifest_path(settings)
    if not path.is_file():
        return None
    return json.loads(path.read_text(encoding="utf-8"))


def chunks_stale(settings: Settings) -> bool:
    manifest = read_manifest(settings)
    if manifest is None:
        return True
    if not settings.sparse_index_dir.is_dir():
        return True
    try:
        current = sha256_file(settings.chunks_jsonl)
    except FileNotFoundError:
        return True
    return manifest.get("chunks_sha256") != current


def build_sparse_index(
    settings: Settings,
    *,
    force: bool = False,
) -> dict[str, Any]:
    settings.sparse_index_dir.mkdir(parents=True, exist_ok=True)

    if not force and not chunks_stale(settings):
        manifest = read_manifest(settings)
        assert manifest is not None
        logger.info(
            "Sparse index up to date (%d chunks). Use --force to rebuild.",
            manifest.get("chunk_count"),
        )
        return manifest

    chunks = load_chunks(settings.chunks_jsonl)
    if not chunks:
        raise RuntimeError(f"No chunks in {settings.chunks_jsonl}")

    corpus_records = [_corpus_row(c, i) for i, c in enumerate(chunks)]
    corpus_texts = [r["index_text"] for r in corpus_records]

    stemmer = Stemmer.Stemmer(STEMMER_LANG)
    corpus_tokens = bm25s.tokenize(
        corpus_texts,
        stemmer=stemmer,
        show_progress=True,
    )

    retriever = bm25s.BM25()
    retriever.index(corpus_tokens, show_progress=True)

    index_dir = settings.sparse_index_dir
    if index_dir.exists() and force:
        for child in index_dir.iterdir():
            if child.is_file():
                child.unlink()

    retriever.save(
        str(index_dir),
        corpus=corpus_records,
        show_progress=True,
    )

    chunks_hash = sha256_file(settings.chunks_jsonl)
    manifest = {
        "index_type": "bm25",
        "index_version": 1,
        "built_at": _utc_now(),
        "chunks_path": str(settings.chunks_jsonl.relative_to(settings.root)),
        "chunks_sha256": chunks_hash,
        "chunk_count": len(chunks),
        "stemmer": STEMMER_LANG,
        "bm25s_version": getattr(bm25s, "__version__", None),
        "index_dir": str(index_dir.relative_to(settings.root)),
    }
    manifest_path(settings).write_text(
        json.dumps(manifest, indent=2),
        encoding="utf-8",
    )
    logger.info("Built sparse index: %d chunks -> %s", len(chunks), index_dir)
    return manifest


class SparseBM25Retriever:
    """Production sparse retriever; swap/add dense retriever for hybrid in Phase 3."""

    def __init__(self, settings: Settings | None = None):
        self.settings = settings or Settings.load()
        self._retriever: bm25s.BM25 | None = None
        self._stemmer = Stemmer.Stemmer(STEMMER_LANG)

    def _ensure_loaded(self) -> bm25s.BM25:
        if self._retriever is not None:
            return self._retriever

        index_dir = self.settings.sparse_index_dir
        if not manifest_path(self.settings).is_file():
            raise FileNotFoundError(
                f"No sparse index manifest at {manifest_path(self.settings)}. "
                "Run: python -m mama build sparse"
            )

        self._retriever = bm25s.BM25.load(
            str(index_dir),
            load_corpus=True,
        )
        return self._retriever

    def search(
        self,
        query: str,
        *,
        k: int = 8,
        source_pdf: str | None = None,
    ) -> list[RetrievalHit]:
        query = query.strip()
        if not query:
            return []

        retriever = self._ensure_loaded()
        corpus = retriever.corpus
        num_docs = len(corpus) if corpus is not None else retriever.scores["num_docs"]

        if k > num_docs:
            k = num_docs

        query_tokens = bm25s.tokenize(
            [query],
            stemmer=self._stemmer,
        )

        weight_mask = None
        if source_pdf:
            import numpy as np

            target = source_pdf.lower()
            mask = np.ones(num_docs, dtype=bool)
            for i, doc in enumerate(corpus or []):
                name = (doc.get("source_pdf") or "").lower()
                if name != target:
                    mask[i] = False
            weight_mask = mask

        results = retriever.retrieve(
            query_tokens,
            corpus=corpus,
            k=k,
            show_progress=False,
            weight_mask=weight_mask,
        )

        hits: list[RetrievalHit] = []
        for doc, score in zip(results.documents[0], results.scores[0]):
            if doc is None:
                continue
            hits.append(
                RetrievalHit(
                    chunk_id=doc["chunk_id"],
                    score=float(score),
                    retriever="bm25",
                    text=doc["text"],
                    source_pdf=doc["source_pdf"],
                    page_start=int(doc["page_start"]),
                    page_end=int(doc["page_end"]),
                    section_path=list(doc.get("section_path") or []),
                    metadata={
                        "section_id": doc.get("section_id"),
                        "types": doc.get("types"),
                        "content_hash": doc.get("content_hash"),
                    },
                )
            )
        return hits


def chunk_stream_meta(settings: Settings) -> dict[str, Any]:
    path = settings.chunks_jsonl
    count = 0
    for _ in iter_chunks(path):
        count += 1
    return {
        "path": str(path),
        "sha256": sha256_file(path),
        "chunk_count": count,
    }