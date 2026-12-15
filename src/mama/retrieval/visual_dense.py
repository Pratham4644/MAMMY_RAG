from __future__ import annotations

import json
import logging
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import faiss
import numpy as np

from mama.chunks.io import sha256_file
from mama.retrieval.dense_faiss import (
    DEFAULT_BATCH_SIZE,
    FAISS_NAME,
    MANIFEST_NAME,
    CHUNK_IDS_NAME,
    _model_slug,
    _utc_now,
)
from mama.retrieval.embeddings import encode_corpus, encode_query, get_encoder
from mama.retrieval.types import RetrievalHit
from mama.settings import Settings
from mama.visual.ingest import build_visual_chunks_jsonl, load_visual_chunks

logger = logging.getLogger("mama.visual.dense")


def visual_dense_index_dir(settings: Settings, model_name: str | None = None) -> Path:
    model = model_name or settings.embedding_model
    return settings.visual_dense_index_dir / _model_slug(model)


def visual_manifest_path(settings: Settings, model_name: str | None = None) -> Path:
    return visual_dense_index_dir(settings, model_name) / MANIFEST_NAME


def read_visual_manifest(
    settings: Settings,
    model_name: str | None = None,
) -> dict[str, Any] | None:
    path = visual_manifest_path(settings, model_name)
    if not path.is_file():
        return None
    return json.loads(path.read_text(encoding="utf-8"))


def visual_index_stale(settings: Settings, model_name: str | None = None) -> bool:
    manifest = read_visual_manifest(settings, model_name)
    if manifest is None:
        return True
    index_dir = visual_dense_index_dir(settings, model_name)
    if not (index_dir / FAISS_NAME).is_file():
        return True
    try:
        current = sha256_file(settings.visual_chunks_jsonl)
    except FileNotFoundError:
        return True
    return manifest.get("chunks_sha256") != current


def build_visual_index(
    settings: Settings,
    *,
    force: bool = False,
    rebuild_chunks: bool = True,
    batch_size: int = DEFAULT_BATCH_SIZE,
    model_name: str | None = None,
) -> dict[str, Any]:
    if rebuild_chunks or not settings.visual_chunks_jsonl.is_file():
        build_visual_chunks_jsonl(settings)

    index_dir = visual_dense_index_dir(settings, model_name)
    index_dir.mkdir(parents=True, exist_ok=True)

    if not force and not visual_index_stale(settings, model_name):
        manifest = read_visual_manifest(settings, model_name)
        assert manifest is not None
        logger.info(
            "Visual index up to date (%d assets). Use --force to rebuild.",
            manifest.get("chunk_count"),
        )
        return manifest

    chunks = load_visual_chunks(settings.visual_chunks_jsonl)
    if not chunks:
        raise RuntimeError("No visual chunks to index")

    texts = [c.get("index_text") or c["text"] for c in chunks]
    chunk_ids = [c["chunk_id"] for c in chunks]

    model_name = model_name or settings.embedding_model
    get_encoder(model_name)
    embeddings = np.asarray(
        encode_corpus(model_name, texts, batch_size=batch_size),
        dtype=np.float32,
    )

    dim = int(embeddings.shape[1])
    index = faiss.IndexFlatIP(dim)
    index.add(embeddings)

    faiss.write_index(index, str(index_dir / FAISS_NAME))
    (index_dir / CHUNK_IDS_NAME).write_text(
        json.dumps(chunk_ids, ensure_ascii=False),
        encoding="utf-8",
    )

    chunks_hash = sha256_file(settings.visual_chunks_jsonl)
    manifest = {
        "index_type": "visual_faiss_flat_ip",
        "index_version": 1,
        "built_at": _utc_now(),
        "embedding_model": model_name,
        "embedding_dim": dim,
        "chunks_path": str(settings.visual_chunks_jsonl.relative_to(settings.root)),
        "chunks_sha256": chunks_hash,
        "chunk_count": len(chunks),
        "batch_size": batch_size,
        "index_dir": str(index_dir.relative_to(settings.root)),
    }
    visual_manifest_path(settings, model_name).write_text(
        json.dumps(manifest, indent=2),
        encoding="utf-8",
    )
    logger.info("Built visual index: %d assets -> %s", len(chunks), index_dir)
    return manifest


class VisualDenseRetriever:
    def __init__(self, settings: Settings | None = None):
        self.settings = settings or Settings.load()
        self._index: faiss.Index | None = None
        self._chunk_ids: list[str] | None = None
        self._by_id: dict[str, dict[str, Any]] | None = None
        self._model_name: str | None = None

    def _ensure_loaded(self) -> None:
        if self._index is not None:
            return

        model_name = self.settings.embedding_model
        index_dir = visual_dense_index_dir(self.settings, model_name)
        if not visual_manifest_path(self.settings, model_name).is_file():
            raise FileNotFoundError(
                f"No visual index at {index_dir}. Run: mama build visual"
            )

        self._index = faiss.read_index(str(index_dir / FAISS_NAME))
        self._chunk_ids = json.loads(
            (index_dir / CHUNK_IDS_NAME).read_text(encoding="utf-8")
        )
        chunks = load_visual_chunks(self.settings.visual_chunks_jsonl)
        self._by_id = {c["chunk_id"]: c for c in chunks}
        self._model_name = model_name

    def _to_hit(self, chunk: dict[str, Any], score: float) -> RetrievalHit:
        page = int(chunk["page_start"])
        return RetrievalHit(
            chunk_id=chunk["chunk_id"],
            score=score,
            retriever="visual_dense",
            text=chunk["text"],
            source_pdf=chunk["source_pdf"],
            page_start=page,
            page_end=page,
            section_path=["(visual page render)"],
            metadata={
                "modality": "visual",
                "image_path": chunk.get("image_path"),
                "asset_id": chunk.get("asset_id"),
                "image_rich_candidate": chunk.get("image_rich_candidate"),
                "low_text_candidate": chunk.get("low_text_candidate"),
            },
        )

    def search(
        self,
        query: str,
        *,
        k: int = 4,
        source_pdf: str | None = None,
        oversample: int = 4,
    ) -> list[RetrievalHit]:
        query = query.strip()
        if not query:
            return []

        self._ensure_loaded()
        assert self._index is not None
        assert self._chunk_ids is not None
        assert self._by_id is not None

        num_docs = len(self._chunk_ids)
        k = min(k, num_docs)
        fetch_k = min(num_docs, max(k, k * oversample))
        if source_pdf:
            fetch_k = min(num_docs, k * oversample * 3)

        assert self._model_name is not None
        query_vec = encode_query(self._model_name, query)
        scores, indices = self._index.search(query_vec, fetch_k)

        hits: list[RetrievalHit] = []
        target = source_pdf.lower() if source_pdf else None

        for score, idx in zip(scores[0], indices[0]):
            if idx < 0:
                continue
            chunk_id = self._chunk_ids[int(idx)]
            chunk = self._by_id.get(chunk_id)
            if chunk is None:
                continue
            if target and chunk["source_pdf"].lower() != target:
                continue
            hits.append(self._to_hit(chunk, float(score)))
            if len(hits) >= k:
                break

        return hits