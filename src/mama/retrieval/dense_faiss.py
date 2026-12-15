from __future__ import annotations

import json
import logging
import re
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import faiss
import numpy as np

from mama.chunks.io import index_text_for_sparse, load_chunks, sha256_file
from mama.retrieval.embeddings import encode_corpus, encode_query, get_encoder
from mama.retrieval.types import RetrievalHit
from mama.settings import Settings

logger = logging.getLogger("mama.dense")

MANIFEST_NAME = "index_manifest.json"
FAISS_NAME = "vectors.faiss"
CHUNK_IDS_NAME = "chunk_ids.json"
DEFAULT_MODEL = "BAAI/bge-small-en-v1.5"
DEFAULT_BATCH_SIZE = 64


def _utc_now() -> str:
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat()


def _model_slug(model_name: str) -> str:
    slug = re.sub(r"[^a-zA-Z0-9._-]+", "_", model_name)
    return slug.strip("_") or "model"


def dense_index_dir(settings: Settings, model_name: str | None = None) -> Path:
    model = model_name or settings.embedding_model
    return settings.dense_index_dir / _model_slug(model)


def manifest_path(settings: Settings, model_name: str | None = None) -> Path:
    return dense_index_dir(settings, model_name) / MANIFEST_NAME


def read_manifest(
    settings: Settings,
    model_name: str | None = None,
) -> dict[str, Any] | None:
    path = manifest_path(settings, model_name)
    if not path.is_file():
        return None
    return json.loads(path.read_text(encoding="utf-8"))


def chunks_stale(settings: Settings, model_name: str | None = None) -> bool:
    manifest = read_manifest(settings, model_name)
    if manifest is None:
        return True
    index_dir = dense_index_dir(settings, model_name)
    if not (index_dir / FAISS_NAME).is_file():
        return True
    try:
        current = sha256_file(settings.chunks_jsonl)
    except FileNotFoundError:
        return True
    return manifest.get("chunks_sha256") != current


def build_dense_index(
    settings: Settings,
    *,
    force: bool = False,
    batch_size: int = DEFAULT_BATCH_SIZE,
    model_name: str | None = None,
) -> dict[str, Any]:
    model_name = model_name or settings.embedding_model
    index_dir = dense_index_dir(settings, model_name)
    index_dir.mkdir(parents=True, exist_ok=True)

    if not force and not chunks_stale(settings, model_name):
        manifest = read_manifest(settings, model_name)
        assert manifest is not None
        logger.info(
            "Dense index up to date (%d vectors). Use --force to rebuild.",
            manifest.get("chunk_count"),
        )
        return manifest

    chunks = load_chunks(settings.chunks_jsonl)
    if not chunks:
        raise RuntimeError(f"No chunks in {settings.chunks_jsonl}")

    texts = [index_text_for_sparse(c) for c in chunks]
    chunk_ids = [c["chunk_id"] for c in chunks]

    get_encoder(model_name)
    embeddings = encode_corpus(model_name, texts, batch_size=batch_size)
    embeddings = np.asarray(embeddings, dtype=np.float32)

    dim = int(embeddings.shape[1])
    index = faiss.IndexFlatIP(dim)
    index.add(embeddings)

    faiss.write_index(index, str(index_dir / FAISS_NAME))
    (index_dir / CHUNK_IDS_NAME).write_text(
        json.dumps(chunk_ids, ensure_ascii=False),
        encoding="utf-8",
    )

    chunks_hash = sha256_file(settings.chunks_jsonl)
    manifest = {
        "index_type": "faiss_flat_ip",
        "index_version": 1,
        "built_at": _utc_now(),
        "embedding_model": model_name,
        "embedding_dim": dim,
        "chunks_path": str(settings.chunks_jsonl.relative_to(settings.root)),
        "chunks_sha256": chunks_hash,
        "chunk_count": len(chunks),
        "batch_size": batch_size,
        "index_dir": str(index_dir.relative_to(settings.root)),
    }
    manifest_path(settings, model_name).write_text(
        json.dumps(manifest, indent=2),
        encoding="utf-8",
    )
    logger.info(
        "Built dense index: %d vectors (dim=%d) -> %s",
        len(chunks),
        dim,
        index_dir,
    )
    return manifest


class DenseFaissRetriever:
    def __init__(self, settings: Settings | None = None):
        self.settings = settings or Settings.load()
        self._index: faiss.Index | None = None
        self._chunk_ids: list[str] | None = None
        self._chunk_by_id: dict[str, dict[str, Any]] | None = None
        self._model_name: str | None = None

    def _ensure_loaded(self) -> None:
        if self._index is not None and self._chunk_ids is not None:
            return

        model_name = self.settings.embedding_model
        if not manifest_path(self.settings, model_name).is_file():
            raise FileNotFoundError(
                f"No dense index at {dense_index_dir(self.settings, model_name)}. "
                "Run: mama build dense"
            )

        index_dir = dense_index_dir(self.settings, model_name)
        self._index = faiss.read_index(str(index_dir / FAISS_NAME))
        self._chunk_ids = json.loads(
            (index_dir / CHUNK_IDS_NAME).read_text(encoding="utf-8")
        )

        chunks = load_chunks(self.settings.chunks_jsonl)
        self._chunk_by_id = {c["chunk_id"]: c for c in chunks}
        self._model_name = model_name

    def _hit_from_chunk(
        self,
        chunk: dict[str, Any],
        score: float,
    ) -> RetrievalHit:
        return RetrievalHit(
            chunk_id=chunk["chunk_id"],
            score=score,
            retriever="dense",
            text=chunk["text"],
            source_pdf=chunk["source_pdf"],
            page_start=int(chunk["page_start"]),
            page_end=int(chunk["page_end"]),
            section_path=list(chunk.get("section_path") or []),
            metadata={
                "section_id": chunk.get("section_id"),
                "types": chunk.get("types"),
                "content_hash": chunk.get("content_hash"),
            },
        )

    def search(
        self,
        query: str,
        *,
        k: int = 8,
        source_pdf: str | None = None,
        oversample: int = 4,
    ) -> list[RetrievalHit]:
        query = query.strip()
        if not query:
            return []

        self._ensure_loaded()
        assert self._index is not None
        assert self._chunk_ids is not None
        assert self._chunk_by_id is not None

        num_docs = len(self._chunk_ids)
        if k > num_docs:
            k = num_docs

        fetch_k = min(num_docs, max(k, k * oversample))
        if source_pdf:
            fetch_k = min(num_docs, k * oversample * 3)

        assert self._model_name is not None
        query_vec = encode_query(self._model_name, query)
        scores, indices = self._index.search(query_vec, fetch_k)

        hits: list[RetrievalHit] = []
        target_pdf = source_pdf.lower() if source_pdf else None

        for score, idx in zip(scores[0], indices[0]):
            if idx < 0:
                continue
            chunk_id = self._chunk_ids[int(idx)]
            chunk = self._chunk_by_id.get(chunk_id)
            if chunk is None:
                continue
            if target_pdf and chunk["source_pdf"].lower() != target_pdf:
                continue
            hits.append(self._hit_from_chunk(chunk, float(score)))
            if len(hits) >= k:
                break

        return hits