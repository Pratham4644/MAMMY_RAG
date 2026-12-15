from __future__ import annotations

import logging

from mama.api.state import get_retriever, get_settings
from mama.retrieval.embeddings import warmup_encoder
from mama.retrieval.reranker import warmup_reranker
from mama.retrieval.sparse_bm25 import SparseBM25Retriever

logger = logging.getLogger("mama.api.startup")


def warmup_services() -> None:
    settings = get_settings()
    logger.info("Warming up retrieval indexes...")
    retriever = get_retriever()
    SparseBM25Retriever(settings)._ensure_loaded()
    retriever.dense._ensure_loaded()
    try:
        retriever._visual_retriever()._ensure_loaded()
    except FileNotFoundError:
        logger.warning("Visual index not built; skipping visual warmup")
    if settings.warmup_on_start:
        logger.info("Warming up embedding model: %s", settings.embedding_model)
        warmup_encoder(settings.embedding_model)
        if settings.rerank_enabled:
            logger.info("Warming up reranker: %s", settings.rerank_model)
            warmup_reranker(settings.rerank_model)
    logger.info("Warmup complete")