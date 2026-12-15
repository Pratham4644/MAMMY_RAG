from __future__ import annotations

from functools import lru_cache

from mama.generation.rag import RAGService
from mama.retrieval.hybrid import HybridRetriever
from mama.settings import Settings


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    return Settings.load()


@lru_cache(maxsize=1)
def get_retriever() -> HybridRetriever:
    return HybridRetriever(get_settings())


@lru_cache(maxsize=1)
def get_rag_service() -> RAGService:
    return RAGService(get_settings())


def reset_cached_services() -> None:
    """For tests or settings hot-reload (not used in production)."""
    get_settings.cache_clear()
    get_retriever.cache_clear()
    get_rag_service.cache_clear()