from __future__ import annotations

import logging
from functools import lru_cache
from typing import Any

import numpy as np

logger = logging.getLogger("mama.embeddings")


@lru_cache(maxsize=2)
def get_encoder(model_name: str):
    """Single shared SentenceTransformer per model (production: load once per process)."""
    from sentence_transformers import SentenceTransformer

    logger.info("Loading embedding model (cached): %s", model_name)
    return SentenceTransformer(model_name)


def encode_corpus(
    model_name: str,
    texts: list[str],
    *,
    batch_size: int = 64,
) -> np.ndarray:
    model = get_encoder(model_name)
    return model.encode(
        texts,
        batch_size=batch_size,
        show_progress_bar=True,
        normalize_embeddings=True,
        convert_to_numpy=True,
    )


def encode_query(model_name: str, query: str) -> np.ndarray:
    model = get_encoder(model_name)
    kwargs: dict[str, Any] = {
        "normalize_embeddings": True,
        "convert_to_numpy": True,
    }
    prompts = getattr(model, "prompts", None)
    if isinstance(prompts, dict) and "query" in prompts:
        vec = model.encode([query], prompt_name="query", **kwargs)
    else:
        vec = model.encode([query], **kwargs)
    return np.asarray(vec, dtype=np.float32)


def warmup_encoder(model_name: str) -> None:
    encode_query(model_name, "warmup")