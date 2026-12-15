from __future__ import annotations

import logging
from functools import lru_cache

from mama.retrieval.types import RetrievalHit

logger = logging.getLogger("mama.reranker")

DEFAULT_RERANK_MODEL = "BAAI/bge-reranker-base"
# Cross-encoder context is limited; enough for ranking signal without huge latency.
_MAX_PASSAGE_CHARS = 1500


@lru_cache(maxsize=2)
def get_cross_encoder(model_name: str):
    from sentence_transformers import CrossEncoder

    logger.info("Loading cross-encoder (cached): %s", model_name)
    return CrossEncoder(model_name)


def warmup_reranker(model_name: str) -> None:
    model = get_cross_encoder(model_name)
    model.predict([["warmup query", "warmup passage"]])


def rerank_hits(
    query: str,
    hits: list[RetrievalHit],
    *,
    model_name: str,
    k: int,
) -> list[RetrievalHit]:
    if not hits or k <= 0:
        return []
    if len(hits) == 1:
        sole = hits[0]
        return [
            RetrievalHit(
                chunk_id=sole.chunk_id,
                score=sole.score,
                retriever="hybrid_rerank" if sole.retriever.startswith("hybrid") else sole.retriever,
                text=sole.text,
                source_pdf=sole.source_pdf,
                page_start=sole.page_start,
                page_end=sole.page_end,
                section_path=sole.section_path,
                metadata={**sole.metadata, "rerank_score": sole.score},
            )
        ]

    model = get_cross_encoder(model_name)
    pairs = [
        [query, (hit.text or "")[:_MAX_PASSAGE_CHARS]]
        for hit in hits
    ]
    scores = model.predict(pairs, batch_size=8, show_progress_bar=False)
    ranked = sorted(
        zip(hits, scores, strict=True),
        key=lambda item: (-float(item[1]), item[0].chunk_id),
    )

    out: list[RetrievalHit] = []
    for hit, rerank_score in ranked[:k]:
        prior_rrf = hit.score
        out.append(
            RetrievalHit(
                chunk_id=hit.chunk_id,
                score=float(rerank_score),
                retriever="hybrid_rerank",
                text=hit.text,
                source_pdf=hit.source_pdf,
                page_start=hit.page_start,
                page_end=hit.page_end,
                section_path=hit.section_path,
                metadata={
                    **hit.metadata,
                    "fusion": hit.metadata.get("fusion", "rrf"),
                    "rrf_score": prior_rrf,
                    "rerank_score": float(rerank_score),
                    "rerank_model": model_name,
                },
            )
        )
    return out