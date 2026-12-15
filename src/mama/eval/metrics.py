"""Retrieval ranking metrics against PDF/page gold labels."""

from __future__ import annotations

import math
from typing import Any

from mama.retrieval.types import RetrievalHit


def is_gold(hit: dict[str, Any], gold: list[dict[str, Any]]) -> bool:
    return any(
        hit["pdf"] == g["pdf"] and hit["page"] in g["pages"] for g in gold
    )


def _metrics_from_relevance(rel: list[bool], k: int) -> dict[str, float]:
    rel_k = rel[:k]
    recall_at_k = float(any(rel_k))
    rank = next((i + 1 for i, r in enumerate(rel_k) if r), None)
    mrr = 1 / rank if rank else 0.0
    dcg = sum(float(r) / math.log2(i + 2) for i, r in enumerate(rel_k))
    ideal = sum(1 / math.log2(i + 2) for i in range(min(int(sum(rel_k)), k)))
    ndcg = dcg / ideal if ideal else 0.0
    out: dict[str, float] = {
        "hit@1": float(rel[0]) if rel else 0.0,
        "recall@3": float(any(rel[:3])),
        "recall@5": float(any(rel[:5])),
        "recall@k": recall_at_k,
        "mrr": mrr,
        "ndcg": ndcg,
    }
    return out


def retrieval_metrics(
    hits: list[dict[str, Any]],
    gold: list[dict[str, Any]],
    k: int = 8,
) -> dict[str, float]:
    rel = [is_gold(h, gold) for h in hits[:k]]
    return _metrics_from_relevance(rel, k)


def hit_is_gold(hit: RetrievalHit, gold: list[dict[str, Any]]) -> bool:
    """Chunk-level relevance: any page in the chunk matches a gold page."""
    for page in range(hit.page_start, hit.page_end + 1):
        if is_gold({"pdf": hit.source_pdf, "page": page}, gold):
            return True
    return False


def retrieval_metrics_for_hits(
    hits: list[RetrievalHit],
    gold: list[dict[str, Any]],
    k: int = 8,
) -> dict[str, float]:
    rel = [hit_is_gold(h, gold) for h in hits[:k]]
    return _metrics_from_relevance(rel, k)