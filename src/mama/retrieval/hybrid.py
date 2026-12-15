from __future__ import annotations

from collections import defaultdict

from mama.retrieval.dense_faiss import DenseFaissRetriever
from mama.retrieval.reranker import rerank_hits
from mama.retrieval.sparse_bm25 import SparseBM25Retriever
from mama.retrieval.types import RetrievalHit
from mama.retrieval.visual_dense import VisualDenseRetriever
from mama.settings import Settings

DEFAULT_RRF_K = 60


def reciprocal_rank_fusion(
    ranked_ids: list[list[str]],
    *,
    rrf_k: int = DEFAULT_RRF_K,
) -> list[tuple[str, float]]:
    scores: dict[str, float] = defaultdict(float)
    for ranking in ranked_ids:
        for rank, chunk_id in enumerate(ranking, start=1):
            scores[chunk_id] += 1.0 / (rrf_k + rank)
    return sorted(scores.items(), key=lambda item: (-item[1], item[0]))


class HybridRetriever:
    """BM25 + dense text, optional visual-page dense channel (Phase 5)."""

    def __init__(self, settings: Settings | None = None):
        self.settings = settings or Settings.load()
        self.sparse = SparseBM25Retriever(self.settings)
        self.dense = DenseFaissRetriever(self.settings)
        self._visual: VisualDenseRetriever | None = None

    def _visual_retriever(self) -> VisualDenseRetriever:
        if self._visual is None:
            self._visual = VisualDenseRetriever(self.settings)
        return self._visual

    def search_text(
        self,
        query: str,
        *,
        k: int = 8,
        source_pdf: str | None = None,
        mode: str = "hybrid",
        fetch_k: int | None = None,
        rrf_k: int = DEFAULT_RRF_K,
        rerank: bool | None = None,
    ) -> list[RetrievalHit]:
        mode = mode.lower().strip()
        if mode == "sparse":
            return self.sparse.search(query, k=k, source_pdf=source_pdf)
        if mode == "dense":
            return self.dense.search(query, k=k, source_pdf=source_pdf)

        if mode != "hybrid":
            raise ValueError("mode must be sparse, dense, or hybrid")

        use_rerank = (
            self.settings.rerank_enabled if rerank is None else rerank
        )
        pool = fetch_k if fetch_k is not None else (
            max(self.settings.rerank_pool, k * 2) if use_rerank else max(k * 4, 20)
        )

        sparse_hits = self.sparse.search(query, k=pool, source_pdf=source_pdf)
        dense_hits = self.dense.search(query, k=pool, source_pdf=source_pdf)

        fused = reciprocal_rank_fusion(
            [
                [h.chunk_id for h in sparse_hits],
                [h.chunk_id for h in dense_hits],
            ],
            rrf_k=rrf_k,
        )

        by_id: dict[str, RetrievalHit] = {}
        for hit in sparse_hits + dense_hits:
            by_id[hit.chunk_id] = hit

        candidates: list[RetrievalHit] = []
        for chunk_id, score in fused:
            base = by_id.get(chunk_id)
            if base is None:
                continue
            candidates.append(
                RetrievalHit(
                    chunk_id=base.chunk_id,
                    score=score,
                    retriever="hybrid_rrf",
                    text=base.text,
                    source_pdf=base.source_pdf,
                    page_start=base.page_start,
                    page_end=base.page_end,
                    section_path=base.section_path,
                    metadata={
                        **base.metadata,
                        "modality": "text",
                        "fusion": "rrf",
                        "rrf_k": rrf_k,
                    },
                )
            )

        if use_rerank and len(candidates) > k:
            return rerank_hits(
                query,
                candidates,
                model_name=self.settings.rerank_model,
                k=k,
            )

        return candidates[:k]

    def search_visual(
        self,
        query: str,
        *,
        k: int = 4,
        source_pdf: str | None = None,
    ) -> list[RetrievalHit]:
        return self._visual_retriever().search(
            query,
            k=k,
            source_pdf=source_pdf,
        )

    def search(
        self,
        query: str,
        *,
        k: int = 8,
        source_pdf: str | None = None,
        mode: str = "hybrid",
        fetch_k: int | None = None,
        rrf_k: int = DEFAULT_RRF_K,
        rerank: bool | None = None,
        include_visual: bool = False,
        k_visual: int = 3,
    ) -> list[RetrievalHit]:
        mode = mode.lower().strip()
        if mode == "visual":
            return self.search_visual(query, k=k, source_pdf=source_pdf)

        text_hits = self.search_text(
            query,
            k=k,
            source_pdf=source_pdf,
            mode=mode,
            fetch_k=fetch_k,
            rrf_k=rrf_k,
            rerank=rerank,
        )

        if not include_visual or k_visual <= 0:
            return text_hits

        try:
            visual_hits = self.search_visual(
                query,
                k=k_visual,
                source_pdf=source_pdf,
            )
        except FileNotFoundError:
            return text_hits

        if not visual_hits:
            return text_hits

        return text_hits + visual_hits