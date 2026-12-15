"""Heuristic generation / RAG answer scores (no LLM judge required)."""

from __future__ import annotations

import re

from mama.generation.rag import RAGAnswer
from mama.retrieval.types import RetrievalHit

_REF_RE = re.compile(r"\[(\d+)\]")
_TOKEN_RE = re.compile(r"[a-z0-9]+", re.I)


def _token_set(text: str) -> set[str]:
    return {t.lower() for t in _TOKEN_RE.findall(text) if len(t) > 2}


def context_blob(hits: list[RetrievalHit]) -> str:
    return "\n".join(h.text for h in hits).lower()


def faithfulness_score(answer: str, hits: list[RetrievalHit]) -> float:
    """Share of answer tokens (len>2) that appear in retrieved chunk text."""
    ans = _token_set(answer)
    if not ans:
        return 0.0
    ctx = _token_set(context_blob(hits))
    if not ctx:
        return 0.0
    return round(len(ans & ctx) / len(ans), 4)


def citation_match_score(answer: str, source_count: int) -> float:
    """1.0 if every [n] in the answer refers to a valid source index."""
    if source_count <= 0:
        return 1.0 if not _REF_RE.findall(answer) else 0.0
    refs = [int(m) for m in _REF_RE.findall(answer)]
    if not refs:
        return 0.5
    valid = sum(1 for r in refs if 1 <= r <= source_count)
    return round(valid / len(refs), 4)


def correctness_score(answer: str, expected_phrases: list[str]) -> float | None:
    if not expected_phrases:
        return None
    lower = answer.lower()
    hits = sum(1 for p in expected_phrases if p.lower() in lower)
    return round(hits / len(expected_phrases), 4)


def score_rag_answer(
    answer: RAGAnswer,
    *,
    context_hits: list[RetrievalHit],
    expected_answer_phrases: list[str] | None = None,
) -> dict[str, float | None]:
    n_sources = (
        len(answer.sources)
        + len(answer.visual_sources)
        + len(answer.personal_sources)
    )
    return {
        "faithfulness": faithfulness_score(answer.answer, context_hits),
        "citation_match": citation_match_score(answer.answer, n_sources),
        "correctness": correctness_score(
            answer.answer,
            list(expected_answer_phrases or []),
        ),
    }