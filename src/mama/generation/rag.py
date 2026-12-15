from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from mama.generation.openrouter import OpenRouterClient
from mama.generation.prompts import SYSTEM_PROMPT, build_user_message
from mama.retrieval.hybrid import HybridRetriever
from mama.retrieval.types import RetrievalHit
from mama.safety.guardrails import HARMFUL_REFUSAL_MESSAGE, check_question_safety
from mama.session.store import get_session_store
from mama.settings import Settings

INSUFFICIENT_CONTEXT_REPLY = (
    "I could not find enough relevant information in the indexed pregnancy guides "
    "to answer that question reliably. Try rephrasing, or ask your healthcare provider."
)


@dataclass
class RAGAnswer:
    question: str
    answer: str
    sources: list[dict[str, Any]] = field(default_factory=list)
    visual_sources: list[dict[str, Any]] = field(default_factory=list)
    personal_sources: list[dict[str, Any]] = field(default_factory=list)
    retrieval_mode: str = "hybrid"
    model: str = ""
    refused: bool = False
    include_visual: bool = False
    safety_redirect: bool = False

    def to_dict(self) -> dict[str, Any]:
        return {
            "question": self.question,
            "answer": self.answer,
            "sources": self.sources,
            "visual_sources": self.visual_sources,
            "personal_sources": self.personal_sources,
            "retrieval_mode": self.retrieval_mode,
            "model": self.model,
            "refused": self.refused,
            "include_visual": self.include_visual,
            "safety_redirect": self.safety_redirect,
        }


class RAGService:
    def __init__(self, settings: Settings | None = None):
        self.settings = settings or Settings.load()
        self.retriever = HybridRetriever(self.settings)
        self._llm: OpenRouterClient | None = None

    def _llm_client(self) -> OpenRouterClient:
        if self._llm is None:
            self._llm = OpenRouterClient(self.settings)
        return self._llm

    @staticmethod
    def _split_hits(
        hits: list[RetrievalHit],
    ) -> tuple[list[RetrievalHit], list[RetrievalHit]]:
        text: list[RetrievalHit] = []
        visual: list[RetrievalHit] = []
        for hit in hits:
            if hit.metadata.get("modality") == "visual":
                visual.append(hit)
            else:
                text.append(hit)
        return text, visual

    @staticmethod
    def _sources_from_hits(
        hits: list[RetrievalHit],
        *,
        ref_offset: int = 0,
    ) -> list[dict[str, Any]]:
        out: list[dict[str, Any]] = []
        for i, hit in enumerate(hits, start=1):
            modality = hit.metadata.get("modality", "text")
            row = {
                "ref": ref_offset + i,
                "chunk_id": hit.chunk_id,
                "citation": hit.citation(),
                "source_pdf": hit.source_pdf,
                "page_start": hit.page_start,
                "page_end": hit.page_end,
                "section_path": hit.section_path,
                "score": hit.score,
                "retriever": hit.retriever,
                "modality": modality,
            }
            if modality == "visual" and hit.metadata.get("image_path"):
                row["image_path"] = hit.metadata["image_path"]
            out.append(row)
        return out

    def ask(
        self,
        question: str,
        *,
        k: int = 6,
        retrieval_mode: str = "hybrid",
        source_pdf: str | None = None,
        include_visual: bool = True,
        k_visual: int = 3,
        rerank: bool | None = None,
        temperature: float = 0.2,
        max_tokens: int = 1200,
        session_id: str | None = None,
        k_personal: int = 4,
    ) -> RAGAnswer:
        question = question.strip()
        safety = check_question_safety(question)
        if safety.blocked:
            return RAGAnswer(
                question=question,
                answer=HARMFUL_REFUSAL_MESSAGE,
                sources=[],
                visual_sources=[],
                personal_sources=[],
                retrieval_mode=retrieval_mode,
                model="",
                refused=True,
                include_visual=include_visual,
                safety_redirect=True,
            )

        personal_hits: list[RetrievalHit] = []
        if session_id:
            personal_hits = get_session_store().search(
                session_id,
                question,
                k=k_personal,
            )

        hits = self.retriever.search(
            question,
            k=k,
            source_pdf=source_pdf,
            mode=retrieval_mode,
            include_visual=include_visual,
            k_visual=k_visual,
            rerank=rerank,
        )

        text_hits, visual_hits = self._split_hits(hits)
        personal_sources = self._sources_from_hits(personal_hits)
        guide_offset = len(personal_hits)
        sources = self._sources_from_hits(text_hits, ref_offset=guide_offset)
        visual_sources = self._sources_from_hits(
            visual_hits,
            ref_offset=guide_offset + len(text_hits),
        )
        guide_for_prompt = text_hits + visual_hits

        if not guide_for_prompt and not personal_hits:
            return RAGAnswer(
                question=question,
                answer=INSUFFICIENT_CONTEXT_REPLY,
                sources=[],
                visual_sources=[],
                personal_sources=[],
                retrieval_mode=retrieval_mode,
                model=self.settings.llm_model,
                refused=True,
                include_visual=include_visual,
            )

        user_message = build_user_message(
            question,
            guide_for_prompt,
            personal_hits=personal_hits or None,
        )
        llm = self._llm_client()
        answer_text = llm.chat(
            system=SYSTEM_PROMPT,
            user=user_message,
            temperature=temperature,
            max_tokens=max_tokens,
        )

        return RAGAnswer(
            question=question,
            answer=answer_text,
            sources=sources,
            visual_sources=visual_sources,
            personal_sources=personal_sources,
            retrieval_mode=retrieval_mode,
            model=self.settings.llm_model,
            refused=False,
            include_visual=include_visual,
        )