from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, Field


RetrievalMode = Literal["hybrid", "sparse", "dense", "visual"]


class QueryRequest(BaseModel):
    query: str = Field(..., min_length=1, max_length=4000)
    k: int = Field(default=8, ge=1, le=50)
    mode: RetrievalMode = "hybrid"
    source_pdf: str | None = None
    include_visual: bool = False
    k_visual: int = Field(default=3, ge=0, le=20)
    rerank: bool | None = Field(
        default=None,
        description="Cross-encoder rerank after hybrid RRF (default: MAMA_RERANK env).",
    )


class QueryHit(BaseModel):
    score: float
    chunk_id: str
    citation: str
    source_pdf: str
    page_start: int
    page_end: int
    section_path: list[str]
    text: str
    retriever: str
    metadata: dict[str, Any] = Field(default_factory=dict)


class QueryResponse(BaseModel):
    query: str
    mode: RetrievalMode
    hits: list[QueryHit]


class AskRequest(BaseModel):
    question: str = Field(..., min_length=1, max_length=4000)
    k: int = Field(default=6, ge=1, le=20)
    mode: RetrievalMode = "hybrid"
    source_pdf: str | None = None
    include_visual: bool = True
    k_visual: int = Field(default=3, ge=0, le=10)
    rerank: bool | None = None
    k_personal: int = Field(
        default=4,
        ge=0,
        le=12,
        description="Chunks from this session's uploaded report (not main RAG).",
    )
    temperature: float = Field(default=0.2, ge=0.0, le=1.0)
    max_tokens: int = Field(default=1200, ge=100, le=4096)


class SourceRef(BaseModel):
    ref: int
    chunk_id: str
    citation: str
    source_pdf: str
    page_start: int
    page_end: int
    section_path: list[str]
    score: float
    retriever: str
    modality: str = "text"
    image_path: str | None = None
    image_url: str | None = None


class SessionDocumentInfo(BaseModel):
    filename: str
    pages_indexed: int
    chunk_count: int


class SessionDocumentsResponse(BaseModel):
    session_id: str
    documents: list[SessionDocumentInfo]


class UploadReportResponse(BaseModel):
    session_id: str
    filename: str
    pages_indexed: int
    chunk_count: int
    documents_in_session: int


class AskResponse(BaseModel):
    question: str
    answer: str
    sources: list[SourceRef]
    visual_sources: list[SourceRef] = Field(default_factory=list)
    personal_sources: list[SourceRef] = Field(default_factory=list)
    retrieval_mode: RetrievalMode
    model: str
    refused: bool
    include_visual: bool = False
    safety_redirect: bool = False


class HealthResponse(BaseModel):
    status: Literal["ok", "degraded"]
    version: str
    llm_configured: bool
    indexes: dict[str, Any]