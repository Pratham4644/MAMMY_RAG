from __future__ import annotations

import logging
import os
from contextlib import asynccontextmanager

from fastapi import Depends, FastAPI, File, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles

from mama import __version__
from mama.api.schemas import (
    AskRequest,
    AskResponse,
    HealthResponse,
    QueryHit,
    QueryRequest,
    QueryResponse,
    SessionDocumentInfo,
    SessionDocumentsResponse,
    SourceRef,
    UploadReportResponse,
)
from mama.api.security import require_service_api_key
from mama.api.session_http import optional_session_id, require_session_id
from mama.api.startup import warmup_services
from mama.api.state import get_rag_service, get_retriever, get_settings
from mama.chunks.io import sha256_file
from mama.retrieval.dense_faiss import (
    chunks_stale as dense_stale,
    read_manifest as read_dense_manifest,
)
from mama.retrieval.sparse_bm25 import (
    chunks_stale as sparse_stale,
    read_manifest as read_sparse_manifest,
)
from mama.retrieval.visual_dense import (
    read_visual_manifest,
    visual_index_stale,
)
from mama.session.store import get_session_store

logger = logging.getLogger("mama.api")


def _visual_media_url(settings, image_path: str | None) -> str | None:
    if not image_path:
        return None
    rel = image_path.replace("\\", "/").lstrip("/")
    if rel.startswith("data/visual_assets/"):
        suffix = rel[len("data/visual_assets/") :]
    else:
        suffix = rel
    base = settings.public_base_url
    if base:
        return f"{base.rstrip('/')}/media/visual/{suffix}"
    return f"/media/visual/{suffix}"


def _enrich_source(settings, row: dict) -> SourceRef:
    data = dict(row)
    path = data.get("image_path")
    if path:
        data["image_url"] = _visual_media_url(settings, path)
    return SourceRef(**data)


@asynccontextmanager
async def lifespan(application: FastAPI):
    if os.environ.get("MAMA_SKIP_WARMUP") != "1":
        try:
            warmup_services()
        except Exception:
            logger.exception("Startup warmup failed (API will still start)")
    yield


app = FastAPI(
    title="MAMA Hybrid RAG API",
    version=__version__,
    description="Maternal-health RAG: hybrid retrieval + grounded answers.",
    lifespan=lifespan,
)


def _configure_cors(application: FastAPI) -> None:
    raw = os.environ.get("MAMA_CORS_ORIGINS", "")
    origins = [o.strip() for o in raw.split(",") if o.strip()]
    if not origins:
        return
    application.add_middleware(
        CORSMiddleware,
        allow_origins=origins,
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )


_configure_cors(app)

_settings = get_settings()
_visual_dir = _settings.root / "data" / "visual_assets"
if _visual_dir.is_dir():
    app.mount(
        "/media/visual",
        StaticFiles(directory=str(_visual_dir)),
        name="visual-assets",
    )


@app.get("/health", response_model=HealthResponse)
def health() -> HealthResponse:
    settings = get_settings()
    degraded = sparse_stale(settings) or dense_stale(settings)

    chunks_info: dict = {}
    try:
        chunks_info = {
            "path": str(settings.chunks_jsonl),
            "sha256": sha256_file(settings.chunks_jsonl),
        }
    except FileNotFoundError:
        degraded = True
        chunks_info = {"error": "chunks.jsonl missing"}

    indexes = {
        "sparse": read_sparse_manifest(settings),
        "sparse_stale": sparse_stale(settings),
        "dense": read_dense_manifest(settings),
        "dense_stale": dense_stale(settings),
        "embedding_model": settings.embedding_model,
        "chunks": chunks_info,
        "visual": read_visual_manifest(settings),
        "visual_stale": visual_index_stale(settings),
        "rerank_enabled": settings.rerank_enabled,
        "rerank_model": settings.rerank_model,
        "rerank_pool": settings.rerank_pool,
    }

    return HealthResponse(
        status="degraded" if degraded else "ok",
        version=__version__,
        llm_configured=bool(settings.openrouter_api_key),
        indexes=indexes,
    )


@app.get("/ready")
def ready() -> dict:
    settings = get_settings()
    if sparse_stale(settings) or dense_stale(settings):
        raise HTTPException(status_code=503, detail="Text indexes missing or stale")
    return {"ready": True}


@app.post(
    "/v1/query",
    response_model=QueryResponse,
    dependencies=[Depends(require_service_api_key)],
)
def query_chunks(body: QueryRequest) -> QueryResponse:
    settings = get_settings()
    try:
        retriever = get_retriever()
        hits = retriever.search(
            body.query,
            k=body.k,
            source_pdf=body.source_pdf,
            mode=body.mode,
            include_visual=body.include_visual,
            k_visual=body.k_visual,
            rerank=body.rerank,
        )
    except FileNotFoundError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc

    return QueryResponse(
        query=body.query,
        mode=body.mode,
        hits=[
            QueryHit(
                score=h.score,
                chunk_id=h.chunk_id,
                citation=h.citation(),
                source_pdf=h.source_pdf,
                page_start=h.page_start,
                page_end=h.page_end,
                section_path=h.section_path,
                text=h.text,
                retriever=h.retriever,
                metadata={
                    **h.metadata,
                    **(
                        {"image_url": _visual_media_url(settings, h.metadata.get("image_path"))}
                        if h.metadata.get("image_path")
                        else {}
                    ),
                },
            )
            for h in hits
        ],
    )


@app.post(
    "/v1/ask",
    response_model=AskResponse,
    dependencies=[Depends(require_service_api_key)],
)
def ask_question(
    body: AskRequest,
    session_id: str | None = Depends(optional_session_id),
) -> AskResponse:
    settings = get_settings()
    if not settings.openrouter_api_key:
        raise HTTPException(
            status_code=503,
            detail="OPENROUTER_API_KEY is not configured. Set it in .env or environment.",
        )

    try:
        result = get_rag_service().ask(
            body.question,
            k=body.k,
            retrieval_mode=body.mode,
            source_pdf=body.source_pdf,
            include_visual=body.include_visual,
            k_visual=body.k_visual,
            rerank=body.rerank,
            temperature=body.temperature,
            max_tokens=body.max_tokens,
            session_id=session_id,
            k_personal=body.k_personal if session_id else 0,
        )
    except FileNotFoundError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    except Exception as exc:
        try:
            from openai import AuthenticationError
        except ImportError:
            AuthenticationError = ()  # type: ignore[misc, assignment]
        if isinstance(exc, AuthenticationError):
            raise HTTPException(
                status_code=503,
                detail="OPENROUTER_API_KEY is invalid. Update .env and restart the server.",
            ) from exc
        if isinstance(exc, RuntimeError):
            logger.exception("ask failed")
            raise HTTPException(status_code=502, detail=str(exc)) from exc
        logger.exception("ask failed")
        raise HTTPException(status_code=502, detail="LLM request failed") from exc

    return AskResponse(
        question=result.question,
        answer=result.answer,
        sources=[_enrich_source(settings, s) for s in result.sources],
        visual_sources=[_enrich_source(settings, s) for s in result.visual_sources],
        personal_sources=[_enrich_source(settings, s) for s in result.personal_sources],
        retrieval_mode=body.mode,
        model=result.model,
        refused=result.refused,
        include_visual=result.include_visual,
        safety_redirect=result.safety_redirect,
    )


@app.post(
    "/v1/session/documents",
    response_model=UploadReportResponse,
    dependencies=[Depends(require_service_api_key)],
)
async def upload_session_report(
    session_id: str = Depends(require_session_id),
    file: UploadFile = File(...),
) -> UploadReportResponse:
    """Upload a medical report PDF for this chat only (never merged into main RAG)."""
    raw = await file.read()
    filename = file.filename or "report.pdf"
    store = get_session_store()
    try:
        meta = store.add_pdf(session_id, filename, raw)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    docs = store.list_documents(session_id)
    return UploadReportResponse(
        session_id=session_id,
        filename=meta.filename,
        pages_indexed=meta.pages_indexed,
        chunk_count=meta.chunk_count,
        documents_in_session=len(docs),
    )


@app.get(
    "/v1/session/documents",
    response_model=SessionDocumentsResponse,
    dependencies=[Depends(require_service_api_key)],
)
def list_session_reports(
    session_id: str = Depends(require_session_id),
) -> SessionDocumentsResponse:
    docs = get_session_store().list_documents(session_id)
    return SessionDocumentsResponse(
        session_id=session_id,
        documents=[
            SessionDocumentInfo(
                filename=d.filename,
                pages_indexed=d.pages_indexed,
                chunk_count=d.chunk_count,
            )
            for d in docs
        ],
    )


@app.delete(
    "/v1/session",
    dependencies=[Depends(require_service_api_key)],
)
def clear_session(session_id: str = Depends(require_session_id)) -> dict:
    """Delete all uploaded report data for this chat session."""
    cleared = get_session_store().clear(session_id)
    return {"cleared": cleared, "session_id": session_id}


_web_dir = _settings.root / "web"
if _web_dir.is_dir():
    app.mount("/", StaticFiles(directory=str(_web_dir), html=True), name="chat-ui")