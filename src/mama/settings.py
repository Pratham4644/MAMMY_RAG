from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path


def _load_dotenv(root: Path) -> None:
    env_file = root / ".env"
    if not env_file.is_file():
        return
    try:
        from dotenv import load_dotenv

        load_dotenv(env_file, override=False)
    except ImportError:
        pass


def _project_root() -> Path:
    env = os.environ.get("MAMA_ROOT")
    if env:
        return Path(env).resolve()
    return Path(__file__).resolve().parents[2]


DEFAULT_EMBEDDING_MODEL = "BAAI/bge-small-en-v1.5"
DEFAULT_RERANK_MODEL = "BAAI/bge-reranker-base"
DEFAULT_OPENROUTER_BASE_URL = "https://openrouter.ai/api/v1"
DEFAULT_LLM_MODEL = "qwen/qwen4-35b-a3b"
DEFAULT_RERANK_POOL = 24


@dataclass(frozen=True)
class Settings:
    """Central paths; override with MAMA_ROOT / MAMA_CHUNKS_JSONL env vars."""

    root: Path
    chunks_jsonl: Path
    sparse_index_dir: Path
    dense_index_dir: Path
    visual_manifest: Path
    visual_chunks_jsonl: Path
    visual_dense_index_dir: Path
    embedding_model: str
    openrouter_api_key: str | None
    openrouter_base_url: str
    llm_model: str
    api_key: str | None
    warmup_on_start: bool
    public_base_url: str | None
    rerank_enabled: bool
    rerank_model: str
    rerank_pool: int

    @classmethod
    def load(cls) -> Settings:
        root = _project_root()
        _load_dotenv(root)
        chunks = os.environ.get("MAMA_CHUNKS_JSONL")
        chunks_jsonl = (
            Path(chunks).resolve() if chunks else root / "data" / "chunks" / "chunks.jsonl"
        )
        indexes = root / "data" / "indexes"
        data = root / "data"
        embedding_model = os.environ.get(
            "MAMA_EMBEDDING_MODEL",
            DEFAULT_EMBEDDING_MODEL,
        )
        raw_key = os.environ.get("OPENROUTER_API_KEY")
        openrouter_key = (
            raw_key if raw_key and "your-key" not in raw_key else None
        )
        return cls(
            root=root,
            chunks_jsonl=chunks_jsonl,
            sparse_index_dir=indexes / "sparse" / "bm25",
            dense_index_dir=indexes / "dense",
            visual_manifest=data / "visual_assets" / "visual_manifest.jsonl",
            visual_chunks_jsonl=data / "chunks" / "visual_chunks.jsonl",
            visual_dense_index_dir=indexes / "visual" / "dense",
            embedding_model=embedding_model,
            openrouter_api_key=openrouter_key,
            openrouter_base_url=os.environ.get(
                "MAMA_OPENROUTER_BASE_URL",
                DEFAULT_OPENROUTER_BASE_URL,
            ),
            llm_model=os.environ.get("MAMA_LLM_MODEL", DEFAULT_LLM_MODEL),
            api_key=os.environ.get("MAMA_API_KEY"),
            warmup_on_start=os.environ.get("MAMA_WARMUP_ON_START", "1") != "0",
            public_base_url=os.environ.get("MAMA_PUBLIC_BASE_URL"),
            rerank_enabled=os.environ.get("MAMA_RERANK", "1") != "0",
            rerank_model=os.environ.get("MAMA_RERANK_MODEL", DEFAULT_RERANK_MODEL),
            rerank_pool=max(
                8,
                int(os.environ.get("MAMA_RERANK_POOL", str(DEFAULT_RERANK_POOL))),
            ),
        )