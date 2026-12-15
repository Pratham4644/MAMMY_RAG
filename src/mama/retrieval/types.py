from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


@dataclass(frozen=True)
class RetrievalHit:
    chunk_id: str
    score: float
    retriever: str
    text: str
    source_pdf: str
    page_start: int
    page_end: int
    section_path: list[str] = field(default_factory=list)
    metadata: dict[str, Any] = field(default_factory=dict)

    def citation(self) -> str:
        pages = f"p.{self.page_start}"
        if self.page_end != self.page_start:
            pages += f"–{self.page_end}"
        return f"{self.source_pdf} ({pages})"