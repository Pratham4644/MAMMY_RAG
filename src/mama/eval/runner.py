from __future__ import annotations

import json
import logging
import re
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from mama.eval.metrics import retrieval_metrics_for_hits
from mama.generation.rag import RAGService
from mama.retrieval.hybrid import HybridRetriever
from mama.retrieval.types import RetrievalHit
from mama.settings import Settings

logger = logging.getLogger("mama.eval")

DEFAULT_QUESTIONS = Settings.load().root / "data" / "eval" / "questions.jsonl"


def _utc_stamp() -> str:
    return datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")


def _normalize(text: str) -> str:
    return re.sub(r"\s+", " ", text.lower()).strip()


def load_questions(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open(encoding="utf-8") as handle:
        for line_no, line in enumerate(handle, start=1):
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"{path}:{line_no} invalid JSON") from exc
            if "id" not in row or "question" not in row:
                raise ValueError(f"{path}:{line_no} requires id and question")
            rows.append(row)
    return rows


def _keyword_hits(hits: list[RetrievalHit], keywords: list[str]) -> list[str]:
    if not keywords:
        return []
    blob = _normalize("\n".join(h.text for h in hits))
    found: list[str] = []
    for kw in keywords:
        if _normalize(kw) in blob:
            found.append(kw)
    return found


def _pdf_hits(hits: list[RetrievalHit], expected_pdfs: list[str]) -> list[str]:
    if not expected_pdfs:
        return []
    names = {h.source_pdf.lower() for h in hits}
    return [p for p in expected_pdfs if p.lower() in names]


@dataclass
class QuestionResult:
    id: str
    question: str
    passed: bool
    retrieval_hit_count: int
    keyword_hits: list[str] = field(default_factory=list)
    keyword_miss: list[str] = field(default_factory=list)
    pdf_hits: list[str] = field(default_factory=list)
    top_citations: list[str] = field(default_factory=list)
    retrieval_metrics: dict[str, float] | None = None
    answer_excerpt: str | None = None
    refused: bool | None = None
    error: str | None = None

    def to_dict(self) -> dict[str, Any]:
        out: dict[str, Any] = {
            "id": self.id,
            "question": self.question,
            "passed": self.passed,
            "retrieval_hit_count": self.retrieval_hit_count,
            "keyword_hits": self.keyword_hits,
            "keyword_miss": self.keyword_miss,
            "pdf_hits": self.pdf_hits,
            "top_citations": self.top_citations,
            "answer_excerpt": self.answer_excerpt,
            "refused": self.refused,
            "error": self.error,
        }
        if self.retrieval_metrics is not None:
            out["retrieval_metrics"] = self.retrieval_metrics
        return out


@dataclass
class EvalReport:
    created_at: str
    config: dict[str, Any]
    summary: dict[str, Any]
    results: list[QuestionResult]

    def to_dict(self) -> dict[str, Any]:
        return {
            "created_at": self.created_at,
            "config": self.config,
            "summary": self.summary,
            "results": [r.to_dict() for r in self.results],
        }

    def write(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(
            json.dumps(self.to_dict(), indent=2, ensure_ascii=False),
            encoding="utf-8",
        )


def _evaluate_one(
    row: dict[str, Any],
    *,
    retriever: HybridRetriever,
    rag: RAGService | None,
    k: int,
    k_visual: int,
    mode: str,
    include_visual: bool,
) -> QuestionResult:
    qid = str(row["id"])
    question = str(row["question"])
    keywords = list(row.get("expected_keywords") or [])
    expected_pdfs = list(row.get("expected_pdfs") or [])
    gold = list(row.get("gold") or [])
    min_kw = int(row.get("min_keyword_hits", 1 if keywords else 0))

    try:
        hits = retriever.search(
            question,
            k=k,
            mode=mode,
            include_visual=include_visual,
            k_visual=k_visual,
        )
    except Exception as exc:
        return QuestionResult(
            id=qid,
            question=question,
            passed=False,
            retrieval_hit_count=0,
            error=str(exc),
        )

    kw_found = _keyword_hits(hits, keywords)
    kw_miss = [k for k in keywords if k not in kw_found]
    pdf_found = _pdf_hits(hits, expected_pdfs)

    retrieval_ok = len(hits) > 0
    kw_ok = len(kw_found) >= min_kw if keywords else True
    pdf_ok = bool(pdf_found) if expected_pdfs else True
    passed = retrieval_ok and kw_ok and pdf_ok

    metrics = retrieval_metrics_for_hits(hits, gold, k=k) if gold else None

    result = QuestionResult(
        id=qid,
        question=question,
        passed=passed,
        retrieval_hit_count=len(hits),
        keyword_hits=kw_found,
        keyword_miss=kw_miss,
        pdf_hits=pdf_found,
        top_citations=[h.citation() for h in hits[:5]],
        retrieval_metrics=metrics,
    )

    if rag is not None:
        try:
            answer = rag.ask(
                question,
                k=k,
                k_visual=k_visual,
                retrieval_mode=mode,
                include_visual=include_visual,
            )
            result.answer_excerpt = answer.answer[:400]
            result.refused = answer.refused
            if answer.refused:
                result.passed = False
        except Exception as exc:
            result.error = str(exc)
            result.passed = False

    return result


def run_eval(
    settings: Settings,
    *,
    questions_path: Path,
    k: int = 8,
    k_visual: int = 3,
    mode: str = "hybrid",
    include_visual: bool = True,
    with_ask: bool = False,
    output_dir: Path | None = None,
) -> EvalReport:
    questions = load_questions(questions_path)
    retriever = HybridRetriever(settings)
    rag = RAGService(settings) if with_ask else None

    results: list[QuestionResult] = []
    for row in questions:
        logger.info("Eval: %s", row["id"])
        results.append(
            _evaluate_one(
                row,
                retriever=retriever,
                rag=rag,
                k=k,
                k_visual=k_visual,
                mode=mode,
                include_visual=include_visual,
            )
        )

    passed = sum(1 for r in results if r.passed)
    total = len(results)
    summary: dict[str, Any] = {
        "total": total,
        "passed": passed,
        "failed": total - passed,
        "pass_rate": round(passed / total, 4) if total else 0.0,
        "with_ask": with_ask,
    }
    with_gold = [r for r in results if r.retrieval_metrics]
    if with_gold:
        n = len(with_gold)
        summary["gold_labeled"] = n
        for key in ("hit@1", "recall@3", "recall@5", "recall@k", "mrr", "ndcg"):
            summary[f"mean_{key.replace('@', '_at_')}"] = round(
                sum(r.retrieval_metrics[key] for r in with_gold) / n, 4
            )

    config = {
        "questions_path": str(questions_path),
        "k": k,
        "k_visual": k_visual,
        "mode": mode,
        "include_visual": include_visual,
        "with_ask": with_ask,
    }

    report = EvalReport(
        created_at=datetime.now(timezone.utc).replace(microsecond=0).isoformat(),
        config=config,
        summary=summary,
        results=results,
    )

    out_dir = output_dir or (settings.root / "data" / "eval" / "reports")
    out_path = out_dir / f"report_{_utc_stamp()}.json"
    report.write(out_path)
    logger.info("Wrote %s", out_path)
    report.summary["report_path"] = str(out_path)
    return report