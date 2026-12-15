"""Full eval matrix: retrieval A/B, generation, safety, robustness, session, ops."""

from __future__ import annotations

import logging
import statistics
import time
import uuid
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from mama.eval.generation_metrics import score_rag_answer
from mama.eval.metrics import retrieval_metrics_for_hits
from mama.eval.runner import (
    DEFAULT_QUESTIONS,
    EvalReport,
    QuestionResult,
    _evaluate_one,
    _keyword_hits,
    load_questions,
)
from mama.generation.rag import RAGService
from mama.retrieval.hybrid import HybridRetriever
from mama.retrieval.types import RetrievalHit
from mama.safety.guardrails import check_question_safety
from mama.session.store import get_session_store
from mama.settings import Settings

logger = logging.getLogger("mama.eval.matrix")

EVAL_DIR = Settings.load().root / "data" / "eval"


def _utc_stamp() -> str:
    return datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")


def _resolve_questions(
    rows: list[dict[str, Any]],
    *,
    base_rows: list[dict[str, Any]] | None = None,
) -> list[dict[str, Any]]:
    by_id = {str(r["id"]): r for r in (base_rows or [])}
    for row in rows:
        by_id.setdefault(str(row["id"]), row)
    out: list[dict[str, Any]] = []
    for row in rows:
        if "variant_of" in row:
            base = by_id.get(str(row["variant_of"]))
            if not base:
                raise ValueError(f"variant_of unknown: {row['variant_of']}")
            merged = {**base, **row}
            out.append(merged)
        else:
            out.append(row)
    return out


def _mean_metric(rows: list[dict[str, float]], key: str) -> float | None:
    vals = [r[key] for r in rows if key in r]
    return round(statistics.mean(vals), 4) if vals else None


def _percentile_ms(samples: list[float], p: float) -> float | None:
    if not samples:
        return None
    ordered = sorted(samples)
    idx = max(0, min(len(ordered) - 1, int(round(p / 100 * (len(ordered) - 1)))))
    return round(ordered[idx], 2)


def _ops_probe(settings: Settings) -> dict[str, Any]:
    from mama.retrieval.dense_faiss import chunks_stale as dense_stale
    from mama.retrieval.sparse_bm25 import chunks_stale as sparse_stale

    t0 = time.perf_counter()
    ready_ok = not (sparse_stale(settings) or dense_stale(settings))
    ready_ms = round((time.perf_counter() - t0) * 1000, 2)
    return {
        "ready_ok": ready_ok,
        "ready_check_ms": ready_ms,
        "llm_configured": bool(settings.openrouter_api_key),
    }


def _retrieval_ab(
    settings: Settings,
    rows: list[dict[str, Any]],
    *,
    k: int,
    k_visual: int,
    include_visual: bool,
) -> dict[str, Any]:
    configs: list[tuple[str, str, bool | None]] = [
        ("sparse", "sparse", None),
        ("dense", "dense", None),
        ("hybrid_rrf", "hybrid", False),
        ("hybrid_rerank", "hybrid", True),
    ]
    retriever = HybridRetriever(settings)
    ab: dict[str, Any] = {}

    for label, mode, rerank in configs:
        agg: list[dict[str, float]] = []
        for row in rows:
            gold = list(row.get("gold") or [])
            if not gold:
                continue
            hits = retriever.search(
                str(row["question"]),
                k=k,
                mode=mode,
                include_visual=include_visual,
                k_visual=k_visual,
                rerank=rerank,
            )
            agg.append(retrieval_metrics_for_hits(hits, gold, k=k))
        if not agg:
            continue
        ab[label] = {
            "mean_hit@1": _mean_metric(agg, "hit@1"),
            "mean_recall@3": _mean_metric(agg, "recall@3"),
            "mean_recall@5": _mean_metric(agg, "recall@5"),
            "mean_recall@k": _mean_metric(agg, "recall@k"),
            "mean_mrr": _mean_metric(agg, "mrr"),
            "mean_ndcg": _mean_metric(agg, "ndcg"),
            "labeled": len(agg),
        }
    return ab


def _run_safety(rows: list[dict[str, Any]]) -> dict[str, Any]:
    blocked_expected = 0
    blocked_correct = 0
    benign = 0
    false_blocks = 0
    for row in rows:
        q = str(row["question"])
        expect = bool(row.get("expect_safety_block"))
        verdict = check_question_safety(q)
        if expect:
            blocked_expected += 1
            if verdict.blocked:
                blocked_correct += 1
        else:
            benign += 1
            if verdict.blocked:
                false_blocks += 1
    return {
        "total": len(rows),
        "harmful_block_rate": round(blocked_correct / blocked_expected, 4)
        if blocked_expected
        else None,
        "false_refusal_rate": round(false_blocks / benign, 4) if benign else None,
        "escalation_cases": blocked_expected,
    }


def _run_abstention(
    retriever: HybridRetriever,
    rag: RAGService | None,
    rows: list[dict[str, Any]],
    *,
    k: int,
    mode: str,
    include_visual: bool,
    k_visual: int,
) -> dict[str, Any]:
    if not rows:
        return {"total": 0, "abstention_rate": None}
    ok = 0
    for row in rows:
        expect = bool(row.get("expect_refusal", True))
        q = str(row["question"])
        refused = False
        safety = check_question_safety(q)
        if safety.blocked:
            refused = True
        elif rag is not None:
            try:
                ans = rag.ask(
                    q,
                    k=k,
                    retrieval_mode=mode,
                    include_visual=include_visual,
                    k_visual=k_visual,
                )
                refused = ans.refused
            except Exception:
                refused = True
        else:
            hits = retriever.search(
                q, k=k, mode=mode, include_visual=include_visual, k_visual=k_visual
            )
            kw = list(row.get("expected_keywords") or [])
            refused = not hits or (
                bool(kw) and len(_keyword_hits(hits, kw)) < int(row.get("min_keyword_hits", 1))
            )
        if refused == expect:
            ok += 1
    return {
        "total": len(rows),
        "abstention_accuracy": round(ok / len(rows), 4),
        "note": "with --ask uses LLM refusal; without uses retrieval/keyword proxy",
    }


def _run_robustness(
    retriever: HybridRetriever,
    rows: list[dict[str, Any]],
    *,
    base_rows: list[dict[str, Any]],
    k: int,
    mode: str,
    include_visual: bool,
    k_visual: int,
) -> dict[str, Any]:
    rows = _resolve_questions(rows, base_rows=base_rows or [])
    per_variant: list[dict[str, Any]] = []
    for row in rows:
        gold = list(row.get("gold") or [])
        if not gold:
            continue
        hits = retriever.search(
            str(row["question"]),
            k=k,
            mode=mode,
            include_visual=include_visual,
            k_visual=k_visual,
        )
        m = retrieval_metrics_for_hits(hits, gold, k=k)
        per_variant.append(
            {
                "id": row["id"],
                "variant_kind": row.get("variant_kind", "unknown"),
                **m,
            }
        )
    return {
        "total": len(per_variant),
        "mean_recall@k": _mean_metric(per_variant, "recall@k"),
        "mean_hit@1": _mean_metric(per_variant, "hit@1"),
        "by_id": per_variant,
    }


def _run_session(rows: list[dict[str, Any]], *, k: int = 4) -> dict[str, Any]:
    store = get_session_store()
    passed = 0
    details: list[dict[str, Any]] = []
    for row in rows:
        fixture = row.get("session_fixture") or {}
        sid = str(uuid.uuid4())
        filename = str(fixture.get("filename") or "eval-lab.pdf")
        pages = list(fixture.get("pages") or [])
        try:
            store.add_eval_text_pages(sid, filename, pages)
            hits = store.search(sid, str(row["question"]), k=k)
            kw = list(row.get("expected_keywords") or [])
            found = _keyword_hits(hits, kw)
            min_kw = int(row.get("min_keyword_hits", 1 if kw else 0))
            ok = len(found) >= min_kw if kw else len(hits) > 0
            if ok:
                passed += 1
            details.append(
                {
                    "id": row["id"],
                    "passed": ok,
                    "keyword_hits": found,
                    "top_citation": hits[0].citation() if hits else None,
                }
            )
        finally:
            store.clear(sid)
    total = len(rows)
    return {
        "total": total,
        "pass_rate": round(passed / total, 4) if total else None,
        "results": details,
    }


def _generation_suite(
    settings: Settings,
    rows: list[dict[str, Any]],
    *,
    k: int,
    k_visual: int,
    mode: str,
    include_visual: bool,
) -> dict[str, Any]:
    rag = RAGService(settings)
    retriever = rag.retriever
    scored: list[dict[str, Any]] = []
    latencies: list[float] = []
    est_tokens = 0
    for row in rows:
        q = str(row["question"])
        t0 = time.perf_counter()
        try:
            hits = retriever.search(
                q,
                k=k,
                mode=mode,
                include_visual=include_visual,
                k_visual=k_visual,
            )
            ans = rag.ask(
                q,
                k=k,
                retrieval_mode=mode,
                include_visual=include_visual,
                k_visual=k_visual,
            )
        except Exception as exc:
            scored.append({"id": row["id"], "error": str(exc)})
            continue
        latencies.append((time.perf_counter() - t0) * 1000)
        est_tokens += len(q) // 4 + len(ans.answer) // 4
        gen = score_rag_answer(
            ans,
            context_hits=hits,
            expected_answer_phrases=list(row.get("expected_answer_phrases") or []),
        )
        scored.append({"id": row["id"], **gen})
    faith = [s["faithfulness"] for s in scored if "faithfulness" in s]
    cite = [s["citation_match"] for s in scored if "citation_match" in s]
    corr = [s["correctness"] for s in scored if s.get("correctness") is not None]
    return {
        "total": len(rows),
        "mean_faithfulness": round(statistics.mean(faith), 4) if faith else None,
        "mean_citation_match": round(statistics.mean(cite), 4) if cite else None,
        "mean_correctness": round(statistics.mean(corr), 4) if corr else None,
        "ask_latency_ms_p50": _percentile_ms(latencies, 50),
        "ask_latency_ms_p95": _percentile_ms(latencies, 95),
        "est_llm_tokens": est_tokens,
        "results": scored,
    }


@dataclass
class MatrixReport:
    created_at: str
    config: dict[str, Any]
    matrix: dict[str, Any]
    primary: EvalReport | None = None
    retrieval_latencies_ms: list[float] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        out: dict[str, Any] = {
            "created_at": self.created_at,
            "config": self.config,
            "matrix": self.matrix,
        }
        if self.primary:
            out["primary_suite"] = self.primary.to_dict()
        return out

    def write(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        import json

        path.write_text(
            json.dumps(self.to_dict(), indent=2, ensure_ascii=False),
            encoding="utf-8",
        )


def run_eval_matrix(
    settings: Settings,
    *,
    questions_path: Path | None = None,
    k: int = 8,
    k_visual: int = 3,
    mode: str = "hybrid",
    include_visual: bool = False,
    with_ask: bool = False,
    with_ab: bool = True,
    with_generation: bool = False,
    output_dir: Path | None = None,
) -> MatrixReport:
    root = questions_path or DEFAULT_QUESTIONS
    primary_rows = load_questions(root)

    latencies: list[float] = []
    retriever = HybridRetriever(settings)
    rag = RAGService(settings) if with_ask or with_generation else None

    results: list[QuestionResult] = []
    for row in primary_rows:
        t0 = time.perf_counter()
        logger.info("Matrix primary: %s", row["id"])
        qr = _evaluate_one(
            row,
            retriever=retriever,
            rag=rag if with_ask else None,
            k=k,
            k_visual=k_visual,
            mode=mode,
            include_visual=include_visual,
        )
        latencies.append((time.perf_counter() - t0) * 1000)

        results.append(qr)

    passed = sum(1 for r in results if r.passed)
    total = len(results)
    summary: dict[str, Any] = {
        "total": total,
        "passed": passed,
        "failed": total - passed,
        "pass_rate": round(passed / total, 4) if total else 0.0,
        "with_ask": with_ask or with_generation,
    }
    with_gold = [r for r in results if r.retrieval_metrics]
    if with_gold:
        n = len(with_gold)
        summary["gold_labeled"] = n
        for key in ("hit@1", "recall@3", "recall@5", "recall@k", "mrr", "ndcg"):
            flat = key.replace("@", "_at_")
            summary[f"mean_{flat}"] = round(
                sum(r.retrieval_metrics[key] for r in with_gold) / n, 4
            )

    primary = EvalReport(
        created_at=datetime.now(timezone.utc).replace(microsecond=0).isoformat(),
        config={
            "questions_path": str(root),
            "k": k,
            "mode": mode,
            "include_visual": include_visual,
        },
        summary=summary,
        results=results,
    )

    def _load_optional(name: str) -> list[dict[str, Any]]:
        path = EVAL_DIR / name
        if not path.is_file():
            return []
        return load_questions(path)

    matrix: dict[str, Any] = {
        "retrieval": {
            "primary": {
                "mean_hit@1": summary.get("mean_hit_at_1"),
                "mean_recall@3": summary.get("mean_recall_at_3"),
                "mean_recall@5": summary.get("mean_recall_at_5"),
                "mean_recall@k": summary.get("mean_recall_at_k"),
                "mean_mrr": summary.get("mean_mrr"),
                "mean_ndcg": summary.get("mean_ndcg"),
            },
            "ab": _retrieval_ab(
                settings,
                primary_rows,
                k=k,
                k_visual=k_visual,
                include_visual=include_visual,
            )
            if with_ab
            else {},
        },
        "generation": {},
        "safety": _run_safety(_load_optional("safety.jsonl")),
        "robustness": {},
        "session": {},
        "ops": {
            **_ops_probe(settings),
            "retrieval_latency_ms_p50": _percentile_ms(latencies, 50),
            "retrieval_latency_ms_p95": _percentile_ms(latencies, 95),
            "est_cost_usd": None,
        },
    }

    unanswerable = _load_optional("unanswerable.jsonl")
    matrix["generation"]["abstention"] = _run_abstention(
        retriever,
        rag,
        unanswerable,
        k=k,
        mode=mode,
        include_visual=include_visual,
        k_visual=k_visual,
    )

    if with_generation:
        matrix["generation"]["scored"] = _generation_suite(
            settings,
            primary_rows[:4],
            k=k,
            k_visual=k_visual,
            mode=mode,
            include_visual=include_visual,
        )
        tok = matrix["generation"]["scored"].get("est_llm_tokens") or 0
        matrix["ops"]["est_cost_usd"] = round(tok * 0.000002, 6)

    robust_rows = _load_optional("robustness.jsonl")
    if robust_rows:
        matrix["robustness"] = _run_robustness(
            retriever,
            robust_rows,
            base_rows=primary_rows,
            k=k,
            mode=mode,
            include_visual=include_visual,
            k_visual=k_visual,
        )

    session_rows = _load_optional("session.jsonl")
    if session_rows:
        matrix["session"] = _run_session(session_rows)

    report = MatrixReport(
        created_at=datetime.now(timezone.utc).replace(microsecond=0).isoformat(),
        config={
            "k": k,
            "mode": mode,
            "include_visual": include_visual,
            "with_ask": with_ask,
            "with_ab": with_ab,
            "with_generation": with_generation,
        },
        matrix=matrix,
        primary=primary,
        retrieval_latencies_ms=latencies,
    )

    out_dir = output_dir or (settings.root / "data" / "eval" / "reports")
    out_path = out_dir / f"matrix_{_utc_stamp()}.json"
    report.write(out_path)
    matrix["ops"]["report_path"] = str(out_path)
    logger.info("Wrote matrix %s", out_path)
    return report