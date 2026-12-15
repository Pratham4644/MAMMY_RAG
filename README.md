# MAMA — Hybrid RAG (maternal health PDFs)

Production-oriented hybrid retrieval over pregnancy / maternal-health PDFs.

**Repository:** https://github.com/Pratham4644/MAMA_RAG  

**Chat UI:** full-screen web app at `/` when the API is running.  
**Deploy:** [DEPLOY.md](DEPLOY.md) · **Data setup:** [data/README.md](data/README.md)

## Setup

```powershell
cd "D:\MAMA(RAG)"
.\venv311\Scripts\pip install -e .
```

## Pipeline

| Phase | Command | Output |
|-------|---------|--------|
| 1 — Chunk | `python src/text_chunk_pipeline.py` | `data/chunks/chunks.jsonl` |
| 2 — Sparse (BM25) | `mama build sparse` | `data/indexes/sparse/bm25/` |
| 3 — Dense + hybrid | `mama build dense` | `data/indexes/dense/<model>/` |
| 5 — Visual pages | `mama build visual` | `data/chunks/visual_chunks.jsonl` + `data/indexes/visual/dense/` |

Check freshness after re-chunking:

```powershell
mama status
mama build sparse --force
```

## Ask (Phase 6 — RAG + citations)

Set your key in the environment (never commit it):

```powershell
$env:OPENROUTER_API_KEY = "sk-or-v1-..."
mama ask "What are danger signs in pregnancy?" --show-sources
mama ask "iron in third trimester" --json
```

Optional: `MAMA_LLM_MODEL` (default `qwen/qwen4-35b-a3b`), `MAMA_OPENROUTER_BASE_URL`.

## Query (retrieval only)

```powershell
mama build dense
mama query "iron deficiency third trimester" -k 5
mama query "iron deficiency third trimester" --mode sparse
mama query "iron deficiency third trimester" --mode dense
mama build visual
mama query "fetal development diagram" --include-visual -k 5
mama ask "What does the pregnancy timeline chart show?" --show-sources
mama query "HIV rapid test" --pdf "Care During Pregnancy and Childbirth Training Manual for CHO at AB-HWC.pdf" --json
```

Environment overrides:

- `MAMA_ROOT` — project root
- `MAMA_CHUNKS_JSONL` — alternate chunk file
- `MAMA_EMBEDDING_MODEL` — Hugging Face model id (default `BAAI/bge-small-en-v1.5`)

## Docker deploy

See **[DEPLOY.md](DEPLOY.md)** — `docker compose build && docker compose up -d`  
(mounts `./data`, loads `.env`, exposes port 8000).

## API (Phase 7)

Copy `.env.example` → `.env` and set `OPENROUTER_API_KEY` (never commit `.env`).

```powershell
mama serve --host 127.0.0.1 --port 8000
```

Production notes:

- Startup **warms** BM25 + FAISS + embedding model once (set `MAMA_SKIP_WARMUP=1` to disable).
- Optional `MAMA_API_KEY` → clients must send header `X-MAMA-API-Key`.
- Visual PNGs served at `/media/visual/...`; set `MAMA_PUBLIC_BASE_URL` for absolute `image_url`.

- `GET /health` — index freshness, version, `llm_configured`
- `POST /v1/query` — JSON `{"query": "...", "k": 8, "mode": "hybrid"}`
- `POST /v1/ask` — JSON `{"question": "...", "k": 6}`

Docs: http://127.0.0.1:8000/docs

**Chat UI** (3D-friendly web app, mums & kids): http://127.0.0.1:8000/  
Served from `web/` when the API runs; same origin as `/v1/ask` (no CORS needed).

Optional: `MAMA_CORS_ORIGINS=http://localhost:3000` (comma-separated).

## Eval (Phase 8)

Edit `data/eval/questions.jsonl`, then:

```powershell
mama eval run
mama eval run --json
mama eval run --ask    # includes LLM calls (OpenRouter)
```

Reports: `data/eval/reports/report_<timestamp>.json`

## Layout

- `src/mama/` — importable package (settings, chunk I/O, BM25 retriever, CLI)
- `src/*_pipeline.py` — offline ingestion jobs (chunking, visuals)
- `data/chunks/` — canonical chunk store (JSONL)
- `data/indexes/` — versioned indexes + manifests