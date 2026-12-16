# Deploy MAMA RAG (Docker)

## Clone from GitHub

```bash
git clone https://github.com/Pratham4644/MAMMY_RAG.git
cd MAMMY_RAG
cp .env.example .env   # set OPENROUTER_API_KEY
```

Build `data/` on the host — see [data/README.md](data/README.md). The repo ships **code + UI only**, not PDFs or indexes.

## Prerequisites

- Docker Desktop (Windows) or Docker Engine (Linux)
- Host folder `data/` with:
  - `data/chunks/chunks.jsonl`
  - `data/indexes/sparse/bm25/`
  - `data/indexes/dense/`
  - `data/indexes/visual/dense/`
  - `data/visual_assets/` (for `/media/visual` and visual RAG)

Indexes are **not** baked into the image (keeps builds small; mount read-only data).

## Configure secrets

```powershell
copy .env.example .env
# Edit .env — required:
#   OPENROUTER_API_KEY=sk-or-v1-...
# Production (HTTPS public URL for links + OpenAPI):
#   MAMA_PUBLIC_BASE_URL=https://your-domain.example
# Optional API lock (external clients only; browser chat UI is same-origin):
#   MAMA_API_KEY=<long-random-secret>
```

## Build and run

```powershell
cd "D:\MAMA(RAG)"
docker compose build
docker compose up -d
docker compose logs -f mama-api
```

First start: **warmup** loads BM25 + FAISS + embedding model + optional cross-encoder reranker (often **2–4 minutes**).  
`GET http://localhost:8000/ready` returns 200 when text indexes are usable.

### Hybrid rerank (default on)

Hybrid retrieval: BM25 + dense → RRF → **BAAI/bge-reranker-base** cross-encoder on the top pool.

```env
MAMA_RERANK=1
MAMA_RERANK_MODEL=BAAI/bge-reranker-base
MAMA_RERANK_POOL=24
```

On low-RAM hosts (or while Docker is building), set `MAMA_RERANK=0` or use a smaller model (`cross-encoder/ms-marco-MiniLM-L-6-v2`). Give the container **at least ~4 GB** RAM when rerank is enabled.

## Verify

```powershell
curl http://localhost:8000/health
curl -X POST http://localhost:8000/v1/query -H "Content-Type: application/json" -d "{\"query\":\"iron pregnancy\",\"k\":3}"
```

With `MAMA_API_KEY` set, add header: `X-MAMA-API-Key: your-secret`

Swagger UI: http://localhost:8000/docs  

**Chat UI:** http://localhost:8000/ (warm 3D chat — calls `/v1/ask` on the same host)

## Production deploy (compose)

```bash
docker compose -f docker-compose.yml -f docker-compose.prod.yml build --no-cache
docker compose -f docker-compose.yml -f docker-compose.prod.yml up -d
docker compose logs -f mama-api
```

Bind port **8000** behind TLS termination (Caddy/nginx). Set `MAMA_PUBLIC_BASE_URL` to your public HTTPS origin.

## Production tips

| Item | Recommendation |
|------|----------------|
| TLS | Reverse proxy (Caddy, nginx, Traefik) in front of port 8000 |
| Secrets | Use host env / Docker secrets, not committed `.env` |
| Chat UI | Served at `/` — leave `MAMA_API_KEY` unset unless you lock `/v1/*` for API-only clients |
| Scale | Prefer **one replica** (large in-memory indexes per process) |
| Updates | `git pull` → `docker compose build` → `up -d`; keep `data/` volume |
| CI | GitHub Actions builds image; run `mama eval run` on server before go-live |

## Compose files

- `docker-compose.yml` — default local/server
- `docker-compose.prod.yml` — optional overrides:  
  `docker compose -f docker-compose.yml -f docker-compose.prod.yml up -d`

## Rebuild indexes (on host, not in container)

```powershell
.\venv311\Scripts\mama.exe build sparse --force
.\venv311\Scripts\mama.exe build dense --force
.\venv311\Scripts\mama.exe build visual --force
```

Then restart the container to pick up updated `data/indexes`.