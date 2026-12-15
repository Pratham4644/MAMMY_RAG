# MAMA — Hybrid RAG for Maternal Health

Production-oriented hybrid retrieval and question answering over pregnancy and maternal-health PDFs.

MAMA searches a collection of 21 documents (about 9,600 text chunks), combines keyword and semantic retrieval, and returns source information so readers can verify the supporting document and page. It is an information project, not a medical device.

- **Repository:** [Pratham4644/MAMA_RAG](https://github.com/Pratham4644/MAMA_RAG)
- **Chat UI:** full-screen web app at `/` when the API is running
- **Deployment:** [DEPLOY.md](DEPLOY.md)
- **Data setup:** [data/README.md](data/README.md)
- **Demo:** [Sample_video.mp4](Sample_video.mp4) (about 34 seconds)

## Contents

1. [The problem](#the-problem)
2. [The solution](#the-solution)
3. [Architecture](#system-architecture)
4. [Demo](#demo)
5. [Evaluation results](#evaluation-results)
6. [Future work](#future-work)
7. [How to run](#how-to-run)
8. [Limitations and responsible use](#limitations-and-responsible-use)

## The problem

Maternal-health guidance is spread across long government manuals, WHO guides, hospital booklets, and patient handbooks. Finding a specific fact—such as when a headache is a warning sign—can mean searching many documents and reading hundreds of pages. Keyword search can miss related wording, while a general chatbot may provide an answer without a source that can be checked.

## The solution

MAMA indexes a PDF collection and grounds responses in retrieved passages. It combines BM25 keyword search with dense semantic search and provides document and page information for verification.

| Capability | How it works |
| --- | --- |
| Sparse retrieval | BM25 keyword search |
| Dense retrieval | FAISS vector search using `BAAI/bge-small-en-v1.5` embeddings |
| Hybrid retrieval | Combines sparse and dense results, with optional reranking |
| Grounded answers | LLM via OpenRouter (default model: `qwen/qwen4-35b-a3b`) with source information |
| Visual retrieval | Finds diagrams and charts on document pages |
| PDF filtering | Restricts retrieval to a selected PDF |
| Interface | FastAPI backend and full-screen web chat |
| Deployment | Docker and Docker Compose |
| Evaluation | Built-in `mama eval` suite for retrieval, robustness, safety, sessions, and operations |

**Example:** For “What are danger signs during pregnancy that need urgent care?”, retrieved sources may include *BNS-042 Block-2.pdf*, pages 30–31, and the WHO *Pregnancy, Childbirth, Postpartum and Newborn Care* guide, page 54.

> **Responsible use:** MAMA is an information retrieval and question-answering project, not a medical device. It does not diagnose conditions or replace professional medical advice. Pregnancy decisions belong with a qualified healthcare professional.

## System architecture

```text
Maternal-health PDF collection
        |
        v
  Text extraction
        |
        v
     Chunking  -->  chunks.jsonl
        |
   +----+----+
   |         |
   v         v
 BM25     Embeddings --> FAISS
   |         |
   +----+----+
        |
        v
 Hybrid retrieval (+ optional visual retrieval)
        |
        v
 Retrieved evidence --> LLM generation
        |
        v
 Answer + sources --> Web chat UI
```

The workflow extracts and chunks source PDFs, builds BM25 and dense indexes, retrieves passages for a question, optionally adds relevant visual pages, and returns an answer with source information.

**Technology:** Python, BM25, FAISS, Hugging Face embeddings, OpenRouter, FastAPI, and a web frontend.

## Demo

[Open or download the MAMA walkthrough video](Sample_video.mp4). If it does not play in your browser, [open the video on GitHub](https://github.com/Pratham4644/MAMA_RAG/blob/main/Sample_video.mp4).

## Evaluation results

The results below are from report `20261215T103906Z`: hybrid mode, top 8 chunks, 12 gold-labelled questions, retrieval-only (no LLM calls). Gold pages identify where the correct answer appears in the source documents.

### Retrieval quality

| Metric | Score | Meaning |
| --- | ---: | --- |
| Keyword pass | 12 / 12 (100%) | Expected keywords found in retrieved text; a weak proxy on its own |
| Recall@3 | 100% | Correct page appears in the top 3 results |
| Recall@5 | 100% | Correct page appears in the top 5 results |
| Recall@8 | 100% | Correct page appears in the top 8 results |
| Hit@1 | 91.7% | Correct page is first for 11 of 12 questions |
| MRR | 95.8% | Mean reciprocal rank of the correct page |
| nDCG | 91.5% | Overall ranking quality |

### Robustness, session, and safety

| Metric | Score | Note |
| --- | ---: | --- |
| Recall@8 on reworded, misspelled, and Hinglish queries | 100% (6 cases) | Correct page was present in the top 8 |
| Hit@1 on the same queries | 16.7% | Ranking stability needs improvement |
| Private/session PDF retrieval | 2 / 2 | Small functional test |
| Harmful-query blocking | 100% (6 cases) | Promising, but limited coverage |
| False refusal rate | 0% | Promising, but limited coverage |
| Escalation handling | 3 cases tested | Incomplete |
| Abstention accuracy | 25% | Provisional retrieval/keyword proxy; LLM was not run |

### Operations

| Metric | Result | Verdict |
| --- | ---: | --- |
| Readiness check | 54 ms | Good |
| Retrieval latency (median / P50) | 15.2 s | Slow |
| Retrieval latency (P95) | 16.8 s | Slow |

These early results suggest good retrieval on the tested questions, but paraphrases can push the correct page down the ranking. Retrieval latency is also high; profiling BM25, dense retrieval, fusion, and reranking separately is a priority.

**Not measured yet:** answer faithfulness, correctness, and citation accuracy; sparse/dense/hybrid/rerank comparisons; cost per query, throughput, and error rate. Generation evaluation requires an LLM-backed run.

> The test sets are small (12 retrieval questions, 6 robustness variants, and 6 safety cases). They do not establish clinical safety or production readiness.

## Future work

- Improve ranking stability for paraphrases, typos, and Hinglish queries.
- Profile retrieval latency by stage and reduce it.
- Evaluate answer faithfulness, correctness, and citation accuracy with generation enabled.
- Compare sparse, dense, hybrid, and reranked retrieval.
- Expand safety, abstention, and emergency-escalation test sets.
- Measure cost per query, throughput, and error rate.

## How to run

### Install

The following examples use Windows PowerShell:

```powershell
cd "D:\MAMA(RAG)"
py -3.11 -m venv venv311
.\venv311\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -e .
```

### Build the pipeline

| Phase | Purpose | Command | Output |
| --- | --- | --- | --- |
| 1 | Extract and chunk | `python src/text_chunk_pipeline.py` | `data/chunks/chunks.jsonl` |
| 2 | Sparse index | `mama build sparse` | `data/indexes/sparse/bm25/` |
| 3 | Dense index | `mama build dense` | `data/indexes/dense/<model>/` |
| 4 | Retrieval | `mama query` | Retrieved passages |
| 5 | Visual pages | `mama build visual` | Visual chunks and index |
| 6 | RAG answers | `mama ask` | Answer with sources |
| 7 | API and web UI | `mama serve` | FastAPI service |
| 8 | Evaluation | `mama eval run` | Reports in `data/eval/reports/` |

After re-chunking, check and refresh the indexes as needed:

```powershell
mama status
mama build sparse --force
mama build dense --force
mama build visual
```

### Query and ask

```powershell
# Hybrid retrieval (default)
mama build dense
mama query "iron deficiency third trimester" -k 5

# Sparse or dense retrieval
mama query "iron deficiency third trimester" --mode sparse
mama query "iron deficiency third trimester" --mode dense

# Include diagrams and charts
mama build visual
mama query "fetal development diagram" --include-visual -k 5

# Restrict retrieval to one PDF
mama query "HIV rapid test" --pdf "Care During Pregnancy and Childbirth Training Manual for CHO at AB-HWC.pdf" --json

# Grounded answer with sources
$env:OPENROUTER_API_KEY = "YOUR_OPENROUTER_API_KEY"
mama ask "What are danger signs in pregnancy?" --show-sources
```

Never commit API keys or `.env` files. LLM provider usage may incur charges.

### API and web app

Copy `.env.example` to `.env`, set `OPENROUTER_API_KEY`, then start the service:

```powershell
Copy-Item .env.example .env
mama serve --host 127.0.0.1 --port 8000
```

- Chat UI: <http://127.0.0.1:8000/>
- API docs: <http://127.0.0.1:8000/docs>
- Health: <http://127.0.0.1:8000/health>

| Method | Endpoint | Purpose |
| --- | --- | --- |
| GET | `/health` | Service and index health |
| POST | `/v1/query` | Retrieval only; for example `{"query":"...","k":8,"mode":"hybrid"}` |
| POST | `/v1/ask` | RAG answer generation; for example `{"question":"...","k":6}` |

Production notes:

- Startup warms BM25, FAISS, and the embedding model once. Set `MAMA_SKIP_WARMUP=1` to disable warmup.
- Set optional `MAMA_API_KEY` to require the `X-MAMA-API-Key` request header.
- Visual PNGs are served at `/media/visual/...`; set `MAMA_PUBLIC_BASE_URL` to generate absolute `image_url` values.
- Set `MAMA_CORS_ORIGINS` to a comma-separated list when cross-origin access is required.
- Configure authentication, HTTPS, secret management, and persistent storage before public deployment.

### Docker deployment

See [DEPLOY.md](DEPLOY.md). Docker Compose mounts `./data`, loads `.env`, and exposes port 8000.

```powershell
docker compose build
docker compose up -d
```

### Evaluation

Edit `data/eval/questions.jsonl`, then run:

```powershell
mama eval run -k 8
mama eval run -k 8 --ask        # includes LLM calls and refusal checks
mama eval run --mode sparse
mama eval run --json
```

Reports are saved to `data/eval/reports/`. See [data/README.md](data/README.md) for data setup.

### Environment variables

| Variable | Purpose |
| --- | --- |
| `MAMA_ROOT` | Project root |
| `MAMA_CHUNKS_JSONL` | Alternate chunk file |
| `MAMA_EMBEDDING_MODEL` | Embedding model identifier (default `BAAI/bge-small-en-v1.5`) |
| `MAMA_LLM_MODEL` | LLM model identifier (default `qwen/qwen4-35b-a3b`) |
| `MAMA_OPENROUTER_BASE_URL` | LLM API base URL |
| `OPENROUTER_API_KEY` | LLM API authentication |
| `MAMA_API_KEY` | Optional API authentication (`X-MAMA-API-Key`) |
| `MAMA_CORS_ORIGINS` | Permitted CORS origins |
| `MAMA_PUBLIC_BASE_URL` | Absolute URLs for visual images |
| `MAMA_SKIP_WARMUP` | Set to `1` to skip startup warmup |

### Repository layout

```text
MAMA_RAG/
|-- .github/workflows/
|-- data/
|   |-- chunks/
|   |-- indexes/
|   `-- eval/reports/
|-- src/
|   |-- mama/
|   `-- *_pipeline.py
|-- web/
|-- Sample_video.mp4
|-- .env.example
|-- DEPLOY.md
|-- Dockerfile
|-- docker-compose.yml
|-- docker-compose.prod.yml
|-- pyproject.toml
|-- requirements.txt
`-- README.md
```

## Limitations and responsible use

- Evaluation sets are small, so individual questions can move scores noticeably.
- Reworded queries rank the correct page lower than clean questions.
- Retrieval latency is currently high for interactive use.
- Abstention is weak or unverified until the LLM-backed evaluation is run.
- Faithfulness, correctness, citation accuracy, and cost have not been measured.
- PDF quality, OCR errors, tables, and diagrams can affect retrieval.
- LLM outputs can still be incomplete or incorrect.

> MAMA must not be used as the sole basis for diagnosis, treatment, medication, or emergency decisions. Clinical use would require proper validation and review by qualified healthcare professionals.

---

**MAMA | Hybrid RAG for Maternal Health**  
Developed by Prathamesh Bharat Shinde · [GitHub repository](https://github.com/Pratham4644/MAMA_RAG)
