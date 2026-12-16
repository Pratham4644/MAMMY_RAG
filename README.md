# MAMA | Hybrid RAG for Maternal Health

### Evidence-Grounded Information Retrieval and Question Answering Across Maternal Healthcare Documents

<p align="center">
  <strong>Hybrid Retrieval · Semantic Search · BM25 · FAISS · Reranking · Multimodal Retrieval · FastAPI</strong>
</p>

<p align="center">
  <a href="https://github.com/Pratham4644/MAMA_RAG">GitHub Repository</a> •
  <a href="https://github.com/Pratham4644/MAMA_RAG/blob/main/DEPLOY.md">Deployment Guide</a>
</p>

---

## Overview

**MAMA (Maternal Health Assistant)** is a production-oriented Retrieval-Augmented Generation (RAG) system designed to retrieve and generate evidence-grounded answers from maternal healthcare documents.

The system processes a collection of pregnancy and maternal healthcare PDFs, builds sparse and dense retrieval indexes, and combines multiple retrieval strategies to identify relevant information.

Unlike conventional chatbot implementations that generate answers primarily from model knowledge, MAMA prioritizes retrieved evidence and document-level traceability.

The system returns answers alongside source-document information, allowing users to inspect the original material and verify the retrieved information.

### Project at a Glance

| Component | Details |
|---|---|
| Project | MAMA |
| Domain | Maternal Healthcare |
| Architecture | Hybrid RAG |
| Document Collection | 21 PDF documents |
| Indexed Content | Approximately 9,600 text chunks |
| Sparse Retrieval | BM25 |
| Dense Retrieval | FAISS |
| Embedding Model | BAAI/bge-small-en-v1.5 |
| Reranking | Optional reranking |
| LLM Integration | Qwen7-14B |
| Default LLM | qwen/qwen4-35b-a3b |
| Backend | FastAPI |
| Interface | Web-based conversational interface |
| Deployment | Docker and Docker Compose |
| Evaluation | Custom retrieval and system evaluation framework |

---

## The Problem

Maternal healthcare information is distributed across government guidelines, WHO publications, hospital manuals, clinical handbooks, and patient education documents.

Finding a specific piece of information often requires manually searching through hundreds of pages.

Traditional keyword-based search has several limitations:

- Exact keyword matching can miss semantically related information.
- Different documents may describe the same medical concept using different terminology.
- Long documents make information discovery time-consuming.
- Conventional LLM-based chatbots can generate unsupported information.
- Answers without document references make independent verification difficult.

For example:

A user asking:

"What are the warning signs during pregnancy that require urgent medical attention?"

May need to search multiple healthcare publications to find the relevant information.

**The engineering challenge is not simply generating an answer. It is retrieving the right evidence and making that evidence traceable.**

---

## The Solution

MAMA implements a hybrid retrieval architecture that combines traditional information retrieval with semantic search.

The system:

1. Extracts text from maternal healthcare PDFs.
2. Splits extracted content into searchable chunks.
3. Builds a BM25 keyword retrieval index.
4. Generates dense embeddings using a Hugging Face embedding model.
5. Stores and searches embeddings using FAISS.
6. Combines sparse and dense retrieval results.
7. Optionally applies reranking to improve relevance.
8. Retrieves relevant document passages and visual pages.
9. Passes retrieved evidence to an LLM for answer generation.
10. Returns answers with source information.

The objective is to improve information discovery while maintaining traceability to the original documents.

---

## System Architecture

```text
                 MATERNAL HEALTH PDF COLLECTION
                              |
                              v
                       PDF PROCESSING
                              |
                              v
                     TEXT EXTRACTION
                              |
                              v
                     DOCUMENT CHUNKING
                              |
                              v
                        CHUNKS.JSONL
                              |
                 +------------+------------+
                 |                         |
                 v                         v
           SPARSE RETRIEVAL           DENSE RETRIEVAL
                 |                         |
                 v                         v
             BM25 INDEX              TEXT EMBEDDINGS
                                           |
                                           v
                                      FAISS INDEX
                 |                         |
                 +------------+------------+
                              |
                              v
                       HYBRID RETRIEVAL
                              |
                              v
                     OPTIONAL RERANKING
                              |
                              v
                    RELEVANT EVIDENCE
                              |
                 +------------+------------+
                 |                         |
                 v                         v
          VISUAL RETRIEVAL             TEXT CONTEXT
                 |                         |
                 +------------+------------+
                              |
                              v
                       LLM GENERATION
                              |
                              v
                    GROUNDED RESPONSE
                              |
                              v
                  SOURCE DOCUMENT REFERENCES
                              |
                              v
                       FASTAPI BACKEND
                              |
                              v
                       WEB INTERFACE
```

### Retrieval Architecture

MAMA uses three primary retrieval components.

**1. Sparse Retrieval: BM25**

BM25 identifies relevant documents based on keyword matching and term importance.

Useful when queries contain specific terminology, medical terms, or exact phrases.

**2. Dense Retrieval: FAISS + Embeddings**

The system uses `BAAI/bge-small-en-v1.5` to convert text into dense vector representations.

FAISS enables similarity-based retrieval, helping identify relevant passages even when the query and document use different wording.

**3. Hybrid Retrieval**

Sparse and dense retrieval results are combined to leverage both lexical matching and semantic similarity.

Optional reranking provides an additional relevance-ranking stage.

### Additional Capabilities

- Visual retrieval for diagrams and charts.
- PDF-specific retrieval filtering.
- Source-document and page-level traceability.
- LLM-based answer generation.
- Session-aware PDF retrieval.
- Retrieval and safety evaluation framework.

---

## Technology Stack

| Layer | Technology |
|---|---|
| Programming Language | Python |
| PDF Processing | PyMuPDF |
| Sparse Retrieval | BM25 |
| Embeddings | Hugging Face Sentence Transformers |
| Vector Search | FAISS |
| LLM Integration | OpenRouter |
| Backend | FastAPI |
| Frontend | Web-based Chat Interface |
| Containerization | Docker |
| Orchestration | Docker Compose |
| Evaluation | Custom MAMA Evaluation Framework |

---

## Demo

See MAMA in action.

**Project Walkthrough**

[Watch the MAMA demonstration video](Sample_video.mp4). If it does not play in your browser, [open the video on GitHub](https://github.com/Pratham4644/MAMMY_RAG/blob/main/Sample_video.mp4).

The video is included directly in the repository.

---

## Evaluation and Benchmarking

MAMA includes a custom evaluation framework covering retrieval relevance, robustness, safety-related checks, session handling, and operational performance.


### 1. Retrieval Performance

| Metric | Result |
|---|---:|
| Keyword Pass | 100% (12/12) |
| Recall@3 | 100% |
| Recall@5 | 100% |
| Recall@8 | 100% |
| Hit@1 | 91.7% |
| Mean Reciprocal Rank (MRR) | 95.8% |
| nDCG | 91.5% |

**Interpretation**

- The expected source page appeared within the top three results for all 12 benchmark questions.
- The correct page ranked first for 11 of 12 questions.
- MRR and nDCG indicate strong ranking performance on the current test set.

Keyword Pass is a supporting metric and should not be interpreted as a direct measure of answer correctness.

### 2. Robustness and Safety-Related Evaluation

| Metric | Result | Test Coverage |
|---|---:|---|
| Recall@8 on Query Variations | 100% | 6 cases |
| Hit@1 on Query Variations | 16.7% | 6 cases |
| Private/Session PDF Retrieval | 2/2 | Functional test |
| Harmful-Query Blocking | 100% | 6 cases |
| False Refusal Rate | 0% | 6 cases |
| Escalation Handling | Tested | 3 cases |
| Abstention Accuracy | 25% | Provisional proxy |

Query variations included:

- Reworded questions.
- Misspelled queries.
- Hinglish queries.

**Interpretation**

Although the correct document page was retrieved within the top eight results, ranking performance degraded significantly for query variations.

This indicates that improving retrieval ranking stability is an important engineering priority.

The safety measurements are preliminary functional checks, not evidence of clinical safety.

Abstention accuracy is based on a provisional retrieval/keyword proxy. LLM generation was not enabled during this evaluation.

### 3. Operational Performance

| Metric | Measured Result |
|---|---:|
| Readiness Check | 54 ms |
| Retrieval Latency (P50) | 15.2 seconds |
| Retrieval Latency (P95) | 16.8 seconds |

**Current Bottleneck**

Retrieval latency is higher than desirable.

The next optimization phase focuses on profiling individual retrieval stages:

- BM25 search.
- Dense vector search.
- Hybrid result fusion.
- Reranking.

This will help identify the primary performance bottleneck before implementing optimizations.

### Evaluation Limitations

The current benchmark is an initial engineering evaluation.

The following measurements are not yet established:

- Generated-answer faithfulness.
- Medical answer correctness.
- Citation accuracy.
- Sparse vs. dense vs. hybrid performance comparison.
- Reranking effectiveness.
- Cost per query.
- Concurrent throughput.
- Production error rate.

These require additional experiments and larger evaluation datasets.

**The reported results should not be interpreted as evidence of clinical validation or production-scale reliability.**

---

## Installation and Setup

### Prerequisites

- Python 3.11
- Git
- Internet connection for downloading dependencies and accessing the configured LLM provider
- OpenRouter API key for LLM-based answer generation

### 1. Clone the Repository

```bash
git clone https://github.com/Pratham4644/MAMA_RAG.git

cd MAMA_RAG
```

### 2. Create a Virtual Environment

Windows PowerShell:

```powershell
py -3.11 -m venv venv311

.\venv311\Scripts\Activate.ps1
```

### 3. Install Dependencies

```bash
python -m pip install --upgrade pip

python -m pip install -e .
```

---

## Building the Retrieval Pipeline

MAMA provides separate commands for document processing, index construction, retrieval, visual indexing, answer generation, and evaluation.

### Pipeline Execution

| Phase | Operation | Command |
|---|---|---|
| 1 | Extract and chunk documents | `python src/text_chunk_pipeline.py` |
| 2 | Build BM25 index | `mama build sparse` |
| 3 | Build FAISS index | `mama build dense` |
| 4 | Retrieve relevant passages | `mama query` |
| 5 | Build visual index | `mama build visual` |
| 6 | Generate grounded answers | `mama ask` |
| 7 | Start backend and frontend | `mama serve` |
| 8 | Run evaluation | `mama eval run` |

### Refreshing Indexes

After modifying or reprocessing the source documents:

```powershell
mama status

mama build sparse --force

mama build dense --force

mama build visual
```

---

## Querying the System

### Hybrid Retrieval

```bash
mama query "iron deficiency third trimester" -k 5
```

### Sparse Retrieval

```bash
mama query "iron deficiency third trimester" --mode sparse
```

### Dense Retrieval

```bash
mama query "iron deficiency third trimester" --mode dense
```

### Visual Retrieval

```bash
mama build visual

mama query "fetal development diagram" --include-visual -k 5
```

### Restrict Search to a Specific PDF

```bash
mama query "HIV rapid test" \
  --pdf "Care During Pregnancy and Childbirth Training Manual for CHO at AB-HWC.pdf" \
  --json
```

### Generate an Answer with Sources

Configure your OpenRouter API key:

PowerShell:

```powershell
$env:OPENROUTER_API_KEY = "YOUR_OPENROUTER_API_KEY"
```

Run:

```bash
mama ask "What are danger signs in pregnancy?" --show-sources
```

---

## Running the Application

### Environment Configuration

Create your environment file:

```powershell
Copy-Item .env.example .env
```

Configure the required API credentials.

Never commit `.env` files or API keys to version control.

### Start the FastAPI Application

```bash
mama serve --host 127.0.0.1 --port 8000
```

The application will be available at:

| Resource | Address |
|---|---|
| Web Interface | http://127.0.0.1:8000/ |
| API Documentation | http://127.0.0.1:8000/docs |
| Health Check | http://127.0.0.1:8000/health |

---

## API Reference

MAMA exposes REST endpoints through FastAPI.

| Method | Endpoint | Description |
|---|---|---|
| GET | `/health` | Service and index health |
| POST | `/v1/query` | Retrieval-only operation |
| POST | `/v1/ask` | Retrieval-augmented answer generation |

### Retrieval Request

`POST /v1/query`

Example:

```json
{
  "query": "What are the symptoms of iron deficiency?",
  "k": 8,
  "mode": "hybrid"
}
```

### Answer Generation Request

`POST /v1/ask`

Example:

```json
{
  "question": "What are the warning signs during pregnancy?",
  "k": 6
}
```

For the complete interactive API specification, visit `/docs` after starting the application.

---

## Docker Deployment

MAMA supports containerized deployment through Docker and Docker Compose.

### Build the Container

```bash
docker compose build
```

### Start the Application

```bash
docker compose up -d
```

### Deployment Configuration

The Docker Compose configuration:

- Mounts the project data directory.
- Loads environment variables from `.env`.
- Exposes the application on port 8000.

For additional deployment instructions, see [DEPLOY.md](DEPLOY.md).

**Before public deployment:** Configure HTTPS, authentication, secret management, persistent storage, restricted CORS origins, and appropriate network controls.

---

## Security and Configuration

MAMA supports configurable application behavior through environment variables.

| Variable | Description |
|---|---|
| `MAMA_ROOT` | Project root directory |
| `MAMA_CHUNKS_JSONL` | Alternative chunk file |
| `MAMA_EMBEDDING_MODEL` | Embedding model identifier |
| `MAMA_LLM_MODEL` | LLM model identifier |
| `MAMA_OPENROUTER_BASE_URL` | LLM API base URL |
| `OPENROUTER_API_KEY` | OpenRouter authentication |
| `MAMA_API_KEY` | Optional API authentication |
| `MAMA_CORS_ORIGINS` | Permitted CORS origins |
| `MAMA_PUBLIC_BASE_URL` | Base URL for visual image references |
| `MAMA_SKIP_WARMUP` | Disables startup model/index warmup when set to `1` |

### Additional Operational Configuration

**Startup Warmup**

BM25, FAISS, and the embedding model are warmed up during application startup.

Set:

```env
MAMA_SKIP_WARMUP=1
```

to disable startup warmup.

**API Authentication**

Set `MAMA_API_KEY` to enable API authentication.

Requests must include:

```http
X-MAMA-API-Key: YOUR_API_KEY
```

**CORS Configuration**

Configure permitted origins using:

```env
MAMA_CORS_ORIGINS=http://localhost:3000
```

**Visual Image URLs**

Configure `MAMA_PUBLIC_BASE_URL` when absolute image URLs are required.

---

## Repository Structure

```text
MAMA_RAG/
|
|-- .github/
|   `-- workflows/
|
|-- data/
|   |-- chunks/
|   |-- indexes/
|   `-- eval/
|       `-- reports/
|
|-- src/
|   |-- mama/
|   `-- *_pipeline.py
|
|-- web/
|
|-- Sample_video.mp4
|
|-- .env.example
|-- DEPLOY.md
|-- Dockerfile
|-- docker-compose.yml
|-- docker-compose.prod.yml
|-- pyproject.toml
|-- requirements.txt
`-- README.md
```

---

## Evaluation Framework

MAMA includes a custom evaluation CLI.

Evaluation questions are maintained in:

```text
data/eval/questions.jsonl
```

### Run Retrieval Evaluation

```bash
mama eval run -k 8
```

### Run Evaluation with LLM Generation

```bash
mama eval run -k 8 --ask
```

### Evaluate Sparse Retrieval

```bash
mama eval run --mode sparse
```

### Export Results as JSON

```bash
mama eval run --json
```

Evaluation reports are saved under:

```text
data/eval/reports/
```

For additional dataset information, see [data/README.md](data/README.md).

---

## Engineering Roadmap

The next development phase focuses on improving retrieval quality, system performance, and evaluation reliability.

| Priority | Area | Planned Improvement |
|---|---|---|
| High | Retrieval | Improve ranking stability for paraphrases and misspellings |
| High | Performance | Profile and optimize retrieval latency |
| High | Evaluation | Expand the gold-labelled question dataset |
| High | Generation | Measure answer faithfulness and factual correctness |
| High | Safety | Expand abstention and emergency-escalation testing |
| Medium | Retrieval | Benchmark sparse, dense, hybrid, and reranked approaches |
| Medium | Operations | Measure concurrent throughput and error rates |
| Medium | Cost | Measure LLM inference cost per query |
| Medium | Reliability | Expand session and document-isolation tests |

---

## Responsible Use and Medical Disclaimer

MAMA is an information retrieval and question-answering engineering project.

It is not a medical device, diagnostic system, or substitute for professional healthcare services.

- Retrieved information should be verified against the original source documents.
- Generated answers may contain errors or incomplete information.
- The system must not be used as the sole basis for diagnosis, treatment, medication, or emergency decisions.
- Pregnancy-related medical decisions should be made with qualified healthcare professionals.
- Clinical deployment would require appropriate validation, expert review, privacy controls, and regulatory assessment.

---

## Author

**Prathamesh Bharat Shinde**

AI/ML Engineer | RAG Systems | Information Retrieval | Backend Engineering

GitHub: [@Pratham4644](https://github.com/Pratham4644)

Project Repository: [MAMMY_RAG](https://github.com/Pratham4644/MAMMY_RAG)

---

<p align="center">
  <strong>MAMA | Hybrid RAG for Maternal Health</strong>
  <br>
  Evidence-grounded retrieval. Traceable information. Responsible AI.
</p>
