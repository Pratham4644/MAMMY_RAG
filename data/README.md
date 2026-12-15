# Data directory (not in Git)

Built indexes and chunks are **generated locally** and mounted into Docker at runtime.

## One-time setup on a server

1. Place source PDFs in `Raw_data/` (not committed to GitHub).
2. Run ingestion from the project root (Python 3.11 venv):

```powershell
pip install -e .
python src/text_chunk_pipeline.py
python src/visual_asset_pipeline.py   # optional visual RAG
mama build sparse
mama build dense
mama build visual
```

3. Confirm: `mama status` and `mama eval run` (optional).

4. Start API: `docker compose up -d` (mounts this `data/` folder).

## What lives here

| Path | Purpose |
|------|---------|
| `chunks/` | Text + visual chunk JSONL |
| `indexes/` | BM25, FAISS dense, visual indexes |
| `visual_assets/` | Page PNGs + manifest |
| `eval/questions.jsonl` | **In Git** — primary suite (+ `gold` for recall/Hit/MRR/nDCG) |
| `eval/safety.jsonl` | Safety block / false-refusal cases |
| `eval/unanswerable.jsonl` | Abstention / off-corpora questions |
| `eval/robustness.jsonl` | Paraphrase / typo / Hinglish (`variant_of`) |
| `eval/session.jsonl` | In-memory private PDF fixtures |
| `eval/reports/` | Local eval output (gitignored) |