# MAMA Hybrid RAG API — production image (CPU).
FROM python:3.11-slim-bookworm

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    MAMA_ROOT=/app \
    HF_HOME=/cache/huggingface

WORKDIR /app

# faiss / torch wheels are available; slim avoids extra OS packages.
COPY pyproject.toml README.md requirements.txt ./
COPY src ./src
COPY web ./web

RUN pip install --upgrade pip \
    && pip install --index-url https://download.pytorch.org/whl/cpu torch \
    && pip install -r requirements.txt \
    && pip install --no-cache-dir -e .

RUN mkdir -p /cache/huggingface

EXPOSE 8000

# Readiness after warmup can take 1–2 minutes on cold start (indexes + embeddings).
HEALTHCHECK --interval=30s --timeout=10s --start-period=180s --retries=3 \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/ready', timeout=8)"

CMD ["uvicorn", "mama.api.app:app", "--host", "0.0.0.0", "--port", "8000", "--proxy-headers", "--forwarded-allow-ips", "*"]