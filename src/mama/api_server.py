"""Uvicorn entrypoint: ``mama-api`` or ``uvicorn mama.api.app:app``."""

from __future__ import annotations

import os


def entrypoint() -> None:
    import uvicorn

    host = os.environ.get("MAMA_API_HOST", "127.0.0.1")
    port = int(os.environ.get("MAMA_API_PORT", "8000"))
    uvicorn.run("mama.api.app:app", host=host, port=port)