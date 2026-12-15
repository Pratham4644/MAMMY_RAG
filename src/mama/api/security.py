from __future__ import annotations

import os

from fastapi import HTTPException, Security
from fastapi.security import APIKeyHeader

_API_KEY_HEADER = APIKeyHeader(name="X-MAMA-API-Key", auto_error=False)


def require_service_api_key(
    provided: str | None = Security(_API_KEY_HEADER),
) -> None:
    """When MAMA_API_KEY is set, all protected routes require the matching header."""
    expected = os.environ.get("MAMA_API_KEY")
    if not expected:
        return
    if not provided or provided != expected:
        raise HTTPException(status_code=401, detail="Invalid or missing X-MAMA-API-Key")