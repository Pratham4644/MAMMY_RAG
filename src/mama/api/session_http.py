from __future__ import annotations

from fastapi import Header, HTTPException

from mama.session.store import validate_session_id


def require_session_id(
    x_mama_session_id: str | None = Header(None, alias="X-MAMA-Session-Id"),
) -> str:
    if not x_mama_session_id or not x_mama_session_id.strip():
        raise HTTPException(
            status_code=400,
            detail="Missing X-MAMA-Session-Id header (chat session).",
        )
    try:
        return validate_session_id(x_mama_session_id)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


def optional_session_id(
    x_mama_session_id: str | None = Header(None, alias="X-MAMA-Session-Id"),
) -> str | None:
    if not x_mama_session_id or not x_mama_session_id.strip():
        return None
    try:
        return validate_session_id(x_mama_session_id)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc