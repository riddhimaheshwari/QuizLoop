import hmac
from fastapi import Header, HTTPException, status

from app.config import get_settings

DEFAULT_PLACEHOLDER = "change-me-to-a-long-random-string"


def require_admin(
    x_admin_token: str | None = Header(default=None),
    authorization: str | None = Header(default=None),
) -> None:
    """Protect admin endpoints using ADMIN_TOKEN.

    Accepts either `X-Admin-Token: <token>` or `Authorization: Bearer <token>`.
    """
    expected = get_settings().admin_token
    if not expected or expected == DEFAULT_PLACEHOLDER:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="ADMIN_TOKEN is not configured on the server.",
        )

    provided = x_admin_token
    if not provided and authorization:
        parts = authorization.split(" ", 1)
        if len(parts) == 2 and parts[0].lower() == "bearer":
            provided = parts[1].strip()

    if not provided or not hmac.compare_digest(provided, expected):
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Missing or invalid admin token.",
        )
