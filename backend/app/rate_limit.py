from collections import defaultdict, deque
import threading
import time
from fastapi import HTTPException, Request, status


class SlidingWindowRateLimiter:
    """Simple in-memory per-IP rate limiter for public endpoints.

    Suitable for a single-process SQLite deployment; keeps zero external dependencies.
    """

    def __init__(self, max_requests: int = 60, window_seconds: int = 60) -> None:
        self.max_requests = max_requests
        self.window_seconds = window_seconds
        self._hits: dict[str, deque[float]] = defaultdict(deque)
        self._lock = threading.Lock()

    def allow(self, key: str, now: float | None = None) -> bool:
        ts = time.monotonic() if now is None else now
        cutoff = ts - self.window_seconds
        with self._lock:
            bucket = self._hits[key]
            while bucket and bucket[0] <= cutoff:
                bucket.popleft()
            if len(bucket) >= self.max_requests:
                return False
            bucket.append(ts)
            return True

    def reset(self) -> None:
        with self._lock:
            self._hits.clear()


public_limiter = SlidingWindowRateLimiter(max_requests=120, window_seconds=60)
session_limiter = SlidingWindowRateLimiter(max_requests=30, window_seconds=60)


def _client_key(request: Request) -> str:
    forwarded = request.headers.get("x-forwarded-for", "").strip()
    if forwarded:
        return forwarded.split(",")[0].strip()
    if request.client and request.client.host:
        return request.client.host
    return "unknown"


def rate_limit_public(request: Request) -> None:
    if not public_limiter.allow(_client_key(request)):
        raise HTTPException(
            status_code=status.HTTP_429_TOO_MANY_REQUESTS,
            detail="Rate limit exceeded. Please try again shortly.",
        )


def rate_limit_session_create(request: Request) -> None:
    if not session_limiter.allow(_client_key(request)):
        raise HTTPException(
            status_code=status.HTTP_429_TOO_MANY_REQUESTS,
            detail="Too many sessions created. Please try again shortly.",
        )
