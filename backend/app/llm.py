from dataclasses import dataclass
import json
import os
import random
import re
import time
from typing import Any, Callable, Protocol, TypeVar

from pydantic import BaseModel
from sqlalchemy.orm import Session

from app.config import get_settings
from app.models import LLMCall

T = TypeVar("T", bound=BaseModel)


# Optional USD pricing per 1M tokens. Loaded from env var MODEL_PRICING_JSON if set,
# e.g. '{"gemini-2.5-flash": {"input": 0.30, "output": 2.50}}'.
# Intentionally empty by default so we never invent model prices before models are chosen.
def _load_pricing_table() -> dict[str, dict[str, float]]:
    raw = os.getenv("MODEL_PRICING_JSON", "").strip()
    if not raw:
        return {}
    try:
        data = json.loads(raw)
    except json.JSONDecodeError:
        return {}
    return data if isinstance(data, dict) else {}


def estimate_cost_usd(
    model: str,
    prompt_tokens: int | None,
    completion_tokens: int | None,
    pricing_table: dict[str, dict[str, float]] | None = None,
) -> float | None:
    table = pricing_table if pricing_table is not None else _load_pricing_table()
    entry = table.get(model)
    if not entry:
        return None
    in_rate = entry.get("input")
    out_rate = entry.get("output")
    if in_rate is None and out_rate is None:
        return None
    cost = 0.0
    if prompt_tokens and in_rate is not None:
        cost += (prompt_tokens / 1_000_000) * float(in_rate)
    if completion_tokens and out_rate is not None:
        cost += (completion_tokens / 1_000_000) * float(out_rate)
    return round(cost, 8)


@dataclass
class LLMResult:
    text: str
    parsed: Any | None
    model: str
    prompt_tokens: int | None = None
    completion_tokens: int | None = None
    total_tokens: int | None = None
    latency_ms: int = 0


@dataclass
class EmbedResult:
    embeddings: list[list[float]]
    model: str
    total_tokens: int | None = None
    latency_ms: int = 0


class LLMClient(Protocol):
    def generate_json(
        self,
        prompt: str,
        schema: type[T],
        model: str,
        purpose: str,
        temperature: float = 0.2,
        db: Session | None = None,
        batch_id: int | None = None,
        question_id: int | None = None,
    ) -> LLMResult: ...

    def embed_texts(
        self,
        texts: list[str],
        model: str,
        purpose: str = "embed",
        db: Session | None = None,
        batch_id: int | None = None,
        question_id: int | None = None,
    ) -> EmbedResult: ...


def _is_retryable_error(exc: Exception) -> bool:
    msg = str(exc).lower()
    markers = (
        "429",
        "rate limit",
        "resource_exhausted",
        "quota",
        "503",
        "504",
        "deadline_exceeded",
        "500",
        "unavailable",
        "timeout",
        "timed out",
    )
    return any(m in msg for m in markers)


def _extract_retry_delay_seconds(exc: Exception) -> float | None:
    msg = str(exc)
    m = re.search(r"retry\s+in\s+([0-9]+(?:\.[0-9]+)?)s", msg, re.I)
    if m:
        return float(m.group(1))
    m2 = re.search(r"retryDelay['\"]?\s*:\s*['\"]([0-9]+(?:\.[0-9]+)?)s['\"]", msg)
    if m2:
        return float(m2.group(1))
    return None


def call_with_backoff(
    fn: Callable[[], T],
    max_retries: int = 5,
    base_delay: float = 1.0,
    max_delay: float = 90.0,
    sleep_fn: Callable[[float], None] = time.sleep,
) -> T:
    attempt = 0
    while True:
        try:
            return fn()
        except Exception as exc:
            if attempt >= max_retries or not _is_retryable_error(exc):
                raise
            suggested = _extract_retry_delay_seconds(exc)
            if suggested is not None:
                delay = min(max_delay, suggested + 2.0)
            else:
                delay = min(max_delay, base_delay * (2 ** attempt)) + random.uniform(0, 0.25)
            sleep_fn(delay)
            attempt += 1


def record_llm_call(
    db: Session | None,
    *,
    purpose: str,
    model: str,
    latency_ms: int,
    success: bool,
    prompt_tokens: int | None = None,
    completion_tokens: int | None = None,
    total_tokens: int | None = None,
    error: str | None = None,
    batch_id: int | None = None,
    question_id: int | None = None,
) -> None:
    if db is None:
        return
    call = LLMCall(
        batch_id=batch_id,
        question_id=question_id,
        purpose=purpose,
        model=model,
        prompt_tokens=prompt_tokens,
        completion_tokens=completion_tokens,
        tokens=total_tokens,
        latency_ms=latency_ms,
        estimated_cost_usd=estimate_cost_usd(model, prompt_tokens, completion_tokens),
        success=success,
        error=error[:1000] if error else None,
    )
    db.add(call)
    db.commit()


class GeminiLLMClient:
    """Thin wrapper over the official unified `google-genai` SDK."""

    def __init__(self, api_key: str | None = None, max_retries: int = 5, timeout_ms: int = 30000) -> None:
        key = api_key if api_key is not None else get_settings().gemini_api_key
        if not key:
            raise ValueError("GEMINI_API_KEY is not set in .env.")
        from google import genai  # Lazy import so tests and CLI don't require SDK at import time
        from google.genai import types

        # Pass api_key explicitly so GOOGLE_API_KEY in OS env cannot silently override .env.
        # Set an explicit per-request timeout so one stalled HTTP call can't hang for minutes.
        self._client = genai.Client(
            api_key=key,
            http_options=types.HttpOptions(timeout=timeout_ms),
        )
        self._max_retries = max_retries
        self._min_interval_sec = float(os.getenv("LLM_MIN_INTERVAL_SEC", "0") or 0)
        self._last_call_at = 0.0

    def _pace(self) -> None:
        if self._min_interval_sec <= 0:
            return
        elapsed = time.monotonic() - self._last_call_at
        if self._last_call_at > 0 and elapsed < self._min_interval_sec:
            time.sleep(self._min_interval_sec - elapsed)
        self._last_call_at = time.monotonic()

    def generate_json(
        self,
        prompt: str,
        schema: type[T],
        model: str,
        purpose: str,
        temperature: float = 0.2,
        db: Session | None = None,
        batch_id: int | None = None,
        question_id: int | None = None,
    ) -> LLMResult:
        if not model:
            raise ValueError(f"Model ID is empty for purpose '{purpose}'. Set it in .env.")

        from google.genai import types

        start = time.perf_counter()
        try:
            self._pace()
            response = call_with_backoff(
                lambda: self._client.models.generate_content(
                    model=model,
                    contents=prompt,
                    config=types.GenerateContentConfig(
                        temperature=temperature,
                        response_mime_type="application/json",
                        response_schema=schema,
                    ),
                ),
                max_retries=self._max_retries,
            )
            latency_ms = int((time.perf_counter() - start) * 1000)
            usage = getattr(response, "usage_metadata", None)
            prompt_tokens = getattr(usage, "prompt_token_count", None) if usage else None
            completion_tokens = getattr(usage, "candidates_token_count", None) if usage else None
            total_tokens = getattr(usage, "total_token_count", None) if usage else None
            raw_text = getattr(response, "text", None) or ""
            parsed = getattr(response, "parsed", None)

            record_llm_call(
                db,
                purpose=purpose,
                model=model,
                latency_ms=latency_ms,
                success=True,
                prompt_tokens=prompt_tokens,
                completion_tokens=completion_tokens,
                total_tokens=total_tokens,
                batch_id=batch_id,
                question_id=question_id,
            )
            return LLMResult(
                text=raw_text,
                parsed=parsed,
                model=model,
                prompt_tokens=prompt_tokens,
                completion_tokens=completion_tokens,
                total_tokens=total_tokens,
                latency_ms=latency_ms,
            )
        except Exception as exc:
            latency_ms = int((time.perf_counter() - start) * 1000)
            record_llm_call(
                db,
                purpose=purpose,
                model=model,
                latency_ms=latency_ms,
                success=False,
                error=str(exc),
                batch_id=batch_id,
                question_id=question_id,
            )
            raise

    def embed_texts(
        self,
        texts: list[str],
        model: str,
        purpose: str = "embed",
        db: Session | None = None,
        batch_id: int | None = None,
        question_id: int | None = None,
    ) -> EmbedResult:
        if not model:
            raise ValueError("EMBEDDING_MODEL is not set in .env.")
        if not texts:
            return EmbedResult(embeddings=[], model=model, latency_ms=0)

        start = time.perf_counter()
        try:
            self._pace()
            response = call_with_backoff(
                lambda: self._client.models.embed_content(model=model, contents=texts),
                max_retries=self._max_retries,
            )
            latency_ms = int((time.perf_counter() - start) * 1000)
            vectors = [list(e.values) for e in response.embeddings]
            record_llm_call(
                db,
                purpose=purpose,
                model=model,
                latency_ms=latency_ms,
                success=True,
                batch_id=batch_id,
                question_id=question_id,
            )
            return EmbedResult(embeddings=vectors, model=model, latency_ms=latency_ms)
        except Exception as exc:
            latency_ms = int((time.perf_counter() - start) * 1000)
            record_llm_call(
                db,
                purpose=purpose,
                model=model,
                latency_ms=latency_ms,
                success=False,
                error=str(exc),
                batch_id=batch_id,
                question_id=question_id,
            )
            raise
