from datetime import date, datetime, timedelta, timezone
import hashlib
import json
from pathlib import Path
from typing import Any
from urllib.parse import quote

import httpx

from app.config import get_settings

TOP_PAGEVIEWS_URL = (
    "https://wikimedia.org/api/rest_v1/metrics/pageviews/top/"
    "en.wikipedia/all-access/{yyyy}/{mm}/{dd}"
)
SUMMARY_URL = "https://en.wikipedia.org/api/rest_v1/page/summary/{title}"


def build_user_agent(contact_email: str | None = None) -> str:
    email = (contact_email or get_settings().contact_email or "").strip()
    if not email or email == "you@example.com":
        raise ValueError(
            "CONTACT_EMAIL is not configured in .env. Wikimedia requires a real contact email in User-Agent."
        )
    return f"QuizLoop/0.1 (mailto:{email}) httpx/{httpx.__version__}"


def _cache_file(cache_dir: Path, namespace: str, key: str) -> Path:
    digest = hashlib.sha256(key.encode("utf-8")).hexdigest()[:24]
    target_dir = cache_dir / namespace
    target_dir.mkdir(parents=True, exist_ok=True)
    return target_dir / f"{digest}.json"


def _read_cache(path: Path) -> Any | None:
    if not path.exists():
        return None
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (json.JSONDecodeError, OSError):
        return None


def _write_cache(path: Path, payload: Any) -> None:
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")


class WikimediaFetcher:
    """Fetches top English Wikipedia pages and article summaries with local JSON caching."""

    def __init__(
        self,
        *,
        contact_email: str | None = None,
        cache_dir: Path | None = None,
        client: httpx.Client | None = None,
        timeout: float = 15.0,
    ) -> None:
        self.user_agent = build_user_agent(contact_email)
        self.cache_dir = cache_dir or (get_settings().data_dir / "http_cache")
        self._owns_client = client is None
        self._client = client or httpx.Client(
            timeout=timeout,
            headers={"User-Agent": self.user_agent, "Accept": "application/json"},
            follow_redirects=True,
        )

    def close(self) -> None:
        if self._owns_client:
            self._client.close()

    def __enter__(self) -> "WikimediaFetcher":
        return self

    def __exit__(self, *args: object) -> None:
        self.close()

    def fetch_top_pages(
        self,
        start_date: date | None = None,
        max_days_back: int = 7,
    ) -> tuple[str, list[dict[str, Any]]]:
        """Return (YYYY-MM-DD, articles) for the most recent day that has top-pageviews data."""
        anchor = start_date or (datetime.now(timezone.utc).date() - timedelta(days=1))
        for offset in range(max_days_back):
            candidate = anchor - timedelta(days=offset)
            date_str = candidate.isoformat()
            cache_path = _cache_file(self.cache_dir, "top_pageviews", date_str)
            cached = _read_cache(cache_path)
            if cached is not None:
                items = cached.get("items") or []
                if items:
                    return date_str, items[0].get("articles") or []

            url = TOP_PAGEVIEWS_URL.format(
                yyyy=f"{candidate.year:04d}",
                mm=f"{candidate.month:02d}",
                dd=f"{candidate.day:02d}",
            )
            resp = self._client.get(url, headers={"User-Agent": self.user_agent})
            if resp.status_code == 404:
                continue
            resp.raise_for_status()
            data = resp.json()
            items = data.get("items") or []
            if items and items[0].get("articles"):
                _write_cache(cache_path, data)
                return date_str, items[0]["articles"]

        raise RuntimeError(
            f"No Wikimedia top-pageviews data found within {max_days_back} days of {anchor.isoformat()}."
        )

    def fetch_summary(self, title: str) -> dict[str, Any] | None:
        """Fetch and cache the Wikipedia REST summary for a single article title."""
        normalized = title.strip().replace(" ", "_")
        cache_path = _cache_file(self.cache_dir, "summaries", normalized)
        cached = _read_cache(cache_path)
        if cached is not None:
            return cached

        url = SUMMARY_URL.format(title=quote(normalized, safe=""))
        resp = self._client.get(url, headers={"User-Agent": self.user_agent})
        if resp.status_code == 404:
            return None
        resp.raise_for_status()
        data = resp.json()
        _write_cache(cache_path, data)
        return data
