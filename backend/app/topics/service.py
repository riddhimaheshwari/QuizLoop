from datetime import date
import json
from pathlib import Path
import random
from typing import Any, Literal

from pydantic import BaseModel, Field
from sqlalchemy import select
from sqlalchemy.orm import Session

from app.config import get_settings
from app.llm import LLMClient
from app.models import Topic
from app.topics.fetcher import WikimediaFetcher
from app.topics.rules import (
    VALID_CATEGORIES,
    check_summary_rules,
    classify_category_rules,
    is_excluded_title,
)

CategoryLiteral = Literal[
    "sport",
    "film_and_tv",
    "music",
    "science_and_tech",
    "history",
    "geography",
    "other",
]


class TopicTriageResult(BaseModel):
    safe: bool = Field(description="True if suitable for general family-friendly trivia.")
    rejection_reason: str = Field(default="", description="Short reason when safe is false.")
    category: CategoryLiteral = Field(description="One of the 7 allowed categories.")


def _load_triage_cache(cache_dir: Path) -> dict[str, dict[str, Any]]:
    path = cache_dir / "topic_triage_cache.json"
    if not path.exists():
        return {}
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else {}
    except (json.JSONDecodeError, OSError):
        return {}


def _save_triage_cache(cache_dir: Path, cache: dict[str, dict[str, Any]]) -> None:
    cache_dir.mkdir(parents=True, exist_ok=True)
    path = cache_dir / "topic_triage_cache.json"
    path.write_text(json.dumps(cache, ensure_ascii=False, indent=2), encoding="utf-8")


def run_llm_triage(
    *,
    title: str,
    short_description: str,
    source_text: str,
    llm_client: LLMClient,
    model: str,
    db: Session,
    cache_dir: Path | None = None,
) -> TopicTriageResult:
    """Cached LLM safety + category triage run only on topics that pass deterministic rules."""
    target_cache_dir = cache_dir or (get_settings().data_dir / "http_cache")
    cache = _load_triage_cache(target_cache_dir)
    cache_key = f"{model}::{title}"
    if cache_key in cache:
        return TopicTriageResult.model_validate(cache[cache_key])

    prompt_path = get_settings().prompts_dir / "topic_safety_category.txt"
    template = prompt_path.read_text(encoding="utf-8")
    prompt = template.format(
        title=title,
        short_description=short_description,
        source_text=source_text,
    )
    res = llm_client.generate_json(
        prompt=prompt,
        schema=TopicTriageResult,
        model=model,
        purpose="topic_triage",
        temperature=0.0,
        db=db,
    )
    triage = (
        res.parsed
        if isinstance(res.parsed, TopicTriageResult)
        else TopicTriageResult.model_validate_json(res.text)
    )
    cache[cache_key] = triage.model_dump()
    _save_triage_cache(target_cache_dir, cache)
    return triage


def effective_topic_status(topic: Topic) -> str:
    """Human override takes precedence over automated status."""
    return topic.override_status or topic.status


def ingest_topics(
    db: Session,
    fetcher: WikimediaFetcher,
    *,
    limit: int = 150,
    start_date: date | None = None,
    llm_client: LLMClient | None = None,
    triage_model: str | None = None,
    cache_dir: Path | None = None,
) -> dict[str, Any]:
    """Discover trending Wikipedia articles, filter (rules first, then optional cached LLM), store snapshots."""
    source_date, articles = fetcher.fetch_top_pages(start_date=start_date)
    stats = {"source_date": source_date, "seen": 0, "inserted": 0, "accepted": 0, "rejected": 0, "skipped_existing": 0}

    for entry in articles[:limit]:
        raw_title = str(entry.get("article", "")).strip()
        views = int(entry.get("views", 0)) if entry.get("views") is not None else None
        if not raw_title:
            continue
        stats["seen"] += 1

        display_title = raw_title.replace("_", " ")
        existing = db.scalar(select(Topic).where(Topic.title == display_title))
        if existing is not None:
            stats["skipped_existing"] += 1
            continue

        title_reject = is_excluded_title(raw_title)
        if title_reject is not None:
            topic = Topic(
                title=display_title,
                category="other",
                source_text="",
                source_url=f"https://en.wikipedia.org/wiki/{raw_title}",
                source_date=source_date,
                pageviews=views,
                status="rejected",
                rejection_reason=title_reject,
            )
            db.add(topic)
            db.commit()
            stats["inserted"] += 1
            stats["rejected"] += 1
            continue

        summary = fetcher.fetch_summary(raw_title)
        if not summary:
            continue

        canonical_title = (summary.get("title") or display_title).strip()
        existing_canonical = db.scalar(select(Topic).where(Topic.title == canonical_title))
        if existing_canonical is not None:
            stats["skipped_existing"] += 1
            continue

        extract = (summary.get("extract") or "").strip()
        description = (summary.get("description") or "").strip()
        source_url = (
            summary.get("content_urls", {}).get("desktop", {}).get("page")
            or f"https://en.wikipedia.org/wiki/{raw_title}"
        )

        reject_reason = check_summary_rules(summary)
        category = classify_category_rules(canonical_title, description, extract)
        status = "rejected" if reject_reason else "accepted"

        if status == "accepted" and llm_client is not None and triage_model:
            triage = run_llm_triage(
                title=canonical_title,
                short_description=description,
                source_text=extract,
                llm_client=llm_client,
                model=triage_model,
                db=db,
                cache_dir=cache_dir,
            )
            if triage.category in VALID_CATEGORIES:
                category = triage.category
            if not triage.safe:
                status = "rejected"
                reject_reason = f"llm_safety:{triage.rejection_reason or 'unsafe'}"

        topic = Topic(
            title=canonical_title,
            category=category,
            source_text=extract,
            source_url=source_url,
            short_description=description or None,
            source_date=source_date,
            pageviews=views,
            status=status,
            rejection_reason=reject_reason,
        )
        db.add(topic)
        db.commit()
        stats["inserted"] += 1
        stats["accepted" if status == "accepted" else "rejected"] += 1

    return stats


def override_topic_status(
    db: Session,
    topic_id: int,
    new_status: Literal["accepted", "rejected"],
    note: str | None = None,
) -> Topic | None:
    topic = db.get(Topic, topic_id)
    if topic is None:
        return None
    topic.override_status = new_status
    topic.override_note = note
    db.commit()
    db.refresh(topic)
    return topic


def assign_topic_sets(
    db: Session,
    *,
    eval_count: int = 50,
    dev_count: int = 20,
    live_count: int = 0,
    seed: int = 42,
) -> dict[str, int]:
    """Assign accepted, unassigned topics to frozen `eval`, `dev`, and optional `live` sets with zero overlap."""
    all_topics = list(db.scalars(select(Topic).order_by(Topic.id)).all())
    accepted = [t for t in all_topics if effective_topic_status(t) == "accepted"]

    current_eval = [t for t in accepted if t.topic_set == "eval"]
    current_dev = [t for t in accepted if t.topic_set == "dev"]
    current_live = [t for t in accepted if t.topic_set == "live"]
    pool = [t for t in accepted if t.topic_set is None]

    rng = random.Random(seed)
    rng.shuffle(pool)

    need_eval = max(0, eval_count - len(current_eval))
    need_dev = max(0, dev_count - len(current_dev))
    need_live = max(0, live_count - len(current_live))

    for topic in pool[:need_eval]:
        topic.topic_set = "eval"
        current_eval.append(topic)

    remaining = pool[need_eval:]
    for topic in remaining[:need_dev]:
        topic.topic_set = "dev"
        current_dev.append(topic)

    remaining_after_dev = remaining[need_dev:]
    for topic in remaining_after_dev[:need_live]:
        topic.topic_set = "live"
        current_live.append(topic)

    db.commit()
    return {
        "eval_total": len(current_eval),
        "dev_total": len(current_dev),
        "live_total": len(current_live),
        "remaining_unassigned": max(0, len(remaining_after_dev) - need_live),
    }


def assign_live_topics(
    db: Session,
    *,
    count: int | None = None,
    seed: int = 42,
) -> dict[str, int]:
    """Assign accepted, unassigned topics to `topic_set='live'`. Never touches eval or dev."""
    all_topics = list(db.scalars(select(Topic).order_by(Topic.id)).all())
    accepted = [t for t in all_topics if effective_topic_status(t) == "accepted"]

    current_live = [t for t in accepted if t.topic_set == "live"]
    pool = [t for t in accepted if t.topic_set is None]

    rng = random.Random(seed)
    rng.shuffle(pool)

    chosen = pool if count is None else pool[: max(0, count)]
    for topic in chosen:
        topic.topic_set = "live"
        current_live.append(topic)

    db.commit()
    return {
        "newly_assigned_live": len(chosen),
        "live_total": len(current_live),
        "remaining_unassigned": max(0, len(pool) - len(chosen)),
    }
