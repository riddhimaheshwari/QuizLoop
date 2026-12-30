"""Generate the next live round weighted by bandit-arm answer rates, then run all filters.

Gives higher-reward categories more questions while guaranteeing a minimum share
for every category. Never touches eval or dev topic sets.

Usage (from backend/):
    .venv/Scripts/python.exe -m app.bandit.next_round --total-questions 40 --min-share 0.08
    .venv/Scripts/python.exe -m app.bandit.next_round --total-questions 40 --min-share 0.08 --freeze
"""

import argparse
import json
import math
from pathlib import Path
import random
from typing import Any

from sqlalchemy import func, select
from sqlalchemy.orm import Session

from app.bandit.routes import freeze_live_batch
from app.bandit.thompson import CategoryPosterior, compute_category_posteriors
from app.config import get_settings
from app.db import SessionLocal, init_db
from app.filters.dedup import DEFAULT_DEDUP_THRESHOLD
from app.filters.pipeline import ALL_FILTERS, run_filters_on_batch
from app.generation.runner import generate_single_question, get_or_create_pipeline_version
from app.generation.validator import load_prompt
from app.llm import GeminiLLMClient, LLMClient
from app.models import Batch, Question, Topic
from app.topics.service import effective_topic_status


def allocate_category_counts(
    categories: list[str],
    posteriors: dict[str, CategoryPosterior],
    *,
    total_questions: int,
    min_share: float = 0.08,
    min_per_category: int | None = None,
) -> dict[str, int]:
    """Allocate `total_questions` across `categories` proportional to bandit-arm mean answer rate.

    Every category is guaranteed a minimum count (`min_per_category`, or `max(1, floor(total * min_share))`,
    clamped so the minimum counts fit within `total_questions`). Remaining slots are distributed
    using the largest-remainder method weighted by each category's posterior mean reward.
    """
    unique_cats = list(dict.fromkeys(categories))
    if not unique_cats:
        raise ValueError("No categories available for allocation.")
    if total_questions < len(unique_cats):
        raise ValueError(
            f"total_questions ({total_questions}) must be at least the number of categories ({len(unique_cats)})."
        )

    raw_floor = (
        min_per_category
        if min_per_category is not None
        else max(1, math.floor(total_questions * min_share))
    )
    floor_count = max(1, min(raw_floor, total_questions // len(unique_cats)))
    allocations = {cat: floor_count for cat in unique_cats}
    remaining = total_questions - (floor_count * len(unique_cats))
    if remaining == 0:
        return allocations

    weights = {
        cat: max(1e-6, (posteriors.get(cat) or CategoryPosterior(category=cat)).mean)
        for cat in unique_cats
    }
    weight_sum = sum(weights.values())
    raw_shares = {cat: (weights[cat] / weight_sum) * remaining for cat in unique_cats}
    whole_shares = {cat: math.floor(raw_shares[cat]) for cat in unique_cats}
    for cat, extra in whole_shares.items():
        allocations[cat] += extra

    leftover = remaining - sum(whole_shares.values())
    # Largest remainder first; tie-break by higher mean reward then name for determinism.
    ranked = sorted(
        unique_cats,
        key=lambda c: (raw_shares[c] - whole_shares[c], weights[c], c),
        reverse=True,
    )
    for cat in ranked[:leftover]:
        allocations[cat] += 1

    return allocations


def generate_next_live_round(
    db: Session,
    *,
    llm_client: LLMClient,
    generation_model: str,
    solver_model: str,
    embedding_model: str,
    total_questions: int = 40,
    min_share: float = 0.08,
    min_per_category: int | None = None,
    topic_set: str = "live",
    dedup_threshold: float = DEFAULT_DEDUP_THRESHOLD,
    enabled_filters: tuple[str, ...] = ALL_FILTERS,
    prompt_path: Path | None = None,
    temperature: float = 0.7,
    seed: int = 42,
    freeze: bool = False,
) -> dict[str, Any]:
    """Generate a bandit-weighted live round batch and run the same modular filters on it."""
    if topic_set in ("eval", "dev"):
        raise ValueError(
            f"Refusing to generate a live round from '{topic_set}' topics. Use 'live' topics."
        )

    all_topics = list(
        db.scalars(
            select(Topic).where(Topic.topic_set == topic_set).order_by(Topic.id.asc())
        ).all()
    )
    accepted_topics = [t for t in all_topics if effective_topic_status(t) == "accepted"]
    if not accepted_topics:
        raise ValueError(f"No accepted topics found in topic_set='{topic_set}'.")

    topics_by_cat: dict[str, list[Topic]] = {}
    for topic in accepted_topics:
        topics_by_cat.setdefault(topic.category, []).append(topic)

    categories = sorted(topics_by_cat.keys())
    posteriors = compute_category_posteriors(
        db,
        available_categories=categories,
        include_demo=False,
    )
    allocations = allocate_category_counts(
        categories,
        posteriors,
        total_questions=total_questions,
        min_share=min_share,
        min_per_category=min_per_category,
    )

    p_path = prompt_path or (get_settings().prompts_dir / "v0_generate.txt")
    template, prompt_hash = load_prompt(p_path)
    version = get_or_create_pipeline_version(
        db,
        name="v4_quality",
        prompt_hash=prompt_hash,
        models={
            "generation": generation_model,
            "solver": solver_model,
            "embedding": embedding_model,
        },
        enabled_filters=list(enabled_filters),
        settings={"dedup_threshold": dedup_threshold},
    )

    max_round = db.scalar(select(func.max(Batch.round_number)))
    next_round_num = (max_round or 0) + 1

    batch = Batch(
        pipeline_version_id=version.id,
        purpose="live",
        round_number=next_round_num,
        label=f"Live round {next_round_num} (bandit-weighted)",
        is_frozen=False,
    )
    db.add(batch)
    db.commit()
    db.refresh(batch)

    rng = random.Random(seed)
    existing_by_topic: dict[int, list[str]] = {}
    generated = 0
    validation_failures = 0

    for cat in categories:
        cat_topics = list(topics_by_cat[cat])
        rng.shuffle(cat_topics)
        target = allocations[cat]
        for idx in range(target):
            topic = cat_topics[idx % len(cat_topics)]
            existing = existing_by_topic.setdefault(topic.id, [])
            q, fails = generate_single_question(
                topic=topic,
                prompt_template=template,
                llm_client=llm_client,
                model=generation_model,
                db=db,
                batch_id=batch.id,
                existing_questions=existing,
                temperature=temperature,
                rng=rng,
            )
            validation_failures += fails
            if fails:
                batch.generation_failures += fails
                db.commit()
            if q is not None:
                generated += 1
                existing.append(q.text)

    filter_stats = run_filters_on_batch(
        db,
        batch.id,
        enabled_filters=list(enabled_filters),
        llm_client=llm_client,
        solver_model=solver_model,
        embedding_model=embedding_model,
        dedup_threshold=dedup_threshold,
        update_question_status=True,
    )

    if freeze:
        batch = freeze_live_batch(db, batch.id, round_number=next_round_num)

    return {
        "batch_id": batch.id,
        "round_number": batch.round_number,
        "is_frozen": batch.is_frozen,
        "allocations": allocations,
        "posterior_means": {
            cat: round((posteriors.get(cat) or CategoryPosterior(category=cat)).mean, 4)
            for cat in categories
        },
        "generated": generated,
        "validation_failures": validation_failures,
        "filter_stats": filter_stats,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate next bandit-weighted live round and filter it")
    parser.add_argument("--total-questions", type=int, default=40)
    parser.add_argument("--min-share", type=float, default=0.08)
    parser.add_argument("--min-per-category", type=int, default=None)
    parser.add_argument("--topic-set", default="live")
    parser.add_argument("--dedup-threshold", type=float, default=DEFAULT_DEDUP_THRESHOLD)
    parser.add_argument("--temperature", type=float, default=0.7)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--freeze", action="store_true", help="Freeze the round immediately after filtering")
    args = parser.parse_args()

    init_db()
    settings = get_settings()
    if not (settings.generation_model and settings.solver_model and settings.embedding_model):
        raise ValueError("Set GENERATION_MODEL, SOLVER_MODEL, and EMBEDDING_MODEL in .env.")

    llm_client = GeminiLLMClient()
    with SessionLocal() as db:
        result = generate_next_live_round(
            db,
            llm_client=llm_client,
            generation_model=settings.generation_model,
            solver_model=settings.solver_model,
            embedding_model=settings.embedding_model,
            total_questions=args.total_questions,
            min_share=args.min_share,
            min_per_category=args.min_per_category,
            topic_set=args.topic_set,
            dedup_threshold=args.dedup_threshold,
            temperature=args.temperature,
            seed=args.seed,
            freeze=args.freeze,
        )
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
