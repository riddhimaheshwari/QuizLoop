"""Draw and lock the blind labelling sample from the baseline v0 eval batch BEFORE filters run.

Usage (from backend/):
    .venv/Scripts/python.exe -m app.eval.sample --sample-size 100 --seed 42
    .venv/Scripts/python.exe -m app.eval.sample --batch-id 1 --sample-size 100 --seed 42
"""

import argparse
import json
from pathlib import Path
import random

from sqlalchemy import select
from sqlalchemy.orm import Session

from app.config import get_settings
from app.db import SessionLocal, init_db
from app.eval.metrics import draw_fixed_sample, find_baseline_eval_batch
from app.models import Batch, FilterResult, PipelineVersion, Question


def sample_cache_path(batch_id: int, sample_size: int, seed: int) -> Path:
    return get_settings().data_dir / f"label_sample_batch_{batch_id}_n{sample_size}_s{seed}.json"


def has_saved_label_sample(batch_id: int) -> bool:
    """Return True if any saved labelling sample already exists for this batch."""
    data_dir = get_settings().data_dir
    if not data_dir.exists():
        return False
    return any(data_dir.glob(f"label_sample_batch_{batch_id}_*.json"))


def resolve_v0_eval_batch(db: Session, *, batch_id: int | None = None) -> Batch:
    """Return the single baseline v0 eval batch, rejecting dev/live/filtered batches."""
    if batch_id is not None:
        batch = db.get(Batch, batch_id)
        if batch is None:
            raise ValueError(f"Batch #{batch_id} not found.")
        if batch.purpose != "eval":
            raise ValueError(
                f"Labelling sample must come from an eval batch, not '{batch.purpose}' (batch #{batch_id})."
            )
        ver = db.get(PipelineVersion, batch.pipeline_version_id)
        if ver is None or list(ver.enabled_filters or []):
            raise ValueError(
                f"Labelling sample must come from a baseline v0 batch with no enabled filters (batch #{batch_id})."
            )
        return batch

    batch = find_baseline_eval_batch(db)
    if batch is None:
        raise ValueError("No non-demo baseline v0 eval batch found.")
    return batch


def draw_and_save_label_sample(
    db: Session,
    *,
    batch_id: int | None = None,
    sample_size: int = 100,
    seed: int = 42,
    allow_after_filters: bool = False,
) -> tuple[Batch, list[int], Path]:
    """Load the saved sample for the v0 eval batch, or draw & save it BEFORE filters run."""
    batch = resolve_v0_eval_batch(db, batch_id=batch_id)
    cache_path = sample_cache_path(batch.id, sample_size, seed)
    if cache_path.exists():
        ids = json.loads(cache_path.read_text(encoding="utf-8"))
        if isinstance(ids, list) and all(isinstance(i, int) for i in ids):
            return batch, ids, cache_path

    # Guard: refuse to draw a brand-new sample if filters have already run on this batch.
    if not allow_after_filters:
        existing_filter_hit = db.scalar(
            select(FilterResult.id)
            .join(Question, FilterResult.question_id == Question.id)
            .where(Question.batch_id == batch.id)
        )
        if existing_filter_hit is not None:
            raise ValueError(
                f"Refusing to draw a new labelling sample for batch #{batch.id}: "
                "filters have already run on it. Draw the sample before running filters."
            )

    all_ids = list(
        db.scalars(
            select(Question.id)
            .where(Question.batch_id == batch.id, Question.is_demo.is_(False))
            .order_by(Question.id.asc())
        ).all()
    )
    sampled = draw_fixed_sample(all_ids, sample_size=sample_size, seed=seed)
    random.Random(seed + 1).shuffle(sampled)

    cache_path.parent.mkdir(parents=True, exist_ok=True)
    cache_path.write_text(json.dumps(sampled), encoding="utf-8")
    return batch, sampled, cache_path


def main() -> None:
    parser = argparse.ArgumentParser(description="Draw fixed-seed blind labelling sample from v0 eval batch")
    parser.add_argument("--batch-id", type=int, default=None)
    parser.add_argument("--sample-size", type=int, default=100)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    init_db()
    with SessionLocal() as db:
        batch, ids, path = draw_and_save_label_sample(
            db,
            batch_id=args.batch_id,
            sample_size=args.sample_size,
            seed=args.seed,
        )
    print(f"Saved {len(ids)} question IDs from v0 eval batch #{batch.id} to {path}")


if __name__ == "__main__":
    main()
