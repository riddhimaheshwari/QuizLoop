from typing import Any

from sqlalchemy import select
from sqlalchemy.orm import Session

from app.config import get_settings
from app.filters.blind_solver import check_blind_solver
from app.filters.dedup import DEFAULT_DEDUP_THRESHOLD, check_dedup
from app.filters.grounding import FilterOutcome, check_grounding
from app.filters.quality import check_quality
from app.generation.runner import get_or_create_pipeline_version
from app.generation.validator import load_prompt
from app.llm import LLMClient
from app.models import Batch, FilterResult, Question, Topic

ALL_FILTERS = ("grounding", "blind_solver", "dedup", "quality")

CUMULATIVE_VERSIONS: list[tuple[str, list[str]]] = [
    ("v1_grounding", ["grounding"]),
    ("v2_blind_solver", ["grounding", "blind_solver"]),
    ("v3_dedup", ["grounding", "blind_solver", "dedup"]),
    ("v4_quality", ["grounding", "blind_solver", "dedup", "quality"]),
]


def _save_filter_result(db: Session, question_id: int, outcome: FilterOutcome) -> None:
    existing = db.scalar(
        select(FilterResult).where(
            FilterResult.question_id == question_id,
            FilterResult.filter_name == outcome.filter_name,
        )
    )
    if existing is not None:
        existing.passed = outcome.passed
        existing.reason = outcome.reason
        existing.raw_response = outcome.raw_response
        existing.latency_ms = outcome.latency_ms
    else:
        db.add(
            FilterResult(
                question_id=question_id,
                filter_name=outcome.filter_name,
                passed=outcome.passed,
                reason=outcome.reason,
                raw_response=outcome.raw_response,
                latency_ms=outcome.latency_ms,
            )
        )
    db.commit()


def ensure_cumulative_pipeline_versions(
    db: Session,
    *,
    generation_model: str,
    solver_model: str,
    embedding_model: str,
    dedup_threshold: float = DEFAULT_DEDUP_THRESHOLD,
) -> None:
    """Register v1-v4 cumulative pipeline versions so reports can compare them on the same v0 pool."""
    prompts_dir = get_settings().prompts_dir
    _, gen_hash = load_prompt(prompts_dir / "v0_generate.txt")
    for name, filters in CUMULATIVE_VERSIONS:
        get_or_create_pipeline_version(
            db,
            name=name,
            prompt_hash=gen_hash,
            models={
                "generation": generation_model,
                "solver": solver_model,
                "embedding": embedding_model,
            },
            enabled_filters=filters,
            settings={"dedup_threshold": dedup_threshold} if "dedup" in filters else {},
        )


def run_filters_on_batch(
    db: Session,
    batch_id: int,
    *,
    enabled_filters: list[str] | tuple[str, ...] = ALL_FILTERS,
    llm_client: LLMClient,
    solver_model: str,
    embedding_model: str,
    dedup_threshold: float = DEFAULT_DEDUP_THRESHOLD,
    update_question_status: bool = True,
    force_rerun: bool = False,
) -> dict[str, Any]:
    """Run selected filters on every question in a batch, saving every FilterResult.

    Runs ALL enabled filters on every question (rather than short-circuiting) so we can
    measure each filter's standalone and cumulative precision/recall on the frozen pool.
    """
    batch = db.get(Batch, batch_id)
    if batch is None:
        raise ValueError(f"Batch {batch_id} not found.")

    rows = db.execute(
        select(Question, Topic)
        .join(Topic, Question.topic_id == Topic.id)
        .where(Question.batch_id == batch_id)
        .order_by(Question.id.asc())
    ).all()

    accepted_vectors: list[tuple[int, list[float]]] = []
    stats: dict[str, Any] = {
        "batch_id": batch_id,
        "total": len(rows),
        "accepted": 0,
        "rejected": 0,
        "by_filter": {f: {"passed": 0, "failed": 0} for f in enabled_filters},
    }

    for q, topic in rows:
        existing_rows = {
            fr.filter_name: fr
            for fr in db.scalars(select(FilterResult).where(FilterResult.question_id == q.id)).all()
        }
        first_failure: str | None = None

        for fname in enabled_filters:
            if fname in existing_rows and not force_rerun:
                passed = existing_rows[fname].passed
                if fname == "dedup" and passed and q.embedding:
                    accepted_vectors.append((q.id, list(q.embedding)))
            else:
                if fname == "grounding":
                    outcome = check_grounding(q, topic, llm_client=llm_client, model=solver_model, db=db)
                elif fname == "blind_solver":
                    outcome = check_blind_solver(q, topic, llm_client=llm_client, model=solver_model, db=db)
                elif fname == "dedup":
                    outcome, vec = check_dedup(
                        q,
                        accepted_vectors=accepted_vectors,
                        threshold=dedup_threshold,
                        llm_client=llm_client,
                        model=embedding_model,
                        db=db,
                    )
                    if outcome.passed:
                        accepted_vectors.append((q.id, vec))
                elif fname == "quality":
                    outcome = check_quality(q, llm_client=llm_client, model=solver_model, db=db)
                else:
                    raise ValueError(f"Unknown filter: {fname}")
                _save_filter_result(db, q.id, outcome)
                passed = outcome.passed

            stats["by_filter"][fname]["passed" if passed else "failed"] += 1
            if not passed and first_failure is None:
                first_failure = fname

        if first_failure is None:
            stats["accepted"] += 1
            if update_question_status:
                q.status = "accepted"
                q.rejection_filter = None
        else:
            stats["rejected"] += 1
            if update_question_status:
                q.status = "rejected"
                q.rejection_filter = first_failure
        if update_question_status:
            db.commit()

    return stats
