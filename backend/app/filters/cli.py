"""CLI for Phase 5 modular filters (v1-v4) on a frozen batch.

IMPORTANT: Only tune dedup_threshold on a `dev` batch — never on `eval`.

Examples:
    python -m app.filters.cli run --batch-id 1 --dedup-threshold 0.88
    python -m app.filters.cli run --batch-id 1 --filters grounding,blind_solver
"""

import argparse
import json

from app.config import get_settings
from app.db import SessionLocal, init_db
from app.eval.sample import has_saved_label_sample
from app.filters.dedup import DEFAULT_DEDUP_THRESHOLD
from app.filters.pipeline import ALL_FILTERS, ensure_cumulative_pipeline_versions, run_filters_on_batch
from app.llm import GeminiLLMClient
from app.models import Batch, PipelineVersion


def main() -> None:
    parser = argparse.ArgumentParser(description="QuizLoop filter pipeline CLI")
    sub = parser.add_subparsers(dest="command", required=True)

    p_run = sub.add_parser("run", help="Run filters on a batch and record filter_results")
    p_run.add_argument("--batch-id", type=int, required=True)
    p_run.add_argument("--filters", default=",".join(ALL_FILTERS))
    p_run.add_argument("--dedup-threshold", type=float, default=DEFAULT_DEDUP_THRESHOLD)
    p_run.add_argument("--force", action="store_true", help="Re-run even if filter_results already exist")
    p_run.add_argument(
        "--no-update-status",
        action="store_true",
        help="Record filter_results only without overwriting questions.status",
    )
    args = parser.parse_args()

    init_db()
    settings = get_settings()
    enabled = [f.strip() for f in args.filters.split(",") if f.strip()]
    if any(f in ("grounding", "blind_solver", "quality") for f in enabled) and not settings.solver_model:
        raise ValueError("SOLVER_MODEL is not set in .env.")
    if "dedup" in enabled and not settings.embedding_model:
        raise ValueError("EMBEDDING_MODEL is not set in .env.")

    llm_client = GeminiLLMClient()
    with SessionLocal() as db:
        batch = db.get(Batch, args.batch_id)
        if batch is None:
            raise ValueError(f"Batch {args.batch_id} not found.")
        if batch.purpose == "eval":
            ver = db.get(PipelineVersion, batch.pipeline_version_id)
            if ver is not None and not list(ver.enabled_filters or []):
                if not has_saved_label_sample(batch.id):
                    raise ValueError(
                        f"Refusing to run filters on baseline v0 eval batch #{batch.id} before "
                        "its labelling sample is drawn and saved. Run first:\n"
                        f"  python -m app.eval.sample --batch-id {batch.id} --sample-size 100 --seed 42"
                    )
            ensure_cumulative_pipeline_versions(
                db,
                generation_model=settings.generation_model or "unknown",
                solver_model=settings.solver_model,
                embedding_model=settings.embedding_model,
                dedup_threshold=args.dedup_threshold,
            )
        stats = run_filters_on_batch(
            db,
            args.batch_id,
            enabled_filters=enabled,
            llm_client=llm_client,
            solver_model=settings.solver_model,
            embedding_model=settings.embedding_model,
            dedup_threshold=args.dedup_threshold,
            update_question_status=not args.no_update_status,
            force_rerun=args.force,
        )
    print(json.dumps(stats, indent=2))


if __name__ == "__main__":
    main()
