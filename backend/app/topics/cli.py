"""CLI for Phase 2 topic discovery and dev/eval set freezing.

Examples:
    python -m app.topics.cli fetch --limit 150
    python -m app.topics.cli fetch --limit 150 --use-llm
    python -m app.topics.cli assign-sets --eval-count 50 --dev-count 20 --seed 42
    python -m app.topics.cli assign-live --seed 42
    python -m app.topics.cli assign-live --count 30 --seed 42
"""

import argparse
import json

from app.config import get_settings
from app.db import SessionLocal, init_db
from app.llm import GeminiLLMClient
from app.topics.fetcher import WikimediaFetcher
from app.topics.service import assign_live_topics, assign_topic_sets, ingest_topics


def main() -> None:
    parser = argparse.ArgumentParser(description="QuizLoop topic pipeline CLI")
    sub = parser.add_subparsers(dest="command", required=True)

    p_fetch = sub.add_parser("fetch", help="Fetch trending Wikipedia topics and store snapshots")
    p_fetch.add_argument("--limit", type=int, default=150)
    p_fetch.add_argument("--use-llm", action="store_true", help="Run cached Gemini safety/category triage")

    p_assign = sub.add_parser("assign-sets", help="Freeze non-overlapping eval, dev, and optional live topic sets")
    p_assign.add_argument("--eval-count", type=int, default=50)
    p_assign.add_argument("--dev-count", type=int, default=20)
    p_assign.add_argument("--live-count", type=int, default=0)
    p_assign.add_argument("--seed", type=int, default=42)

    p_live = sub.add_parser("assign-live", help="Assign accepted unassigned topics to topic_set='live' (never overlaps eval/dev)")
    p_live.add_argument("--count", type=int, default=None, help="Max topics to assign (default: all unassigned accepted)")
    p_live.add_argument("--seed", type=int, default=42)

    args = parser.parse_args()
    init_db()
    settings = get_settings()

    with SessionLocal() as db:
        if args.command == "fetch":
            llm_client = None
            triage_model = None
            if args.use_llm:
                llm_client = GeminiLLMClient()
                triage_model = settings.generation_model or settings.solver_model
                if not triage_model:
                    raise ValueError("Set GENERATION_MODEL or SOLVER_MODEL in .env to use --use-llm.")
            with WikimediaFetcher() as fetcher:
                stats = ingest_topics(
                    db,
                    fetcher,
                    limit=args.limit,
                    llm_client=llm_client,
                    triage_model=triage_model,
                )
            print(json.dumps(stats, indent=2))
        elif args.command == "assign-sets":
            result = assign_topic_sets(
                db,
                eval_count=args.eval_count,
                dev_count=args.dev_count,
                live_count=args.live_count,
                seed=args.seed,
            )
            print(json.dumps(result, indent=2))
        elif args.command == "assign-live":
            result = assign_live_topics(
                db,
                count=args.count,
                seed=args.seed,
            )
            print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
