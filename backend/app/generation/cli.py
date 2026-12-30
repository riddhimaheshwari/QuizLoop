"""CLI for Phase 3 baseline question generation (resumable).

Examples:
    python -m app.generation.cli --topic-set eval --purpose eval --questions-per-topic 4
    python -m app.generation.cli --topic-set dev --purpose dev --questions-per-topic 4
    python -m app.generation.cli --batch-id 1 --topic-set eval  # resume an interrupted run
"""

import argparse
import json

from app.config import get_settings
from app.db import SessionLocal, init_db
from app.generation.runner import run_generation_batch
from app.llm import GeminiLLMClient


def main() -> None:
    parser = argparse.ArgumentParser(description="QuizLoop question generation CLI")
    parser.add_argument("--topic-set", default="eval", choices=["dev", "eval", "live"])
    parser.add_argument("--purpose", default="eval", choices=["dev", "eval", "live"])
    parser.add_argument("--questions-per-topic", type=int, default=4)
    parser.add_argument("--version-name", default="v0_baseline")
    parser.add_argument("--batch-id", type=int, default=None, help="Resume an existing batch")
    parser.add_argument("--label", default=None)
    parser.add_argument("--temperature", type=float, default=0.7)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    init_db()
    settings = get_settings()
    if not settings.generation_model:
        raise ValueError("GENERATION_MODEL is not set in .env. Run list_models first and pick an exact ID.")

    llm_client = GeminiLLMClient()
    with SessionLocal() as db:
        result = run_generation_batch(
            db,
            llm_client=llm_client,
            model=settings.generation_model,
            purpose=args.purpose,
            topic_set=args.topic_set,
            questions_per_topic=args.questions_per_topic,
            version_name=args.version_name,
            batch_id=args.batch_id,
            label=args.label,
            temperature=args.temperature,
            seed=args.seed,
        )
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
