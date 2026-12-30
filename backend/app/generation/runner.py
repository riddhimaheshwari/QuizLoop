from pathlib import Path
import random
from typing import Any

from pydantic import ValidationError
from sqlalchemy import select
from sqlalchemy.orm import Session

from app.config import get_settings
from app.generation.validator import GeneratedQuestionSchema, load_prompt, shuffle_options
from app.llm import LLMClient
from app.models import Batch, PipelineVersion, Question, Topic
from app.topics.service import effective_topic_status


def get_or_create_pipeline_version(
    db: Session,
    *,
    name: str,
    prompt_hash: str,
    models: dict[str, Any],
    enabled_filters: list[str],
    settings: dict[str, Any] | None = None,
) -> PipelineVersion:
    existing = db.scalar(select(PipelineVersion).where(PipelineVersion.name == name))
    if existing is not None:
        return existing
    version = PipelineVersion(
        name=name,
        prompt_hash=prompt_hash,
        models=models,
        enabled_filters=enabled_filters,
        settings=settings or {},
    )
    db.add(version)
    db.commit()
    db.refresh(version)
    return version


def generate_single_question(
    *,
    topic: Topic,
    prompt_template: str,
    llm_client: LLMClient,
    model: str,
    db: Session,
    batch_id: int,
    existing_questions: list[str],
    max_validation_retries: int = 2,
    temperature: float = 0.7,
    rng: random.Random | None = None,
) -> tuple[Question | None, int]:
    """Generate and validate one question with at most 2 retries on invalid output.

    Returns (Question or None, invalid_attempt_count).
    """
    existing_hint = ""
    if existing_questions:
        bullets = "\n".join(f"- {q}" for q in existing_questions)
        existing_hint = (
            "Avoid repeating these questions already written for this topic:\n" + bullets
        )

    prompt = prompt_template.format(
        title=topic.title,
        source_text=topic.source_text,
        existing_hint=existing_hint,
    )

    failures = 0
    for attempt in range(max_validation_retries + 1):
        res = llm_client.generate_json(
            prompt=prompt,
            schema=GeneratedQuestionSchema,
            model=model,
            purpose="generate",
            temperature=temperature,
            db=db,
            batch_id=batch_id,
        )
        try:
            if isinstance(res.parsed, GeneratedQuestionSchema):
                candidate = res.parsed
            elif isinstance(res.parsed, dict):
                candidate = GeneratedQuestionSchema.model_validate(res.parsed)
            else:
                candidate = GeneratedQuestionSchema.model_validate_json(res.text)
        except (ValidationError, ValueError, TypeError):
            failures += 1
            if attempt >= max_validation_retries:
                return None, failures
            continue

        shuffled_opts, new_correct_idx = shuffle_options(
            candidate.options, candidate.correct_index, rng=rng
        )
        question = Question(
            batch_id=batch_id,
            topic_id=topic.id,
            text=candidate.question,
            options=shuffled_opts,
            correct_index=new_correct_idx,
            explanation=candidate.explanation,
            evidence_quote=candidate.evidence_quote,
            difficulty=candidate.difficulty,
            status="accepted",
            is_demo=False,
        )
        db.add(question)
        db.commit()
        db.refresh(question)
        return question, failures

    return None, failures


def run_generation_batch(
    db: Session,
    *,
    llm_client: LLMClient,
    model: str,
    purpose: str = "eval",
    topic_set: str = "eval",
    questions_per_topic: int = 4,
    version_name: str = "v0_baseline",
    prompt_path: Path | None = None,
    batch_id: int | None = None,
    label: str | None = None,
    temperature: float = 0.7,
    seed: int = 42,
) -> dict[str, Any]:
    """Generate a resumable batch of baseline (unfiltered) questions for a topic set."""
    p_path = prompt_path or (get_settings().prompts_dir / "v0_generate.txt")
    template, prompt_hash = load_prompt(p_path)

    version = get_or_create_pipeline_version(
        db,
        name=version_name,
        prompt_hash=prompt_hash,
        models={"generation": model},
        enabled_filters=[],
        settings={"temperature": temperature, "questions_per_topic": questions_per_topic},
    )

    if batch_id is not None:
        batch = db.get(Batch, batch_id)
        if batch is None:
            raise ValueError(f"Batch {batch_id} not found.")
    else:
        batch = Batch(
            pipeline_version_id=version.id,
            purpose=purpose,
            label=label or f"{version_name} on {topic_set}",
            is_frozen=False,
        )
        db.add(batch)
        db.commit()
        db.refresh(batch)

    all_topics = list(
        db.scalars(
            select(Topic).where(Topic.topic_set == topic_set).order_by(Topic.id.asc())
        ).all()
    )
    topics = [t for t in all_topics if effective_topic_status(t) == "accepted"]

    rng = random.Random(seed)
    generated = 0
    skipped_existing = 0
    validation_failures = 0

    for topic in topics:
        existing = list(
            db.scalars(
                select(Question).where(
                    Question.batch_id == batch.id,
                    Question.topic_id == topic.id,
                )
            ).all()
        )
        existing_texts = [q.text for q in existing]
        needed = max(0, questions_per_topic - len(existing))
        skipped_existing += min(len(existing), questions_per_topic)

        for _ in range(needed):
            q, fails = generate_single_question(
                topic=topic,
                prompt_template=template,
                llm_client=llm_client,
                model=model,
                db=db,
                batch_id=batch.id,
                existing_questions=existing_texts,
                temperature=temperature,
                rng=rng,
            )
            validation_failures += fails
            if fails:
                batch.generation_failures += fails
                db.commit()
            if q is not None:
                generated += 1
                existing_texts.append(q.text)

    return {
        "batch_id": batch.id,
        "pipeline_version": version.name,
        "topic_set": topic_set,
        "topics_count": len(topics),
        "generated": generated,
        "skipped_existing": skipped_existing,
        "validation_failures": validation_failures,
        "total_batch_questions": generated + skipped_existing,
    }
