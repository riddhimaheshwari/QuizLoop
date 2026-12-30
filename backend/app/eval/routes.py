import json
from pathlib import Path
import random
from typing import Literal

from fastapi import APIRouter, Depends, HTTPException, Query
from pydantic import BaseModel, Field
from sqlalchemy import select
from sqlalchemy.orm import Session

from app.admin import require_admin
from app.config import get_settings
from app.db import get_db
from app.eval.metrics import FAILURE_TYPES, compute_all_reports, draw_fixed_sample
from app.models import Batch, Label, Question, Topic, utc_now

router = APIRouter(prefix="/api/admin/label", tags=["labelling"], dependencies=[Depends(require_admin)])


class BlindQuestionOut(BaseModel):
    """Intentionally omits pipeline_version, filter_results, status, and rejection_filter."""

    question_id: int
    text: str
    options: list[str]
    correct_index: int
    explanation: str
    evidence_quote: str
    difficulty: str
    topic_title: str
    topic_category: str
    source_text: str
    source_url: str
    existing_verdict: str | None = None
    existing_failure_types: list[str] = Field(default_factory=list)
    existing_note: str | None = None


class LabelQueueResponse(BaseModel):
    total_in_queue: int
    labelled_count: int
    remaining_count: int
    failure_types_allowed: list[str]
    items: list[BlindQuestionOut]


class LabelSubmitRequest(BaseModel):
    verdict: Literal["pass", "fail", "unsure"]
    failure_types: list[str] = Field(default_factory=list)
    note: str | None = None


def _sample_cache_path(batch_id: int | None, sample_size: int, seed: int) -> Path:
    suffix = f"batch_{batch_id}" if batch_id is not None else "all"
    return get_settings().data_dir / f"label_sample_{suffix}_n{sample_size}_s{seed}.json"


def _load_or_create_sample(
    db: Session,
    *,
    batch_id: int | None,
    sample_size: int,
    seed: int,
) -> list[int]:
    cache_path = _sample_cache_path(batch_id, sample_size, seed)
    if cache_path.exists():
        try:
            ids = json.loads(cache_path.read_text(encoding="utf-8"))
            if isinstance(ids, list) and all(isinstance(i, int) for i in ids):
                return ids
        except (json.JSONDecodeError, OSError):
            pass

    stmt = select(Question.id).join(Batch, Question.batch_id == Batch.id).where(Question.is_demo.is_(False))
    if batch_id is not None:
        stmt = stmt.where(Question.batch_id == batch_id)
    all_ids = list(db.scalars(stmt).all())
    sampled = draw_fixed_sample(all_ids, sample_size=sample_size, seed=seed)
    # Shuffle presentation order deterministically so versions are mixed cleanly.
    random.Random(seed + 1).shuffle(sampled)
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    cache_path.write_text(json.dumps(sampled), encoding="utf-8")
    return sampled


@router.get("/queue", response_model=LabelQueueResponse)
def get_label_queue(
    batch_id: int | None = Query(default=None),
    sample_size: int = Query(default=100, ge=1, le=500),
    seed: int = Query(default=42),
    db: Session = Depends(get_db),
) -> LabelQueueResponse:
    sampled_ids = _load_or_create_sample(db, batch_id=batch_id, sample_size=sample_size, seed=seed)
    if not sampled_ids:
        return LabelQueueResponse(
            total_in_queue=0,
            labelled_count=0,
            remaining_count=0,
            failure_types_allowed=FAILURE_TYPES,
            items=[],
        )

    rows = db.execute(
        select(Question, Topic, Label)
        .join(Topic, Question.topic_id == Topic.id)
        .outerjoin(Label, Label.question_id == Question.id)
        .where(Question.id.in_(sampled_ids))
    ).all()
    by_id = {q.id: (q, t, lbl) for q, t, lbl in rows}

    items: list[BlindQuestionOut] = []
    labelled_count = 0
    for qid in sampled_ids:
        entry = by_id.get(qid)
        if not entry:
            continue
        q, topic, lbl = entry
        if lbl is not None:
            labelled_count += 1
        items.append(
            BlindQuestionOut(
                question_id=q.id,
                text=q.text,
                options=list(q.options),
                correct_index=q.correct_index,
                explanation=q.explanation,
                evidence_quote=q.evidence_quote,
                difficulty=q.difficulty,
                topic_title=topic.title,
                topic_category=topic.category,
                source_text=topic.source_text,
                source_url=topic.source_url,
                existing_verdict=lbl.verdict if lbl else None,
                existing_failure_types=list(lbl.failure_types or []) if lbl else [],
                existing_note=lbl.note if lbl else None,
            )
        )

    return LabelQueueResponse(
        total_in_queue=len(items),
        labelled_count=labelled_count,
        remaining_count=len(items) - labelled_count,
        failure_types_allowed=FAILURE_TYPES,
        items=items,
    )


@router.post("/{question_id}")
def submit_label(
    question_id: int,
    payload: LabelSubmitRequest,
    db: Session = Depends(get_db),
) -> dict[str, object]:
    question = db.get(Question, question_id)
    if question is None:
        raise HTTPException(status_code=404, detail="Question not found.")

    invalid_types = [ft for ft in payload.failure_types if ft not in FAILURE_TYPES]
    if invalid_types:
        raise HTTPException(
            status_code=400,
            detail=f"Unknown failure types: {invalid_types}. Allowed: {FAILURE_TYPES}",
        )

    existing = db.scalar(select(Label).where(Label.question_id == question_id))
    if existing is not None:
        existing.verdict = payload.verdict
        existing.failure_types = payload.failure_types if payload.verdict == "fail" else []
        existing.note = payload.note
        existing.labelled_at = utc_now()
    else:
        db.add(
            Label(
                question_id=question_id,
                verdict=payload.verdict,
                failure_types=payload.failure_types if payload.verdict == "fail" else [],
                note=payload.note,
            )
        )
    db.commit()
    return {"question_id": question_id, "verdict": payload.verdict, "saved": True}


@router.get("/report-summary")
def get_report_summary(
    purpose: str = Query(default="eval"),
    db: Session = Depends(get_db),
) -> list[dict[str, object]]:
    return compute_all_reports(db, purpose=None if purpose == "all" else purpose)
