import json
import re
from typing import Literal

from fastapi import APIRouter, Depends, HTTPException, Query
from pydantic import BaseModel, Field
from sqlalchemy import func, select
from sqlalchemy.orm import Session

from app.admin import require_admin
from app.config import get_settings
from app.db import get_db
from app.eval.metrics import FAILURE_TYPES, compute_all_reports
from app.eval.sample import draw_and_save_label_sample
from app.models import Batch, Label, PipelineVersion, Question, Topic, utc_now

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


class SavedSampleInfo(BaseModel):
    sample_size: int
    seed: int
    count: int


class LabellableBatchOut(BaseModel):
    """Intentionally omits pipeline_version and filter_results to preserve blind labelling."""

    batch_id: int
    label: str | None
    question_count: int
    saved_samples: list[SavedSampleInfo] = Field(default_factory=list)


class LabelQueueResponse(BaseModel):
    batch_id: int | None = None
    sample_size: int | None = None
    seed: int | None = None
    total_in_queue: int
    labelled_count: int
    remaining_count: int
    failure_types_allowed: list[str]
    items: list[BlindQuestionOut]


class LabelSubmitRequest(BaseModel):
    verdict: Literal["pass", "fail", "unsure"]
    failure_types: list[str] = Field(default_factory=list)
    note: str | None = None


@router.get("/batches", response_model=list[LabellableBatchOut])
def list_labellable_batches(db: Session = Depends(get_db)) -> list[LabellableBatchOut]:
    """List non-demo eval v0 batches that can be sampled and labelled blindly."""
    batches = list(
        db.scalars(
            select(Batch)
            .join(PipelineVersion, Batch.pipeline_version_id == PipelineVersion.id)
            .where(Batch.purpose == "eval")
            .order_by(Batch.id.asc())
        ).all()
    )
    data_dir = get_settings().data_dir
    out: list[LabellableBatchOut] = []
    for batch in batches:
        ver = db.get(PipelineVersion, batch.pipeline_version_id)
        if ver is None or list(ver.enabled_filters or []):
            continue
        q_count = int(
            db.scalar(
                select(func.count(Question.id)).where(
                    Question.batch_id == batch.id,
                    Question.is_demo.is_(False),
                )
            )
            or 0
        )
        if q_count == 0:
            continue
        saved: list[SavedSampleInfo] = []
        if data_dir.exists():
            pattern = re.compile(rf"^label_sample_batch_{batch.id}_n(\d+)_s(\d+)\.json$")
            for path in sorted(data_dir.glob(f"label_sample_batch_{batch.id}_*.json")):
                m = pattern.match(path.name)
                if not m:
                    continue
                try:
                    ids = json.loads(path.read_text(encoding="utf-8"))
                    count = len(ids) if isinstance(ids, list) else 0
                except (json.JSONDecodeError, OSError):
                    count = 0
                saved.append(
                    SavedSampleInfo(
                        sample_size=int(m.group(1)),
                        seed=int(m.group(2)),
                        count=count,
                    )
                )
        out.append(
            LabellableBatchOut(
                batch_id=batch.id,
                label=batch.label,
                question_count=q_count,
                saved_samples=saved,
            )
        )
    return out


@router.get("/queue", response_model=LabelQueueResponse)
def get_label_queue(
    batch_id: int | None = Query(default=None),
    sample_size: int = Query(default=100, ge=1, le=500),
    seed: int = Query(default=42),
    db: Session = Depends(get_db),
) -> LabelQueueResponse:
    try:
        resolved_batch, sampled_ids, _path = draw_and_save_label_sample(
            db, batch_id=batch_id, sample_size=sample_size, seed=seed
        )
    except ValueError as exc:
        msg = str(exc)
        if "No non-demo baseline v0 eval batch found" in msg:
            return LabelQueueResponse(
                total_in_queue=0,
                labelled_count=0,
                remaining_count=0,
                failure_types_allowed=FAILURE_TYPES,
                items=[],
            )
        raise HTTPException(status_code=400, detail=msg) from exc

    if not sampled_ids:
        return LabelQueueResponse(
            batch_id=resolved_batch.id,
            sample_size=sample_size,
            seed=seed,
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
        batch_id=resolved_batch.id,
        sample_size=sample_size,
        seed=seed,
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
