from datetime import datetime
from typing import Literal

from fastapi import APIRouter, Depends, HTTPException, Query
from pydantic import BaseModel
from sqlalchemy import select
from sqlalchemy.orm import Session

from app.admin import require_admin
from app.db import get_db
from app.models import Topic
from app.topics.service import (
    assign_live_topics,
    assign_topic_sets,
    effective_topic_status,
    override_topic_status,
)

router = APIRouter(prefix="/api/admin/topics", tags=["topics"], dependencies=[Depends(require_admin)])


class TopicOut(BaseModel):
    id: int
    title: str
    category: str
    source_url: str
    source_text: str
    short_description: str | None
    source_date: str | None
    pageviews: int | None
    topic_set: str | None
    status: str
    effective_status: str
    rejection_reason: str | None
    override_status: str | None
    override_note: str | None
    fetched_at: datetime


class OverrideRequest(BaseModel):
    status: Literal["accepted", "rejected"]
    note: str | None = None


class AssignSetsRequest(BaseModel):
    eval_count: int = 50
    dev_count: int = 20
    live_count: int = 0
    seed: int = 42


class AssignLiveRequest(BaseModel):
    count: int | None = None
    seed: int = 42


def _to_out(t: Topic) -> TopicOut:
    return TopicOut(
        id=t.id,
        title=t.title,
        category=t.category,
        source_url=t.source_url,
        source_text=t.source_text,
        short_description=t.short_description,
        source_date=t.source_date,
        pageviews=t.pageviews,
        topic_set=t.topic_set,
        status=t.status,
        effective_status=effective_topic_status(t),
        rejection_reason=t.rejection_reason,
        override_status=t.override_status,
        override_note=t.override_note,
        fetched_at=t.fetched_at,
    )


@router.get("", response_model=list[TopicOut])
def list_topics(
    status: str | None = Query(default=None),
    topic_set: str | None = Query(default=None),
    limit: int = Query(default=200, ge=1, le=500),
    db: Session = Depends(get_db),
) -> list[TopicOut]:
    stmt = select(Topic).order_by(Topic.pageviews.desc().nulls_last(), Topic.id.asc())
    if topic_set:
        stmt = stmt.where(Topic.topic_set == topic_set)
    topics = list(db.scalars(stmt.limit(limit)).all())
    if status:
        topics = [t for t in topics if effective_topic_status(t) == status]
    return [_to_out(t) for t in topics]


@router.post("/{topic_id}/override", response_model=TopicOut)
def override_topic(
    topic_id: int,
    payload: OverrideRequest,
    db: Session = Depends(get_db),
) -> TopicOut:
    topic = override_topic_status(db, topic_id, payload.status, payload.note)
    if topic is None:
        raise HTTPException(status_code=404, detail="Topic not found.")
    return _to_out(topic)


@router.post("/assign-sets")
def assign_sets(
    payload: AssignSetsRequest,
    db: Session = Depends(get_db),
) -> dict[str, int]:
    return assign_topic_sets(
        db,
        eval_count=payload.eval_count,
        dev_count=payload.dev_count,
        live_count=payload.live_count,
        seed=payload.seed,
    )


@router.post("/assign-live")
def assign_live(
    payload: AssignLiveRequest,
    db: Session = Depends(get_db),
) -> dict[str, int]:
    return assign_live_topics(
        db,
        count=payload.count,
        seed=payload.seed,
    )
