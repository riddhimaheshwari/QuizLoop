import random
import uuid
from typing import Literal

from fastapi import APIRouter, Depends, HTTPException
from pydantic import BaseModel, Field
from sqlalchemy import select
from sqlalchemy.orm import Session

from app.bandit.thompson import assign_arm, compute_category_posteriors, select_category_thompson
from app.db import get_db
from app.models import Batch, Event, Question, SessionRecord, Topic
from app.rate_limit import rate_limit_public, rate_limit_session_create

router = APIRouter(prefix="/api/feed", tags=["feed"])


class CreateSessionResponse(BaseModel):
    session_id: str
    round_number: int | None
    batch_id: int
    total_questions: int
    notice: str


class FeedQuestionOut(BaseModel):
    question_id: int
    text: str
    options: list[str]
    category: str
    difficulty: str
    topic_title: str
    source_url: str
    remaining_in_round: int


class FeedEventRequest(BaseModel):
    question_id: int | None = None
    type: Literal["view", "answer", "skip", "like", "session_end"]
    selected_index: int | None = Field(default=None, ge=0, le=3)
    time_ms: int | None = Field(default=None, ge=0, le=300000)


class FeedEventResponse(BaseModel):
    ok: bool
    type: str
    correct: bool | None = None
    correct_index: int | None = None
    explanation: str | None = None


def _get_active_live_batch(db: Session) -> Batch | None:
    return db.scalar(
        select(Batch)
        .where(Batch.purpose == "live", Batch.is_frozen.is_(True))
        .order_by(Batch.round_number.desc().nulls_last(), Batch.id.desc())
    )


@router.post("/sessions", response_model=CreateSessionResponse, dependencies=[Depends(rate_limit_session_create)])
def create_session(db: Session = Depends(get_db)) -> CreateSessionResponse:
    batch = _get_active_live_batch(db)
    if batch is None:
        raise HTTPException(
            status_code=404,
            detail="No frozen live round is available yet.",
        )

    accepted_count = len(
        list(
            db.scalars(
                select(Question.id).where(
                    Question.batch_id == batch.id,
                    Question.status == "accepted",
                )
            ).all()
        )
    )
    if accepted_count == 0:
        raise HTTPException(status_code=404, detail="The active live round has no accepted questions.")

    sid = uuid.uuid4().hex
    arm = assign_arm()
    sess = SessionRecord(
        id=sid,
        batch_id=batch.id,
        arm=arm,
        is_demo=(batch.round_number == 0 and (batch.label or "").startswith("DEMO")),
    )
    db.add(sess)
    db.commit()

    return CreateSessionResponse(
        session_id=sid,
        round_number=batch.round_number,
        batch_id=batch.id,
        total_questions=accepted_count,
        notice="Gameplay is recorded anonymously (no login, no personal data) to improve trivia quality.",
    )


@router.get(
    "/sessions/{session_id}/next",
    response_model=FeedQuestionOut | None,
    dependencies=[Depends(rate_limit_public)],
)
def get_next_question(
    session_id: str,
    db: Session = Depends(get_db),
) -> FeedQuestionOut | None:
    sess = db.get(SessionRecord, session_id)
    if sess is None or sess.batch_id is None:
        raise HTTPException(status_code=404, detail="Session not found.")

    seen_ids = set(
        db.scalars(
            select(Event.question_id).where(
                Event.session_id == session_id,
                Event.question_id.is_not(None),
                Event.type.in_(["view", "answer", "skip"]),
            )
        ).all()
    )

    stmt = (
        select(Question, Topic)
        .join(Topic, Question.topic_id == Topic.id)
        .where(
            Question.batch_id == sess.batch_id,
            Question.status == "accepted",
        )
    )
    if seen_ids:
        stmt = stmt.where(Question.id.not_in(seen_ids))

    candidates = list(db.execute(stmt).all())
    if not candidates:
        return None

    by_category: dict[str, list[tuple[Question, Topic]]] = {}
    for q, t in candidates:
        by_category.setdefault(t.category, []).append((q, t))

    if sess.arm == "bandit":
        posteriors = compute_category_posteriors(
            db,
            available_categories=by_category.keys(),
            include_demo=sess.is_demo,
        )
        chosen_cat = select_category_thompson(by_category.keys(), posteriors)
        q, topic = random.choice(by_category[chosen_cat])
    else:
        q, topic = random.choice(candidates)

    return FeedQuestionOut(
        question_id=q.id,
        text=q.text,
        options=list(q.options),
        category=topic.category,
        difficulty=q.difficulty,
        topic_title=topic.title,
        source_url=topic.source_url,
        remaining_in_round=len(candidates) - 1,
    )


@router.post(
    "/sessions/{session_id}/events",
    response_model=FeedEventResponse,
    dependencies=[Depends(rate_limit_public)],
)
def log_feed_event(
    session_id: str,
    payload: FeedEventRequest,
    db: Session = Depends(get_db),
) -> FeedEventResponse:
    sess = db.get(SessionRecord, session_id)
    if sess is None:
        raise HTTPException(status_code=404, detail="Session not found.")

    if payload.type == "session_end":
        db.add(Event(session_id=session_id, question_id=None, type="session_end", value={}))
        db.commit()
        return FeedEventResponse(ok=True, type="session_end")

    if payload.question_id is None:
        raise HTTPException(status_code=400, detail="question_id is required for this event type.")

    question = db.get(Question, payload.question_id)
    if question is None:
        raise HTTPException(status_code=404, detail="Question not found.")

    value: dict[str, object] = {}
    if payload.time_ms is not None:
        value["time_ms"] = payload.time_ms

    if payload.type == "answer":
        if payload.selected_index is None:
            raise HTTPException(status_code=400, detail="selected_index is required for answer events.")
        is_correct = payload.selected_index == question.correct_index
        value["selected_index"] = payload.selected_index
        value["correct"] = is_correct
        db.add(Event(session_id=session_id, question_id=question.id, type="answer", value=value))
        db.commit()
        return FeedEventResponse(
            ok=True,
            type="answer",
            correct=is_correct,
            correct_index=question.correct_index,
            explanation=question.explanation,
        )

    db.add(Event(session_id=session_id, question_id=question.id, type=payload.type, value=value))
    db.commit()
    return FeedEventResponse(ok=True, type=payload.type)
