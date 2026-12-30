"""Seed clearly marked DEMO data (is_demo=True) to test the player feed, bandit, and dashboard.

Demo data is ALWAYS excluded from evaluation reports and real dashboard stats.

Usage (from backend/):
    .venv/Scripts/python.exe -m app.bandit.seed_demo
"""

from datetime import datetime, timedelta, timezone
import random
import uuid

from sqlalchemy import select
from sqlalchemy.orm import Session

from app.db import SessionLocal, init_db
from app.models import Batch, Event, PipelineVersion, Question, SessionRecord, Topic


DEMO_TOPICS = [
    ("DEMO: Moon Landing", "science_and_tech", "Apollo 11 landed humans on the Moon in July 1969."),
    ("DEMO: Tour de France", "sport", "The Tour de France is an annual multi-stage bicycle race primarily held in France."),
    ("DEMO: Great Wall of China", "history", "The Great Wall of China is a series of fortifications built across northern China."),
    ("DEMO: Nile River", "geography", "The Nile is a major north-flowing river in northeastern Africa."),
    ("DEMO: Abbey Road", "music", "Abbey Road is the eleventh studio album by the English rock band the Beatles, released in 1969."),
    ("DEMO: Spirited Away", "film_and_tv", "Spirited Away is a 2001 Japanese animated fantasy film written and directed by Hayao Miyazaki."),
]


def seed_demo_data(db: Session, *, sessions_per_arm: int = 8, seed: int = 7) -> dict[str, int]:
    """Insert clearly labelled is_demo=True topics, questions, sessions, and events."""
    rng = random.Random(seed)
    version = db.scalar(select(PipelineVersion).where(PipelineVersion.name == "demo_seed"))
    if version is None:
        version = PipelineVersion(
            name="demo_seed",
            prompt_hash="demo",
            models={},
            enabled_filters=[],
            settings={"is_demo": True},
        )
        db.add(version)
        db.commit()
        db.refresh(version)

    batch = Batch(
        pipeline_version_id=version.id,
        purpose="live",
        round_number=0,
        label="DEMO ONLY — excluded from reports",
        is_frozen=True,
    )
    db.add(batch)
    db.commit()
    db.refresh(batch)

    demo_questions: list[Question] = []
    for title, category, text in DEMO_TOPICS:
        topic = db.scalar(select(Topic).where(Topic.title == title))
        if topic is None:
            topic = Topic(
                title=title,
                category=category,
                source_text=text,
                source_url="https://en.wikipedia.org/wiki/Main_Page",
                status="accepted",
                topic_set="live",
            )
            db.add(topic)
            db.commit()
            db.refresh(topic)

        q = Question(
            batch_id=batch.id,
            topic_id=topic.id,
            text=f"[DEMO] Sample trivia question about {title.removeprefix('DEMO: ')}?",
            options=["Option A (demo)", "Option B (demo)", "Option C (demo)", "Option D (demo)"],
            correct_index=0,
            explanation="Demo placeholder explanation — not real trivia.",
            evidence_quote=text,
            difficulty="easy",
            status="accepted",
            is_demo=True,
        )
        db.add(q)
        db.commit()
        db.refresh(q)
        demo_questions.append(q)

    now = datetime.now(timezone.utc)
    created_sessions = 0
    created_events = 0
    for arm in ("bandit", "random"):
        for _ in range(sessions_per_arm):
            sid = f"demo-{uuid.uuid4().hex[:16]}"
            sess = SessionRecord(
                id=sid,
                batch_id=batch.id,
                arm=arm,
                created_at=now - timedelta(minutes=rng.randint(10, 180)),
                is_demo=True,
            )
            db.add(sess)
            db.commit()
            created_sessions += 1

            chosen = rng.sample(demo_questions, k=min(4, len(demo_questions)))
            for offset, q in enumerate(chosen):
                ts = sess.created_at + timedelta(seconds=offset * 20)
                db.add(Event(session_id=sid, question_id=q.id, type="view", value={}, timestamp=ts))
                created_events += 1
                roll = rng.random()
                if roll < 0.72:
                    selected = 0 if rng.random() < 0.65 else rng.randint(1, 3)
                    correct = selected == q.correct_index
                    time_ms = rng.randint(2500, 14000)
                    db.add(
                        Event(
                            session_id=sid,
                            question_id=q.id,
                            type="answer",
                            value={"selected_index": selected, "correct": correct, "time_ms": time_ms},
                            timestamp=ts + timedelta(milliseconds=time_ms),
                        )
                    )
                    created_events += 1
                    if rng.random() < 0.25:
                        db.add(Event(session_id=sid, question_id=q.id, type="like", value={}, timestamp=ts + timedelta(milliseconds=time_ms + 500)))
                        created_events += 1
                elif roll < 0.9:
                    time_ms = rng.randint(1000, 5000)
                    db.add(Event(session_id=sid, question_id=q.id, type="skip", value={"time_ms": time_ms}, timestamp=ts + timedelta(milliseconds=time_ms)))
                    created_events += 1
            db.add(Event(session_id=sid, question_id=None, type="session_end", value={}, timestamp=sess.created_at + timedelta(seconds=100)))
            created_events += 1
            db.commit()

    return {"batch_id": batch.id, "demo_questions": len(demo_questions), "demo_sessions": created_sessions, "demo_events": created_events}


if __name__ == "__main__":
    init_db()
    with SessionLocal() as db:
        print(seed_demo_data(db))
