from datetime import datetime, timedelta, timezone
import statistics
from typing import Any

from sqlalchemy import select
from sqlalchemy.orm import Session

from app.bandit.thompson import DEFAULT_ABANDON_TIMEOUT_MINUTES, compute_category_posteriors
from app.models import Batch, Event, SessionRecord

SMALL_SAMPLE_PLAYERS = 10
SMALL_SAMPLE_VIEWS = 30


def _to_utc(dt: datetime) -> datetime:
    return dt if dt.tzinfo is not None else dt.replace(tzinfo=timezone.utc)


def compute_dashboard_stats(
    db: Session,
    *,
    include_demo: bool = False,
    abandon_timeout_minutes: int = DEFAULT_ABANDON_TIMEOUT_MINUTES,
    now: datetime | None = None,
) -> dict[str, Any]:
    """Aggregate per-round, per-arm player metrics with raw counts and small-sample warnings."""
    current_time = _to_utc(now or datetime.now(timezone.utc))
    cutoff = current_time - timedelta(minutes=abandon_timeout_minutes)

    stmt = (
        select(SessionRecord, Batch)
        .outerjoin(Batch, SessionRecord.batch_id == Batch.id)
    )
    if not include_demo:
        stmt = stmt.where(SessionRecord.is_demo.is_(False))
    session_rows = db.execute(stmt).all()

    groups: dict[tuple[int | None, str], list[str]] = {}
    session_is_demo: dict[str, bool] = {}
    for sess, batch in session_rows:
        round_num = batch.round_number if batch else None
        groups.setdefault((round_num, sess.arm), []).append(sess.id)
        session_is_demo[sess.id] = sess.is_demo

    all_session_ids = list(session_is_demo.keys())
    events_by_session: dict[str, list[Event]] = {}
    if all_session_ids:
        all_events = list(
            db.scalars(
                select(Event).where(Event.session_id.in_(all_session_ids)).order_by(Event.timestamp.asc())
            ).all()
        )
        for ev in all_events:
            events_by_session.setdefault(ev.session_id, []).append(ev)

    rows_out: list[dict[str, Any]] = []
    for (round_num, arm), sids in sorted(groups.items(), key=lambda x: ((x[0][0] or 0), x[0][1])):
        viewed_pairs: dict[tuple[str, int], datetime] = {}
        answered_pairs: dict[tuple[str, int], Event] = {}
        skipped_pairs: set[tuple[str, int]] = set()
        ended_sessions: set[str] = set()
        likes = 0
        times_ms: list[int] = []
        demo_sessions = sum(1 for sid in sids if session_is_demo.get(sid))

        for sid in sids:
            for ev in events_by_session.get(sid, []):
                if ev.type == "session_end":
                    ended_sessions.add(sid)
                    continue
                if ev.question_id is None:
                    continue
                key = (sid, ev.question_id)
                val = ev.value or {}
                if ev.type == "view" and key not in viewed_pairs:
                    viewed_pairs[key] = _to_utc(ev.timestamp)
                elif ev.type == "answer":
                    answered_pairs[key] = ev
                    if isinstance(val.get("time_ms"), (int, float)) and val["time_ms"] >= 0:
                        times_ms.append(int(val["time_ms"]))
                elif ev.type == "skip":
                    skipped_pairs.add(key)
                    if isinstance(val.get("time_ms"), (int, float)) and val["time_ms"] >= 0:
                        times_ms.append(int(val["time_ms"]))
                elif ev.type == "like":
                    likes += 1

        # Ensure answered/skipped without an explicit view are still counted in seen total.
        all_seen_keys = set(viewed_pairs.keys()) | set(answered_pairs.keys()) | skipped_pairs
        questions_seen = len(all_seen_keys)
        answer_count = len(answered_pairs)
        skip_count = len(skipped_pairs - set(answered_pairs.keys()))
        abandoned_count = sum(
            1
            for key, vts in viewed_pairs.items()
            if key not in answered_pairs
            and key not in skipped_pairs
            and (key[0] in ended_sessions or vts <= cutoff)
        )
        correct_count = sum(
            1 for ev in answered_pairs.values() if (ev.value or {}).get("correct") is True
        )
        median_time_ms = int(statistics.median(times_ms)) if times_ms else None
        players = len(sids)

        rows_out.append(
            {
                "round_number": round_num,
                "arm": arm,
                "players": players,
                "demo_sessions": demo_sessions,
                "questions_seen": questions_seen,
                "answer_count": answer_count,
                "answer_rate": round(answer_count / questions_seen, 4) if questions_seen else None,
                "skip_count": skip_count,
                "skip_rate": round(skip_count / questions_seen, 4) if questions_seen else None,
                "abandoned_count": abandoned_count,
                "correct_count": correct_count,
                "accuracy": round(correct_count / answer_count, 4) if answer_count else None,
                "median_time_ms": median_time_ms,
                "likes": likes,
                "small_sample_warning": (
                    players < SMALL_SAMPLE_PLAYERS or questions_seen < SMALL_SAMPLE_VIEWS
                ),
            }
        )

    posteriors = compute_category_posteriors(
        db,
        include_demo=include_demo,
        abandon_timeout_minutes=abandon_timeout_minutes,
        now=current_time,
    )
    posteriors_out = [
        {
            "category": p.category,
            "alpha": p.alpha,
            "beta": p.beta,
            "mean_reward": round(p.mean, 4),
            "trials": int((p.alpha - 1.0) + (p.beta - 1.0)),
        }
        for p in sorted(posteriors.values(), key=lambda x: x.category)
    ]

    return {
        "include_demo": include_demo,
        "generated_at": current_time.isoformat(),
        "rounds": rows_out,
        "bandit_posteriors": posteriors_out,
    }
