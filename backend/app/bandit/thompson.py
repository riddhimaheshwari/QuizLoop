from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
import random
from typing import Iterable

from sqlalchemy import select
from sqlalchemy.orm import Session

from app.models import Event, Question, SessionRecord, Topic

DEFAULT_ABANDON_TIMEOUT_MINUTES = 30


@dataclass
class CategoryPosterior:
    category: str
    alpha: float = 1.0  # successes + prior(1)
    beta: float = 1.0   # failures + prior(1)

    def update(self, reward: int) -> None:
        if reward not in (0, 1):
            raise ValueError("Reward must be 0 or 1.")
        if reward == 1:
            self.alpha += 1.0
        else:
            self.beta += 1.0

    def sample(self, rng: random.Random | None = None) -> float:
        r = rng or random
        return r.betavariate(self.alpha, self.beta)

    @property
    def mean(self) -> float:
        return self.alpha / (self.alpha + self.beta)


def assign_arm(rng: random.Random | None = None) -> str:
    """Randomly assign a new session to 'bandit' or 'random' arm (50/50)."""
    return (rng or random).choice(["bandit", "random"])


def select_category_thompson(
    available_categories: Iterable[str],
    posteriors: dict[str, CategoryPosterior],
    rng: random.Random | None = None,
) -> str:
    """Select one category from available_categories using Beta-Bernoulli Thompson sampling."""
    cats = list(dict.fromkeys(available_categories))
    if not cats:
        raise ValueError("No available categories to sample from.")
    best_cat = cats[0]
    best_score = -1.0
    for cat in cats:
        post = posteriors.get(cat) or CategoryPosterior(category=cat)
        score = post.sample(rng)
        if score > best_score:
            best_score = score
            best_cat = cat
    return best_cat


def _to_utc(dt: datetime) -> datetime:
    return dt if dt.tzinfo is not None else dt.replace(tzinfo=timezone.utc)


def compute_category_posteriors(
    db: Session,
    *,
    available_categories: Iterable[str] = (),
    include_demo: bool = False,
    abandon_timeout_minutes: int = DEFAULT_ABANDON_TIMEOUT_MINUTES,
    now: datetime | None = None,
) -> dict[str, CategoryPosterior]:
    """Compute Beta(1,1) posteriors from bandit-arm sessions ONLY across all rounds.

    Reward definition (frozen before round 1):
      - 1 if question was answered
      - 0 if question was skipped or abandoned (view with no answer/skip after session_end or timeout)
    """
    current_time = _to_utc(now or datetime.now(timezone.utc))
    cutoff = current_time - timedelta(minutes=abandon_timeout_minutes)

    posteriors: dict[str, CategoryPosterior] = {
        cat: CategoryPosterior(category=cat) for cat in available_categories
    }

    s_stmt = select(SessionRecord).where(SessionRecord.arm == "bandit")
    if not include_demo:
        s_stmt = s_stmt.where(SessionRecord.is_demo.is_(False))
    bandit_sessions = list(db.scalars(s_stmt).all())
    if not bandit_sessions:
        return posteriors

    session_ids = [s.id for s in bandit_sessions]
    events = list(
        db.scalars(
            select(Event)
            .where(Event.session_id.in_(session_ids))
            .order_by(Event.timestamp.asc())
        ).all()
    )

    q_ids = {e.question_id for e in events if e.question_id is not None}
    q_to_cat: dict[int, str] = {}
    if q_ids:
        rows = db.execute(
            select(Question.id, Topic.category)
            .join(Topic, Question.topic_id == Topic.id)
            .where(Question.id.in_(q_ids))
        ).all()
        q_to_cat = {qid: cat for qid, cat in rows}

    ended_sessions: set[str] = {e.session_id for e in events if e.type == "session_end"}
    viewed: dict[tuple[str, int], datetime] = {}
    answered: set[tuple[str, int]] = set()
    skipped: set[tuple[str, int]] = set()

    for e in events:
        if e.question_id is None:
            continue
        key = (e.session_id, e.question_id)
        if e.type == "view" and key not in viewed:
            viewed[key] = _to_utc(e.timestamp)
        elif e.type == "answer":
            answered.add(key)
        elif e.type == "skip":
            skipped.add(key)

    def _get_post(cat: str) -> CategoryPosterior:
        if cat not in posteriors:
            posteriors[cat] = CategoryPosterior(category=cat)
        return posteriors[cat]

    for key in answered:
        cat = q_to_cat.get(key[1])
        if cat:
            _get_post(cat).update(1)

    for key in skipped - answered:
        cat = q_to_cat.get(key[1])
        if cat:
            _get_post(cat).update(0)

    for key, view_ts in viewed.items():
        if key in answered or key in skipped:
            continue
        sid, qid = key
        if sid in ended_sessions or view_ts <= cutoff:
            cat = q_to_cat.get(qid)
            if cat:
                _get_post(cat).update(0)

    return posteriors
