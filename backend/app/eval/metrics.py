import math
import random
from typing import Any

from sqlalchemy import select
from sqlalchemy.orm import Session

from app.models import Batch, FilterResult, LLMCall, Label, PipelineVersion, Question

FAILURE_TYPES = [
    "wrong fact",
    "unsupported by source",
    "multiple correct answers",
    "ambiguous",
    "duplicate",
    "too easy",
    "boring",
    "unsafe",
]


def wilson_interval(
    successes: int,
    n: int,
    z: float = 1.959963984540054,
) -> tuple[float, float]:
    """Compute the Wilson score confidence interval (default 95%).

    Returns (low, high) proportions in [0.0, 1.0]. Returns (0.0, 0.0) when n == 0.
    """
    if n <= 0:
        return (0.0, 0.0)
    if successes < 0 or successes > n:
        raise ValueError("successes must be between 0 and n.")
    p = successes / n
    z2 = z * z
    denom = 1.0 + z2 / n
    center = (p + z2 / (2.0 * n)) / denom
    margin = (z * math.sqrt((p * (1.0 - p) + z2 / (4.0 * n)) / n)) / denom
    return (max(0.0, center - margin), min(1.0, center + margin))


def draw_fixed_sample(
    question_ids: list[int],
    sample_size: int = 100,
    seed: int = 42,
) -> list[int]:
    """Draw a reproducible random sample of question IDs before any filters run."""
    ordered = sorted(question_ids)
    rng = random.Random(seed)
    if sample_size >= len(ordered):
        rng.shuffle(ordered)
        return ordered
    return rng.sample(ordered, sample_size)


def compute_version_metrics(
    *,
    version_name: str,
    enabled_filters: list[str],
    questions: list[dict[str, Any]],
    total_cost_usd: float | None = None,
    total_latency_ms: int = 0,
    has_complete_cost: bool = False,
) -> dict[str, Any]:
    """Compute evaluation metrics for one pipeline version over non-demo questions.

    Each item in `questions` expects:
      - id, text, status ("accepted"|"rejected"), rejection_filter (optional),
        verdict ("pass"|"fail"|"unsure"|None), failure_types (list[str]),
        topic_title (str), source_url (str), explanation (str)
    """
    total_q = len(questions)
    accepted_q = [q for q in questions if q["status"] == "accepted"]
    rejected_q = [q for q in questions if q["status"] == "rejected"]

    labelled = [q for q in questions if q.get("verdict") is not None]
    unsure_count = sum(1 for q in labelled if q["verdict"] == "unsure")
    decided = [q for q in labelled if q["verdict"] in ("pass", "fail")]

    acc_decided = [q for q in decided if q["status"] == "accepted"]
    rej_decided = [q for q in decided if q["status"] == "rejected"]

    acc_fails = [q for q in acc_decided if q["verdict"] == "fail"]
    rej_passes = [q for q in rej_decided if q["verdict"] == "pass"]  # False positives (good wrongly rejected)
    rej_fails = [q for q in rej_decided if q["verdict"] == "fail"]   # True positives (bad caught)

    faulty_rate = (len(acc_fails) / len(acc_decided)) if acc_decided else None
    ci_low, ci_high = wilson_interval(len(acc_fails), len(acc_decided)) if acc_decided else (None, None)

    rejection_rate = (len(rejected_q) / total_q) if total_q else None
    false_rejection_rate = (len(rej_passes) / len(rej_decided)) if rej_decided else None

    # Positive class = bad question (human verdict == "fail"); predicted positive = rejected.
    tp = len(rej_fails)
    fp = len(rej_passes)
    fn = len(acc_fails)
    filter_precision = (tp / (tp + fp)) if (tp + fp) > 0 else None
    filter_recall = (tp / (tp + fn)) if (tp + fn) > 0 else None

    failure_type_rates: dict[str, dict[str, Any]] = {}
    for ft in FAILURE_TYPES:
        count = sum(1 for q in acc_decided if ft in (q.get("failure_types") or []))
        failure_type_rates[ft] = {
            "count": count,
            "rate": (count / len(acc_decided)) if acc_decided else None,
        }

    accepted_count = len(accepted_q)
    cost_per_accepted = (
        round(total_cost_usd / accepted_count, 6)
        if (has_complete_cost and total_cost_usd is not None and accepted_count > 0)
        else None
    )
    latency_per_accepted_ms = (
        round(total_latency_ms / accepted_count, 1) if accepted_count > 0 else None
    )

    leaked_failures = [
        {
            "question_id": q["id"],
            "topic_title": q.get("topic_title", ""),
            "text": q.get("text", ""),
            "failure_types": q.get("failure_types") or [],
            "note": q.get("note") or "",
            "source_url": q.get("source_url", ""),
        }
        for q in acc_fails[:10]
    ]

    return {
        "version_name": version_name,
        "enabled_filters": enabled_filters,
        "total_questions": total_q,
        "accepted_count": accepted_count,
        "rejected_count": len(rejected_q),
        "labelled_total": len(labelled),
        "decided_count": len(decided),
        "unsure_count": unsure_count,
        "accepted_decided_count": len(acc_decided),
        "accepted_fail_count": len(acc_fails),
        "faulty_rate": faulty_rate,
        "wilson_95_low": ci_low,
        "wilson_95_high": ci_high,
        "rejection_rate": rejection_rate,
        "false_rejection_count": len(rej_passes),
        "rejected_decided_count": len(rej_decided),
        "false_rejection_rate": false_rejection_rate,
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "filter_precision": filter_precision,
        "filter_recall": filter_recall,
        "failure_types": failure_type_rates,
        "cost_per_accepted_usd": cost_per_accepted,
        "latency_per_accepted_ms": latency_per_accepted_ms,
        "leaked_failures": leaked_failures,
    }


def _cumulative_filter_outcome(
    filter_rows: dict[str, FilterResult],
    enabled_filters: list[str],
) -> tuple[str, str | None]:
    """Replay enabled filters in order on a question's stored FilterResult rows."""
    for fname in enabled_filters:
        row = filter_rows.get(fname)
        if row is not None and not row.passed:
            return "rejected", fname
    return "accepted", None


def compute_all_reports(db: Session, *, purpose: str | None = "eval") -> list[dict[str, Any]]:
    """Compute metrics for every pipeline version (excluding all is_demo=True rows)."""
    versions = list(db.scalars(select(PipelineVersion).order_by(PipelineVersion.id.asc())).all())
    if not versions:
        return []

    # Load non-demo questions (optionally restricted to eval purpose).
    q_stmt = (
        select(Question, Batch, Label)
        .join(Batch, Question.batch_id == Batch.id)
        .outerjoin(Label, Label.question_id == Question.id)
        .where(Question.is_demo.is_(False))
        .order_by(Question.id.asc())
    )
    if purpose:
        q_stmt = q_stmt.where(Batch.purpose == purpose)
    rows = db.execute(q_stmt).all()
    if not rows:
        return []

    # Load all filter results once.
    all_fr = list(db.scalars(select(FilterResult)).all())
    fr_by_q: dict[int, dict[str, FilterResult]] = {}
    for fr in all_fr:
        fr_by_q.setdefault(fr.question_id, {})[fr.filter_name] = fr

    # Load LLM calls for cost/latency aggregation.
    calls = list(db.scalars(select(LLMCall)).all())
    calls_by_batch: dict[int, list[LLMCall]] = {}
    calls_by_q: dict[int, list[LLMCall]] = {}
    for c in calls:
        if c.batch_id is not None:
            calls_by_batch.setdefault(c.batch_id, []).append(c)
        if c.question_id is not None:
            calls_by_q.setdefault(c.question_id, []).append(c)

    # Check if there is a frozen baseline pool (v0_baseline) to replay cumulative filter versions on.
    results: list[dict[str, Any]] = []
    for version in versions:
        direct_rows = [r for r in rows if r[1].pipeline_version_id == version.id]
        if direct_rows:
            source_rows = direct_rows
            replay_mode = False
        elif version.enabled_filters:
            # Cumulative ablation replayed over the non-demo baseline eval pool.
            source_rows = [r for r in rows if r[1].pipeline_version_id == versions[0].id]
            replay_mode = True
        else:
            continue

        q_items: list[dict[str, Any]] = []
        batch_ids: set[int] = set()
        for q, batch, label in source_rows:
            batch_ids.add(batch.id)
            if replay_mode or version.enabled_filters:
                status, rej_filter = _cumulative_filter_outcome(
                    fr_by_q.get(q.id, {}), version.enabled_filters
                )
            else:
                status, rej_filter = q.status, q.rejection_filter
            q_items.append(
                {
                    "id": q.id,
                    "text": q.text,
                    "status": status,
                    "rejection_filter": rej_filter,
                    "verdict": label.verdict if label else None,
                    "failure_types": list(label.failure_types or []) if label else [],
                    "note": label.note if label else "",
                    "topic_title": q.topic.title if q.topic else "",
                    "source_url": q.topic.source_url if q.topic else "",
                }
            )

        relevant_calls: list[LLMCall] = []
        seen_call_ids: set[int] = set()
        for bid in batch_ids:
            for c in calls_by_batch.get(bid, []):
                if c.purpose == "generate" or c.purpose in version.enabled_filters or (
                    c.purpose == "embed" and "dedup" in version.enabled_filters
                ):
                    if c.id not in seen_call_ids:
                        relevant_calls.append(c)
                        seen_call_ids.add(c.id)
        for q_item in q_items:
            for c in calls_by_q.get(q_item["id"], []):
                if c.purpose in version.enabled_filters or (
                    c.purpose == "embed" and "dedup" in version.enabled_filters
                ):
                    if c.id not in seen_call_ids:
                        relevant_calls.append(c)
                        seen_call_ids.add(c.id)

        total_latency = sum(c.latency_ms for c in relevant_calls)
        has_complete_cost = bool(relevant_calls) and all(c.estimated_cost_usd is not None for c in relevant_calls)
        total_cost = sum(c.estimated_cost_usd for c in relevant_calls if c.estimated_cost_usd is not None) if has_complete_cost else None

        results.append(
            compute_version_metrics(
                version_name=version.name,
                enabled_filters=list(version.enabled_filters or []),
                questions=q_items,
                total_cost_usd=total_cost,
                total_latency_ms=total_latency,
                has_complete_cost=has_complete_cost,
            )
        )

    return results
