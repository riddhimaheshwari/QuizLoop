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


def _is_baseline_version(version: PipelineVersion) -> bool:
    return not list(version.enabled_filters or [])


def _build_report_entry(
    *,
    version_name: str,
    enabled_filters: list[str],
    source_rows: list[Any],
    fr_by_q: dict[int, dict[str, FilterResult]],
    calls_by_batch: dict[int, list[LLMCall]],
    calls_by_q: dict[int, list[LLMCall]],
) -> dict[str, Any]:
    """Build metrics for one exact batch/version slice without reading overwritten v0 status."""
    is_baseline = len(enabled_filters) == 0
    q_items: list[dict[str, Any]] = []
    batch_ids: set[int] = set()

    for q, batch, label in source_rows:
        batch_ids.add(batch.id)
        if is_baseline:
            # Baseline v0 treats EVERY generated question as accepted, even after filters
            # have later overwritten q.status on the shared frozen pool.
            status, rej_filter = "accepted", None
        else:
            status, rej_filter = _cumulative_filter_outcome(fr_by_q.get(q.id, {}), enabled_filters)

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
            if c.purpose == "generate" or c.purpose in enabled_filters or (
                c.purpose == "embed" and "dedup" in enabled_filters
            ):
                if c.id not in seen_call_ids:
                    relevant_calls.append(c)
                    seen_call_ids.add(c.id)
    for q_item in q_items:
        for c in calls_by_q.get(q_item["id"], []):
            if c.purpose in enabled_filters or (
                c.purpose == "embed" and "dedup" in enabled_filters
            ):
                if c.id not in seen_call_ids:
                    relevant_calls.append(c)
                    seen_call_ids.add(c.id)

    total_latency = sum(c.latency_ms for c in relevant_calls)
    has_complete_cost = bool(relevant_calls) and all(c.estimated_cost_usd is not None for c in relevant_calls)
    total_cost = (
        sum(c.estimated_cost_usd for c in relevant_calls if c.estimated_cost_usd is not None)
        if has_complete_cost
        else None
    )

    return compute_version_metrics(
        version_name=version_name,
        enabled_filters=enabled_filters,
        questions=q_items,
        total_cost_usd=total_cost,
        total_latency_ms=total_latency,
        has_complete_cost=has_complete_cost,
    )


def find_baseline_eval_batch(
    db: Session,
    *,
    baseline_batch_id: int | None = None,
) -> Batch | None:
    """Return the single frozen baseline v0 eval batch used for ablation & labelling."""
    if baseline_batch_id is not None:
        batch = db.get(Batch, baseline_batch_id)
        if batch is None or batch.purpose != "eval":
            return None
        ver = db.get(PipelineVersion, batch.pipeline_version_id)
        if ver is None or not _is_baseline_version(ver):
            return None
        return batch

    candidates = list(
        db.scalars(
            select(Batch)
            .join(PipelineVersion, Batch.pipeline_version_id == PipelineVersion.id)
            .where(Batch.purpose == "eval")
            .order_by(Batch.id.asc())
        ).all()
    )
    for batch in candidates:
        ver = db.get(PipelineVersion, batch.pipeline_version_id)
        if ver is None or not _is_baseline_version(ver):
            continue
        has_real_q = db.scalar(
            select(Question.id).where(Question.batch_id == batch.id, Question.is_demo.is_(False))
        )
        if has_real_q is not None:
            return batch
    return None


def compute_all_reports(
    db: Session,
    *,
    purpose: str | None = "eval",
    baseline_batch_id: int | None = None,
) -> list[dict[str, Any]]:
    """Compute metrics for every pipeline version (excluding all is_demo=True rows).

    Guarantees:
    1. Baseline v0 always treats every generated question as accepted (never reads q.status).
    2. For eval, v0 and cumulative v1-v4 ablations are computed strictly from the SINGLE
       earliest baseline v0 eval batch (or `baseline_batch_id`).
    3. Any later fresh eval batch is reported as its own separate row and never mixed into
       the baseline or cumulative ablation numbers.
    """
    versions = list(db.scalars(select(PipelineVersion).order_by(PipelineVersion.id.asc())).all())
    if not versions:
        return []
    versions_by_id = {v.id: v for v in versions}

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

    rows_by_batch: dict[int, list[Any]] = {}
    for row in rows:
        rows_by_batch.setdefault(row[1].id, []).append(row)

    all_fr = list(db.scalars(select(FilterResult)).all())
    fr_by_q: dict[int, dict[str, FilterResult]] = {}
    for fr in all_fr:
        fr_by_q.setdefault(fr.question_id, {})[fr.filter_name] = fr

    calls = list(db.scalars(select(LLMCall)).all())
    calls_by_batch: dict[int, list[LLMCall]] = {}
    calls_by_q: dict[int, list[LLMCall]] = {}
    for c in calls:
        if c.batch_id is not None:
            calls_by_batch.setdefault(c.batch_id, []).append(c)
        if c.question_id is not None:
            calls_by_q.setdefault(c.question_id, []).append(c)

    results: list[dict[str, Any]] = []
    handled_batch_ids: set[int] = set()

    if purpose in ("eval", None):
        baseline_batch = find_baseline_eval_batch(db, baseline_batch_id=baseline_batch_id)
        if baseline_batch is not None and baseline_batch.id in rows_by_batch:
            baseline_rows = rows_by_batch[baseline_batch.id]
            baseline_version = versions_by_id[baseline_batch.pipeline_version_id]
            handled_batch_ids.add(baseline_batch.id)

            # 1) Baseline v0 row — ALWAYS from the single baseline_batch, ALWAYS all accepted.
            results.append(
                _build_report_entry(
                    version_name=baseline_version.name,
                    enabled_filters=[],
                    source_rows=baseline_rows,
                    fr_by_q=fr_by_q,
                    calls_by_batch=calls_by_batch,
                    calls_by_q=calls_by_q,
                )
            )

            # 2) Cumulative v1-v4 rows replayed on the exact same frozen baseline_batch.
            for ver in versions:
                if ver.id == baseline_version.id or _is_baseline_version(ver):
                    continue
                if ver.name == "demo_seed":
                    continue
                results.append(
                    _build_report_entry(
                        version_name=ver.name,
                        enabled_filters=list(ver.enabled_filters or []),
                        source_rows=baseline_rows,
                        fr_by_q=fr_by_q,
                        calls_by_batch=calls_by_batch,
                        calls_by_q=calls_by_q,
                    )
                )

    # 3) Any other batch (e.g. a later fresh eval confirmation batch, or dev/live batches)
    # gets its own separate row(s) and NEVER mixes into baseline v0 or cumulative ablations.
    canonical_filter_order = ["grounding", "blind_solver", "dedup", "quality"]
    for bid in sorted(rows_by_batch.keys()):
        if bid in handled_batch_ids:
            continue
        batch_rows = rows_by_batch[bid]
        batch_obj = batch_rows[0][1]
        ver = versions_by_id.get(batch_obj.pipeline_version_id)
        if ver is None or ver.name == "demo_seed":
            continue
        base_name = f"{ver.name} [batch #{bid}]"
        if batch_obj.label:
            base_name = f"{ver.name} [batch #{bid}: {batch_obj.label}]"

        # Detect which filters actually ran on this batch (via stored FilterResult rows).
        present_filters_set: set[str] = set()
        for q, _b, _lbl in batch_rows:
            present_filters_set.update(fr_by_q.get(q.id, {}).keys())
        applied_filters = [f for f in canonical_filter_order if f in present_filters_set] + sorted(
            f for f in present_filters_set if f not in canonical_filter_order
        )

        configured_filters = list(ver.enabled_filters or [])

        # Always report the unfiltered view for baseline-stored fresh eval batches
        # (and emit the filtered view too whenever filters have run on that batch).
        if not configured_filters:
            results.append(
                _build_report_entry(
                    version_name=f"{base_name} (unfiltered)" if applied_filters else base_name,
                    enabled_filters=[],
                    source_rows=batch_rows,
                    fr_by_q=fr_by_q,
                    calls_by_batch=calls_by_batch,
                    calls_by_q=calls_by_q,
                )
            )
            if applied_filters:
                results.append(
                    _build_report_entry(
                        version_name=f"{base_name} (filtered)",
                        enabled_filters=applied_filters,
                        source_rows=batch_rows,
                        fr_by_q=fr_by_q,
                        calls_by_batch=calls_by_batch,
                        calls_by_q=calls_by_q,
                    )
                )
        else:
            results.append(
                _build_report_entry(
                    version_name=base_name,
                    enabled_filters=configured_filters,
                    source_rows=batch_rows,
                    fr_by_q=fr_by_q,
                    calls_by_batch=calls_by_batch,
                    calls_by_q=calls_by_q,
                )
            )

    return results
