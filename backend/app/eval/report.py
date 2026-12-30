"""Generate Markdown and CSV evaluation reports from real (non-demo) labels.

Run from backend/:
    .venv/Scripts/python.exe -m app.eval.report
    .venv/Scripts/python.exe -m app.eval.report --purpose eval
"""

import argparse
import csv
from pathlib import Path
from typing import Any

from app.config import get_settings
from app.db import SessionLocal, init_db
from app.eval.metrics import FAILURE_TYPES, compute_all_reports


def _fmt_pct(val: float | None) -> str:
    return "n/a" if val is None else f"{val * 100:.1f}%"


def _fmt_num(val: float | None, decimals: int = 4) -> str:
    return "n/a" if val is None else f"{val:.{decimals}f}"


def render_markdown_report(metrics_list: list[dict[str, Any]]) -> str:
    lines = [
        "# QuizLoop Evaluation Report",
        "",
        "> Generated strictly from real non-demo data (`is_demo = false`). "
        "`unsure` verdicts are excluded from error rates and reported separately.",
        "",
    ]
    if not metrics_list:
        lines.append("_No non-demo evaluation questions or labels exist yet._")
        return "\n".join(lines) + "\n"

    lines.extend(
        [
            "## Summary by Pipeline Version",
            "",
            "| Version | Filters | Total Q | Accepted | Rejected | Labelled (Decided / Unsure) | Faulty Rate (95% Wilson CI) | Rejection Rate | False Rejection Rate | Filter Precision | Filter Recall | Cost / Acc Q | Latency / Acc Q |",
            "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
        ]
    )
    for m in metrics_list:
        if m["faulty_rate"] is None:
            faulty_cell = "n/a"
        else:
            faulty_cell = (
                f"{_fmt_pct(m['faulty_rate'])} "
                f"({_fmt_pct(m['wilson_95_low'])}–{_fmt_pct(m['wilson_95_high'])})"
            )
        filters_str = ", ".join(m["enabled_filters"]) if m["enabled_filters"] else "none"
        cost_str = f"${m['cost_per_accepted_usd']:.5f}" if m["cost_per_accepted_usd"] is not None else "n/a"
        lat_str = f"{m['latency_per_accepted_ms']:.0f} ms" if m["latency_per_accepted_ms"] is not None else "n/a"
        lines.append(
            f"| {m['version_name']} | {filters_str} | {m['total_questions']} | "
            f"{m['accepted_count']} | {m['rejected_count']} | "
            f"{m['labelled_total']} ({m['decided_count']} / {m['unsure_count']}) | "
            f"{faulty_cell} | {_fmt_pct(m['rejection_rate'])} | "
            f"{_fmt_pct(m['false_rejection_rate'])} ({m['false_rejection_count']}/{m['rejected_decided_count']}) | "
            f"{_fmt_pct(m['filter_precision'])} | {_fmt_pct(m['filter_recall'])} | "
            f"{cost_str} | {lat_str} |"
        )

    lines.extend(["", "## Failure Type Breakdown (Accepted Decided Questions)", ""])
    header = "| Version | " + " | ".join(FAILURE_TYPES) + " |"
    sep = "| --- | " + " | ".join(["---:"] * len(FAILURE_TYPES)) + " |"
    lines.extend([header, sep])
    for m in metrics_list:
        cells = []
        for ft in FAILURE_TYPES:
            info = m["failure_types"][ft]
            cells.append(f"{_fmt_pct(info['rate'])} ({info['count']})")
        lines.append(f"| {m['version_name']} | " + " | ".join(cells) + " |")

    lines.extend(["", "## Error Analysis (Up to 10 Real Leaked Failures)", ""])
    latest = metrics_list[-1]
    leaked = latest["leaked_failures"]
    if not leaked:
        lines.append(f"_No labelled accepted failures found for `{latest['version_name']}` yet._")
    else:
        lines.append(f"Showing leaked accepted failures for `{latest['version_name']}`:")
        lines.append("")
        for idx, item in enumerate(leaked, start=1):
            fts = ", ".join(item["failure_types"]) if item["failure_types"] else "unspecified"
            note = f" — Note: {item['note']}" if item["note"] else ""
            lines.append(
                f"{idx}. **Q#{item['question_id']}** ({item['topic_title']}): "
                f"{item['text']} — *Types:* `{fts}`{note} ([source]({item['source_url']}))"
            )

    return "\n".join(lines) + "\n"


def write_reports(
    metrics_list: list[dict[str, Any]],
    output_dir: Path | None = None,
) -> tuple[Path, Path]:
    out = output_dir or get_settings().reports_dir
    out.mkdir(parents=True, exist_ok=True)
    md_path = out / "eval_report.md"
    csv_path = out / "eval_report.csv"

    md_path.write_text(render_markdown_report(metrics_list), encoding="utf-8")

    fieldnames = [
        "version_name",
        "enabled_filters",
        "total_questions",
        "accepted_count",
        "rejected_count",
        "labelled_total",
        "decided_count",
        "unsure_count",
        "accepted_decided_count",
        "accepted_fail_count",
        "faulty_rate",
        "wilson_95_low",
        "wilson_95_high",
        "rejection_rate",
        "false_rejection_count",
        "rejected_decided_count",
        "false_rejection_rate",
        "filter_precision",
        "filter_recall",
        "cost_per_accepted_usd",
        "latency_per_accepted_ms",
    ] + [f"failure_{ft.replace(' ', '_')}_rate" for ft in FAILURE_TYPES]

    with csv_path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for m in metrics_list:
            row: dict[str, Any] = {
                "version_name": m["version_name"],
                "enabled_filters": ",".join(m["enabled_filters"]),
                "total_questions": m["total_questions"],
                "accepted_count": m["accepted_count"],
                "rejected_count": m["rejected_count"],
                "labelled_total": m["labelled_total"],
                "decided_count": m["decided_count"],
                "unsure_count": m["unsure_count"],
                "accepted_decided_count": m["accepted_decided_count"],
                "accepted_fail_count": m["accepted_fail_count"],
                "faulty_rate": _fmt_num(m["faulty_rate"]),
                "wilson_95_low": _fmt_num(m["wilson_95_low"]),
                "wilson_95_high": _fmt_num(m["wilson_95_high"]),
                "rejection_rate": _fmt_num(m["rejection_rate"]),
                "false_rejection_count": m["false_rejection_count"],
                "rejected_decided_count": m["rejected_decided_count"],
                "false_rejection_rate": _fmt_num(m["false_rejection_rate"]),
                "filter_precision": _fmt_num(m["filter_precision"]),
                "filter_recall": _fmt_num(m["filter_recall"]),
                "cost_per_accepted_usd": _fmt_num(m["cost_per_accepted_usd"], 6),
                "latency_per_accepted_ms": _fmt_num(m["latency_per_accepted_ms"], 1),
            }
            for ft in FAILURE_TYPES:
                row[f"failure_{ft.replace(' ', '_')}_rate"] = _fmt_num(m["failure_types"][ft]["rate"])
            writer.writerow(row)

    return md_path, csv_path


def main() -> None:
    parser = argparse.ArgumentParser(description="Regenerate QuizLoop evaluation reports")
    parser.add_argument("--purpose", default="eval", choices=["eval", "dev", "live", "all"])
    args = parser.parse_args()

    init_db()
    purpose = None if args.purpose == "all" else args.purpose
    with SessionLocal() as db:
        metrics = compute_all_reports(db, purpose=purpose)
    md_path, csv_path = write_reports(metrics)
    print(f"Wrote {md_path} and {csv_path}")


if __name__ == "__main__":
    main()
