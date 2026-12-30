"""Optional separate experiment: compare an LLM judge against completed human labels.

NEVER writes to the `labels` table. Run only AFTER you have finished human labelling.

Usage (from backend/):
    .venv/Scripts/python.exe -m app.eval.llm_judge
"""

import argparse
import json
from typing import Literal

from pydantic import BaseModel, Field
from sqlalchemy import select

from app.config import get_settings
from app.db import SessionLocal, init_db
from app.llm import GeminiLLMClient
from app.models import Label, Question, Topic


class JudgeVerdict(BaseModel):
    verdict: Literal["pass", "fail"]
    reason: str = Field(default="")


def compute_agreement(pairs: list[tuple[str, str]]) -> dict[str, object]:
    """Compute raw agreement and Cohen's kappa for (human, judge) binary pass/fail pairs."""
    n = len(pairs)
    if n == 0:
        return {"n": 0, "agreement": None, "cohens_kappa": None}
    agree = sum(1 for h, j in pairs if h == j)
    po = agree / n
    h_pass = sum(1 for h, _ in pairs if h == "pass") / n
    j_pass = sum(1 for _, j in pairs if j == "pass") / n
    pe = (h_pass * j_pass) + ((1 - h_pass) * (1 - j_pass))
    kappa = (po - pe) / (1 - pe) if (1 - pe) > 0 else 1.0
    return {"n": n, "agreement": round(po, 4), "cohens_kappa": round(kappa, 4)}


def main() -> None:
    parser = argparse.ArgumentParser(description="Compare LLM judge to human labels (read-only)")
    parser.add_argument("--model", default=None)
    args = parser.parse_args()

    init_db()
    settings = get_settings()
    model = args.model or settings.solver_model or settings.generation_model
    if not model:
        raise ValueError("Set SOLVER_MODEL or pass --model.")

    client = GeminiLLMClient()
    pairs: list[tuple[str, str]] = []

    with SessionLocal() as db:
        rows = db.execute(
            select(Question, Topic, Label)
            .join(Topic, Question.topic_id == Topic.id)
            .join(Label, Label.question_id == Question.id)
            .where(Question.is_demo.is_(False), Label.verdict.in_(["pass", "fail"]))
        ).all()

        for q, topic, lbl in rows:
            prompt = (
                "Judge whether this multiple-choice trivia question is high quality and strictly "
                "supported by the Wikipedia summary (pass) or flawed (fail).\n\n"
                f"Source:\n{topic.source_text}\n\n"
                f"Question: {q.text}\n"
                f"Options: {json.dumps(q.options)}\n"
                f"Marked answer index: {q.correct_index}\n"
                f"Explanation: {q.explanation}\n"
            )
            res = client.generate_json(
                prompt=prompt,
                schema=JudgeVerdict,
                model=model,
                purpose="llm_judge_experiment",
                temperature=0.0,
                db=db,
                question_id=q.id,
            )
            verdict = (
                res.parsed
                if isinstance(res.parsed, JudgeVerdict)
                else JudgeVerdict.model_validate_json(res.text)
            )
            pairs.append((lbl.verdict, verdict.verdict))

    result = compute_agreement(pairs)
    out = get_settings().reports_dir / "llm_judge_agreement.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
