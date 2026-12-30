import json
from typing import Literal

from pydantic import BaseModel, Field
from sqlalchemy.orm import Session

from app.config import get_settings
from app.filters.grounding import FilterOutcome
from app.llm import LLMClient
from app.models import Question

QualityIssue = Literal["ambiguous", "trivial", "giveaway_wording"]


class QualityRubricResponse(BaseModel):
    passed: bool = Field(description="True only if none of the quality defects are present.")
    issues: list[QualityIssue] = Field(default_factory=list)
    reason: str = Field(default="")


def check_quality(
    question: Question,
    *,
    llm_client: LLMClient,
    model: str,
    db: Session,
) -> FilterOutcome:
    """v4 Quality rubric: reject ambiguous, trivial, or giveaway-worded questions."""
    prompt_path = get_settings().prompts_dir / "v4_quality_rubric.txt"
    template = prompt_path.read_text(encoding="utf-8")
    opts = list(question.options)
    prompt = template.format(
        question=question.text,
        opt0=opts[0],
        opt1=opts[1],
        opt2=opts[2],
        opt3=opts[3],
        correct_option=opts[question.correct_index],
    )
    res = llm_client.generate_json(
        prompt=prompt,
        schema=QualityRubricResponse,
        model=model,
        purpose="quality",
        temperature=0.0,
        db=db,
        batch_id=question.batch_id,
        question_id=question.id,
    )
    verdict: QualityRubricResponse = (
        res.parsed
        if isinstance(res.parsed, QualityRubricResponse)
        else QualityRubricResponse.model_validate_json(res.text)
    )
    raw = json.dumps(verdict.model_dump())
    if not verdict.passed or verdict.issues:
        issues_str = ", ".join(verdict.issues) if verdict.issues else "quality_issue"
        return FilterOutcome(
            filter_name="quality",
            passed=False,
            reason=f"quality rubric failed ({issues_str}): {verdict.reason}",
            raw_response=raw,
            latency_ms=res.latency_ms,
        )
    return FilterOutcome(
        filter_name="quality",
        passed=True,
        reason=verdict.reason or "Passed quality rubric.",
        raw_response=raw,
        latency_ms=res.latency_ms,
    )
