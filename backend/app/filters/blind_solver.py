import json

from pydantic import BaseModel, Field
from sqlalchemy.orm import Session

from app.config import get_settings
from app.filters.grounding import FilterOutcome
from app.llm import LLMClient
from app.models import Question, Topic


class BlindSolverResponse(BaseModel):
    defensible_indices: list[int] = Field(
        description="All option indices (0-3) that are defensibly correct."
    )
    reason: str = Field(default="", description="Brief reasoning.")


def check_blind_solver(
    question: Question,
    topic: Topic,
    *,
    llm_client: LLMClient,
    model: str,
    db: Session,
) -> FilterOutcome:
    """v2 Blind solver: accept iff exactly one option is defensible and it matches correct_index."""
    prompt_path = get_settings().prompts_dir / "v2_blind_solver.txt"
    template = prompt_path.read_text(encoding="utf-8")
    opts = list(question.options)
    prompt = template.format(
        source_text=topic.source_text,
        question=question.text,
        opt0=opts[0],
        opt1=opts[1],
        opt2=opts[2],
        opt3=opts[3],
    )
    res = llm_client.generate_json(
        prompt=prompt,
        schema=BlindSolverResponse,
        model=model,
        purpose="blind_solver",
        temperature=0.0,
        db=db,
        batch_id=question.batch_id,
        question_id=question.id,
    )
    verdict: BlindSolverResponse = (
        res.parsed
        if isinstance(res.parsed, BlindSolverResponse)
        else BlindSolverResponse.model_validate_json(res.text)
    )
    unique_valid = sorted({i for i in verdict.defensible_indices if 0 <= i <= 3})
    raw = json.dumps({"defensible_indices": unique_valid, "reason": verdict.reason})

    if len(unique_valid) == 0:
        return FilterOutcome(
            filter_name="blind_solver",
            passed=False,
            reason=f"no defensible option found: {verdict.reason}",
            raw_response=raw,
            latency_ms=res.latency_ms,
        )
    if len(unique_valid) > 1:
        return FilterOutcome(
            filter_name="blind_solver",
            passed=False,
            reason=f"multiple defensible options {unique_valid}: {verdict.reason}",
            raw_response=raw,
            latency_ms=res.latency_ms,
        )
    if unique_valid[0] != question.correct_index:
        return FilterOutcome(
            filter_name="blind_solver",
            passed=False,
            reason=(
                f"solver picked option {unique_valid[0]} but marked answer is "
                f"{question.correct_index}: {verdict.reason}"
            ),
            raw_response=raw,
            latency_ms=res.latency_ms,
        )
    return FilterOutcome(
        filter_name="blind_solver",
        passed=True,
        reason=verdict.reason or "Exactly one defensible option matches the marked answer.",
        raw_response=raw,
        latency_ms=res.latency_ms,
    )
