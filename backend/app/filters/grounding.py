from dataclasses import dataclass
import json
import re
from typing import Any

from pydantic import BaseModel, Field
from sqlalchemy.orm import Session

from app.config import get_settings
from app.llm import LLMClient
from app.models import Question, Topic


class GroundingLLMResponse(BaseModel):
    supported: bool = Field(description="True only if the evidence quote directly supports the marked answer.")
    reason: str = Field(default="", description="Brief justification.")


@dataclass
class FilterOutcome:
    filter_name: str
    passed: bool
    reason: str
    raw_response: str | None = None
    latency_ms: int | None = None


def normalize_whitespace(text: str) -> str:
    """Collapse all whitespace runs into single spaces and strip ends."""
    return re.sub(r"\s+", " ", text or "").strip()


def quote_in_source(evidence_quote: str, source_text: str) -> bool:
    q = normalize_whitespace(evidence_quote)
    s = normalize_whitespace(source_text)
    if not q or not s:
        return False
    return q in s


def check_grounding(
    question: Question,
    topic: Topic,
    *,
    llm_client: LLMClient,
    model: str,
    db: Session,
) -> FilterOutcome:
    """v1 Grounding: deterministic quote substring check, then LLM support check."""
    if not quote_in_source(question.evidence_quote, topic.source_text):
        return FilterOutcome(
            filter_name="grounding",
            passed=False,
            reason="evidence_quote not found verbatim in source_text (after whitespace normalization).",
            raw_response=json.dumps({"stage": "substring_match", "matched": False}),
            latency_ms=0,
        )

    prompt_path = get_settings().prompts_dir / "v1_grounding_check.txt"
    template = prompt_path.read_text(encoding="utf-8")
    opts = list(question.options)
    prompt = template.format(
        evidence_quote=question.evidence_quote,
        question=question.text,
        opt0=opts[0],
        opt1=opts[1],
        opt2=opts[2],
        opt3=opts[3],
        correct_index=question.correct_index,
        correct_option=opts[question.correct_index],
    )
    res = llm_client.generate_json(
        prompt=prompt,
        schema=GroundingLLMResponse,
        model=model,
        purpose="grounding",
        temperature=0.0,
        db=db,
        batch_id=question.batch_id,
        question_id=question.id,
    )
    verdict: GroundingLLMResponse = (
        res.parsed
        if isinstance(res.parsed, GroundingLLMResponse)
        else GroundingLLMResponse.model_validate_json(res.text)
    )
    raw = json.dumps(verdict.model_dump())
    if not verdict.supported:
        return FilterOutcome(
            filter_name="grounding",
            passed=False,
            reason=f"quote does not support marked answer: {verdict.reason or 'unsupported'}",
            raw_response=raw,
            latency_ms=res.latency_ms,
        )
    return FilterOutcome(
        filter_name="grounding",
        passed=True,
        reason=verdict.reason or "Evidence quote found and supports the marked answer.",
        raw_response=raw,
        latency_ms=res.latency_ms,
    )
