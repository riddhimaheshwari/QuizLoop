import hashlib
from pathlib import Path
import random
from typing import Literal

from pydantic import BaseModel, Field, field_validator, model_validator


class GeneratedQuestionSchema(BaseModel):
    question: str = Field(min_length=10, description="Multiple-choice question text.")
    options: list[str] = Field(min_length=4, max_length=4, description="Exactly 4 distinct options.")
    correct_index: int = Field(ge=0, le=3, description="0-based index of the correct option.")
    explanation: str = Field(min_length=5, description="Brief explanation of why the answer is right.")
    evidence_quote: str = Field(min_length=5, description="Exact supporting quote from the source text.")
    difficulty: Literal["easy", "medium", "hard"] = Field(default="medium")

    @field_validator("question", "explanation", "evidence_quote")
    @classmethod
    def _strip_non_empty(cls, value: str) -> str:
        cleaned = value.strip()
        if not cleaned:
            raise ValueError("Field cannot be empty or whitespace.")
        return cleaned

    @field_validator("options")
    @classmethod
    def _validate_distinct_options(cls, options: list[str]) -> list[str]:
        if len(options) != 4:
            raise ValueError("Exactly 4 options are required.")
        cleaned = [opt.strip() for opt in options]
        if any(not opt for opt in cleaned):
            raise ValueError("Options cannot be empty or whitespace.")
        normalized = [opt.casefold() for opt in cleaned]
        if len(set(normalized)) != 4:
            raise ValueError("All 4 options must be distinct.")
        return cleaned

    @model_validator(mode="after")
    def _check_index_bounds(self) -> "GeneratedQuestionSchema":
        if not (0 <= self.correct_index < len(self.options)):
            raise ValueError("correct_index must be between 0 and 3.")
        return self


def shuffle_options(
    options: list[str],
    correct_index: int,
    rng: random.Random | None = None,
) -> tuple[list[str], int]:
    """Shuffle option order while keeping correct_index pointing to the same answer text."""
    if not (0 <= correct_index < len(options)):
        raise ValueError("correct_index out of range.")
    correct_answer = options[correct_index]
    indices = list(range(len(options)))
    (rng or random).shuffle(indices)
    shuffled = [options[i] for i in indices]
    new_correct_index = indices.index(correct_index)
    assert shuffled[new_correct_index] == correct_answer
    return shuffled, new_correct_index


def load_prompt(path: Path) -> tuple[str, str]:
    """Load a versioned prompt file and return (template_text, sha256_hex)."""
    content = path.read_text(encoding="utf-8")
    digest = hashlib.sha256(content.encode("utf-8")).hexdigest()
    return content, digest
