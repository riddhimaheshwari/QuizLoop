import random
import pytest
from pydantic import ValidationError

from app.generation.validator import GeneratedQuestionSchema, shuffle_options


def _valid_payload() -> dict:
    return {
        "question": "Which planet is known as the Red Planet?",
        "options": ["Mars", "Venus", "Jupiter", "Mercury"],
        "correct_index": 0,
        "explanation": "Mars appears reddish due to iron oxide on its surface.",
        "evidence_quote": "Mars is often called the Red Planet.",
        "difficulty": "easy",
    }


def test_valid_question_schema_passes():
    q = GeneratedQuestionSchema.model_validate(_valid_payload())
    assert q.correct_index == 0
    assert len(q.options) == 4


def test_rejects_wrong_option_count():
    payload = _valid_payload()
    payload["options"] = ["Mars", "Venus", "Jupiter"]
    with pytest.raises(ValidationError):
        GeneratedQuestionSchema.model_validate(payload)


def test_rejects_duplicate_options_case_insensitive():
    payload = _valid_payload()
    payload["options"] = ["Mars", "mars", "Jupiter", "Mercury"]
    with pytest.raises(ValidationError):
        GeneratedQuestionSchema.model_validate(payload)


def test_rejects_out_of_range_correct_index():
    payload = _valid_payload()
    payload["correct_index"] = 4
    with pytest.raises(ValidationError):
        GeneratedQuestionSchema.model_validate(payload)


def test_rejects_empty_option():
    payload = _valid_payload()
    payload["options"] = ["Mars", "   ", "Jupiter", "Mercury"]
    with pytest.raises(ValidationError):
        GeneratedQuestionSchema.model_validate(payload)


def test_shuffle_options_preserves_correct_answer_across_seeds():
    options = ["Alpha", "Beta", "Gamma", "Delta"]
    correct_index = 2  # "Gamma"
    seen_positions = set()
    for seed in range(30):
        shuffled, new_idx = shuffle_options(options, correct_index, rng=random.Random(seed))
        assert shuffled[new_idx] == "Gamma"
        assert set(shuffled) == set(options)
        seen_positions.add(new_idx)
    assert len(seen_positions) == 4
