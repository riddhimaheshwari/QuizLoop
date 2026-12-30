import json
import math

from sqlalchemy.orm import Session

from app.filters.grounding import FilterOutcome
from app.llm import LLMClient
from app.models import Question

DEFAULT_DEDUP_THRESHOLD = 0.88


def cosine_similarity(vec_a: list[float], vec_b: list[float]) -> float:
    """Compute cosine similarity in pure Python (no numpy dependency)."""
    if not vec_a or not vec_b or len(vec_a) != len(vec_b):
        return 0.0
    dot = sum(a * b for a, b in zip(vec_a, vec_b))
    norm_a = math.sqrt(sum(a * a for a in vec_a))
    norm_b = math.sqrt(sum(b * b for b in vec_b))
    if norm_a == 0.0 or norm_b == 0.0:
        return 0.0
    return dot / (norm_a * norm_b)


def question_answer_text(question: Question) -> str:
    opts = list(question.options)
    answer = opts[question.correct_index] if 0 <= question.correct_index < len(opts) else ""
    return f"{question.text}\nAnswer: {answer}"


def ensure_embedding(
    question: Question,
    *,
    llm_client: LLMClient,
    model: str,
    db: Session,
) -> tuple[list[float], int]:
    """Return cached embedding vector for a question, fetching from Gemini only if missing."""
    if question.embedding:
        return list(question.embedding), 0
    res = llm_client.embed_texts(
        texts=[question_answer_text(question)],
        model=model,
        purpose="embed",
        db=db,
        batch_id=question.batch_id,
        question_id=question.id,
    )
    vec = res.embeddings[0]
    question.embedding = vec
    db.commit()
    return vec, res.latency_ms


def check_dedup(
    question: Question,
    *,
    accepted_vectors: list[tuple[int, list[float]]],
    threshold: float = DEFAULT_DEDUP_THRESHOLD,
    llm_client: LLMClient,
    model: str,
    db: Session,
) -> tuple[FilterOutcome, list[float]]:
    """v3 Deduplication: reject if cosine similarity to any earlier accepted question >= threshold."""
    vec, latency_ms = ensure_embedding(question, llm_client=llm_client, model=model, db=db)

    best_sim = -1.0
    best_match_id: int | None = None
    for other_id, other_vec in accepted_vectors:
        sim = cosine_similarity(vec, other_vec)
        if sim > best_sim:
            best_sim = sim
            best_match_id = other_id

    raw = json.dumps(
        {
            "max_similarity": round(best_sim, 5) if best_match_id is not None else None,
            "closest_question_id": best_match_id,
            "threshold": threshold,
        }
    )

    if best_match_id is not None and best_sim >= threshold:
        return (
            FilterOutcome(
                filter_name="dedup",
                passed=False,
                reason=f"near-duplicate of Q#{best_match_id} (cosine={best_sim:.3f} >= {threshold:.3f})",
                raw_response=raw,
                latency_ms=latency_ms,
            ),
            vec,
        )
    return (
        FilterOutcome(
            filter_name="dedup",
            passed=True,
            reason=(
                f"unique (max cosine={best_sim:.3f} < {threshold:.3f})"
                if best_match_id is not None
                else "unique (first question in pool)"
            ),
            raw_response=raw,
            latency_ms=latency_ms,
        ),
        vec,
    )
