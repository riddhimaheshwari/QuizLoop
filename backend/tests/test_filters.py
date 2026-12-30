from sqlalchemy.orm import sessionmaker

from app.db import Base, create_db_engine
from app.filters.blind_solver import BlindSolverResponse, check_blind_solver
from app.filters.dedup import check_dedup, cosine_similarity
from app.filters.grounding import GroundingLLMResponse, check_grounding, quote_in_source
from app.filters.quality import QualityRubricResponse, check_quality
from app.llm import EmbedResult, LLMResult
from app.models import Batch, PipelineVersion, Question, Topic


def _seed_question(tmp_path):
    eng = create_db_engine(f"sqlite:///{(tmp_path / 'filters.db').as_posix()}")
    Base.metadata.create_all(bind=eng)
    db = sessionmaker(bind=eng, autoflush=False, autocommit=False)()
    topic = Topic(
        title="Apollo 11",
        category="science_and_tech",
        source_text="Apollo 11 was the American spaceflight that first landed humans on the Moon in July 1969.",
        source_url="https://en.wikipedia.org/wiki/Apollo_11",
        status="accepted",
    )
    ver = PipelineVersion(name="v0_test", prompt_hash="h", models={}, enabled_filters=[], settings={})
    db.add_all([topic, ver])
    db.commit()
    batch = Batch(pipeline_version_id=ver.id, purpose="eval")
    db.add(batch)
    db.commit()
    q = Question(
        batch_id=batch.id,
        topic_id=topic.id,
        text="In which month and year did Apollo 11 land humans on the Moon?",
        options=["July 1969", "June 1968", "July 1970", "August 1969"],
        correct_index=0,
        explanation="Apollo 11 landed in July 1969.",
        evidence_quote="first landed humans on the   Moon in\nJuly 1969.",
        difficulty="easy",
        status="accepted",
    )
    db.add(q)
    db.commit()
    return eng, db, topic, q


class StubLLM:
    def __init__(self, parsed=None, embeddings=None):
        self.parsed = parsed
        self.embeddings = embeddings or [[1.0, 0.0, 0.0]]

    def generate_json(self, **kwargs):
        return LLMResult(text="{}", parsed=self.parsed, model="stub-solver", latency_ms=5)

    def embed_texts(self, **kwargs):
        return EmbedResult(embeddings=self.embeddings, model="stub-embed", latency_ms=5)


def test_grounding_whitespace_and_llm_check(tmp_path):
    eng, db, topic, q = _seed_question(tmp_path)
    try:
        assert quote_in_source(q.evidence_quote, topic.source_text) is True

        ok = check_grounding(q, topic, llm_client=StubLLM(GroundingLLMResponse(supported=True, reason="clear")), model="m", db=db)
        assert ok.passed is True

        bad_llm = check_grounding(q, topic, llm_client=StubLLM(GroundingLLMResponse(supported=False, reason="nope")), model="m", db=db)
        assert bad_llm.passed is False

        q.evidence_quote = "This quote is fabricated and not in the source."
        bad_sub = check_grounding(q, topic, llm_client=StubLLM(GroundingLLMResponse(supported=True)), model="m", db=db)
        assert bad_sub.passed is False
        assert "not found" in bad_sub.reason
    finally:
        db.close()
        eng.dispose()


def test_blind_solver_accepts_only_unique_match(tmp_path):
    eng, db, topic, q = _seed_question(tmp_path)
    try:
        pass_res = check_blind_solver(q, topic, llm_client=StubLLM(BlindSolverResponse(defensible_indices=[0], reason="exact")), model="m", db=db)
        assert pass_res.passed is True

        multi_res = check_blind_solver(q, topic, llm_client=StubLLM(BlindSolverResponse(defensible_indices=[0, 2], reason="both")), model="m", db=db)
        assert multi_res.passed is False
        assert "multiple" in multi_res.reason

        wrong_res = check_blind_solver(q, topic, llm_client=StubLLM(BlindSolverResponse(defensible_indices=[1], reason="other")), model="m", db=db)
        assert wrong_res.passed is False
        assert "marked answer" in wrong_res.reason

        none_res = check_blind_solver(q, topic, llm_client=StubLLM(BlindSolverResponse(defensible_indices=[], reason="none")), model="m", db=db)
        assert none_res.passed is False
    finally:
        db.close()
        eng.dispose()


def test_dedup_cosine_and_threshold(tmp_path):
    assert round(cosine_similarity([1.0, 0.0], [1.0, 0.0]), 5) == 1.0
    assert round(cosine_similarity([1.0, 0.0], [0.0, 1.0]), 5) == 0.0

    eng, db, _, q = _seed_question(tmp_path)
    try:
        outcome_dup, _ = check_dedup(
            q,
            accepted_vectors=[(99, [0.95, 0.312, 0.0])],
            threshold=0.90,
            llm_client=StubLLM(embeddings=[[1.0, 0.0, 0.0]]),
            model="embed",
            db=db,
        )
        assert outcome_dup.passed is False

        outcome_ok, _ = check_dedup(
            q,
            accepted_vectors=[(99, [0.95, 0.312, 0.0])],
            threshold=0.99,
            llm_client=StubLLM(embeddings=[[1.0, 0.0, 0.0]]),
            model="embed",
            db=db,
        )
        assert outcome_ok.passed is True
    finally:
        db.close()
        eng.dispose()


def test_quality_rubric_filter(tmp_path):
    eng, db, _, q = _seed_question(tmp_path)
    try:
        ok = check_quality(q, llm_client=StubLLM(QualityRubricResponse(passed=True, issues=[], reason="good")), model="m", db=db)
        assert ok.passed is True

        bad = check_quality(q, llm_client=StubLLM(QualityRubricResponse(passed=False, issues=["giveaway_wording"], reason="reveals answer")), model="m", db=db)
        assert bad.passed is False
        assert "giveaway_wording" in bad.reason
    finally:
        db.close()
        eng.dispose()
