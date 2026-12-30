from fastapi.testclient import TestClient
import pytest
from sqlalchemy import select
from sqlalchemy.orm import sessionmaker

from app.bandit.next_round import allocate_category_counts, generate_next_live_round
from app.bandit.thompson import CategoryPosterior
from app.db import Base, create_db_engine, get_db
from app.eval.metrics import compute_all_reports
from app.eval.sample import draw_and_save_label_sample, has_saved_label_sample
from app.filters.blind_solver import BlindSolverResponse
from app.filters.grounding import GroundingLLMResponse
from app.filters.pipeline import ALL_FILTERS
from app.filters.quality import QualityRubricResponse
from app.generation.validator import GeneratedQuestionSchema
from app.llm import EmbedResult, LLMResult
from app.main import app
from app.models import Batch, FilterResult, Label, PipelineVersion, Question, Topic


def _make_db(tmp_path):
    eng = create_db_engine(f"sqlite:///{(tmp_path / 'guards.db').as_posix()}")
    Base.metadata.create_all(bind=eng)
    return eng, sessionmaker(bind=eng, autoflush=False, autocommit=False)()


def test_v0_baseline_metrics_ignores_overwritten_status(tmp_path):
    eng, db = _make_db(tmp_path)
    try:
        topic = Topic(
            title="Mars",
            category="science_and_tech",
            source_text="Mars is the fourth planet from the Sun.",
            source_url="https://en.wikipedia.org/wiki/Mars",
            status="accepted",
        )
        v0 = PipelineVersion(name="v0_baseline", prompt_hash="p0", models={}, enabled_filters=[], settings={})
        v1 = PipelineVersion(name="v1_grounding", prompt_hash="p0", models={}, enabled_filters=["grounding"], settings={})
        db.add_all([topic, v0, v1])
        db.commit()

        batch = Batch(pipeline_version_id=v0.id, purpose="eval", label="frozen v0")
        db.add(batch)
        db.commit()

        # Simulate filters having already overwritten q1.status = "rejected"
        q1 = Question(
            batch_id=batch.id,
            topic_id=topic.id,
            text="Bad Q1?",
            options=["a", "b", "c", "d"],
            correct_index=0,
            explanation="e",
            evidence_quote="bad quote",
            status="rejected",
            rejection_filter="grounding",
        )
        q2 = Question(
            batch_id=batch.id,
            topic_id=topic.id,
            text="Good Q2?",
            options=["a", "b", "c", "d"],
            correct_index=0,
            explanation="e",
            evidence_quote="Mars is the fourth planet",
            status="accepted",
        )
        db.add_all([q1, q2])
        db.commit()

        db.add_all(
            [
                FilterResult(question_id=q1.id, filter_name="grounding", passed=False, reason="missing quote"),
                FilterResult(question_id=q2.id, filter_name="grounding", passed=True, reason="ok"),
                Label(question_id=q1.id, verdict="fail", failure_types=["unsupported by source"]),
                Label(question_id=q2.id, verdict="pass", failure_types=[]),
            ]
        )
        db.commit()

        reports = {r["version_name"]: r for r in compute_all_reports(db, purpose="eval")}
        assert reports["v0_baseline"]["accepted_count"] == 2
        assert reports["v0_baseline"]["rejected_count"] == 0
        assert reports["v0_baseline"]["faulty_rate"] == 0.5

        assert reports["v1_grounding"]["accepted_count"] == 1
        assert reports["v1_grounding"]["rejected_count"] == 1
        assert reports["v1_grounding"]["faulty_rate"] == 0.0
    finally:
        db.close()
        eng.dispose()


def test_label_sample_only_from_v0_eval_batch_and_before_filters(tmp_path, monkeypatch):
    monkeypatch.setenv("ADMIN_TOKEN", "tok-guard")
    eng, db = _make_db(tmp_path)
    try:
        # Redirect data_dir to tmp_path so sample files don't touch real data/
        import app.eval.sample as sample_mod

        class FakeSettings:
            data_dir = tmp_path

        monkeypatch.setattr(sample_mod, "get_settings", lambda: FakeSettings())

        topic = Topic(title="T", category="history", source_text="History text " * 20, source_url="https://example.com", status="accepted")
        v0 = PipelineVersion(name="v0_baseline", prompt_hash="p0", models={}, enabled_filters=[], settings={})
        v4 = PipelineVersion(name="v4_quality", prompt_hash="p0", models={}, enabled_filters=list(ALL_FILTERS), settings={})
        db.add_all([topic, v0, v4])
        db.commit()

        b_v0_eval = Batch(pipeline_version_id=v0.id, purpose="eval")
        b_dev = Batch(pipeline_version_id=v0.id, purpose="dev")
        b_v4_eval = Batch(pipeline_version_id=v4.id, purpose="eval")
        db.add_all([b_v0_eval, b_dev, b_v4_eval])
        db.commit()

        q_eval = Question(batch_id=b_v0_eval.id, topic_id=topic.id, text="Eval v0?", options=["a", "b", "c", "d"], correct_index=0, explanation="e", evidence_quote="q", status="accepted")
        q_dev = Question(batch_id=b_dev.id, topic_id=topic.id, text="Dev v0?", options=["a", "b", "c", "d"], correct_index=0, explanation="e", evidence_quote="q", status="accepted")
        q_v4 = Question(batch_id=b_v4_eval.id, topic_id=topic.id, text="Eval v4?", options=["a", "b", "c", "d"], correct_index=0, explanation="e", evidence_quote="q", status="accepted")
        db.add_all([q_eval, q_dev, q_v4])
        db.commit()

        # Default sample draws ONLY from v0 eval batch
        batch, ids, _path = draw_and_save_label_sample(db, sample_size=10, seed=42)
        assert batch.id == b_v0_eval.id
        assert ids == [q_eval.id]
        assert has_saved_label_sample(b_v0_eval.id) is True

        # Reject dev and filtered batches explicitly
        with pytest.raises(ValueError, match="eval batch"):
            draw_and_save_label_sample(db, batch_id=b_dev.id, sample_size=10, seed=99)
        with pytest.raises(ValueError, match="baseline v0"):
            draw_and_save_label_sample(db, batch_id=b_v4_eval.id, sample_size=10, seed=99)

        # Refuse drawing a NEW sample after filters have already run
        db.add(FilterResult(question_id=q_eval.id, filter_name="grounding", passed=True, reason="ok"))
        db.commit()
        with pytest.raises(ValueError, match="filters have already run"):
            draw_and_save_label_sample(db, batch_id=b_v0_eval.id, sample_size=10, seed=77)

        # Existing saved sample drawn before filters still loads fine
        batch_again, ids_again, _ = draw_and_save_label_sample(db, sample_size=10, seed=42)
        assert batch_again.id == b_v0_eval.id
        assert ids_again == [q_eval.id]

        # HTTP endpoint also rejects dev/filtered batches with 400
        app.dependency_overrides[get_db] = lambda: (yield db)
        client = TestClient(app)
        assert client.get(f"/api/admin/label/queue?batch_id={b_dev.id}", headers={"X-Admin-Token": "tok-guard"}).status_code == 400
        assert client.get(f"/api/admin/label/queue?batch_id={b_v4_eval.id}", headers={"X-Admin-Token": "tok-guard"}).status_code == 400
    finally:
        app.dependency_overrides.clear()
        db.close()
        eng.dispose()


def test_fresh_eval_batch_cannot_mix_into_baseline_numbers(tmp_path):
    eng, db = _make_db(tmp_path)
    try:
        topic = Topic(title="T", category="geography", source_text="Geo " * 20, source_url="https://example.com", status="accepted")
        v0 = PipelineVersion(name="v0_baseline", prompt_hash="p0", models={}, enabled_filters=[], settings={})
        v4 = PipelineVersion(name="v4_quality", prompt_hash="p0", models={}, enabled_filters=list(ALL_FILTERS), settings={})
        db.add_all([topic, v0, v4])
        db.commit()

        b_base = Batch(pipeline_version_id=v0.id, purpose="eval", label="original baseline")
        b_fresh_v0 = Batch(pipeline_version_id=v0.id, purpose="eval", label="fresh v0")
        b_fresh_v4 = Batch(pipeline_version_id=v4.id, purpose="eval", label="fresh confirm")
        db.add_all([b_base, b_fresh_v0, b_fresh_v4])
        db.commit()

        q1 = Question(batch_id=b_base.id, topic_id=topic.id, text="Base1?", options=["a", "b", "c", "d"], correct_index=0, explanation="e", evidence_quote="q", status="rejected")
        q2 = Question(batch_id=b_base.id, topic_id=topic.id, text="Base2?", options=["a", "b", "c", "d"], correct_index=0, explanation="e", evidence_quote="q", status="accepted")
        qf0 = Question(batch_id=b_fresh_v0.id, topic_id=topic.id, text="FreshV0?", options=["a", "b", "c", "d"], correct_index=0, explanation="e", evidence_quote="q", status="accepted")
        qf4 = Question(batch_id=b_fresh_v4.id, topic_id=topic.id, text="FreshV4?", options=["a", "b", "c", "d"], correct_index=0, explanation="e", evidence_quote="q", status="accepted")
        db.add_all([q1, q2, qf0, qf4])
        db.commit()

        db.add_all(
            [
                FilterResult(question_id=q1.id, filter_name="grounding", passed=False, reason="bad"),
                Label(question_id=q1.id, verdict="fail", failure_types=["wrong fact"]),
                Label(question_id=q2.id, verdict="pass", failure_types=[]),
                Label(question_id=qf0.id, verdict="pass", failure_types=[]),
                Label(question_id=qf4.id, verdict="pass", failure_types=[]),
            ]
        )
        db.commit()

        reports = {r["version_name"]: r for r in compute_all_reports(db, purpose="eval")}
        # Baseline v0 contains ONLY b_base (2 Qs, 50% faulty) — b_fresh_v0 did NOT mix in
        assert reports["v0_baseline"]["total_questions"] == 2
        assert reports["v0_baseline"]["faulty_rate"] == 0.5
        # Cumulative v4_quality contains ONLY b_base (2 Qs, 1 rejected) — b_fresh_v4 did NOT replace it
        assert reports["v4_quality"]["total_questions"] == 2
        assert reports["v4_quality"]["rejected_count"] == 1
        # Fresh batches appear as separate rows
        assert f"v0_baseline [batch #{b_fresh_v0.id}: fresh v0]" in reports
        assert f"v4_quality [batch #{b_fresh_v4.id}: fresh confirm]" in reports
    finally:
        db.close()
        eng.dispose()


def test_freeze_live_round_refuses_eval_and_dev_batches(tmp_path, monkeypatch):
    monkeypatch.setenv("ADMIN_TOKEN", "tok-freeze")
    eng, db = _make_db(tmp_path)
    try:
        v0 = PipelineVersion(name="v0_baseline", prompt_hash="p0", models={}, enabled_filters=[], settings={})
        db.add(v0)
        db.commit()
        b_eval = Batch(pipeline_version_id=v0.id, purpose="eval", is_frozen=False)
        b_dev = Batch(pipeline_version_id=v0.id, purpose="dev", is_frozen=False)
        b_live = Batch(pipeline_version_id=v0.id, purpose="live", is_frozen=False)
        db.add_all([b_eval, b_dev, b_live])
        db.commit()

        app.dependency_overrides[get_db] = lambda: (yield db)
        client = TestClient(app)
        hdrs = {"X-Admin-Token": "tok-freeze"}

        r_eval = client.post("/api/admin/dashboard/rounds/freeze", json={"batch_id": b_eval.id}, headers=hdrs)
        assert r_eval.status_code == 400
        db.refresh(b_eval)
        assert b_eval.purpose == "eval" and b_eval.is_frozen is False

        r_dev = client.post("/api/admin/dashboard/rounds/freeze", json={"batch_id": b_dev.id}, headers=hdrs)
        assert r_dev.status_code == 400
        db.refresh(b_dev)
        assert b_dev.purpose == "dev" and b_dev.is_frozen is False

        r_live = client.post("/api/admin/dashboard/rounds/freeze", json={"batch_id": b_live.id}, headers=hdrs)
        assert r_live.status_code == 200
        assert r_live.json()["is_frozen"] is True
        db.refresh(b_live)
        assert b_live.is_frozen is True and b_live.round_number == 1
    finally:
        app.dependency_overrides.clear()
        db.close()
        eng.dispose()


def test_next_live_round_allocates_by_bandit_with_min_share_and_runs_filters(tmp_path):
    # Pure allocation math check
    posts = {
        "science_and_tech": CategoryPosterior("science_and_tech", alpha=10.0, beta=1.0),
        "sport": CategoryPosterior("sport", alpha=5.0, beta=5.0),
        "music": CategoryPosterior("music", alpha=1.0, beta=10.0),
    }
    alloc = allocate_category_counts(
        ["science_and_tech", "sport", "music"],
        posts,
        total_questions=20,
        min_per_category=2,
    )
    assert sum(alloc.values()) == 20
    assert alloc["music"] >= 2
    assert alloc["science_and_tech"] > alloc["sport"] > alloc["music"]

    # End-to-end generation + filtering check with mocked LLM
    class MultiPurposeStubLLM:
        def __init__(self):
            self.counter = 0

        def generate_json(self, *, schema, purpose, **kwargs):
            if purpose == "generate":
                self.counter += 1
                ans = f"Answer {self.counter}"
                return LLMResult(
                    text="{}",
                    parsed=GeneratedQuestionSchema(
                        question=f"Unique trivia question number {self.counter} about the source?",
                        options=[ans, "Wrong One", "Wrong Two", "Wrong Three"],
                        correct_index=0,
                        explanation="Because the source says so.",
                        evidence_quote="exact fact in source text",
                        difficulty="easy",
                    ),
                    model="stub-gen",
                    latency_ms=5,
                )
            if purpose == "grounding":
                return LLMResult(text="{}", parsed=GroundingLLMResponse(supported=True, reason="ok"), model="stub-sol", latency_ms=5)
            if purpose == "blind_solver":
                # After shuffling, find which index isn't "Wrong *" from prompt text
                prompt = kwargs.get("prompt", "")
                idx = 0
                for line in prompt.splitlines():
                    if line.startswith(("0: ", "1: ", "2: ", "3: ")) and "Answer " in line:
                        idx = int(line[0])
                        break
                return LLMResult(text="{}", parsed=BlindSolverResponse(defensible_indices=[idx], reason="ok"), model="stub-sol", latency_ms=5)
            if purpose == "quality":
                return LLMResult(text="{}", parsed=QualityRubricResponse(passed=True, issues=[], reason="ok"), model="stub-sol", latency_ms=5)
            raise AssertionError(f"Unexpected purpose: {purpose}")

        def embed_texts(self, **kwargs):
            # Orthogonal unit vectors so none are duplicates
            self.counter += 1
            vec = [0.0] * 30
            vec[self.counter % 30] = 1.0
            return EmbedResult(embeddings=[vec], model="stub-emb", latency_ms=5)

    eng, db = _make_db(tmp_path)
    try:
        t1 = Topic(title="SciTopic", category="science_and_tech", source_text="This has an exact fact in source text for science.", source_url="https://example.com/1", status="accepted", topic_set="live")
        t2 = Topic(title="MusTopic", category="music", source_text="This has an exact fact in source text for music.", source_url="https://example.com/2", status="accepted", topic_set="live")
        db.add_all([t1, t2])
        db.commit()

        # Refuse eval/dev topic sets for live rounds
        with pytest.raises(ValueError, match="Refusing to generate a live round"):
            generate_next_live_round(
                db,
                llm_client=MultiPurposeStubLLM(),
                generation_model="g",
                solver_model="s",
                embedding_model="e",
                topic_set="eval",
                total_questions=4,
            )

        res = generate_next_live_round(
            db,
            llm_client=MultiPurposeStubLLM(),
            generation_model="g",
            solver_model="s",
            embedding_model="e",
            topic_set="live",
            total_questions=6,
            min_per_category=1,
            freeze=True,
        )
        assert res["generated"] == 6
        assert res["is_frozen"] is True
        assert sum(res["allocations"].values()) == 6
        assert all(v >= 1 for v in res["allocations"].values())
        assert set(res["filter_stats"]["by_filter"].keys()) == set(ALL_FILTERS)

        # Every generated question has FilterResult rows for all 4 filters
        q_ids = list(db.scalars(select(Question.id).where(Question.batch_id == res["batch_id"])).all())
        assert len(q_ids) == 6
        for qid in q_ids:
            fnames = set(db.scalars(select(FilterResult.filter_name).where(FilterResult.question_id == qid)).all())
            assert fnames == set(ALL_FILTERS)
    finally:
        db.close()
        eng.dispose()
