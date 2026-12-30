from datetime import datetime, timedelta, timezone
import random
from fastapi.testclient import TestClient
from sqlalchemy.orm import sessionmaker

from app.bandit.dashboard import compute_dashboard_stats
from app.bandit.thompson import CategoryPosterior, compute_category_posteriors
from app.db import Base, create_db_engine, get_db
from app.eval.llm_judge import compute_agreement
from app.eval.metrics import compute_all_reports, draw_fixed_sample, wilson_interval
from app.eval.report import render_markdown_report
from app.main import app
from app.models import Batch, Event, Label, PipelineVersion, Question, SessionRecord, Topic


def _make_db(tmp_path):
    eng = create_db_engine(f"sqlite:///{(tmp_path / 'eval_bandit.db').as_posix()}")
    Base.metadata.create_all(bind=eng)
    return eng, sessionmaker(bind=eng, autoflush=False, autocommit=False)()


def test_wilson_interval_and_fixed_sample_and_kappa():
    low, high = wilson_interval(0, 0)
    assert (low, high) == (0.0, 0.0)

    low, high = wilson_interval(20, 100)
    assert 0.12 < low < 0.15
    assert 0.28 < high < 0.30

    ids = list(range(1, 201))
    s1 = draw_fixed_sample(ids, sample_size=100, seed=42)
    s2 = draw_fixed_sample(ids, sample_size=100, seed=42)
    assert len(s1) == 100
    assert s1 == s2

    agree = compute_agreement([("pass", "pass"), ("fail", "fail"), ("pass", "fail"), ("fail", "fail")])
    assert agree["agreement"] == 0.75


def test_demo_data_excluded_from_reports_and_unsure_excluded_from_rates(tmp_path):
    eng, db = _make_db(tmp_path)
    try:
        topic = Topic(title="Test Topic", category="history", source_text="History text " * 20, source_url="https://example.com", status="accepted")
        ver = PipelineVersion(name="v0_baseline", prompt_hash="abc", models={}, enabled_filters=[], settings={})
        db.add_all([topic, ver])
        db.commit()
        batch = Batch(pipeline_version_id=ver.id, purpose="eval")
        db.add(batch)
        db.commit()

        q_real_pass = Question(batch_id=batch.id, topic_id=topic.id, text="Q1?", options=["a", "b", "c", "d"], correct_index=0, explanation="e", evidence_quote="q", status="accepted", is_demo=False)
        q_real_fail = Question(batch_id=batch.id, topic_id=topic.id, text="Q2?", options=["a", "b", "c", "d"], correct_index=0, explanation="e", evidence_quote="q", status="accepted", is_demo=False)
        q_real_unsure = Question(batch_id=batch.id, topic_id=topic.id, text="Q3?", options=["a", "b", "c", "d"], correct_index=0, explanation="e", evidence_quote="q", status="accepted", is_demo=False)
        q_demo = Question(batch_id=batch.id, topic_id=topic.id, text="DEMO Q?", options=["a", "b", "c", "d"], correct_index=0, explanation="e", evidence_quote="q", status="accepted", is_demo=True)
        db.add_all([q_real_pass, q_real_fail, q_real_unsure, q_demo])
        db.commit()

        db.add_all(
            [
                Label(question_id=q_real_pass.id, verdict="pass", failure_types=[]),
                Label(question_id=q_real_fail.id, verdict="fail", failure_types=["ambiguous"]),
                Label(question_id=q_real_unsure.id, verdict="unsure", failure_types=[]),
                Label(question_id=q_demo.id, verdict="fail", failure_types=["unsafe"]),
            ]
        )
        db.commit()

        reports = compute_all_reports(db, purpose="eval")
        assert len(reports) == 1
        m = reports[0]
        assert m["total_questions"] == 3  # demo question excluded
        assert m["decided_count"] == 2
        assert m["unsure_count"] == 1
        assert m["faulty_rate"] == 0.5  # 1 fail / 2 decided (unsure & demo excluded)
        md = render_markdown_report(reports)
        assert "v0_baseline" in md
        assert "DEMO Q?" not in md
    finally:
        db.close()
        eng.dispose()


def test_bandit_updates_only_from_real_bandit_arm_and_handles_abandoned(tmp_path):
    eng, db = _make_db(tmp_path)
    try:
        t_sci = Topic(title="Sci", category="science_and_tech", source_text="s", source_url="u", status="accepted")
        t_art = Topic(title="Mus", category="music", source_text="s", source_url="u", status="accepted")
        ver = PipelineVersion(name="live_v1", prompt_hash="p", models={}, enabled_filters=[], settings={})
        db.add_all([t_sci, t_art, ver])
        db.commit()
        batch = Batch(pipeline_version_id=ver.id, purpose="live", round_number=1, is_frozen=True)
        db.add(batch)
        db.commit()
        q_sci = Question(batch_id=batch.id, topic_id=t_sci.id, text="Q sci?", options=["a", "b", "c", "d"], correct_index=0, explanation="e", evidence_quote="q", status="accepted")
        q_mus = Question(batch_id=batch.id, topic_id=t_art.id, text="Q mus?", options=["a", "b", "c", "d"], correct_index=0, explanation="e", evidence_quote="q", status="accepted")
        db.add_all([q_sci, q_mus])
        db.commit()

        now = datetime.now(timezone.utc)
        old = now - timedelta(minutes=60)

        db.add_all(
            [
                SessionRecord(id="s-bandit", batch_id=batch.id, arm="bandit", is_demo=False),
                SessionRecord(id="s-random", batch_id=batch.id, arm="random", is_demo=False),
                SessionRecord(id="s-demo", batch_id=batch.id, arm="bandit", is_demo=True),
            ]
        )
        db.commit()

        db.add_all(
            [
                # Bandit arm: answered science (reward 1), abandoned music (reward 0)
                Event(session_id="s-bandit", question_id=q_sci.id, type="view", value={}, timestamp=old),
                Event(session_id="s-bandit", question_id=q_sci.id, type="answer", value={"correct": True, "time_ms": 3000}, timestamp=old),
                Event(session_id="s-bandit", question_id=q_mus.id, type="view", value={}, timestamp=old),
                # Random arm: must NOT affect bandit posteriors
                Event(session_id="s-random", question_id=q_mus.id, type="answer", value={"correct": True, "time_ms": 2000}, timestamp=old),
                # Demo bandit session: must NOT affect real bandit posteriors
                Event(session_id="s-demo", question_id=q_sci.id, type="skip", value={"time_ms": 1000}, timestamp=old),
            ]
        )
        db.commit()

        posts = compute_category_posteriors(db, available_categories=["science_and_tech", "music"], include_demo=False, now=now)
        assert (posts["science_and_tech"].alpha, posts["science_and_tech"].beta) == (2.0, 1.0)
        assert (posts["music"].alpha, posts["music"].beta) == (1.0, 2.0)

        # Verify unit update math directly
        p = CategoryPosterior(category="sport")
        p.update(1)
        p.update(0)
        assert (p.alpha, p.beta) == (2.0, 2.0)
        assert 0.0 <= p.sample(random.Random(1)) <= 1.0

        # Dashboard excludes demo by default and warns on small samples
        dash_real = compute_dashboard_stats(db, include_demo=False, now=now)
        assert sum(r["players"] for r in dash_real["rounds"]) == 2
        assert all(r["small_sample_warning"] is True for r in dash_real["rounds"])

        dash_demo = compute_dashboard_stats(db, include_demo=True, now=now)
        assert sum(r["players"] for r in dash_demo["rounds"]) == 3
    finally:
        db.close()
        eng.dispose()


def test_admin_routes_reject_missing_and_invalid_tokens(tmp_path, monkeypatch):
    monkeypatch.setenv("ADMIN_TOKEN", "super-secret-test-token")
    eng, db = _make_db(tmp_path)

    def override_get_db():
        yield db

    app.dependency_overrides[get_db] = override_get_db
    try:
        client = TestClient(app)
        for path in ("/api/admin/topics", "/api/admin/label/queue", "/api/admin/dashboard"):
            assert client.get(path).status_code == 401
            assert client.get(path, headers={"X-Admin-Token": "wrong"}).status_code == 401
            assert client.get(path, headers={"X-Admin-Token": "super-secret-test-token"}).status_code == 200
    finally:
        app.dependency_overrides.clear()
        db.close()
        eng.dispose()


def test_label_queue_hides_pipeline_and_filter_results(tmp_path, monkeypatch):
    monkeypatch.setenv("ADMIN_TOKEN", "tok-123")
    import app.eval.routes as routes_mod
    import app.eval.sample as sample_mod

    class FakeSettings:
        data_dir = tmp_path

    monkeypatch.setattr(sample_mod, "get_settings", lambda: FakeSettings())
    monkeypatch.setattr(routes_mod, "get_settings", lambda: FakeSettings())

    eng, db = _make_db(tmp_path)
    try:
        topic = Topic(title="T", category="other", source_text="Source text " * 20, source_url="https://example.com", status="accepted")
        ver = PipelineVersion(name="v0_baseline", prompt_hash="p", models={}, enabled_filters=[], settings={})
        db.add_all([topic, ver])
        db.commit()
        batch = Batch(pipeline_version_id=ver.id, purpose="eval")
        db.add(batch)
        db.commit()
        q = Question(
            batch_id=batch.id,
            topic_id=topic.id,
            text="Blind question?",
            options=["a", "b", "c", "d"],
            correct_index=1,
            explanation="e",
            evidence_quote="q",
            status="rejected",
            rejection_filter="grounding",
            is_demo=False,
        )
        db.add(q)
        db.commit()

        app.dependency_overrides[get_db] = lambda: (yield db)
        client = TestClient(app)
        resp = client.get("/api/admin/label/queue?sample_size=10&seed=1", headers={"X-Admin-Token": "tok-123"})
        assert resp.status_code == 200
        item = resp.json()["items"][0]
        for forbidden in ("pipeline_version", "filter_results", "status", "rejection_filter"):
            assert forbidden not in item

        batches_resp = client.get("/api/admin/label/batches", headers={"X-Admin-Token": "tok-123"})
        assert batches_resp.status_code == 200
        b_list = batches_resp.json()
        assert len(b_list) == 1
        assert b_list[0]["batch_id"] == batch.id
        assert b_list[0]["question_count"] == 1
        assert b_list[0]["saved_samples"] == [{"sample_size": 10, "seed": 1, "count": 1}]
        assert "pipeline_version" not in b_list[0]
        assert "enabled_filters" not in b_list[0]
    finally:
        app.dependency_overrides.clear()
        db.close()
        eng.dispose()
