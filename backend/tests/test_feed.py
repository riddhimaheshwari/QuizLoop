from fastapi.testclient import TestClient
from sqlalchemy.orm import sessionmaker

from app.db import Base, create_db_engine, get_db
from app.main import app
from app.models import Batch, PipelineVersion, Question, Topic
from app.rate_limit import SlidingWindowRateLimiter


def test_feed_session_no_repeats_and_server_side_answer_check(tmp_path):
    eng = create_db_engine(f"sqlite:///{(tmp_path / 'feed.db').as_posix()}")
    Base.metadata.create_all(bind=eng)
    db = sessionmaker(bind=eng, autoflush=False, autocommit=False)()
    try:
        topic = Topic(title="Mars", category="science_and_tech", source_text="Mars is the fourth planet.", source_url="https://en.wikipedia.org/wiki/Mars", status="accepted")
        ver = PipelineVersion(name="live_v0", prompt_hash="p", models={}, enabled_filters=[], settings={})
        db.add_all([topic, ver])
        db.commit()
        batch = Batch(pipeline_version_id=ver.id, purpose="live", round_number=1, is_frozen=True)
        db.add(batch)
        db.commit()
        q1 = Question(batch_id=batch.id, topic_id=topic.id, text="Q1?", options=["Mars", "Venus", "Earth", "Saturn"], correct_index=0, explanation="Because Mars.", evidence_quote="Mars", status="accepted")
        q2 = Question(batch_id=batch.id, topic_id=topic.id, text="Q2?", options=["A", "B", "C", "D"], correct_index=2, explanation="Because C.", evidence_quote="Mars", status="accepted")
        q_rej = Question(batch_id=batch.id, topic_id=topic.id, text="Rejected Q?", options=["A", "B", "C", "D"], correct_index=0, explanation="no", evidence_quote="no", status="rejected")
        db.add_all([q1, q2, q_rej])
        db.commit()

        app.dependency_overrides[get_db] = lambda: (yield db)
        client = TestClient(app)

        s_resp = client.post("/api/feed/sessions")
        assert s_resp.status_code == 200
        sess_data = s_resp.json()
        sid = sess_data["session_id"]
        assert "anonymously" in sess_data["notice"].lower()
        assert sess_data["total_questions"] == 2  # rejected excluded

        seen = []
        for _ in range(2):
            nxt = client.get(f"/api/feed/sessions/{sid}/next")
            assert nxt.status_code == 200
            item = nxt.json()
            assert "correct_index" not in item  # never leak answer before submit
            assert item["question_id"] not in seen
            seen.append(item["question_id"])
            client.post(f"/api/feed/sessions/{sid}/events", json={"question_id": item["question_id"], "type": "view"})
            ans = client.post(
                f"/api/feed/sessions/{sid}/events",
                json={"question_id": item["question_id"], "type": "answer", "selected_index": 0, "time_ms": 1500},
            )
            assert ans.status_code == 200
            assert isinstance(ans.json()["correct"], bool)
            assert ans.json()["explanation"]

        # Exhausted -> returns null
        done = client.get(f"/api/feed/sessions/{sid}/next")
        assert done.status_code == 200
        assert done.json() is None
    finally:
        app.dependency_overrides.clear()
        db.close()
        eng.dispose()


def test_sliding_window_rate_limiter():
    limiter = SlidingWindowRateLimiter(max_requests=2, window_seconds=10)
    assert limiter.allow("1.2.3.4", now=0.0) is True
    assert limiter.allow("1.2.3.4", now=1.0) is True
    assert limiter.allow("1.2.3.4", now=2.0) is False
    assert limiter.allow("1.2.3.4", now=11.0) is True
