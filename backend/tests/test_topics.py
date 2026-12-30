import httpx
import pytest
from sqlalchemy.orm import sessionmaker

from app.db import Base, create_db_engine
from app.llm import LLMResult
from app.models import Topic
from app.topics.fetcher import WikimediaFetcher
from app.topics.rules import check_summary_rules, classify_category_rules, is_excluded_title
from app.topics.service import TopicTriageResult, assign_topic_sets, ingest_topics, override_topic_status


def _make_db(tmp_path):
    eng = create_db_engine(f"sqlite:///{(tmp_path / 'topics.db').as_posix()}")
    Base.metadata.create_all(bind=eng)
    return eng, sessionmaker(bind=eng, autoflush=False, autocommit=False)()


def test_title_and_summary_rules():
    assert is_excluded_title("Main_Page") == "non_article_main_page"
    assert is_excluded_title("Special:Search") == "non_article_prefix:Special"
    assert is_excluded_title("List_of_birds") == "list_page"
    assert is_excluded_title("Apollo_11") is None

    assert check_summary_rules({"type": "disambiguation", "extract": "x" * 300}) == "disambiguation_page"
    assert check_summary_rules({"type": "standard", "extract": "too short"}) == "summary_too_short"
    assert (
        check_summary_rules(
            {
                "type": "standard",
                "title": "Example Incident",
                "extract": "A deadly mass shooting occurred in the downtown area. " * 6,
            }
        )
        == "rule_safety:violent_tragedy"
    )
    assert classify_category_rules("Apollo 11", "NASA spaceflight mission", "Spacecraft landed on the Moon.") == "science_and_tech"


def test_fetcher_handles_missing_day_and_caches_and_assigns_disjoint_sets(tmp_path):
    requests_seen = []

    def handler(request: httpx.Request) -> httpx.Response:
        requests_seen.append((str(request.url), request.headers.get("User-Agent", "")))
        if "/2026/12/29" in str(request.url):
            return httpx.Response(404)
        if "/2026/12/28" in str(request.url):
            return httpx.Response(
                200,
                json={
                    "items": [
                        {
                            "articles": [
                                {"article": "Main_Page", "views": 99999},
                                {"article": "Alpha_Planet", "views": 5000},
                                {"article": "Beta_River", "views": 4000},
                                {"article": "Gamma_Film", "views": 3000},
                            ]
                        }
                    ]
                },
            )
        title = str(request.url).rsplit("/", 1)[-1]
        return httpx.Response(
            200,
            json={
                "type": "standard",
                "title": title.replace("_", " "),
                "description": "Test encyclopedia article",
                "extract": f"{title} is a detailed test article used to verify snapshot caching and ingestion. " * 5,
                "content_urls": {"desktop": {"page": f"https://en.wikipedia.org/wiki/{title}"}},
            },
        )

    class FakeLLM:
        def generate_json(self, **kwargs):
            return LLMResult(
                text='{"safe": true, "rejection_reason": "", "category": "science_and_tech"}',
                parsed=TopicTriageResult(safe=True, rejection_reason="", category="science_and_tech"),
                model="fake-model",
                latency_ms=10,
            )

    eng, db = _make_db(tmp_path)
    try:
        from datetime import date

        client = httpx.Client(transport=httpx.MockTransport(handler))
        fetcher = WikimediaFetcher(
            contact_email="tester@example.org",
            cache_dir=tmp_path / "cache",
            client=client,
        )
        # Monkeypatch anchor date implicitly via direct fetch_top_pages check
        d, arts = fetcher.fetch_top_pages(start_date=date(2026, 12, 29))
        assert d == "2026-12-28"
        assert len(arts) == 4
        assert "tester@example.org" in requests_seen[0][1]

        # Second call for the available day hits cache (zero extra HTTP requests)
        before = len(requests_seen)
        d2, _ = fetcher.fetch_top_pages(start_date=date(2026, 12, 28))
        assert d2 == "2026-12-28"
        assert len(requests_seen) == before

        # Override rejected topic & test disjoint dev/eval split
        stats = ingest_topics(
            db,
            fetcher,
            limit=10,
            start_date=date(2026, 12, 28),
            llm_client=FakeLLM(),
            triage_model="fake-model",
            cache_dir=tmp_path / "cache",
        )
        assert stats["rejected"] >= 1  # Main_Page
        assert stats["accepted"] == 3

        split = assign_topic_sets(db, eval_count=2, dev_count=1, seed=42)
        assert split["eval_total"] == 2
        assert split["dev_total"] == 1

        eval_ids = {t.id for t in db.query(Topic).filter(Topic.topic_set == "eval").all()}
        dev_ids = {t.id for t in db.query(Topic).filter(Topic.topic_set == "dev").all()}
        assert eval_ids.isdisjoint(dev_ids)

        rejected_topic = db.query(Topic).filter(Topic.status == "rejected").first()
        assert rejected_topic is not None
        updated = override_topic_status(db, rejected_topic.id, "accepted", "Manual override test")
        assert updated.override_status == "accepted"
        client.close()
    finally:
        db.close()
        eng.dispose()
