from fastapi.testclient import TestClient
from sqlalchemy import inspect
from sqlalchemy.orm import sessionmaker

from app.db import Base, create_db_engine, get_db, init_db
from app.main import app


EXPECTED_TABLES = {
    "topics",
    "pipeline_versions",
    "batches",
    "questions",
    "filter_results",
    "labels",
    "sessions",
    "events",
    "llm_calls",
}


def test_init_db_creates_all_expected_tables(tmp_path):
    db_file = tmp_path / "test_quizloop.db"
    test_engine = create_db_engine(f"sqlite:///{db_file.as_posix()}")
    init_db(test_engine)

    tables = set(inspect(test_engine).get_table_names())
    assert EXPECTED_TABLES.issubset(tables)
    test_engine.dispose()


def test_health_endpoint_returns_ok_and_table_count(tmp_path):
    db_file = tmp_path / "health_test.db"
    test_engine = create_db_engine(f"sqlite:///{db_file.as_posix()}")
    Base.metadata.create_all(bind=test_engine)
    TestingSessionLocal = sessionmaker(bind=test_engine, autoflush=False, autocommit=False)

    def override_get_db():
        db = TestingSessionLocal()
        try:
            yield db
        finally:
            db.close()

    app.dependency_overrides[get_db] = override_get_db
    try:
        client = TestClient(app)
        response = client.get("/api/health")
    finally:
        app.dependency_overrides.clear()
        test_engine.dispose()

    assert response.status_code == 200
    payload = response.json()
    assert payload["status"] == "ok"
    assert payload["database"] == "ok"
    assert payload["tables_count"] == len(EXPECTED_TABLES)
