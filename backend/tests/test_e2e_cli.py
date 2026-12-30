import json
from types import SimpleNamespace

from sqlalchemy import select
from sqlalchemy.orm import sessionmaker

from app.bandit import next_round as next_round_cli
from app.db import Base, create_db_engine
from app.eval import report as report_cli
from app.eval import sample as sample_cli
from app.filters import cli as filters_cli
from app.filters.blind_solver import BlindSolverResponse
from app.filters.grounding import GroundingLLMResponse
from app.filters.pipeline import ALL_FILTERS
from app.filters.quality import QualityRubricResponse
from app.generation import cli as gen_cli
from app.generation.validator import GeneratedQuestionSchema
from app.llm import EmbedResult, LLMResult
from app.models import Batch, FilterResult, Label, Question, Topic
from app.topics import cli as topics_cli


class _SessionCtx:
    def __init__(self, session_factory):
        self._factory = session_factory
        self._db = None

    def __enter__(self):
        self._db = self._factory()
        return self._db

    def __exit__(self, *args):
        if self._db is not None:
            self._db.close()


class _FakeGeminiClient:
    """Mocked Gemini client returning deterministic valid trivia & filter verdicts."""

    def __init__(self, *, fail_grounding_on_text: str | None = None):
        self.gen_counter = 0
        self.emb_counter = 0
        self.fail_grounding_on_text = fail_grounding_on_text

    def generate_json(self, *, schema, purpose, prompt="", **kwargs):
        if purpose == "generate":
            self.gen_counter += 1
            ans = f"CorrectAns{self.gen_counter}"
            return LLMResult(
                text="{}",
                parsed=GeneratedQuestionSchema(
                    question=f"Generated question #{self.gen_counter} based on the source text?",
                    options=[ans, "DistractorA", "DistractorB", "DistractorC"],
                    correct_index=0,
                    explanation="Directly stated in source.",
                    evidence_quote="exact fact in source text",
                    difficulty="easy",
                ),
                model="mock-gen",
                latency_ms=5,
            )
        if purpose == "grounding":
            if self.fail_grounding_on_text and self.fail_grounding_on_text in prompt:
                return LLMResult(
                    text="{}",
                    parsed=GroundingLLMResponse(supported=False, reason="forced mock fail"),
                    model="mock-sol",
                    latency_ms=5,
                )
            return LLMResult(
                text="{}",
                parsed=GroundingLLMResponse(supported=True, reason="supported"),
                model="mock-sol",
                latency_ms=5,
            )
        if purpose == "blind_solver":
            idx = 0
            for line in prompt.splitlines():
                if line.startswith(("0: ", "1: ", "2: ", "3: ")) and "CorrectAns" in line:
                    idx = int(line[0])
                    break
            return LLMResult(
                text="{}",
                parsed=BlindSolverResponse(defensible_indices=[idx], reason="unique match"),
                model="mock-sol",
                latency_ms=5,
            )
        if purpose == "quality":
            return LLMResult(
                text="{}",
                parsed=QualityRubricResponse(passed=True, issues=[], reason="clean"),
                model="mock-sol",
                latency_ms=5,
            )
        raise AssertionError(f"Unexpected LLM purpose: {purpose}")

    def embed_texts(self, **kwargs):
        self.emb_counter += 1
        vec = [0.0] * 40
        vec[self.emb_counter % 40] = 1.0
        return EmbedResult(embeddings=[vec], model="mock-emb", latency_ms=5)


def _patch_cli_env(monkeypatch, tmp_path, fake_llm):
    eng = create_db_engine(f"sqlite:///{(tmp_path / 'e2e.db').as_posix()}")
    Base.metadata.create_all(bind=eng)
    session_factory = sessionmaker(bind=eng, autoflush=False, autocommit=False)
    prompts_dir = tmp_path.parents[0]  # unused; keep real repo prompts_dir
    from app.config import get_settings as real_get_settings

    real_prompts = real_get_settings().prompts_dir
    fake_settings = SimpleNamespace(
        gemini_api_key="mock-key",
        generation_model="mock-gen",
        solver_model="mock-sol",
        embedding_model="mock-emb",
        admin_token="mock-admin",
        contact_email="mock@example.com",
        data_dir=tmp_path / "data",
        prompts_dir=real_prompts,
        reports_dir=tmp_path / "reports",
    )

    for mod in (topics_cli, gen_cli, sample_cli, filters_cli, report_cli, next_round_cli):
        if hasattr(mod, "init_db"):
            monkeypatch.setattr(mod, "init_db", lambda: None)
        if hasattr(mod, "SessionLocal"):
            monkeypatch.setattr(mod, "SessionLocal", lambda: _SessionCtx(session_factory))
        if hasattr(mod, "get_settings"):
            monkeypatch.setattr(mod, "get_settings", lambda: fake_settings)
        if hasattr(mod, "GeminiLLMClient"):
            monkeypatch.setattr(mod, "GeminiLLMClient", lambda: fake_llm)

    return eng, session_factory, fake_settings


def test_e2e_cli_assign_live_and_next_round_no_overlap(tmp_path, monkeypatch, capsys):
    fake_llm = _FakeGeminiClient()
    eng, session_factory, _settings = _patch_cli_env(monkeypatch, tmp_path, fake_llm)
    try:
        with session_factory() as db:
            topics = [
                Topic(title=f"Topic {i}", category="science_and_tech" if i % 2 == 0 else "history", source_text="This topic contains an exact fact in source text for testing.", source_url=f"https://example.com/{i}", status="accepted")
                for i in range(6)
            ]
            db.add_all(topics)
            db.commit()

        # 1) Assign eval (2) and dev (1)
        monkeypatch.setattr("sys.argv", ["topics.cli", "assign-sets", "--eval-count", "2", "--dev-count", "1", "--seed", "42"])
        topics_cli.main()
        assign_out = json.loads(capsys.readouterr().out)
        assert assign_out == {"eval_total": 2, "dev_total": 1, "live_total": 0, "remaining_unassigned": 3}

        # 2) Assign remaining accepted unassigned topics to live via real CLI
        monkeypatch.setattr("sys.argv", ["topics.cli", "assign-live", "--seed", "42"])
        topics_cli.main()
        live_out = json.loads(capsys.readouterr().out)
        assert live_out == {"newly_assigned_live": 3, "live_total": 3, "remaining_unassigned": 0}

        with session_factory() as db:
            eval_ids = {t.id for t in db.scalars(select(Topic).where(Topic.topic_set == "eval")).all()}
            dev_ids = {t.id for t in db.scalars(select(Topic).where(Topic.topic_set == "dev")).all()}
            live_ids = {t.id for t in db.scalars(select(Topic).where(Topic.topic_set == "live")).all()}
            assert eval_ids.isdisjoint(dev_ids)
            assert live_ids.isdisjoint(eval_ids)
            assert live_ids.isdisjoint(dev_ids)

        # 3) Run real next_round CLI for round 1 (generates from live, runs all 4 filters, freezes)
        monkeypatch.setattr("sys.argv", ["bandit.next_round", "--total-questions", "4", "--min-share", "0.25", "--freeze"])
        next_round_cli.main()
        round_out = json.loads(capsys.readouterr().out)
        assert round_out["round_number"] == 1
        assert round_out["is_frozen"] is True
        assert round_out["generated"] == 4
        assert set(round_out["filter_stats"]["by_filter"].keys()) == set(ALL_FILTERS)

        with session_factory() as db:
            batch = db.get(Batch, round_out["batch_id"])
            assert batch.purpose == "live" and batch.is_frozen is True
            qs = list(db.scalars(select(Question).where(Question.batch_id == batch.id)).all())
            assert len(qs) == 4
            assert {q.topic_id for q in qs}.issubset(live_ids)
            for q in qs:
                fnames = set(db.scalars(select(FilterResult.filter_name).where(FilterResult.question_id == q.id)).all())
                assert fnames == set(ALL_FILTERS)
    finally:
        eng.dispose()


def test_e2e_cli_fresh_eval_confirmation_batch_reports_unfiltered_and_filtered(tmp_path, monkeypatch, capsys):
    # Force grounding filter to fail specifically on question #4 (inside fresh confirm batch #2)
    fake_llm = _FakeGeminiClient(fail_grounding_on_text="question #4")
    eng, session_factory, settings = _patch_cli_env(monkeypatch, tmp_path, fake_llm)
    try:
        with session_factory() as db:
            t1 = Topic(title="EvalTopic1", category="geography", source_text="This topic contains an exact fact in source text for geo.", source_url="https://example.com/g1", status="accepted", topic_set="eval")
            t2 = Topic(title="EvalTopic2", category="music", source_text="This topic contains an exact fact in source text for music.", source_url="https://example.com/m1", status="accepted", topic_set="eval")
            db.add_all([t1, t2])
            db.commit()

        # 1) Generate baseline v0 eval batch #1 (2 questions: #1 and #2)
        monkeypatch.setattr("sys.argv", ["gen.cli", "--topic-set", "eval", "--purpose", "eval", "--questions-per-topic", "1", "--label", "baseline"])
        gen_cli.main()
        b1_id = json.loads(capsys.readouterr().out)["batch_id"]

        # 2) Draw baseline labelling sample BEFORE filters
        monkeypatch.setattr("sys.argv", ["eval.sample", "--batch-id", str(b1_id), "--sample-size", "10", "--seed", "42"])
        sample_cli.main()
        capsys.readouterr()
        base_sample_file = settings.data_dir / f"label_sample_batch_{b1_id}_n10_s42.json"
        base_sample_before = base_sample_file.read_text(encoding="utf-8")

        # 3) Run filters on baseline batch #1
        monkeypatch.setattr("sys.argv", ["filters.cli", "run", "--batch-id", str(b1_id)])
        filters_cli.main()
        capsys.readouterr()

        # 4) Generate FRESH confirmation eval batch #2 (still stored as v0_baseline!)
        monkeypatch.setattr("sys.argv", ["gen.cli", "--topic-set", "eval", "--purpose", "eval", "--questions-per-topic", "1", "--label", "fresh confirm"])
        gen_cli.main()
        b2_id = json.loads(capsys.readouterr().out)["batch_id"]
        assert b2_id != b1_id

        # 5) Draw a separate labelling sample from fresh batch #2 without touching baseline sample
        monkeypatch.setattr("sys.argv", ["eval.sample", "--batch-id", str(b2_id), "--sample-size", "10", "--seed", "99"])
        sample_cli.main()
        capsys.readouterr()
        fresh_sample_file = settings.data_dir / f"label_sample_batch_{b2_id}_n10_s99.json"
        assert base_sample_file.read_text(encoding="utf-8") == base_sample_before

        base_ids = set(json.loads(base_sample_before))
        fresh_ids = set(json.loads(fresh_sample_file.read_text(encoding="utf-8")))
        assert base_ids.isdisjoint(fresh_ids)

        # 6) Run filters on fresh batch #2 (forces question #4 to fail grounding)
        monkeypatch.setattr("sys.argv", ["filters.cli", "run", "--batch-id", str(b2_id)])
        filters_cli.main()
        capsys.readouterr()

        # 7) Add human labels on both batches so report shows rates
        with session_factory() as db:
            b1_qs = list(db.scalars(select(Question).where(Question.batch_id == b1_id).order_by(Question.id)).all())
            b2_qs = list(db.scalars(select(Question).where(Question.batch_id == b2_id).order_by(Question.id)).all())
            assert len(b1_qs) == 2 and len(b2_qs) == 2
            db.add_all(
                [
                    Label(question_id=b1_qs[0].id, verdict="pass", failure_types=[]),
                    Label(question_id=b1_qs[1].id, verdict="fail", failure_types=["ambiguous"]),
                    Label(question_id=b2_qs[0].id, verdict="pass", failure_types=[]),
                    Label(question_id=b2_qs[1].id, verdict="fail", failure_types=["unsupported by source"]),
                ]
            )
            db.commit()

        # 8) Generate report via real CLI
        monkeypatch.setattr("sys.argv", ["eval.report", "--purpose", "eval"])
        report_cli.main()
        capsys.readouterr()

        md = (settings.reports_dir / "eval_report.md").read_text(encoding="utf-8")
        csv_text = (settings.reports_dir / "eval_report.csv").read_text(encoding="utf-8")
        unfiltered_name = f"v0_baseline [batch #{b2_id}: fresh confirm] (unfiltered)"
        filtered_name = f"v0_baseline [batch #{b2_id}: fresh confirm] (filtered)"
        assert unfiltered_name in md
        assert filtered_name in md
        assert unfiltered_name in csv_text
        assert filtered_name in csv_text

        # Parse CSV rows to check exact numbers
        import csv
        with (settings.reports_dir / "eval_report.csv").open("r", encoding="utf-8") as f:
            rows = {r["version_name"]: r for r in csv.DictReader(f)}

        # Baseline batch #1 stays isolated and all-accepted
        assert rows["v0_baseline"]["total_questions"] == "2"
        assert rows["v0_baseline"]["accepted_count"] == "2"
        assert rows["v0_baseline"]["faulty_rate"] == "0.5000"

        # Fresh confirm batch #2 reports BOTH unfiltered (2 acc, 50% faulty) and filtered (1 acc, 1 rej, 0% faulty)
        assert rows[unfiltered_name]["total_questions"] == "2"
        assert rows[unfiltered_name]["accepted_count"] == "2"
        assert rows[unfiltered_name]["rejected_count"] == "0"
        assert rows[unfiltered_name]["faulty_rate"] == "0.5000"

        assert rows[filtered_name]["total_questions"] == "2"
        assert rows[filtered_name]["accepted_count"] == "1"
        assert rows[filtered_name]["rejected_count"] == "1"
        assert rows[filtered_name]["faulty_rate"] == "0.0000"
    finally:
        eng.dispose()
