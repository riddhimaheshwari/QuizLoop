# QuizLoop

A self-improving trivia engine that discovers trending Wikipedia topics, generates multiple-choice questions with Gemini, filters bad ones through modular checks, serves accepted questions in a mobile-first swipe feed, and uses anonymous player behavior (Beta-Bernoulli Thompson sampling) to choose future topic categories.

> **Status:** All code, prompts, filters, UI, reports, and tests are implemented. Real results tables below are intentionally blank until you add your `.env` keys, choose Gemini models, run generation/filtering, and label the evaluation sample yourself.

## Problem

LLM-generated trivia questions often suffer from hallucinated claims, multiple defensible answers, near-duplicates, ambiguity, or giveaway wording. QuizLoop measures where raw generation fails, evaluates each quality filter cumulatively on frozen data, and tests whether a contextual-free bandit improves player answer rate over random topic selection.

## Live Link

_Not deployed yet. See [docs/deploy.md](docs/deploy.md) for HTTPS + persistent SQLite setup._

## Architecture

```mermaid
flowchart LR
    W["Wikimedia Pageviews + Wikipedia Summaries"] --> T["Topics Filter + Snapshot (SQLite)"]
    T --> G["v0 Generator (Gemini + Pydantic + Shuffle)"]
    G --> F["Modular Filters: v1 Grounding -> v2 Blind Solver -> v3 Dedup -> v4 Quality"]
    F --> L["Blind Human Labelling UI + MD/CSV Report"]
    F --> S["Frozen Live Round"]
    S --> P["Mobile Swipe Feed (Anonymous Sessions)"]
    P --> B["Thompson Sampling (bandit arm only)"]
    B --> S
    P --> D["Admin Dashboard (round x arm metrics)"]
```

## Setup

### Prerequisites
- Python 3.13 (`backend/.venv`)
- Node.js & npm (`frontend/`)
- A Gemini API key from Google AI Studio (https://aistudio.google.com/apikey)

### 1. Environment Variables
Copy `.env.example` to `.env` in the repo root and fill in:
- `GEMINI_API_KEY` (never commit `.env`!)
- `CONTACT_EMAIL` (sent in Wikimedia `User-Agent` header)
- `ADMIN_TOKEN` (long random string protecting `/api/admin/*`)
- Leave `GENERATION_MODEL`, `SOLVER_MODEL`, and `EMBEDDING_MODEL` blank until you inspect available models with your key:

```powershell
cd backend
.\.venv\Scripts\python.exe -m app.generation.list_models
```

Pick exact model IDs (no `latest` aliases), preferring a `SOLVER_MODEL` different from `GENERATION_MODEL`.

### 2. Run Backend & Frontend
```powershell
# Terminal 1 (backend)
cd backend
.\.venv\Scripts\uvicorn.exe app.main:app --reload

# Terminal 2 (frontend)
cd frontend
npm.cmd run dev
```
Open `http://localhost:5173`.

### 3. Run Pipeline Commands (from `backend/`)
```powershell
# Phase 2: fetch trending topics and freeze non-overlapping eval (50) & dev (20) sets
.\.venv\Scripts\python.exe -m app.topics.cli fetch --limit 150
.\.venv\Scripts\python.exe -m app.topics.cli assign-sets --eval-count 50 --dev-count 20 --seed 42

# Phase 3: generate baseline v0 questions (50 x 4 = 200 eval, 20 x 4 = 80 dev)
.\.venv\Scripts\python.exe -m app.generation.cli --topic-set eval --purpose eval --questions-per-topic 4
.\.venv\Scripts\python.exe -m app.generation.cli --topic-set dev --purpose dev --questions-per-topic 4

# Phase 4: draw fixed-seed 100-question sample from v0 eval BEFORE running filters, label in UI, then report
.\.venv\Scripts\python.exe -m app.eval.sample --sample-size 100 --seed 42
.\.venv\Scripts\python.exe -m app.eval.report --purpose eval

# Phase 5: run modular filters v1-v4 (tune dedup threshold on dev ONLY, never on eval)
.\.venv\Scripts\python.exe -m app.filters.cli run --batch-id <eval_batch_id> --dedup-threshold 0.88
.\.venv\Scripts\python.exe -m app.eval.report --purpose eval

# Phase 7 — Round 1 live setup (assigns ONLY unassigned accepted topics; never overlaps eval/dev)
.\.venv\Scripts\python.exe -m app.topics.cli fetch --limit 150
.\.venv\Scripts\python.exe -m app.topics.cli assign-live --seed 42
.\.venv\Scripts\python.exe -m app.bandit.next_round --total-questions 40 --min-share 0.08 --freeze

# Phase 7 — Later live rounds (re-fetch fresh topics, assign to live, generate bandit-weighted round)
.\.venv\Scripts\python.exe -m app.topics.cli fetch --limit 150
.\.venv\Scripts\python.exe -m app.topics.cli assign-live --seed 43
.\.venv\Scripts\python.exe -m app.bandit.next_round --total-questions 40 --min-share 0.08 --freeze

# Optional fresh eval confirmation batch (draw its OWN sample before running filters!)
.\.venv\Scripts\python.exe -m app.generation.cli --topic-set eval --purpose eval --questions-per-topic 4 --label "fresh confirm"
.\.venv\Scripts\python.exe -m app.eval.sample --batch-id <fresh_batch_id> --sample-size 100 --seed 99
.\.venv\Scripts\python.exe -m app.filters.cli run --batch-id <fresh_batch_id> --dedup-threshold 0.88
.\.venv\Scripts\python.exe -m app.eval.report --purpose eval

# Optional: seed clearly marked DEMO data (is_demo=true, excluded from all reports)
.\.venv\Scripts\python.exe -m app.bandit.seed_demo
```

### 4. Tests
```powershell
cd backend
.\.venv\Scripts\python.exe -m pytest -v
```
Tests mock all LLM/HTTP calls and never touch real APIs.

## How Each Filter Works

- **v1 Grounding (`prompts/v1_grounding_check.txt`):** Normalizes whitespace and verifies `evidence_quote` appears verbatim inside the frozen Wikipedia `source_text`, then asks the solver LLM whether that quote directly supports the marked answer.
- **v2 Blind Solver (`prompts/v2_blind_solver.txt`):** Shows the source, question, and four options **without** the marked answer. Rejects unless exactly one option is defensible and it matches `correct_index`.
- **v3 Deduplication (`app/filters/dedup.py`):** Embeds `question + correct_answer` with `EMBEDDING_MODEL` and rejects near-duplicates above a configurable cosine similarity threshold (tuned on `dev` only).
- **v4 Quality (`prompts/v4_quality_rubric.txt`):** Rubric check rejecting ambiguous, trivial, or giveaway-worded questions.

## Evaluation Method

- Separate frozen topic sets: `eval` (50 topics × 4 = 200) and `dev` (20 topics × 4 = 80) with zero overlap.
- Random fixed-seed sample of 100 baseline questions drawn before any filter runs.
- Blind labelling UI hides pipeline version, filter results, and question status. Editable guide: [docs/labelling_guide.md](docs/labelling_guide.md).
- `unsure` verdicts are excluded from error rates and reported separately.
- Reports (`reports/eval_report.md` and `reports/eval_report.csv`) exclude all `is_demo = true` rows and compute 95% Wilson confidence intervals, per-failure-type rates, rejection rate, false rejection rate, filter precision/recall, cost/latency per accepted question, and up to 10 leaked failures.

## Results (Before and After)

| Version | Enabled Filters | Sample Size | Faulty Rate (95% Wilson CI) | Rejection Rate | False Rejection Rate | Cost / Accepted Q | Latency / Accepted Q |
| --- | --- | --- | --- | --- | --- | --- | --- |
| _Pending real runs_ | | | | | | | |

## Player Test Results

_Pending real player sessions (demo data is excluded from all reports)._

## What Did Not Work

_Pending evaluation._

## Remaining Failures

_Pending error analysis._

## Limitations and Next Steps

- In-memory rate limiter assumes a single backend process.
- SQLite is well-suited for low-to-moderate traffic with persistent volume + scheduled backups (`scripts/backup_sqlite.py`).
- Next steps: run real evaluation, publish before/after numbers, run live player rounds, and compare bandit vs random arms only when sample sizes support a claim.
