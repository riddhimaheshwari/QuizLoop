# QuizLoop

A self-improving trivia engine that discovers trending Wikipedia topics, generates multiple-choice questions with Gemini, filters bad ones through modular checks, serves accepted questions in a mobile-first swipe feed, and uses anonymous player behavior (Beta-Bernoulli Thompson sampling) to choose future topic categories.

> **Status:** Complete end-to-end codebase (**28 passing tests**) plus initial real evaluation run on trending Wikipedia topics (see Results below). Live hosting & real player rounds are the remaining deployment steps.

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

Models used (exact IDs, different solver from generator; `gemini-2.5-flash` and `gemini-2.5-flash-lite` returned `404` for new API keys):
- `GENERATION_MODEL`: `gemini-3.1-flash-lite` (\$0.25 in / \$1.50 out per 1M tokens)
- `SOLVER_MODEL`: `gemini-3.5-flash-lite` (\$0.30 in / \$2.50 out per 1M tokens)
- `EMBEDDING_MODEL`: `gemini-embedding-001` (\$0.15 in per 1M tokens)

Source dataset: **145 real trending Wikipedia articles** fetched and screened (`89` accepted, `50` rejected with stored reasons; `6` earlier `is_demo = true` topics kept separate). Frozen disjoint sets: `eval = 50` topics (`200` `v0` questions, `0` invalid JSON failures) and `dev = 20` topics (`80` questions, `0` failures). Full report: [reports/eval_report.md](reports/eval_report.md) and [reports/eval_report.csv](reports/eval_report.csv).

| Version | Enabled Filters | Total Q | Accepted | Rejected | Labelled (Decided / Unsure) | Faulty Rate (95% Wilson CI) | Rejection Rate\* | False Rejection Rate | Filter Precision | Filter Recall | Cost / Accepted Q | Latency / Accepted Q |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `v0_baseline` | none | 200 | 200 | 0 | 100 (98 / 2) | 0.0% (0.0%–3.8%) | 0.0% | n/a (0/0) | n/a | n/a | \$0.00029 | 5,038 ms |
| `v1_grounding` | grounding | 200 | 197 | 3 | 100 (98 / 2) | 0.0% (0.0%–3.9%) | 1.5% | 100.0% (3/3) | 0.0% | n/a | \$0.00040 | 8,151 ms |
| `v2_blind_solver` | grounding, blind_solver | 200 | 196 | 4 | 100 (98 / 2) | 0.0% (0.0%–3.9%) | 2.0% | 100.0% (4/4) | 0.0% | n/a | \$0.00055 | 11,093 ms |
| `v3_dedup` | grounding, blind_solver, dedup | 200 | 186 | 14 | 100 (98 / 2) | 0.0% (0.0%–4.1%) | 7.0% | 100.0% (9/9) | 0.0% | n/a | \$0.00058 | 13,842 ms |
| `v4_quality` | grounding, blind_solver, dedup, quality | 200 | 154 | 46 | 100 (98 / 2) | 0.0% (0.0%–5.4%) | 23.0% | 100.0% (31/31) | 0.0% | n/a | \$0.00088 | 23,163 ms |

\*_Coverage caveat:_ **137 / 200** questions in batch `#2` have filter results saved (all **100 / 100** questions in the fixed-seed human-labelled sample plus `37` others before stopping to stay within the free-tier time budget). Because the remaining `63` unlabelled questions were not filtered, `Rejection Rate` over `200` understates the true rate; inside the `98` decided labelled questions, `v4_quality` rejected **31 / 98 (31.6%)**. Latency includes `4.2 s` free-tier pacing (`15 RPM`).

## Player Test Results

_Pending real player sessions (seeded `is_demo = true` data is excluded from all reports)._

## What Did Not Work

- **Single-pass human labelling missed real defects:** the initial 100-question labelling pass completed in ~6 minutes with `98 pass`, `0 fail`, and `2 unsure`. Because `0` fails were recorded, formal filter recall is `n/a` and every filter catch was counted as a false rejection (`precision = 0.0%`), even though manual inspection of filter rejections revealed genuine defects (duplicate options, near-duplicate questions, unsupported claims).
- **`v4` quality rubric was over-aggressive:** it drove **28 of 31** rejections inside the labelled sample (e.g., rejecting **Q#15** about the future 2027 PDC World Darts Championship prize fund as `"trivial"`, and **Q#13** as `"trivial"` for Bollywood fans). Needs rubric tightening on `dev` before live rounds.
- **Model availability & free-tier limits:** `gemini-2.5-flash` and `gemini-2.5-flash-lite` returned `404 NOT_FOUND` ("no longer available to new users"). Free-tier `gemini-3.1-flash-lite` is capped at `15 RPM`. Without an explicit request timeout, one SDK call hung for 3.5 minutes; transient `504 DEADLINE_EXCEEDED` and `ReadTimeout` errors also occurred until added to retry handling.

## Remaining Failures

Real defects caught by filters inside the 100-question sample (all initially marked `pass` by the fast first labelling pass):

- **`blind_solver` — Q#60** (*"Which 1965 novel is the 2021 film 'Dune' adapted from?"*): two options were effectively identical (`"The 1965 novel by Frank Herbert"` and `"Frank Herbert's 1965 novel"`).
- **`blind_solver` — Q#98** (*Zendaya worldwide box-office gross*): multiple defensible numeric options.
- **`grounding` — Q#18** (*"How many total editions of the World Darts Championship have been organized by the PDC?"*): evidence quote only stated the 34th championship was organized by the PDC, not the total count.
- **`dedup` — Q#33 vs Q#32** (`cosine = 0.968`): near-identical Elizabeth Debicki awards question.
- **`dedup` — Q#42 vs Q#39** (`cosine = 0.916`): near-identical Bel Powley TV series question.

No labelled accepted failures remain unflagged yet (`0` human `fail` labels in pass 1). A second careful blind review of the 31 rejected questions and a fresh confirmation batch are the highest-leverage next step.

## Limitations and Next Steps

- In-memory rate limiter assumes a single backend process.
- SQLite is well-suited for low-to-moderate traffic with persistent volume + scheduled backups (`scripts/backup_sqlite.py`).
- Trending Wikipedia top-pageviews skewed heavily toward `film_and_tv` on the snapshot day (`59 / 89` accepted topics). Stratified topic sampling across categories would improve diversity.
- Next steps: perform a careful second blind review of disagreements (without editing historical pass-1 records blindly), tighten the `v4` quality rubric on `dev` only, finish filtering the remaining `63` unlabelled `eval` questions, run a fresh confirmation batch using the Label tab batch picker, deploy over HTTPS ([docs/deploy.md](docs/deploy.md)), and gather real player sessions before claiming any bandit advantage.
