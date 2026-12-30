# QuizLoop

A self-improving trivia engine that discovers trending Wikipedia topics, generates multiple-choice questions with Gemini, filters bad questions through modular checks, serves accepted questions in a mobile-first swipe feed, and uses player behavior (Thompson sampling) to pick future topic categories.

> **Status:** Under active development (Phase 1: Project skeleton). Real results sections below are intentionally blank until real runs produce them.

## Problem

LLM-generated trivia questions often suffer from hallucinated facts, weak distractors, multiple defensible answers, duplicates, or awkward wording. QuizLoop measures where raw generation fails, tests each quality filter step-by-step on frozen data, and evaluates whether a bandit topic selector improves player engagement over random selection.

## Live Link

_Not deployed yet._

## Architecture

_Diagram will be added once the full pipeline and feed are implemented._

## Setup

### Prerequisites
- Python 3.13
- Node.js & npm
- A Gemini API key (see `.env.example`)

### Backend
```powershell
cd backend
py -3.13 -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
uvicorn app.main:app --reload
```

### Frontend
```powershell
cd frontend
npm.cmd install
npm.cmd run dev
```

### Environment Variables
Copy `.env.example` to `.env` in the repo root and fill in the values. Never commit `.env`.

### Tests
```powershell
cd backend
.\.venv\Scripts\python.exe -m pytest
```

## How Each Filter Works

_To be completed in Phase 5._

## Evaluation Method

_To be completed in Phase 4._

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

_Pending completion._
