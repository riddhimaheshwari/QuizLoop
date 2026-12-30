from contextlib import asynccontextmanager
from collections.abc import AsyncIterator

from fastapi import Depends, FastAPI
from fastapi.middleware.cors import CORSMiddleware
from sqlalchemy import inspect, text
from sqlalchemy.orm import Session

from app.config import get_settings
from app.db import get_db, init_db
from app.schemas import HealthResponse


@asynccontextmanager
async def lifespan(_app: FastAPI) -> AsyncIterator[None]:
    init_db()
    yield


app = FastAPI(
    title="QuizLoop API",
    version="0.1.0",
    description="Self-improving trivia engine backend.",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "http://localhost:5173",
        "http://127.0.0.1:5173",
    ],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/api/health", response_model=HealthResponse)
def health_check(db: Session = Depends(get_db)) -> HealthResponse:
    db.execute(text("SELECT 1"))
    inspector = inspect(db.bind)
    tables = inspector.get_table_names() if inspector is not None else []
    settings = get_settings()
    return HealthResponse(
        status="ok",
        database="ok",
        tables_count=len(tables),
        gemini_key_configured=bool(settings.gemini_api_key),
        admin_token_configured=bool(settings.admin_token and settings.admin_token != "change-me-to-a-long-random-string"),
    )
