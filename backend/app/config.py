from pathlib import Path
import os

from dotenv import load_dotenv
from pydantic import BaseModel

# Project root is two levels above this file: backend/app/config.py -> repo root
REPO_ROOT = Path(__file__).resolve().parents[2]
ENV_PATH = REPO_ROOT / ".env"

# Load .env if present; existing OS environment variables take precedence.
load_dotenv(dotenv_path=ENV_PATH, override=False)


def _default_database_url() -> str:
    raw = os.getenv("DATABASE_URL", "").strip()
    if raw:
        return raw
    db_file = REPO_ROOT / "data" / "quizloop.db"
    return f"sqlite:///{db_file.as_posix()}"


class Settings(BaseModel):
    gemini_api_key: str = os.getenv("GEMINI_API_KEY", "").strip()
    generation_model: str = os.getenv("GENERATION_MODEL", "").strip()
    solver_model: str = os.getenv("SOLVER_MODEL", "").strip()
    embedding_model: str = os.getenv("EMBEDDING_MODEL", "").strip()
    admin_token: str = os.getenv("ADMIN_TOKEN", "").strip()
    contact_email: str = os.getenv("CONTACT_EMAIL", "").strip()
    database_url: str = _default_database_url()

    @property
    def data_dir(self) -> Path:
        return REPO_ROOT / "data"

    @property
    def prompts_dir(self) -> Path:
        return REPO_ROOT / "prompts"

    @property
    def reports_dir(self) -> Path:
        return REPO_ROOT / "reports"


def get_settings() -> Settings:
    """Return current settings loaded from environment / .env."""
    load_dotenv(dotenv_path=ENV_PATH, override=False)
    return Settings(
        gemini_api_key=os.getenv("GEMINI_API_KEY", "").strip(),
        generation_model=os.getenv("GENERATION_MODEL", "").strip(),
        solver_model=os.getenv("SOLVER_MODEL", "").strip(),
        embedding_model=os.getenv("EMBEDDING_MODEL", "").strip(),
        admin_token=os.getenv("ADMIN_TOKEN", "").strip(),
        contact_email=os.getenv("CONTACT_EMAIL", "").strip(),
        database_url=_default_database_url(),
    )
