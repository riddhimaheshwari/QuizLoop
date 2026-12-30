from pydantic import BaseModel


class HealthResponse(BaseModel):
    status: str
    database: str
    tables_count: int
    gemini_key_configured: bool
    admin_token_configured: bool
