"""List exact Gemini model IDs accessible with GEMINI_API_KEY (excluding 'latest' aliases).

Run from backend/:
    .venv/Scripts/python.exe -m app.generation.list_models
"""

from app.config import get_settings


def list_accessible_models() -> list[dict[str, object]]:
    api_key = get_settings().gemini_api_key
    if not api_key:
        raise ValueError("GEMINI_API_KEY is not set in .env.")

    from google import genai

    client = genai.Client(api_key=api_key)
    models = []
    for m in client.models.list():
        name = getattr(m, "name", "") or ""
        short_id = name.removeprefix("models/")
        if "latest" in short_id.lower():
            continue
        supported = list(getattr(m, "supported_actions", None) or [])
        models.append(
            {
                "id": short_id,
                "display_name": getattr(m, "display_name", ""),
                "supported_actions": supported,
                "input_token_limit": getattr(m, "input_token_limit", None),
                "output_token_limit": getattr(m, "output_token_limit", None),
            }
        )
    return sorted(models, key=lambda item: str(item["id"]))


if __name__ == "__main__":
    for row in list_accessible_models():
        actions = ", ".join(row["supported_actions"]) if row["supported_actions"] else "unknown"
        print(f"{row['id']:40s} | actions: {actions} | in={row['input_token_limit']} out={row['output_token_limit']}")
