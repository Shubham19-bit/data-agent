"""Gemini backend: Google's OpenAI-compatible endpoint."""
from agent.llm_common import build_openai_payload, from_openai_message, get_env, post_json

BASE_URL = "https://generativelanguage.googleapis.com/v1beta/openai"
MODEL = get_env("GEMINI_MODEL", "gemini-3.5-flash-lite")      # check the id in AI Studio


def ensure_ready() -> None:
    """Fail early with a clear message if the API key is missing."""
    if not get_env("GEMINI_API_KEY"):
        raise RuntimeError(
            "GEMINI_API_KEY is not set. Put GEMINI_API_KEY=... in .env or set the environment variable."
        )


def chat(messages: list[dict], tools: list[dict], response_format: dict | None = None) -> dict:
    """Return {"message": {...}} with tool-call arguments as dicts."""
    payload = build_openai_payload(MODEL, messages, tools)
    if response_format is not None:
        payload["response_format"] = {
            "type": "json_schema",
            "json_schema": {"name": "answer", "schema": response_format},
        }
    headers = {"Authorization": f"Bearer {get_env('GEMINI_API_KEY')}"}
    body = post_json(f"{BASE_URL}/chat/completions", payload, headers, "Gemini")
    return {"message": from_openai_message(body["choices"][0]["message"])}
