"""Groq backend: OpenAI-compatible endpoint."""
from agent.llm_common import build_openai_payload, from_openai_message, get_env, post_json

BASE_URL = "https://api.groq.com/openai/v1"
MODEL = get_env("GROQ_MODEL", "openai/gpt-oss-120b")          # check the id on console.groq.com/docs/models


def ensure_ready() -> None:
    """Fail early with a clear message if the API key is missing."""
    if not get_env("GROQ_API_KEY"):
        raise RuntimeError(
            "GROQ_API_KEY is not set. Put GROQ_API_KEY=... in .env or set the environment variable."
        )


def chat(messages: list[dict], tools: list[dict], response_format: dict | None = None) -> dict:
    """Return {"message": {...}} with tool-call arguments as dicts.

    Groq only supports json_schema structured output on some models (the gpt-oss ones);
    other models fall back to plain JSON mode, which does not enforce the schema.
    Structured output cannot be combined with tools, which is fine: the final call has none.
    """
    payload = build_openai_payload(MODEL, messages, tools)
    if response_format is not None:
        if MODEL.startswith("openai/gpt-oss"):
            payload["response_format"] = {
                "type": "json_schema",
                "json_schema": {"name": "answer", "schema": response_format},
            }
        else:
            payload["response_format"] = {"type": "json_object"}
    headers = {"Authorization": f"Bearer {get_env('GROQ_API_KEY')}"}
    body = post_json(f"{BASE_URL}/chat/completions", payload, headers, "Groq")
    return {"message": from_openai_message(body["choices"][0]["message"])}
