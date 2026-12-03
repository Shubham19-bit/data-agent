"""Code shared by the LLM backends: .env loading, message conversion, HTTP with retries."""
import json
import os
import time
import urllib.error
import urllib.request
from pathlib import Path

ENV_FILE = Path(__file__).resolve().parent.parent / ".env"
TIMEOUT = 600          # seconds per HTTP request
MAX_ATTEMPTS = 1       # no retry here: llm.chat() retries 429 / 503 / timeouts (exponential backoff)


class ProviderHTTPError(RuntimeError):
    """An HTTP error from an LLM provider; `code` is the status (429, 503, ...)."""

    def __init__(self, message: str, code: int):
        super().__init__(message)
        self.code = code


def load_dotenv() -> None:
    """Minimal .env reader (KEY=VALUE lines). Real environment variables win."""
    if not ENV_FILE.exists():
        return
    for line in ENV_FILE.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, _, value = line.partition("=")
        os.environ.setdefault(key.strip(), value.strip().strip('"').strip("'"))


load_dotenv()


def get_env(name: str, default: str = "") -> str:
    return os.environ.get(name, default)


def _retry_after(e: urllib.error.HTTPError) -> float | None:
    try:
        return float(e.headers.get("retry-after"))
    except (TypeError, ValueError):
        return None


def post_json(url: str, payload: dict, headers: dict, label: str) -> dict:
    """POST JSON and return the parsed reply. Retries 429/503 with backoff."""
    data = json.dumps(payload).encode("utf-8")
    # Some providers (Groq, behind Cloudflare) reject urllib's default User-Agent with a 403 "error code: 1010".
    all_headers = {"Content-Type": "application/json", "User-Agent": "data-agent/1.0", **headers}
    for attempt in range(MAX_ATTEMPTS):
        req = urllib.request.Request(url, data=data, headers=all_headers)
        try:
            with urllib.request.urlopen(req, timeout=TIMEOUT) as resp:
                return json.load(resp)
        except urllib.error.HTTPError as e:
            if e.code in (429, 503) and attempt < MAX_ATTEMPTS - 1:
                wait = _retry_after(e) or 5 * (attempt + 1)      # 5, 10, 15, ... seconds
                time.sleep(min(wait, 60))
                continue
            detail = e.read().decode("utf-8", "replace")[:500]
            raise ProviderHTTPError(f"{label} API error {e.code}: {detail}", e.code) from None
    raise RuntimeError(f"{label} API: no response after {MAX_ATTEMPTS} attempts")


def to_openai_messages(messages: list[dict]) -> list[dict]:
    """Convert the loop's messages into the OpenAI-style shape (Gemini, Groq).

    The loop keeps tool-call arguments as dicts and tool results without ids;
    the API wants arguments as a JSON string and each tool result tied to a call id.
    """
    out, pending, n = [], [], 0
    for m in messages:
        if m["role"] == "assistant" and m.get("tool_calls"):
            calls, pending = [], []
            for c in m["tool_calls"]:
                n += 1
                if "_raw" in c:
                    # Echo the call exactly as the API sent it: Gemini needs its
                    # thought_signature (wherever it sits in the object) returned unchanged.
                    call = dict(c["_raw"])
                    if not call.get("id"):
                        call["id"] = f"call_{n}"
                    call.setdefault("type", "function")
                    pending.append(call["id"])
                    calls.append(call)
                    continue
                call_id = c.get("id") or f"call_{n}"
                pending.append(call_id)
                fn = c["function"]
                args = fn["arguments"]
                calls.append({
                    "id": call_id,
                    "type": "function",
                    "function": {
                        "name": fn["name"],
                        "arguments": args if isinstance(args, str) else json.dumps(args),
                    },
                })
            out.append({"role": "assistant", "content": m.get("content") or "", "tool_calls": calls})
        elif m["role"] == "tool":
            out.append({
                "role": "tool",
                "tool_call_id": pending.pop(0) if pending else "call_0",
                "content": m["content"],
            })
        else:
            out.append({"role": m["role"], "content": m.get("content") or ""})
    return out


def from_openai_message(msg: dict) -> dict:
    """Convert an OpenAI-style reply into the shape loop.py expects (arguments as a dict)."""
    out = {"role": "assistant", "content": msg.get("content") or ""}
    calls = msg.get("tool_calls") or []
    if calls:
        out["tool_calls"] = []
        for c in calls:
            fn = c["function"]
            args = fn.get("arguments") or "{}"
            if isinstance(args, str):
                try:
                    args = json.loads(args)
                except json.JSONDecodeError:
                    args = {}
            out["tool_calls"].append(
                {"id": c.get("id"), "function": {"name": fn["name"], "arguments": args}, "_raw": c}
            )
    return out


def build_openai_payload(model: str, messages: list[dict], tools: list[dict]) -> dict:
    payload = {"model": model, "messages": to_openai_messages(messages), "temperature": 0}
    if tools:                             # these APIs reject an empty tools list
        payload["tools"] = tools
    return payload
