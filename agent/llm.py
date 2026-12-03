"""Picks the LLM backend. Set LLM_PROVIDER in .env to: ollama, gemini or groq (default: gemini).

Every backend exposes the same two functions, so loop.py does not care which one runs:
    ensure_ready()                                 -> None  (checks the key / starts the server)
    chat(messages, tools, response_format=None)    -> {"message": {"role", "content", "tool_calls"?}}

chat() retries provider errors 429 / 503 and timeouts with exponential backoff.
"""
import time
import urllib.error

from agent import llm_gemini, llm_groq, llm_ollama
from agent.llm_common import ProviderHTTPError, get_env

_BACKENDS = {"ollama": llm_ollama, "gemini": llm_gemini, "groq": llm_groq}

PROVIDER = get_env("LLM_PROVIDER", "gemini").strip().lower()
if PROVIDER not in _BACKENDS:
    raise RuntimeError(f"LLM_PROVIDER={PROVIDER!r} is not one of: {', '.join(_BACKENDS)}")

_backend = _BACKENDS[PROVIDER]
ensure_ready = _backend.ensure_ready

MAX_ATTEMPTS = 5          # total tries, including the first
BASE_DELAY = 2.0          # seconds; waits are 2, 4, 8, 16 (BASE_DELAY * 2**(attempt-1))
RETRY_CODES = (429, 503)


def _is_retryable(e: Exception) -> bool:
    if isinstance(e, ProviderHTTPError):
        return e.code in RETRY_CODES
    if isinstance(e, TimeoutError):                  # read timeout (socket.timeout is TimeoutError)
        return True
    return isinstance(e, urllib.error.URLError) and isinstance(e.reason, TimeoutError)   # connect timeout


def chat(messages: list[dict], tools: list[dict], response_format: dict | None = None,
         logger=None) -> dict:
    """Send a conversation and tool definitions to the chosen LLM backend.

    Retries 429 / 503 / timeouts up to MAX_ATTEMPTS total, logging a `retry` event each time.
    """
    for attempt in range(1, MAX_ATTEMPTS + 1):
        try:
            return _backend.chat(messages, tools, response_format)
        except Exception as e:
            if attempt == MAX_ATTEMPTS or not _is_retryable(e):
                raise
            wait = BASE_DELAY * 2 ** (attempt - 1)
            if logger is not None:
                logger.log_event("retry", {
                    "provider": PROVIDER,
                    "attempt": attempt,
                    "max_attempts": MAX_ATTEMPTS,
                    "error": f"{type(e).__name__}: {e}"[:300],
                    "wait_seconds": wait,
                })
            time.sleep(wait)
