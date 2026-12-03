"""Ollama backend: native /api/chat, a local (or remote) Ollama server."""
import subprocess
import time
import urllib.request

from agent.llm_common import get_env, post_json

HOST = get_env("OLLAMA_HOST", "http://localhost:11434")
MODEL = get_env("OLLAMA_MODEL", "qwen3.5:4b")          # exact tag from `ollama list`
THINK = get_env("OLLAMA_THINK", "false").lower() == "true"


def _is_up() -> bool:
    req = urllib.request.Request(HOST, headers={"User-Agent": "data-agent/1.0"})   # tunnels may block urllib's default UA
    try:
        with urllib.request.urlopen(req, timeout=10):
            return True
    except OSError:                       # URLError and timeouts are both OSError
        return False


def ensure_ready(wait_seconds: int = 30) -> None:
    """Make sure the Ollama server is running, starting `ollama serve` if it is local and down."""
    if _is_up():
        return
    if "localhost" not in HOST and "127.0.0.1" not in HOST:
        raise RuntimeError(f"Ollama at {HOST} is not reachable.")
    try:
        subprocess.Popen(["ollama", "serve"], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    except FileNotFoundError:
        raise RuntimeError("`ollama` is not on PATH. Install it or start it manually.")
    deadline = time.time() + wait_seconds
    while time.time() < deadline:
        if _is_up():
            return
        time.sleep(0.5)
    raise RuntimeError(f"Ollama did not start within {wait_seconds}s")


def chat(messages: list[dict], tools: list[dict], response_format: dict | None = None) -> dict:
    """Return {"message": {...}}; tool-call arguments already come back as dicts."""
    payload = {
        "model": MODEL,
        "messages": messages,
        "tools": tools,
        "stream": False,                  # one complete response, not chunks
        "think": THINK,
        "options": {"temperature": 0},    # keep runs as repeatable as possible
    }
    if response_format is not None:
        payload["format"] = response_format
    return post_json(f"{HOST}/api/chat", payload, {}, "Ollama")
