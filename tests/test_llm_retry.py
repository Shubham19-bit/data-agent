"""Retry test for llm.chat(). Run with `python -m pytest tests` or `python tests/test_llm_retry.py`."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from agent import llm  # noqa: E402
from agent.llm_common import ProviderHTTPError  # noqa: E402


class _FakeLogger:
    def __init__(self):
        self.events = []

    def log_event(self, event_type, payload):
        self.events.append((event_type, payload))


def test_retry_429_then_timeout_then_success():
    calls, waits = [], []
    errors = [ProviderHTTPError("API error 429: slow down", 429), TimeoutError("timed out")]

    def fake_chat(messages, tools, response_format):
        calls.append(1)
        if errors:
            raise errors.pop(0)
        return {"message": {"role": "assistant", "content": "ok"}}

    real_chat, real_sleep = llm._backend.chat, llm.time.sleep
    llm._backend.chat, llm.time.sleep = fake_chat, waits.append     # no real network, no real waiting
    try:
        logger = _FakeLogger()
        reply = llm.chat([], [], logger=logger)
    finally:
        llm._backend.chat, llm.time.sleep = real_chat, real_sleep

    assert reply["message"]["content"] == "ok"
    assert len(calls) == 3                                   # 2 failures + 1 success
    assert waits == [2.0, 4.0]                               # exponential backoff
    retries = [p for e, p in logger.events if e == "retry"]
    assert [r["attempt"] for r in retries] == [1, 2]
    assert "429" in retries[0]["error"] and "TimeoutError" in retries[1]["error"]


if __name__ == "__main__":
    test_retry_429_then_timeout_then_success()
    print("ok    test_retry_429_then_timeout_then_success")
