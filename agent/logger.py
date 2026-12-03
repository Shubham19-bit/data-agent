import json
import secrets
import time
from datetime import datetime
from pathlib import Path

LOG_DIR = Path(__file__).resolve().parent.parent / "logs"



class RunLogger:
    """Records the events of a single agent run."""

    def start(self, file_path: str, question: str) -> None:
        """Begin logging a run.

        Should initialise whatever is needed to record this run (e.g. run id,
        timestamp, output location).
        """
        stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
        self.run_id = f"{stamp}-{secrets.token_hex(2)}"       # e.g. 20261202-153045-a3f9
        LOG_DIR.mkdir(exist_ok=True)
        self.path = LOG_DIR / f"{self.run_id}.jsonl"
        self._t0 = time.time()
        self._fh = open(self.path, "a", encoding="utf-8")
        self.log_event("start", {"file_path": file_path, "question": question})

    def log_event(self, event_type: str, payload: dict) -> None:
        """Record one event in the run.

        Should store an event of the given type (e.g. LLM call, tool call,
        tool result) along with its payload.
        """
        record = {
            "t": round(time.time() - self._t0, 3),
            "event": event_type,
            "payload": payload,
        }
        self._fh.write(json.dumps(record, default=str) + "\n")
        self._fh.flush()  

    def finish(self) -> None:
        """End logging a run.

        Should finalise and persist the run's log.
        """
        self.log_event("finish", {})
        self._fh.close()
