import time
from collections import Counter
from pathlib import Path

from agent.logger import RunLogger
from agent.loop import run_agent
from agent.verifier import verify

QUESTIONS_FILE = Path(__file__).resolve().parent / "questions.txt"


def _read_questions() -> list[tuple[str, str]]:
    """Read 'file | question' lines; skip blanks and lines starting with #."""
    items = []
    for line in QUESTIONS_FILE.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        file_path, sep, question = line.partition("|")
        if not sep:
            print(f"Skipping malformed line (expected 'file | question'): {line}")
            continue
        items.append((file_path.strip(), question.strip()))
    return items


def _run_one(file_path: str, question: str) -> tuple[str, str | None, str, str]:
    """Run one question with its own log. Returns (verdict, answer, detail, run_id)."""
    logger = RunLogger()
    logger.start(file_path, question)
    try:
        result = run_agent(file_path, question, logger)
        verdict, reasons = verify(result, file_path)
        logger.log_event("verdict", {"verdict": verdict, "reasons": reasons})
        return verdict, result["answer"], "; ".join(reasons), logger.run_id
    except Exception as e:                       # one bad question must not stop the batch
        logger.log_event("error", {"type": type(e).__name__, "message": str(e)})
        return "ERROR", None, f"{type(e).__name__}: {e}", logger.run_id
    finally:
        logger.finish()


def main() -> None:
    """Run every question in questions.txt and print a summary."""
    questions = _read_questions()
    rows = []
    for i, (file_path, question) in enumerate(questions, 1):
        print(f"[{i}/{len(questions)}] {question}")
        start = time.time()
        verdict, answer, detail, run_id = _run_one(file_path, question)
        seconds = time.time() - start
        rows.append((verdict, seconds, question, detail, run_id))
        print(f"    {verdict} ({seconds:.1f}s)  log: {run_id}")

    print("\n=== Summary ===   (log file = logs/<log id>.jsonl)")
    for verdict, seconds, question, detail, run_id in rows:
        print(f"{verdict:13} {seconds:6.1f}s  {run_id}  {question}")
        if verdict != "PASS":
            print(f"{'':13} {'':7}  -> {detail[:150]}")

    counts = Counter(v for v, _, _, _, _ in rows)
    print("\n" + ", ".join(f"{k}: {n}" for k, n in sorted(counts.items())) + f"  (total {len(rows)})")

    raise SystemExit(0 if rows and counts["PASS"] == len(rows) else 1)


if __name__ == "__main__":
    main()