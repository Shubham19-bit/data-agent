import argparse

from agent.logger import RunLogger
from agent.loop import run_agent
from agent.verifier import verify


def main() -> None:
    """CLI entry point: python run.py <file> "<question>"."""
    parser = argparse.ArgumentParser(description="Ask a question about a data file.")
    parser.add_argument("file", help="path to the data file (.csv, .parquet, .json)")
    parser.add_argument("question", help="plain-English question, in quotes")
    args = parser.parse_args()

    logger = RunLogger()
    logger.start(args.file, args.question)
    try:
        result = run_agent(args.file, args.question, logger)
        verdict, reasons = verify(result, args.file)
        logger.log_event("verdict", {"verdict": verdict, "reasons": reasons})
    except Exception as e:
        logger.log_event("error", {"type": type(e).__name__, "message": str(e)})
        raise
    finally:
        logger.finish()

    print(f"Answer:  {result['answer']}")
    print(f"Verdict: {verdict}")
    for reason in reasons:
        print(f"  - {reason}")

    print("Queries run:")
    for q in result["queries"]:
        print(f"  [{q['query_id']}] {q.get('query', '(no query)')}")
    print(f"Log: {logger.path}")

    raise SystemExit(0 if verdict == "PASS" else 1)


if __name__ == "__main__":
    main()