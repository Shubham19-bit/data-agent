import json
from agent.llm import chat, ensure_ready
from agent.tools import load_data, describe_table, run_query, TOOLS
import time
from agent.logger import RunLogger
from agent.verifier import ungrounded_numbers
MAX_NUDGES = 3
MAX_TURNS = 8

SYSTEM_PROMPT = (
    "You answer questions about a data table named `data` by running SQL queries "
    "with the run_query tool. Rules: "
    "1) Every number in your answer must be computed by a SQL query that you ran, and must "
    "appear in that query's result. This includes counts, sums, averages, minimums, maximums, "
    "differences, ratios, percentages and rates, and also rounding and unit conversions. "
    "2) Never do any calculation yourself, not even simple arithmetic like dividing two "
    "numbers from a result, and never round a number yourself. If you need a derived number, "
    "write another query that computes it, for example ROUND(x, 2) or a / b in SQL. "
    "3) Never write a number in your answer that you did not receive in a query result. "
    "If the data cannot give the number, say so instead of guessing. "
    "4) If a result is marked truncated, refine the query instead of using the partial rows. "
    "5) If a query errors, fix it and try again. "
    "6) Always use ORDER BY whenever a query has GROUP BY or LIMIT, so that running the "
    "same query again returns the same rows in the same order. "
    "7) Give every computed column an alias, for example COUNT(*) AS n. Write a ratio as one "
    "number, for example '1.84 times as many', never as '1:1.84'. "
    "8) When you have the answer, reply in plain text and do not call a tool."
)

ANSWER_SCHEMA = {
    "type": "object",
    "properties": {
        "answer": {"type": "string"},
        "claims": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "value": {"type": ["number", "string"]},
                    "query_id": {"type": "integer"},
                    "column": {"type": "string"},
                },
                "required": ["value", "query_id", "column"],
            },
        },
    },
    "required": ["answer", "claims"],
}

import time
from agent.logger import RunLogger


def _logged_chat(logger: RunLogger, messages: list[dict], tools: list[dict],
                 response_format: dict | None = None) -> dict:
    t = time.time()
    response = chat(messages, tools, response_format, logger=logger)
    logger.log_event("llm_call", {
        "n_messages": len(messages),
        "last_message_sent": messages[-1],
        "reply": response["message"],
        "seconds": round(time.time() - t, 2),
    })
    return response
    

def run_agent(file_path: str, question: str, logger: RunLogger) -> dict:
    """Answer a plain-English question about a data file.

    Should drive the agent loop: call the LLM, execute any tool calls it
    requests, feed results back, and stop when a final answer is produced.
    Every number in the returned answer must be backed by a query that was
    actually run, and re-running that query must reproduce the number.
    Returns a dict containing the answer and the evidence behind it.
    """
    ensure_ready()
    con = load_data(file_path)
    schema = describe_table(con)

    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": (
            f"Table schema:\n{json.dumps(schema, default=str)}\n\n"
            f"Question: {question}"
        )},
    ]
    executed = []      # every query that actually ran, with its result
    finished=False
    nudges=0
    for _ in range(MAX_TURNS):
        response = _logged_chat(logger, messages, TOOLS)          
        msg = response["message"]
        messages.append(msg)                 # keep the model's turn in the conversation

        tool_calls = msg.get("tool_calls")
        if not tool_calls:
            bad = ungrounded_numbers(msg.get("content", ""), executed, question)
            if bad and nudges < MAX_NUDGES:
                nudges += 1
                messages.append({"role": "user", "content": (
                    f"These numbers are not in any query result: {', '.join(bad)}. "
                    "Do not calculate anything yourself. Write a SQL query that computes "
                    "each one, run it, then answer."
                )})
                continue
            finished = True
            break
        for call in tool_calls:
            fn = call["function"]
            if fn["name"] == "run_query" and "query" in fn["arguments"]:
                result = run_query(con, fn["arguments"]["query"])
            else:
                result = {"error": f"Unknown tool or missing 'query' argument: {fn['name']}"}

            result["query_id"] = len(executed)   # id = position in the executed list
            executed.append(result)
            logger.log_event("tool_call", {                       # add this
                "name": fn["name"],
                "arguments": fn["arguments"],
                "result": result,
            })
            messages.append({                                     # feed the result back to the model
                "role": "tool",
                "tool_name": fn["name"],
                "content": json.dumps(result, default=str),
            })
    FINAL_INSTRUCTION = (
        "Now give your final answer as JSON. In `answer`, write a full sentence for the user. "
        "In `claims`, list every number or value you state in the answer, each with the "
        "query_id of the result it came from and the column name. "
        "Use only values that appear in the query results."
    )

    messages.append({"role": "user", "content": FINAL_INSTRUCTION})
    final = _logged_chat(logger, messages, [], ANSWER_SCHEMA)
    raw = final["message"]["content"]

    try:
        parsed = json.loads(raw)
        format_ok = True
    except json.JSONDecodeError:
        parsed = {"answer": raw, "claims": []}
        format_ok = False

    result = {
        "question": question,
        "answer": parsed.get("answer"),
        "claims": parsed.get("claims", []),
        "queries": executed,
        "finished": finished,
        "format_ok": format_ok,
    }
    logger.log_event("answer", result)
    return result
