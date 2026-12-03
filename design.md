# Data-Question Agent: Every Number Backed by a Query

## Motivation and outcome

While ranking BITS PS-II stations from my own scraped PSMS sheet, an LLM gave me false answers about the stations, and I had no way to see where its numbers came from. I built an agent where every number in an answer is backed by a SQL query that I can re-run.

**Outcome (stated before building):** given a tabular file (CSV, Parquet or JSON) and a plain-English question, return an answer in which every number is backed by a SQL query the agent ran, and re-running that query reproduces the number.

A stranger can check any run: re-run the cited query and compare. The verifier does exactly this in code and returns PASS, FAIL or UNVERIFIABLE (no numbers to check). The repo uses the public Titanic dataset (891 rows); my PS-II data stays on my machine.

## Design choices

One rule runs through every choice: nothing that decides PASS or FAIL depends on the model following instructions. Precision and matching live in code or SQL.

| Area | Chose | Rejected | Why |
| --- | --- | --- | --- |
| Language | Python | TypeScript, Go | Best data and LLM libraries; fastest to build |
| Query engine | DuckDB | SQLite, PostgreSQL, Spark | Queries CSV/Parquet files directly with no load step or server; built for analytics. SQLite needs an import first; Postgres needs a server; Spark is overkill for small files |
| Model | Ollama, `qwen3.5:4b`, local on CPU, thinking off, temperature 0 | Gemini (`gemini-3.1-flash-lite`) and Groq (`openai/gpt-oss-120b`), both free tier; both stay as switchable backends | Both cloud free tiers hit their limits during batches (429 quota/rate limits; Gemini also 503 "overloaded"), so a 20-question batch couldn't finish. Local has no limits, keeps data on the machine, and is the same model every run. The cost is speed: 1–6 min per question on CPU |
| Agent loop | Own loop (~100 lines) using native tool calling | LangChain / LangGraph | Every step is visible and logged; easy to explain and debug |
| Tools | One tool: `run_query` (read-only SQL) | `describe_table` as a tool | Schema + 5 sample rows go in the first message: saves a turn, and a small model might skip the call and guess column names |
| Result size | 100-row cap with a `truncated` flag | No cap | Protects the context window. Aggregates run over all rows in DuckDB, so the cap never changes an answer; the flag tells the model to refine instead of guessing |
| Loop limit | 8 turns | Unbounded | Stops a confused model from looping forever |
| Final answer | Separate JSON call after the tool loop (answer + claims) | Schema-constrained output in the same call as tools | A forced schema could stop the model from calling tools at all |
| Logging | JSON lines per run; logger passed into `run_agent` | Logger created inside, or only final results logged | Testable; every LLM call, tool call and its duration is recorded |
| Verification | Separate deterministic code with its own DuckDB connection | LLM self-check | A model should not grade itself; a fresh connection re-runs queries like a stranger would |
| Error handling | SQL errors returned to the model as data; provider errors retried and logged | Crash on first error | DuckDB's messages ("did you mean stipend?") let the model fix its own query |
| Tests | pytest regression tests built from real failing logs | Hand-written examples only | Proves the fix in both directions (see Phase 2) |

## Model and provider

All reported results (before and after the Phase 2 fix) come from **Ollama running `qwen3.5:4b` locally on a CPU-only laptop**.

- **Settings:** `temperature 0`, `think: false`, non-streaming, native `/api/chat` with tool calling. The final answer uses Ollama's `format` field with the answer JSON schema.
- **Start-up:** if `OLLAMA_HOST` is localhost and the server is down, the agent starts `ollama serve` itself. HTTP timeout per call is 600 s.
- **Why thinking is off:** with thinking on, single calls ran past the timeout on CPU. With it off, the model sometimes did arithmetic itself, which led to the SQL-only prompt rules and the number gate in the loop.
- **One interface, three backends:** `llm.py` picks `ollama`, `gemini` or `groq` from `LLM_PROVIDER`. Each backend exposes `ensure_ready()` and `chat(messages, tools, response_format)`, so the loop and verifier don't change when the provider does.

| Provider | Model | What happened |
| --- | --- | --- |
| Ollama (local, CPU) | `qwen3.5:4b` | Used for the final runs. No limits and fully private, but slow; with thinking on, calls timed out. |
| Gemini (free tier) | `gemini-3.1-flash-lite` | Fast. Needed a fix to echo the tool call's `thought_signature` back (400 otherwise). Then hit 503 "overloaded" and 429 quota errors. |
| Groq (free tier) | `openai/gpt-oss-120b` | Fastest. Cloudflare blocked urllib's default User-Agent (403 "1010") until a custom one was set. Hit 429 token-per-minute limits; once returned 400 "Tool choice is none, but model called a tool" on the final call. |

## Privacy

The model never sees the whole file. I treated the data as if it belonged to a customer.

- **What the model sees:** the column names and types, the row count, 5 sample rows, the question, and the results of the queries it runs (at most 100 rows each).
- **What the logs keep:** the question, the plan, every query with its result, the final answer, the verdict, and the time of each call. Logs are local files and are not committed.
- **What never leaves my machine:** the data files, the DuckDB engine (runs in-process), and my real PS-II station data, which is not in the repo. Reviewers run the agent on the public Titanic dataset.
- **Limit:** with a cloud model, the 5 sample rows and query results do go to the provider. With a local Ollama model, nothing leaves the machine.

## Concurrency

Questions run one at a time, and the steps inside a run must stay in order.

- **Must not run in parallel:** the steps of one run. Each LLM call depends on the previous tool result, and each query depends on what the model learned.
- **Kept sequential on purpose:** the batch of questions. Free-tier providers returned rate-limit errors (429) even at one run at a time, and a local model on a CPU-only laptop would only slow down further.
- **Isolated:** the verifier opens its own DuckDB connection, so nothing the agent did in its session (views, settings) can affect the check. Runs share no state.
- **Could run in parallel later:** separate questions on separate connections, with a semaphore sized to the provider's rate limit.

## Phase 2 bug: the verifier failed correct answers

Re-checking the same 20 saved answers after the fix moved the verdicts from 13 PASS / 6 FAIL / 1 UNVERIFIABLE to 17 / 2 / 1, and every changed verdict was a false alarm.

**Symptom.** I ran 20 varied questions (counts, filters, grouping, ranking, missing data, unanswerable questions) and read every log. Of the 6 FAILs, 4 had correct answers. Across all 104 runs, about 10 of 17 FAILs were false alarms of this kind.

**Hypothesis.** The verifier compared how a value was *written*, not what it *meant*.

**Log lines that confirmed it.**

| Run | Question | Cell in query result | Model's claim | Why it failed |
| --- | --- | --- | --- | --- |
| 215538-f77e | Ports by average fare | `null` (empty) | `"null"` (text) | Text "null" ≠ Python `None` |
| 220156-59b6 | Top 3 family sizes | `1` | `"size 1"` | Extra word around the number |
| 221732-cd5b | Best chances of survival | `"female"` | `"females"` | Plural |
| 220715-a239 | Missing cabin, survival rate | `0.29985443959243085` | `0.2998544395924308` | Model truncated; tolerance only accepted rounding |

The float case was the subtle one. The claim has 16 decimals, so the verifier compared it with `round(cell, 16)` = `0.2998544395924309`. The model had cut the number off rather than rounding it, so …08 ≠ …09. This also killed an earlier hypothesis, that tolerance was missing: tolerance existed but only handled rounding.

**Fix (deterministic, in code).**

1. Empty values: `None`, `"null"` and `"none"` (any case) are one value.
2. Numeric columns: extract the single number from a text claim (`"size 1"` → 1); zero or several numbers never match.
3. Text columns: lowercase and trim; if they still differ, strip one trailing "s" from both the claim and the cell (a lone "s", such as port S, is never stripped). No fuzzy matching.
4. Precision: a claim with decimals matches within one unit of its last written decimal. Whole numbers must match exactly, so 537 never matches 538.

**Fixes considered and rejected.**

- *Fuzzy string similarity:* "male" and "female" are nearly identical strings, so a wrong answer could PASS. A checker that passes wrong answers is worse than one that fails right ones.
- *Prompt rules ("copy values exactly", "always ROUND"):* rely on a model obeying, which breaks the core rule.
- *Claims that point to a cell instead of copying the value:* removes copying entirely, but changes the schema, prompt and verifier; too large for the time available.

**Result.** I re-ran the fixed verifier on the 20 saved pre-fix answers, without re-running the agent, so model randomness cannot explain the change. Four verdicts moved from FAIL to PASS, none moved from PASS to FAIL, and the 2 real errors still fail: an invented ratio (claimed 0.2171; the query returned 0.2664) and a run that hit the 8-turn limit on an unanswerable question. Regression tests cover all 6 cases plus `male` ≠ `female` and `537` ≠ `538`. A fresh 20-question run after the fix also gave 17 / 2 / 1.

| Log | Question | Before | After |
| --- | --- | --- | --- |
| 214559-1ab7 | Children vs adults survival, ratio | FAIL | FAIL (invented ratio) |
| 215538-f77e | Ports ranked by average fare | FAIL | **PASS** |
| 220156-59b6 | Top 3 family sizes | FAIL | **PASS** |
| 220715-a239 | Missing cabin, survival rate | FAIL | **PASS** |
| 221732-cd5b | Group with best chances | FAIL | **PASS** |
| 223501-5863 | Travelling with a pet or dog | FAIL | FAIL (hit turn limit) |
| other 13 | — | PASS | PASS |
| 224715-78d8 | Survival rate by nationality | UNVERIFIABLE | UNVERIFIABLE |

## Phase 2 feature: observable, bounded retries

I moved provider retries into one logged layer, because 12 runs ended in provider errors and the logs showed no trace of what had been retried.

- **Log evidence:** across 104 runs, 4 failed on 503 (provider overloaded), 3 on 429 (rate limit or quota) and 2 on timeouts, plus other provider 400/403 errors. The HTTP helper `post_json` was already retrying silently up to 6 times, so none of those retries appeared in any run log.
- **What I built:** `llm.chat()` retries 429, 503 and timeouts for up to 5 attempts, waiting 2, 4, 8 and 16 s; any other error is raised at once. Each retry writes a `retry` event to the run log (provider, attempt, error, wait). I set the helper's own retries to 1 so the two layers don't multiply.
- **Test:** a fake backend returns a 429, then a timeout, then success; the test checks 3 calls, waits of 2 s and 4 s, and 2 logged `retry` events, with no network.
- **Trade-offs:** the provider's Retry-After header is no longer used. Not yet tested against a live provider error.

## Limitations and next steps

A PASS proves the numbers are backed by queries, not that the question was understood correctly.

- "Survival rate by nationality" once passed using the embarkation port, which is not nationality.
- Passengers with no recorded port were ranked first by fare as if "null" were a port, and the run passed. Next step from the logs: a NULL guard, starting with null counts per column in the schema message.
- One genuine error (counting passengers with no age as adults) came from the same missing-data gap.
- Speed: the pre-fix batch had a median of 182 s per question, mostly model thinking time. Next step: turn thinking off for the final JSON call and measure.

## Coding assistant usage

I used Claude (chat) to compare design options and trace logs, and Claude Code to write code from specs I decided. Every design decision above was mine, made from listed options.

What the assistants got wrong:

- An early DuckDB snippet bound a file path as a `?` parameter inside `CREATE VIEW`, which DuckDB does not allow.
- My precision rule as first written ("within one unit of the last decimal") would have let 537 match 538. Claude Code caught this and kept whole numbers exact.
- A loop review flagged `describe_table` as a missing tool; it was deliberately pre-loaded into the first message instead.
- The retry feature first cut attempts from 6 to 3 without noting that free-tier 429s would then give up sooner; I raised it to 5.
- [add anything else from ai_usage.md]