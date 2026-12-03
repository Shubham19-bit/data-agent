# data-agent

Ask a plain-English question about a data file (CSV, Parquet or JSON) and get an answer in which
**every number is backed by a SQL query the agent actually ran**. After each answer, an independent
verifier re-runs the cited queries on a fresh copy of the data and checks that they reproduce the
numbers. Each answer gets a verdict: `PASS`, `FAIL` or `UNVERIFIABLE`.

```text
> python run.py data\Titanic-Dataset.csv "How many passengers embarked from Cherbourg?"
Answer:  168 passengers embarked from Cherbourg.
Verdict: PASS
  - all 1 claim(s) reproduced and found in the query results
Queries run:
  [0] SELECT COUNT(*) AS passenger_count FROM data WHERE Embarked = 'C'
Log: logs\20261203-000354-6e5f.jsonl
```

---

## Contents

1. [How it works](#how-it-works)
2. [Setup](#setup)
3. [Configuration](#configuration)
4. [Running](#running)
5. [Verification rules](#verification-rules)
6. [Logs](#logs)
7. [Tests](#tests)
8. [Results](#results)
9. [Known limitations](#known-limitations)
10. [Project structure](#project-structure)

---

## How it works

```text
question + file
      │
      ▼
 load_data()  ── DuckDB, in memory, file materialized as table `data`, locked down
      │
      ▼
 agent loop (loop.py) ──► LLM ──► run_query tool (SELECT only) ──► result back to LLM
      │        ▲                                                        │
      │        └──── number gate: plain-text reply with numbers ◄───────┘
      │              not in any result → "write SQL for it" (max 3 nudges)
      ▼
 final call: JSON {answer, claims:[{value, query_id, column}]}
      │
      ▼
 verify() ── fresh DuckDB connection, re-run every cited query
      │
      ▼
 PASS / FAIL / UNVERIFIABLE  +  reasons  +  JSONL log
```

### 1. Data layer (`agent/tools.py`)

- **DuckDB, in memory.** The file is read by suffix: `.csv/.tsv/.txt` (`read_csv`, full-file type
  sniffing), `.parquet`, or `.json/.jsonl/.ndjson`. Other types raise an error.
- The data is materialized as a table named **`data`**. After loading, the connection is locked with
  `SET enable_external_access=false` and `SET lock_configuration=true`, so a query cannot read
  other files or change settings.
- **`run_query`** is the only tool the LLM can call:
  - only a single `SELECT` statement is accepted (checked with DuckDB's own parser);
  - at most `MAX_ROWS = 100` rows are returned, and `truncated: true` is set if there were more;
  - errors come back as data (`{"error": ...}`) so the model can fix its query and try again.
- `describe_table` gives the model the schema, the row count and 5 sample rows.

### 2. Agent loop (`agent/loop.py`)

- The system prompt makes the model **compute everything in SQL**: counts, ratios, percentages,
  rounding. It must never do arithmetic itself. It must also use `ORDER BY` with every `GROUP BY` or
  `LIMIT` (so results reproduce), alias every computed column, and write ratios as a single number.
- Up to `MAX_TURNS = 8` model turns. Each tool call gets a `query_id`, which is its position in the
  list of queries that were run.
- **Number gate:** if the model replies in plain text with numbers that appear in no query result
  (and not in the question), the reply is rejected and the model is told to compute them in SQL.
  This happens at most `MAX_NUDGES = 3` times.
- **Structured final answer:** one last call with no tools and a JSON schema gives:
  ```json
  {"answer": "168 passengers embarked from Cherbourg.",
   "claims": [{"value": 168, "query_id": 0, "column": "passenger_count"}]}
  ```

### 3. Verifier (`agent/verifier.py`)

Runs independently of the agent, on a **new connection** built from the file alone. See
[Verification rules](#verification-rules).

### 4. LLM backends (`agent/llm*.py`)

One interface, three interchangeable backends, selected with `LLM_PROVIDER`:

| Provider | File | Notes |
|---|---|---|
| `ollama` | `llm_ollama.py` | Local model via `/api/chat`. Starts `ollama serve` automatically if it is local and not running. Fully offline. |
| `gemini` | `llm_gemini.py` | Google Gemini via its OpenAI-compatible endpoint. Free tier. |
| `groq` | `llm_groq.py` | Groq via its OpenAI-compatible endpoint. Free tier, very fast. |

Every backend exposes `ensure_ready()` and `chat(messages, tools, response_format)`, so the loop
doesn't depend on which one is running. `llm.chat()` retries HTTP 429, HTTP 503 and timeouts with
exponential backoff: 5 attempts in total, with waits of 2, 4, 8 and 16 s. Each retry is logged.

---

## Setup

Requirements: **Python 3.10+** (developed on 3.13) and, for the local backend,
[Ollama](https://ollama.com).

```powershell
git clone <repo-url> data-agent
cd data-agent
python -m venv .venv
.venv\Scripts\activate            # macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
```

The only third-party dependency is **`duckdb`**. Everything else uses the standard library: HTTP
via `urllib`, plus a minimal `.env` loader.

Then pick a backend:

**Local (Ollama)**
```powershell
ollama pull qwen3.5:4b
```

**Gemini.** Get a free key from Google AI Studio. **Groq.** Get a free key from the Groq console.

Copy `.env.example` to `.env` and fill it in (see below). `.env` is git-ignored.

---

## Configuration

All settings are environment variables, read from `.env` in the project root. Real environment
variables take precedence over `.env`.

| Variable | Default | Used by | Meaning |
|---|---|---|---|
| `LLM_PROVIDER` | `gemini` | all | `ollama`, `gemini` or `groq` |
| `OLLAMA_HOST` | `http://localhost:11434` | ollama | Server URL |
| `OLLAMA_MODEL` | `qwen3.5:4b` | ollama | Exact tag from `ollama list` |
| `OLLAMA_THINK` | `false` | ollama | `true` turns on the model's thinking mode (more accurate, much slower) |
| `GEMINI_API_KEY` | – | gemini | API key |
| `GEMINI_MODEL` | `gemini-3.5-flash-lite` | gemini | Model id |
| `GROQ_API_KEY` | – | groq | API key |
| `GROQ_MODEL` | `openai/gpt-oss-120b` | groq | Model id. JSON-schema output is enforced only on `openai/gpt-oss-*` models. |

Example `.env`:

```ini
LLM_PROVIDER=ollama
OLLAMA_MODEL=qwen3.5:4b
OLLAMA_THINK=false
```

> **Privacy:** with `gemini` or `groq`, the table schema, the 5 sample rows and query results are
> sent to that provider. Use `ollama` for private data. `data/private/` is git-ignored for that
> reason.

---

## Running

### One question

```powershell
python run.py <file> "<question>"
python run.py data\Titanic-Dataset.csv "How many passengers survived?"
```

This prints the answer, the verdict with its reasons, every query that was run, and the log path.
The exit code is `0` only for `PASS`.

### A batch of questions

```powershell
python batch.py
```

This reads `questions.txt`, one `file | question` per line. Lines starting with `#` and blank
lines are skipped:

```text
# file | question
data/Titanic-Dataset.csv | How many passengers survived?
data/Titanic-Dataset.csv | Rank the embarkation ports by average fare, from highest to lowest.
```

Each question gets its own log. If one question errors (for example after the provider's retries
run out), it is marked `ERROR` and the batch carries on. At the end, a summary table shows the
verdict, duration and **run id** of each question, plus the reason for anything that didn't pass,
followed by the totals. The exit code is `0` only if every question passed.

`questions.txt` holds 20 questions about the Titanic dataset. They run from simple lookups to
multi-step ratios, and Q17–Q20 are deliberately vague or unanswerable ("best chances",
"wealthiest", "pet or dog", "nationality").

---

## Verification rules

`verify(answer, file_path)` returns `(verdict, reasons)`.

### Checks, in order

1. **Format.** The final answer must be valid JSON. If not, the verdict is `FAIL`.
2. **Finished.** If the agent hit `MAX_TURNS` without concluding on its own, the verdict is `FAIL`.
3. **Reproduction.** Every cited `query_id` must exist and must not have errored. Re-running it on
   a fresh connection must give **identical columns, rows (in the same order) and truncated flag**.
   Anything else is `FAIL`, even if the claimed value happens to appear somewhere.
4. **Claim check.** Each claim's `value` must appear in **some row** of the cited `column` of the
   reproduced result.
5. **Unclaimed numbers.** Every number in the answer sentence must be backed by one of:
   - a claim;
   - a cell of a reproduced query;
   - the question itself (so "under 18" in the question doesn't count against the answer).

   An unbacked number means `FAIL`.

### Matching (claim value vs. cell)

| Case | Rule | Example |
|---|---|---|
| Number formats | `150`, `150.0`, `"150"`, `"1,500"` and `Decimal` are compared as numbers | `"150"` = `150.0` |
| Whole numbers | Must match **exactly** | `537` ≠ `538`, `1` ≠ `0.92` |
| Decimals | Equal if `|written − cell| ≤ 10^−d`, where *d* is the number of decimal places written (allows rounding and truncation) | `1.84` = `1.8376`, `1.82` ≠ `1.8376` |
| Percent | Only for a number **followed by `%`** in the answer text, which is compared to cell × 100. Never applied to claims. | `74.2%` = `0.742` |
| Empty values | `None`, `"null"` and `"none"` are the same | `"null"` = `None` |
| Label with one number | The number is extracted when the cell is numeric | `"size 1"` = `1` |
| Text | Case-insensitive, trimmed, one trailing `s` ignored | `"Females"` = `"female"` |

### Verdicts

| Verdict | Meaning |
|---|---|
| `PASS` | All claims reproduced and were found, and no number in the answer is unbacked. |
| `FAIL` | One or more problems; every problem is listed in the reasons. |
| `UNVERIFIABLE` | Nothing to check: either no numbers and no claims, or the only numbers come from the question. |

> **`PASS` means the numbers are grounded, not that the answer is sensible.** A vague question can
> get a reproducible but debatable answer and still pass.

---

## Logs

Every run writes **one JSONL file**, `logs/<run_id>.jsonl`. The run id is a timestamp plus 4 hex
characters, for example `20261203-000903-6a4f`. The file is flushed after every event, so a crash
keeps everything logged up to that point.

Each line looks like `{"t": <seconds since start>, "event": ..., "payload": {...}}`.

| Event | Payload |
|---|---|
| `start` | file path and question |
| `llm_call` | number of messages, last message sent, the model's reply, duration |
| `tool_call` | tool name, arguments (the SQL), full result with `query_id` |
| `retry` | provider, attempt, error, wait seconds |
| `answer` | final answer, claims, every query that was run, `finished`, `format_ok` |
| `verdict` | verdict and reasons |
| `error` | exception type and message |
| `finish` | end of run |

`logs/` is git-ignored.

---

## Tests

```powershell
python -m pytest tests          # or run each file directly:
python tests\test_verifier.py
python tests\test_llm_retry.py
```

- **`tests/test_verifier.py`.** Four real answers that **failed before the matching fixes**
  (`null` port, `"size 1"` label, `"females"` plural, a truncated long float). They are stored in
  `tests/fixtures/before_fix_answers.json` and re-verified against `data/Titanic-Dataset.csv`.
  Guard tests check that the fixes don't let wrong values through: whole numbers stay exact,
  `male` ≠ `female`, `53.96` ≠ `53.98`.
- **`tests/test_llm_retry.py`.** A fake backend returns a 429, then a timeout, then a success. The
  test checks for 3 calls, backoff waits of 2 s and 4 s, and 2 `retry` events. It needs no network.

These tests don't call an LLM.

---

## Results

20-question batch on `data/Titanic-Dataset.csv`, local `qwen3.5:4b` on CPU, thinking off:

| Run | PASS | FAIL | UNVERIFIABLE |
|---|---|---|---|
| Before the matching fixes | 13 | 6 | 1 |
| Same saved answers, re-verified with the current verifier | 17 | 2 | 1 |
| Fresh batch after the fixes | 17 | 2 | 1 |

The two remaining failures in the fresh batch are correct verdicts:

- **"Which group had the best chances of surviving?"** The model wrote `74` and `63` where the
  query returned `74.2` and `62.96`. It rounded the numbers itself, and whole numbers must match
  exactly.
- **"How many passengers were traveling with a pet or dog?"** The data has no such information.
  The model kept querying until it hit `MAX_TURNS` instead of saying so.

"Average survival rate by passenger nationality" is `UNVERIFIABLE`, as expected, because the
dataset has no nationality column.

---

## Known limitations

- **Small local models are the weak link.** A 4B model sometimes rounds numbers or copies them
  inexactly into claims. The verifier catches this; it doesn't hide it. A larger model, or turning
  on `OLLAMA_THINK=true`, helps at the cost of speed.
- **CPU-only Ollama is slow:** roughly 1–6 minutes per question.
- **Free API tiers rate-limit.** After 5 attempts the run is marked `ERROR`.
- **Number words** ("three") in the answer are not detected as numbers.
- **The number gate runs only on plain-text replies.** It doesn't run on the final JSON call, so
  the model can still introduce a new number at that step. The verifier then fails it.
- **Groq** occasionally returns `400 "Tool choice is none, but model called a tool"` on the final
  call. This isn't retried.
- **Reproduction is strict.** Any non-deterministic query (for example `LIMIT` without a full
  `ORDER BY`) fails, by design.
- **Sample rows go to the model.** `describe_table` sends 5 sample rows, and long text values are
  not truncated.

---

## Project structure

```text
data-agent/
├── agent/
│   ├── tools.py          # DuckDB: load_data, describe_table, run_query, tool schema
│   ├── loop.py           # agent loop, system prompt, number gate, final JSON answer
│   ├── verifier.py       # re-runs cited queries, matches claims, PASS/FAIL/UNVERIFIABLE
│   ├── logger.py         # RunLogger: one JSONL file per run
│   ├── llm.py            # picks the backend (LLM_PROVIDER), retry + backoff
│   ├── llm_common.py     # .env loading, HTTP, OpenAI-style message conversion
│   ├── llm_ollama.py     # local Ollama backend
│   ├── llm_gemini.py     # Gemini backend
│   └── llm_groq.py       # Groq backend
├── tests/
│   ├── test_verifier.py
│   ├── test_llm_retry.py
│   └── fixtures/before_fix_answers.json
├── data/
│   └── Titanic-Dataset.csv
├── logs/                 # one JSONL per run (git-ignored)
├── run.py                # one question
├── batch.py              # all questions in questions.txt, with summary
├── questions.txt         # 20 evaluation questions
├── constraints.txt       # design decisions log
├── requirements.txt
├── .env.example
└── README.md
```
