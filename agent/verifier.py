from agent.tools import load_data, run_query
import math
from decimal import Decimal
import re
_NUM_RE = re.compile(r"(?<![\w.\-])-?\d+(?:,\d{3})*(?:\.\d+)?")

def verify(answer: dict, file_path: str) -> tuple[str, list[str]]:
    """Check that an answer's numbers are backed by reproducible queries.

    Should re-run the queries cited in `answer` against the data at
    `file_path` and confirm each reported number is reproduced. Returns a
    (verdict, reasons) tuple: the verdict string and a list of reasons
    explaining it.
    """
    if not answer.get("format_ok", False):
        return "FAIL", ["final answer was not valid JSON"]

    if not answer.get("finished", False):
        return "FAIL", ["agent hit MAX_TURNS without finishing on its own"]

    claims = answer["claims"]
    text = answer["answer"] or ""

    if not claims and not _NUM_RE.findall(text):
        return "UNVERIFIABLE", ["answer has no numbers and no claims, nothing to check"]

    problems = []
    con = load_data(file_path)                       # fresh connection, not the agent's

    cited_ids = sorted({c["query_id"] for c in answer["claims"]})
    reproduced = set()
    for qid in cited_ids:
        if not (0 <= qid < len(answer["queries"])):
            problems.append(f"claim cites query_id {qid}, which does not exist")
            continue

        stored = answer["queries"][qid]
        if "error" in stored:
            problems.append(f"query {qid} errored when the agent ran it")
            continue

        fresh = run_query(con, stored["query"])
        if "error" in fresh:
            problems.append(f"query {qid} errored on re-run: {fresh['error']}")
            continue
        mismatch = False
        for key in ("columns", "rows", "truncated"):
            if fresh[key] != stored[key]:
                problems.append(f"query {qid} did not reproduce: '{key}' differs")
                mismatch=True
        if not mismatch:
            reproduced.add(qid)

    for c in answer["claims"]:
        if c["query_id"] not in reproduced:
            continue                          # already reported above
        rows = answer["queries"][c["query_id"]]["rows"]
        if not _claim_in_rows(c["value"], c["column"], rows):
            problems.append(
                f"claim {c['value']!r} not found in column '{c['column']}' of query {c['query_id']}"
            )

    cells = [x for qid in reproduced for row in answer["queries"][qid]["rows"]
             for v in row.values() for x in _flatten(v)]
    cells += _NUM_RE.findall(answer.get("question") or "")     # numbers the user wrote are not computed
    for n in dict.fromkeys(_unclaimed_numbers(answer["answer"], answer["claims"], cells)):
        problems.append(f"number {n} in the answer is not backed by any claim")

    if problems:
        return "FAIL", problems
    if not claims:
        return "UNVERIFIABLE", ["answer has no claims; its only numbers come from the question"]
    return "PASS", [f"all {len(answer["claims"])} claim(s) reproduced and found in the query results"]

_NULL = "<null>"                     # rule 1: None, "null" and "none" all mean an empty value
_NULL_WORDS = {"null", "none"}


def _normalize(v):
    """Make numbers comparable: 150, 150.0, Decimal('150') and '150' all become 150.0."""
    if v is None:
        return _NULL
    if isinstance(v, bool):
        return str(v)
    if isinstance(v, (int, float, Decimal)):
        return float(v)
    if isinstance(v, str):
        s = v.strip()
        if s.lower() in _NULL_WORDS:
            return _NULL
        try:
            f = float(s.replace(",", ""))
            if math.isfinite(f):
                return f
        except ValueError:
            pass
        return s
    return str(v)


def _text_key(s: str) -> str:
    """Rule 3: ignore case and surrounding spaces, and drop one trailing 's' (females == female)."""
    s = s.strip().casefold()
    return s[:-1] if len(s) > 1 and s.endswith("s") else s     # len > 1 so 's' (port S) never becomes ''


def _close(written, reference: float, d: int) -> bool:
    """Rule 4: |written - reference| <= 10^-d, compared in Decimal to avoid float noise at the edge."""
    if not math.isfinite(reference):
        return False
    w = Decimal(str(written).replace(",", "").strip())
    return abs(w - Decimal(repr(reference))) <= Decimal(1).scaleb(-d)


def _flatten(v):
    """Yield scalar values, expanding lists and dicts (DuckDB arrays and structs)."""
    if isinstance(v, (list, tuple, set)):
        for x in v:
            yield from _flatten(x)
    elif isinstance(v, dict):
        for x in v.values():
            yield from _flatten(x)
    else:
        yield v


def _decimals(x) -> int:
    """How many decimal places the number was written with."""
    s = str(x).replace(",", "").strip()
    return len(s.split(".")[1]) if "." in s else 0


def _matches(written, reference, percent: bool = False) -> bool:
    a, b = _normalize(written), _normalize(reference)
    if isinstance(a, str) and a != _NULL and isinstance(b, float):
        nums = _NUM_RE.findall(a)                  # rule 2: "size 1" -> 1 (only if exactly one number)
        if len(nums) == 1:
            written = nums[0]
            a = _normalize(written)
    if isinstance(a, float) and isinstance(b, float):
        d = _decimals(written)
        if a == b or (d > 0 and _close(written, b, d)):     # whole numbers must match exactly
            return True
        if not percent:
            return False
        return _close(written, b * 100, d) if d > 0 else round(b * 100) == a
    if isinstance(a, str) and isinstance(b, str):
        return a == b or _text_key(a) == _text_key(b)
    return a == b


def _claim_in_rows(value, column: str, rows: list[dict]) -> bool:
    return any(_matches(value, r[column]) for r in rows if column in r)    # no percent here


def _unclaimed_numbers(answer_text: str, claims: list[dict], cells: list) -> list[str]:
    """Numbers in the answer sentence backed by neither a claim nor a cell of a reproduced query."""
    text = answer_text or ""
    refs = [c["value"] for c in claims] + cells
    unclaimed = []
    for m in _NUM_RE.finditer(text):
        is_percent = text[m.end():m.end() + 1] == "%"
        if not any(_matches(m.group(), r, percent=is_percent) for r in refs):
            unclaimed.append(m.group())
    return unclaimed

def ungrounded_numbers(text: str, queries: list[dict], question: str = "") -> list[str]:
    """Numbers in `text` that appear in no cell of any successful query result.

    Numbers written in the question itself (e.g. "under 18") are not computed, so they are allowed.
    """
    cells = [x for q in queries if "error" not in q for row in q["rows"]
             for v in row.values() for x in _flatten(v)]
    cells += _NUM_RE.findall(question or "")
    bad = []
    for m in _NUM_RE.finditer(text or ""):
        pct = text[m.end():m.end() + 1] == "%"
        if not any(_matches(m.group(), cell, percent=pct) for cell in cells):
            bad.append(m.group())
    return bad