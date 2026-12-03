import duckdb
MAX_ROWS = 100

def load_data(file_path) -> duckdb.DuckDBPyConnection:
    """Load the data table into memory.

    Should load the data table into memory so that it can be queried by
    `run_query`. This function is called once at the start of the run.
    """

    con = duckdb.connect()                     # in-memory database

    from pathlib import Path

    suffix = Path(file_path).suffix.lower()

    if suffix in (".csv", ".tsv", ".txt"):
        rel = con.read_csv(file_path, sample_size=-1)
    elif suffix == ".parquet":
        rel = con.read_parquet(file_path)
    elif suffix in (".json", ".jsonl", ".ndjson"):
        rel = con.read_json(file_path)
    else:
        raise ValueError(f"Unsupported file type: {suffix}")

    rel.create("data")   
    con.execute("SET enable_external_access = false")   # block file and URL access from SQL
    con.execute("SET lock_configuration = true")        # settings can't be changed afterwards

    return con



def describe_table(con: duckdb.DuckDBPyConnection) -> dict:
    """Describe the loaded data table.

    Should return schema information (e.g. column names, types, row count,
    sample values) so the LLM knows what it can query.
    """
    
    columns = con.execute("DESCRIBE data").fetchall()
    row_count = con.execute("SELECT count(*) FROM data").fetchone()[0]

    sample_cur = con.execute("SELECT * FROM data LIMIT 5")
    sample_cols = [d[0] for d in sample_cur.description]
    sample_rows = sample_cur.fetchall()

    return {
        "table": "data",
        "row_count": row_count,
        "columns": [{"name": c[0], "type": c[1]} for c in columns],
        "sample_rows": [dict(zip(sample_cols, r)) for r in sample_rows],
    }


def run_query(con: duckdb.DuckDBPyConnection,query: str) -> dict:
    """Execute a query against the data and return its result.

    Should run the given query, and return the result along with enough
    information (the exact query text, etc.) that the run can be reproduced
    and verified later. Should report errors in a form the LLM can act on.
    """
    try:
        stmts = con.extract_statements(query)
        if len(stmts) != 1 or stmts[0].type != duckdb.StatementType.SELECT:
            return {"query": query, "error": "Only a single SELECT statement is allowed."}

        cur = con.execute(query)
        columns = [d[0] for d in cur.description]
        rows = cur.fetchmany(MAX_ROWS + 1)       # one extra row, only to detect truncation
    except duckdb.Error as e:
        return {"query": query, "error": str(e)}

    truncated = len(rows) > MAX_ROWS
    rows = rows[:MAX_ROWS]

    return {
        "query": query,
        "columns": columns,
        "rows": [dict(zip(columns, r)) for r in rows],
        "row_count": len(rows),
        "truncated": truncated,
    }

TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "run_query",
            "description": (
                "Run one SQL SELECT query (DuckDB dialect) against the table named `data`. "
                "Only a single SELECT is allowed; anything else is rejected. "
                f"At most {MAX_ROWS} rows are returned; if the result has `truncated: true`, "
                "refine the query (filter, aggregate, or ORDER BY ... LIMIT) instead of "
                "using the partial rows. If the query fails, the error message is returned "
                "so you can fix the query and try again."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {
                        "type": "string",
                        "description": "The SQL SELECT statement to run.",
                    }
                },
                "required": ["query"],
            },
        },
    },
]
