"""Natural-language -> SQL question answering with safety guardrails.

Replaces the original `03_rag_sql` notebooks, which used `SQLDatabaseChain` against a MySQL
`root` account with no restrictions. This version:

1. Gives the LLM the schema + a few sample rows (no data is sent beyond those samples/results).
2. Asks for a structured `SQLQuery` (Pydantic) instead of parsing free text.
3. Validates the SQL: a single read-only SELECT/WITH statement, no write/DDL keywords,
   and an enforced row limit.
4. Executes on a read-only connection (SQLite opened with ``mode=ro``).
5. Retries once if the database rejects the query, then summarises the rows in plain English.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path

from langchain_core.prompts import ChatPromptTemplate
from pydantic import BaseModel, Field
from sqlalchemy import create_engine, inspect, text
from sqlalchemy.engine import Engine

from .config import Settings, get_llm

MAX_ROWS = 100

_FORBIDDEN = re.compile(
    r"\b(insert|update|delete|drop|alter|create|replace|truncate|attach|detach|pragma|"
    r"grant|revoke|merge|call|exec|execute|vacuum|reindex)\b",
    re.IGNORECASE,
)
_LIMIT_AT_END = re.compile(r"\blimit\s+\d+(\s+offset\s+\d+)?\s*$", re.IGNORECASE)


class UnsafeSQLError(ValueError):
    """Raised when generated SQL is not a safe, read-only query."""


class SQLQuery(BaseModel):
    """A single read-only SQL query that answers the user's question."""

    sql: str = Field(description="One SELECT statement. No comments, no semicolons.")
    explanation: str = Field(description="One sentence on how the query answers the question.")


@dataclass
class SQLAnswer:
    question: str
    sql: str
    columns: list[str] = field(default_factory=list)
    rows: list[tuple] = field(default_factory=list)
    answer: str = ""


# --------------------------------------------------------------------------- safety
def _strip_comments_and_strings(sql: str) -> str:
    sql = re.sub(r"/\*.*?\*/", " ", sql, flags=re.DOTALL)
    sql = re.sub(r"--[^\n]*", " ", sql)
    return re.sub(r"'(?:[^']|'')*'", "''", sql)  # blank string literals before keyword checks


def validate_sql(sql: str, max_rows: int = MAX_ROWS) -> str:
    """Return a safe version of ``sql`` or raise ``UnsafeSQLError``."""
    cleaned = _strip_comments_and_strings(sql).strip().rstrip(";").strip()
    if not cleaned:
        raise UnsafeSQLError("Empty query.")
    if ";" in cleaned:
        raise UnsafeSQLError("Multiple statements are not allowed.")
    if not re.match(r"^(select|with)\b", cleaned, re.IGNORECASE):
        raise UnsafeSQLError("Only SELECT queries are allowed.")
    match = _FORBIDDEN.search(cleaned)
    if match:
        raise UnsafeSQLError(f"Forbidden keyword in query: {match.group(0).upper()}")

    # Re-use the original text (comments removed) so string literals keep their values.
    original = re.sub(r"/\*.*?\*/", " ", sql, flags=re.DOTALL)
    original = re.sub(r"--[^\n]*", " ", original).strip().rstrip(";").strip()
    if _LIMIT_AT_END.search(cleaned):
        return original
    return f"SELECT * FROM ({original}) AS _limited LIMIT {int(max_rows)}"


# --------------------------------------------------------------------------- database
def get_engine(url: str | None = None) -> Engine:
    """Create an engine. SQLite files are opened read-only."""
    url = url or Settings().database_url
    if url.startswith("sqlite:///") and ":memory:" not in url:
        path = Path(url.removeprefix("sqlite:///")).resolve()
        if not path.exists():
            raise FileNotFoundError(f"Database not found: {path}. Run: rag init-db")
        return create_engine(f"sqlite:///file:{path.as_posix()}?mode=ro&uri=true")
    return create_engine(url)


def describe_schema(engine: Engine, sample_rows: int = 3) -> str:
    inspector = inspect(engine)
    parts: list[str] = []
    with engine.connect() as conn:
        for table in inspector.get_table_names():
            cols = ", ".join(f"{c['name']} {c['type']}" for c in inspector.get_columns(table))
            parts.append(f"TABLE {table} ({cols})")
            rows = conn.execute(text(f'SELECT * FROM "{table}" LIMIT {int(sample_rows)}')).fetchall()
            parts.extend(f"  sample: {tuple(r)}" for r in rows)
    return "\n".join(parts)


def run_query(engine: Engine, sql: str) -> tuple[list[str], list[tuple]]:
    with engine.connect() as conn:
        result = conn.execute(text(sql))
        return list(result.keys()), [tuple(r) for r in result.fetchall()]


# --------------------------------------------------------------------------- LLM steps
_SQL_PROMPT = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            "You translate questions into a single read-only SQL SELECT query.\n"
            "Use only the tables and columns in this schema:\n{schema}\n\n"
            "Dialect: {dialect}. Never modify data. {previous_error}",
        ),
        ("human", "{question}"),
    ]
)

_ANSWER_PROMPT = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            "Answer the user's question using only the SQL result below. Be concise. "
            "If the result is empty, say no matching data was found. Do not invent numbers.",
        ),
        (
            "human",
            "Question: {question}\nSQL: {sql}\nColumns: {columns}\nRows (up to 30): {rows}",
        ),
    ]
)


def ask_database(question: str, engine: Engine | None = None, llm=None) -> SQLAnswer:
    engine = engine or get_engine()
    llm = llm or get_llm()
    schema = describe_schema(engine)
    generator = _SQL_PROMPT | llm.with_structured_output(SQLQuery)

    previous_error = ""
    last_error: Exception | None = None
    for _attempt in range(2):  # one retry, feeding the error back to the model
        query: SQLQuery = generator.invoke(
            {
                "schema": schema,
                "dialect": engine.dialect.name,
                "question": question,
                "previous_error": previous_error,
            }
        )
        try:
            safe_sql = validate_sql(query.sql)
            columns, rows = run_query(engine, safe_sql)
            break
        except UnsafeSQLError:
            raise  # never retry unsafe SQL: surface it
        except Exception as exc:  # noqa: BLE001 - DB errors vary by driver
            last_error = exc
            previous_error = f"Your previous query failed with: {exc}. Fix it."
    else:
        raise RuntimeError(f"Could not produce a working query: {last_error}")

    summary = (_ANSWER_PROMPT | llm).invoke(
        {"question": question, "sql": safe_sql, "columns": columns, "rows": rows[:30]}
    )
    return SQLAnswer(
        question=question,
        sql=safe_sql,
        columns=columns,
        rows=rows,
        answer=str(summary.content).strip(),
    )
