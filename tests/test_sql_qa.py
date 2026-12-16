import pytest
from sqlalchemy import text

from rag_projects.sample_data import build_sample_db
from rag_projects.sql_qa import (
    SQLQuery,
    UnsafeSQLError,
    ask_database,
    describe_schema,
    get_engine,
    validate_sql,
)


@pytest.mark.parametrize(
    "bad",
    [
        "DROP TABLE customers",
        "DELETE FROM customers",
        "UPDATE customers SET balance = 0",
        "SELECT 1; DROP TABLE customers",
        "INSERT INTO customers VALUES (1)",
        "PRAGMA table_info(customers)",
        "SELECT * FROM customers; SELECT 2",
        "",
        "   ;  ",
        "EXPLAIN SELECT 1",
    ],
)
def test_validate_rejects_unsafe(bad):
    with pytest.raises(UnsafeSQLError):
        validate_sql(bad)


def test_validate_adds_limit():
    sql = validate_sql("SELECT * FROM customers;")
    assert sql.startswith("SELECT * FROM (SELECT * FROM customers) AS _limited LIMIT 100")


def test_validate_keeps_existing_limit():
    assert validate_sql("SELECT * FROM customers LIMIT 5") == "SELECT * FROM customers LIMIT 5"


def test_validate_allows_cte_and_keyword_inside_string():
    sql = validate_sql("WITH x AS (SELECT 1 AS a) SELECT a FROM x WHERE 'update' = 'update'")
    assert "LIMIT" in sql


def test_validate_strips_comments_that_hide_statements():
    with pytest.raises(UnsafeSQLError):
        validate_sql("SELECT 1 /* harmless */; DROP TABLE customers")


@pytest.fixture
def db(tmp_path):
    return build_sample_db(tmp_path / "bank.db", customers=50)


def test_engine_is_read_only(db):
    engine = get_engine(f"sqlite:///{db}")
    with engine.connect() as conn:
        assert conn.execute(text("SELECT COUNT(*) FROM customers")).scalar() == 50
        with pytest.raises(Exception, match="readonly"):
            conn.execute(text("DELETE FROM customers"))


def test_missing_database_has_helpful_error(tmp_path):
    with pytest.raises(FileNotFoundError, match="init-db"):
        get_engine(f"sqlite:///{tmp_path / 'nope.db'}")


def test_describe_schema_lists_tables_and_samples(db):
    schema = describe_schema(get_engine(f"sqlite:///{db}"))
    assert "TABLE customers" in schema and "TABLE loan_applicants" in schema
    assert "sample:" in schema


def test_ask_database_end_to_end(db, fake_llm):
    llm = fake_llm(
        text="England has the highest average balance.",
        structured={
            SQLQuery: SQLQuery(
                sql="SELECT region, AVG(balance) AS avg_balance FROM customers GROUP BY region",
                explanation="Average balance per region.",
            )
        },
    )
    result = ask_database("Which region has the highest balance?", get_engine(f"sqlite:///{db}"), llm)
    assert result.columns == ["region", "avg_balance"]
    assert len(result.rows) == 4
    assert "LIMIT" in result.sql
    assert result.answer.startswith("England")


def test_ask_database_refuses_unsafe_generated_sql(db, fake_llm):
    llm = fake_llm(structured={SQLQuery: SQLQuery(sql="DROP TABLE customers", explanation="x")})
    with pytest.raises(UnsafeSQLError):
        ask_database("delete everything", get_engine(f"sqlite:///{db}"), llm)
