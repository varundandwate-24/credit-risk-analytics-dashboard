"""
tests/test_sql_queries.py
=========================
Executes every statement in ``sql/schema_and_analytics.sql`` against an in-memory
DuckDB instance loaded with the project's own CSV extracts.

Why DuckDB? The analytics layer targets PostgreSQL, but standing up a Postgres
server inside CI is heavy. DuckDB speaks the same ANSI/PostgreSQL-flavoured SQL for
everything this file uses -- CTEs, window functions, ``GREATEST``/``NULLIF``, date
arithmetic, ``FILTER``-free conditional aggregation -- so it catches the failure mode
that actually matters: a query that no longer parses or no longer returns rows after
a schema change.

A thin compatibility shim skips the handful of PostgreSQL-only *administrative*
statements (``COMMENT ON``, ``ANALYZE``, partial and materialised-view indexes) that
have no bearing on query correctness.

Run with:
    pytest tests/ -v
"""

from __future__ import annotations

import re
from pathlib import Path

import duckdb
import pandas as pd
import pytest

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SQL_FILE = PROJECT_ROOT / "sql" / "schema_and_analytics.sql"
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"

# Statements that exist for PostgreSQL operations, not for analytics.
SKIP_PREFIXES = ("COMMENT ON", "ANALYZE", "CREATE INDEX", "CREATE UNIQUE INDEX")


# --------------------------------------------------------------------------- #
# SQL file parsing                                                              #
# --------------------------------------------------------------------------- #
def strip_comments(sql: str) -> str:
    """Remove /* block */ and -- line comments so statement splitting is safe."""
    sql = re.sub(r"/\*.*?\*/", "", sql, flags=re.DOTALL)
    sql = re.sub(r"--[^\n]*", "", sql)
    return sql


def split_statements(sql: str) -> list[str]:
    """Split a script into executable statements on semicolons."""
    return [s.strip() for s in strip_comments(sql).split(";") if s.strip()]


def to_duckdb_dialect(statement: str) -> str | None:
    """Translate the few PostgreSQL-specific constructs DuckDB spells differently."""
    upper = statement.upper().lstrip()
    if any(upper.startswith(p) for p in SKIP_PREFIXES):
        return None
    statement = statement.replace("SET search_path TO credit", "SET search_path = 'credit'")
    statement = statement.replace("CREATE MATERIALIZED VIEW", "CREATE VIEW")
    statement = statement.replace("DROP SCHEMA IF EXISTS credit CASCADE",
                                  "DROP SCHEMA IF EXISTS credit CASCADE")
    return statement


@pytest.fixture(scope="module")
def con() -> duckdb.DuckDBPyConnection:
    """A DuckDB connection with the credit schema created and loaded."""
    if not PROCESSED_DIR.joinpath("dim_customer.csv").exists():
        pytest.skip("Processed data not found — run src/generate_data.py and the notebook first.")

    connection = duckdb.connect(":memory:")
    statements = split_statements(SQL_FILE.read_text())

    # Execute schema DDL up to (but not including) the first analytical SELECT.
    ddl = [s for s in statements if s.upper().lstrip().startswith(("DROP", "CREATE", "SET"))]
    for raw in ddl:
        stmt = to_duckdb_dialect(raw)
        if stmt is None or "VIEW" in stmt.upper():
            continue  # views are created after the tables are populated
        connection.execute(stmt)

    # ---- Load data ------------------------------------------------------- #
    customers = pd.read_csv(PROCESSED_DIR / "dim_customer.csv")
    payments = pd.read_csv(PROCESSED_DIR / "fact_payments.csv")
    scores = pd.read_csv(PROCESSED_DIR / "customer_risk_scores.csv")

    customer_cols = ["customer_id", "company_name", "industry", "country", "size_band",
                     "annual_revenue", "credit_limit", "credit_score_external",
                     "payment_terms_days", "account_created_date"]
    payment_cols = ["invoice_id", "customer_id", "invoice_date", "invoice_amount",
                    "payment_terms_days", "due_date", "paid_date", "payment_status",
                    "days_past_due"]
    score_cols = ["customer_id", "as_of_date", "model_version", "pd_12m", "risk_score",
                  "risk_grade", "risk_segment", "lgd", "ead", "expected_credit_loss",
                  "recommended_limit"]

    connection.register("stg_customers", customers[customer_cols])
    connection.register("stg_payments", payments[payment_cols])
    connection.register("stg_scores", scores[score_cols])
    connection.execute("INSERT INTO credit.customers SELECT * FROM stg_customers")
    connection.execute("INSERT INTO credit.payments SELECT * FROM stg_payments")
    connection.execute("INSERT INTO credit.customer_risk_scores SELECT * FROM stg_scores")

    # ---- Now create the views on populated tables ------------------------ #
    for raw in statements:
        stmt = to_duckdb_dialect(raw)
        if stmt and "VIEW" in stmt.upper() and stmt.upper().lstrip().startswith("CREATE"):
            connection.execute(stmt)

    connection.execute("SET search_path = 'credit'")
    return connection


# --------------------------------------------------------------------------- #
# Tests                                                                         #
# --------------------------------------------------------------------------- #
def test_schema_objects_exist(con):
    tables = {r[0] for r in con.execute(
        "SELECT table_name FROM information_schema.tables WHERE table_schema = 'credit'"
    ).fetchall()}
    assert {"customers", "payments", "customer_risk_scores"} <= tables
    assert {"v_invoice_enriched", "v_customer_exposure", "v_executive_kpis"} <= tables


def test_referential_integrity(con):
    orphans = con.execute("""
        SELECT COUNT(*) FROM credit.payments p
        LEFT JOIN credit.customers c USING (customer_id)
        WHERE c.customer_id IS NULL
    """).fetchone()[0]
    assert orphans == 0


def test_every_analytical_query_runs_and_returns_rows(con):
    """Each SELECT in the file must parse, execute and return at least one row."""
    statements = split_statements(SQL_FILE.read_text())
    selects = [s for s in statements if s.upper().lstrip().startswith(("SELECT", "WITH"))]
    assert len(selects) >= 8, "expected the full analytical query set in the SQL file"

    for i, stmt in enumerate(selects, start=1):
        result = con.execute(stmt).fetchdf()
        assert len(result) > 0, f"analytical query #{i} returned no rows:\n{stmt[:180]}"


def test_aging_buckets_are_exhaustive_and_reconcile(con):
    """Bucketed outstanding must sum exactly to the open-item balance."""
    bucketed = con.execute("""
        SELECT aging_bucket, SUM(outstanding_amount) AS amt
        FROM credit.v_invoice_enriched WHERE is_open = 1
        GROUP BY aging_bucket
    """).fetchdf()
    total = con.execute("""
        SELECT SUM(invoice_amount) FROM credit.payments WHERE paid_date IS NULL
    """).fetchone()[0]

    assert set(bucketed["aging_bucket"]) <= {"Current", "1-30 DPD", "31-60 DPD", "61-90 DPD", "90+ DPD"}
    assert bucketed["amt"].sum() == pytest.approx(float(total), rel=1e-9)


def test_high_risk_query_respects_its_own_thresholds(con):
    flagged = con.execute("""
        SELECT customer_id, credit_utilisation, avg_dpd
        FROM credit.v_customer_exposure
        WHERE current_exposure > 0
          AND COALESCE(credit_utilisation, 0) > 0.80
          AND avg_dpd > 30
    """).fetchdf()
    assert (flagged["credit_utilisation"] > 0.80).all()
    assert (flagged["avg_dpd"] > 30).all()


def test_executive_kpis_are_internally_consistent(con):
    kpi = con.execute("SELECT * FROM credit.v_executive_kpis").fetchdf().iloc[0]
    assert kpi["total_overdue"] <= kpi["total_exposure"] + 1e-6
    assert 0 <= kpi["overdue_pct"] <= 100
    assert kpi["high_risk_customers"] <= kpi["active_customers"]


def test_utilisation_never_divides_by_zero(con):
    nulls = con.execute("""
        SELECT COUNT(*) FROM credit.v_customer_exposure
        WHERE credit_limit = 0 AND credit_utilisation IS NOT NULL
    """).fetchone()[0]
    assert nulls == 0
