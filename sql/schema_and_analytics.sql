/* ==========================================================================================
   CREDIT RISK ANALYTICS DASHBOARD — SQL ANALYTICS LAYER
   ------------------------------------------------------------------------------------------
   File        : sql/schema_and_analytics.sql
   Author      : Varun Dandwate
   Purpose     : Relational schema + the analytical queries that power the credit reporting
                 pack (aging schedule, risk segmentation, watchlist, DSO, vintage curves).
   Dialect     : PostgreSQL 14+ (primary). Portability notes are inline where a construct
                 differs in T-SQL / Snowflake / BigQuery.
   Grain       : CUSTOMERS   = 1 row per obligor
                 PAYMENTS    = 1 row per invoice (open item)
                 RISK_SCORES = 1 row per obligor per scoring run
   Reporting   : Every query is anchored to a single reporting date so that results are
                 reproducible. Change it in ONE place: the `params` CTE / :as_of_date.
   ==========================================================================================

   TABLE OF CONTENTS
   -----------------
     SECTION 1  Schema, tables, constraints and indexes
     SECTION 2  Data load (CSV ingestion)
     SECTION 3  Reusable views: enriched invoice line and customer exposure
     SECTION 4  Query 1 — Aging schedule buckets (portfolio, industry, pivoted)
     SECTION 5  Query 2 — Customer risk segmentation by industry and risk category
     SECTION 6  Query 3 — High-risk accounts (>80% utilisation AND >30 average DPD)
     SECTION 7  Supporting credit MI: DSO, rolling default rate, vintage curves,
                concentration, limit breaches, collections priority
     SECTION 8  Power BI serving layer (materialised aggregates)
   ========================================================================================== */


/* ==========================================================================================
   SECTION 1 — SCHEMA, TABLES, CONSTRAINTS AND INDEXES
   ========================================================================================== */

DROP SCHEMA IF EXISTS credit CASCADE;
CREATE SCHEMA credit;
SET search_path TO credit;


/* ------------------------------------------------------------------------------------------
   1.1 CUSTOMERS — the obligor master (dimension)
   ------------------------------------------------------------------------------------------ */
CREATE TABLE customers (
    customer_id             VARCHAR(20)     NOT NULL,
    company_name            VARCHAR(200)    NOT NULL,
    industry                VARCHAR(80),
    country                 VARCHAR(80),
    size_band               VARCHAR(20),
    annual_revenue          NUMERIC(18, 2),
    credit_limit            NUMERIC(18, 2)  NOT NULL DEFAULT 0,
    credit_score_external   INTEGER,
    payment_terms_days      INTEGER         NOT NULL DEFAULT 30,
    account_created_date    DATE            NOT NULL,

    CONSTRAINT pk_customers            PRIMARY KEY (customer_id),
    CONSTRAINT ck_customers_limit      CHECK (credit_limit >= 0),
    CONSTRAINT ck_customers_score      CHECK (credit_score_external IS NULL
                                              OR credit_score_external BETWEEN 300 AND 850),
    CONSTRAINT ck_customers_terms      CHECK (payment_terms_days BETWEEN 0 AND 365)
);

COMMENT ON TABLE  customers                       IS 'Obligor master extracted from the AR sub-ledger.';
COMMENT ON COLUMN customers.credit_limit          IS 'Approved credit line in reporting currency. 0 = limit not maintained.';
COMMENT ON COLUMN customers.credit_score_external IS 'Third-party bureau score (300-850). NULL = thin file.';


/* ------------------------------------------------------------------------------------------
   1.2 PAYMENTS — the invoice / open-item ledger (fact)
   ------------------------------------------------------------------------------------------
   payment_status semantics
     'Paid'     settled on or before the due date
     'Late'     settled after the due date, or open and 1-89 days past due
     'Default'  90+ days past due or formally written off
     'Open'     issued and not yet due
   ------------------------------------------------------------------------------------------ */
CREATE TABLE payments (
    invoice_id              VARCHAR(20)     NOT NULL,
    customer_id             VARCHAR(20)     NOT NULL,
    invoice_date            DATE            NOT NULL,
    invoice_amount          NUMERIC(18, 2)  NOT NULL,
    payment_terms_days      INTEGER         NOT NULL DEFAULT 30,
    due_date                DATE            NOT NULL,
    paid_date               DATE,
    payment_status          VARCHAR(20)     NOT NULL,
    days_past_due           INTEGER,

    CONSTRAINT pk_payments             PRIMARY KEY (invoice_id),
    CONSTRAINT fk_payments_customer    FOREIGN KEY (customer_id)
                                       REFERENCES customers (customer_id)
                                       ON DELETE RESTRICT,
    CONSTRAINT ck_payments_status      CHECK (payment_status IN ('Paid', 'Late', 'Default', 'Open')),
    CONSTRAINT ck_payments_dates       CHECK (due_date >= invoice_date),
    CONSTRAINT ck_payments_paid_dates  CHECK (paid_date IS NULL OR paid_date >= invoice_date)
);

COMMENT ON TABLE  payments               IS 'Invoice-level open-item ledger, one row per document.';
COMMENT ON COLUMN payments.days_past_due IS 'Settled: paid_date - due_date. Open: reporting_date - due_date, floored at 0.';


/* ------------------------------------------------------------------------------------------
   1.3 CUSTOMER_RISK_SCORES — the model output published by the Python pipeline
   ------------------------------------------------------------------------------------------ */
CREATE TABLE customer_risk_scores (
    customer_id             VARCHAR(20)     NOT NULL,
    as_of_date              DATE            NOT NULL,
    model_version           VARCHAR(50)     NOT NULL,
    pd_12m                  NUMERIC(9, 6)   NOT NULL,
    risk_score              NUMERIC(5, 1)   NOT NULL,
    risk_grade              VARCHAR(20)     NOT NULL,
    risk_segment            VARCHAR(20)     NOT NULL,
    lgd                     NUMERIC(5, 4)   NOT NULL,
    ead                     NUMERIC(18, 2)  NOT NULL,
    expected_credit_loss    NUMERIC(18, 2)  NOT NULL,
    recommended_limit       NUMERIC(18, 2),

    CONSTRAINT pk_risk_scores      PRIMARY KEY (customer_id, as_of_date),
    CONSTRAINT fk_risk_customer    FOREIGN KEY (customer_id) REFERENCES customers (customer_id),
    CONSTRAINT ck_risk_pd          CHECK (pd_12m BETWEEN 0 AND 1)
);


/* ------------------------------------------------------------------------------------------
   1.4 Indexes — sized for the two access patterns that matter:
       (a) "everything for one obligor"  (b) "everything due in a date range"
   ------------------------------------------------------------------------------------------ */
CREATE INDEX ix_payments_customer        ON payments (customer_id);
CREATE INDEX ix_payments_due_date        ON payments (due_date);
CREATE INDEX ix_payments_status          ON payments (payment_status);
CREATE INDEX ix_payments_open_items      ON payments (customer_id, due_date) WHERE paid_date IS NULL;
CREATE INDEX ix_customers_industry       ON customers (industry);
CREATE INDEX ix_risk_scores_grade        ON customer_risk_scores (risk_grade);
/* Portability: the partial index above is PostgreSQL syntax. T-SQL equivalent:
   CREATE INDEX ix_payments_open_items ON payments (customer_id, due_date) WHERE paid_date IS NULL;
   Snowflake/BigQuery: omit indexes entirely and rely on clustering keys. */


/* ==========================================================================================
   SECTION 2 — DATA LOAD
   ========================================================================================== */

/* PostgreSQL client-side load (run from psql):
       \copy credit.customers FROM 'data/raw/customers.csv'        WITH (FORMAT csv, HEADER true, NULL '');
       \copy credit.payments  FROM 'data/raw/payment_history.csv'  WITH (FORMAT csv, HEADER true, NULL '');
   Prefer the *cleaned* extracts produced by the notebook — the raw files contain the
   deliberate defects (mixed date formats, duplicates, negative amounts) that the
   Python cleaning layer resolves:
       \copy credit.customers            FROM 'data/processed/dim_customer.csv'          WITH (FORMAT csv, HEADER true, NULL '');
       \copy credit.payments             FROM 'data/processed/fact_payments.csv'         WITH (FORMAT csv, HEADER true, NULL '');
       \copy credit.customer_risk_scores FROM 'data/processed/customer_risk_scores.csv'  WITH (FORMAT csv, HEADER true, NULL '');

   T-SQL:      BULK INSERT credit.customers FROM 'customers.csv' WITH (FORMAT='CSV', FIRSTROW=2);
   Snowflake:  COPY INTO credit.customers FROM @my_stage/customers.csv FILE_FORMAT=(TYPE=CSV SKIP_HEADER=1);
   DuckDB:     COPY credit.customers FROM 'data/raw/customers.csv' (HEADER, AUTO_DETECT TRUE); */

ANALYZE customers;
ANALYZE payments;


/* ==========================================================================================
   SECTION 3 — REUSABLE VIEWS
   ------------------------------------------------------------------------------------------
   Every downstream query reads from these two views, so the definition of "overdue",
   "outstanding" and "aging bucket" exists exactly once. This is the single most important
   piece of governance in the whole layer: one definition, one number, no reconciliation
   meetings.
   ========================================================================================== */

/* ------------------------------------------------------------------------------------------
   3.1 v_invoice_enriched — invoice line decorated with point-in-time credit attributes
   ------------------------------------------------------------------------------------------ */
CREATE OR REPLACE VIEW v_invoice_enriched AS
WITH params AS (
    SELECT DATE '2026-08-11' AS reporting_date          -- single source of truth for "today"
)
SELECT
    p.invoice_id,
    p.customer_id,
    c.company_name,
    c.industry,
    c.country,
    c.size_band,
    c.credit_limit,
    c.credit_score_external,
    p.invoice_date,
    p.due_date,
    p.paid_date,
    p.invoice_amount,
    p.payment_terms_days,
    p.payment_status,

    /* Days past due, recomputed rather than trusted: settled invoices are measured against
       the settlement date, open invoices against the reporting date. */
    CASE
        WHEN p.paid_date IS NOT NULL THEN (p.paid_date - p.due_date)
        ELSE GREATEST((SELECT reporting_date FROM params) - p.due_date, 0)
    END                                                          AS days_past_due,

    CASE WHEN p.paid_date IS NULL THEN 1 ELSE 0 END              AS is_open,
    CASE WHEN p.paid_date IS NULL THEN p.invoice_amount ELSE 0 END
                                                                 AS outstanding_amount,

    CASE
        WHEN p.paid_date IS NULL
             AND (SELECT reporting_date FROM params) > p.due_date THEN p.invoice_amount
        ELSE 0
    END                                                          AS overdue_amount,

    /* Aging bucket — THE canonical definition used by every report and DAX measure. */
    CASE
        WHEN p.paid_date IS NOT NULL                                                  THEN 'Settled'
        WHEN (SELECT reporting_date FROM params) - p.due_date <= 0                    THEN 'Current'
        WHEN (SELECT reporting_date FROM params) - p.due_date BETWEEN 1  AND 30       THEN '1-30 DPD'
        WHEN (SELECT reporting_date FROM params) - p.due_date BETWEEN 31 AND 60       THEN '31-60 DPD'
        WHEN (SELECT reporting_date FROM params) - p.due_date BETWEEN 61 AND 90       THEN '61-90 DPD'
        ELSE '90+ DPD'
    END                                                          AS aging_bucket,

    CASE
        WHEN p.paid_date IS NOT NULL                                    THEN 0
        WHEN (SELECT reporting_date FROM params) - p.due_date <= 0      THEN 1
        WHEN (SELECT reporting_date FROM params) - p.due_date <= 30     THEN 2
        WHEN (SELECT reporting_date FROM params) - p.due_date <= 60     THEN 3
        WHEN (SELECT reporting_date FROM params) - p.due_date <= 90     THEN 4
        ELSE 5
    END                                                          AS aging_sort_order,

    CASE WHEN p.payment_status = 'Default'
              OR (p.paid_date IS NULL
                  AND (SELECT reporting_date FROM params) - p.due_date >= 90)
         THEN 1 ELSE 0 END                                       AS is_default,

    CASE WHEN p.paid_date IS NOT NULL AND p.paid_date > p.due_date THEN 1 ELSE 0 END
                                                                 AS is_paid_late,
    CASE WHEN p.paid_date IS NOT NULL AND p.paid_date <= p.due_date THEN 1 ELSE 0 END
                                                                 AS is_paid_on_time
FROM payments AS p
INNER JOIN customers AS c
        ON c.customer_id = p.customer_id;

/* Portability: `date - date` returns an integer in PostgreSQL and DuckDB.
   T-SQL     : DATEDIFF(day, p.due_date, @reporting_date)
   Snowflake : DATEDIFF('day', p.due_date, $reporting_date)
   BigQuery  : DATE_DIFF(reporting_date, p.due_date, DAY)                                   */


/* ------------------------------------------------------------------------------------------
   3.2 v_customer_exposure — one row per obligor with exposure, behaviour and utilisation
   ------------------------------------------------------------------------------------------ */
CREATE OR REPLACE VIEW v_customer_exposure AS
SELECT
    e.customer_id,
    e.company_name,
    e.industry,
    e.country,
    e.size_band,
    e.credit_limit,
    e.credit_score_external,

    COUNT(*)                                                           AS total_invoices,
    SUM(e.invoice_amount)                                              AS total_invoiced,
    SUM(e.outstanding_amount)                                          AS current_exposure,
    SUM(e.overdue_amount)                                              AS overdue_exposure,
    SUM(CASE WHEN e.aging_bucket = '90+ DPD' THEN e.outstanding_amount ELSE 0 END)
                                                                       AS exposure_90_plus,

    /* Utilisation: outstanding balance against the approved line. NULLIF guards the
       divide-by-zero that un-maintained master data would otherwise cause. */
    ROUND(SUM(e.outstanding_amount) / NULLIF(e.credit_limit, 0), 4)     AS credit_utilisation,

    /* Simple and amount-weighted average DPD. The weighted figure is the one credit
       committees use: it stops a cluster of tiny late invoices from masking one large one. */
    ROUND(AVG(GREATEST(e.days_past_due, 0))::NUMERIC, 2)               AS avg_dpd,
    ROUND(
        SUM(GREATEST(e.days_past_due, 0) * e.invoice_amount)
        / NULLIF(SUM(e.invoice_amount), 0), 2)                         AS weighted_avg_dpd,
    MAX(e.days_past_due)                                               AS max_dpd,

    ROUND(AVG(e.is_paid_on_time::NUMERIC), 4)                          AS on_time_payment_ratio,
    ROUND(AVG(e.is_default::NUMERIC), 4)                               AS default_rate_all_time,
    SUM(e.is_default)                                                  AS default_invoices,
    MAX(e.invoice_date)                                                AS last_invoice_date
FROM v_invoice_enriched AS e
GROUP BY
    e.customer_id, e.company_name, e.industry, e.country,
    e.size_band, e.credit_limit, e.credit_score_external;

/* Portability: `::NUMERIC` is a PostgreSQL cast. T-SQL: CAST(x AS DECIMAL(18,6)).
   Booleans do not exist in T-SQL — the CASE expressions above already return 0/1 integers. */


/* ==========================================================================================
   SECTION 4 — QUERY 1: AGING SCHEDULE BUCKETS
   ------------------------------------------------------------------------------------------
   The core AR report. Outstanding balances bucketed into Current, 1-30, 31-60, 61-90 and
   90+ DPD, with each bucket's share of the book. Three variants are supplied because
   credit teams ask for all three.
   ========================================================================================== */

/* 4.1 Portfolio-level aging schedule -------------------------------------------------------- */
WITH open_items AS (
    SELECT *
    FROM v_invoice_enriched
    WHERE is_open = 1                             -- only unsettled documents are receivables
)
SELECT
    aging_bucket,
    MIN(aging_sort_order)                                             AS sort_order,
    COUNT(*)                                                          AS invoice_count,
    COUNT(DISTINCT customer_id)                                       AS customer_count,
    ROUND(SUM(outstanding_amount), 2)                                 AS outstanding_amount,
    ROUND(100.0 * SUM(outstanding_amount)
          / SUM(SUM(outstanding_amount)) OVER (), 2)                  AS pct_of_total_ar,
    ROUND(AVG(outstanding_amount), 2)                                 AS avg_invoice_amount,
    ROUND(AVG(days_past_due)::NUMERIC, 1)                             AS avg_dpd_in_bucket
FROM open_items
GROUP BY aging_bucket
ORDER BY sort_order;


/* 4.2 Aging schedule by industry (long format — feeds the Power BI matrix visual) ------------ */
WITH open_items AS (
    SELECT * FROM v_invoice_enriched WHERE is_open = 1
),
by_industry AS (
    SELECT
        COALESCE(industry, 'Unclassified')                            AS industry,
        aging_bucket,
        MIN(aging_sort_order)                                         AS sort_order,
        SUM(outstanding_amount)                                       AS outstanding_amount,
        COUNT(*)                                                      AS invoice_count
    FROM open_items
    GROUP BY COALESCE(industry, 'Unclassified'), aging_bucket
)
SELECT
    industry,
    aging_bucket,
    sort_order,
    ROUND(outstanding_amount, 2)                                      AS outstanding_amount,
    invoice_count,
    ROUND(100.0 * outstanding_amount
          / SUM(outstanding_amount) OVER (PARTITION BY industry), 2)  AS pct_of_industry_ar,
    ROUND(100.0 * outstanding_amount
          / SUM(outstanding_amount) OVER (), 2)                       AS pct_of_portfolio_ar
FROM by_industry
ORDER BY industry, sort_order;


/* 4.3 Pivoted aging schedule by customer (the classic printable AR aging report) ------------- */
WITH open_items AS (
    SELECT * FROM v_invoice_enriched WHERE is_open = 1
)
SELECT
    customer_id,
    company_name,
    industry,
    credit_limit,
    SUM(CASE WHEN aging_bucket = 'Current'   THEN outstanding_amount ELSE 0 END) AS bucket_current,
    SUM(CASE WHEN aging_bucket = '1-30 DPD'  THEN outstanding_amount ELSE 0 END) AS bucket_1_30,
    SUM(CASE WHEN aging_bucket = '31-60 DPD' THEN outstanding_amount ELSE 0 END) AS bucket_31_60,
    SUM(CASE WHEN aging_bucket = '61-90 DPD' THEN outstanding_amount ELSE 0 END) AS bucket_61_90,
    SUM(CASE WHEN aging_bucket = '90+ DPD'   THEN outstanding_amount ELSE 0 END) AS bucket_90_plus,
    SUM(outstanding_amount)                                                      AS total_outstanding,
    ROUND(SUM(outstanding_amount) / NULLIF(credit_limit, 0), 4)                  AS credit_utilisation,
    /* Share of the balance that is seriously delinquent — the fastest triage signal there is. */
    ROUND(100.0 * SUM(CASE WHEN aging_bucket IN ('61-90 DPD', '90+ DPD')
                           THEN outstanding_amount ELSE 0 END)
          / NULLIF(SUM(outstanding_amount), 0), 2)                               AS pct_seriously_delinquent
FROM open_items
GROUP BY customer_id, company_name, industry, credit_limit
HAVING SUM(outstanding_amount) > 0
ORDER BY bucket_90_plus DESC, total_outstanding DESC
LIMIT 100;

/* Portability: PostgreSQL also offers crosstab() via the tablefunc extension; conditional
   aggregation is used here because it runs unchanged on every engine. */


/* ==========================================================================================
   SECTION 5 — QUERY 2: CUSTOMER RISK SEGMENTATION
   ------------------------------------------------------------------------------------------
   Total exposure aggregated by industry and risk category. Risk category is derived from
   behaviour when no model score is available, so this query works with or without the
   Python output loaded.
   ========================================================================================== */

/* 5.1 Behavioural risk segmentation (SQL-only, no model dependency) -------------------------- */
WITH customer_risk AS (
    SELECT
        ce.*,
        CASE
            WHEN ce.exposure_90_plus > 0
              OR ce.weighted_avg_dpd > 60                             THEN 'E - Severe'
            WHEN ce.weighted_avg_dpd > 30
              OR COALESCE(ce.credit_utilisation, 0) > 1.00            THEN 'D - High'
            WHEN ce.weighted_avg_dpd > 15
              OR COALESCE(ce.credit_utilisation, 0) > 0.80            THEN 'C - Moderate'
            WHEN ce.weighted_avg_dpd > 5                              THEN 'B - Low'
            ELSE                                                           'A - Very Low'
        END                                                           AS risk_category
    FROM v_customer_exposure AS ce
)
SELECT
    COALESCE(industry, 'Unclassified')                                AS industry,
    risk_category,
    COUNT(*)                                                          AS customer_count,
    ROUND(SUM(current_exposure), 2)                                   AS total_exposure,
    ROUND(SUM(overdue_exposure), 2)                                   AS overdue_exposure,
    ROUND(100.0 * SUM(overdue_exposure)
          / NULLIF(SUM(current_exposure), 0), 2)                      AS overdue_pct,
    ROUND(SUM(credit_limit), 2)                                       AS total_credit_limit,
    ROUND(SUM(current_exposure) / NULLIF(SUM(credit_limit), 0), 4)    AS blended_utilisation,
    ROUND(AVG(weighted_avg_dpd), 1)                                   AS avg_weighted_dpd,
    ROUND(AVG(credit_score_external)::NUMERIC, 0)                     AS avg_bureau_score,

    /* Concentration: how much of the whole book sits in this industry x risk cell. */
    ROUND(100.0 * SUM(current_exposure)
          / SUM(SUM(current_exposure)) OVER (), 2)                    AS pct_of_portfolio,
    /* ...and how the cell sits within its own industry. The PARTITION BY must repeat the
       grouping expression, not the bare column, or the window sees an ungrouped reference. */
    ROUND(100.0 * SUM(current_exposure)
          / NULLIF(SUM(SUM(current_exposure))
                   OVER (PARTITION BY COALESCE(industry, 'Unclassified')), 0), 2)
                                                                      AS pct_of_industry
FROM customer_risk
GROUP BY COALESCE(industry, 'Unclassified'), risk_category
ORDER BY industry, risk_category;


/* 5.2 Model-scored segmentation with Expected Credit Loss (requires customer_risk_scores) ---- */
SELECT
    COALESCE(c.industry, 'Unclassified')                              AS industry,
    s.risk_grade,
    COUNT(*)                                                          AS customer_count,
    ROUND(AVG(s.pd_12m), 4)                                           AS avg_pd_12m,
    ROUND(SUM(s.ead), 2)                                              AS exposure_at_default,
    ROUND(SUM(s.expected_credit_loss), 2)                             AS expected_credit_loss,
    ROUND(100.0 * SUM(s.expected_credit_loss)
          / NULLIF(SUM(s.ead), 0), 2)                                 AS ecl_rate_pct,
    ROUND(100.0 * SUM(s.expected_credit_loss)
          / SUM(SUM(s.expected_credit_loss)) OVER (), 2)              AS pct_of_portfolio_ecl,
    /* Capital relief opportunity: the limit we would claw back at the recommended line. */
    ROUND(SUM(GREATEST(c.credit_limit - s.recommended_limit, 0)), 2)  AS limit_reduction_opportunity
FROM customer_risk_scores AS s
INNER JOIN customers      AS c ON c.customer_id = s.customer_id
WHERE s.as_of_date = (SELECT MAX(as_of_date) FROM customer_risk_scores)
GROUP BY COALESCE(c.industry, 'Unclassified'), s.risk_grade
ORDER BY expected_credit_loss DESC;


/* ==========================================================================================
   SECTION 6 — QUERY 3: HIGH-RISK ACCOUNTS
   ------------------------------------------------------------------------------------------
   The watchlist rule the credit policy actually mandates:
        credit utilisation > 80%   AND   average DPD > 30 days
   Accounts are returned in the order a collections analyst should work them: by the value
   at risk, not by the size of the breach.
   ========================================================================================== */

WITH thresholds AS (
    SELECT 0.80::NUMERIC AS max_utilisation,
           30::NUMERIC   AS max_avg_dpd,
           0.45::NUMERIC AS lgd            -- loss given default assumption
),
flagged AS (
    SELECT
        ce.customer_id,
        ce.company_name,
        ce.industry,
        ce.country,
        ce.credit_limit,
        ce.credit_score_external,
        ce.current_exposure,
        ce.overdue_exposure,
        ce.exposure_90_plus,
        ce.credit_utilisation,
        ce.avg_dpd,
        ce.weighted_avg_dpd,
        ce.max_dpd,
        ce.on_time_payment_ratio,
        ce.total_invoices,

        /* Excess drawn above the approved line — the amount to claw back first. */
        GREATEST(ce.current_exposure - ce.credit_limit, 0)            AS over_limit_amount,

        /* A transparent 0-100 severity score. Deliberately simple: a collections analyst
           has to be able to explain the ranking to the customer on a phone call. */
        LEAST(100, ROUND(
              40 * LEAST(COALESCE(ce.credit_utilisation, 0) / 1.5, 1.0)
            + 40 * LEAST(ce.weighted_avg_dpd / 90.0, 1.0)
            + 20 * (1 - COALESCE(ce.on_time_payment_ratio, 0)), 1))   AS severity_score
    FROM v_customer_exposure AS ce
    CROSS JOIN thresholds AS t
    WHERE ce.current_exposure > 0
      AND COALESCE(ce.credit_utilisation, 0) > t.max_utilisation
      AND ce.avg_dpd                          > t.max_avg_dpd
)
SELECT
    f.customer_id,
    f.company_name,
    f.industry,
    f.country,
    f.credit_score_external                                           AS bureau_score,
    f.credit_limit,
    ROUND(f.current_exposure, 2)                                      AS current_exposure,
    ROUND(f.overdue_exposure, 2)                                      AS overdue_exposure,
    ROUND(100.0 * f.credit_utilisation, 1)                            AS utilisation_pct,
    f.avg_dpd,
    f.weighted_avg_dpd,
    f.max_dpd,
    ROUND(100.0 * f.on_time_payment_ratio, 1)                         AS on_time_pct,
    ROUND(f.over_limit_amount, 2)                                     AS over_limit_amount,
    f.severity_score,

    /* Value at risk under the standard loss assumption, and the action the policy dictates. */
    ROUND(f.current_exposure * t.lgd, 2)                              AS value_at_risk,
    CASE
        WHEN f.exposure_90_plus > 0                THEN 'Suspend line / escalate to legal'
        WHEN f.weighted_avg_dpd > 60               THEN 'Hold new orders / demand payment plan'
        WHEN f.over_limit_amount > 0               THEN 'Block over-limit orders / review line'
        ELSE                                            'Reduce limit / weekly monitoring'
    END                                                               AS recommended_action,

    /* Rank within the industry so a portfolio manager can work their own book. */
    RANK() OVER (PARTITION BY f.industry ORDER BY f.current_exposure DESC)
                                                                      AS rank_in_industry
FROM flagged AS f
CROSS JOIN thresholds AS t
ORDER BY f.current_exposure * t.lgd DESC;


/* ==========================================================================================
   SECTION 7 — SUPPORTING CREDIT MI
   ========================================================================================== */

/* ------------------------------------------------------------------------------------------
   7.1 Days Sales Outstanding (DSO), monthly, with the classic countback sanity check
   ------------------------------------------------------------------------------------------ */
WITH monthly_sales AS (
    SELECT
        DATE_TRUNC('month', invoice_date)::DATE                       AS month_start,
        SUM(invoice_amount)                                           AS invoiced_amount,
        COUNT(*)                                                      AS invoice_count
    FROM v_invoice_enriched
    GROUP BY DATE_TRUNC('month', invoice_date)
),
monthly_collections AS (
    SELECT
        DATE_TRUNC('month', paid_date)::DATE                          AS month_start,
        SUM(invoice_amount)                                           AS collected_amount,
        ROUND(AVG(paid_date - invoice_date)::NUMERIC, 1)              AS avg_days_to_cash
    FROM v_invoice_enriched
    WHERE paid_date IS NOT NULL
    GROUP BY DATE_TRUNC('month', paid_date)
)
SELECT
    s.month_start,
    ROUND(s.invoiced_amount, 2)                                       AS invoiced_amount,
    ROUND(COALESCE(c.collected_amount, 0), 2)                         AS collected_amount,
    c.avg_days_to_cash,
    /* Rolling 3-month DSO = closing AR / trailing quarterly sales x 91 days. */
    ROUND(
        SUM(s.invoiced_amount - COALESCE(c.collected_amount, 0))
            OVER (ORDER BY s.month_start ROWS BETWEEN UNBOUNDED PRECEDING AND CURRENT ROW)
        / NULLIF(SUM(s.invoiced_amount)
            OVER (ORDER BY s.month_start ROWS BETWEEN 2 PRECEDING AND CURRENT ROW), 0)
        * 91, 1)                                                      AS rolling_dso_days
FROM monthly_sales AS s
LEFT JOIN monthly_collections AS c ON c.month_start = s.month_start
ORDER BY s.month_start;


/* ------------------------------------------------------------------------------------------
   7.2 Rolling 12-month default rate by industry (portfolio deterioration monitor)
   ------------------------------------------------------------------------------------------ */
WITH params AS (SELECT DATE '2026-08-11' AS reporting_date)
SELECT
    COALESCE(e.industry, 'Unclassified')                              AS industry,
    COUNT(*)                                                          AS invoices_due_12m,
    SUM(e.is_default)                                                 AS default_invoices,
    ROUND(100.0 * AVG(e.is_default::NUMERIC), 2)                      AS default_rate_pct,
    ROUND(SUM(CASE WHEN e.is_default = 1 THEN e.invoice_amount ELSE 0 END), 2)
                                                                      AS defaulted_value,
    ROUND(100.0 * SUM(CASE WHEN e.is_default = 1 THEN e.invoice_amount ELSE 0 END)
          / NULLIF(SUM(e.invoice_amount), 0), 2)                      AS value_weighted_default_pct,
    ROUND(AVG(GREATEST(e.days_past_due, 0))::NUMERIC, 1)              AS avg_dpd
FROM v_invoice_enriched AS e
CROSS JOIN params AS p
WHERE e.due_date > p.reporting_date - INTERVAL '12 months'
  AND e.due_date <= p.reporting_date
GROUP BY COALESCE(e.industry, 'Unclassified')
HAVING COUNT(*) >= 30                                                 -- suppress thin cells
ORDER BY value_weighted_default_pct DESC;

/* Portability: INTERVAL arithmetic differs.
   T-SQL     : DATEADD(month, -12, @reporting_date)
   Snowflake : DATEADD('month', -12, $reporting_date)
   BigQuery  : DATE_SUB(reporting_date, INTERVAL 12 MONTH)                                   */


/* ------------------------------------------------------------------------------------------
   7.3 Onboarding vintage analysis — do newer cohorts perform worse than older ones?
   ------------------------------------------------------------------------------------------ */
SELECT
    EXTRACT(YEAR FROM c.account_created_date)::INT                    AS onboarding_year,
    EXTRACT(QUARTER FROM c.account_created_date)::INT                 AS onboarding_quarter,
    COUNT(DISTINCT c.customer_id)                                     AS customers_onboarded,
    ROUND(AVG(c.credit_score_external)::NUMERIC, 0)                   AS avg_bureau_score,
    ROUND(SUM(e.invoice_amount), 2)                                   AS lifetime_invoiced,
    ROUND(100.0 * AVG(e.is_default::NUMERIC), 2)                      AS default_rate_pct,
    ROUND(AVG(GREATEST(e.days_past_due, 0))::NUMERIC, 1)              AS avg_dpd,
    ROUND(100.0 * AVG(e.is_paid_on_time::NUMERIC), 1)                 AS on_time_pct
FROM customers AS c
INNER JOIN v_invoice_enriched AS e ON e.customer_id = c.customer_id
GROUP BY EXTRACT(YEAR FROM c.account_created_date),
         EXTRACT(QUARTER FROM c.account_created_date)
ORDER BY onboarding_year, onboarding_quarter;


/* ------------------------------------------------------------------------------------------
   7.4 Exposure concentration — how much of the book sits with the largest obligors?
   ------------------------------------------------------------------------------------------ */
WITH ranked AS (
    SELECT
        customer_id,
        company_name,
        industry,
        current_exposure,
        overdue_exposure,
        credit_utilisation,
        ROW_NUMBER() OVER (ORDER BY current_exposure DESC)            AS exposure_rank,
        SUM(current_exposure) OVER ()                                 AS portfolio_exposure,
        SUM(current_exposure) OVER (ORDER BY current_exposure DESC
                                    ROWS BETWEEN UNBOUNDED PRECEDING AND CURRENT ROW)
                                                                      AS cumulative_exposure
    FROM v_customer_exposure
    WHERE current_exposure > 0
)
SELECT
    exposure_rank,
    customer_id,
    company_name,
    industry,
    ROUND(current_exposure, 2)                                        AS current_exposure,
    ROUND(overdue_exposure, 2)                                        AS overdue_exposure,
    ROUND(100.0 * credit_utilisation, 1)                              AS utilisation_pct,
    ROUND(100.0 * current_exposure / portfolio_exposure, 2)           AS pct_of_portfolio,
    ROUND(100.0 * cumulative_exposure / portfolio_exposure, 2)        AS cumulative_pct
FROM ranked
WHERE exposure_rank <= 25
ORDER BY exposure_rank;


/* ------------------------------------------------------------------------------------------
   7.5 Credit limit breaches — obligors drawn above their approved line right now
   ------------------------------------------------------------------------------------------ */
SELECT
    customer_id,
    company_name,
    industry,
    credit_limit,
    ROUND(current_exposure, 2)                                        AS current_exposure,
    ROUND(current_exposure - credit_limit, 2)                         AS over_limit_amount,
    ROUND(100.0 * credit_utilisation, 1)                              AS utilisation_pct,
    weighted_avg_dpd,
    credit_score_external,
    CASE WHEN credit_score_external < 600 THEN 'Immediate block'
         WHEN weighted_avg_dpd > 30       THEN 'Escalate to credit committee'
         ELSE                                  'Request limit increase justification'
    END                                                               AS action
FROM v_customer_exposure
WHERE current_exposure > credit_limit
  AND credit_limit > 0
ORDER BY over_limit_amount DESC;


/* ------------------------------------------------------------------------------------------
   7.6 Collections priority list — where does one hour of chasing recover the most cash?
   ------------------------------------------------------------------------------------------ */
SELECT
    e.customer_id,
    e.company_name,
    e.invoice_id,
    e.invoice_date,
    e.due_date,
    e.days_past_due,
    e.aging_bucket,
    ROUND(e.outstanding_amount, 2)                                    AS outstanding_amount,
    /* Recovery likelihood decays with age; the expected recovery is what to sort on. */
    ROUND(e.outstanding_amount *
          CASE WHEN e.days_past_due <= 30  THEN 0.95
               WHEN e.days_past_due <= 60  THEN 0.80
               WHEN e.days_past_due <= 90  THEN 0.60
               WHEN e.days_past_due <= 180 THEN 0.35
               ELSE                             0.15 END, 2)          AS expected_recovery,
    ce.on_time_payment_ratio,
    ce.credit_score_external
FROM v_invoice_enriched AS e
INNER JOIN v_customer_exposure AS ce ON ce.customer_id = e.customer_id
WHERE e.is_open = 1
  AND e.days_past_due > 0
ORDER BY expected_recovery DESC
LIMIT 50;


/* ==========================================================================================
   SECTION 8 — POWER BI SERVING LAYER
   ------------------------------------------------------------------------------------------
   Power BI imports these objects directly. Keeping the heavy aggregation in the warehouse
   keeps the PBIX small and the refresh fast; DAX then handles only slicing and ratios.
   ========================================================================================== */

CREATE MATERIALIZED VIEW mv_credit_dashboard_customer AS
SELECT
    ce.customer_id,
    ce.company_name,
    ce.industry,
    ce.country,
    ce.size_band,
    ce.credit_limit,
    ce.credit_score_external,
    ce.current_exposure,
    ce.overdue_exposure,
    ce.exposure_90_plus,
    ce.credit_utilisation,
    ce.avg_dpd,
    ce.weighted_avg_dpd,
    ce.max_dpd,
    ce.on_time_payment_ratio,
    ce.total_invoices,
    s.pd_12m,
    s.risk_score,
    s.risk_grade,
    s.risk_segment,
    s.expected_credit_loss,
    s.recommended_limit,
    CASE WHEN COALESCE(ce.credit_utilisation, 0) > 0.80
          AND ce.avg_dpd > 30 THEN 1 ELSE 0 END                       AS watchlist_flag
FROM v_customer_exposure AS ce
LEFT JOIN customer_risk_scores AS s
       ON s.customer_id = ce.customer_id
      AND s.as_of_date  = (SELECT MAX(as_of_date) FROM customer_risk_scores);

CREATE UNIQUE INDEX ix_mv_dashboard_customer ON mv_credit_dashboard_customer (customer_id);

/* Refresh after every scoring run (schedule this immediately before the Power BI refresh):
       REFRESH MATERIALIZED VIEW CONCURRENTLY credit.mv_credit_dashboard_customer;
   T-SQL     : materialised views are "indexed views" (WITH SCHEMABINDING), refreshed automatically.
   Snowflake : CREATE MATERIALIZED VIEW ... (auto-maintained), or use a TASK + TABLE.          */


/* ------------------------------------------------------------------------------------------
   8.1 Executive KPI strip — one row, feeds the dashboard header cards
   ------------------------------------------------------------------------------------------ */
CREATE OR REPLACE VIEW v_executive_kpis AS
SELECT
    ROUND(SUM(current_exposure), 2)                                   AS total_exposure,
    ROUND(SUM(overdue_exposure), 2)                                   AS total_overdue,
    ROUND(100.0 * SUM(overdue_exposure)
          / NULLIF(SUM(current_exposure), 0), 2)                      AS overdue_pct,
    ROUND(SUM(exposure_90_plus), 2)                                   AS exposure_90_plus,
    ROUND(SUM(GREATEST(weighted_avg_dpd, 0) * current_exposure)
          / NULLIF(SUM(current_exposure), 0), 1)                      AS weighted_avg_dpd,
    COUNT(*)                                                          AS active_customers,
    SUM(CASE WHEN COALESCE(credit_utilisation, 0) > 0.80
              AND avg_dpd > 30 THEN 1 ELSE 0 END)                     AS high_risk_customers,
    ROUND(SUM(current_exposure) / NULLIF(SUM(credit_limit), 0), 4)    AS blended_utilisation
FROM v_customer_exposure
WHERE current_exposure > 0;

/* ========================================================================================== */
/*                                     END OF FILE                                            */
/* ========================================================================================== */
