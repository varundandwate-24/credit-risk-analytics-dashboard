# Data Dictionary

Every column in every file this project produces, with its derivation. Point-in-time
columns state which date they are evaluated at — in credit analytics that is the difference
between a correct number and a plausible-looking wrong one.

**Reporting date (`AS_OF_DATE`):** 2026-08-11
**Observation cut-off:** 2025-08-11 (= as-of minus the 12-month outcome window)

---

## 1. `data/raw/customers.csv` — obligor master (1,000 rows)

| Column | Type | Description | Notes |
|---|---|---|---|
| `customer_id` | text | Primary key, `CUST-#####` | |
| `company_name` | text | Trading name | ~1.5% of rows carry leading/trailing whitespace by design |
| `industry` | text | One of 12 sectors | ~1.5% null, ~4.5% upper-cased, by design |
| `country` | text | One of 10 European markets | |
| `size_band` | text | Micro / Small / Mid-Market / Enterprise | Drives revenue and invoicing frequency |
| `annual_revenue` | numeric | Obligor turnover | Log-normal within size band, scaled by industry |
| `credit_limit` | numeric | Approved credit line | 0.6–2.6% of revenue × bureau-score multiplier; ~0.9% set to 0 to simulate un-maintained master data |
| `credit_score_external` | integer | Bureau score, 300–850 | `712 − 58 × risk_z + N(0, 34)`; ~3.7% null (thin file) |
| `payment_terms_days` | integer | Granted terms | 72% take the industry modal terms, 28% a negotiated alternative |
| `account_created_date` | date | Onboarding date | Beta-skewed toward the start of the portfolio history |

## 2. `data/raw/payment_history.csv` — invoice ledger (~15,100 rows)

| Column | Type | Description | Notes |
|---|---|---|---|
| `invoice_id` | text | Primary key, `INV-#######` | ~0.75% duplicated (double-posted documents) |
| `customer_id` | text | FK → `customers` | 100% referential integrity |
| `invoice_date` | date | Document date | ISO format |
| `invoice_amount` | numeric | Face value | ~0.75% negated (credit notes), ~0.3% zeroed, ~0.2% multiplied by 1,000 (keying errors) |
| `payment_terms_days` | integer | Terms on this document | Inherited from the obligor |
| `due_date` | date | `invoice_date + payment_terms_days` | ISO format |
| `paid_date` | date | Settlement date | Null when open; ~6% written in `DD/MM/YYYY` instead of ISO |
| `payment_status` | text | Paid / Late / Default / Open | ~4.5% lower-cased with trailing whitespace |
| `days_past_due` | numeric | DPD | Negative = paid early; ~2.3% null and must be recomputed |

### Status semantics

| Status | Settled? | Meaning |
|---|---|---|
| `Paid` | yes | Settled on or before the due date (`days_past_due ≤ 0`) |
| `Late` | either | Settled after the due date, **or** open and 1–89 days past due |
| `Default` | no (usually) | 90+ days past due, or formally written off |
| `Open` | no | Issued, not yet due |

---

## 3. `data/processed/fact_payments.csv` — cleaned invoice fact (14,845 rows)

Raw columns above, plus:

| Column | Type | Derivation |
|---|---|---|
| `is_settled` / `is_open` | 0/1 | `paid_date` not null / null |
| `is_late` / `is_on_time` | 0/1 | `days_past_due > 0` / `≤ 0` |
| `is_default` | 0/1 | `days_past_due ≥ 90` **or** `payment_status = 'Default'` |
| `payment_delay_index` | numeric | `max(days_past_due, 0) / payment_terms_days` — delay normalised by granted terms |
| `amount_is_capped` | 0/1 | Amount exceeded the 99.5th percentile and was winsorised |
| `aging_bucket` | text | `Settled` / `Current` / `1-30 DPD` / `31-60 DPD` / `61-90 DPD` / `90+ DPD`, evaluated at the as-of date |
| `outstanding_amount` | numeric | `invoice_amount` when open, else 0 |
| `overdue_amount` | numeric | `invoice_amount` when open **and** past due, else 0 |

**Cleaning rules applied:** duplicates dropped on `invoice_id`; dates parsed with an explicit
two-pass ISO → `DD/MM/YYYY` strategy (never `dayfirst` inference); DPD recomputed from
`paid_date`/`due_date`/as-of; non-positive amounts isolated as credit notes; amounts
winsorised at the 99.5th percentile; statuses trimmed and title-cased.

## 4. `data/processed/dim_customer.csv`

Cleaned master plus:

| Column | Type | Derivation |
|---|---|---|
| `score_is_imputed` | 0/1 | Bureau score was null and filled with the industry × size-band median |
| `limit_is_imputed` | 0/1 | Credit limit was 0 and filled from the median limit-to-revenue ratio |
| `credit_score_band` | text | 300-500 / 501-600 / 601-680 / 681-750 / 751-850 |
| `revenue_band` | text | < 1M / 1M-5M / 5M-25M / 25M+ |

## 5. `data/processed/customer_risk_scores.csv` — model output (680 rows)

### Features (all evaluated at the observation cut-off, 2025-08-11)

| Column | Family | Derivation |
|---|---|---|
| `n_invoices` | Volume | Invoices with `due_date ≤ cut-off` |
| `avg_dpd` | Delinquency severity | Mean of `max(days_past_due, 0)` |
| `weighted_avg_dpd` | Delinquency severity | Σ(DPD × amount) / Σ(amount) — the credit-committee measure |
| `max_dpd` | Delinquency severity | Worst DPD observed |
| `dpd_volatility` | Delinquency severity | Standard deviation of DPD; erratic payers are riskier than consistently slow ones |
| `on_time_ratio` | Behaviour | Share of invoices with DPD ≤ 0 |
| `late_ratio` | Behaviour | Share with DPD > 0 |
| `payment_delay_index` | Behaviour | Mean DPD ÷ granted terms |
| `default_rate_12m` | Frequency | Share of invoices due in the 12 months before the cut-off that reached 90+ DPD |
| `credit_utilisation` | Exposure | Point-in-time open balance at the cut-off ÷ credit limit |
| `peak_utilisation` | Exposure | Highest month-end utilisation in the 12 months before the cut-off |
| `overdue_share` | Exposure | Overdue balance ÷ open balance at the cut-off |
| `dpd_trend_3m_vs_12m` | Momentum | Mean DPD over the last 3 months − mean over 12 months; positive = deteriorating |
| `days_since_last_late` | Momentum | Days since the last late payment (9,999 if never late) |
| `tenure_months` | Static | Months since onboarding |
| `credit_score_external` | Static | Bureau score (imputed where thin file) |

### Scores and outputs

| Column | Type | Derivation |
|---|---|---|
| `pd_12m` | numeric | Calibrated 12-month probability of default. **Out-of-fold** prediction — never a training-set score |
| `risk_score` | numeric | `100 × (1 − pd_12m)`; higher = safer |
| `risk_grade` | text | Master scale: A `< 4%`, B `4-8%`, C `8-15%`, D `15-30%`, E `≥ 30%` |
| `risk_segment` | text | `High Risk` when `pd_12m ≥` the cost-optimal threshold, else `Standard` |
| `lgd` | numeric | Loss given default, 0.45 flat |
| `ead` | numeric | Exposure at default = open balance at the **as-of** date |
| `expected_credit_loss` | numeric | `pd_12m × lgd × ead` |
| `current_exposure` | numeric | Open balance at the as-of date |
| `current_overdue_exposure` | numeric | Open **and** past-due balance at the as-of date |
| `watchlist_flag` | 0/1 | `credit_utilisation > 0.80` **and** `avg_dpd > 30` — the credit-policy rule |
| `utilisation_flag` | 0/1 | `credit_utilisation > 0.80` |
| `recommended_limit` | numeric | Grade-driven: E ×0.40, D ×0.70, C ×0.90, A/B ×1.10 of the current limit |
| `target_default` | 0/1 | **Label.** Any invoice due in the 12 months after the cut-off reached 90+ DPD or write-off |
| `as_of_date`, `model_version` | text | Provenance, surfaced in the dashboard header |

## 6. Supporting extracts

| File | Grain | Contents |
|---|---|---|
| `dim_date.csv` | 1 row per day | `date_key`, `year`, `quarter`, `month`, `month_name`, `year_month`, `is_month_end`, `is_weekday` |
| `credit_watchlist.csv` | 1 row per flagged obligor | High-risk accounts ranked by expected credit loss |
| `aging_schedule.csv` | 1 row per bucket | Invoice count, exposure, share of the open book |
| `risk_decile_table.csv` | 1 row per decile | Obligors, mean PD, actual default rate, cumulative capture, lift |
| `model_leaderboard.csv` | 1 row per model | CV AUC ± σ, hold-out AUC, PR-AUC, Brier |
| `feature_signal.csv` | 1 row per feature | Univariate AUC, direction, mean value for defaulters vs non-defaulters |
| `models/model_metrics.json` | 1 object | Full model card: metrics, thresholds, window definitions, portfolio totals |

---

## 7. Column-name conventions

* `snake_case` everywhere, including in Power BI, so no rename layer is needed.
* `is_*` = 0/1 integer flag, never a boolean (booleans do not survive every SQL engine).
* `*_amount` = money in reporting currency. `*_ratio` / `*_share` = 0–1. `*_pct` = 0–100.
* `*_12m` = computed over the trailing twelve months from the relevant anchor date.
* `current_*` = evaluated at the **as-of** date. Everything else on the feature table is
  evaluated at the **observation cut-off**.
