# ---
# jupyter:
#   jupytext:
#     text_representation:
#       extension: .py
#       format_name: percent
#       format_version: '1.3'
#   kernelspec:
#     display_name: Python 3
#     language: python
#     name: python3
# ---

# %% [markdown]
# # Credit Risk Analytics Dashboard — Data Engineering, Feature & Model Pipeline
#
# **Author:** Varun Dandwate  ·  **Stack:** Python · pandas · scikit-learn · SQL · Power BI
#
# ---
#
# ## What this notebook does
#
# This notebook takes two raw, deliberately messy extracts from a B2B accounts-receivable
# system and turns them into (a) a governed, point-in-time customer risk feature mart and
# (b) a calibrated probability-of-default (PD) model whose scores feed a Power BI credit
# dashboard.
#
# | Step | Section | Output |
# |---|---|---|
# | 1 | Configuration & load | Raw frames in memory |
# | 2 | Data quality audit | Defect register |
# | 3 | Cleaning & standardisation | `fact_payments_clean` |
# | 4 | Exploratory analysis | Portfolio charts |
# | 5 | Point-in-time framework | Observation / outcome windows |
# | 6 | Feature engineering | 30+ credit risk features |
# | 7 | Model development | LogReg · Random Forest · Gradient Boosting |
# | 8 | Evaluation | AUC, KS, Gini, confusion matrix, importances |
# | 9 | Scoring, banding & ECL | `customer_risk_scores.csv` |
# | 10 | Power BI extract | Star-schema-ready CSVs + `metrics.json` |
#
# ## Target definition (the most important design decision)
#
# A "default" label that is derived from the *same* invoices used to build the features is
# a tautology — it produces a 0.99 AUC and zero business value. This pipeline instead uses
# a **point-in-time observation / outcome split**:
#
# ```
#   |<----------- OBSERVATION WINDOW ----------->|<--- OUTCOME WINDOW (12m) --->|
#   2022-01-01                          2025-08-11                      2026-08-11
#            features are built here             the label is observed here
# ```
#
# * **Features** use only invoices with `due_date <= OBSERVATION_END`.
# * **Label** `target_default = 1` if, in the following 12 months, the obligor had any
#   invoice reach **90+ DPD** or be written off (`payment_status = 'Default'`).
#
# This mirrors how a real early-warning system is trained: everything the model sees was
# knowable on the scoring date, and the outcome is genuinely in the future.

# %% [markdown]
# ## 1 · Configuration, imports and paths

# %%
from __future__ import annotations

import json
import warnings
from pathlib import Path

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

from sklearn.base import clone
from sklearn.calibration import CalibratedClassifierCV, calibration_curve
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    accuracy_score,
    average_precision_score,
    brier_score_loss,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import StratifiedKFold, cross_val_predict, cross_val_score, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

import joblib

warnings.filterwarnings("ignore", category=FutureWarning)
warnings.filterwarnings("ignore", category=UserWarning)

try:  # Render inline in Jupyter, fall back to a headless backend when run as a script.
    get_ipython().run_line_magic("matplotlib", "inline")  # type: ignore[name-defined]  # noqa: F821
except NameError:
    matplotlib.use("Agg")

sns.set_theme(style="whitegrid", palette="deep")
plt.rcParams.update({"figure.dpi": 110, "savefig.dpi": 140, "figure.autolayout": True})
pd.set_option("display.max_columns", 80)
pd.set_option("display.width", 160)
pd.set_option("display.float_format", lambda v: f"{v:,.4f}")

RANDOM_STATE = 42
np.random.seed(RANDOM_STATE)


def find_project_root(marker: str = "data/raw") -> Path:
    """Resolve the repository root whether we run as a script or from /notebooks."""
    here = Path.cwd().resolve()
    for candidate in [here, *here.parents]:
        if (candidate / marker).exists():
            return candidate
    raise FileNotFoundError(
        f"Could not locate project root containing '{marker}'. "
        "Run `python src/generate_data.py` from the repository root first."
    )


PROJECT_ROOT = find_project_root()
RAW_DIR = PROJECT_ROOT / "data" / "raw"
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"
MODEL_DIR = PROJECT_ROOT / "models"
FIG_DIR = PROJECT_ROOT / "reports" / "figures"
for _d in (PROCESSED_DIR, MODEL_DIR, FIG_DIR):
    _d.mkdir(parents=True, exist_ok=True)

# --- Business / modelling parameters --------------------------------------- #
AS_OF_DATE = pd.Timestamp("2026-08-11")           # portfolio reporting date
OUTCOME_WINDOW_MONTHS = 12                        # forward-looking label horizon
OBSERVATION_END = AS_OF_DATE - pd.DateOffset(months=OUTCOME_WINDOW_MONTHS)
DEFAULT_DPD_THRESHOLD = 90                        # Basel-style 90+ DPD default
MIN_INVOICES_FOR_SCORING = 3                      # thin-file exclusion rule
LGD = 0.45                                        # loss given default assumption
AMOUNT_WINSOR_QUANTILE = 0.995                    # outlier cap on invoice amounts
TEST_SIZE = 0.25

print(f"Project root      : {PROJECT_ROOT.name}/")
print(f"As-of date        : {AS_OF_DATE:%Y-%m-%d}")
print(f"Observation end   : {OBSERVATION_END:%Y-%m-%d}")
print(f"Outcome window    : {OBSERVATION_END:%Y-%m-%d} -> {AS_OF_DATE:%Y-%m-%d}")


# %%
def savefig(fig, name: str) -> None:
    """Persist a figure to reports/figures so the README can embed it."""
    path = FIG_DIR / f"{name}.png"
    fig.savefig(path, bbox_inches="tight")
    print(f"  saved figure -> {path.relative_to(PROJECT_ROOT)}")


def pct(x: float) -> str:
    return f"{x:,.2%}"


# %% [markdown]
# ## 2 · Load raw extracts and audit data quality
#
# The raw files come out of the source system exactly as an ingestion job would receive
# them: mixed date formats, inconsistent casing, double-posted documents, thin-file
# obligors with no bureau score, credit notes booked as negative amounts and the
# occasional fat-finger keying error. Nothing here is cleaned yet.

# %%
customers_raw = pd.read_csv(RAW_DIR / "customers.csv", dtype={"customer_id": "string"})
payments_raw = pd.read_csv(RAW_DIR / "payment_history.csv", dtype={"invoice_id": "string",
                                                                  "customer_id": "string"})

print(f"customers.csv       : {customers_raw.shape[0]:,} rows x {customers_raw.shape[1]} cols")
print(f"payment_history.csv : {payments_raw.shape[0]:,} rows x {payments_raw.shape[1]} cols")
customers_raw.head()

# %%
payments_raw.head()


# %%
def data_quality_report(df: pd.DataFrame, name: str, key: str | None = None) -> pd.DataFrame:
    """Compact profiling report: dtype, null rate, cardinality, sample values."""
    rows = []
    for col in df.columns:
        s = df[col]
        rows.append(
            {
                "column": col,
                "dtype": str(s.dtype),
                "nulls": int(s.isna().sum()),
                "null_%": s.isna().mean(),
                "distinct": int(s.nunique(dropna=True)),
                "sample": ", ".join(map(str, s.dropna().unique()[:3])),
            }
        )
    report = pd.DataFrame(rows)
    dup = int(df.duplicated(subset=[key]).sum()) if key else int(df.duplicated().sum())
    print(f"--- {name}: {len(df):,} rows | duplicate {'keys' if key else 'rows'}: {dup:,} ---")
    return report


display_quality_customers = data_quality_report(customers_raw, "customers", key="customer_id")
display_quality_customers

# %%
display_quality_payments = data_quality_report(payments_raw, "payment_history", key="invoice_id")
display_quality_payments

# %%
# Categorical hygiene: the same logical value arrives in several surface forms.
print("Raw payment_status values :", sorted(payments_raw["payment_status"].dropna().unique().tolist()))
print("Raw industry sample       :", sorted(customers_raw["industry"].dropna().unique().tolist())[:6])
print("\nInvoice amount anomalies")
print(f"  negative amounts (credit notes) : {(payments_raw['invoice_amount'] < 0).sum():,}")
print(f"  zero amounts                    : {(payments_raw['invoice_amount'] == 0).sum():,}")
print(f"  amounts > 99.5th pct            : {(payments_raw['invoice_amount'] > payments_raw['invoice_amount'].quantile(0.995)).sum():,}")
print(f"  max amount                      : {payments_raw['invoice_amount'].max():,.0f}")
print(f"\nCustomers with credit_limit = 0   : {(customers_raw['credit_limit'] == 0).sum():,}")
print(f"Customers missing bureau score    : {customers_raw['credit_score_external'].isna().sum():,}")

# %% [markdown]
# ## 3 · Cleaning and standardisation
#
# Every rule below is deliberate and auditable — a credit function has to be able to
# explain why a row was dropped or a value was overwritten.
#
# | Defect | Treatment | Rationale |
# |---|---|---|
# | Mixed date formats (`YYYY-MM-DD`, `DD/MM/YYYY`) | Two-pass explicit parse, never `dayfirst` guessing | Silent misparsing swaps day/month and corrupts DPD |
# | Double-posted invoices | Drop duplicates on `invoice_id` (keep first) | Duplicate documents double-count exposure |
# | Null `days_past_due` | Recompute from `paid_date`/`due_date`/as-of date | DPD is derivable, never imputed |
# | Negative / zero amounts | Isolate as credit notes, exclude from exposure | They are contra-entries, not receivables |
# | Extreme amounts | Winsorise at the 99.5th percentile, keep a flag | Keying errors would dominate every mean |
# | Missing bureau score | Median by industry x size band + `score_is_imputed` flag | Thin-file obligors must stay in the population |
# | `credit_limit = 0` | Impute from the median limit-to-revenue ratio + flag | A zero limit breaks every utilisation ratio |
# | Inconsistent casing / whitespace | Trim + title-case categorical values | Prevents split dimensions in Power BI |

# %%
def parse_mixed_dates(series: pd.Series) -> pd.Series:
    """
    Parse a column that mixes ISO (YYYY-MM-DD) and European (DD/MM/YYYY) formats.

    Explicit two-pass parsing is used instead of `dayfirst=True` inference because
    inference silently transposes day and month for ambiguous values such as 03/04/2025,
    which would corrupt every downstream days-past-due calculation.
    """
    s = series.astype("string").str.strip()
    parsed = pd.to_datetime(s, format="%Y-%m-%d", errors="coerce")
    remaining = parsed.isna() & s.notna()
    if remaining.any():
        parsed.loc[remaining] = pd.to_datetime(s[remaining], format="%d/%m/%Y", errors="coerce")
    still_bad = parsed.isna() & s.notna()
    if still_bad.any():
        parsed.loc[still_bad] = pd.to_datetime(s[still_bad], errors="coerce")
    return parsed


def clean_customers(df: pd.DataFrame) -> pd.DataFrame:
    """Standardise the customer master and repair unusable master-data values."""
    out = df.copy()

    # 1. Text hygiene ------------------------------------------------------- #
    for col in ["company_name", "industry", "country", "size_band"]:
        out[col] = out[col].astype("string").str.strip()
    out["industry"] = out["industry"].str.title().replace({"<Na>": pd.NA})
    out["industry"] = out["industry"].fillna("Unclassified")

    # 2. Dates -------------------------------------------------------------- #
    out["account_created_date"] = parse_mixed_dates(out["account_created_date"])

    # 3. Numeric coercion --------------------------------------------------- #
    for col in ["annual_revenue", "credit_limit", "credit_score_external", "payment_terms_days"]:
        out[col] = pd.to_numeric(out[col], errors="coerce")

    # 4. Bureau score: median by industry x size band, then global median ---- #
    out["score_is_imputed"] = out["credit_score_external"].isna().astype(int)
    group_median = out.groupby(["industry", "size_band"], observed=True)["credit_score_external"].transform("median")
    out["credit_score_external"] = out["credit_score_external"].fillna(group_median)
    out["credit_score_external"] = out["credit_score_external"].fillna(out["credit_score_external"].median())
    out["credit_score_external"] = out["credit_score_external"].clip(300, 850)

    # 5. Credit limit: a zero limit is un-maintained master data, not a real 0 #
    valid = (out["credit_limit"] > 0) & (out["annual_revenue"] > 0)
    limit_to_revenue = (out.loc[valid, "credit_limit"] / out.loc[valid, "annual_revenue"]).median()
    out["limit_is_imputed"] = (out["credit_limit"].fillna(0) <= 0).astype(int)
    out.loc[out["limit_is_imputed"] == 1, "credit_limit"] = (
        out.loc[out["limit_is_imputed"] == 1, "annual_revenue"] * limit_to_revenue
    ).round(-3)
    out["credit_limit"] = out["credit_limit"].clip(lower=5_000)

    # 6. Deduplicate on the business key ------------------------------------ #
    out = out.drop_duplicates(subset=["customer_id"], keep="first").reset_index(drop=True)

    print(f"  bureau scores imputed        : {int(out['score_is_imputed'].sum()):,}")
    print(f"  credit limits imputed        : {int(out['limit_is_imputed'].sum()):,} "
          f"(median limit/revenue = {limit_to_revenue:.3%})")
    print(f"  clean customers              : {len(out):,}")
    return out


customers = clean_customers(customers_raw)
customers.head()


# %%
def clean_payments(df: pd.DataFrame, customer_keys: pd.Series) -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    Standardise the invoice ledger.

    Returns
    -------
    (invoices, credit_notes)
        `invoices` is the receivable population used for all analytics; `credit_notes`
        holds the negative/zero-value contra entries, retained for auditability.
    """
    out = df.copy()
    n_start = len(out)

    # 1. Duplicate documents ------------------------------------------------ #
    dupes = int(out.duplicated(subset=["invoice_id"]).sum())
    out = out.drop_duplicates(subset=["invoice_id"], keep="first")

    # 2. Status hygiene ----------------------------------------------------- #
    out["payment_status"] = out["payment_status"].astype("string").str.strip().str.title()

    # 3. Dates -------------------------------------------------------------- #
    for col in ["invoice_date", "due_date", "paid_date"]:
        out[col] = parse_mixed_dates(out[col])

    # 4. Referential integrity ---------------------------------------------- #
    orphans = int((~out["customer_id"].isin(customer_keys)).sum())
    out = out[out["customer_id"].isin(customer_keys)]

    # 5. Amounts: split out contra entries, then winsorise keying errors ----- #
    out["invoice_amount"] = pd.to_numeric(out["invoice_amount"], errors="coerce")
    out = out[out["invoice_amount"].notna()]
    credit_notes = out[out["invoice_amount"] <= 0].copy()
    out = out[out["invoice_amount"] > 0].copy()

    cap = out["invoice_amount"].quantile(AMOUNT_WINSOR_QUANTILE)
    out["amount_is_capped"] = (out["invoice_amount"] > cap).astype(int)
    out["invoice_amount_raw"] = out["invoice_amount"]
    out["invoice_amount"] = out["invoice_amount"].clip(upper=cap)

    # 6. Recompute DPD from first principles -------------------------------- #
    settled = out["paid_date"].notna()
    recomputed = np.where(
        settled,
        (out["paid_date"] - out["due_date"]).dt.days,
        (AS_OF_DATE - out["due_date"]).dt.days.clip(lower=0),
    )
    out["days_past_due_source"] = pd.to_numeric(out["days_past_due"], errors="coerce")
    out["days_past_due"] = recomputed.astype(int)
    mismatch = int(
        (out["days_past_due_source"].notna()
         & (out["days_past_due_source"] != out["days_past_due"])).sum()
    )

    # 7. Derived flags used everywhere downstream --------------------------- #
    out["is_settled"] = settled.astype(int)
    out["is_open"] = (~settled).astype(int)
    out["is_late"] = (out["days_past_due"] > 0).astype(int)
    out["is_on_time"] = (out["days_past_due"] <= 0).astype(int)
    out["is_default"] = (
        (out["days_past_due"] >= DEFAULT_DPD_THRESHOLD) | (out["payment_status"] == "Default")
    ).astype(int)
    out["dpd_positive"] = out["days_past_due"].clip(lower=0)
    # Payment delay index: delinquency normalised by the granted terms. A 15-day
    # delay on 14-day terms is far more severe than the same delay on 90-day terms.
    out["payment_delay_index"] = out["dpd_positive"] / out["payment_terms_days"].clip(lower=1)

    out = out.sort_values(["customer_id", "invoice_date"]).reset_index(drop=True)

    print(f"  duplicate invoice_ids dropped: {dupes:,}")
    print(f"  orphan invoices dropped      : {orphans:,}")
    print(f"  credit notes isolated        : {len(credit_notes):,}")
    print(f"  amounts winsorised at {AMOUNT_WINSOR_QUANTILE:.1%} : {int(out['amount_is_capped'].sum()):,} (cap = {cap:,.0f})")
    print(f"  DPD values recomputed/repaired: {mismatch:,} mismatched, "
          f"{int(out['days_past_due_source'].isna().sum()):,} were null")
    print(f"  clean invoices               : {len(out):,} (from {n_start:,})")
    return out, credit_notes


payments, credit_notes = clean_payments(payments_raw, customers["customer_id"])
payments.head()

# %%
# Post-clean assertions — the pipeline must fail loudly rather than ship bad data.
assert payments["invoice_id"].is_unique, "invoice_id is not unique after cleaning"
assert payments["customer_id"].isin(customers["customer_id"]).all(), "orphan invoices remain"
assert payments["due_date"].notna().all(), "unparsed due_date remains"
assert (payments["invoice_amount"] > 0).all(), "non-positive amounts remain"
assert customers["credit_limit"].gt(0).all(), "non-positive credit limit remains"
assert customers["credit_score_external"].between(300, 850).all(), "bureau score out of range"
print("All post-clean data contracts passed.")

# %% [markdown]
# ## 4 · Exploratory analysis — what does the portfolio actually look like?

# %%
portfolio = {
    "Obligors": len(customers),
    "Invoices": len(payments),
    "Total invoiced value": payments["invoice_amount"].sum(),
    "Open exposure (as-of)": payments.loc[payments["is_open"] == 1, "invoice_amount"].sum(),
    "Overdue exposure (as-of)": payments.loc[(payments["is_open"] == 1) & (payments["days_past_due"] > 0),
                                             "invoice_amount"].sum(),
    "Invoice-level default rate": payments["is_default"].mean(),
    "Invoice-level late rate": payments["is_late"].mean(),
    "Mean DPD (late invoices)": payments.loc[payments["is_late"] == 1, "days_past_due"].mean(),
}
for k, v in portfolio.items():
    print(f"{k:<28}: {v:>16,.2f}" if isinstance(v, float) else f"{k:<28}: {v:>16,}")

# %%
# Aging schedule at the as-of date — the single most-used credit report there is.
AGING_BINS = [-10_000, 0, 30, 60, 90, 1_000_000]
AGING_LABELS = ["Current", "1-30 DPD", "31-60 DPD", "61-90 DPD", "90+ DPD"]

open_items = payments[payments["is_open"] == 1].copy()
open_items["aging_bucket"] = pd.cut(open_items["days_past_due"], bins=AGING_BINS,
                                    labels=AGING_LABELS, right=True)
aging = (
    open_items.groupby("aging_bucket", observed=True)
    .agg(invoices=("invoice_id", "count"), exposure=("invoice_amount", "sum"))
    .assign(share=lambda d: d["exposure"] / d["exposure"].sum())
)
aging

# %%
fig, axes = plt.subplots(1, 2, figsize=(13, 4.6))
axes[0].bar(aging.index.astype(str), aging["exposure"] / 1e6, color=sns.color_palette("Reds_r", len(aging)))
axes[0].set_title("Open exposure by aging bucket")
axes[0].set_ylabel("Exposure (millions)")
axes[0].set_xlabel("")
for i, v in enumerate(aging["exposure"] / 1e6):
    axes[0].text(i, v, f"{v:,.1f}M", ha="center", va="bottom", fontsize=9)

score_band = pd.cut(customers["credit_score_external"], [299, 500, 600, 680, 750, 851],
                    labels=["300-500", "501-600", "601-680", "681-750", "751-850"])
dpd_band = (
    payments.merge(customers.assign(score_band=score_band)[["customer_id", "score_band"]], on="customer_id")
    .groupby("score_band", observed=True)["dpd_positive"].mean()
)
axes[1].bar(dpd_band.index.astype(str), dpd_band.values, color=sns.color_palette("Blues", len(dpd_band)))
axes[1].set_title("Mean DPD by external bureau score band")
axes[1].set_ylabel("Mean days past due")
axes[1].set_xlabel("External credit score")
savefig(fig, "01_portfolio_overview")
plt.show()

# %%
# Delinquency trend: monthly late rate and default rate on invoices due in each month.
monthly = (
    payments.assign(due_month=payments["due_date"].dt.to_period("M").dt.to_timestamp())
    .groupby("due_month")
    .agg(invoices=("invoice_id", "count"), late_rate=("is_late", "mean"),
         default_rate=("is_default", "mean"), exposure=("invoice_amount", "sum"))
    .query("invoices >= 30")
)

fig, ax = plt.subplots(figsize=(12, 4.2))
ax.plot(monthly.index, monthly["late_rate"], marker="o", ms=3, label="Late rate")
ax.plot(monthly.index, monthly["default_rate"], marker="o", ms=3, label="90+ DPD / default rate")
ax.axvline(OBSERVATION_END, color="crimson", ls="--", lw=1.4)
ax.text(OBSERVATION_END, ax.get_ylim()[1] * 0.92, "  observation cut-off", color="crimson", fontsize=9)
ax.set_title("Portfolio delinquency trend by invoice due month")
ax.set_ylabel("Share of invoices")
ax.yaxis.set_major_formatter(lambda v, _: f"{v:.0%}")
ax.legend(loc="upper left")
savefig(fig, "02_delinquency_trend")
plt.show()

# %%
# Industry concentration: exposure and delinquency together drive limit policy.
industry_view = (
    payments.merge(customers[["customer_id", "industry"]], on="customer_id")
    .groupby("industry")
    .agg(exposure=("invoice_amount", "sum"), invoices=("invoice_id", "count"),
         default_rate=("is_default", "mean"), avg_dpd=("dpd_positive", "mean"))
    .sort_values("exposure", ascending=False)
)
fig, ax = plt.subplots(figsize=(9, 5))
scatter = ax.scatter(industry_view["exposure"] / 1e6, industry_view["default_rate"],
                     s=industry_view["invoices"] / 4, c=industry_view["avg_dpd"],
                     cmap="RdYlGn_r", edgecolor="black", linewidth=0.6, alpha=0.85)
for name, row in industry_view.iterrows():
    ax.annotate(name, (row["exposure"] / 1e6, row["default_rate"]), fontsize=8,
                xytext=(4, 4), textcoords="offset points")
ax.set_xlabel("Total invoiced exposure (millions)")
ax.set_ylabel("Invoice-level default rate")
ax.yaxis.set_major_formatter(lambda v, _: f"{v:.1%}")
ax.set_title("Industry risk-concentration map (bubble = invoice count, colour = mean DPD)")
fig.colorbar(scatter, ax=ax, label="Mean DPD")
savefig(fig, "03_industry_concentration")
plt.show()

# %% [markdown]
# ## 5 · Point-in-time framework: observation and outcome windows
#
# Everything from here on respects the cut-off. `obs` is the only frame allowed to touch
# feature engineering; `out` is the only frame allowed to touch the label.

# %%
obs = payments[payments["due_date"] <= OBSERVATION_END].copy()
outcome = payments[
    (payments["due_date"] > OBSERVATION_END) & (payments["due_date"] <= AS_OF_DATE)
].copy()

print(f"Observation invoices (due <= {OBSERVATION_END:%Y-%m-%d}) : {len(obs):,}")
print(f"Outcome invoices     (next {OUTCOME_WINDOW_MONTHS} months)        : {len(outcome):,}")
print(f"Obligors with observation history                : {obs['customer_id'].nunique():,}")
print(f"Obligors with outcome history                    : {outcome['customer_id'].nunique():,}")

# %%
# --- Label construction ---------------------------------------------------- #
# An obligor "defaults" if, during the outcome window, any invoice reached 90+ DPD
# or was written off. Obligors with no outcome invoices are churned/dormant and are
# excluded from training (they carry no observable outcome).
labels = (
    outcome.groupby("customer_id")
    .agg(
        outcome_invoices=("invoice_id", "count"),
        outcome_exposure=("invoice_amount", "sum"),
        outcome_max_dpd=("days_past_due", "max"),
        target_default=("is_default", "max"),
    )
    .reset_index()
)
print(f"Labelled obligors : {len(labels):,}")
print(f"Default rate      : {pct(labels['target_default'].mean())} "
      f"({int(labels['target_default'].sum()):,} defaulters)")

# %% [markdown]
# ## 6 · Feature engineering
#
# Thirty-plus features across six credit-risk families. Every one is computable from
# information available at the observation cut-off.
#
# | Family | Features |
# |---|---|
# | **Delinquency severity** | `avg_dpd`, `weighted_avg_dpd`, `max_dpd`, `dpd_volatility`, `avg_dpd_12m`, `worst_dpd_12m` |
# | **Payment behaviour** | `on_time_ratio`, `late_ratio`, `payment_delay_index`, `avg_days_to_pay`, `settlement_ratio` |
# | **Delinquency frequency** | `default_rate_12m`, `n_defaults_12m`, `n_late_12m`, `late_amount_share` |
# | **Exposure & leverage** | `credit_utilisation`, `peak_utilisation`, `exposure_at_cutoff`, `overdue_exposure`, `overdue_share`, `exposure_to_revenue` |
# | **Momentum / early warning** | `dpd_trend_3m_vs_12m`, `utilisation_trend`, `volume_trend`, `days_since_last_late` |
# | **Static / bureau** | `credit_score_external`, `annual_revenue`, `tenure_months`, `industry`, `size_band`, `country`, `payment_terms_days` |

# %%
def point_in_time_exposure(invoices: pd.DataFrame, as_of: pd.Timestamp) -> pd.DataFrame:
    """
    Reconstruct the open receivable balance for every obligor at an arbitrary date.

    An invoice is open at `as_of` when it was issued on or before that date and was
    either never settled or settled afterwards. This is what makes the utilisation
    feature point-in-time correct rather than a look-ahead artefact.
    """
    live = invoices[
        (invoices["invoice_date"] <= as_of)
        & (invoices["paid_date"].isna() | (invoices["paid_date"] > as_of))
    ].copy()
    live["dpd_at_asof"] = (as_of - live["due_date"]).dt.days
    live["is_overdue_at_asof"] = (live["dpd_at_asof"] > 0).astype(int)
    return (
        live.groupby("customer_id")
        .agg(
            exposure=("invoice_amount", "sum"),
            open_items=("invoice_id", "count"),
            overdue_exposure=("invoice_amount", lambda s: s[live.loc[s.index, "is_overdue_at_asof"] == 1].sum()),
            max_dpd_open=("dpd_at_asof", "max"),
        )
    )


def weighted_mean(values: pd.Series, weights: pd.Series) -> float:
    w = weights.to_numpy(dtype=float)
    v = values.to_numpy(dtype=float)
    return float(np.average(v, weights=w)) if w.sum() > 0 else float(v.mean() if len(v) else 0.0)


def build_features(obs_invoices: pd.DataFrame, customer_master: pd.DataFrame,
                   cutoff: pd.Timestamp) -> pd.DataFrame:
    """Aggregate the observation-window ledger into one row per obligor."""
    df = obs_invoices.copy()
    last_12m_start = cutoff - pd.DateOffset(months=12)
    last_3m_start = cutoff - pd.DateOffset(months=3)
    df["in_12m"] = (df["due_date"] >= last_12m_start).astype(int)
    df["in_3m"] = (df["due_date"] >= last_3m_start).astype(int)

    grp = df.groupby("customer_id")

    feats = grp.agg(
        n_invoices=("invoice_id", "count"),
        total_invoiced=("invoice_amount", "sum"),
        avg_invoice_amount=("invoice_amount", "mean"),
        max_invoice_amount=("invoice_amount", "max"),
        avg_dpd=("dpd_positive", "mean"),
        max_dpd=("dpd_positive", "max"),
        dpd_volatility=("dpd_positive", "std"),
        on_time_ratio=("is_on_time", "mean"),
        late_ratio=("is_late", "mean"),
        default_ratio_all=("is_default", "mean"),
        payment_delay_index=("payment_delay_index", "mean"),
        settlement_ratio=("is_settled", "mean"),
        first_invoice=("invoice_date", "min"),
        last_invoice=("invoice_date", "max"),
    )

    # Amount-weighted DPD: a EUR 500k invoice 40 days late is not the same event as a
    # EUR 500 invoice 40 days late. This is the measure credit committees actually use.
    feats["weighted_avg_dpd"] = grp.apply(
        lambda g: weighted_mean(g["dpd_positive"], g["invoice_amount"]), include_groups=False
    )
    feats["late_amount_share"] = grp.apply(
        lambda g: g.loc[g["is_late"] == 1, "invoice_amount"].sum() / max(g["invoice_amount"].sum(), 1.0),
        include_groups=False,
    )

    # Time to settle (settled invoices only).
    settled = df[df["is_settled"] == 1].copy()
    settled["days_to_pay"] = (settled["paid_date"] - settled["invoice_date"]).dt.days
    feats["avg_days_to_pay"] = settled.groupby("customer_id")["days_to_pay"].mean()

    # --- Rolling 12-month behaviour --------------------------------------- #
    last12 = df[df["in_12m"] == 1]
    f12 = last12.groupby("customer_id").agg(
        n_invoices_12m=("invoice_id", "count"),
        invoiced_12m=("invoice_amount", "sum"),
        avg_dpd_12m=("dpd_positive", "mean"),
        worst_dpd_12m=("dpd_positive", "max"),
        n_late_12m=("is_late", "sum"),
        n_defaults_12m=("is_default", "sum"),
        default_rate_12m=("is_default", "mean"),
        late_ratio_12m=("is_late", "mean"),
    )
    feats = feats.join(f12, how="left")

    # --- Momentum: recent behaviour versus the longer-run baseline --------- #
    f3 = last12[last12["in_3m"] == 1].groupby("customer_id").agg(
        avg_dpd_3m=("dpd_positive", "mean"),
        n_invoices_3m=("invoice_id", "count"),
        invoiced_3m=("invoice_amount", "sum"),
    )
    feats = feats.join(f3, how="left")
    feats["dpd_trend_3m_vs_12m"] = feats["avg_dpd_3m"].fillna(0) - feats["avg_dpd_12m"].fillna(0)
    feats["volume_trend"] = (
        (feats["invoiced_3m"].fillna(0) * 4.0) / feats["invoiced_12m"].replace(0, np.nan)
    ).fillna(1.0)

    # Recency of the last delinquency — a strong early-warning signal.
    last_late = df[df["is_late"] == 1].groupby("customer_id")["due_date"].max()
    feats["days_since_last_late"] = (cutoff - last_late).dt.days
    feats["days_since_last_late"] = feats["days_since_last_late"].fillna(9_999)

    # --- Point-in-time exposure and utilisation ---------------------------- #
    pit_now = point_in_time_exposure(obs_invoices, cutoff)
    pit_prev = point_in_time_exposure(obs_invoices, cutoff - pd.DateOffset(months=3))
    feats = feats.join(pit_now, how="left").join(
        pit_prev[["exposure"]].rename(columns={"exposure": "exposure_prev_3m"}), how="left"
    )
    for col in ["exposure", "overdue_exposure", "open_items", "exposure_prev_3m"]:
        feats[col] = feats[col].fillna(0.0)
    feats["max_dpd_open"] = feats["max_dpd_open"].fillna(0.0)

    # Peak utilisation over the last 12 months, sampled month-end.
    month_ends = pd.date_range(end=cutoff, periods=12, freq="ME")
    monthly_exposure = pd.concat(
        [point_in_time_exposure(obs_invoices, d)[["exposure"]].rename(columns={"exposure": d.strftime("%Y-%m")})
         for d in month_ends],
        axis=1,
    )
    feats["peak_exposure_12m"] = monthly_exposure.max(axis=1)
    feats["peak_exposure_12m"] = feats["peak_exposure_12m"].fillna(feats["exposure"])

    # --- Join the customer master and finish the ratio features ------------ #
    feats = feats.reset_index().merge(customer_master, on="customer_id", how="left")

    feats["credit_utilisation"] = feats["exposure"] / feats["credit_limit"]
    feats["peak_utilisation"] = feats["peak_exposure_12m"] / feats["credit_limit"]
    feats["utilisation_trend"] = (
        (feats["exposure"] - feats["exposure_prev_3m"]) / feats["credit_limit"]
    )
    feats["overdue_share"] = feats["overdue_exposure"] / feats["exposure"].replace(0, np.nan)
    feats["exposure_to_revenue"] = feats["exposure"] / feats["annual_revenue"].replace(0, np.nan)
    feats["limit_to_revenue"] = feats["credit_limit"] / feats["annual_revenue"].replace(0, np.nan)
    feats["tenure_months"] = (
        (cutoff - feats["account_created_date"]).dt.days / 30.44
    ).clip(lower=0)
    feats["invoices_per_month"] = feats["n_invoices"] / feats["tenure_months"].clip(lower=1)
    feats["log_revenue"] = np.log1p(feats["annual_revenue"])
    feats["log_exposure"] = np.log1p(feats["exposure"])

    # Sensible zero-fills: absence of an event is information, not missingness.
    zero_fill = ["dpd_volatility", "avg_dpd_12m", "worst_dpd_12m", "n_late_12m", "n_defaults_12m",
                 "default_rate_12m", "late_ratio_12m", "n_invoices_12m", "invoiced_12m",
                 "avg_dpd_3m", "n_invoices_3m", "invoiced_3m", "overdue_share"]
    for col in zero_fill:
        feats[col] = feats[col].fillna(0.0)
    feats["avg_days_to_pay"] = feats["avg_days_to_pay"].fillna(feats["avg_days_to_pay"].median())

    feats = feats.replace([np.inf, -np.inf], np.nan)
    return feats


features = build_features(obs, customers, OBSERVATION_END)
print(f"Feature matrix: {features.shape[0]:,} obligors x {features.shape[1]} columns")
features.head()

# %%
# --- Assemble the modelling table ------------------------------------------ #
model_df = features.merge(labels, on="customer_id", how="inner")
before = len(model_df)
model_df = model_df[model_df["n_invoices"] >= MIN_INVOICES_FOR_SCORING].reset_index(drop=True)

print(f"Obligors with features + outcome : {before:,}")
print(f"After thin-file exclusion (>= {MIN_INVOICES_FOR_SCORING} obs invoices): {len(model_df):,}")
print(f"Target default rate              : {pct(model_df['target_default'].mean())} "
      f"({int(model_df['target_default'].sum()):,} events)")

# %%
# Univariate signal check: does each feature separate defaulters from non-defaulters?
CANDIDATE_NUMERIC = [
    "avg_dpd", "weighted_avg_dpd", "max_dpd", "dpd_volatility", "avg_dpd_12m", "worst_dpd_12m",
    "on_time_ratio", "late_ratio", "late_ratio_12m", "payment_delay_index", "avg_days_to_pay",
    "settlement_ratio", "late_amount_share", "default_rate_12m", "n_defaults_12m", "n_late_12m",
    "credit_utilisation", "peak_utilisation", "utilisation_trend", "overdue_share",
    "exposure_to_revenue", "limit_to_revenue", "log_exposure", "log_revenue",
    "dpd_trend_3m_vs_12m", "volume_trend", "days_since_last_late", "credit_score_external",
    "tenure_months", "invoices_per_month", "n_invoices", "payment_terms_days",
    "score_is_imputed", "limit_is_imputed",
]
CANDIDATE_CATEGORICAL = ["industry", "size_band", "country"]

signal = []
for col in CANDIDATE_NUMERIC:
    s = model_df[col].astype(float)
    if s.nunique() < 2:
        continue
    try:
        auc = roc_auc_score(model_df["target_default"], s)
    except ValueError:
        continue
    signal.append({
        "feature": col,
        "univariate_auc": max(auc, 1 - auc),
        "direction": "+" if auc >= 0.5 else "-",
        "mean_good": s[model_df["target_default"] == 0].mean(),
        "mean_bad": s[model_df["target_default"] == 1].mean(),
    })
signal_df = pd.DataFrame(signal).sort_values("univariate_auc", ascending=False).reset_index(drop=True)
signal_df.head(15)

# %%
fig, ax = plt.subplots(figsize=(9, 7))
top = signal_df.head(18).iloc[::-1]
ax.barh(top["feature"], top["univariate_auc"] - 0.5, color=sns.color_palette("viridis", len(top)))
ax.axvline(0, color="black", lw=1)
ax.set_xlabel("Univariate AUC − 0.5 (discriminatory power)")
ax.set_title("Single-feature separation of 12-month defaulters")
savefig(fig, "04_univariate_signal")
plt.show()

# %%
# Correlation structure — flag redundancy before it destabilises the linear model.
corr = model_df[signal_df["feature"].head(16).tolist()].corr(numeric_only=True)
fig, ax = plt.subplots(figsize=(10, 8))
sns.heatmap(corr, cmap="RdBu_r", center=0, annot=False, square=True, cbar_kws={"shrink": 0.8}, ax=ax)
ax.set_title("Correlation matrix of the strongest features")
savefig(fig, "05_feature_correlation")
plt.show()

high_corr = (
    corr.where(np.triu(np.ones(corr.shape), k=1).astype(bool))
    .stack().rename("corr").reset_index()
    .query("abs(corr) > 0.85")
    .sort_values("corr", key=abs, ascending=False)
)
print("Feature pairs with |rho| > 0.85 (candidates for pruning):")
high_corr

# %% [markdown]
# ## 7 · Model development
#
# Three candidates, all inside a leakage-safe `Pipeline` so that imputation and scaling
# are re-fitted on every cross-validation fold:
#
# * **Logistic Regression** — the regulatory benchmark: monotone, explainable, auditable.
# * **Random Forest** — captures the interactions (utilisation × DPD trend) a linear model misses.
# * **Gradient Boosting** — the accuracy ceiling for tabular credit data of this size.

# %%
FEATURES_NUMERIC = [c for c in CANDIDATE_NUMERIC if c in model_df.columns]
FEATURES_CATEGORICAL = [c for c in CANDIDATE_CATEGORICAL if c in model_df.columns]

X = model_df[FEATURES_NUMERIC + FEATURES_CATEGORICAL].copy()
y = model_df["target_default"].astype(int).copy()

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=TEST_SIZE, stratify=y, random_state=RANDOM_STATE
)
print(f"Train: {X_train.shape[0]:,} rows | default rate {pct(y_train.mean())}")
print(f"Test : {X_test.shape[0]:,} rows | default rate {pct(y_test.mean())}")

preprocessor = ColumnTransformer(
    transformers=[
        ("numeric", Pipeline([
            ("impute", SimpleImputer(strategy="median")),
            ("scale", StandardScaler()),
        ]), FEATURES_NUMERIC),
        ("categorical", Pipeline([
            ("impute", SimpleImputer(strategy="most_frequent")),
            ("encode", OneHotEncoder(handle_unknown="ignore", min_frequency=15, sparse_output=False)),
        ]), FEATURES_CATEGORICAL),
    ],
    remainder="drop",
    verbose_feature_names_out=False,
)

candidates = {
    "Logistic Regression": LogisticRegression(
        C=0.5, max_iter=2_000, class_weight="balanced", solver="liblinear", random_state=RANDOM_STATE
    ),
    # No class weighting on the tree ensembles: re-weighting inflates predicted
    # probabilities, and this pipeline needs a *calibrated* PD for the ECL calculation.
    # Class imbalance is handled at the decision threshold instead (section 8.1).
    "Random Forest": RandomForestClassifier(
        n_estimators=500, max_depth=8, min_samples_leaf=12, max_features="sqrt",
        n_jobs=-1, random_state=RANDOM_STATE
    ),
    "Gradient Boosting": GradientBoostingClassifier(
        n_estimators=250, learning_rate=0.05, max_depth=3, subsample=0.85, random_state=RANDOM_STATE
    ),
}

cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
cv_results = []
fitted = {}

for name, estimator in candidates.items():
    pipe = Pipeline([("prep", preprocessor), ("model", estimator)])
    scores = cross_val_score(pipe, X_train, y_train, cv=cv, scoring="roc_auc", n_jobs=-1)
    pipe.fit(X_train, y_train)
    test_proba = pipe.predict_proba(X_test)[:, 1]
    fitted[name] = pipe
    cv_results.append({
        "model": name,
        "cv_auc_mean": scores.mean(),
        "cv_auc_std": scores.std(),
        "test_auc": roc_auc_score(y_test, test_proba),
        "test_pr_auc": average_precision_score(y_test, test_proba),
        "test_brier": brier_score_loss(y_test, test_proba),
    })
    print(f"{name:<22} CV AUC = {scores.mean():.4f} (+/- {scores.std():.4f})  "
          f"Test AUC = {roc_auc_score(y_test, test_proba):.4f}")

leaderboard = pd.DataFrame(cv_results).sort_values("cv_auc_mean", ascending=False).reset_index(drop=True)
leaderboard

# %%
BEST_MODEL_NAME = leaderboard.loc[0, "model"]
best_pipeline = fitted[BEST_MODEL_NAME]
print(f"Champion model (by cross-validated AUC): {BEST_MODEL_NAME}")

# %% [markdown]
# ### 7.1 Probability calibration
#
# AUC only cares about *ranking*. The ECL calculation multiplies the probability by real
# money, so the PD has to be **calibrated**: if the model says 20%, roughly 20 out of 100
# such obligors must actually default. Tree ensembles are systematically over-confident
# at the extremes, so the champion is wrapped in a Platt (sigmoid) calibrator fitted by
# internal cross-validation on the training set only.
#
# Sigmoid rather than isotonic is deliberate — with ~500 training rows and ~60 events,
# isotonic regression would over-fit the calibration curve itself.

# %%
scoring_model = CalibratedClassifierCV(clone(best_pipeline), method="sigmoid", cv=cv)
scoring_model.fit(X_train, y_train)

proba_uncal = best_pipeline.predict_proba(X_test)[:, 1]
y_proba = scoring_model.predict_proba(X_test)[:, 1]

print(f"Brier score  uncalibrated : {brier_score_loss(y_test, proba_uncal):.4f}")
print(f"Brier score  calibrated   : {brier_score_loss(y_test, y_proba):.4f}")
print(f"ROC-AUC      uncalibrated : {roc_auc_score(y_test, proba_uncal):.4f}")
print(f"ROC-AUC      calibrated   : {roc_auc_score(y_test, y_proba):.4f}")
print(f"Mean predicted PD vs observed default rate: "
      f"{y_proba.mean():.4f} vs {y_test.mean():.4f}")

fig, ax = plt.subplots(figsize=(6, 5))
for label, probs in [("Uncalibrated", proba_uncal), ("Calibrated (Platt)", y_proba)]:
    frac_pos, mean_pred = calibration_curve(y_test, probs, n_bins=6, strategy="quantile")
    ax.plot(mean_pred, frac_pos, marker="o", ms=5, label=label)
ax.plot([0, 1], [0, 1], "k--", lw=1, label="Perfectly calibrated")
ax.set_xlabel("Mean predicted probability")
ax.set_ylabel("Observed default frequency")
ax.set_title("Reliability diagram (test set)")
ax.legend(fontsize=9)
savefig(fig, "11_calibration_curve")
plt.show()

# %% [markdown]
# ## 8 · Evaluation
#
# ### 8.1 Threshold selection driven by economics, not by 0.5
#
# The default 0.5 cut-off is arbitrary and almost always wrong for credit. Missing a
# defaulter costs the receivable times loss-given-default; wrongly flagging a healthy
# obligor costs a review and some commercial friction. The cut-off below minimises
# expected cost under that asymmetry.

# %%
COST_FALSE_NEGATIVE = 10.0   # relative cost of missing a real default
COST_FALSE_POSITIVE = 1.0    # relative cost of an unnecessary credit review

thresholds = np.linspace(0.02, 0.90, 89)
cost_curve = []
for t in thresholds:
    pred = (y_proba >= t).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_test, pred, labels=[0, 1]).ravel()
    cost_curve.append({
        "threshold": t,
        "expected_cost": fn * COST_FALSE_NEGATIVE + fp * COST_FALSE_POSITIVE,
        "precision": precision_score(y_test, pred, zero_division=0),
        "recall": recall_score(y_test, pred, zero_division=0),
        "f1": f1_score(y_test, pred, zero_division=0),
        "flag_rate": pred.mean(),
    })
cost_df = pd.DataFrame(cost_curve)
OPTIMAL_THRESHOLD = float(cost_df.loc[cost_df["expected_cost"].idxmin(), "threshold"])
print(f"Cost-optimal threshold: {OPTIMAL_THRESHOLD:.3f} "
      f"(FN:FP cost ratio {COST_FALSE_NEGATIVE:.0f}:{COST_FALSE_POSITIVE:.0f})")
cost_df.loc[cost_df["expected_cost"].idxmin()]

# %%
y_pred = (y_proba >= OPTIMAL_THRESHOLD).astype(int)

print("CLASSIFICATION REPORT (test set, cost-optimal threshold)")
print("=" * 62)
print(classification_report(y_test, y_pred, target_names=["Performing", "Default"], digits=3))

fpr, tpr, roc_thresholds = roc_curve(y_test, y_proba)
ks_statistic = float(np.max(tpr - fpr))
gini = 2 * roc_auc_score(y_test, y_proba) - 1

metrics = {
    "model": BEST_MODEL_NAME,
    "n_train": int(len(X_train)),
    "n_test": int(len(X_test)),
    "n_features": int(len(FEATURES_NUMERIC) + len(FEATURES_CATEGORICAL)),
    "base_default_rate": float(y.mean()),
    "cv_auc_mean": float(leaderboard.loc[0, "cv_auc_mean"]),
    "cv_auc_std": float(leaderboard.loc[0, "cv_auc_std"]),
    "roc_auc": float(roc_auc_score(y_test, y_proba)),
    "pr_auc": float(average_precision_score(y_test, y_proba)),
    "gini": float(gini),
    "ks_statistic": ks_statistic,
    "brier_score": float(brier_score_loss(y_test, y_proba)),
    "brier_score_uncalibrated": float(brier_score_loss(y_test, proba_uncal)),
    "threshold": OPTIMAL_THRESHOLD,
    "accuracy": float(accuracy_score(y_test, y_pred)),
    "precision": float(precision_score(y_test, y_pred, zero_division=0)),
    "recall": float(recall_score(y_test, y_pred, zero_division=0)),
    "f1": float(f1_score(y_test, y_pred, zero_division=0)),
}
for k, v in metrics.items():
    print(f"{k:<20}: {v}" if not isinstance(v, float) else f"{k:<20}: {v:.4f}")

# %%
fig, axes = plt.subplots(1, 3, figsize=(16, 4.6))

# Confusion matrix
ConfusionMatrixDisplay.from_predictions(
    y_test, y_pred, display_labels=["Performing", "Default"], cmap="Blues",
    colorbar=False, ax=axes[0]
)
axes[0].set_title(f"Confusion matrix @ p >= {OPTIMAL_THRESHOLD:.2f}")

# ROC curve
axes[1].plot(fpr, tpr, lw=2, label=f"{BEST_MODEL_NAME} (AUC = {metrics['roc_auc']:.3f})")
axes[1].plot([0, 1], [0, 1], "k--", lw=1, label="Random")
ks_idx = int(np.argmax(tpr - fpr))
axes[1].vlines(fpr[ks_idx], fpr[ks_idx], tpr[ks_idx], color="crimson", lw=2,
               label=f"KS = {ks_statistic:.3f}")
axes[1].set_xlabel("False positive rate")
axes[1].set_ylabel("True positive rate")
axes[1].set_title("ROC curve")
axes[1].legend(loc="lower right", fontsize=9)

# Precision-recall curve
prec, rec, _ = precision_recall_curve(y_test, y_proba)
axes[2].plot(rec, prec, lw=2, label=f"PR-AUC = {metrics['pr_auc']:.3f}")
axes[2].axhline(y_test.mean(), color="grey", ls="--", lw=1, label=f"Base rate = {y_test.mean():.3f}")
axes[2].set_xlabel("Recall")
axes[2].set_ylabel("Precision")
axes[2].set_title("Precision-recall curve")
axes[2].legend(loc="upper right", fontsize=9)

savefig(fig, "06_model_evaluation")
plt.show()

# %%
# --- Model comparison chart ------------------------------------------------ #
fig, ax = plt.subplots(figsize=(8, 4))
xpos = np.arange(len(leaderboard))
ax.bar(xpos - 0.2, leaderboard["cv_auc_mean"], width=0.4, yerr=leaderboard["cv_auc_std"],
       capsize=4, label="5-fold CV AUC (train)")
ax.bar(xpos + 0.2, leaderboard["test_auc"], width=0.4, label="Hold-out AUC (test)")
ax.set_xticks(xpos, leaderboard["model"], fontsize=9)
ax.set_ylim(0.5, 1.0)
ax.set_ylabel("ROC-AUC")
ax.set_title("Model leaderboard")
ax.legend()
savefig(fig, "07_model_leaderboard")
plt.show()

# %%
# --- Feature importance ---------------------------------------------------- #
feature_names = best_pipeline.named_steps["prep"].get_feature_names_out()
estimator = best_pipeline.named_steps["model"]

if hasattr(estimator, "feature_importances_"):
    native = pd.Series(estimator.feature_importances_, index=feature_names)
    native_label = "Impurity-based importance"
else:
    native = pd.Series(np.abs(estimator.coef_[0]), index=feature_names)
    native_label = "|Standardised coefficient|"

perm = permutation_importance(
    best_pipeline, X_test, y_test, n_repeats=15, random_state=RANDOM_STATE,
    scoring="roc_auc", n_jobs=-1
)
perm_series = pd.Series(perm.importances_mean, index=X_test.columns)

importance = (
    native.sort_values(ascending=False).head(20).rename("native_importance").to_frame()
    .assign(rank=lambda d: np.arange(1, len(d) + 1))
)
print(f"Top drivers — {native_label}")
importance.head(15)

# %%
fig, axes = plt.subplots(1, 2, figsize=(15, 6))
top_native = native.sort_values(ascending=False).head(15).iloc[::-1]
axes[0].barh(top_native.index, top_native.values, color=sns.color_palette("crest", len(top_native)))
axes[0].set_title(f"{BEST_MODEL_NAME}: {native_label}")

top_perm = perm_series.sort_values(ascending=False).head(15).iloc[::-1]
axes[1].barh(top_perm.index, top_perm.values, color=sns.color_palette("flare", len(top_perm)))
axes[1].set_title("Permutation importance (drop in test ROC-AUC)")

savefig(fig, "08_feature_importance")
plt.show()

# %%
# --- Calibration and rank-ordering (the gains / decile table) -------------- #
oof_proba = cross_val_predict(
    clone(scoring_model), X, y, cv=cv, method="predict_proba", n_jobs=-1
)[:, 1]
model_df["pd_12m"] = oof_proba

deciles = pd.qcut(model_df["pd_12m"], 10, labels=False, duplicates="drop")
gains = (
    model_df.assign(decile=9 - deciles)
    .groupby("decile")
    .agg(obligors=("customer_id", "count"),
         mean_pd=("pd_12m", "mean"),
         actual_default_rate=("target_default", "mean"),
         defaults=("target_default", "sum"),
         exposure=("exposure", "sum"))
    .sort_index()
)
gains["cum_defaults_captured"] = gains["defaults"].cumsum() / gains["defaults"].sum()
gains["lift"] = gains["actual_default_rate"] / model_df["target_default"].mean()
print("Risk decile table (decile 0 = highest predicted risk) — out-of-fold predictions")
gains

# %%
fig, axes = plt.subplots(1, 2, figsize=(14, 4.6))
axes[0].bar(gains.index, gains["actual_default_rate"], color=sns.color_palette("Reds_r", len(gains)),
            label="Actual default rate")
axes[0].plot(gains.index, gains["mean_pd"], color="navy", marker="o", ms=4, label="Predicted PD")
axes[0].set_xlabel("Risk decile (0 = riskiest)")
axes[0].set_ylabel("12-month default rate")
axes[0].yaxis.set_major_formatter(lambda v, _: f"{v:.0%}")
axes[0].set_title("Calibration & rank-ordering by decile")
axes[0].legend()

cum_pop = (np.arange(1, len(gains) + 1)) / len(gains)
axes[1].plot(cum_pop, gains["cum_defaults_captured"], marker="o", ms=4, label="Model")
axes[1].plot([0, 1], [0, 1], "k--", lw=1, label="Random")
axes[1].set_xlabel("Share of portfolio reviewed (worst-first)")
axes[1].set_ylabel("Share of defaults captured")
axes[1].xaxis.set_major_formatter(lambda v, _: f"{v:.0%}")
axes[1].yaxis.set_major_formatter(lambda v, _: f"{v:.0%}")
axes[1].set_title("Cumulative gains curve")
axes[1].legend()
savefig(fig, "09_gains_and_calibration")
plt.show()

capture_at_20 = float(gains["cum_defaults_captured"].iloc[1])
metrics["defaults_captured_in_worst_20pct"] = capture_at_20
metrics["top_decile_lift"] = float(gains["lift"].iloc[0])
print(f"Reviewing the worst 20% of the book captures {pct(capture_at_20)} of all defaults.")
print(f"Top-decile lift over the portfolio average: {gains['lift'].iloc[0]:.2f}x")

# %% [markdown]
# ## 9 · Scoring, risk banding and Expected Credit Loss
#
# The raw probability is converted into artefacts a credit manager can act on:
#
# * **Risk score (0-100)** — a scaled, intuitive number where higher = safer.
# * **Risk grade A-E** — a fixed master scale so grades are stable across refresh cycles:
#   A `PD < 4%`, B `4-8%`, C `8-15%`, D `15-30%`, E `PD >= 30%`.
# * **Expected Credit Loss** — `ECL = PD × LGD × EAD`, the IFRS 9 stage-1 shape, where EAD
#   is the obligor's current open exposure at the as-of date.

# %%
# Master scale: fixed PD cut-offs, not quantiles. Fixed bands mean a grade has the same
# meaning every refresh cycle — a quantile-based grade would silently re-rate the whole
# book whenever the portfolio mix changed.
PD_BANDS = [-0.001, 0.04, 0.08, 0.15, 0.30, 1.001]
GRADE_LABELS = ["A - Very Low", "B - Low", "C - Moderate", "D - High", "E - Severe"]

# Current (as-of-date) exposure for every obligor: the EAD used in the ECL.
current_exposure = point_in_time_exposure(payments, AS_OF_DATE).rename(
    columns={"exposure": "current_exposure", "overdue_exposure": "current_overdue_exposure",
             "open_items": "current_open_items", "max_dpd_open": "current_max_dpd"}
)

scores = model_df[[
    "customer_id", "company_name", "industry", "country", "size_band", "annual_revenue",
    "credit_limit", "credit_score_external", "payment_terms_days", "tenure_months",
    "n_invoices", "avg_dpd", "weighted_avg_dpd", "max_dpd", "on_time_ratio", "late_ratio",
    "payment_delay_index", "default_rate_12m", "credit_utilisation", "peak_utilisation",
    "overdue_share", "dpd_trend_3m_vs_12m", "days_since_last_late", "exposure",
    "overdue_exposure", "pd_12m", "target_default",
]].copy()

scores = scores.merge(current_exposure, on="customer_id", how="left")
for col in ["current_exposure", "current_overdue_exposure", "current_open_items", "current_max_dpd"]:
    scores[col] = scores[col].fillna(0.0)

scores["risk_score"] = (100 * (1 - scores["pd_12m"])).round(1)
scores["risk_grade"] = pd.cut(scores["pd_12m"], bins=PD_BANDS, labels=GRADE_LABELS)
scores["risk_segment"] = np.where(scores["pd_12m"] >= OPTIMAL_THRESHOLD, "High Risk", "Standard")
scores["lgd"] = LGD
scores["ead"] = scores["current_exposure"]
scores["expected_credit_loss"] = scores["pd_12m"] * scores["lgd"] * scores["ead"]
scores["utilisation_flag"] = (scores["credit_utilisation"] > 0.80).astype(int)
scores["watchlist_flag"] = (
    (scores["credit_utilisation"] > 0.80) & (scores["avg_dpd"] > 30)
).astype(int)
scores["recommended_limit"] = np.select(
    [scores["risk_grade"] == "E - Severe", scores["risk_grade"] == "D - High",
     scores["risk_grade"] == "C - Moderate"],
    [scores["credit_limit"] * 0.40, scores["credit_limit"] * 0.70, scores["credit_limit"] * 0.90],
    default=scores["credit_limit"] * 1.10,
).round(-3)
scores["as_of_date"] = AS_OF_DATE.date().isoformat()
scores["model_version"] = f"{BEST_MODEL_NAME.lower().replace(' ', '_')}_v1.0"

grade_summary = (
    scores.groupby("risk_grade", observed=True)
    .agg(obligors=("customer_id", "count"),
         mean_pd=("pd_12m", "mean"),
         actual_default_rate=("target_default", "mean"),
         exposure=("current_exposure", "sum"),
         ecl=("expected_credit_loss", "sum"))
    .assign(exposure_share=lambda d: d["exposure"] / d["exposure"].sum(),
            ecl_share=lambda d: d["ecl"] / d["ecl"].sum())
)
print(f"Portfolio ECL: {scores['expected_credit_loss'].sum():,.0f} on "
      f"{scores['current_exposure'].sum():,.0f} of exposure "
      f"({scores['expected_credit_loss'].sum() / max(scores['current_exposure'].sum(), 1):.2%} loss rate)")
grade_summary

# %%
fig, axes = plt.subplots(1, 2, figsize=(14, 4.8))
palette = sns.color_palette("RdYlGn_r", len(grade_summary))
axes[0].bar(grade_summary.index.astype(str), grade_summary["exposure"] / 1e6, color=palette)
axes[0].set_title("Current exposure by risk grade")
axes[0].set_ylabel("Exposure (millions)")
axes[0].tick_params(axis="x", rotation=20)

axes[1].bar(grade_summary.index.astype(str), grade_summary["ecl"] / 1e6, color=palette)
axes[1].set_title("Expected credit loss by risk grade")
axes[1].set_ylabel("ECL (millions)")
axes[1].tick_params(axis="x", rotation=20)
savefig(fig, "10_exposure_and_ecl_by_grade")
plt.show()

# %%
# The operational output: the credit watchlist a collections team works Monday morning.
watchlist = (
    scores[(scores["risk_segment"] == "High Risk") & (scores["current_exposure"] > 0)]
    .sort_values("expected_credit_loss", ascending=False)
    .loc[:, ["customer_id", "company_name", "industry", "risk_grade", "pd_12m",
             "credit_utilisation", "avg_dpd", "current_exposure", "current_overdue_exposure",
             "expected_credit_loss", "recommended_limit"]]
)
print(f"Watchlist accounts: {len(watchlist):,} | "
      f"ECL concentration: {pct(watchlist['expected_credit_loss'].sum() / scores['expected_credit_loss'].sum())}")
watchlist.head(15)

# %% [markdown]
# ## 10 · Export the Power BI star schema
#
# Power BI consumes a star schema: narrow, conformed dimensions around a single grain-
# consistent fact table. Four files are written to `data/processed/`.
#
# | File | Role | Grain |
# |---|---|---|
# | `dim_customer.csv` | Dimension | 1 row per obligor |
# | `fact_payments.csv` | Fact | 1 row per invoice |
# | `customer_risk_scores.csv` | Fact / bridge | 1 row per scored obligor |
# | `dim_date.csv` | Date dimension | 1 row per calendar day |
# | `model_metrics.json` | Governance | model card values for the dashboard header |

# %%
dim_customer = customers[[
    "customer_id", "company_name", "industry", "country", "size_band", "annual_revenue",
    "credit_limit", "credit_score_external", "payment_terms_days", "account_created_date",
    "score_is_imputed", "limit_is_imputed",
]].copy()
dim_customer["credit_score_band"] = pd.cut(
    dim_customer["credit_score_external"], [299, 500, 600, 680, 750, 851],
    labels=["300-500", "501-600", "601-680", "681-750", "751-850"]
)
dim_customer["revenue_band"] = pd.cut(
    dim_customer["annual_revenue"], [0, 1e6, 5e6, 25e6, 1e12],
    labels=["< 1M", "1M - 5M", "5M - 25M", "25M +"]
)

fact_payments = payments[[
    "invoice_id", "customer_id", "invoice_date", "due_date", "paid_date", "invoice_amount",
    "payment_terms_days", "payment_status", "days_past_due", "is_settled", "is_open",
    "is_late", "is_on_time", "is_default", "payment_delay_index", "amount_is_capped",
]].copy()
fact_payments["aging_bucket"] = np.where(
    fact_payments["is_open"] == 1,
    pd.cut(fact_payments["days_past_due"], bins=AGING_BINS, labels=AGING_LABELS,
           right=True).astype("string"),
    "Settled",
)
fact_payments["outstanding_amount"] = np.where(
    fact_payments["is_open"] == 1, fact_payments["invoice_amount"], 0.0
)
fact_payments["overdue_amount"] = np.where(
    (fact_payments["is_open"] == 1) & (fact_payments["days_past_due"] > 0),
    fact_payments["invoice_amount"], 0.0,
)

date_min = fact_payments["invoice_date"].min()
date_max = max(fact_payments["due_date"].max(), AS_OF_DATE)
dim_date = pd.DataFrame({"date": pd.date_range(date_min, date_max, freq="D")})
dim_date["date_key"] = dim_date["date"].dt.strftime("%Y%m%d").astype(int)
dim_date["year"] = dim_date["date"].dt.year
dim_date["quarter"] = "Q" + dim_date["date"].dt.quarter.astype(str)
dim_date["month"] = dim_date["date"].dt.month
dim_date["month_name"] = dim_date["date"].dt.strftime("%b")
dim_date["year_month"] = dim_date["date"].dt.strftime("%Y-%m")
dim_date["day_of_month"] = dim_date["date"].dt.day
dim_date["is_month_end"] = dim_date["date"].dt.is_month_end.astype(int)
dim_date["is_weekday"] = (dim_date["date"].dt.dayofweek < 5).astype(int)

exports = {
    "dim_customer.csv": dim_customer,
    "fact_payments.csv": fact_payments,
    "customer_risk_scores.csv": scores,
    "dim_date.csv": dim_date,
    "credit_watchlist.csv": watchlist,
    "aging_schedule.csv": aging.reset_index(),
    "risk_decile_table.csv": gains.reset_index(),
    "model_leaderboard.csv": leaderboard,
    "feature_signal.csv": signal_df,
}
for filename, frame in exports.items():
    path = PROCESSED_DIR / filename
    frame.to_csv(path, index=False)
    print(f"  {filename:<28} {frame.shape[0]:>7,} rows x {frame.shape[1]:>2} cols -> {path.relative_to(PROJECT_ROOT)}")

# %%
# Persist the champion model and its model card.
model_path = MODEL_DIR / "credit_risk_model.pkl"
joblib.dump(
    {
        "pipeline": scoring_model,            # calibrated: this is the production scorer
        "pipeline_uncalibrated": best_pipeline,
        "features_numeric": FEATURES_NUMERIC,
        "features_categorical": FEATURES_CATEGORICAL,
        "threshold": OPTIMAL_THRESHOLD,
        "as_of_date": AS_OF_DATE.date().isoformat(),
        "observation_end": OBSERVATION_END.date().isoformat(),
        "metrics": metrics,
    },
    model_path,
)

metrics.update({
    "as_of_date": AS_OF_DATE.date().isoformat(),
    "observation_end": OBSERVATION_END.date().isoformat(),
    "outcome_window_months": OUTCOME_WINDOW_MONTHS,
    "default_definition": f"{DEFAULT_DPD_THRESHOLD}+ DPD or written off within {OUTCOME_WINDOW_MONTHS} months",
    "lgd_assumption": LGD,
    "n_customers_raw": int(len(customers_raw)),
    "n_invoices_raw": int(len(payments_raw)),
    "n_invoices_clean": int(len(payments)),
    "n_scored_obligors": int(len(scores)),
    "portfolio_exposure": float(scores["current_exposure"].sum()),
    "portfolio_ecl": float(scores["expected_credit_loss"].sum()),
    "portfolio_loss_rate": float(scores["expected_credit_loss"].sum() / max(scores["current_exposure"].sum(), 1)),
    # Two distinct populations, deliberately reported separately:
    #   high_risk_accounts       -> model-driven (PD at or above the cost-optimal threshold)
    #   policy_watchlist_accounts-> rule-driven  (utilisation > 80% AND average DPD > 30)
    "high_risk_accounts": int(len(watchlist)),
    "policy_watchlist_accounts": int(scores["watchlist_flag"].sum()),
    "leaderboard": leaderboard.to_dict(orient="records"),
    "top_features": native.sort_values(ascending=False).head(10).round(4).to_dict(),
})
metrics_path = MODEL_DIR / "model_metrics.json"
metrics_path.write_text(json.dumps(metrics, indent=2, default=float))

print(f"Model  -> {model_path.relative_to(PROJECT_ROOT)}")
print(f"Metrics-> {metrics_path.relative_to(PROJECT_ROOT)}")

# %% [markdown]
# ## 11 · Executive summary
#
# The cell below prints the numbers that go straight into the README and the Power BI
# header card, so documentation can never drift from the last pipeline run.

# %%
print("=" * 74)
print("CREDIT RISK ANALYTICS — PIPELINE SUMMARY".center(74))
print("=" * 74)
print(f"As-of date                    : {AS_OF_DATE:%Y-%m-%d}")
print(f"Obligors scored               : {len(scores):,}")
print(f"Invoices processed (clean)    : {len(payments):,}")
print(f"Observed 12m default rate     : {pct(y.mean())}")
print("-" * 74)
print(f"Champion model                : {BEST_MODEL_NAME}")
print(f"Cross-validated ROC-AUC       : {metrics['cv_auc_mean']:.3f} (+/- {metrics['cv_auc_std']:.3f})")
print(f"Hold-out ROC-AUC / Gini       : {metrics['roc_auc']:.3f} / {metrics['gini']:.3f}")
print(f"KS statistic                  : {metrics['ks_statistic']:.3f}")
print(f"Recall @ cost-optimal cut-off : {pct(metrics['recall'])} (precision {pct(metrics['precision'])})")
print(f"Defaults captured in worst 20%: {pct(metrics['defaults_captured_in_worst_20pct'])}")
print(f"Top-decile lift               : {metrics['top_decile_lift']:.2f}x")
print("-" * 74)
print(f"Current portfolio exposure    : {scores['current_exposure'].sum():,.0f}")
print(f"Overdue exposure              : {scores['current_overdue_exposure'].sum():,.0f}")
print(f"Expected credit loss (12m)    : {scores['expected_credit_loss'].sum():,.0f} "
      f"({metrics['portfolio_loss_rate']:.2%} of exposure)")
print(f"High-risk accounts (model)    : {len(watchlist):,}")
print(f"Policy watchlist (rule-based) : {int(scores['watchlist_flag'].sum()):,}")
print("=" * 74)
