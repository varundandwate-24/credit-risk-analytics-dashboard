"""
build_dashboard.py
==================
Renders the interactive web dashboard published at ``docs/index.html``.

The page is a single self-contained HTML file: the aggregated data is embedded as a
JSON blob at build time, so it needs no server, no API and no database. Open it by
double-clicking, or serve it free from GitHub Pages. The only external request the page
makes is for the Chart.js library on a CDN, and the page degrades gracefully (numbers
still correct, charts replaced by a notice) if that request fails.

Why aggregate at build time rather than ship the raw CSVs
---------------------------------------------------------
The invoice ledger is 14,845 rows; the dashboard only ever needs per-obligor totals.
Pre-aggregating to one record per obligor (plus a sparse 24-month series) cuts the
payload by roughly 95% while keeping every visual fully filterable in the browser.

Grain of the embedded record
----------------------------
One row per obligor in the **whole** portfolio, not just the scored population, so the
exposure and aging figures reconcile with the SQL layer. Obligors the model could not
score (thin file or no outcome window) appear with grade ``Not scored`` and no PD or ECL.

Usage
-----
    python src/build_dashboard.py
    python src/build_dashboard.py --repo-url https://github.com/me/credit-risk-analytics-dashboard
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

# --------------------------------------------------------------------------- #
# Configuration                                                                 #
# --------------------------------------------------------------------------- #

AS_OF_DATE = pd.Timestamp("2026-08-11")
TREND_MONTHS = 24
CURRENCY_SYMBOL = "€"          # euro
DEFAULT_REPO_URL = "https://github.com/varundandwate/credit-risk-analytics-dashboard"

AGING_LABELS = ["Current", "1-30 DPD", "31-60 DPD", "61-90 DPD", "90+ DPD"]
GRADE_ORDER = ["A - Very Low", "B - Low", "C - Moderate", "D - High", "E - Severe", "Not scored"]
UNSCORED_LABEL = "Not scored"


def project_root(marker: str = "data/processed") -> Path:
    here = Path(__file__).resolve().parent
    for candidate in [here, *here.parents]:
        if (candidate / marker).exists():
            return candidate
    raise FileNotFoundError(
        "Could not locate the project root. Run the pipeline first:\n"
        "    python src/generate_data.py && python src/run_pipeline.py"
    )


# --------------------------------------------------------------------------- #
# Aggregation                                                                   #
# --------------------------------------------------------------------------- #


def build_customer_records(fact: pd.DataFrame, dim: pd.DataFrame,
                           scores: pd.DataFrame) -> tuple[list[dict], dict]:
    """
    Collapse the invoice ledger into one dashboard record per obligor.

    Each record carries: static attributes, point-in-time exposure and overdue balance,
    the five aging buckets, model outputs where available, and a sparse 24-month series
    of (value due, value paid late or defaulted) keyed by month index.
    """
    open_items = fact[fact["is_open"] == 1]

    # --- exposure, overdue balance and aging profile ----------------------- #
    exposure = open_items.groupby("customer_id")["outstanding_amount"].sum()
    overdue = fact.groupby("customer_id")["overdue_amount"].sum()

    aging = (
        open_items.pivot_table(index="customer_id", columns="aging_bucket",
                               values="outstanding_amount", aggfunc="sum", fill_value=0.0)
        .reindex(columns=AGING_LABELS, fill_value=0.0)
    )

    # Exposure-weighted DPD across open items: the measure a credit committee uses.
    weighted = open_items.assign(
        _w=open_items["outstanding_amount"] * open_items["days_past_due"].clip(lower=0)
    ).groupby("customer_id")[["_w", "outstanding_amount"]].sum()
    wdpd = (weighted["_w"] / weighted["outstanding_amount"].replace(0, np.nan)).fillna(0.0)

    # --- sparse monthly trend --------------------------------------------- #
    month_start = (AS_OF_DATE - pd.DateOffset(months=TREND_MONTHS - 1)).replace(day=1)
    recent = fact[(fact["due_date"] >= month_start) & (fact["due_date"] <= AS_OF_DATE)].copy()
    recent["month"] = recent["due_date"].dt.to_period("M")
    months = pd.period_range(month_start, AS_OF_DATE, freq="M")
    month_index = {p: i for i, p in enumerate(months)}
    recent["mi"] = recent["month"].map(month_index)
    recent["late_value"] = np.where(
        (recent["is_late"] == 1) | (recent["is_default"] == 1), recent["invoice_amount"], 0.0
    )
    monthly = recent.groupby(["customer_id", "mi"]).agg(
        due=("invoice_amount", "sum"), late=("late_value", "sum")
    )
    monthly_map: dict[str, dict[int, list[int]]] = {}
    for (cid, mi), row in monthly.iterrows():
        monthly_map.setdefault(cid, {})[int(mi)] = [int(round(row["due"])), int(round(row["late"]))]

    # --- assemble ---------------------------------------------------------- #
    scores_indexed = scores.set_index("customer_id")
    industries = sorted(dim["industry"].dropna().unique().tolist())
    countries = sorted(dim["country"].dropna().unique().tolist())
    sizes = ["Micro", "Small", "Mid-Market", "Enterprise"]
    sizes = [s for s in sizes if s in set(dim["size_band"])] or sorted(dim["size_band"].unique())

    idx_industry = {v: i for i, v in enumerate(industries)}
    idx_country = {v: i for i, v in enumerate(countries)}
    idx_size = {v: i for i, v in enumerate(sizes)}
    idx_grade = {v: i for i, v in enumerate(GRADE_ORDER)}

    records: list[dict] = []
    for row in dim.itertuples(index=False):
        cid = row.customer_id
        exp = float(exposure.get(cid, 0.0))
        ovd = float(overdue.get(cid, 0.0))
        bucket = aging.loc[cid].tolist() if cid in aging.index else [0.0] * 5

        if cid in scores_indexed.index:
            s = scores_indexed.loc[cid]
            grade = str(s["risk_grade"])
            pd_12m = round(float(s["pd_12m"]), 4)
            ecl = int(round(float(s["expected_credit_loss"])))
            watch = int(s["watchlist_flag"])
        else:
            grade, pd_12m, ecl, watch = UNSCORED_LABEL, None, 0, 0

        limit = float(row.credit_limit) if row.credit_limit else 0.0
        records.append({
            "n": str(row.company_name),
            "i": idx_industry.get(row.industry, 0),
            "c": idx_country.get(row.country, 0),
            "s": idx_size.get(row.size_band, 0),
            "g": idx_grade.get(grade, len(GRADE_ORDER) - 1),
            "e": int(round(exp)),
            "o": int(round(ovd)),
            "ecl": ecl,
            "pd": pd_12m,
            "u": round(exp / limit, 3) if limit > 0 else 0.0,
            "d": round(float(wdpd.get(cid, 0.0)), 1),
            "l": int(round(limit)),
            "w": watch,
            "a": [int(round(b)) for b in bucket],
            "m": monthly_map.get(cid, {}),
        })

    dims = {
        "industry": industries,
        "country": countries,
        "size": sizes,
        "grade": GRADE_ORDER,
        "aging": AGING_LABELS,
        "months": [p.strftime("%b %y") for p in months],
    }
    return records, dims


def build_payload(root: Path, repo_url: str) -> dict:
    """Assemble everything the page needs into one JSON-serialisable dictionary."""
    processed = root / "data" / "processed"
    fact = pd.read_csv(processed / "fact_payments.csv", parse_dates=["invoice_date", "due_date", "paid_date"])
    dim = pd.read_csv(processed / "dim_customer.csv")
    scores = pd.read_csv(processed / "customer_risk_scores.csv")
    deciles = pd.read_csv(processed / "risk_decile_table.csv")
    metrics = json.loads((root / "models" / "model_metrics.json").read_text())

    records, dims = build_customer_records(fact, dim, scores)

    calibration = (
        scores.groupby("risk_grade", observed=True)
        .agg(pred=("pd_12m", "mean"), actual=("target_default", "mean"), n=("customer_id", "count"))
        .reindex([g for g in GRADE_ORDER if g != UNSCORED_LABEL])
        .dropna(subset=["n"])
        .reset_index()
    )

    payload = {
        "meta": {
            "as_of_date": metrics["as_of_date"],
            "n_customers": int(len(dim)),
            "n_invoices": int(len(fact)),
            "n_scored": int(len(scores)),
            "currency_symbol": CURRENCY_SYMBOL,
            "repo_url": repo_url,
        },
        "model": {
            "version": str(scores["model_version"].iloc[0]),
            "name": metrics["model"],
            "roc_auc": float(metrics["roc_auc"]),
            "gini": float(metrics["gini"]),
            "ks": float(metrics["ks_statistic"]),
            "recall": float(metrics["recall"]),
            "precision": float(metrics["precision"]),
            "threshold": float(metrics["threshold"]),
        },
        "dims": dims,
        "customers": records,
        "deciles": [
            {"decile": int(r.decile), "pred": float(r.mean_pd), "actual": float(r.actual_default_rate)}
            for r in deciles.itertuples(index=False)
        ],
        "calibration": [
            {"grade": str(r.risk_grade), "pred": float(r.pred), "actual": float(r.actual), "n": int(r.n)}
            for r in calibration.itertuples(index=False)
        ],
    }
    return payload


# --------------------------------------------------------------------------- #
# Rendering                                                                     #
# --------------------------------------------------------------------------- #


def render(root: Path, payload: dict) -> Path:
    template_path = root / "src" / "dashboard_template.html"
    template = template_path.read_text(encoding="utf-8")
    if "__DASHBOARD_DATA__" not in template:
        raise ValueError("Template is missing the __DASHBOARD_DATA__ placeholder.")

    blob = json.dumps(payload, separators=(",", ":"), ensure_ascii=False)
    html = template.replace("__DASHBOARD_DATA__", blob)

    out_dir = root / "docs"
    out_dir.mkdir(exist_ok=True)
    out_path = out_dir / "index.html"
    out_path.write_text(html, encoding="utf-8")
    return out_path


def main() -> None:
    parser = argparse.ArgumentParser(description="Build the interactive HTML dashboard.")
    parser.add_argument("--repo-url", default=DEFAULT_REPO_URL,
                        help="Repository URL used in the page footer.")
    args = parser.parse_args()

    root = project_root()
    payload = build_payload(root, args.repo_url)
    out_path = render(root, payload)

    total_exposure = sum(c["e"] for c in payload["customers"])
    total_overdue = sum(c["o"] for c in payload["customers"])
    total_ecl = sum(c["ecl"] for c in payload["customers"])
    size_kb = out_path.stat().st_size / 1024

    print("=" * 66)
    print("DASHBOARD BUILT".center(66))
    print("=" * 66)
    print(f"Output              : {out_path.relative_to(root)}  ({size_kb:,.0f} KB)")
    print(f"Obligors embedded   : {len(payload['customers']):,}")
    print(f"Trend months        : {len(payload['dims']['months'])}")
    print(f"Total exposure      : {CURRENCY_SYMBOL}{total_exposure:,.0f}")
    print(f"Overdue             : {CURRENCY_SYMBOL}{total_overdue:,.0f} "
          f"({total_overdue / max(total_exposure, 1):.1%})")
    print(f"Expected credit loss: {CURRENCY_SYMBOL}{total_ecl:,.0f}")
    print("=" * 66)
    print("Preview locally with:  python -m http.server --directory docs 8000")
    print("                       then open http://localhost:8000")


if __name__ == "__main__":
    main()
