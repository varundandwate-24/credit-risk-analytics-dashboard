"""
tests/test_dashboard.py
=======================
Verifies the published web dashboard (`docs/index.html`).

The page renders entirely in the browser from a JSON payload embedded at build time,
so the failure mode that matters is not "does the CSS look right" but "does the page
show numbers that disagree with the pipeline". These tests parse the embedded payload
straight out of the HTML and reconcile every headline figure against the source data.

Run with:
    pytest tests/test_dashboard.py -v
"""

from __future__ import annotations

import json
import re
from pathlib import Path

import pandas as pd
import pytest

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DASHBOARD = PROJECT_ROOT / "docs" / "index.html"
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"
AS_OF_DATE = pd.Timestamp("2026-08-11")
TREND_MONTHS = 24


@pytest.fixture(scope="module")
def html() -> str:
    if not DASHBOARD.exists():
        pytest.skip("docs/index.html not found — run `python src/build_dashboard.py` first.")
    return DASHBOARD.read_text(encoding="utf-8")


@pytest.fixture(scope="module")
def payload(html: str) -> dict:
    match = re.search(r"const DATA = (\{.*?\});\n", html, re.DOTALL)
    assert match, "embedded data blob not found in the page"
    return json.loads(match.group(1))


@pytest.fixture(scope="module")
def fact() -> pd.DataFrame:
    return pd.read_csv(PROCESSED_DIR / "fact_payments.csv",
                       parse_dates=["invoice_date", "due_date", "paid_date"])


@pytest.fixture(scope="module")
def scores() -> pd.DataFrame:
    return pd.read_csv(PROCESSED_DIR / "customer_risk_scores.csv")


# --------------------------------------------------------------------------- #
# Page integrity                                                                #
# --------------------------------------------------------------------------- #
class TestPage:
    def test_template_placeholder_was_replaced(self, html):
        assert "__DASHBOARD_DATA__" not in html, "the data placeholder was never substituted"

    def test_page_is_self_contained_apart_from_the_chart_library(self, html):
        external = re.findall(r'(?:src|href)="(https?://[^"]+)"', html)
        assert all("cdn.jsdelivr.net" in u for u in external), \
            f"unexpected external dependency: {external}"

    def test_page_degrades_gracefully_without_the_cdn(self, html):
        assert "cdnwarn" in html, "missing the fallback notice for a failed CDN load"
        assert "typeof Chart !== 'undefined'" in html, "missing the chart-library guard"

    def test_page_states_the_data_is_synthetic(self, html):
        assert "Synthetic data" in html, "the page must disclose that the data is not real"

    def test_page_size_is_reasonable_for_github_pages(self):
        size_mb = DASHBOARD.stat().st_size / 1024 / 1024
        assert size_mb < 5, f"page is {size_mb:.1f} MB — too heavy for a fast first paint"


# --------------------------------------------------------------------------- #
# Payload structure                                                             #
# --------------------------------------------------------------------------- #
class TestPayloadStructure:
    def test_top_level_keys(self, payload):
        assert {"meta", "model", "dims", "customers", "deciles", "calibration"} <= set(payload)

    def test_every_dimension_index_resolves(self, payload):
        dims = payload["dims"]
        for c in payload["customers"]:
            assert 0 <= c["i"] < len(dims["industry"])
            assert 0 <= c["c"] < len(dims["country"])
            assert 0 <= c["s"] < len(dims["size"])
            assert 0 <= c["g"] < len(dims["grade"])
            assert len(c["a"]) == len(dims["aging"])

    def test_whole_portfolio_is_present_not_just_the_scored_slice(self, payload, scores):
        dim = pd.read_csv(PROCESSED_DIR / "dim_customer.csv")
        assert len(payload["customers"]) == len(dim), \
            "the dashboard must cover every obligor so exposure ties back to SQL"
        assert len(payload["customers"]) > len(scores)

    def test_unscored_obligors_carry_no_model_output(self, payload):
        unscored_idx = payload["dims"]["grade"].index("Not scored")
        unscored = [c for c in payload["customers"] if c["g"] == unscored_idx]
        assert unscored, "expected some obligors to be outside the scored population"
        assert all(c["pd"] is None for c in unscored), "an unscored obligor has a PD"
        assert all(c["ecl"] == 0 for c in unscored), "an unscored obligor has an ECL"

    def test_scored_obligors_all_carry_a_probability(self, payload):
        unscored_idx = payload["dims"]["grade"].index("Not scored")
        scored = [c for c in payload["customers"] if c["g"] != unscored_idx]
        assert all(isinstance(c["pd"], (int, float)) for c in scored)
        assert all(0 <= c["pd"] <= 1 for c in scored)


# --------------------------------------------------------------------------- #
# Reconciliation — the figures on the page must match the pipeline              #
# --------------------------------------------------------------------------- #
class TestReconciliation:
    def test_total_exposure_matches_the_invoice_ledger(self, payload, fact):
        page_total = sum(c["e"] for c in payload["customers"])
        source_total = fact.loc[fact["is_open"] == 1, "outstanding_amount"].sum()
        assert page_total == pytest.approx(source_total, rel=1e-4)

    def test_overdue_matches_the_invoice_ledger(self, payload, fact):
        page_total = sum(c["o"] for c in payload["customers"])
        assert page_total == pytest.approx(fact["overdue_amount"].sum(), rel=1e-4)

    def test_expected_credit_loss_matches_the_model_output(self, payload, scores):
        page_total = sum(c["ecl"] for c in payload["customers"])
        assert page_total == pytest.approx(scores["expected_credit_loss"].sum(), rel=1e-4)

    def test_aging_buckets_sum_to_each_obligors_exposure(self, payload):
        for c in payload["customers"]:
            assert sum(c["a"]) == pytest.approx(c["e"], abs=3), \
                f"aging buckets do not reconcile for {c['n']}"

    def test_watchlist_count_matches_the_model_flag(self, payload, scores):
        assert sum(c["w"] for c in payload["customers"]) == int(scores["watchlist_flag"].sum())

    def test_monthly_trend_reconciles_with_the_ledger(self, payload, fact):
        start = (AS_OF_DATE - pd.DateOffset(months=TREND_MONTHS - 1)).replace(day=1)
        window = fact[(fact["due_date"] >= start) & (fact["due_date"] <= AS_OF_DATE)]

        page_due = sum(v[0] for c in payload["customers"] for v in c["m"].values())
        page_late = sum(v[1] for c in payload["customers"] for v in c["m"].values())
        source_late = window.loc[(window["is_late"] == 1) | (window["is_default"] == 1),
                                 "invoice_amount"].sum()

        assert page_due == pytest.approx(window["invoice_amount"].sum(), rel=1e-3)
        assert page_late == pytest.approx(source_late, rel=1e-3)
        assert len(payload["dims"]["months"]) == TREND_MONTHS

    def test_model_metrics_match_the_model_card(self, payload):
        card = json.loads((PROJECT_ROOT / "models" / "model_metrics.json").read_text())
        assert payload["model"]["roc_auc"] == pytest.approx(card["roc_auc"])
        assert payload["model"]["gini"] == pytest.approx(card["gini"])
        assert payload["model"]["ks"] == pytest.approx(card["ks_statistic"])

    def test_calibration_table_covers_every_populated_grade(self, payload, scores):
        page_grades = {c["grade"] for c in payload["calibration"]}
        assert page_grades == set(scores["risk_grade"].unique())
        for row in payload["calibration"]:
            assert 0 <= row["pred"] <= 1 and 0 <= row["actual"] <= 1
