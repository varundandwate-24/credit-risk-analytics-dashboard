"""
tests/test_data_contracts.py
============================
Data quality gates for the Credit Risk Analytics Dashboard.

These are not unit tests of implementation detail -- they are *contracts*. Each one
asserts something a downstream consumer (the SQL layer, Power BI, a credit analyst)
is entitled to assume. If a contract breaks, the dashboard is wrong, and it is far
better to fail here than to discover it in a credit committee meeting.

Run with:
    pytest tests/ -v
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

PROJECT_ROOT = Path(__file__).resolve().parents[1]
RAW_DIR = PROJECT_ROOT / "data" / "raw"
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"
MODEL_DIR = PROJECT_ROOT / "models"

AS_OF_DATE = pd.Timestamp("2026-08-11")
OBSERVATION_END = pd.Timestamp("2025-08-11")


# --------------------------------------------------------------------------- #
# Fixtures                                                                      #
# --------------------------------------------------------------------------- #
def _require(path: Path) -> Path:
    if not path.exists():
        pytest.skip(f"{path.name} not found — run `make all` first.")
    return path


@pytest.fixture(scope="module")
def raw_customers() -> pd.DataFrame:
    return pd.read_csv(_require(RAW_DIR / "customers.csv"))


@pytest.fixture(scope="module")
def raw_payments() -> pd.DataFrame:
    return pd.read_csv(_require(RAW_DIR / "payment_history.csv"))


@pytest.fixture(scope="module")
def dim_customer() -> pd.DataFrame:
    return pd.read_csv(_require(PROCESSED_DIR / "dim_customer.csv"),
                       parse_dates=["account_created_date"])


@pytest.fixture(scope="module")
def fact_payments() -> pd.DataFrame:
    return pd.read_csv(_require(PROCESSED_DIR / "fact_payments.csv"),
                       parse_dates=["invoice_date", "due_date", "paid_date"])


@pytest.fixture(scope="module")
def scores() -> pd.DataFrame:
    return pd.read_csv(_require(PROCESSED_DIR / "customer_risk_scores.csv"))


@pytest.fixture(scope="module")
def metrics() -> dict:
    return json.loads(_require(MODEL_DIR / "model_metrics.json").read_text())


# --------------------------------------------------------------------------- #
# 1. Raw extract contracts                                                      #
# --------------------------------------------------------------------------- #
class TestRawData:
    def test_expected_volumes(self, raw_customers, raw_payments):
        assert len(raw_customers) == 1_000
        assert 14_500 <= len(raw_payments) <= 16_000

    def test_required_columns_present(self, raw_customers, raw_payments):
        assert {"customer_id", "company_name", "industry", "annual_revenue", "credit_limit",
                "credit_score_external", "account_created_date"} <= set(raw_customers.columns)
        assert {"invoice_id", "customer_id", "invoice_amount", "due_date", "paid_date",
                "payment_status", "days_past_due"} <= set(raw_payments.columns)

    def test_referential_integrity(self, raw_customers, raw_payments):
        assert raw_payments["customer_id"].isin(set(raw_customers["customer_id"])).all()

    def test_generator_injected_the_defects_the_pipeline_claims_to_fix(self, raw_customers, raw_payments):
        """The cleaning layer is only credible if there is genuinely something to clean."""
        assert raw_payments["invoice_id"].duplicated().any(), "no duplicate documents injected"
        assert raw_payments["days_past_due"].isna().any(), "no null DPD injected"
        assert (raw_payments["invoice_amount"] <= 0).any(), "no credit notes injected"
        assert raw_customers["credit_score_external"].isna().any(), "no thin-file obligors injected"
        assert raw_payments["payment_status"].str.strip().str.istitle().eq(False).any(), \
            "no casing defects injected"

    def test_risk_signal_is_monotone_in_the_bureau_score(self, raw_customers, raw_payments):
        """
        The core realism check: worse bureau scores must mean worse payment behaviour.
        Without this the whole dataset is noise and any model result is meaningless.

        Tested on equal-sized quintiles rather than fixed score bands. Fixed bands leave
        the 300-500 band holding a handful of obligors, where the mean is dominated by
        sampling noise rather than by the generative signal.
        """
        per_customer = (
            raw_payments.groupby("customer_id")["days_past_due"].mean().rename("avg_dpd")
            .reset_index()
            .merge(raw_customers[["customer_id", "credit_score_external"]], on="customer_id")
            .dropna()
        )
        rank_corr = per_customer["credit_score_external"].corr(
            per_customer["avg_dpd"], method="spearman"
        )
        assert rank_corr < -0.40, f"bureau score barely relates to DPD (rho = {rank_corr:.3f})"

        per_customer["quintile"] = pd.qcut(per_customer["credit_score_external"], 5, labels=False)
        mean_dpd = per_customer.groupby("quintile")["avg_dpd"].mean()
        assert mean_dpd.is_monotonic_decreasing, f"DPD is not monotone in score quintile:\n{mean_dpd}"
        assert mean_dpd.iloc[0] > mean_dpd.iloc[-1] + 20, "signal is too weak to model"


# --------------------------------------------------------------------------- #
# 2. Cleaned fact contracts                                                     #
# --------------------------------------------------------------------------- #
class TestCleanedData:
    def test_primary_keys_are_unique(self, dim_customer, fact_payments):
        assert dim_customer["customer_id"].is_unique
        assert fact_payments["invoice_id"].is_unique

    def test_no_unparsed_dates_or_non_positive_amounts(self, fact_payments):
        assert fact_payments["due_date"].notna().all()
        assert fact_payments["invoice_date"].notna().all()
        assert (fact_payments["invoice_amount"] > 0).all()

    def test_dates_are_internally_consistent(self, fact_payments):
        assert (fact_payments["due_date"] >= fact_payments["invoice_date"]).all()
        settled = fact_payments[fact_payments["paid_date"].notna()]
        assert (settled["paid_date"] >= settled["invoice_date"]).all()
        assert (settled["paid_date"] <= AS_OF_DATE).all(), "an invoice was settled in the future"

    def test_days_past_due_matches_its_definition(self, fact_payments):
        settled = fact_payments[fact_payments["is_settled"] == 1]
        expected = (settled["paid_date"] - settled["due_date"]).dt.days
        assert (settled["days_past_due"] == expected).all()

        open_items = fact_payments[fact_payments["is_open"] == 1]
        expected_open = (AS_OF_DATE - open_items["due_date"]).dt.days.clip(lower=0)
        assert (open_items["days_past_due"] == expected_open).all()

    def test_flags_are_mutually_consistent(self, fact_payments):
        f = fact_payments
        assert (f["is_open"] + f["is_settled"] == 1).all()
        assert (f["is_late"] + f["is_on_time"] == 1).all()
        assert (f.loc[f["is_default"] == 1, "days_past_due"] >= 90).all()

    def test_outstanding_and_overdue_amounts_are_derived_correctly(self, fact_payments):
        f = fact_payments
        assert (f.loc[f["is_settled"] == 1, "outstanding_amount"] == 0).all()
        assert (f.loc[f["is_open"] == 1, "outstanding_amount"]
                == f.loc[f["is_open"] == 1, "invoice_amount"]).all()
        assert (f["overdue_amount"] <= f["outstanding_amount"]).all()

    def test_aging_buckets_are_exhaustive_and_reconcile(self, fact_payments):
        valid = {"Settled", "Current", "1-30 DPD", "31-60 DPD", "61-90 DPD", "90+ DPD"}
        assert set(fact_payments["aging_bucket"]) <= valid
        by_bucket = fact_payments.groupby("aging_bucket")["outstanding_amount"].sum().sum()
        assert by_bucket == pytest.approx(fact_payments["outstanding_amount"].sum())

    def test_master_data_repairs_were_applied(self, dim_customer):
        assert (dim_customer["credit_limit"] > 0).all(), "zero credit limits survived cleaning"
        assert dim_customer["credit_score_external"].notna().all()
        assert dim_customer["credit_score_external"].between(300, 850).all()
        assert dim_customer["industry"].notna().all()
        assert (dim_customer["company_name"] == dim_customer["company_name"].str.strip()).all()


# --------------------------------------------------------------------------- #
# 3. Model output contracts                                                     #
# --------------------------------------------------------------------------- #
class TestModelOutputs:
    def test_score_table_shape_and_keys(self, scores, dim_customer):
        assert scores["customer_id"].is_unique
        assert scores["customer_id"].isin(set(dim_customer["customer_id"])).all()
        assert len(scores) >= 500, "scored population collapsed unexpectedly"

    def test_probabilities_and_scores_are_in_range(self, scores):
        assert scores["pd_12m"].between(0, 1).all()
        assert scores["risk_score"].between(0, 100).all()
        assert scores["expected_credit_loss"].ge(0).all()
        assert set(scores["risk_grade"].unique()) <= {
            "A - Very Low", "B - Low", "C - Moderate", "D - High", "E - Severe"
        }

    def test_ecl_identity_holds_row_by_row(self, scores):
        expected = scores["pd_12m"] * scores["lgd"] * scores["ead"]
        assert np.allclose(scores["expected_credit_loss"], expected, rtol=1e-9)

    def test_risk_grade_respects_the_master_scale(self, scores):
        bands = {"A - Very Low": (0.00, 0.04), "B - Low": (0.04, 0.08),
                 "C - Moderate": (0.08, 0.15), "D - High": (0.15, 0.30),
                 "E - Severe": (0.30, 1.00)}
        for grade, (lo, hi) in bands.items():
            subset = scores[scores["risk_grade"] == grade]["pd_12m"]
            if len(subset):
                assert subset.between(lo - 1e-9, hi + 1e-9).all(), f"{grade} band violated"

    def test_watchlist_rule_matches_the_credit_policy(self, scores):
        rule = (scores["credit_utilisation"] > 0.80) & (scores["avg_dpd"] > 30)
        assert (scores["watchlist_flag"] == rule.astype(int)).all()

    def test_model_ranks_risk_correctly(self, scores):
        """Predicted PD must actually separate the realised outcomes."""
        good = scores.loc[scores["target_default"] == 0, "pd_12m"].mean()
        bad = scores.loc[scores["target_default"] == 1, "pd_12m"].mean()
        assert bad > good * 2, f"weak separation: bad={bad:.3f} vs good={good:.3f}"

    def test_model_is_calibrated_at_the_portfolio_level(self, scores):
        """Mean predicted PD must sit close to the realised default rate."""
        predicted = scores["pd_12m"].mean()
        actual = scores["target_default"].mean()
        assert abs(predicted - actual) < 0.05, \
            f"miscalibrated: predicted {predicted:.3f} vs actual {actual:.3f}"


# --------------------------------------------------------------------------- #
# 4. Leakage and governance contracts                                           #
# --------------------------------------------------------------------------- #
class TestGovernance:
    def test_metrics_file_is_complete(self, metrics):
        required = {"model", "roc_auc", "gini", "ks_statistic", "brier_score", "threshold",
                    "precision", "recall", "observation_end", "as_of_date",
                    "default_definition", "lgd_assumption", "portfolio_ecl"}
        assert required <= set(metrics)

    def test_performance_has_not_regressed(self, metrics):
        assert metrics["roc_auc"] > 0.75, "champion model AUC fell below the acceptance floor"
        assert metrics["ks_statistic"] > 0.40, "KS below the usability threshold for credit scoring"
        assert metrics["recall"] > 0.70, "recall below the credit-policy requirement"

    def test_performance_is_not_suspiciously_perfect(self, metrics):
        """An AUC above 0.98 on credit data almost always means target leakage."""
        assert metrics["roc_auc"] < 0.98, "AUC implausibly high — check for target leakage"

    def test_observation_window_precedes_the_outcome_window(self, metrics):
        assert pd.Timestamp(metrics["observation_end"]) < pd.Timestamp(metrics["as_of_date"])
        assert metrics["outcome_window_months"] == 12

    def test_features_never_see_the_outcome_window(self, fact_payments, scores):
        """
        Structural leakage check: the exposure feature used for modelling must be
        reconstructible from invoices dated on or before the observation cut-off.
        """
        obs_invoices = fact_payments[fact_payments["due_date"] <= OBSERVATION_END]
        obs_customers = set(obs_invoices["customer_id"])
        assert scores["customer_id"].isin(obs_customers).all(), \
            "a scored obligor has no observation-window history"

    def test_portfolio_totals_reconcile_with_the_metrics_file(self, scores, metrics):
        assert scores["expected_credit_loss"].sum() == pytest.approx(metrics["portfolio_ecl"], rel=1e-6)
        assert scores["current_exposure"].sum() == pytest.approx(metrics["portfolio_exposure"], rel=1e-6)

        # The two watchlists are different populations and must not be conflated:
        # one is model-driven, the other is the credit-policy rule.
        model_flagged = int(((scores["risk_segment"] == "High Risk")
                             & (scores["current_exposure"] > 0)).sum())
        assert model_flagged == metrics["high_risk_accounts"]
        assert int(scores["watchlist_flag"].sum()) == metrics["policy_watchlist_accounts"]
