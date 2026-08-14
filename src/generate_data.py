"""
generate_data.py
================
Synthetic B2B trade-credit data generator for the *Credit Risk Analytics Dashboard*.

The generator produces two relational, referentially-consistent CSV extracts that
mimic the shape of a commercial Accounts Receivable / Credit Management system
(SAP FSCM, HighRadius, Esker, Serrala, Onguard, etc.):

    data/raw/customers.csv         ~1,000 obligors (the "customer master")
    data/raw/payment_history.csv   ~15,000 invoices (the "open items" ledger)

Design principles
-----------------
1. **Latent creditworthiness.** Every obligor is assigned an unobserved risk
   factor ``risk_z`` (higher = riskier). Everything observable -- the external
   bureau score, the assigned credit limit, utilisation, delinquency frequency
   and severity -- is generated *downstream* of that latent factor. A model can
   therefore recover signal, but never perfectly, which is what makes the
   downstream ML exercise realistic.

2. **Credit deterioration is dynamic.** A minority of obligors are placed on a
   deteriorating trajectory (``drift > 0``). Their delinquency behaviour worsens
   over time, so *trend* features (recent DPD vs. historical DPD) carry genuine
   forward-looking information. This is what makes an early-warning model useful
   rather than a tautology.

3. **Point-in-time correctness.** Invoices are resolved against a fixed
   ``AS_OF_DATE``. An invoice that would settle after the as-of date is left
   open, with its DPD clocked to the as-of date. This lets the downstream
   pipeline build a leakage-free observation / outcome window split.

4. **Real-world dirtiness.** A configurable share of records is deliberately
   corrupted (nulls, whitespace, duplicated invoices, mixed date formats,
   negative amounts, inconsistent casing). Phase 2 of the project has to clean
   this, exactly as a production ingestion layer would.

Usage
-----
    python src/generate_data.py                          # defaults
    python src/generate_data.py --customers 2000 --invoices 30000 --seed 7
    python src/generate_data.py --clean                  # disable dirt injection

Dependencies: pandas, numpy. ``faker`` is used for company names when available
and gracefully falls back to an internal name synthesiser when it is not.
"""

from __future__ import annotations

import argparse
import logging
import os
from dataclasses import dataclass
from datetime import date, timedelta
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd

# --------------------------------------------------------------------------- #
# Optional dependency: Faker                                                    #
# --------------------------------------------------------------------------- #
try:  # pragma: no cover - trivial import guard
    from faker import Faker

    _FAKER_AVAILABLE = True
except ImportError:  # pragma: no cover
    _FAKER_AVAILABLE = False


LOGGER = logging.getLogger("generate_data")

# --------------------------------------------------------------------------- #
# Configuration constants                                                       #
# --------------------------------------------------------------------------- #

AS_OF_DATE = date(2026, 8, 11)          # "today" for the simulated portfolio
PORTFOLIO_START = date(2022, 1, 1)      # earliest possible account opening
DEFAULT_N_CUSTOMERS = 1_000
DEFAULT_N_INVOICES = 15_000
DEFAULT_SEED = 42
DIRTY_FRACTION = 0.015                  # share of cells/rows deliberately broken
WRITE_OFF_DPD = 90                      # DPD at which an open item is a default
BALANCE_CALIBRATION = 0.42              # tunes point-in-time utilisation realism

# Industry -> (risk premium applied to latent z, revenue scale multiplier,
#              modal payment terms in days, seasonality peak month)
INDUSTRY_PROFILE: Dict[str, Tuple[float, float, int, int]] = {
    "Construction":            (0.42, 0.85, 60, 12),
    "Retail & E-commerce":     (0.30, 1.00, 30, 1),
    "Hospitality & Leisure":   (0.38, 0.70, 30, 2),
    "Transportation & Logistics": (0.20, 0.90, 45, 1),
    "Manufacturing":           (0.02, 1.35, 60, 8),
    "Wholesale & Distribution": (0.08, 1.20, 45, 7),
    "Professional Services":   (-0.15, 0.80, 30, 12),
    "Information Technology":  (-0.28, 1.10, 30, 12),
    "Healthcare & Pharma":     (-0.35, 1.25, 45, 12),
    "Energy & Utilities":      (-0.20, 1.60, 60, 12),
    "Financial Services":      (-0.40, 1.45, 30, 12),
    "Public Sector & Education": (-0.45, 1.15, 60, 9),
}

# Sampling weights so the portfolio is not uniformly spread across industries.
INDUSTRY_WEIGHTS = np.array(
    [0.09, 0.13, 0.05, 0.07, 0.12, 0.10, 0.11, 0.09, 0.07, 0.04, 0.07, 0.06]
)

# Size band -> (log-revenue mean, log-revenue sigma, invoices per year)
SIZE_BAND: Dict[str, Tuple[float, float, float]] = {
    "Micro":       (13.0, 0.45, 4.0),    # ~ EUR 0.4M revenue
    "Small":       (14.4, 0.40, 8.0),    # ~ EUR 1.8M
    "Mid-Market":  (16.0, 0.45, 16.0),   # ~ EUR 9M
    "Enterprise":  (17.9, 0.55, 30.0),   # ~ EUR 60M
}
SIZE_WEIGHTS = np.array([0.30, 0.38, 0.25, 0.07])

COUNTRIES = ["Netherlands", "Germany", "Belgium", "France", "United Kingdom",
             "Spain", "Italy", "Poland", "Sweden", "Ireland"]
COUNTRY_WEIGHTS = np.array([0.24, 0.18, 0.09, 0.11, 0.10, 0.07, 0.07, 0.05, 0.05, 0.04])

PAYMENT_TERMS_CHOICES = np.array([14, 30, 45, 60, 90])

_LEGAL_SUFFIX = ["B.V.", "GmbH", "N.V.", "Ltd.", "S.A.", "S.p.A.", "AB", "Group",
                 "Holdings", "International", "Solutions", "Partners"]
_NAME_STEM_A = ["Nord", "Vertex", "Delta", "Orion", "Helix", "Baltic", "Argent",
                "Quantum", "Meridian", "Cobalt", "Aurora", "Pinnacle", "Ember",
                "Solaris", "Granite", "Aegis", "Lumen", "Vireo", "Corvus", "Atlas"]
_NAME_STEM_B = ["Logistics", "Systems", "Industries", "Trading", "Works",
                "Technologies", "Supply", "Materials", "Networks", "Labs",
                "Foods", "Energy", "Capital", "Print", "Metals", "Textiles"]


# --------------------------------------------------------------------------- #
# Helpers                                                                       #
# --------------------------------------------------------------------------- #


@dataclass(frozen=True)
class GeneratorConfig:
    """Runtime configuration for a generation run."""

    n_customers: int = DEFAULT_N_CUSTOMERS
    n_invoices: int = DEFAULT_N_INVOICES
    seed: int = DEFAULT_SEED
    output_dir: str = os.path.join("data", "raw")
    inject_dirt: bool = True
    dirty_fraction: float = DIRTY_FRACTION


def _sigmoid(x: np.ndarray | float) -> np.ndarray | float:
    """Numerically stable logistic function."""
    return 1.0 / (1.0 + np.exp(-np.clip(x, -35, 35)))


def _build_name_factory(rng: np.random.Generator, seed: int):
    """Return a callable that yields unique, plausible company names."""
    used: set[str] = set()

    if _FAKER_AVAILABLE:
        faker = Faker(["en_GB", "nl_NL", "de_DE"])
        Faker.seed(seed)

        def _next_name() -> str:
            for _ in range(25):
                candidate = f"{faker.company()}"
                candidate = candidate.replace(",", "").strip()
                if candidate not in used:
                    used.add(candidate)
                    return candidate
            # Deterministic fallback guarantees uniqueness.
            candidate = f"{faker.company()} {len(used)}"
            used.add(candidate)
            return candidate

        return _next_name

    def _next_name_fallback() -> str:
        while True:
            candidate = (
                f"{rng.choice(_NAME_STEM_A)}{rng.choice(_NAME_STEM_B)} "
                f"{rng.choice(_LEGAL_SUFFIX)}"
            )
            if candidate not in used:
                used.add(candidate)
                return candidate

    return _next_name_fallback


def _seasonal_multiplier(month: int, peak_month: int) -> float:
    """
    Cash-flow seasonality: a mild sinusoid peaking in the industry's tight month.

    Returns a multiplier on the log-odds of paying late (0.85 - 1.15 range),
    plus a hard-coded January squeeze that every credit manager recognises.
    """
    phase = 2.0 * np.pi * ((month - peak_month) % 12) / 12.0
    base = 1.0 + 0.15 * np.cos(phase)
    january_squeeze = 0.12 if month == 1 else 0.0
    return float(base + january_squeeze)


# --------------------------------------------------------------------------- #
# Phase 1a: customer master                                                     #
# --------------------------------------------------------------------------- #


def generate_customers(cfg: GeneratorConfig, rng: np.random.Generator) -> pd.DataFrame:
    """
    Build the customer (obligor) master table.

    Latent structure
    ----------------
    ``risk_z``  ~ N(industry_premium, 1)  -- unobserved creditworthiness
    ``drift``   -- per-year deterioration in ``risk_z`` for a stressed minority
    ``credit_score_external`` = f(risk_z) + bureau noise
    ``credit_limit``          = f(revenue, score) rounded to a commercial ladder

    The returned frame contains the seven columns required by the project brief
    plus a handful of realistic master-data attributes. ``risk_z`` and ``drift``
    are *not* exported -- they exist only to drive the invoice simulation.
    """
    n = cfg.n_customers
    industries = np.array(list(INDUSTRY_PROFILE.keys()))
    industry_idx = rng.choice(len(industries), size=n, p=INDUSTRY_WEIGHTS / INDUSTRY_WEIGHTS.sum())
    industry = industries[industry_idx]

    industry_premium = np.array([INDUSTRY_PROFILE[i][0] for i in industry])
    revenue_scale = np.array([INDUSTRY_PROFILE[i][1] for i in industry])
    modal_terms = np.array([INDUSTRY_PROFILE[i][2] for i in industry])

    size_bands = np.array(list(SIZE_BAND.keys()))
    size_idx = rng.choice(len(size_bands), size=n, p=SIZE_WEIGHTS / SIZE_WEIGHTS.sum())
    size_band = size_bands[size_idx]
    log_mu = np.array([SIZE_BAND[b][0] for b in size_band])
    log_sigma = np.array([SIZE_BAND[b][1] for b in size_band])
    invoice_rate = np.array([SIZE_BAND[b][2] for b in size_band])

    # --- Latent creditworthiness ------------------------------------------- #
    risk_z = rng.normal(loc=industry_premium, scale=1.0, size=n)
    # Smaller firms are structurally more fragile.
    risk_z += np.where(size_band == "Micro", 0.35, 0.0)
    risk_z += np.where(size_band == "Small", 0.12, 0.0)
    risk_z -= np.where(size_band == "Enterprise", 0.30, 0.0)

    # ~18% of the book is on a deteriorating trajectory; ~7% is improving.
    trajectory = rng.choice([1, 0, -1], size=n, p=[0.18, 0.75, 0.07])
    drift = np.where(
        trajectory == 1, rng.uniform(0.25, 0.85, size=n),
        np.where(trajectory == -1, -rng.uniform(0.15, 0.45, size=n), 0.0),
    )

    # --- Observable attributes --------------------------------------------- #
    annual_revenue = np.exp(rng.normal(log_mu, log_sigma)) * revenue_scale
    annual_revenue = np.round(annual_revenue, -3)

    bureau_noise = rng.normal(0, 34, size=n)
    credit_score_external = np.clip(
        np.round(712 - 58.0 * risk_z + bureau_noise), 300, 850
    ).astype(int)

    # Credit limit ladder: a % of annual revenue, scaled by bureau score band.
    score_multiplier = np.interp(credit_score_external, [300, 550, 650, 750, 850],
                                 [0.25, 0.55, 0.85, 1.15, 1.40])
    raw_limit = annual_revenue * rng.uniform(0.006, 0.026, size=n) * score_multiplier
    credit_limit = np.clip(raw_limit, 5_000, 2_500_000)
    # Round to a commercially plausible ladder (nearest 5k / 25k / 100k).
    ladder = np.where(credit_limit < 100_000, 5_000,
                      np.where(credit_limit < 750_000, 25_000, 100_000))
    credit_limit = (np.round(credit_limit / ladder) * ladder).astype(int)
    credit_limit = np.maximum(credit_limit, 5_000)

    # Account opening date: older accounts skew towards the portfolio start.
    horizon_days = (AS_OF_DATE - PORTFOLIO_START).days
    tenure_frac = rng.beta(a=2.0, b=1.6, size=n)          # skewed towards older
    offset_days = np.round((1.0 - tenure_frac) * horizon_days).astype(int)
    account_created_date = np.array(
        [PORTFOLIO_START + timedelta(days=int(d)) for d in offset_days]
    )

    payment_terms = np.where(
        rng.random(n) < 0.72,
        modal_terms,
        rng.choice(PAYMENT_TERMS_CHOICES, size=n),
    ).astype(int)

    name_factory = _build_name_factory(rng, cfg.seed)
    company_name = [name_factory() for _ in range(n)]

    country = rng.choice(COUNTRIES, size=n, p=COUNTRY_WEIGHTS / COUNTRY_WEIGHTS.sum())

    customers = pd.DataFrame(
        {
            "customer_id": [f"CUST-{i:05d}" for i in range(1, n + 1)],
            "company_name": company_name,
            "industry": industry,
            "country": country,
            "size_band": size_band,
            "annual_revenue": annual_revenue.astype(np.int64),
            "credit_limit": credit_limit,
            "credit_score_external": credit_score_external,
            "payment_terms_days": payment_terms,
            "account_created_date": account_created_date,
            # Latent drivers (dropped before export).
            "_risk_z": risk_z,
            "_drift": drift,
            "_invoice_rate": invoice_rate,
        }
    )

    LOGGER.info("Generated %s customers across %s industries",
                len(customers), customers["industry"].nunique())
    return customers


# --------------------------------------------------------------------------- #
# Phase 1b: invoice / payment ledger                                            #
# --------------------------------------------------------------------------- #


def _allocate_invoice_counts(customers: pd.DataFrame, target_total: int,
                             rng: np.random.Generator) -> np.ndarray:
    """
    Allocate the target invoice count across obligors proportional to
    (tenure x size-driven invoicing frequency), with Poisson noise.
    """
    tenure_years = np.array(
        [(AS_OF_DATE - d).days / 365.25 for d in customers["account_created_date"]]
    )
    expected = np.maximum(tenure_years * customers["_invoice_rate"].to_numpy(), 1.0)
    expected *= target_total / expected.sum()
    counts = rng.poisson(expected).astype(int)
    counts = np.maximum(counts, 1)  # every obligor must have >= 1 invoice

    # Reconcile to the exact target so the extract size is deterministic.
    delta = target_total - counts.sum()
    if delta != 0:
        weights = expected / expected.sum()
        step = 1 if delta > 0 else -1
        for _ in range(abs(delta)):
            idx = rng.choice(len(counts), p=weights)
            if step < 0 and counts[idx] <= 1:
                continue
            counts[idx] += step
    return counts


def generate_payment_history(customers: pd.DataFrame, cfg: GeneratorConfig,
                             rng: np.random.Generator) -> pd.DataFrame:
    """
    Simulate the invoice ledger.

    For every invoice the generator draws:

    * an invoice date within the obligor's tenure (Uniform, i.e. a homogeneous
      Poisson arrival process conditioned on the count);
    * an amount proportional to the obligor's revenue with heavy-tailed noise;
    * a delinquency outcome from a logistic model whose log-odds are driven by
      the *time-varying* latent risk ``risk_z + drift * years_elapsed``,
      credit-line pressure, invoice size and industry seasonality;
    * a severity (days past due) from a Gamma distribution whose mean scales
      with the same latent risk.

    Point-in-time resolution
    ------------------------
    If the simulated settlement date falls after ``AS_OF_DATE`` the invoice is
    reported as *open*: ``paid_date`` is null and ``days_past_due`` is clocked to
    the as-of date. Open items at 90+ DPD are reported as ``Default``.
    """
    counts = _allocate_invoice_counts(customers, cfg.n_invoices, rng)
    records: List[dict] = []
    invoice_seq = 0

    cust_created = customers["account_created_date"].to_numpy()
    cust_id = customers["customer_id"].to_numpy()
    cust_industry = customers["industry"].to_numpy()
    cust_limit = customers["credit_limit"].to_numpy()
    cust_terms = customers["payment_terms_days"].to_numpy()
    cust_z = customers["_risk_z"].to_numpy()
    cust_drift = customers["_drift"].to_numpy()

    for i in range(len(customers)):
        n_inv = int(counts[i])
        created = cust_created[i]
        tenure_days = max((AS_OF_DATE - created).days, 30)

        # Invoice dates: uniform over tenure, extended slightly past the as-of
        # date so the ledger contains genuinely not-yet-due open items.
        offsets = np.sort(rng.integers(0, tenure_days + 20, size=n_inv))
        invoice_dates = [created + timedelta(days=int(o)) for o in offsets]

        terms = int(cust_terms[i])

        # Line pressure: how hard the obligor leans on its limit. Riskier
        # obligors run hotter utilisation, which itself predicts delinquency.
        util_pressure = float(np.clip(
            _sigmoid(0.55 * cust_z[i] + rng.normal(0, 0.5)) * 1.35, 0.05, 1.45
        ))

        # Per-invoice amount is calibrated so that the obligor's *steady-state
        # outstanding balance* equals util_pressure x credit_limit. Under Little's
        # law the average balance is (amount x invoices_per_year x terms / 365),
        # so invert that relationship to size the individual document.
        # BALANCE_CALIBRATION corrects for the fact that delinquent items linger
        # on the ledger well beyond their terms, which inflates the observed
        # point-in-time balance above the pure Little's-law estimate.
        annual_freq = max(n_inv / max(tenure_days / 365.25, 0.5), 1.0)
        base_amount = (
            BALANCE_CALIBRATION * util_pressure * float(cust_limit[i]) * 365.0
            / (annual_freq * max(terms, 14))
        )
        base_amount = max(base_amount, 250.0)
        amounts = base_amount * rng.lognormal(mean=-0.16, sigma=0.55, size=n_inv)
        amounts = np.clip(np.round(amounts, 2), 75.0, max(cust_limit[i] * 1.5, 5_000.0))

        peak_month = INDUSTRY_PROFILE[cust_industry[i]][3]

        for j in range(n_inv):
            inv_date = invoice_dates[j]
            due_date = inv_date + timedelta(days=terms)
            years_elapsed = (inv_date - created).days / 365.25

            # Time-varying latent risk (deterioration / recovery trajectory).
            z_t = cust_z[i] + cust_drift[i] * years_elapsed

            size_shock = float(np.log1p(amounts[j] / max(cust_limit[i], 1.0)))
            season = _seasonal_multiplier(inv_date.month, peak_month)

            log_odds = (
                -1.95
                + 1.05 * z_t
                + 0.85 * util_pressure
                + 0.55 * size_shock
                + 0.45 * (season - 1.0) * 6.0
                + rng.normal(0, 0.35)
            )
            p_late = float(_sigmoid(log_odds))

            if rng.random() < p_late:
                # Severity: Gamma mean grows with latent risk.
                shape = 1.5
                scale = 3.5 + 6.0 * max(z_t + 1.2, 0.15)
                dpd_target = int(np.clip(round(rng.gamma(shape, scale)), 1, 400))
                # Chronic non-payers roll into write-off territory.
                if z_t > 0.9 and rng.random() < 0.16:
                    dpd_target = int(np.clip(dpd_target + rng.integers(60, 220), 1, 540))
                settle_date = due_date + timedelta(days=dpd_target)
                would_write_off = dpd_target >= WRITE_OFF_DPD and rng.random() < 0.45
            else:
                early_days = int(np.clip(round(rng.gamma(1.6, 4.0)), 0, terms))
                dpd_target = -early_days
                settle_date = due_date - timedelta(days=early_days)
                would_write_off = False

            # ---- Point-in-time resolution against the as-of date ---------- #
            if would_write_off or settle_date > AS_OF_DATE:
                paid_date = None
                observed_dpd = (AS_OF_DATE - due_date).days
                if observed_dpd < 0:
                    status, observed_dpd = "Open", 0
                elif observed_dpd >= WRITE_OFF_DPD:
                    status = "Default"
                elif observed_dpd > 0:
                    status = "Late"
                else:
                    status = "Open"
            else:
                paid_date = settle_date
                observed_dpd = (settle_date - due_date).days
                status = "Late" if observed_dpd > 0 else "Paid"
                if observed_dpd >= WRITE_OFF_DPD:
                    status = "Default"

            invoice_seq += 1
            records.append(
                {
                    "invoice_id": f"INV-{invoice_seq:07d}",
                    "customer_id": cust_id[i],
                    "invoice_date": inv_date,
                    "invoice_amount": float(amounts[j]),
                    "payment_terms_days": terms,
                    "due_date": due_date,
                    "paid_date": paid_date,
                    "payment_status": status,
                    "days_past_due": int(observed_dpd),
                }
            )

    payments = pd.DataFrame.from_records(records)
    payments = payments.sort_values(["invoice_date", "invoice_id"]).reset_index(drop=True)

    LOGGER.info(
        "Generated %s invoices | status mix: %s",
        len(payments),
        payments["payment_status"].value_counts(normalize=True).round(3).to_dict(),
    )
    return payments


# --------------------------------------------------------------------------- #
# Phase 1c: realistic data-quality degradation                                  #
# --------------------------------------------------------------------------- #


def inject_data_quality_issues(customers: pd.DataFrame, payments: pd.DataFrame,
                               cfg: GeneratorConfig,
                               rng: np.random.Generator) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """
    Degrade the pristine frames so the Phase 2 cleaning stage has real work.

    Injected defects
    ----------------
    * Missing ``credit_score_external`` (thin-file obligors) and ``industry``.
    * Whitespace / inconsistent casing in categorical columns.
    * Duplicated invoice rows (double-posted documents).
    * Mixed date formats in ``paid_date`` (``DD/MM/YYYY`` vs ISO).
    * Negative and zero invoice amounts (credit notes booked incorrectly).
    * Absurd outlier amounts (fat-finger keying errors).
    """
    frac = cfg.dirty_fraction
    cust = customers.copy()
    pay = payments.copy()

    # --- Customer master defects ------------------------------------------- #
    n_c = len(cust)
    thin_file = rng.choice(n_c, size=int(n_c * frac * 2.5), replace=False)
    cust.loc[cust.index[thin_file], "credit_score_external"] = np.nan

    missing_industry = rng.choice(n_c, size=max(int(n_c * frac), 1), replace=False)
    cust.loc[cust.index[missing_industry], "industry"] = None

    messy_case = rng.choice(n_c, size=int(n_c * frac * 3), replace=False)
    cust.loc[cust.index[messy_case], "industry"] = (
        cust.loc[cust.index[messy_case], "industry"].astype("string").str.upper()
    )
    messy_ws = rng.choice(n_c, size=int(n_c * frac * 3), replace=False)
    cust.loc[cust.index[messy_ws], "company_name"] = (
        "  " + cust.loc[cust.index[messy_ws], "company_name"].astype(str) + " "
    )

    zero_limit = rng.choice(n_c, size=max(int(n_c * frac * 0.6), 1), replace=False)
    cust.loc[cust.index[zero_limit], "credit_limit"] = 0  # limit never maintained

    # --- Invoice ledger defects -------------------------------------------- #
    n_p = len(pay)

    # 1. Double-posted invoices (exact duplicates, new physical rows).
    dupes = pay.sample(n=int(n_p * frac * 0.5), random_state=cfg.seed)
    pay = pd.concat([pay, dupes], ignore_index=True)

    # 2. Credit notes booked as negative / zero amounts.
    neg_idx = rng.choice(len(pay), size=int(len(pay) * frac * 0.5), replace=False)
    pay.loc[pay.index[neg_idx], "invoice_amount"] *= -1
    zero_idx = rng.choice(len(pay), size=int(len(pay) * frac * 0.2), replace=False)
    pay.loc[pay.index[zero_idx], "invoice_amount"] = 0.0

    # 3. Fat-finger keying errors (amount x1000).
    fat_idx = rng.choice(len(pay), size=max(int(len(pay) * frac * 0.15), 1), replace=False)
    pay.loc[pay.index[fat_idx], "invoice_amount"] *= 1000

    # 4. Missing DPD on a slice of settled invoices (must be recomputed).
    dpd_idx = rng.choice(len(pay), size=int(len(pay) * frac * 1.5), replace=False)
    pay["days_past_due"] = pay["days_past_due"].astype("float")
    pay.loc[pay.index[dpd_idx], "days_past_due"] = np.nan

    # 5. Mixed date formats in paid_date -> forces explicit parsing logic.
    pay["due_date"] = pd.to_datetime(pay["due_date"]).dt.strftime("%Y-%m-%d")
    pay["invoice_date"] = pd.to_datetime(pay["invoice_date"]).dt.strftime("%Y-%m-%d")
    paid_iso = pd.to_datetime(pay["paid_date"])
    fmt_idx = set(rng.choice(len(pay), size=int(len(pay) * frac * 4), replace=False).tolist())
    pay["paid_date"] = [
        (None if pd.isna(d) else (d.strftime("%d/%m/%Y") if k in fmt_idx else d.strftime("%Y-%m-%d")))
        for k, d in enumerate(paid_iso)
    ]

    # 6. Inconsistent status casing / trailing whitespace.
    status_idx = rng.choice(len(pay), size=int(len(pay) * frac * 3), replace=False)
    pay.loc[pay.index[status_idx], "payment_status"] = (
        pay.loc[pay.index[status_idx], "payment_status"].str.lower() + " "
    )

    pay = pay.sample(frac=1.0, random_state=cfg.seed).reset_index(drop=True)

    LOGGER.info("Injected data-quality defects (dirty_fraction=%.3f)", frac)
    return cust, pay


# --------------------------------------------------------------------------- #
# Orchestration                                                                 #
# --------------------------------------------------------------------------- #


def _print_portfolio_summary(customers: pd.DataFrame, payments: pd.DataFrame) -> None:
    """Emit a short console report so a run is self-validating."""
    settled = payments[payments["payment_status"].isin(["Paid", "Late", "Default"])]
    open_items = payments[payments["paid_date"].isna()]

    print("\n" + "=" * 72)
    print("PORTFOLIO SUMMARY (pre-degradation, point-in-time {})".format(AS_OF_DATE))
    print("=" * 72)
    print(f"Obligors                     : {len(customers):>12,}")
    print(f"Invoices                     : {len(payments):>12,}")
    print(f"Total invoiced value         : {payments['invoice_amount'].sum():>15,.0f}")
    print(f"Open (unsettled) exposure    : {open_items['invoice_amount'].sum():>15,.0f}")
    print(f"Default-status invoices      : {(payments['payment_status'] == 'Default').mean():>12.2%}")
    print(f"Late-status invoices         : {(payments['payment_status'] == 'Late').mean():>12.2%}")
    print(f"Mean DPD (settled, >0 only)  : {settled.loc[settled['days_past_due'] > 0, 'days_past_due'].mean():>12.1f}")
    print("-" * 72)
    band = pd.cut(customers["credit_score_external"],
                  bins=[299, 500, 600, 680, 750, 851],
                  labels=["300-500", "501-600", "601-680", "681-750", "751-850"])
    dpd_by_band = (
        payments.merge(customers[["customer_id"]].assign(band=band.to_numpy()),
                       on="customer_id", how="left")
        .groupby("band", observed=True)["days_past_due"].mean()
    )
    print("Mean DPD by external score band (monotonicity check):")
    for k, v in dpd_by_band.items():
        print(f"   {k:>10} : {v:>8.1f}")
    print("=" * 72 + "\n")


def generate(cfg: GeneratorConfig) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Run the full generation pipeline and write both CSV extracts."""
    rng = np.random.default_rng(cfg.seed)

    customers = generate_customers(cfg, rng)
    payments = generate_payment_history(customers, cfg, rng)

    _print_portfolio_summary(customers, payments)

    export_cols = [
        "customer_id", "company_name", "industry", "country", "size_band",
        "annual_revenue", "credit_limit", "credit_score_external",
        "payment_terms_days", "account_created_date",
    ]
    customers_out = customers[export_cols].copy()
    customers_out["account_created_date"] = pd.to_datetime(
        customers_out["account_created_date"]
    ).dt.strftime("%Y-%m-%d")

    if cfg.inject_dirt:
        customers_out, payments = inject_data_quality_issues(
            customers_out, payments, cfg, rng
        )
    else:
        payments["due_date"] = pd.to_datetime(payments["due_date"]).dt.strftime("%Y-%m-%d")
        payments["invoice_date"] = pd.to_datetime(payments["invoice_date"]).dt.strftime("%Y-%m-%d")
        payments["paid_date"] = pd.to_datetime(payments["paid_date"]).dt.strftime("%Y-%m-%d")

    payments_out = payments[[
        "invoice_id", "customer_id", "invoice_date", "invoice_amount",
        "payment_terms_days", "due_date", "paid_date", "payment_status",
        "days_past_due",
    ]]

    os.makedirs(cfg.output_dir, exist_ok=True)
    cust_path = os.path.join(cfg.output_dir, "customers.csv")
    pay_path = os.path.join(cfg.output_dir, "payment_history.csv")
    customers_out.to_csv(cust_path, index=False)
    payments_out.to_csv(pay_path, index=False)

    print(f"Wrote {len(customers_out):,} rows -> {cust_path}")
    print(f"Wrote {len(payments_out):,} rows -> {pay_path}")
    return customers_out, payments_out


def _parse_args(argv: List[str] | None = None) -> GeneratorConfig:
    parser = argparse.ArgumentParser(
        description="Generate synthetic B2B trade-credit datasets."
    )
    parser.add_argument("--customers", type=int, default=DEFAULT_N_CUSTOMERS,
                        help="Number of obligors to generate (default: 1000).")
    parser.add_argument("--invoices", type=int, default=DEFAULT_N_INVOICES,
                        help="Number of invoices to generate (default: 15000).")
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED,
                        help="Random seed for full reproducibility (default: 42).")
    parser.add_argument("--output-dir", type=str, default=os.path.join("data", "raw"),
                        help="Directory for the CSV extracts (default: data/raw).")
    parser.add_argument("--clean", action="store_true",
                        help="Disable data-quality defect injection.")
    parser.add_argument("--dirty-fraction", type=float, default=DIRTY_FRACTION,
                        help="Share of records to degrade (default: 0.015).")
    args = parser.parse_args(argv)

    return GeneratorConfig(
        n_customers=args.customers,
        n_invoices=args.invoices,
        seed=args.seed,
        output_dir=args.output_dir,
        inject_dirt=not args.clean,
        dirty_fraction=args.dirty_fraction,
    )


def main(argv: List[str] | None = None) -> None:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)-7s | %(name)s | %(message)s",
        datefmt="%H:%M:%S",
    )
    cfg = _parse_args(argv)
    LOGGER.info("Faker available: %s", _FAKER_AVAILABLE)
    generate(cfg)


if __name__ == "__main__":
    main()
