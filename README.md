<div align="center">

# 📊 Credit Risk Analytics Dashboard

**An end-to-end B2B trade-credit risk platform — synthetic data generation, a point-in-time feature mart, a calibrated probability-of-default model, a governed SQL analytics layer, and an interactive executive dashboard.**

[![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?style=flat-square&logo=python&logoColor=white)](https://www.python.org/)
[![pandas](https://img.shields.io/badge/pandas-2.x-150458?style=flat-square&logo=pandas&logoColor=white)](https://pandas.pydata.org/)
[![scikit-learn](https://img.shields.io/badge/scikit--learn-1.7-F7931E?style=flat-square&logo=scikitlearn&logoColor=white)](https://scikit-learn.org/)
[![SQL](https://img.shields.io/badge/PostgreSQL-14%2B-4169E1?style=flat-square&logo=postgresql&logoColor=white)](https://www.postgresql.org/)
[![Power BI](https://img.shields.io/badge/Power%20BI-DAX-F2C811?style=flat-square&logo=powerbi&logoColor=black)](https://powerbi.microsoft.com/)
[![Jupyter](https://img.shields.io/badge/Jupyter-Notebook-F37626?style=flat-square&logo=jupyter&logoColor=white)](https://jupyter.org/)
[![Tests](https://img.shields.io/badge/tests-pytest-0A9EDC?style=flat-square&logo=pytest&logoColor=white)](tests/)
[![License](https://img.shields.io/badge/License-MIT-green?style=flat-square)](LICENSE)

</div>

---

## 📌 The business problem

A B2B supplier extends trade credit to roughly a thousand corporate customers. Every invoice
issued on 30-, 45- or 60-day terms is an unsecured loan. When a customer stops paying, the
supplier loses the margin on the sale *and* the cost of goods — a €500k write-off at a 10%
net margin needs €5m of replacement revenue to recover.

Most credit teams manage this with an aging report: a rear-view mirror that tells you a
customer stopped paying **after** they stopped paying. By the time an account appears in the
90+ DPD bucket, the money is already gone.

**This project answers a forward-looking question instead:**

> Which customers, who look fine today, will default in the next twelve months — and how much
> is that expected to cost us?

## 🎯 Impact summary

| Outcome | Result on this portfolio |
|---|---|
| Defaults identified before they happen | **90% recall** on a 12-month forward horizon |
| Efficiency of the credit review process | Reviewing the **worst 20%** of the book captures **67% of all defaults** |
| Concentration of risk in the top decile | **4.3× lift** over the portfolio average default rate |
| Expected credit loss quantified | **€4.1M** on **€41.0M** of scored exposure (10.0% coverage ratio) |
| Manual watchlist replaced | **141 accounts** flagged by the model — of which only **30** breach the traditional 80%-utilisation / 30-day-DPD policy rule today |
| Reconciliation between systems | **One** definition of "overdue", shared by Python, SQL and DAX |

<div align="center">

![Portfolio overview](reports/figures/01_portfolio_overview.png)

</div>

---

## 🏗️ Architecture flow

```
┌──────────────────────┐
│  PHASE 1 · GENERATE  │   src/generate_data.py
│                      │   Latent-risk simulation of 1,000 obligors and 15,000 invoices,
│  Synthetic AR data   │   with deliberate real-world defects injected
└──────────┬───────────┘
           │  data/raw/customers.csv · data/raw/payment_history.csv
           ▼
┌──────────────────────┐
│  PHASE 2 · MODEL     │   notebooks/credit_risk_pipeline.ipynb
│                      │   ① clean & standardise  ② point-in-time feature mart (37 features)
│  Python · pandas     │   ③ train LogReg / RF / GBM  ④ calibrate  ⑤ score, band, ECL
│  scikit-learn        │
└──────────┬───────────┘
           │  data/processed/*.csv · models/credit_risk_model.pkl · models/model_metrics.json
           ├──────────────────────────────┐
           ▼                              ▼
┌──────────────────────┐      ┌──────────────────────┐
│  PHASE 3 · SQL       │      │  PHASE 4 · POWER BI  │
│                      │      │                      │
│  Schema, views,      │      │  Star schema, 25 DAX │
│  aging schedule,     │      │  measures, 4 report  │
│  segmentation,       │      │  pages, RLS, theme   │
│  watchlist queries   │      │                      │
│  sql/*.sql           │      │  powerbi/*.md        │
└──────────┬───────────┘      └──────────┬───────────┘
           │                             │
           └──────────────┬──────────────┘
                          ▼
              ┌───────────────────────┐
              │  Credit committee     │
              │  Collections team     │
              │  CFO / provisioning   │
              └───────────────────────┘
```

---

## 🧠 The design decision that matters most

A default label built from the *same* invoices as the features produces a 0.99 AUC and zero
business value — the model has simply memorised "this customer is already in default."

This pipeline uses a **point-in-time observation / outcome split**:

```
 |<─────────── OBSERVATION WINDOW ───────────>|<──── OUTCOME WINDOW (12m) ────>|
 2022-01-01                          2025-08-11                        2026-08-11
          all 37 features built here            the label is observed here
```

* **Features** use only invoices with `due_date ≤ 2025-08-11`.
* **Label** = `1` if the obligor hit **90+ DPD or write-off** in the following twelve months.
* **Exposure and utilisation** are reconstructed as at the cut-off date, not read from the
  current balance — so no future information leaks backwards.

Everything the model sees was knowable on the scoring date. That is the difference between a
portfolio project and a production credit model.

---

## 📈 Model performance

Champion model: **Random Forest**, selected on 5-fold cross-validated ROC-AUC, then wrapped
in a Platt calibrator so the probability can be multiplied by money.

| Metric | Value | Reading |
|---|---|---|
| **ROC-AUC** (hold-out) | **0.854** | Strong separation; a real credit scorecard typically lands 0.75-0.85 |
| **Cross-validated AUC** | 0.864 ± 0.032 | Tight fold variance — the result is not a lucky split |
| **Gini** | 0.708 | Industry-standard restatement of AUC |
| **KS statistic** | 0.640 | Well above the 0.40 threshold treated as "usable" in credit scoring |
| **Brier score** | 0.085 | Calibrated; predicted PD ≈ observed default rate at every grade |
| **Recall @ cost-optimal cut-off** | 0.900 | 18 of 20 test-set defaults caught |
| **Precision @ same cut-off** | 0.295 | Deliberate: a missed default is priced at 10× a needless review |
| **PR-AUC** | 0.480 | vs an 11.9% base rate — a 4× improvement over random |

<div align="center">

![Model evaluation](reports/figures/06_model_evaluation.png)

</div>

### Model leaderboard

| Model | CV AUC (train) | Hold-out AUC | PR-AUC | Brier |
|---|---|---|---|---|
| **Random Forest** ⭐ | **0.864 ± 0.032** | 0.857 | 0.486 | 0.083 |
| Gradient Boosting | 0.839 ± 0.034 | 0.873 | 0.520 | 0.080 |
| Logistic Regression | 0.778 ± 0.025 | 0.858 | 0.455 | 0.139 |

*The Random Forest wins on cross-validated AUC, which is the selection criterion — the
hold-out set has only 170 rows, so its ranking is too noisy to choose on.*

### Calibration: predicted vs actual by risk grade

| Grade | Band | Obligors | Mean predicted PD | Actual default rate | Exposure | ECL |
|---|---|---|---|---|---|---|
| A – Very Low | PD < 4% | 80 | 3.8% | 1.2% | €0.9M | €0.02M |
| B – Low | 4-8% | 402 | 5.0% | 4.0% | €17.3M | €0.41M |
| C – Moderate | 8-15% | 71 | 10.7% | 14.1% | €6.1M | €0.28M |
| D – High | 15-30% | 47 | 21.7% | 27.7% | €5.6M | €0.54M |
| E – Severe | PD ≥ 30% | 80 | 52.3% | 51.2% | €11.2M | €2.86M |

Grades track observed outcomes closely across the whole range — the property that makes the
PD usable in an `ECL = PD × LGD × EAD` calculation rather than only as a ranking.

---

## 🔑 Key insights from the portfolio

1. **Behaviour beats bureau data.** The seven strongest single features are all internal
   payment-behaviour signals. Amount-weighted DPD alone separates defaulters at 0.85 AUC;
   the external bureau score manages 0.70. A supplier's own ledger knows more about its
   customers than any credit agency does.

2. **Weighting by exposure changes the answer.** Simple average DPD and amount-weighted
   average DPD disagree for roughly a fifth of obligors — the ones paying their small
   invoices promptly and sitting on the large ones. Only the weighted measure catches them.

3. **Risk is concentrated, so triage works.** The worst decile carries a 4.3× default rate and
   the worst two deciles hold two-thirds of all defaults. A team that can only review 20% of
   the book should review *that* 20%.

4. **11.7% of open receivables are already 90+ days past due** — €8.4M sitting in the bucket
   where recovery rates collapse below 20%.

5. **Volatility is a signal in its own right.** `dpd_volatility` (the standard deviation of an
   obligor's DPD) ranks in the top five features. Erratic payers default more often than
   consistently-slow payers — a customer who always pays at 45 days is manageable; one who
   swings between 5 and 90 is not.

<div align="center">

![Feature importance](reports/figures/08_feature_importance.png)

</div>

---

## 🗂️ Repository structure

```
credit-risk-analytics-dashboard/
│
├── README.md                          ← you are here
├── LICENSE                            ← MIT
├── requirements.txt                   ← pinned Python dependencies
├── Makefile                           ← one-command reproduction (make all)
├── .gitignore
│
├── data/
│   ├── raw/                           ← Phase 1 output (git-tracked: it is synthetic)
│   │   ├── customers.csv                     1,000 obligors
│   │   └── payment_history.csv              15,112 invoices, defects included
│   └── processed/                     ← Phase 2 output, Power BI ingests these
│       ├── dim_customer.csv                  customer dimension
│       ├── dim_date.csv                      calendar dimension
│       ├── fact_payments.csv                 cleaned invoice fact (14,845 rows)
│       ├── customer_risk_scores.csv          PD, grade, ECL per obligor
│       ├── credit_watchlist.csv              accounts breaching policy
│       ├── aging_schedule.csv                bucketed open balance
│       ├── risk_decile_table.csv             gains / lift table
│       ├── model_leaderboard.csv             model comparison
│       └── feature_signal.csv                univariate AUC per feature
│
├── src/
│   ├── generate_data.py               ← PHASE 1 · synthetic data generator
│   └── run_pipeline.py                ← PHASE 2 · the notebook as a runnable script
│
├── notebooks/
│   └── credit_risk_pipeline.ipynb     ← PHASE 2 · executed notebook with all outputs
│
├── sql/
│   └── schema_and_analytics.sql       ← PHASE 3 · DDL, views and analytical queries
│
├── powerbi/
│   ├── power_bi_guide.md              ← PHASE 4 · model spec, 25 DAX measures, layout
│   ├── theme.json                     ← report theme
│   └── credit_risk_dashboard.pbix     ← built by following the guide
│
├── models/
│   ├── credit_risk_model.pkl          ← calibrated champion pipeline
│   └── model_metrics.json             ← model card consumed by README and dashboard
│
├── reports/
│   └── figures/                       ← 11 charts written by the pipeline
│       ├── 01_portfolio_overview.png
│       ├── 02_delinquency_trend.png
│       ├── 03_industry_concentration.png
│       ├── 04_univariate_signal.png
│       ├── 05_feature_correlation.png
│       ├── 06_model_evaluation.png
│       ├── 07_model_leaderboard.png
│       ├── 08_feature_importance.png
│       ├── 09_gains_and_calibration.png
│       ├── 10_exposure_and_ecl_by_grade.png
│       └── 11_calibration_curve.png
│
├── docs/
│   ├── data_dictionary.md             ← every column, every derivation
│   ├── methodology.md                 ← target definition, assumptions, limitations
│   └── github_publishing_guide.md     ← how this repo was published and presented
│
└── tests/
    ├── test_data_contracts.py         ← data quality gates on raw + processed data
    └── test_sql_queries.py            ← executes every SQL query against DuckDB
```

---

## ⚡ Instructions to reproduce

### Prerequisites

* Python 3.10 or later
* ~2 minutes of runtime; no GPU, no cloud account, no external data

### Step 1 — Clone and install

```bash
git clone https://github.com/<varundandwate-24>/credit-risk-analytics-dashboard.git
cd credit-risk-analytics-dashboard

python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

### Step 2 — Generate the synthetic datasets *(Phase 1, ~5 s)*

```bash
python src/generate_data.py
```

Writes `data/raw/customers.csv` and `data/raw/payment_history.csv` and prints a portfolio
summary including a monotonicity check — mean DPD must fall as the bureau score rises.

<details>
<summary>Options</summary>

```bash
python src/generate_data.py --customers 5000 --invoices 80000 --seed 7   # bigger portfolio
python src/generate_data.py --clean                                      # skip defect injection
python src/generate_data.py --dirty-fraction 0.05                        # messier extract
```
</details>

### Step 3 — Run the pipeline *(Phase 2, ~30 s)*

Either execute the notebook:

```bash
jupyter lab notebooks/credit_risk_pipeline.ipynb        # then Run All
```

or run it headlessly:

```bash
python src/run_pipeline.py                              # identical logic, no kernel needed

# or execute the notebook in place so the committed copy carries fresh outputs:
jupyter nbconvert --to notebook --execute --inplace notebooks/credit_risk_pipeline.ipynb
```

Produces the nine CSVs in `data/processed/`, eleven figures in `reports/figures/`, the
serialised model and `models/model_metrics.json`.

### Step 4 — Load the SQL layer *(Phase 3)*

```bash
createdb credit_analytics
psql -d credit_analytics -f sql/schema_and_analytics.sql

# then load the cleaned extracts
psql -d credit_analytics -c "\copy credit.customers            FROM 'data/processed/dim_customer.csv'         CSV HEADER"
psql -d credit_analytics -c "\copy credit.payments             FROM 'data/processed/fact_payments.csv'        CSV HEADER"
psql -d credit_analytics -c "\copy credit.customer_risk_scores FROM 'data/processed/customer_risk_scores.csv' CSV HEADER"
```

No PostgreSQL instance handy? The test suite runs the entire file against an in-memory
DuckDB, which needs nothing but `pip install duckdb`.

### Step 5 — Build the dashboard *(Phase 4, ~90 min)*

Open `powerbi/power_bi_guide.md` and work through it: Power Query steps, the star schema,
all 25 DAX measures with their code, the four page layouts, the theme JSON, RLS roles and an
acceptance checklist that ties every headline number back to SQL.

### Step 6 — Verify

```bash
pytest tests/ -v
```

Thirty-three checks covering referential integrity, DPD derivation, aging-bucket
reconciliation, master-data repair, the ECL identity, risk-grade banding, calibration
sanity, leakage prevention and every SQL query in the analytics layer.

---

## 🔬 Methodology at a glance

| Decision | Choice | Why |
|---|---|---|
| Target definition | 90+ DPD or write-off within 12 months | Basel-aligned; matches how a credit policy defines default |
| Feature / label separation | Strict point-in-time split at 2025-08-11 | Prevents the leakage that inflates most portfolio models |
| Population | Obligors with ≥ 3 invoices in the observation window *and* activity in the outcome window (680 of 1,000) | Thin files cannot be scored honestly; dormant accounts have no observable outcome |
| Class imbalance | Handled at the decision threshold, not by re-weighting | Re-weighting distorts probabilities, and the ECL needs a true probability |
| Threshold | Cost-minimising at a 10:1 false-negative / false-positive ratio | 0.5 is an arbitrary default that no credit function would accept |
| Calibration | Platt scaling by internal CV | Isotonic over-fits at ~60 events; PD must be multiplied by real money |
| Scores exported | Out-of-fold predictions for the entire population | Training-set scores would be optimistically biased in the dashboard |
| Risk grades | Fixed PD master scale, not quantiles | Quantile grades silently re-rate the book whenever the mix changes |
| LGD | 45% flat | Standard unsecured trade-credit assumption; documented, not hidden |

**Known limitations** (also in `docs/methodology.md`): the data is synthetic, so the absolute
AUC reflects a simulated generative process; the hold-out set is small (170 obligors, 20
events), which is why model selection uses cross-validation; macroeconomic factors are not
modelled; and LGD is a constant rather than a second model.

---

## 🧰 Tech stack

| Layer | Tools |
|---|---|
| **Data generation** | Python · NumPy · pandas · Faker |
| **Data engineering** | pandas · explicit two-pass date parsing · winsorisation · contract assertions |
| **Feature engineering** | Point-in-time exposure reconstruction · rolling windows · trend deltas |
| **Machine learning** | scikit-learn — `Pipeline`, `ColumnTransformer`, `RandomForestClassifier`, `GradientBoostingClassifier`, `LogisticRegression`, `CalibratedClassifierCV`, `permutation_importance` |
| **Analytics layer** | PostgreSQL 14+ (views, window functions, CTEs, materialised views) · DuckDB for CI |
| **Visualisation** | Power BI (DAX, star schema, RLS, bookmarks, drill-through) · matplotlib · seaborn |
| **Quality** | pytest · data contracts · reproducible seeds |

---

## 👤 Author

**Varun Dandwate**
Credit risk analytics · data engineering · business intelligence

If you are reviewing this as part of a hiring process, `docs/methodology.md` is the fastest
route to the reasoning behind each modelling decision, and
`notebooks/credit_risk_pipeline.ipynb` renders in full on GitHub with every output intact.

## 📄 License

MIT — see [LICENSE](LICENSE). The datasets are entirely synthetic; no real customer data is
present anywhere in this repository.
