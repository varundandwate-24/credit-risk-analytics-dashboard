# Methodology

The reasoning behind each modelling decision, in the order the decisions were made. If you
are reviewing this project critically, this is the document to read.

---

## 1. What is being predicted

**Target:** the probability that a B2B obligor experiences a *default event* in the twelve
months following the scoring date.

**Default event:** any invoice reaching **90+ days past due** or being formally written off.
The 90-day convention is deliberate — it aligns with the Basel definition of default and with
how virtually every trade-credit policy defines the point at which an account is escalated.

**Unit of analysis:** the obligor, not the invoice. Credit decisions (limits, holds, payment
plans) are made at the customer level, so that is the level the model has to speak at.

---

## 2. Avoiding the leakage that invalidates most credit portfolio projects

The tempting shortcut is to aggregate every invoice a customer ever had, label the customer
as a defaulter if any of those invoices defaulted, and train. That produces an AUC around
0.99 and is worthless: the strongest feature (`max_dpd`) *is* the label.

This pipeline enforces a strict temporal split:

```
 |<─────── OBSERVATION WINDOW ───────>|<──── OUTCOME WINDOW (12m) ────>|
 2022-01-01                   2025-08-11                       2026-08-11
       features computed here            label observed here
```

* Only invoices with `due_date ≤ 2025-08-11` contribute to features.
* Only invoices with `2025-08-11 < due_date ≤ 2026-08-11` contribute to the label.
* Exposure and utilisation are **reconstructed** at the cut-off — an invoice counts as open
  only if it was issued on or before the cut-off and was still unsettled at that moment.
  Reading today's balance would leak twelve months of future information.

The resulting AUC of 0.854 is far more credible than 0.99, and it is the number that would
survive contact with a validation team.

---

## 3. Population and exclusions

| Step | Obligors remaining |
|---|---|
| Generated portfolio | 1,000 |
| Has invoice history in the observation window | 822 |
| …and has activity in the outcome window (a label can be observed) | 789 |
| …and has ≥ 3 observation invoices (thin-file rule) | **680** |

Excluded obligors are not silently dropped from the dashboard — they appear with no score and
are handled by policy rules instead. Two honest reasons for exclusion:

* **No outcome activity.** A dormant obligor has no observable outcome. Treating "no
  invoices" as "no default" would teach the model that inactivity is safety.
* **Thin file.** Behavioural features computed from one or two invoices are noise. In
  production these accounts would be scored by an application scorecard using bureau and
  firmographic data only.

---

## 4. Feature engineering principles

1. **Weight by money.** Simple average DPD lets fifty €200 invoices at 5 DPD drown out one
   €800k invoice at 120 DPD. `weighted_avg_dpd` is the amount-weighted version, and it is the
   single strongest feature in the model.
2. **Normalise by terms.** Fifteen days late on 14-day terms is a different event from
   fifteen days late on 90-day terms. `payment_delay_index` divides delay by granted terms.
3. **Measure momentum, not just level.** `dpd_trend_3m_vs_12m` compares recent behaviour to
   the longer-run baseline. A customer at 20 DPD and worsening is a different risk from a
   customer at 20 DPD and improving. Level features alone cannot tell them apart.
4. **Absence of an event is information.** A customer with no late payments gets
   `days_since_last_late = 9,999`, not a null. Imputing the median would place them in the
   middle of the population instead of at the safe end.
5. **Flag every imputation.** `score_is_imputed` and `limit_is_imputed` are model inputs. If
   thin-file obligors behave differently, the model can learn that directly.

---

## 5. Model selection

Three candidates, all wrapped in a `Pipeline` so imputation and scaling are re-fitted inside
every cross-validation fold (fitting them on the full training set before CV is a subtle,
very common leak):

| Model | Role |
|---|---|
| Logistic Regression | The regulatory benchmark — monotone, explainable, defensible to an auditor |
| Random Forest | Captures interactions (utilisation × DPD trend) that a linear model cannot |
| Gradient Boosting | The practical accuracy ceiling for tabular credit data at this size |

Selection is on **5-fold cross-validated AUC on the training set**, not hold-out AUC. With 170
hold-out rows and 20 events, hold-out AUC carries a standard error of roughly ±0.05 — choosing
on it would be choosing on noise. The Gradient Boosting model's higher hold-out AUC (0.873 vs
0.857) sits comfortably inside that noise band.

---

## 6. Class imbalance: threshold, not re-weighting

The base rate is 11.9%. Two standard responses:

* `class_weight='balanced'` — re-weights the loss function. It improves recall, but it also
  *inflates predicted probabilities*, which destroys the ECL calculation. A model that says
  "40%" when the truth is "15%" is useless for provisioning.
* **Move the decision threshold** — leaves probabilities untouched and makes the
  cost asymmetry explicit.

This project uses the second, with a cost ratio of **10:1** (missing a default costs ten times
a needless review). The cost-minimising threshold lands at **0.09**, giving 90% recall at 30%
precision. Concretely: to catch 18 of 20 defaults, the team reviews 61 accounts of which 43
turn out to be fine. For a credit team that is an obviously good trade — the alternative is
discovering the two missed defaults through a write-off.

---

## 7. Calibration

AUC only measures ranking. The ECL multiplies the probability by real money, so the PD must be
calibrated: of 100 obligors scored at 20%, roughly 20 should default.

Tree ensembles are systematically over-confident, so the champion is wrapped in
`CalibratedClassifierCV(method='sigmoid', cv=5)`, fitted on the training set only. Sigmoid
(Platt) rather than isotonic is deliberate: with ~60 training events, isotonic regression
would over-fit the calibration curve itself.

Result, by risk grade:

| Grade | Predicted PD | Actual default rate |
|---|---|---|
| A | 3.8% | 1.2% |
| B | 5.0% | 4.0% |
| C | 10.7% | 14.1% |
| D | 21.7% | 27.7% |
| E | 52.3% | 51.2% |

Slightly conservative in the middle grades, essentially exact at the top of the scale, which
is where the money is.

---

## 8. Scores published to the dashboard

Scores exported for Power BI are **out-of-fold** predictions from `cross_val_predict` across
the whole scored population. Publishing training-set predictions would make the dashboard's
own calibration chart look better than the model actually is — a self-deception that only
surfaces when the next cohort of defaults arrives.

---

## 9. Risk grades

A fixed master scale, not quantiles:

| Grade | PD band |
|---|---|
| A – Very Low | < 4% |
| B – Low | 4 – 8% |
| C – Moderate | 8 – 15% |
| D – High | 15 – 30% |
| E – Severe | ≥ 30% |

Quantile-based grades would mean that a grade silently re-rates whenever the portfolio mix
changes, and "customer moved from C to D" would no longer imply the customer got worse. Fixed
bands keep grade migration meaningful across refresh cycles.

---

## 10. Expected Credit Loss

```
ECL = PD(12m) × LGD × EAD
```

* **PD** — the calibrated model output.
* **LGD = 45%** — a standard unsecured trade-credit assumption. Flat, documented, and the
  single most obvious candidate for a follow-up model.
* **EAD** — the obligor's open balance at the as-of date, not the credit limit. For revolving
  facilities a credit-conversion factor on the undrawn portion would be added.

Portfolio result: **€4.1M expected loss on €41.0M of scored exposure** (10.0% coverage). This
is a deliberately stressed synthetic book — 21.7% of open receivables are already past due —
so the coverage ratio is far above what a healthy portfolio would show.

---

## 11. Known limitations

1. **The data is synthetic.** Model performance reflects a simulated generative process. The
   *methodology* transfers to real data; the specific AUC does not.
2. **Small hold-out set.** 170 obligors, 20 events. Cross-validation carries the weight of
   model selection for exactly this reason.
3. **No macroeconomic factors.** A real IFRS 9 ECL requires forward-looking macro scenarios
   (GDP, sector indices) and probability-weighted outcomes. This is a stage-1 point estimate.
4. **LGD is a constant.** Recovery rates vary by sector, seniority and collections capability.
5. **One scoring date.** A production model needs a monthly refresh with PSI-based drift
   monitoring and a formal recalibration trigger.
6. **No reject inference.** The portfolio contains only accepted customers, so the model
   learns "risk given we already granted credit" — the standard application-scorecard bias.
7. **Censoring in the outcome window.** An invoice due in July 2026 cannot reach 90 DPD by
   the 11 August 2026 as-of date, so late-window defaults are structurally under-observed.
   The effect is small (it dilutes the positive class slightly) but it is real.

---

## 12. What production would add

| Area | Next step |
|---|---|
| Monitoring | Monthly PSI on every feature, quarterly AUC/KS re-measurement, recalibration trigger at a KS drop > 0.05 |
| Explainability | SHAP values per obligor, surfaced as the top three reasons in the dashboard tooltip |
| Data | Bureau alerts, filing history, sector indices, order-book forward view |
| LGD | A second model on recovery rates rather than a flat 45% |
| Deployment | Model registry, versioned feature store, batch scoring job with a shadow period before cut-over |
| Governance | Model card, validation report, formal challenger model, sign-off by an independent validation function |
