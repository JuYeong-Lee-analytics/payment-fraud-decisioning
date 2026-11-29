# Payment fraud decisioning

Card fraud detection on the IEEE-CIS dataset, taken past the model score to the decision: approve, step-up (extra authentication) or decline, chosen by expected cost. Features are built point-in-time in dbt + PostgreSQL, and every evaluation respects the delay before chargeback labels arrive.

**Headline result (test, evaluated once, under assumed costs):** with the same calibrated LightGBM score, choosing each decision by expected cost cut losses by **55.5%** against approving everything, versus 43.1% for a fixed alert-rate policy. Most of that gap comes from letting cost decide how many transactions get step-up (12% intervened vs a fixed 5%), not from a smarter ranking. Against cost-tuned thresholds the per-transaction policy adds 3.2 points. Model tuning, by comparison, barely moved cost.

Costs are modelled from the **merchant's** side: an approved fraud costs the amount plus a chargeback fee, a false decline costs lost margin plus churn. An issuer would count these differently.

![Cost saving by decision policy on the test period](reports/figures/policy_costs.png)

---

## Results

### Final test evaluation (days 146–182, run once)

The model is trained only on data a real system would have on day 146. Chargebacks take weeks, so labels are known up to day 131 (14-day gap). The model trains on days 1–117. Calibration and thresholds are fit on days 118–131, which the model never saw. Nothing was tuned on test, and it was not re-run after the results came in.

| Metric | Test |
| --- | --- |
| PR-AUC (95% bootstrap CI) | **0.571** (0.553–0.585) |
| PR-AUC, users never seen in training (66% of test) | **0.554** |
| ROC-AUC | 0.903 |
| Fraud caught at 1% false-positive rate | 50.7% of cases, 41.3% of fraud amount |
| Mean predicted probability vs actual fraud rate | 3.20% vs 3.42% |

These numbers are lower than the Kaggle leaderboard (ROC-AUC around 0.94–0.96) on purpose. Top solutions built user aggregates over train and test together, which a live system cannot do. Here features only see the past, and the model trains without the last 14 days of labels.

| Decision policy (same score) | Cost | Saving vs approve-all | Step-up | Decline |
| --- | --- | --- | --- | --- |
| Approve everything | $611,917 | — | — | — |
| Fixed alert rate (top 1% decline, next 4% step-up) | $348,472 | 43.1% | 4.0% | 1.0% |
| Two thresholds, grid-searched on cost | $291,951 | 52.3% | 10.7% | 3.9% |
| **Per-transaction expected cost** | **$272,573** | **55.5%** | 10.1% | 2.1% |

The expected-cost policy computes, for each transaction, the expected cost of each action from the calibrated fraud probability *p* and the amount:

```
approve  = p · (amount + chargeback fee)
decline  = (1 − p) · (lost margin + churn cost)
step-up  = friction + p · (1 − stop rate) · (amount + fee) + (1 − p) · abandon rate · (margin + churn)
```

It then takes the cheapest action. There is nothing to grid-search, and the amount changes the decision. At *p* = 0.02, a $10 payment is approved and a $1,000 payment is stepped up. This only works because the scores are calibrated first (Platt scaling), so *p* means an actual probability.

### Model development (validation, days 106–145)

| Experiment | PR-AUC (95% CI) | Note |
| --- | --- | --- |
| Logistic regression, raw columns | 0.450 (0.434–0.467) | baseline |
| LightGBM, raw columns | 0.558 (0.541–0.572) | reference model |
| + velocity / device-sharing features | 0.552 | no gain, kept for interpretability (see below) |
| LightGBM tuned (Optuna, 30 trials) | **0.598** (0.587–0.613) | +0.040, significant (paired bootstrap) |
| Tuned, pseudo-user features removed | −0.002 | not significant |

The velocity features likely added nothing because the dataset already contains them in another form: per the data description, the 339 V columns are Vesta's own engineered features, "including ranking, counting, and other entity relations".

---

## Findings

**1. The decision policy was worth more than the model tuning.**
On validation, tuning raised PR-AUC by 0.040 but changed cost by only 0.3 points (40.8% → 41.1% saving). On test, switching the same score from a fixed alert rate to the expected-cost policy moved cost by 12 points, mostly because the cost-based policies choose a larger step-up band than the fixed 5%. The largest single step on validation was adding a step-up band to a cost-tuned decline threshold (42.0% → 54.8%). Ambiguous transactions get extra authentication instead of a decline, so far fewer good customers are lost.

**2. Most of the tuning gain was the model recognising users it had already seen.**
Splitting validation by whether the pseudo-user appeared in training: for new users the gain was only +0.009. For users with fraud history it was 0.828 → 0.903. Removing the explicit pseudo-user features changed nothing (−0.002), because a deep tree ensemble rebuilds the user from the raw `card1`, `addr1` and `D1` columns. The honest number is therefore the new-user one, about 0.55–0.58, and that is what I report next to the headline.

**3. Label delay costs about as much as tuning gains.**
With validation held fixed, I moved the end of training back by the label gap:

| Label gap | PR-AUC | Cost (40 days) |
| --- | --- | --- |
| 0 days (labels known instantly, unrealistic) | 0.641 | $450,702 |
| 14 days (main setup) | 0.592 | $515,758 |
| 28 days | 0.561 | $546,018 |

Two weeks of delay cost 0.048 PR-AUC and $65k in 40 days. In practice, getting labels earlier (fraud reports, disputes, failed step-ups as provisional labels) or retraining more often is worth as much as more model work. All models also decay week by week. On test, PR-AUC was about 0.71 in the two weeks right after training and 0.571 one to two months later.

![Validation PR-AUC by week for three label gaps](reports/figures/label_delay.png)

**4. The cost conclusion holds when the cost assumptions change.**
The costs are assumptions, not data, so I changed each of the six assumptions to a low and a high value and re-fit the policies. In all 12 scenarios, both cost-based policies beat the fixed alert rate by at least 10 points. The most sensitive assumption is how much fraud step-up actually stops: the saving ranges from 49% to 66%. In a real system, that is the first number I would measure.

| Assumption (default) | Low / high | Saving, expected-cost policy |
| --- | --- | --- |
| Chargeback fee ($20) | $10 / $50 | 56.0% / 58.4% |
| Lost margin on a false decline (10%) | 5% / 20% | 62.5% / 51.1% |
| Churn cost of a false decline ($10) | $5 / $30 | 58.5% / 51.3% |
| Step-up friction ($1) | $0.5 / $3 | 57.9% / 52.8% |
| Fraud stopped by step-up (70%) | 50% / 90% | 49.4% / 66.3% |
| Good customers abandoning step-up (10%) | 5% / 20% | 61.7% / 51.6% |

*(Late validation period, thresholds re-fit per scenario. Full table: `experiments/exp-09.json`.)*

---

## Engineering

**Point-in-time feature pipeline (dbt + PostgreSQL)**
- `staging` → `intermediate` (pseudo-user ID from card + address + card start date) → `features` (velocity counts and amounts over 1h / 24h / 7d, time since last transaction, amount vs the user's usual, distinct cards per device).
- Every window frame excludes the current row (`... exclude current row`), so a feature never sees its own transaction or anything later.
- dbt tests for keys and row counts, and indexes on (partition key, `transactiondt`).

**Leakage test (pytest)**
- The pipeline is rebuilt in a separate schema on data truncated at a cut-off day. Every feature for transactions before the cut-off must be identical to the full build.
- A deliberately leaky feature fails this test on 2,502 rows, so the test does catch leaks.

**Evaluation discipline**
- Time-based split: train days 1–91, 14-day gap, validation 106–145, test 146–182. No random split. Test was used once.
- One evaluation harness behind a common `decide(df) -> [transactionid, decision, score, reason]` interface. Every experiment writes a JSON to `experiments/` with metrics, cost and a bootstrap confidence interval.
- Paired bootstrap for model comparisons, and performance broken down by user history and by seen/new user.
- All split dates, cost assumptions and seeds are in `configs/base.yaml`, not in code.
- Early stopping turned out to depend on row order. The tuned model's validation curve is flat between 200 and 400 trees, so the same configuration stopped at 156 or 2,138 trees depending only on how the query returned rows (0.552 vs 0.598). Feature loads are now ordered, and retraining uses a fixed 2,138 trees.

**Calibration**
The tuned model's scores were extreme (68% of transactions below 1e-7) because it overfits. Platt scaling, fit on the early part of validation, reduced log loss from 0.293 to 0.095 without changing the ranking. Isotonic regression lost PR-AUC, so I did not use it.

![Reliability curve before and after calibration](experiments/exp-06_reliability.png)

**Stack:** Python 3.11 (uv), dbt-postgres, PostgreSQL, polars, LightGBM, Optuna, scikit-learn, pytest.

---

## Limitations

- **Cost figures depend on assumptions.** The dollar savings are under the assumptions in `configs/base.yaml`. The sensitivity table shows that the ranking of policies holds, not that the dollar amounts are real.
- **Step-up rate is high.** About 10% of transactions are stepped up, which is more than most merchants would accept. A production policy would cap the step-up rate as a constraint, and the gain over the fixed alert rate would shrink with it.
- **Merchant view, US-style step-up.** The data is US e-commerce, where step-up is optional. Under PSD2 in the EU, strong authentication is the default, so the same score would instead decide when to claim a transaction-risk-analysis (TRA) exemption and skip the challenge. Who bears a fraud loss also changes when 3-D Secure shifts liability to the issuer, which this cost model ignores.
- **No rule layer.** Production fraud systems combine rules and models. Most features here (about 400 V, C, D and M columns) are anonymised. Only amount, email domain, device and the engineered velocity features could support readable rules. Rules are valuable mainly because they can be explained, and that would have been weak here, so I left them out to focus on the decision layer.
- **The pseudo-user ID is an approximation.** It can split one person or merge two. The seen/new split is reported so that this does not inflate results.
- **Label propagation.** In this dataset, once a user commits fraud, their later transactions are also labelled fraud. User-level signals are therefore stronger than they would be with per-transaction labels.
- **Offline only.** Batch evaluation on one public dataset, with no real-time serving.

## Next steps

1. **Rule layer and rule review:** rules that override the model decision. For each rule, measure alert volume, precision and unique contribution (fraud the model misses), then decide whether to keep, fix or retire it.
2. **Drift monitoring:** weekly PR-AUC and PSI on scores and top features. Periodic recalibration, since the expected-cost decision is only as good as the probabilities.
3. **Reason codes:** SHAP-based top-3 reasons for every step-up or decline.
4. **Sequence model:** a GRU over each user's past transactions, compared with the hand-made velocity features by history length.
5. **Step-up rate cap** as a constraint in the threshold search.

---

## Reproduce

Requirements: Windows PowerShell (commands below), [uv](https://docs.astral.sh/uv/), PostgreSQL (developed on 19) with a database and user `fraud`, and a Kaggle account.

```powershell
uv sync                                   # Python 3.11 + dependencies into .venv
Copy-Item .env.example .env               # set your PostgreSQL credentials
# accept the competition rules on Kaggle, then:
uv run kaggle competitions download -c ieee-fraud-detection -p data/raw
Expand-Archive data/raw/ieee-fraud-detection.zip data/raw

uv run python -m fraud.data.load_raw      # CSV -> raw schema
cd fraud_features; uv run dbt build; cd ..  # features + dbt tests (needs a dbt profile `fraud_features`)
uv run pytest                             # unit tests + leakage test

uv run python -m fraud.models.tune_lgbm   # exp-05 (about 75 min)
uv run python -m fraud.models.calibrate   # exp-06
uv run python -m fraud.models.label_delay # exp-07
uv run python -m fraud.decision.optimize  # exp-09 decision policies + sensitivity
uv run python -m fraud.models.final_test  # final test evaluation
uv run python -m fraud.eval.figures       # figures in this README
```

Every experiment's metrics, cost and settings are in `experiments/*.json`.

## Data

[IEEE-CIS Fraud Detection](https://www.kaggle.com/competitions/ieee-fraud-detection) (Vesta, via Kaggle): 590,540 card transactions over 182 days, 3.5% fraud. The data is not included in this repository. The competition rules (Section 7) allow non-commercial use only, including academic research and education, and prohibit redistribution. To reproduce, accept the rules on Kaggle and download the data yourself.
