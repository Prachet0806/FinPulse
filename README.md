# FinPulse

**FinPulse demonstrates how churn scores can inform a budget-constrained retention scenario, with separate measurements for prediction quality and allocation quality.**

The bundled Telco churn dataset is a proxy. The strategy effects, costs, credit risk penalties, 10× financial scaling, and projected returns remain unvalidated for financial institutions. Use the scenarios for demonstration and offline evaluation.

## Headline results

The Telco proxy holdout contains 1,409 customers, including 374 churners. Precision and recall use a 0.50 churn threshold. PR-AUC is average precision.

| Model | ROC-AUC | PR-AUC (AP) | Precision | Recall | Brier ↓ |
| --- | ---: | ---: | ---: | ---: | ---: |
| Majority class (training prevalence) | 0.500 | 0.265 | 0.000 | 0.000 | 0.195 |
| Tenure only | 0.730 | 0.428 | 0.000 | 0.000 | 0.169 |
| Logistic regression | 0.842 | 0.636 | 0.653 | 0.529 | 0.138 |
| Random Forest | 0.839 | 0.651 | 0.641 | 0.505 | 0.138 |

The Random Forest had higher average precision than logistic regression; the two were close on the other metrics. It is trained without class weights because its probabilities are multiplied into money. Across the same 30 cohorts of 200 customers, greedy's mean gap from exact allocation was 8.00% with a $15,000 budget and 1.50% with a $250 budget. The $250 cap bound in every cohort.

See the [results and calibration plot](docs/results.md) and the [model card](docs/model-card.md). Run `python scripts/report_metrics.py` from the repository root to regenerate the results.

![FinPulse dashboard showing $22,582 net value, a 229% return on spend, net value by offer, and which customers get an offer](docs/images/dashboard_main.jpg)

*Dashboard overview for the Telco proxy holdout. The figures are scenario estimates.*

## Current workflow

1. Training loads a labeled CSV, quarantines unusable and conflicting records, and splits rows into train and holdout cohorts **before fitting preprocessing**.
2. A fitted feature transformer stores imputation values, engagement normalization bounds, and categorical levels. Clustering and the churn model fit on training rows only. Segment labels remain neutral because KMeans IDs have no inherent business meaning.
3. The model bundle is published to `models/finpulse_bundle.joblib`. A separate `data/processed/evaluation.parquet` contains predictions for the untouched holdout. The dashboard reads this snapshot; opening it does not retrain.
4. Inference accepts an unlabeled CSV and uses the stored bundle without fitting. A missing or incompatible bundle is an error.
5. The decision engine estimates gain, cost, and risk penalties from static scenario assumptions. Allocation attempts an integer solution for cohorts of at most 100,000 customers and uses greedy for larger cohorts or if the solver cannot complete.

## Setup

Python **3.11+** is required. CI runs Python 3.11.

```bash
python -m venv .venv
pip install -r requirements.txt
python scripts/run_pipeline.py --mode train
```

The training command uses `data/raw/Telco-Customer-Churn.csv` by default. It writes the bundle and holdout snapshot under ignored local directories. `--data-path PATH` selects another labeled file. The input requires `customerID`, `tenure`, `MonthlyCharges`, `TotalCharges`, and `Churn` (`Yes` or `No`).

To score new customers after training:

```bash
python scripts/score_customers.py --data-path path/to/unlabeled.csv
```

Inference requires the same four non-target fields plus every other column the model was trained on; for the bundled data these are the contract, payment, billing, and service columns. A missing one is an error that names it. Age (`SeniorCitizen`) and other demographic fields are not used. `--checkpoint-dir PATH` optionally writes the scored cohort as Parquet. The default full pipeline API mode is inference; training must be requested with `mode="train"`.

To open the holdout dashboard, set a secret access token and then start Streamlit:

```powershell
$env:FINPULSE_DASHBOARD_TOKEN = "choose-a-long-random-secret"
streamlit run dashboard/app.py
```

The application checks a shared token before showing customer-level records. A real deployment still needs an authenticated gateway, individual access controls, transport security, and an approved data-retention policy. The dashboard refuses to load a holdout snapshot whose run ID differs from the active bundle.

## Churn insights

```bash
python scripts/run_churn_drivers.py
```

This prints the largest churn gaps between customer groups and writes them to `data/processed/churn_drivers.csv`. The dashboard shows the same comparison, with contract type held constant, plus who to contact for a given team size. [Insights](docs/16-insights.md) has the findings and ideas to test. They are correlations on proxy data, not causes.

## Economic interpretation

`total_retention_gain = churn_probability × estimated_clv × assumed_effectiveness` is a scenario calculation, not an experimentally measured treatment effect. `net_benefit` subtracts assumed strategy cost; `net_risk_adjusted` additionally subtracts the configured risk penalty. CLV is computed per month: `churn_probability` is read as a monthly churn chance and the 10% annual discount rate is converted to a monthly rate. The proxy data do not establish that horizon. The dashboard names these as scenario estimates and exposes the assumptions. The **What if** tab shows how the plan holds up when offers work less well than assumed, and where it breaks even. Prediction horizon, treatment effectiveness, cost of capital, and real-world calibration require representative dated data and outcome measurement before production use.

The bundled data are cross-sectional, so the 20% stratified holdout provides offline proxy evidence only. It does not establish temporal performance or deployment readiness.

## Quality and limits

Run `pytest -q` for local checks. CI runs the test suite and `pip-audit` as required gates. Streamlit 1.66.1 and Pillow 13 resolve the earlier dependency conflict. K selection samples up to 2,000 rows for silhouette scoring. The measured allocation results cover cohorts of 180, 200, and 220 customers.

See [the documentation index](docs/README.md) for module details.
