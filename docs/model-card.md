# FinPulse churn model card

## Intended use

FinPulse demonstrates churn scoring and budget-constrained retention scenarios. The Random Forest estimates how likely a Telco record is to carry the `Churn=Yes` label. The dashboard is intended for demonstration and offline evaluation. Customer outreach, lending, credit-limit changes, and other account decisions are outside the intended use.

## Data and evaluation

The bundled [Telco Customer Churn CSV](../data/raw/Telco-Customer-Churn.csv) is a telecom proxy. It contains 7,043 customer records with service subscriptions, billing and contract fields, tenure, demographics, and a binary churn label. FinPulse renames selected fields and multiplies charge values by 10 for the fintech demo. These transformations supply scenario inputs without establishing financial-domain validity.

After validation and deduplication, the pipeline uses an 80/20 split stratified by churn label with seed 42. The training cohort has 5,634 customers and the holdout has 1,409 customers, including 374 churners. Imputation, categorical levels, engagement scaling, clustering, and the churn model are fit on training rows. The reported holdout uses the original probabilities and a fixed 0.50 classification threshold.

| Model | ROC-AUC | PR-AUC (AP) | Precision | Recall | Brier |
| --- | ---: | ---: | ---: | ---: | ---: |
| Random Forest | 0.841 | 0.647 | 0.548 | 0.743 | 0.153 |
| Logistic regression | 0.840 | 0.621 | 0.652 | 0.500 | 0.139 |

The Random Forest has higher average precision and recall at this threshold. Logistic regression has higher precision and a lower Brier score. ROC-AUC is nearly tied on this split. The comparison shows a trade-off for probability-driven scenarios, where calibration matters as well as ranking. The full baseline comparison, calibration plot, group metrics, and input hash are in the [generated results](results.md).

## Sensitive fields

| Raw field | What it records | Used by the churn model |
| --- | --- | --- |
| `gender` | Reported gender | No. The text field is outside the encoded feature set. |
| `SeniorCitizen` | Binary senior-citizen indicator | Yes. It is numeric and enters the churn model directly. |
| `Partner` | Partner status | No. The text field is outside the encoded feature set. |
| `Dependents` | Dependent status | No. The text field is outside the encoded feature set. |
| `customerID` | Customer identifier | No. The pipeline uses it to identify duplicate or conflicting rows and excludes it from fitting. |

| SeniorCitizen | Rows | Churners | Churn rate | ROC-AUC | PR-AUC (AP) | Precision | Recall | Brier |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | 1,187 | 276 | 23.3% | 0.841 | 0.620 | 0.519 | 0.707 | 0.146 |
| 1 | 222 | 98 | 44.1% | 0.793 | 0.718 | 0.634 | 0.847 | 0.190 |

These are Random Forest estimates on a single proxy split, with the same 0.50 threshold for both groups. Billing, contract, and service features can also correlate with demographic attributes. Decision impacts and fairness remain unvalidated.

## Limits

- The data are cross-sectional. Random holdout performance provides no temporal validation or evidence that features would be available at a real prediction date. A churn prediction horizon and transfer to financial customers remain unestablished.
- Treatment effectiveness, strategy costs and caps, risk penalties, discounting, and financial scaling are scenario assumptions. The allocation benchmark measures optimization under those assumptions. Real retention lift, financial returns, and customer outcomes require prospective validation.
- This single holdout supplies point estimates. Calibration, decision thresholds, and subgroup performance may change under different label definitions, populations, and operating conditions.

## Parity and workflow tests

### Churn feature parity

| Test | What it asserts |
| --- | --- |
| `test_churn_train_score_parity_and_unseen_category` | Trains and persists the standalone model, scores a copy of the encoded training frame, checks that churn probabilities lie in [0, 1], and checks that the saved metrics include precision, recall, F1, and ROC-AUC. The test name mentions an unseen category, but the fixture passed to scoring is unchanged. |

[Test source](../tests/test_churn_features_parity.py)

### Simulator parity

| Test | What it asserts |
| --- | --- |
| `test_simulator_reports_gross_and_risk_adjusted` | The input columns are unchanged, gross retention gain is positive, penalties are nonnegative, and risk-adjusted net is at most net benefit before penalties. |
| `test_simulator_quarantines_unknown_strategy_and_nan` | An unknown strategy and a missing churn probability trigger two quarantines. Only the valid row contributes its configured retention gain. |
| `test_roi_zero_cost_semantics` | Positive gain with zero cost yields infinite ROI. Zero gain with zero cost, non-finite cost, and negative cost each yield zero. |
| `test_breakdown_returns_dataframe` | The strategy breakdown has the expected columns, accounts for all input rows, and its shares sum to 1. |

[Test source](../tests/test_simulator_parity.py)

### Training and inference workflow

| Test | What it asserts |
| --- | --- |
| `test_unlabeled_inference_is_batch_independent` | The evaluation row count matches the holdout metadata and the evaluation source identifies a separate validation frame. An unlabeled row with an unseen contract value receives the same churn probability alone and in a batch, and its standalone strategy is recognized. |
| `test_validator_rejects_nonfinite_and_conflicting_ids` | One row with infinite monthly charges and two conflicting rows for one ID are quarantined. Both affected IDs are absent from the clean data. |
| `test_bundle_rejects_mixed_feature_schema` | Loading a bundle with a feature list that disagrees with the fitted model raises a schema error. |
| `test_preprocessing_fits_only_training_rows` | The scored customer IDs match the expected holdout and are disjoint from training IDs. The stored total-charge median equals the training median after financial scaling. |
| `test_published_bundle_and_snapshot_share_run_id` | The saved bundle and all rows in the evaluation snapshot carry the same run ID. The reloaded bundle scores the unlabeled input and returns the expected number of rows. |

[Test source](../tests/test_training_inference_workflow.py)
