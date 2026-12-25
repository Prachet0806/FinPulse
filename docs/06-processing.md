# 06 — Feature processing

`processing/feature_engineering.py:FeatureTransformer` is the fitted path used by training and inference. It renames Telco proxy columns, applies the configured 10× scale, stores the training median for missing total charges, stores engagement normalization bounds, records categorical levels, and stores numeric medians. Its `transform` method reuses these values on holdout and inference rows.

Encoded inputs are contract, payment method, internet service, tenure band, phone, streaming, security, backup, support, and paperless billing. `SeniorCitizen` is dropped before fitting because the score drives loan and credit offers; `gender`, `Partner`, and `Dependents` are not encoded either.

All fitted categorical levels receive explicit dummy columns. Unknown inference categories produce zeros across the known levels; the reference category cannot change with batch composition. The `tenure_segment_new` column is retained for eligibility rules. Zero tenure creates `is_zero_tenure`, and the customer's own monthly charge stands in for the undefined monthly average.

`fit` records which input columns the model uses. `transform` raises an error if one of them is absent, because the model would otherwise return plausible but wrong scores.
