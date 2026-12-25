# intelligence/churn/churn_scoring.py

import pandas as pd


def score_churn(model, df):
    """
    Generate churn probabilities with train/serve column parity.
    """
    df = df.copy()
    X = df.reindex(columns=model.feature_names_in_, fill_value=0)
    # Coerce bools/non-numeric leftovers
    for c in X.columns:
        if str(X[c].dtype) == "bool":
            X[c] = X[c].astype("int64")
        elif X[c].dtype == object:
            X[c] = pd.to_numeric(X[c], errors="coerce").fillna(0)
    probs = model.predict_proba(X)[:, 1]

    df["churn_probability"] = probs
    return df
