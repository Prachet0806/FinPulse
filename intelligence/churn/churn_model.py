# intelligence/churn/churn_model.py

import logging

import numpy as np
import pandas as pd
from configs.settings import RANDOM_SEED
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    brier_score_loss,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)

logger = logging.getLogger(__name__)

# Feedback-loop columns that must never become model features
_FEEDBACK_COLS = {
    "churn_probability",
    "estimated_clv",
    "priority_score",
    "retention_gain",
    "recommended_strategy",
}

_ID_COLS = {"customerID", "segment_id", "segment_label"}


def _build_feature_frame(df: pd.DataFrame):
    """Numeric feature frame minus target/IDs/feedback; returns (X, target_col)."""
    if "Churn" not in df.columns:
        logger.warning("'Churn' column not found, checking for case variation")
        target_cols = [c for c in df.columns if c.lower() == "churn"]
        if not target_cols:
            raise ValueError("Churn column not found in dataset")
        target_col = target_cols[0]
    else:
        target_col = "Churn"

    X = df.select_dtypes(include=[np.number, "bool"]).copy()
    drop = {target_col} | _FEEDBACK_COLS | _ID_COLS
    X = X.drop(columns=[c for c in drop if c in X.columns])
    # Align bools to ints for sklearn stability
    for c in X.columns:
        if str(X[c].dtype) == "bool":
            X[c] = X[c].astype("int64")
    return X, target_col


def train_churn_model(df: pd.DataFrame, validation_df: pd.DataFrame):
    """
    Train the churn model on df and attach metrics measured on validation_df.
    """
    logger.info("Training churn model...")

    X, target_col = _build_feature_frame(df)
    y = df[target_col].map({"Yes": 1, "No": 0, 1: 1, 0: 0})
    # Quarantine-style: drop rows with unmappable target
    valid = y.notna()
    if not bool(valid.all()):
        logger.warning("Dropping %d rows with invalid Churn values", int((~valid).sum()))
        X, y = X[valid], y[valid].astype(int)

    X_test, validation_target = _build_feature_frame(validation_df)
    X_test = X_test.reindex(columns=X.columns, fill_value=0)
    y_test = validation_df[validation_target].map({"Yes": 1, "No": 0, 1: 1, 0: 0})
    if bool(y_test.isna().any()):
        raise ValueError("Validation data contains invalid Churn labels")
    y_test = y_test.astype(int)

    # No class_weight: churn_probability is multiplied into money, so it must stay calibrated.
    model = RandomForestClassifier(
        random_state=RANDOM_SEED,
        max_depth=12,
        min_samples_leaf=5,
    )
    model.fit(X, y)

    proba = model.predict_proba(X_test)[:, 1]
    pred = (proba >= 0.5).astype(int)
    metrics = {
        "evaluation_source": "separate_validation_frame",
        "accuracy": float(model.score(X_test, y_test)),
        "precision": float(precision_score(y_test, pred, zero_division=0)),
        "recall": float(recall_score(y_test, pred, zero_division=0)),
        "f1": float(f1_score(y_test, pred, zero_division=0)),
        "roc_auc": float(roc_auc_score(y_test, proba)) if len(set(y_test)) > 1 else 0.0,
        "brier_score": float(brier_score_loss(y_test, proba)),
        "n_train": int(len(X)),
        "n_evaluation": int(len(X_test)),
        "confusion_matrix": confusion_matrix(y_test, pred).tolist(),
        "n_features": int(X.shape[1]),
        "feature_columns": list(X.columns),
    }
    model.finpulse_metrics_ = metrics
    logger.info(
        "Churn model complete. acc=%.2f prec=%.2f rec=%.2f f1=%.2f auc=%.2f",
        metrics["accuracy"],
        metrics["precision"],
        metrics["recall"],
        metrics["f1"],
        metrics["roc_auc"],
    )

    return model
