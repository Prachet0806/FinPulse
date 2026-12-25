"""Who to contact: the precision/recall trade-off as an outreach-capacity decision.

A lower threshold catches more churners but means contacting more customers who
would have stayed anyway. These numbers come from the random holdout proxy, not
a time-based validation.
"""

from __future__ import annotations

import numpy as np
import pandas as pd


def _arrays(y_true, proba) -> tuple[np.ndarray, np.ndarray]:
    y = np.asarray(y_true, dtype=int)
    p = np.asarray(proba, dtype=float)
    if y.shape != p.shape:
        raise ValueError("labels and probabilities must have the same length")
    keep = ~np.isnan(p)
    return y[keep], p[keep]


def outreach_at(y_true, proba, threshold: float) -> dict:
    """Outcome of contacting every customer whose churn probability >= threshold."""
    if not 0.0 <= threshold <= 1.0:
        raise ValueError("threshold must be between 0 and 1")
    return _outcome(*_arrays(y_true, proba), threshold)


def _outcome(y: np.ndarray, p: np.ndarray, threshold: float) -> dict:
    flagged = p >= threshold
    contacted = int(flagged.sum())
    caught = int((flagged & (y == 1)).sum())
    churners = int((y == 1).sum())
    return {
        "threshold": float(threshold),
        "customers": int(len(y)),
        "contacted": contacted,
        "contacted_share": contacted / len(y) if len(y) else 0.0,
        "churners": churners,
        "churners_caught": caught,
        "churners_missed": churners - caught,
        "wasted_contacts": contacted - caught,
        "recall": caught / churners if churners else 0.0,
        "precision": caught / contacted if contacted else 0.0,
    }


def outreach_curve(y_true, proba, thresholds=None) -> pd.DataFrame:
    """``outreach_at`` across a grid of thresholds (default 0.05 to 0.95)."""
    if thresholds is None:
        thresholds = np.round(np.arange(0.05, 0.96, 0.05), 2)
    return pd.DataFrame([outreach_at(y_true, proba, t) for t in thresholds])


def threshold_for_capacity(y_true, proba, max_contacts: int) -> dict:
    """Lowest threshold whose contact list fits within ``max_contacts``.

    The threshold is infinite when nobody can be contacted.
    """
    if max_contacts < 0:
        raise ValueError("max_contacts must be >= 0")
    y, p = _arrays(y_true, proba)
    if max_contacts == 0 or len(p) == 0:
        return _outcome(y, p, np.inf)
    ranked = np.sort(p)[::-1]
    if max_contacts >= len(ranked):
        return outreach_at(y, p, float(ranked[-1]))
    cutoff = float(ranked[max_contacts - 1])
    result = outreach_at(y, p, cutoff)
    if result["contacted"] > max_contacts:  # ties at the cutoff push us over capacity
        above = ranked[ranked > cutoff]
        result = outreach_at(y, p, float(above[-1])) if len(above) else _outcome(y, p, np.inf)
    return result
