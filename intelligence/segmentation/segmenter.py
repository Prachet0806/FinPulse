# intelligence/segmentation/segmenter.py

import logging

import pandas as pd
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
from sklearn.preprocessing import StandardScaler

from configs.settings import RANDOM_SEED

logger = logging.getLogger(__name__)

SEGMENT_FEATURES = [
    "account_tenure_months",
    "monthly_spend",
    "lifetime_value",
    "engagement_score",
]


def candidate_silhouette_scores(X_scaled, min_k=2, max_k=6):
    """Score each feasible candidate K on the seeded training sample."""
    n = X_scaled.shape[0]
    if n < 2:
        raise ValueError(f"Not enough rows for clustering (n={n})")
    max_k = min(max_k, n - 1)
    scores = {}
    for k in range(min_k, max_k + 1):
        scores[k] = None
        kmeans = KMeans(n_clusters=k, random_state=RANDOM_SEED, n_init=10)
        labels = kmeans.fit_predict(X_scaled)
        # Silhouette undefined for single-cluster labelings
        if len(set(labels)) < 2:
            continue
        try:
            score = silhouette_score(
                X_scaled, labels, sample_size=min(n, 2000), random_state=RANDOM_SEED
            )
        except ValueError:
            logger.warning("Skipping silhouette for k=%d: sampled labels are degenerate", k)
            continue
        logger.info("K=%d, Silhouette Score=%.4f", k, score)
        scores[k] = float(score)
    return scores


def find_optimal_k(X_scaled, min_k=2, max_k=6):
    """Select the first K with the highest defined silhouette score."""
    scores = candidate_silhouette_scores(X_scaled, min_k, max_k)
    valid = {k: score for k, score in scores.items() if score is not None}
    best_k = max(valid, key=valid.get) if valid else min_k
    logger.info("Optimal K identified: %d", best_k)
    return best_k


def segment_customers(df: pd.DataFrame) -> tuple[pd.DataFrame, tuple]:
    """
    Fit scaling and KMeans on behavioral and value features.

    Returns the labeled frame and the (scaler, kmeans, medians) tuple that
    apply_segment_models uses on later cohorts.
    """
    df = df.copy()
    logger.info("Starting customer segmentation...")

    missing = [c for c in SEGMENT_FEATURES if c not in df.columns]
    if missing:
        raise ValueError(f"Segmentation missing features: {missing}")

    if len(df) < 2:
        logger.warning("Too few rows (%d); assigning single segment", len(df))
        df["segment_id"] = 0
        return df, (None, None, {})

    X = df[SEGMENT_FEATURES].copy()
    medians = {}
    for col in SEGMENT_FEATURES:
        df[f"is_{col}_missing"] = X[col].isna().astype(int)
        med = X[col].median()
        if pd.isna(med):
            med = 0.0
        medians[col] = float(med)
        X[col] = X[col].fillna(med)

    # Scale features for clustering
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    n_clusters = find_optimal_k(X_scaled)

    # KMeans clustering
    kmeans = KMeans(n_clusters=n_clusters, random_state=RANDOM_SEED, n_init=10)
    df["segment_id"] = kmeans.fit_predict(X_scaled)

    logger.info("Segmentation complete. Created %d clusters.", n_clusters)
    return df, (scaler, kmeans, medians)


def apply_segment_models(df: pd.DataFrame, models: tuple) -> pd.DataFrame:
    """Apply a fitted scaler, KMeans model, and training medians."""
    scaler, kmeans, medians = models
    if scaler is None or kmeans is None:
        raise ValueError("Segmentation models are missing")
    df = df.copy()
    missing = [c for c in SEGMENT_FEATURES if c not in df.columns]
    if missing:
        raise ValueError(f"Segmentation missing features: {missing}")
    X = df[SEGMENT_FEATURES].copy()
    for col in SEGMENT_FEATURES:
        df[f"is_{col}_missing"] = X[col].isna().astype(int)
        X[col] = X[col].fillna(medians[col])
    df["segment_id"] = kmeans.predict(scaler.transform(X))
    return df
