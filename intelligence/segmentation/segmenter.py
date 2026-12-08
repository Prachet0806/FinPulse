# intelligence/segmentation/segmenter.py

import json
import logging
import os
import tempfile

import joblib
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
from sklearn.preprocessing import RobustScaler, StandardScaler

from configs.settings import DEFAULT_CLUSTERS, MODELS_DIR, RANDOM_SEED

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


def _atomic_dump(obj, path: str) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=os.path.dirname(path), suffix=".tmp")
    os.close(fd)
    try:
        joblib.dump(obj, tmp)
        os.replace(tmp, path)
    finally:
        if os.path.exists(tmp):
            try:
                os.remove(tmp)
            except OSError:
                pass


def segment_customers(
    df: pd.DataFrame,
    save_models: bool = True,
    auto_k: bool = True,
    use_stored: bool = False,
    use_robust_scaler: bool = False,
    return_models: bool = False,
) -> pd.DataFrame:
    """
    Segment customers using behavioral and value features.

    - Median imputation + missing flags (not fillna(0))
    - Optional RobustScaler for skewed money axis
    - Atomic persist of scaler+kmeans + metadata.json
    - use_stored=True transforms/predicts with persisted models
    """
    df = df.copy()
    logger.info("Starting customer segmentation...")

    missing = [c for c in SEGMENT_FEATURES if c not in df.columns]
    if missing:
        raise ValueError(f"Segmentation missing features: {missing}")

    if use_stored:
        scaler, kmeans = load_segmentation_models()
        if scaler is not None and kmeans is not None:
            meta_path = os.path.join(MODELS_DIR, "segmentation_metadata.json")
            with open(meta_path, encoding="utf-8") as f:
                stored_medians = json.load(f).get("imputation_medians")
            if not stored_medians:
                raise ValueError("Stored segmentation is missing training imputation values")
            X = df[SEGMENT_FEATURES].copy()
            for col in SEGMENT_FEATURES:
                flag = f"is_{col}_missing"
                df[flag] = X[col].isna().astype(int)
                X[col] = X[col].fillna(stored_medians[col])
            df["segment_id"] = kmeans.predict(scaler.transform(X))
            logger.info("Segmentation applied from stored models.")
            return (df, (scaler, kmeans, stored_medians)) if return_models else df
        raise FileNotFoundError("Stored segmentation models are missing")

    if len(df) < 2:
        logger.warning("Too few rows (%d); assigning single segment", len(df))
        df["segment_id"] = 0
        return (df, (None, None, {})) if return_models else df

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
    scaler = RobustScaler() if use_robust_scaler else StandardScaler()
    X_scaled = scaler.fit_transform(X)

    # Automated K selection
    if auto_k:
        n_clusters = find_optimal_k(X_scaled)
    else:
        n_clusters = DEFAULT_CLUSTERS

    # KMeans clustering
    kmeans = KMeans(n_clusters=n_clusters, random_state=RANDOM_SEED, n_init=10)
    df["segment_id"] = kmeans.fit_predict(X_scaled)

    if save_models:
        import sklearn

        scaler_path = os.path.join(MODELS_DIR, "segment_scaler.joblib")
        kmeans_path = os.path.join(MODELS_DIR, "segment_kmeans.joblib")
        _atomic_dump(scaler, scaler_path)
        _atomic_dump(kmeans, kmeans_path)
        try:
            sil = (
                float(silhouette_score(
                    X_scaled, df["segment_id"],
                    sample_size=min(len(df), 2000), random_state=RANDOM_SEED,
                ))
                if n_clusters > 1
                else 0.0
            )
        except ValueError:
            sil = 0.0
        meta = {
            "k": int(n_clusters),
            "silhouette": sil,
            "sklearn_version": sklearn.__version__,
            "scaler": "robust" if use_robust_scaler else "standard",
            "features": SEGMENT_FEATURES,
            "imputation_medians": medians,
        }
        meta_path = os.path.join(MODELS_DIR, "segmentation_metadata.json")
        fd, tmp = tempfile.mkstemp(dir=MODELS_DIR, suffix=".tmp")
        os.close(fd)
        try:
            with open(tmp, "w", encoding="utf-8") as f:
                json.dump(meta, f, indent=2)
            os.replace(tmp, meta_path)
        finally:
            if os.path.exists(tmp):
                try:
                    os.remove(tmp)
                except OSError:
                    pass
        logger.info("Segmentation models saved to %s", MODELS_DIR)

    logger.info("Segmentation complete. Created %d clusters.", n_clusters)
    return (df, (scaler, kmeans, medians)) if return_models else df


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


def load_segmentation_models():
    """Load segmentation models from disk."""
    scaler_path = os.path.join(MODELS_DIR, "segment_scaler.joblib")
    kmeans_path = os.path.join(MODELS_DIR, "segment_kmeans.joblib")

    if os.path.exists(scaler_path) and os.path.exists(kmeans_path):
        return joblib.load(scaler_path), joblib.load(kmeans_path)
    return None, None
