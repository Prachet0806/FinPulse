# intelligence/segmentation/segment_insights.py

import pandas as pd

from intelligence.insights.churn_drivers import churn_labels


def generate_segment_insights(df):
    """
    Compute summary statistics per segment.
    """

    insights = df.groupby("segment_label").agg({
        "monthly_spend": "mean",
        "lifetime_value": "mean",
        "engagement_score": "mean",
        "account_tenure_months": "mean"
    }).reset_index()

    return insights


def _band(value: float, low: float, high: float, words: tuple[str, str, str]) -> str:
    if value < low:
        return words[0]
    if value > high:
        return words[2]
    return words[1]


def segment_profile(df: pd.DataFrame) -> pd.DataFrame:
    """Size, churn and revenue-at-risk per segment, with a short descriptor.

    ``revenue_at_risk`` is monthly spend weighted by predicted churn probability
    (an expectation, not an observed loss). ``observed_churn_rate`` appears only
    when the frame carries ``Churn`` labels. The descriptor compares each
    segment's average spend and tenure with the whole portfolio; segment IDs
    themselves stay neutral.
    """
    required = {"segment_label", "monthly_spend", "account_tenure_months", "churn_probability"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"segment_profile missing columns: {sorted(missing)}")

    work = df.copy()
    work["revenue_at_risk"] = work["monthly_spend"] * work["churn_probability"].fillna(0)
    has_labels = "Churn" in work.columns
    if has_labels:
        work["_churned"] = churn_labels(work)

    agg = {
        "customers": ("segment_label", "size"),
        "avg_monthly_spend": ("monthly_spend", "mean"),
        "avg_tenure_months": ("account_tenure_months", "mean"),
        "avg_predicted_churn": ("churn_probability", "mean"),
        "monthly_revenue": ("monthly_spend", "sum"),
        "revenue_at_risk": ("revenue_at_risk", "sum"),
    }
    if has_labels:
        agg["observed_churn_rate"] = ("_churned", "mean")
    profile = work.groupby("segment_label").agg(**agg).reset_index()

    total_customers = profile["customers"].sum()
    total_risk = profile["revenue_at_risk"].sum()
    profile["share_of_customers"] = profile["customers"] / total_customers if total_customers else 0.0
    profile["share_of_revenue_at_risk"] = profile["revenue_at_risk"] / total_risk if total_risk else 0.0

    spend_lo, spend_hi = work["monthly_spend"].quantile([0.33, 0.67])
    ten_lo, ten_hi = work["account_tenure_months"].quantile([0.33, 0.67])
    profile["profile"] = [
        f"{_band(s, spend_lo, spend_hi, ('low', 'mid', 'high'))} spend, "
        f"{_band(t, ten_lo, ten_hi, ('short', 'mid', 'long'))} tenure"
        for s, t in zip(profile["avg_monthly_spend"], profile["avg_tenure_months"])
    ]
    return profile.sort_values("revenue_at_risk", ascending=False).reset_index(drop=True)
