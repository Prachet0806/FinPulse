"""Descriptive churn-driver analysis: which customer groups churn more, and by how much.

Works on either the raw Telco CSV (``Contract``, ``tenure`` ...), the renamed
feature frame (``account_plan``, ``account_tenure_months`` ...) or the one-hot
evaluation snapshot (``account_plan_Month-to-month`` ...). Uses observed
``Churn`` labels only; nothing here is a model output.

These are correlations. Contract type, tenure and payment method overlap
heavily, so a driver's gap is not its causal effect.
"""

from __future__ import annotations

import pandas as pd

# driver name -> (raw column, renamed column / one-hot prefix)
CATEGORICAL_DRIVERS = {
    "Contract": ("Contract", "account_plan"),
    "Payment method": ("PaymentMethod", "payment_behavior"),
    "Internet service": ("InternetService", "primary_product"),
    "Tech support": ("TechSupport", "priority_support"),
}
TENURE_DRIVER = "Tenure"
TENURE_BINS = [-1, 6, 12, 24, 48, float("inf")]
TENURE_LABELS = ["0-6 months", "7-12 months", "13-24 months", "25-48 months", "49+ months"]
DRIVERS = [*CATEGORICAL_DRIVERS, TENURE_DRIVER]
# Groups kept in the table but never used as a "lowest/highest" comparison point,
# e.g. tech support vs customers who have no internet service at all.
NOT_APPLICABLE = {"Unknown", "No internet service", "No phone service"}


def churn_labels(df: pd.DataFrame) -> pd.Series:
    """Return observed churn as 0/1. Fails closed on unknown values."""
    if "Churn" not in df.columns:
        raise ValueError("Churn driver analysis needs observed 'Churn' labels")
    raw = df["Churn"]
    if raw.dtype == object:
        mapped = raw.map({"Yes": 1, "No": 0})
    else:
        mapped = pd.to_numeric(raw, errors="coerce")
    if mapped.isna().any() or not mapped.isin([0, 1]).all():
        raise ValueError("'Churn' must be Yes/No or 0/1 for every row")
    return mapped.astype(int)


def _from_one_hot(df: pd.DataFrame, prefix: str) -> pd.Series | None:
    cols = [c for c in df.columns if c.startswith(prefix + "_") and not c.startswith("is_")]
    if not cols:
        return None
    block = df[cols].apply(pd.to_numeric, errors="coerce").fillna(0)
    labels = block.idxmax(axis=1).str.slice(len(prefix) + 1)
    return labels.where(block.max(axis=1) > 0, "Unknown")


def driver_values(df: pd.DataFrame, driver: str) -> pd.Series | None:
    """Category of each customer for one driver, or None if the data lacks it."""
    if driver == TENURE_DRIVER:
        col = next((c for c in ("tenure", "account_tenure_months") if c in df.columns), None)
        if col is None:
            return None
        tenure = pd.to_numeric(df[col], errors="coerce")
        bands = pd.cut(tenure, TENURE_BINS, labels=TENURE_LABELS)
        return bands.astype(str).where(tenure.notna(), "Unknown")
    raw_col, renamed = CATEGORICAL_DRIVERS[driver]
    for col in (raw_col, renamed):
        if col in df.columns:
            return df[col].fillna("Unknown").astype(str)
    return _from_one_hot(df, renamed)


def churn_rate_by(df: pd.DataFrame, driver: str) -> pd.DataFrame:
    """Customers, churned and churn rate for each group of one driver."""
    groups = driver_values(df, driver)
    if groups is None:
        return pd.DataFrame(columns=["driver", "group", "customers", "churned",
                                     "churn_rate", "vs_overall"])
    churn = churn_labels(df)
    overall = churn.mean() if len(churn) else 0.0
    table = (
        pd.DataFrame({"group": groups.values, "churned": churn.values})
        .groupby("group", sort=False)["churned"]
        .agg(customers="size", churned="sum")
        .reset_index()
    )
    table["churn_rate"] = table["churned"] / table["customers"]
    table["vs_overall"] = table["churn_rate"] / overall if overall else float("nan")
    table.insert(0, "driver", driver)
    if driver == TENURE_DRIVER:
        order = {label: i for i, label in enumerate(TENURE_LABELS)}
        return table.sort_values("group", key=lambda s: s.map(order).fillna(99)).reset_index(drop=True)
    return table.sort_values("churn_rate", ascending=False).reset_index(drop=True)


def driver_table(df: pd.DataFrame) -> pd.DataFrame:
    """Long table of churn rate by group for every driver present in ``df``."""
    parts = [churn_rate_by(df, d) for d in DRIVERS]
    parts = [p for p in parts if not p.empty]
    if not parts:
        return pd.DataFrame(columns=["driver", "group", "customers", "churned",
                                     "churn_rate", "vs_overall"])
    return pd.concat(parts, ignore_index=True)


def driver_ranking(table: pd.DataFrame, min_customers: int = 50) -> pd.DataFrame:
    """Rank drivers by the gap between their highest- and lowest-churn groups.

    Groups smaller than ``min_customers`` are ignored so tiny groups can't
    produce a dramatic but unreliable gap.
    """
    rows = []
    for driver, part in table[table["customers"] >= min_customers].groupby("driver", sort=False):
        part = part[~part["group"].isin(NOT_APPLICABLE)]
        if len(part) < 2:
            continue
        hi = part.loc[part["churn_rate"].idxmax()]
        lo = part.loc[part["churn_rate"].idxmin()]
        rows.append({
            "driver": driver,
            "highest_group": hi["group"], "highest_rate": hi["churn_rate"],
            "highest_customers": int(hi["customers"]),
            "lowest_group": lo["group"], "lowest_rate": lo["churn_rate"],
            "lowest_customers": int(lo["customers"]),
            "gap_points": (hi["churn_rate"] - lo["churn_rate"]) * 100,
        })
    ranking = pd.DataFrame(rows)
    if ranking.empty:
        return ranking
    return ranking.sort_values("gap_points", ascending=False).reset_index(drop=True)


def findings(ranking: pd.DataFrame) -> list[str]:
    """Plain-language one-liners, largest gap first. Descriptive only."""
    out = []
    for r in ranking.itertuples(index=False):
        out.append(
            f"{r.driver}: {r.highest_rate:.1%} churn for '{r.highest_group}' "
            f"(n={r.highest_customers:,}) vs {r.lowest_rate:.1%} for '{r.lowest_group}' "
            f"(n={r.lowest_customers:,}), a {r.gap_points:.0f}-point gap."
        )
    return out


def churn_rate_within(df: pd.DataFrame, driver: str, control: str = "Contract") -> pd.DataFrame:
    """Churn rate by ``driver`` inside each ``control`` group.

    Shows whether a gap survives once a confounder (by default contract type)
    is held constant. Still descriptive.
    """
    if driver == control:
        raise ValueError("driver and control must differ")
    groups = driver_values(df, driver)
    controls = driver_values(df, control)
    if groups is None or controls is None:
        return pd.DataFrame(columns=["control", "group", "customers", "churned", "churn_rate"])
    churn = churn_labels(df)
    table = (
        pd.DataFrame({"control": controls.values, "group": groups.values, "churned": churn.values})
        .groupby(["control", "group"], sort=False)["churned"]
        .agg(customers="size", churned="sum")
        .reset_index()
    )
    table["churn_rate"] = table["churned"] / table["customers"]
    return table.sort_values(["control", "churn_rate"], ascending=[True, False]).reset_index(drop=True)
