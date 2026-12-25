import io

import numpy as np
import pandas as pd
import pytest
from openpyxl import load_workbook

from intelligence.insights.churn_drivers import (
    churn_labels,
    churn_rate_by,
    churn_rate_within,
    driver_ranking,
    driver_table,
    driver_values,
    findings,
)
from intelligence.insights.model_tradeoff import outreach_at, outreach_curve, threshold_for_capacity
from intelligence.segmentation.segment_insights import segment_profile
from reporting.workbook import to_xlsx_bytes


@pytest.fixture
def raw_frame():
    # 10 customers: month-to-month churns 3/5, two-year churns 0/5
    return pd.DataFrame({
        "Contract": ["Month-to-month"] * 5 + ["Two year"] * 5,
        "PaymentMethod": ["Electronic check"] * 3 + ["Mailed check"] * 7,
        "InternetService": ["Fiber optic"] * 4 + ["No"] * 6,
        "TechSupport": ["No", "No", "Yes", "Yes", "No internet service"] * 2,
        "tenure": [1, 3, 10, 30, 60, 2, 20, 40, 50, 70],
        "Churn": ["Yes", "Yes", "Yes", "No", "No", "No", "No", "No", "No", "No"],
    })


def test_churn_labels_accepts_yes_no_and_numeric():
    assert churn_labels(pd.DataFrame({"Churn": ["Yes", "No"]})).tolist() == [1, 0]
    assert churn_labels(pd.DataFrame({"Churn": [1, 0]})).tolist() == [1, 0]


@pytest.mark.parametrize("bad", [["Yes", "Maybe"], [1, 2], ["Yes", None]])
def test_churn_labels_fails_closed(bad):
    with pytest.raises(ValueError):
        churn_labels(pd.DataFrame({"Churn": bad}))


def test_churn_labels_requires_column():
    with pytest.raises(ValueError):
        churn_labels(pd.DataFrame({"x": [1]}))


def test_rate_by_contract(raw_frame):
    table = churn_rate_by(raw_frame, "Contract").set_index("group")
    assert table.loc["Month-to-month", "churn_rate"] == pytest.approx(0.6)
    assert table.loc["Two year", "churn_rate"] == 0
    assert table.loc["Month-to-month", "vs_overall"] == pytest.approx(0.6 / 0.3)
    assert table["customers"].sum() == len(raw_frame)


def test_one_hot_and_renamed_inputs_match_raw(raw_frame):
    renamed = raw_frame.rename(columns={"Contract": "account_plan", "tenure": "account_tenure_months"})
    one_hot = pd.get_dummies(renamed, columns=["account_plan"], dtype=int)
    for frame in (renamed, one_hot):
        assert driver_values(frame, "Contract").tolist() == raw_frame["Contract"].tolist()
    assert driver_values(renamed, "Tenure").tolist() == driver_values(raw_frame, "Tenure").tolist()


def test_one_hot_all_zero_row_is_unknown():
    frame = pd.DataFrame({"account_plan_One year": [0, 1], "account_plan_Two year": [0, 0]})
    assert driver_values(frame, "Contract").tolist() == ["Unknown", "One year"]


def test_tenure_bands_keep_natural_order(raw_frame):
    groups = churn_rate_by(raw_frame, "Tenure")["group"].tolist()
    assert groups == ["0-6 months", "7-12 months", "13-24 months", "25-48 months", "49+ months"]


def test_missing_driver_is_skipped(raw_frame):
    table = driver_table(raw_frame.drop(columns=["PaymentMethod"]))
    assert "Payment method" not in set(table["driver"])


def test_ranking_ignores_small_and_not_applicable_groups(raw_frame):
    ranking = driver_ranking(driver_table(raw_frame), min_customers=1).set_index("driver")
    # "No internet service" must never be a comparison point for tech support
    assert ranking.loc["Tech support", "lowest_group"] != "No internet service"
    assert ranking.loc["Tech support", "highest_group"] != "No internet service"
    assert ranking.loc["Contract", "gap_points"] == pytest.approx(60)
    assert driver_ranking(driver_table(raw_frame), min_customers=100).empty


def test_findings_are_ordered_by_gap(raw_frame):
    ranking = driver_ranking(driver_table(raw_frame), min_customers=1)
    lines = findings(ranking)
    assert len(lines) == len(ranking)
    assert lines[0].startswith(ranking.iloc[0]["driver"])
    assert "gap" in lines[0]


def test_rate_within_contract(raw_frame):
    within = churn_rate_within(raw_frame, "Payment method", control="Contract")
    m2m = within[within["control"] == "Month-to-month"].set_index("group")
    assert m2m.loc["Electronic check", "churn_rate"] == 1.0
    assert m2m.loc["Mailed check", "churn_rate"] == 0.0
    with pytest.raises(ValueError):
        churn_rate_within(raw_frame, "Contract", control="Contract")


# ---------- outreach trade-off ----------

Y = np.array([1, 1, 0, 1, 0, 0, 0, 0])
P = np.array([0.9, 0.8, 0.7, 0.4, 0.3, 0.2, 0.1, np.nan])


def test_outreach_at_threshold():
    out = outreach_at(Y, P, 0.5)
    assert out["customers"] == 7  # NaN probability dropped
    assert (out["contacted"], out["churners_caught"], out["churners_missed"]) == (3, 2, 1)
    assert out["precision"] == pytest.approx(2 / 3)
    assert out["recall"] == pytest.approx(2 / 3)
    assert out["wasted_contacts"] == 1


def test_outreach_edges():
    assert outreach_at(Y, P, 1.0)["contacted"] == 0
    assert outreach_at(Y, P, 1.0)["precision"] == 0.0
    assert outreach_at(Y, P, 0.0)["recall"] == 1.0
    with pytest.raises(ValueError):
        outreach_at(Y, P, 1.5)
    with pytest.raises(ValueError):
        outreach_at([1, 0], [0.5], 0.5)


def test_recall_never_increases_with_threshold():
    curve = outreach_curve(Y, P)
    assert curve["recall"].is_monotonic_decreasing
    assert curve["contacted"].is_monotonic_decreasing


@pytest.mark.parametrize("capacity", [0, 1, 2, 3, 5, 7, 50])
def test_capacity_never_exceeded(capacity):
    out = threshold_for_capacity(Y, P, capacity)
    assert out["contacted"] <= capacity
    assert out["contacted"] == min(capacity, 7)


def test_capacity_with_ties_stays_within_limit():
    y = np.array([1, 0, 1, 0])
    p = np.array([0.9, 0.5, 0.5, 0.1])
    out = threshold_for_capacity(y, p, 2)
    assert out["contacted"] == 1  # including the tie would mean 3 contacts
    assert threshold_for_capacity([1, 0, 1], [1.0, 1.0, 1.0], 2)["contacted"] == 0


# ---------- segment profile ----------

def test_segment_profile_shares_and_risk():
    df = pd.DataFrame({
        "segment_label": ["A", "A", "B", "B"],
        "monthly_spend": [100.0, 100.0, 50.0, 50.0],
        "account_tenure_months": [2, 4, 60, 70],
        "churn_probability": [0.5, 0.5, 0.1, np.nan],
        "Churn": ["Yes", "No", "No", "No"],
    })
    prof = segment_profile(df).set_index("segment_label")
    assert prof.loc["A", "revenue_at_risk"] == pytest.approx(100.0)
    assert prof.loc["B", "revenue_at_risk"] == pytest.approx(5.0)
    assert prof["share_of_customers"].sum() == pytest.approx(1.0)
    assert prof["share_of_revenue_at_risk"].sum() == pytest.approx(1.0)
    assert prof.loc["A", "observed_churn_rate"] == 0.5
    assert prof.index[0] == "A"  # sorted by revenue at risk
    assert "short tenure" in prof.loc["A", "profile"]
    assert "long tenure" in prof.loc["B", "profile"]


def test_segment_profile_without_labels_and_missing_columns():
    df = pd.DataFrame({"segment_label": ["A"], "monthly_spend": [1.0],
                       "account_tenure_months": [1], "churn_probability": [0.2]})
    assert "observed_churn_rate" not in segment_profile(df).columns
    with pytest.raises(ValueError):
        segment_profile(df.drop(columns=["churn_probability"]))


# ---------- exports ----------

def test_workbook_round_trip():
    sheets = {"Churn drivers": pd.DataFrame({"group": ["=1+1"], "churn_rate": [0.5]}),
              "A sheet name that is far too long for Excel": pd.DataFrame({"x": [1]}),
              "Empty": pd.DataFrame(columns=["y"])}
    wb = load_workbook(io.BytesIO(to_xlsx_bytes(sheets, notes=["proxy data"])))
    assert wb.sheetnames[0] == "About"
    assert "Churn drivers" in wb.sheetnames
    assert all(len(name) <= 31 for name in wb.sheetnames)
    assert wb["Churn drivers"]["B2"].value == 0.5
    assert wb["Churn drivers"]["A2"].data_type == "s"  # not a formula
