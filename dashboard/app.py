# dashboard/app.py

import hmac
import logging
import math
import os
import sys
import uuid
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st

# Add project root to Python path
ROOT_DIR = Path(__file__).resolve().parents[1]
sys.path.append(str(ROOT_DIR))

from configs.settings import ANNUAL_DISCOUNT_RATE, FINTECH_SCALE, MONTHLY_BUDGET, setup_logging
from decision_engine.optimizer import build_strategy_candidates
from decision_engine.portfolio_allocator import allocate_portfolio
from decision_engine.strategy_library import STRATEGIES
from pipeline.model_bundle import EVALUATION_PATH, load_bundle
from simulation.impact_simulator import simulate_impact

setup_logging()
logger = logging.getLogger(__name__)

NO_OFFER = "No offer"
OFFER_NAMES = {
    name: NO_OFFER if name == "no_action" else name.replace("_", " ").capitalize()
    for name in STRATEGIES
}
REQUIRED_COLUMNS = {
    "customerID", "segment_label", "churn_probability", "estimated_clv", "priority_score",
    "recommended_strategy", "account_tenure_months", "monthly_spend", "Churn",
}


# ---------- DATA ----------

def load_snapshot():
    bundle = load_bundle()
    if not EVALUATION_PATH.is_file():
        raise FileNotFoundError("Evaluation data missing. Run the training pipeline first.")
    df = pd.read_parquet(EVALUATION_PATH)
    if "model_run_id" not in df or not (df["model_run_id"] == bundle["metadata"]["run_id"]).all():
        raise ValueError("Evaluation data and model bundle versions differ")
    missing = REQUIRED_COLUMNS - set(df.columns)
    if missing:
        raise ValueError(f"Pipeline output missing columns: {sorted(missing)}")
    df["offer"] = df["recommended_strategy"].map(OFFER_NAMES)
    df["segment"] = df["segment_label"].str.replace("_", " ")
    return df, bundle["metadata"]


def money(value):
    return f"{'-' if value < 0 else ''}${abs(value):,.0f}"


# ---------- LOGIN ----------

def require_login():
    token = os.getenv("FINPULSE_DASHBOARD_TOKEN")
    if not token:
        st.error("Dashboard access is disabled. Configure FINPULSE_DASHBOARD_TOKEN.")
        st.stop()
    if st.session_state.get("unlocked"):
        return
    _, center, _ = st.columns([1, 1.2, 1])
    with center, st.form("login"):
        st.title("FinPulse")
        supplied = st.text_input("Access token", type="password")
        if st.form_submit_button("Open dashboard", type="primary", width="stretch"):
            if hmac.compare_digest(supplied.encode(), token.encode()):
                st.session_state["unlocked"] = True
                st.rerun()
            st.error("That token is not right. Check it and try again.")
    st.stop()


# ---------- PAGE SECTIONS ----------

def show_header(df):
    title, lock = st.columns([6, 1], vertical_alignment="center")
    title.title("Retention plan")
    lock.button("Lock", icon=":material/lock:", on_click=st.session_state.clear, width="stretch")
    spent = simulate_impact(df)["total_strategy_cost"]
    st.markdown(
        rf"Offers for {len(df):,} test customers. The whole plan spends \{money(spent)} "
        rf"of the \{money(MONTHLY_BUDGET)} monthly budget."
    )
    st.warning(
        "Scenario estimates use unvalidated offer effects and proxy telecom data. "
        "They are not measured retention gains.",
        icon=":material/warning:",
    )


def show_filters(df):
    segment_box, offer_box, risk_box = st.columns(3)
    segment = segment_box.selectbox("Segment", ["All segments", *sorted(df["segment"].unique())])
    offer = offer_box.selectbox("Offer", ["All customers", "Any offer", *OFFER_NAMES.values()])
    min_risk = risk_box.slider("Minimum churn risk", 0, 100, 0, format="%d%%") / 100

    mask = df["churn_probability"] >= min_risk
    if segment != "All segments":
        mask &= df["segment"] == segment
    if offer == "Any offer":
        mask &= df["offer"] != NO_OFFER
    elif offer != "All customers":
        mask &= df["offer"] == offer
    return df[mask]


def show_headline(rows):
    impact = simulate_impact(rows)
    net, cost = impact["net_risk_adjusted"], impact["total_strategy_cost"]
    value, roi, spend, reach = st.columns(4)
    value.metric("Net value", money(net), border=True,
                 help="Estimated value kept, minus offer costs and the risk penalty.")
    roi.metric("Return on spend", f"{net / cost:.0%}" if cost else "N/A", border=True,
               help="Net value divided by offer cost. 0% is break-even.")
    spend.metric("Offer cost", money(cost), border=True)
    reach.metric("Customers with an offer", f"{(rows['offer'] != NO_OFFER).sum():,}", border=True,
                 help=f"Out of {len(rows):,} customers in this view.")


def show_offers(rows):
    with_offer = rows[rows["offer"] != NO_OFFER]
    if with_offer.empty:
        st.info("Nobody in this view gets an offer.")
    else:
        summary = pd.DataFrame([
            {"offer": offer, "customers": len(group), "cost": impact["total_strategy_cost"],
             "net": impact["net_risk_adjusted"]}
            for offer, group in with_offer.groupby("offer")
            for impact in [simulate_impact(group)]
        ]).sort_values("net", ascending=False).round({"net": 0})
        chart, table = st.columns(2, gap="large")
        with chart:
            st.subheader("Net value by offer")
            fig = px.bar(summary, x="net", y="offer", text="net", labels={"net": "Net value", "offer": ""})
            fig.update_traces(texttemplate="$%{x:,.0f}", textposition="outside", cliponaxis=False, width=0.3,
                              hovertemplate="%{y}<br>$%{x:,.0f}<extra></extra>")
            fig.update_layout(height=90 + 55 * len(summary), barcornerradius=4,
                              margin=dict(t=10, b=10, l=10, r=70),
                              xaxis=dict(visible=False), yaxis=dict(autorange="reversed"))
            st.plotly_chart(fig, width="stretch", config={"displayModeBar": False})
        with table:
            st.subheader("What each offer costs")
            st.dataframe(summary, hide_index=True, width="stretch", column_config={
                "offer": "Offer", "customers": "Customers",
                "cost": st.column_config.NumberColumn("Cost", format="dollar", step=1),
                "net": st.column_config.NumberColumn("Net value", format="dollar", step=1),
            })

    st.subheader("Who gets an offer")
    st.caption("Each dot is a customer. Offers go where there is both risk and value to keep. "
               "Customers almost sure to leave have little expected value left, so they rarely get one.")
    points = rows.sample(5000, random_state=42) if len(rows) > 5000 else rows
    points = points.assign(status=np.where(points["offer"] == NO_OFFER, NO_OFFER, "Gets an offer"))
    fig = px.scatter(
        points, x="churn_probability", y="estimated_clv", color="status", render_mode="webgl",
        category_orders={"status": ["Gets an offer", NO_OFFER]},
        custom_data=["customerID", "offer"], opacity=0.6,
        labels={"churn_probability": "Churn risk", "estimated_clv": "Customer value", "status": ""},
    )
    fig.update_traces(marker_color="#9c9c9c", selector={"name": NO_OFFER})
    fig.data = fig.data[::-1]  # draw offers on top of the grey dots
    fig.update_traces(marker_size=8, hovertemplate=(
        "<b>%{customdata[0]}</b><br>%{customdata[1]}<br>Churn risk %{x:.0%}<br>Value $%{y:,.0f}<extra></extra>"))
    fig.update_layout(height=430, margin=dict(t=30, b=10, l=10, r=10), xaxis_tickformat=".0%",
                      yaxis_tickprefix="$", legend=dict(orientation="h", y=1.08, x=0))
    st.plotly_chart(fig, width="stretch", config={"displayModeBar": False})


def explain_offer(customer):
    """Compare every offer for one customer, using the allocator's own values."""
    values, _ = build_strategy_candidates(customer.to_frame().T.infer_objects())
    options = pd.DataFrame([
        {"offer": OFFER_NAMES[name], "net": series.iloc[0]}
        for name, series in values.items() if name != "no_action"
    ])
    eligible = options[np.isfinite(options["net"])]
    st.subheader(f"{customer['customerID']}: {customer['offer'].lower()}")
    facts = st.columns(4)
    facts[0].metric("Churn risk", f"{customer['churn_probability']:.0%}")
    facts[1].metric("Customer value", money(customer["estimated_clv"]))
    facts[2].metric("Monthly spend", money(customer["monthly_spend"]))
    facts[3].metric("Months as customer", f"{customer['account_tenure_months']:,.0f}")

    if eligible.empty or eligible["net"].max() <= 0:
        st.write("No offer is expected to bring in more than it costs for this customer.")
    elif customer["offer"] == eligible.loc[eligible["net"].idxmax(), "offer"]:
        st.write("This customer gets the offer with the highest net value for them.")
    else:
        st.write("A better offer exists for this customer, but places and budget are limited. "
                 "They went where they add more to the whole plan.")
    options["net"] = [money(v) if np.isfinite(v) else "Not eligible" for v in options["net"]]
    st.dataframe(options, hide_index=True, width="content",
                 column_config={"offer": "Offer", "net": "Net value for this customer"})


def show_customers(rows):
    st.caption("Sorted by value at risk. Select a row to see why that customer got their offer. "
               "Search and CSV download are in the table's top-right corner.")
    table = rows.sort_values("priority_score", ascending=False)
    event = st.dataframe(
        table[["customerID", "segment", "churn_probability", "estimated_clv", "priority_score", "offer"]]
        .round({"churn_probability": 3, "estimated_clv": 0, "priority_score": 0}),
        hide_index=True, width="stretch", height=420, key="customers",
        on_select="rerun", selection_mode="single-row",
        column_config={
            "customerID": "Customer", "segment": "Segment", "offer": "Offer",
            "churn_probability": st.column_config.ProgressColumn(
                "Churn risk", format="percent", min_value=0, max_value=1),
            "estimated_clv": st.column_config.NumberColumn("Customer value", format="dollar", step=1),
            "priority_score": st.column_config.NumberColumn(
                "Value at risk", format="dollar", step=1, help="Churn risk times customer value."),
        },
    )
    # The filters can shrink the table while an old row is still selected.
    selected = [i for i in event.selection.rows if i < len(table)]
    if selected:
        explain_offer(table.iloc[selected[0]])


def show_segments(rows):
    profile = rows.assign(left=rows["Churn"].eq("Yes")).groupby("segment", as_index=False).agg(
        customers=("customerID", "size"),
        tenure=("account_tenure_months", "mean"),
        spend=("monthly_spend", "mean"),
        predicted=("churn_probability", "mean"),
        actual=("left", "mean"),
        at_risk=("priority_score", "sum"),
    ).round({"tenure": 0, "spend": 0, "predicted": 3, "actual": 3, "at_risk": 0})
    st.subheader("Predicted and actual churn")
    st.caption("Bars of similar height mean the model's risk scores match what happened in that segment.")
    bars = profile.rename(columns={"predicted": "Predicted", "actual": "Actual"}).melt(
        id_vars="segment", value_vars=["Predicted", "Actual"], var_name="measure", value_name="rate")
    fig = px.bar(bars, x="segment", y="rate", color="measure", barmode="group", text="rate",
                 labels={"segment": "", "rate": "Churn", "measure": ""})
    fig.update_traces(texttemplate="%{y:.0%}", textposition="outside", cliponaxis=False,
                      hovertemplate="%{x}<br>%{fullData.name} %{y:.1%}<extra></extra>")
    fig.update_layout(height=340, bargap=0.8, bargroupgap=0.06, barcornerradius=4,
                      margin=dict(t=40, b=10, l=10, r=10), yaxis=dict(visible=False),
                      legend=dict(orientation="h", y=1.15, x=0))
    st.plotly_chart(fig, width="stretch", config={"displayModeBar": False})
    st.dataframe(profile, hide_index=True, width="stretch", column_config={
        "segment": "Segment", "customers": "Customers",
        "tenure": st.column_config.NumberColumn("Average months as customer", format="%.0f"),
        "spend": st.column_config.NumberColumn("Average monthly spend", format="dollar", step=1),
        "predicted": st.column_config.NumberColumn("Predicted churn", format="percent"),
        "actual": st.column_config.NumberColumn("Actual churn", format="percent"),
        "at_risk": st.column_config.NumberColumn("Value at risk", format="dollar", step=1),
    })


@st.cache_data(max_entries=100, show_spinner=False)
def replan(run_id, effect, _df):
    """Best plan when every offer works effect times as well as assumed. Cached per model run."""
    plan, _ = allocate_portfolio(_df, *build_strategy_candidates(_df, effect))
    return simulate_impact(plan, effect)["net_risk_adjusted"], int((plan["recommended_strategy"] != "no_action").sum())


def show_what_if(df, metadata):
    st.subheader("What if offers work less well than assumed?")
    st.caption(f"Covers all {len(df):,} test customers. The filters above do not change this page.")
    effect = st.slider("How well offers really work, compared with the assumption", 0, 100, 100, step=10,
                       format="%d%%", key="effect") / 100

    base = simulate_impact(df)
    # Gain scales with the effect while cost and penalty stay, so break-even is a ratio.
    fixed = base["total_strategy_cost"] + base["risk_penalty_total"]
    gain = base["total_retention_gain"]
    keep = simulate_impact(df, effect)["net_risk_adjusted"]
    best, targeted = replan(metadata["run_id"], effect, df)

    current, replanned, reach, even = st.columns(4)
    current.metric("Keep the current plan", money(keep), border=True)
    replanned.metric("Replan for this effect", money(best), border=True,
                     help="The best plan if this effect were known in advance.")
    reach.metric("Offers after replanning", f"{targeted:,}", border=True)
    even.metric("Current plan breaks even at", f"{fixed / gain:.0%}" if gain else "N/A", border=True,
                help="Below this share of the assumed effect, the current plan loses money.")

    levels = [step / 10 for step in range(11)]
    curve = pd.DataFrame([
        {"effect": level, "Keep the current plan": simulate_impact(df, level)["net_risk_adjusted"],
         "Replan": replan(metadata["run_id"], level, df)[0]}
        for level in levels
    ])
    fig = px.line(curve.melt("effect", var_name="plan", value_name="net"), x="effect", y="net", color="plan",
                  labels={"effect": "Offer effect compared with the assumption", "net": "Net value", "plan": ""})
    fig.update_traces(line_width=2, hovertemplate="%{fullData.name}: %{y:$,.0f}<extra></extra>")
    fig.add_vline(x=effect, line_width=1.5, line_dash="dash", line_color="#9c9c9c")
    fig.update_layout(height=380, hovermode="x unified", margin=dict(t=30, b=10, l=10, r=10),
                      xaxis_tickformat=".0%", yaxis_tickformat="$,.0f",
                      legend=dict(orientation="h", y=1.1, x=0))
    st.plotly_chart(fig, width="stretch", config={"displayModeBar": False})
    st.caption("This weakens every offer by the same amount. In reality offers would differ, "
               "and only a trial with a comparison group can show by how much.")


def show_model(df, metadata):
    metrics = metadata["metrics"]
    st.subheader("How good are the risk scores?")
    st.caption(f"Measured on all {len(df):,} test customers. The filters above do not change this page.")
    caught, right, ranking, error = st.columns(4)
    caught.metric("Leavers caught", f"{metrics['recall']:.0%}", border=True,
                  help="Share of customers who left that had a risk of 50% or more (recall).")
    right.metric("Correct warnings", f"{metrics['precision']:.0%}", border=True,
                 help="Share of customers with a risk of 50% or more who did leave (precision).")
    ranking.metric("Ranking quality", f"{metrics['roc_auc']:.2f}", border=True,
                   help="ROC-AUC. 0.5 is guessing and 1.0 is perfect.")
    error.metric("Probability error", f"{metrics['brier_score']:.3f}", border=True,
                 help="Brier score. Lower is better.")

    st.subheader("Offer rules")
    st.caption("These numbers are assumptions. Places are a share of all customers.")
    used = df["recommended_strategy"].value_counts()
    rules = pd.DataFrame([
        {"offer": OFFER_NAMES[name], "cost": rule["cost"], "effect": rule["effectiveness"],
         "penalty": rule["risk_penalty"], "places": max(1, math.ceil(len(df) * rule["cap_percent"])),
         "used": int(used.get(name, 0))}
        for name, rule in STRATEGIES.items() if name != "no_action"
    ])
    st.dataframe(rules, hide_index=True, width="stretch", column_config={
        "offer": "Offer",
        "cost": st.column_config.NumberColumn("Cost per customer", format="dollar", step=1),
        "effect": st.column_config.NumberColumn("Assumed effect", format="percent",
                                                help="Share of the value at risk that the offer is assumed to keep."),
        "penalty": st.column_config.NumberColumn("Base risk penalty", format="dollar", step=1),
        "places": "Places available", "used": "Places used",
    })
    st.caption(
        "Test customers are a random sample of a telecom dataset, with bills multiplied by "
        f"{FINTECH_SCALE} to look like bank amounts. Churn risk is read as the chance of leaving "
        f"within a month, and future revenue is discounted by {ANNUAL_DISCOUNT_RATE:.0%} a year. "
        f"Model run {metadata['run_id'][:12]}, trained {metadata['trained_at_utc'][:10]}."
    )


# ---------- PAGE ----------

st.set_page_config(page_title="FinPulse", page_icon=":material/monitoring:", layout="wide")
require_login()

try:
    df, metadata = load_snapshot()
    show_header(df)
    rows = show_filters(df)
    if rows.empty:
        st.info("No customers match these filters. Lower the minimum risk or pick another segment or offer.")
        st.stop()
    show_headline(rows)
    offers, customers, segments, what_if, model = st.tabs(
        ["Offers", "Customers", "Segments", "What if", "Model and rules"])
    with offers:
        show_offers(rows)
    with customers:
        show_customers(rows)
    with segments:
        show_segments(rows)
    with what_if:
        show_what_if(df, metadata)
    with model:
        show_model(df, metadata)
except Exception:
    ref_id = uuid.uuid4().hex[:8]
    logger.exception("Pipeline failure (ref %s)", ref_id)
    st.error(f"Pipeline failed (ref ID {ref_id}). Please contact support.")
