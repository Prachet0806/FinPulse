# 13 — Dashboard

`dashboard/app.py` is a Streamlit view of the **held-out evaluation snapshot**. It loads `data/processed/evaluation.parquet` and the local model bundle, verifies their run IDs match, and never trains on page load.

`FINPULSE_DASHBOARD_TOKEN` must be configured. The app asks for it on a login page before reading customer-level data, and **Lock** ends the session. This shared token is a local safeguard; deploy behind proper user authentication and authorization for real records.

Three filters (segment, offer, minimum churn risk) apply to the headline numbers and to every tab except **What if** and **Model and rules**, which cover all holdout customers. **Why they leave** and **Who to contact** use only the segment filter, because filtering by risk or offer would distort observed churn.

| Tab | What it answers |
|---|---|
| Offers | Net value and cost of each offer, and which customers get one |
| Customers | Every customer in the view. Selecting a row compares all offers for that customer |
| Segments | A short description of each segment, predicted against actual churn, tenure, spend, and value at risk |
| Why they leave | Observed churn by tenure, contract, internet service, payment method, and tech support, and whether each gap remains within the same contract type |
| Who to contact | Leavers reached and missed for a team size or a risk cutoff |
| What if | Net value when offers work 0–100% as well as assumed, for the current plan and for a new plan made for that effect, plus the break-even point |
| Model and rules | Model quality on the holdout, offer assumptions, and places used per offer |

Money figures come from the shared `simulate_impact` function and the allocator's `build_strategy_candidates`, so the page has no copy of the money formula. The what-if slider passes `effect_scale` to both; new plans are cached per model run. "Net value" is the risk-adjusted net. "Return on spend" divides it by offer cost: 0% is break-even, and N/A means no spend. "Value at risk" is `priority_score`.

The **Excel** button downloads summary tables for all holdout customers. It contains no customer IDs. See [Insights](16-insights.md) for written findings.

Colors and the light and dark themes live in `.streamlit/config.toml`. The page follows the viewer's system setting. Run Streamlit from the repository root so it finds that file.

Values are scenario estimates, not observed retention impact, and the page says so above the numbers.
