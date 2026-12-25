# 13 — Dashboard

`dashboard/app.py` is a Streamlit view of the **held-out evaluation snapshot**. It loads `data/processed/evaluation.parquet` and the local model bundle, verifies their run IDs match, and never trains on page load.

`FINPULSE_DASHBOARD_TOKEN` must be configured. The app asks for it on a login page before reading customer-level data, and **Lock** ends the session. This shared token is a local safeguard; deploy behind proper user authentication and authorization for real records.

Three filters (segment, offer, minimum churn risk) apply to the headline numbers and to every tab except **Model and rules**.

| Tab | What it answers |
|---|---|
| Offers | Net value and cost of each offer, and which customers get one |
| Customers | Every customer in the view. Selecting a row compares all offers for that customer |
| Segments | Predicted against actual churn, tenure, spend, and value at risk per segment |
| Model and rules | Model quality on the holdout, offer assumptions, and places used per offer |

Money figures come from the shared `simulate_impact` function and the allocator's `build_strategy_candidates`, so the page has no formula of its own. "Net value" is the risk-adjusted net. "Return on spend" divides it by offer cost: 0% is break-even, and N/A means no spend. "Value at risk" is `priority_score`.

Colors and the light and dark themes live in `.streamlit/config.toml`. The page follows the viewer's system setting. Run Streamlit from the repository root so it finds that file.

Values are scenario estimates, not observed retention impact, and the page says so above the numbers.
