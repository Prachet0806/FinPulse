# decision_engine/optimizer.py

import logging

import numpy as np
import pandas as pd

from decision_engine.eligibility import apply_eligibility_mask
from decision_engine.portfolio_allocator import allocate_portfolio
from decision_engine.risk_adjustment import calculate_risk_penalty
from decision_engine.strategy_library import STRATEGIES

logger = logging.getLogger(__name__)


def build_strategy_candidates(df: pd.DataFrame, effect_scale: float = 1.0) -> tuple[dict, dict]:
    """Calculate eligible risk-adjusted scenario values and costs for the allocator.

    effect_scale multiplies every assumed effectiveness, for what-if analysis.
    """
    strategy_net_values = {}
    strategy_costs = {}

    # Fail-closed numeric views: unknown churn -> no phantom gain, unknown CLV -> 0
    churn_gain = pd.to_numeric(
        df.get("churn_probability", pd.Series(np.nan, index=df.index)), errors="coerce"
    )
    clv_gain = pd.to_numeric(
        df.get("estimated_clv", pd.Series(np.nan, index=df.index)), errors="coerce"
    )
    valid_money = (
        churn_gain.between(0, 1) & np.isfinite(churn_gain)
        & (clv_gain >= 0) & np.isfinite(clv_gain)
    )
    churn_gain = churn_gain.where(valid_money, 0.0)
    clv_gain = clv_gain.where(valid_money, 0.0)

    for strategy, params in STRATEGIES.items():
        if strategy == "no_action":
            # Baseline value is 0
            strategy_net_values[strategy] = pd.Series(0.0, index=df.index)
            strategy_costs[strategy] = pd.Series(0.0, index=df.index)
            continue

        cost = params["cost"]
        effectiveness = params["effectiveness"] * effect_scale

        # 1. Base Expected Value = Gain - Cost
        base_net_value = (churn_gain * clv_gain * effectiveness) - cost

        # 2. Risk Adjustment (fail-closed inside: NaN churn -> max penalty)
        risk_penalty = calculate_risk_penalty(df, strategy, params)
        adjusted_value = base_net_value - risk_penalty

        # 3. Eligibility Rules (masks invalid targets with -inf)
        final_value = apply_eligibility_mask(df, strategy, adjusted_value)

        strategy_net_values[strategy] = final_value
        strategy_costs[strategy] = pd.Series(cost, index=df.index)

    return strategy_net_values, strategy_costs


def optimize_strategies_vectorized(df: pd.DataFrame) -> pd.DataFrame:
    """Allocate eligible strategies under the configured budget and caps."""
    logger.info("Running V2 Multi-Layer Decision Optimization...")
    df, summary = allocate_portfolio(df, *build_strategy_candidates(df))
    logger.info("Allocation summary: %s", summary)

    return df
