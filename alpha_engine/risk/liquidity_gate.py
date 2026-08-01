"""Capacity constraints: can this position actually be traded?

Liquidity appears three times in this platform, deliberately, because
"liquid" means different things at different stages:

- UNIVERSE filter — global turnover from the listings provider. Answers
  "is this a real, liquid asset anywhere?"
- FACTOR — venue history, scored. Answers "is this attractive?"
- GATE (here) — venue history, hard constraint. Answers "can I get in
  and out on the exchange I would actually trade on?"

Keeping them separate matters. Venue volume is a small fraction of
global volume, so a floor calibrated for global turnover would reject
perfectly liquid majors — which is exactly the bug this module was
fixed for. The floor here is a dead-listing check; genuine capacity
control comes from the participation cap.
"""

from __future__ import annotations

import pandas as pd

from alpha_engine.config.settings import LiquidityGateParams


def average_daily_dollar_volume(df: pd.DataFrame, lookback_bars: int) -> float:
    """Mean close x volume over the lookback window."""
    window = df.tail(lookback_bars)
    if window.empty:
        return 0.0
    return float((window["close"] * window["volume"]).mean())


def check_capacity(
    df: pd.DataFrame,
    intended_size_usd: float,
    params: LiquidityGateParams,
) -> tuple[bool, float, str]:
    """Test an intended position against real trading capacity.

    Args:
        df: OHLCV history for the asset.
        intended_size_usd: Size the risk model wants to take.
        params: Gate thresholds.

    Returns:
        (allowed, max_allowed_size_usd, reason_if_blocked)

        ``max_allowed_size_usd`` is the participation-capped size, so
        callers may shrink a position rather than drop it entirely.
    """
    if not params.enabled:
        return True, intended_size_usd, ""

    adv = average_daily_dollar_volume(df, params.lookback_bars)
    if adv < params.min_adv_usd:
        return False, 0.0, (
            f"ADV ${adv:,.0f} below ${params.min_adv_usd:,.0f} minimum — "
            f"not researchable at any size"
        )

    cap = adv * params.max_participation_fraction
    if intended_size_usd > cap:
        return True, cap, (
            f"size trimmed to ${cap:,.0f} "
            f"({params.max_participation_fraction:.1%} of ${adv:,.0f} ADV)"
        )
    return True, intended_size_usd, ""
