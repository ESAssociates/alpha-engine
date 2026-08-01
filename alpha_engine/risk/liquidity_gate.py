"""Capacity constraints: can this position actually be traded?

Liquidity appears twice in this platform, deliberately:

- as a FACTOR, where more liquidity earns a better score, and
- as a GATE (here), where insufficient liquidity is disqualifying.

They answer different questions. The factor asks "is this attractive?";
the gate asks "could I get in and out without moving the market against
myself?" A setup that scores 95 on every factor is worthless if exiting
it means being most of a day's volume.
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
