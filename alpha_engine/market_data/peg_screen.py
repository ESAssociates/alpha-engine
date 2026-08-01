"""Behavioural detection of pegged assets.

Why this exists: a hardcoded stablecoin symbol list cannot keep up with
new launches, and pegged assets are actively dangerous to a factor model.
Glued to their peg they earn near-perfect scores on a volatility factor
(low vol = good) and can post flawless trend readings from noise around
$1 — so they float to the top of the ranking while offering no tradeable
upside whatsoever.

The screen therefore asks what an asset DOES:
    1. Is its realized volatility implausibly low for crypto?
    2. Does its price stay glued within a narrow band of its own median?

Both must hold. This catches USD stablecoins, EUR stablecoins, tokenized
gold, and anything else pegged — including tokens that do not exist yet.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from alpha_engine.config.settings import PegScreenParams


def is_pegged(df: pd.DataFrame, params: PegScreenParams) -> tuple[bool, str]:
    """Decide whether a price series behaves like a pegged asset.

    Args:
        df: OHLCV frame, ascending, with a ``close`` column.
        params: Screen thresholds from configuration.

    Returns:
        (pegged, reason). ``reason`` is empty when not pegged, and states
        the evidence when it is — the screen must be explainable.
    """
    if not params.enabled:
        return False, ""

    closes = df["close"].tail(params.lookback_bars).to_numpy(dtype=float)
    if len(closes) < params.lookback_bars or np.any(closes <= 0):
        return False, ""  # insufficient evidence: never exclude on a guess

    log_returns = np.diff(np.log(closes))
    annualized_vol = float(log_returns.std(ddof=1) * np.sqrt(365))
    if annualized_vol >= params.max_annualized_vol:
        return False, ""

    median = float(np.median(closes))
    if median <= 0:
        return False, ""
    within_band = np.abs(closes / median - 1.0) <= params.peg_band_fraction
    band_fraction = float(within_band.mean())
    if band_fraction < params.min_bars_within_band:
        return False, ""

    return True, (
        f"pegged: annualized vol {annualized_vol:.1%} < "
        f"{params.max_annualized_vol:.0%} and {band_fraction:.0%} of bars "
        f"within {params.peg_band_fraction:.0%} of median {median:,.4f}"
    )
