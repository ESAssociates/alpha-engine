"""Portfolio-level correlation control.

Per-trade sizing answers "how much of this one?". It cannot answer "am I
making the same bet five times?" — and in crypto that question matters
more, because most altcoins are high-beta expressions of Bitcoin. Five
simultaneous altcoin longs each risking 1% is not 5% of risk spread
across five ideas; under a market-wide drawdown it behaves much closer
to a single 5% bet that all resolves the same way.

This gate measures the realized return correlation between a candidate
and everything already held, and refuses positions that would simply
concentrate an existing exposure.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from alpha_engine.config.settings import ConcentrationParams
from alpha_engine.core.logging import get_logger

log = get_logger(__name__)


def return_correlation(
    a: pd.Series, b: pd.Series, lookback_bars: int
) -> float:
    """Pearson correlation of log returns over the trailing window.

    Returns NaN when the overlapping history is too short to be
    meaningful — the caller must treat that as "unknown", never as
    "uncorrelated".
    """
    common = a.index.intersection(b.index)
    if len(common) < lookback_bars:
        return float("nan")
    window = common[-lookback_bars:]
    ra = np.log(a[window] / a[window].shift(1)).dropna()
    rb = np.log(b[window] / b[window].shift(1)).dropna()
    shared = ra.index.intersection(rb.index)
    if len(shared) < max(10, lookback_bars // 3):
        return float("nan")
    value = ra[shared].corr(rb[shared])
    return float(value) if pd.notna(value) else float("nan")


def check_concentration(
    candidate_close: pd.Series,
    held_closes: dict[str, pd.Series],
    params: ConcentrationParams,
) -> tuple[bool, str]:
    """Decide whether a candidate adds diversification or duplicates risk.

    Args:
        candidate_close: Close series for the proposed position.
        held_closes: symbol -> close series for positions already live.
        params: Gate thresholds.

    Returns:
        (allowed, reason_if_blocked)
    """
    if not params.enabled or not held_closes:
        return True, ""

    correlations: dict[str, float] = {}
    for symbol, series in held_closes.items():
        rho = return_correlation(candidate_close, series, params.lookback_bars)
        if not np.isnan(rho):
            correlations[symbol] = rho

    if not correlations:
        # Unknown correlation is not evidence of independence. With no
        # measurable relationship we allow the trade but say so.
        return True, "correlation unknown (insufficient overlapping history)"

    worst_symbol = max(correlations, key=lambda s: correlations[s])
    worst = correlations[worst_symbol]
    if worst > params.max_pairwise_correlation:
        return False, (
            f"correlation {worst:.2f} with open {worst_symbol} exceeds "
            f"{params.max_pairwise_correlation:.2f} — same bet, not a new one"
        )

    average = float(np.mean(list(correlations.values())))
    if average > params.max_average_correlation:
        return False, (
            f"average correlation {average:.2f} with {len(correlations)} open "
            f"position(s) exceeds {params.max_average_correlation:.2f} — "
            f"portfolio is concentrating"
        )
    return True, ""
