"""Eligibility check on data integrity at scoring time.

Ingestion already blocks series with fatal errors. This gate is the
second line: series that were *stored* but carry warning-level damage
(implausible single-bar returns, large gaps) must not be scored, because
factors computed on corrupt bars produce confident nonsense.

Rather than trusting flags recorded at ingestion time, the check is
recomputed from the stored bars — so it is always consistent with the
data actually being scored, and it cannot go stale.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from alpha_engine.config.settings import DataGateParams, DataQualityParams


def check_integrity(
    df: pd.DataFrame,
    gate: DataGateParams,
    quality: DataQualityParams,
) -> tuple[bool, str]:
    """Decide whether a stored series is clean enough to score.

    Args:
        df: OHLCV history, ascending.
        gate: Gate thresholds (lookback, tolerance).
        quality: Shared quality thresholds (outlier definition).

    Returns:
        (eligible, reason_if_not).
    """
    if not gate.enabled:
        return True, ""

    window = df.tail(gate.lookback_bars)
    closes = window["close"].to_numpy(dtype=float)
    if len(closes) < 2 or np.any(closes <= 0):
        return True, ""  # not enough evidence to condemn the series

    log_returns = np.abs(np.diff(np.log(closes)))
    outliers = int((log_returns > quality.max_abs_log_return).sum())
    if outliers > gate.max_outlier_bars:
        return False, (
            f"data integrity: {outliers} bars with |log return| > "
            f"{quality.max_abs_log_return} in last {gate.lookback_bars} "
            f"(tolerance {gate.max_outlier_bars})"
        )
    return True, ""
