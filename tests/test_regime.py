"""Regime classifier: each state reachable, insufficient data rejected."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone

import numpy as np
import pandas as pd
import pytest

from alpha_engine.config.settings import RegimeParams
from alpha_engine.core.exceptions import DataQualityError
from alpha_engine.scoring.regime import classify_regime
from alpha_engine.scoring.schemas import Regime

T0 = datetime(2026, 1, 1, tzinfo=timezone.utc)
PARAMS = RegimeParams(symbol="BTC", sma_fast=5, sma_slow=20)


def df_from_closes(closes: list[float]) -> pd.DataFrame:
    n = len(closes)
    return pd.DataFrame(
        {
            "ts": [T0 + timedelta(days=i) for i in range(n)],
            "open": closes, "high": closes, "low": closes, "close": closes,
            "volume": [1.0] * n,
        }
    )


def test_bull_regime_in_uptrend() -> None:
    state = classify_regime(df_from_closes(list(100 + np.arange(40.0))), PARAMS)
    assert state.regime is Regime.BULL
    assert state.close > state.sma_slow


def test_bear_regime_in_downtrend() -> None:
    state = classify_regime(df_from_closes(list(200 - np.arange(40.0))), PARAMS)
    assert state.regime is Regime.BEAR


def test_neutral_regime_on_recovery_above_slow_sma() -> None:
    """Price pops above the slow SMA but fast SMA still below -> NEUTRAL."""
    closes = [*(200 - np.arange(30.0)), 200.0]  # decline, one-bar bounce
    state = classify_regime(df_from_closes(closes), PARAMS)
    assert state.regime is Regime.NEUTRAL


def test_insufficient_history_raises() -> None:
    with pytest.raises(DataQualityError):
        classify_regime(df_from_closes([100.0] * 10), PARAMS)


def test_fast_sma_must_be_smaller() -> None:
    with pytest.raises(ValueError):
        RegimeParams(symbol="BTC", sma_fast=200, sma_slow=50)
