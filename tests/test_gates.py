"""Liquidity capacity gate and data-integrity gate."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone

import numpy as np
import pandas as pd
import pytest

from alpha_engine.config.settings import DataGateParams, LiquidityGateParams
from alpha_engine.market_data.data_gate import check_integrity
from alpha_engine.risk.liquidity_gate import average_daily_dollar_volume, check_capacity

T0 = datetime(2026, 1, 1, tzinfo=timezone.utc)

LIQ = LiquidityGateParams(
    enabled=True,
    lookback_bars=30,
    min_adv_usd=5_000_000,
    max_participation_fraction=0.01,
)


def frame(closes: np.ndarray, volumes: np.ndarray) -> pd.DataFrame:
    n = len(closes)
    return pd.DataFrame(
        {
            "ts": [T0 + timedelta(days=i) for i in range(n)],
            "open": closes, "high": closes * 1.01, "low": closes * 0.99,
            "close": closes, "volume": volumes,
        }
    )


def liquid(n: int = 60, price: float = 100.0, dollar_vol: float = 50_000_000):
    closes = np.full(n, price)
    return frame(closes, np.full(n, dollar_vol / price))


# ---------------------------------------------------------------- liquidity


def test_adv_hand_computed() -> None:
    df = frame(np.array([10.0, 20.0]), np.array([100.0, 50.0]))
    # 10*100=1000, 20*50=1000 -> mean 1000
    assert average_daily_dollar_volume(df, 30) == pytest.approx(1000.0)


def test_illiquid_asset_rejected_outright() -> None:
    thin = liquid(dollar_vol=1_000_000)  # below the $5m floor
    allowed, size, reason = check_capacity(thin, 1_000.0, LIQ)
    assert not allowed
    assert size == 0.0
    assert "below" in reason and "minimum" in reason


def test_position_trimmed_to_participation_cap() -> None:
    """$50m ADV at 1% -> $500k cap; an oversized request is trimmed."""
    df = liquid(dollar_vol=50_000_000)
    allowed, size, reason = check_capacity(df, 900_000.0, LIQ)
    assert allowed
    assert size == pytest.approx(500_000.0)
    assert "trimmed" in reason


def test_normal_position_passes_untouched() -> None:
    df = liquid(dollar_vol=50_000_000)
    allowed, size, reason = check_capacity(df, 2_500.0, LIQ)
    assert allowed
    assert size == pytest.approx(2_500.0)
    assert reason == ""


def test_disabled_liquidity_gate_passes_everything() -> None:
    off = LIQ.model_copy(update={"enabled": False})
    allowed, size, _ = check_capacity(liquid(dollar_vol=1.0), 10_000.0, off)
    assert allowed and size == pytest.approx(10_000.0)


# ---------------------------------------------------------------- data gate


GATE = DataGateParams(enabled=True, lookback_bars=90, max_outlier_bars=2)


def clean_series(n: int = 120, seed: int = 3) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    closes = 100 * np.exp(np.cumsum(rng.normal(0, 0.03, n)))
    return frame(closes, np.full(n, 1e6))


def test_clean_series_passes(params) -> None:
    ok, reason = check_integrity(clean_series(), GATE, params.data_quality)
    assert ok and reason == ""


def test_series_with_many_outliers_excluded(params) -> None:
    """LIT-style damage: repeated >100% single-bar moves."""
    df = clean_series()
    # copy=True: newer pandas returns a read-only view
    closes = df["close"].to_numpy(copy=True)
    for i in (20, 40, 60, 80):       # 4 spikes > tolerance of 2
        closes[i] = closes[i - 1] * 4.0
    df["close"] = closes
    ok, reason = check_integrity(df, GATE, params.data_quality)
    assert not ok
    assert "data integrity" in reason


def test_isolated_outlier_tolerated(params) -> None:
    """One violent-but-real move must not disqualify an asset."""
    df = clean_series()
    # copy=True: newer pandas returns a read-only view
    closes = df["close"].to_numpy(copy=True)
    closes[50] = closes[49] * 2.5
    df["close"] = closes
    ok, _ = check_integrity(df, GATE, params.data_quality)
    assert ok


def test_disabled_data_gate_passes_everything(params) -> None:
    off = GATE.model_copy(update={"enabled": False})
    df = clean_series()
    # copy=True: newer pandas returns a read-only view
    closes = df["close"].to_numpy(copy=True)
    closes[10:20] = closes[9] * 10
    df["close"] = closes
    ok, _ = check_integrity(df, off, params.data_quality)
    assert ok
