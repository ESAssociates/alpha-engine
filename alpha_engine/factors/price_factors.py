"""The five OHLCV-derived factors.

Each is deliberately simple and explainable: a portfolio manager should be
able to state in one sentence why the factor scored what it scored.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from alpha_engine.config.settings import (
    LiquidityFactorParams,
    MomentumFactorParams,
    TrendFactorParams,
    VolatilityFactorParams,
    VolumeFactorParams,
)
from alpha_engine.factors.base import Factor


class TrendFactor(Factor):
    """SMA structure: how bullishly the moving averages are stacked.

    Raw value in [0, 1]: the fraction of five bullish conditions that hold
    (price>SMAshort, price>SMAmid, price>SMAlong, SMAshort>SMAmid,
    SMAmid>SMAlong). 1.0 = fully stacked uptrend, 0.0 = fully bearish.
    """

    name = "trend"
    higher_is_better = True

    def __init__(self, params: TrendFactorParams) -> None:
        self._p = params

    def compute(self, df: pd.DataFrame) -> pd.Series:
        close = df["close"]
        s = close.rolling(self._p.sma_short).mean()
        m = close.rolling(self._p.sma_mid).mean()
        long_ma = close.rolling(self._p.sma_long).mean()
        conditions = [
            close > s,
            close > m,
            close > long_ma,
            s > m,
            m > long_ma,
        ]
        raw = sum(c.astype(float) for c in conditions) / len(conditions)
        raw[long_ma.isna()] = np.nan  # warmup: longest SMA undefined
        return raw


class MomentumFactor(Factor):
    """Multi-horizon risk-adjusted momentum.

    Raw value: average simple return over the configured horizons, divided
    by realized volatility over ``vol_lookback`` bars. Dividing by vol
    rewards steady advances over single-candle spikes.
    """

    name = "momentum"
    higher_is_better = True

    def __init__(self, params: MomentumFactorParams) -> None:
        self._p = params

    def compute(self, df: pd.DataFrame) -> pd.Series:
        close = df["close"]
        horizon_returns = [close / close.shift(h) - 1 for h in self._p.horizons]
        avg_return = sum(horizon_returns) / len(horizon_returns)
        vol = np.log(close / close.shift(1)).rolling(self._p.vol_lookback).std()
        raw = avg_return / vol.replace(0.0, np.nan)
        return raw


class VolumeFactor(Factor):
    """Participation: is trading interest rising or fading?

    Raw value: short-window average volume over long-window average,
    minus 1. Positive = above-baseline participation.
    """

    name = "volume"
    higher_is_better = True

    def __init__(self, params: VolumeFactorParams) -> None:
        self._p = params

    def compute(self, df: pd.DataFrame) -> pd.Series:
        vol = df["volume"]
        short = vol.rolling(self._p.short_window).mean()
        long = vol.rolling(self._p.long_window).mean()
        return short / long.replace(0.0, np.nan) - 1


class VolatilityFactor(Factor):
    """Annualized realized volatility of log returns.

    LOWER is better: among candidates that pass every other test, the one
    with calmer price action offers better risk-adjusted entry.
    """

    name = "volatility"
    higher_is_better = False

    def __init__(self, params: VolatilityFactorParams) -> None:
        self._p = params

    def compute(self, df: pd.DataFrame) -> pd.Series:
        log_ret = np.log(df["close"] / df["close"].shift(1))
        return log_ret.rolling(self._p.lookback).std() * np.sqrt(
            self._p.annualization_days
        )


class LiquidityFactor(Factor):
    """Rolling mean daily dollar volume (close x volume).

    Higher is better: liquidity is capacity — how much size a swing
    position can carry without moving the market.
    """

    name = "liquidity"
    higher_is_better = True

    def __init__(self, params: LiquidityFactorParams) -> None:
        self._p = params

    def compute(self, df: pd.DataFrame) -> pd.Series:
        return (df["close"] * df["volume"]).rolling(self._p.window).mean()
