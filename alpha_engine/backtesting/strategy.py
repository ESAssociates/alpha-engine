"""Strategy interface and the baseline reference strategy.

Contract: ``on_bar`` receives history up to AND INCLUDING the current bar
close — nothing later. The engine executes any returned signal at the NEXT
bar's open. A strategy that needs future data cannot be expressed here,
which is the point.
"""

from __future__ import annotations

from abc import ABC, abstractmethod

import numpy as np
import pandas as pd

from alpha_engine.backtesting.schemas import Signal, SignalAction


class Strategy(ABC):
    """Base class for all backtestable strategies."""

    name: str = "strategy"

    @abstractmethod
    def on_bar(self, history: pd.DataFrame, in_position: bool) -> Signal | None:
        """Decide on the close of the latest bar in ``history``.

        Args:
            history: DataFrame with columns [ts, open, high, low, close,
                volume], rows 0..now. The last row is the current bar.
            in_position: Whether a long position is currently open.

        Returns:
            A Signal, or None to do nothing.
        """


def is_usable_atr(value: float) -> bool:
    """True when an ATR reading can safely size a stop.

    ``not value or value <= 0`` is NOT sufficient: NaN is truthy and
    ``nan <= 0`` is False, so a NaN ATR slips through both checks and
    produces NaN stop and target prices. Those then fail schema
    validation at the last moment — or worse, would size a position
    against a meaningless number. Found by
    ``test_study_compares_all_candidates``.
    """
    return bool(np.isfinite(value)) and value > 0


def atr(history: pd.DataFrame, period: int) -> float:
    """Average True Range (Wilder) of the last ``period`` bars."""
    high, low, close = history["high"], history["low"], history["close"]
    prev_close = close.shift(1)
    tr = pd.concat(
        [high - low, (high - prev_close).abs(), (low - prev_close).abs()], axis=1
    ).max(axis=1)
    return float(tr.rolling(period).mean().iloc[-1])


class MovingAverageCrossStrategy(Strategy):
    """Baseline: fast/slow SMA cross with ATR stop and fixed R:R target.

    This exists to validate the engine and to serve as the performance
    floor every real strategy must beat. It is NOT a recommendation.
    """

    name = "ma_cross"

    def __init__(
        self,
        fast_period: int,
        slow_period: int,
        atr_period: int,
        stop_atr_mult: float,
        target_risk_reward: float,
    ) -> None:
        if fast_period >= slow_period:
            raise ValueError("fast_period must be < slow_period")
        self.fast = fast_period
        self.slow = slow_period
        self.atr_period = atr_period
        self.stop_mult = stop_atr_mult
        self.target_rr = target_risk_reward

    def on_bar(self, history: pd.DataFrame, in_position: bool) -> Signal | None:
        if len(history) < self.slow + 1:
            return None

        close = history["close"]
        fast_now = close.iloc[-self.fast :].mean()
        slow_now = close.iloc[-self.slow :].mean()
        fast_prev = close.iloc[-self.fast - 1 : -1].mean()
        slow_prev = close.iloc[-self.slow - 1 : -1].mean()

        crossed_up = fast_prev <= slow_prev and fast_now > slow_now
        crossed_down = fast_prev >= slow_prev and fast_now < slow_now

        if in_position and crossed_down:
            return Signal(action=SignalAction.EXIT, reason="fast crossed below slow")

        if not in_position and crossed_up:
            price = float(close.iloc[-1])
            bar_atr = atr(history, self.atr_period)
            if not is_usable_atr(bar_atr):
                return None
            stop = price - self.stop_mult * bar_atr
            if stop <= 0:
                return None
            target = price + self.target_rr * (price - stop)
            return Signal(
                action=SignalAction.ENTER_LONG,
                stop_price=stop,
                target_price=target,
                reason=f"SMA{self.fast} crossed above SMA{self.slow}",
            )
        return None
