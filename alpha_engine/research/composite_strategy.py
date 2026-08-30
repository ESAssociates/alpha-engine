"""The production ranking model, expressed as a backtestable strategy.

Until this existed, the platform's actual decision rule had never been
simulated on historical data (audit finding C-1). The MA-cross baseline
was the only thing the backtester could run, which meant the engine was
validated but the model was not.

This strategy reproduces the live logic exactly:

    enter when   rank ≤ top_n
                 AND composite ≥ min_composite[regime on that date]
    stop         entry - stop_atr_mult * ATR(atr_period)
    target       entry + target_risk_reward * (entry - stop)

Scores and regime labels are supplied as point-in-time series from
:mod:`alpha_engine.research.panel`, so no future information enters. The
backtest engine then applies its own next-open fills, fees, slippage,
and stop-first rule.
"""

from __future__ import annotations

import pandas as pd

from alpha_engine.backtesting.schemas import Signal, SignalAction
from alpha_engine.backtesting.strategy import Strategy, atr, is_usable_atr
from alpha_engine.config.settings import SignalParams


class CompositeScoreStrategy(Strategy):
    """Trades the composite ranking under the regime gate."""

    name = "composite"

    def __init__(
        self,
        scores: pd.Series,
        ranks: pd.Series,
        regime: pd.Series,
        params: SignalParams,
    ) -> None:
        """Args:
        scores: Composite score indexed by bar timestamp, for THIS asset.
        ranks: Cross-sectional rank on each date, for THIS asset.
        regime: Regime label per date (shared across assets).
        params: Live signal parameters — the same object production uses.
        """
        self._scores = scores
        self._ranks = ranks
        self._regime = regime
        self._p = params

    def on_bar(self, history: pd.DataFrame, in_position: bool) -> Signal | None:
        if in_position:
            return None                      # exits are the engine's job

        ts = history["ts"].iloc[-1]
        score = self._scores.get(ts)
        rank = self._ranks.get(ts)
        regime = self._regime.get(ts)
        if score is None or pd.isna(score) or regime is None:
            return None
        if rank is None or pd.isna(rank) or rank > self._p.top_n:
            return None

        threshold = self._p.min_composite.get(str(regime))
        if threshold is None or score < threshold:
            return None

        price = float(history["close"].iloc[-1])
        bar_atr = atr(history, self._p.atr_period)
        if not is_usable_atr(bar_atr):
            return None
        stop = price - self._p.stop_atr_mult * bar_atr
        if stop <= 0:
            return None
        target = price + self._p.target_risk_reward * (price - stop)

        return Signal(
            action=SignalAction.ENTER_LONG,
            stop_price=stop,
            target_price=target,
            reason=f"composite {score:.0f} rank {rank:.0f} in {regime}",
        )
