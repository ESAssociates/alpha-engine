"""The production ranking model, expressed as a backtestable strategy.

Until this existed, the platform's actual decision rule had never been
simulated on historical data (audit finding C-1). The MA-cross baseline
was the only thing the backtester could run, which meant the engine was
validated but the model was not.

This strategy reproduces the live logic exactly, because both sides call
:mod:`alpha_engine.signals.rules`:

    long    the best top_n coins, composite ≥ signals.min_composite[regime]
            stop below entry, target above
    short   the best top_n coins to short among those that trade enough,
            short score ≥ shorts.min_score[regime]
            stop above entry, target below

Scores and regime labels are supplied as point-in-time series from
:mod:`alpha_engine.research.panel`, so no future information enters. The
backtest engine then applies its own next-open fills, fees, slippage,
and stop-first rule.
"""

from __future__ import annotations

import pandas as pd

from alpha_engine.backtesting.schemas import Signal, SignalAction
from alpha_engine.backtesting.strategy import Strategy, atr, is_usable_atr
from alpha_engine.config import Parameters
from alpha_engine.core.side import Side
from alpha_engine.signals.rules import entry_rule, trade_levels


class CompositeScoreStrategy(Strategy):
    """Trades the composite ranking under the regime gate."""

    name = "composite"

    def __init__(
        self,
        scores: pd.Series,
        ranks: pd.Series,
        regime: pd.Series,
        params: Parameters,
        side: Side = Side.LONG,
    ) -> None:
        """Args:
        scores: Score for ``side``, indexed by bar timestamp, for THIS asset.
        ranks: Cross-sectional rank on each date, for THIS asset, where 1
            is the best candidate for ``side``.
        regime: Regime label per date (shared across assets).
        params: Live parameters — the same object production uses.
        side: Which direction to trade.
        """
        self._scores = scores
        self._ranks = ranks
        self._regime = regime
        self._geometry = params.signals
        self._rule = entry_rule(params, side)

    def on_bar(self, history: pd.DataFrame, in_position: bool) -> Signal | None:
        if in_position:
            return None                      # exits are the engine's job

        ts = history["ts"].iloc[-1]
        score = self._scores.get(ts)
        rank = self._ranks.get(ts)
        regime = self._regime.get(ts)
        if score is None or pd.isna(score) or regime is None:
            return None
        if rank is None or pd.isna(rank) or rank > self._rule.top_n:
            return None
        if not self._rule.allows(float(score), str(regime)):
            return None

        price = float(history["close"].iloc[-1])
        bar_atr = atr(history, self._geometry.atr_period)
        if not is_usable_atr(bar_atr):
            return None
        side = self._rule.side
        levels = trade_levels(
            side, price, bar_atr,
            self._geometry.stop_atr_mult, self._geometry.target_risk_reward,
        )
        if levels is None:
            return None
        stop, target = levels

        return Signal(
            action=SignalAction.ENTER_LONG if side is Side.LONG else SignalAction.ENTER_SHORT,
            stop_price=stop,
            target_price=target,
            reason=f"composite {score:.0f} rank {rank:.0f} in {regime}",
        )
