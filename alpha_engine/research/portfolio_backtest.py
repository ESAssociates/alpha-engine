"""Portfolio-level historical simulation of the composite model.

Runs :class:`CompositeScoreStrategy` per asset through the existing
event-driven backtester, then pools the trades into one record. Each
asset is simulated independently, which means portfolio-level limits
(max concurrent positions, total exposure) are NOT enforced here — the
pooled result answers "did these entry rules have an edge?", not "what
would the account curve have looked like?".

That distinction is deliberate and important: conflating the two hides
whether a disappointing result came from the signal or from the sizing.
"""

from __future__ import annotations

from datetime import datetime

import pandas as pd
from pydantic import BaseModel, Field

from alpha_engine.backtesting.engine import Backtester
from alpha_engine.config import Parameters
from alpha_engine.core.logging import get_logger
from alpha_engine.core.side import Side
from alpha_engine.research.composite_strategy import CompositeScoreStrategy
from alpha_engine.research.panel import ScorePanel, short_scores, tradeable_mask

log = get_logger(__name__)


class PooledTrade(BaseModel):
    """One simulated trade, kept so results can be checked by date and coin."""

    symbol: str
    entry_ts: datetime
    exit_ts: datetime
    r_multiple: float
    bars_held: int
    exit_reason: str
    regime: str


class PooledResult(BaseModel):
    """Trade statistics pooled across every asset."""

    n_assets_traded: int = 0
    n_trades: int = 0
    win_rate: float = 0.0
    profit_factor: float = 0.0
    expectancy_r: float = 0.0
    avg_bars_held: float = 0.0
    total_fees_usd: float = 0.0
    exit_reasons: dict[str, int] = Field(default_factory=dict)
    by_regime: dict[str, dict[str, float]] = Field(default_factory=dict)
    trades: list[PooledTrade] = Field(default_factory=list)

    @property
    def sample_is_meaningful(self) -> bool:
        return self.n_trades >= 30


def run_composite_backtest(
    panel: ScorePanel,
    params: Parameters,
    start: pd.Timestamp | None = None,
    end: pd.Timestamp | None = None,
    side: Side = Side.LONG,
    scores: pd.DataFrame | None = None,
) -> PooledResult:
    """Simulate the composite entry rules across the whole panel.

    Args:
        panel: Point-in-time scores, ranks, prices, regimes.
        params: Full configuration (costs come from ``backtest``).
        start / end: Optional date bounds, used by walk-forward folds.
        side: Buy strong coins, or short weak ones.
        scores: Replaces the short scores, for controls. High is always
            "a better candidate". Shorts only; buys read the panel.
    """
    # Rank 1 is always "the best candidate for this side".
    if side is Side.LONG:
        side_scores, ranks = panel.composite, panel.rank
    else:
        side_scores = short_scores(panel, params) if scores is None else scores
        # Thin coins are removed before ranking, as the live rule does, so
        # they cannot take a place from a coin that could be traded.
        side_scores = side_scores.where(tradeable_mask(panel, params))
        ranks = side_scores.rank(axis=1, ascending=False, method="min")
    engine = Backtester(params.backtest)
    r_multiples: list[float] = []
    pnls: list[float] = []
    bars: list[int] = []
    fees = 0.0
    reasons: dict[str, int] = {}
    regime_buckets: dict[str, list[float]] = {}
    pooled: list[PooledTrade] = []
    assets_traded = 0

    # The regime that governed each decision, shifted forward so it can
    # be looked up by the resulting fill timestamp.
    decision_regime = panel.regime.shift(1)

    index = panel.composite.index
    if start is not None:
        index = index[index >= start]
    if end is not None:
        index = index[index <= end]
    if len(index) == 0:
        return PooledResult()

    for symbol in panel.composite.columns:
        close = panel.close[symbol].reindex(index).dropna()
        if close.empty:
            continue
        # NOTE: do NOT require min_history_bars of the SLICE. Eligibility
        # is already encoded in the panel — ineligible dates carry NaN
        # scores — and a walk-forward fold is deliberately shorter than
        # the history requirement. Checking the slice length made every
        # asset fail in every fold, producing zero trades and the false
        # impression that the regime gate was responsible.
        coin_scores = side_scores[symbol].reindex(close.index)
        if coin_scores.notna().sum() == 0:
            continue

        # True OHLC is required: stop and target detection depends on the
        # bar's high and low, not its close.
        ohlc = panel.bars.get(symbol)
        if ohlc is None:
            continue
        df = ohlc.reindex(close.index).reset_index()
        if "ts" not in df.columns:
            df = df.rename(columns={df.columns[0]: "ts"})

        strategy = CompositeScoreStrategy(
            scores=coin_scores,
            ranks=ranks[symbol].reindex(close.index),
            regime=panel.regime.reindex(close.index),
            params=params,
            side=side,
        )
        result = engine.run(df, strategy, symbol=symbol, timeframe=params.scoring.timeframe)
        if not result.trades:
            continue

        assets_traded += 1
        for trade in result.trades:
            r_multiples.append(trade.r_multiple)
            pnls.append(trade.pnl_usd)
            bars.append(trade.bars_held)
            fees += trade.fees_usd
            reasons[trade.exit_reason] = reasons.get(trade.exit_reason, 0) + 1
            # Attribute to the regime at the DECISION bar, not the fill
            # bar. Fills happen one bar later, and the regime can flip in
            # between — crediting a bear regime for a decision taken in a
            # bull one would misstate where the gate was actually applied.
            label = str(decision_regime.get(trade.entry_ts, "unknown"))
            regime_buckets.setdefault(label, []).append(trade.r_multiple)
            pooled.append(
                PooledTrade(
                    symbol=symbol,
                    entry_ts=trade.entry_ts,
                    exit_ts=trade.exit_ts,
                    r_multiple=trade.r_multiple,
                    bars_held=trade.bars_held,
                    exit_reason=trade.exit_reason,
                    regime=label,
                )
            )

    if not pnls:
        return PooledResult(n_assets_traded=assets_traded)

    wins = [p for p in pnls if p > 0]
    losses = [p for p in pnls if p <= 0]
    gross_profit = sum(wins)
    gross_loss = abs(sum(losses))

    by_regime = {
        label: {
            "n_trades": float(len(values)),
            "mean_r": float(sum(values) / len(values)),
            "win_rate": float(sum(1 for v in values if v > 0) / len(values)),
        }
        for label, values in regime_buckets.items()
    }

    return PooledResult(
        n_assets_traded=assets_traded,
        n_trades=len(pnls),
        win_rate=len(wins) / len(pnls),
        profit_factor=(gross_profit / gross_loss) if gross_loss > 0 else float("inf"),
        expectancy_r=sum(r_multiples) / len(r_multiples),
        avg_bars_held=sum(bars) / len(bars),
        total_fees_usd=fees,
        exit_reasons=reasons,
        by_regime=by_regime,
        trades=pooled,
    )
