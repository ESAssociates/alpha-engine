"""Performance metrics computed from trades and the equity curve.

Every metric here is standard and hand-verifiable; tests pin them to
hand-computed values so the definitions can never silently drift.
"""

from __future__ import annotations

import math
from collections.abc import Sequence

import numpy as np

from alpha_engine.backtesting.schemas import BacktestMetrics, EquityPoint, TradeRecord


def compute_metrics(
    trades: Sequence[TradeRecord],
    curve: Sequence[EquityPoint],
    initial_capital: float,
    annualization_days: int,
) -> BacktestMetrics:
    """Aggregate all performance statistics.

    Args:
        trades: Completed trades.
        curve: Mark-to-market equity per bar.
        initial_capital: Starting equity.
        annualization_days: 365 for crypto.
    """
    m = BacktestMetrics()
    m.n_trades = len(trades)

    if trades:
        winners = [t.pnl_usd for t in trades if t.pnl_usd > 0]
        losers = [t.pnl_usd for t in trades if t.pnl_usd <= 0]
        gross_profit = sum(winners)
        gross_loss = abs(sum(losers))
        m.win_rate = len(winners) / len(trades)
        m.profit_factor = gross_profit / gross_loss if gross_loss > 0 else math.inf
        m.expectancy_usd = sum(t.pnl_usd for t in trades) / len(trades)
        m.avg_winner_usd = gross_profit / len(winners) if winners else 0.0
        m.avg_loser_usd = -gross_loss / len(losers) if losers else 0.0
        m.avg_bars_held = sum(t.bars_held for t in trades) / len(trades)
        m.total_fees_usd = sum(t.fees_usd for t in trades)

    if curve:
        final = curve[-1].equity
        m.total_return_pct = (final / initial_capital - 1) * 100

        elapsed_days = max((curve[-1].ts - curve[0].ts).days, 1)
        years = elapsed_days / 365.25
        if years > 0 and final > 0:
            m.cagr_pct = ((final / initial_capital) ** (1 / years) - 1) * 100

        equities = np.array([p.equity for p in curve], dtype=float)
        m.max_drawdown_pct = _max_drawdown_pct(equities)

        returns = np.diff(equities) / equities[:-1]
        m.sharpe = _annualized_ratio(returns, annualization_days, downside_only=False)
        m.sortino = _annualized_ratio(returns, annualization_days, downside_only=True)

    return m


def _max_drawdown_pct(equities: np.ndarray) -> float:
    """Largest peak-to-trough decline, as a positive percentage."""
    peaks = np.maximum.accumulate(equities)
    drawdowns = (peaks - equities) / peaks
    return float(drawdowns.max()) * 100


def _annualized_ratio(
    returns: np.ndarray, annualization_days: int, downside_only: bool
) -> float:
    """Sharpe (all volatility) or Sortino (downside volatility) ratio.

    Risk-free rate is taken as zero, standard for crypto research.
    """
    if len(returns) < 2:
        return 0.0
    mean = returns.mean()
    if downside_only:
        downside = returns[returns < 0]
        vol = downside.std(ddof=1) if len(downside) >= 2 else 0.0
    else:
        vol = returns.std(ddof=1)
    if vol == 0:
        return 0.0
    return float(mean / vol * math.sqrt(annualization_days))
