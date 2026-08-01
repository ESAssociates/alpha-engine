"""Metrics pinned to hand-computed values."""

from __future__ import annotations

import math
from datetime import datetime, timedelta, timezone

import pytest

from alpha_engine.backtesting.metrics import compute_metrics
from alpha_engine.backtesting.schemas import EquityPoint, TradeRecord

T0 = datetime(2026, 1, 1, tzinfo=timezone.utc)


def trade(pnl: float, bars_held: int = 5, fees: float = 2.0) -> TradeRecord:
    return TradeRecord(
        entry_ts=T0,
        exit_ts=T0 + timedelta(days=bars_held),
        entry_price=100.0,
        exit_price=100.0 + pnl / 10,
        quantity=10.0,
        pnl_usd=pnl,
        fees_usd=fees,
        bars_held=bars_held,
        exit_reason="target" if pnl > 0 else "stop",
        stop_price=90.0,
    )


def curve(values: list[float]) -> list[EquityPoint]:
    return [EquityPoint(ts=T0 + timedelta(days=i), equity=v) for i, v in enumerate(values)]


def test_trade_stats_hand_computed() -> None:
    trades = [trade(100), trade(200), trade(-50), trade(-150)]
    m = compute_metrics(trades, curve([10_000, 10_100]), 10_000, 365)
    assert m.n_trades == 4
    assert m.win_rate == pytest.approx(0.5)
    assert m.profit_factor == pytest.approx(300 / 200)
    assert m.expectancy_usd == pytest.approx(25.0)
    assert m.avg_winner_usd == pytest.approx(150.0)
    assert m.avg_loser_usd == pytest.approx(-100.0)
    assert m.total_fees_usd == pytest.approx(8.0)


def test_profit_factor_infinite_with_no_losers() -> None:
    m = compute_metrics([trade(100)], curve([10_000, 10_100]), 10_000, 365)
    assert math.isinf(m.profit_factor)


def test_max_drawdown_hand_computed() -> None:
    # Peak 12000 -> trough 9000 = 25% drawdown
    m = compute_metrics([], curve([10_000, 12_000, 9_000, 11_000]), 10_000, 365)
    assert m.max_drawdown_pct == pytest.approx(25.0)


def test_total_return_and_cagr() -> None:
    # +21% over exactly 2 years (730.5 days) -> CAGR = sqrt(1.21)-1 = 10%
    points = [
        EquityPoint(ts=T0, equity=10_000),
        EquityPoint(ts=T0 + timedelta(days=730.5), equity=12_100),
    ]
    m = compute_metrics([], points, 10_000, 365)
    assert m.total_return_pct == pytest.approx(21.0)
    assert m.cagr_pct == pytest.approx(10.0, abs=0.05)


def test_sharpe_zero_for_flat_curve() -> None:
    m = compute_metrics([], curve([10_000] * 10), 10_000, 365)
    assert m.sharpe == 0.0
    assert m.max_drawdown_pct == 0.0


def test_sortino_ignores_upside_volatility() -> None:
    # Alternating gains, never a down bar -> downside vol = 0 -> sortino 0 by convention
    m = compute_metrics([], curve([10_000, 10_100, 10_150, 10_300]), 10_000, 365)
    assert m.sortino == 0.0
    assert m.sharpe > 0


def test_empty_inputs_safe() -> None:
    m = compute_metrics([], [], 10_000, 365)
    assert m.n_trades == 0
    assert m.total_return_pct == 0.0
