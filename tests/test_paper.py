"""Paper-trading ledger: opening, dedupe, capacity, exits, stats."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone

import pytest

from alpha_engine.database.repository import upsert_asset, upsert_bars
from alpha_engine.market_data.schemas import Candle
from alpha_engine.signals.paper import PaperTrader
from alpha_engine.signals.schemas import TradeSignal

T0 = datetime(2026, 1, 1, tzinfo=timezone.utc)


def make_signal(symbol: str = "AAA", entry: float = 100.0) -> TradeSignal:
    return TradeSignal(
        symbol=symbol, created_at=T0, regime="bull",
        entry_price=entry, stop_price=entry * 0.9, target_price=entry * 1.2,
        risk_reward=2.0, composite_score=85.0, confidence=0.85,
        position_size_usd=1_000.0, position_fraction=0.1,
        expected_holding_bars=20, reasoning=["test"],
    )


def add_bars(session, symbol: str, rows: list[tuple[float, float, float, float]],
             start_offset_days: int = 1) -> None:
    """rows = (open, high, low, close), first bar AFTER T0."""
    from sqlalchemy import select

    from alpha_engine.database.models import Asset

    asset = session.scalar(select(Asset).where(Asset.symbol == symbol))
    candles = [
        Candle(
            ts=T0 + timedelta(days=start_offset_days + i),
            open=r[0], high=r[1], low=r[2], close=r[3], volume=1000.0,
        )
        for i, r in enumerate(rows)
    ]
    upsert_bars(session, asset.id, "1d", candles)
    session.commit()


@pytest.fixture()
def trader(params) -> PaperTrader:
    return PaperTrader(params)


def seed(session, *symbols: str) -> None:
    for s in symbols:
        upsert_asset(session, symbol=s, name=s)
    session.commit()


def test_open_from_signal(session, trader) -> None:
    seed(session, "AAA")
    opened = trader.open_from_signals(session, [make_signal()])
    assert len(opened) == 1
    assert opened[0].status == "open"
    assert opened[0].quantity == pytest.approx(10.0)  # $1000 / $100


def test_duplicate_symbol_not_reopened(session, trader) -> None:
    seed(session, "AAA")
    trader.open_from_signals(session, [make_signal()])
    opened = trader.open_from_signals(session, [make_signal()])
    assert opened == []
    assert len(trader.open_positions(session)) == 1


def test_max_concurrent_enforced(session, trader, params) -> None:
    symbols = [f"S{i}" for i in range(7)]
    seed(session, *symbols)
    signals = [make_signal(s) for s in symbols]
    opened = trader.open_from_signals(session, signals)
    assert len(opened) == params.risk.max_concurrent_positions


def test_stop_exit_conservative(session, trader) -> None:
    """Bar touches both stop (90) and target (120): stop must win."""
    seed(session, "AAA")
    trader.open_from_signals(session, [make_signal()])
    add_bars(session, "AAA", [(100, 125, 85, 110)])
    closed = trader.update(session)
    assert len(closed) == 1
    assert closed[0].exit_reason == "stop"
    assert closed[0].exit_price == pytest.approx(90.0)
    assert closed[0].pnl_usd == pytest.approx((90 - 100) * 10)


def test_target_exit(session, trader) -> None:
    seed(session, "AAA")
    trader.open_from_signals(session, [make_signal()])
    add_bars(session, "AAA", [(100, 101, 99, 100), (110, 125, 108, 122)])
    closed = trader.update(session)
    assert closed[0].exit_reason == "target"
    assert closed[0].pnl_usd == pytest.approx((120 - 100) * 10)


def test_time_stop(session, trader, params) -> None:
    seed(session, "AAA")
    trader.open_from_signals(session, [make_signal()])
    n = params.risk.max_holding_bars + 2
    add_bars(session, "AAA", [(100, 101, 99, 100)] * n)
    closed = trader.update(session)
    assert closed[0].exit_reason == "time"
    assert closed[0].bars_held == params.risk.max_holding_bars


def test_no_exit_keeps_position_open(session, trader) -> None:
    seed(session, "AAA")
    trader.open_from_signals(session, [make_signal()])
    add_bars(session, "AAA", [(100, 105, 95, 102)])
    closed = trader.update(session)
    assert closed == []
    open_now = trader.open_positions(session)
    assert len(open_now) == 1
    assert open_now[0].bars_held == 1


def test_repeated_updates_do_not_double_count_bars(session, trader) -> None:
    """bars_held must be idempotent across multiple update() calls."""
    seed(session, "AAA")
    trader.open_from_signals(session, [make_signal()])
    add_bars(session, "AAA", [(100, 105, 95, 102)] * 3)
    trader.update(session)
    trader.update(session)  # same bars again — must not double count
    assert trader.open_positions(session)[0].bars_held == 3


def test_ledger_stats(session, trader) -> None:
    seed(session, "AAA", "BBB")
    trader.open_from_signals(session, [make_signal("AAA"), make_signal("BBB")])
    add_bars(session, "AAA", [(110, 125, 108, 122)])   # target -> +$200
    add_bars(session, "BBB", [(95, 96, 85, 88)])       # stop   -> -$100
    trader.update(session)
    stats = trader.ledger_stats(session)
    assert stats["closed"] == 2
    assert stats["open"] == 0
    assert stats["win_rate"] == pytest.approx(0.5)
    assert stats["total_pnl_usd"] == pytest.approx(100.0)
