"""Paper ledger: next-open fills, cost accounting, exits, dedupe.

The ledger must model what was actually achievable. Two properties are
load-bearing and tested explicitly here: a signal formed on a bar close
fills at the NEXT bar's open, and every trade pays the same fees and
slippage the backtester charges.
"""

from __future__ import annotations

from datetime import datetime, timedelta, timezone

import pytest
from sqlalchemy import select

from alpha_engine.database.models import Asset
from alpha_engine.database.repository import upsert_asset, upsert_bars
from alpha_engine.market_data.schemas import Candle
from alpha_engine.signals.paper import PaperTrader
from alpha_engine.signals.schemas import TradeSignal

T0 = datetime(2026, 1, 1, tzinfo=timezone.utc)


def make_signal(symbol: str = "AAA", entry: float = 100.0) -> TradeSignal:
    """Signal priced off a bar CLOSE of `entry`; stop -10%, target +20%."""
    return TradeSignal(
        symbol=symbol, created_at=T0, regime="bull",
        entry_price=entry, stop_price=entry * 0.9, target_price=entry * 1.2,
        risk_reward=2.0, composite_score=85.0, confidence=0.85,
        position_size_usd=1_000.0, position_fraction=0.1,
        expected_holding_bars=20, reasoning=["test"],
    )


def add_bars(session, symbol: str,
             rows: list[tuple[float, float, float, float]]) -> None:
    """rows = (open, high, low, close); first bar is T0+1 day."""
    asset = session.scalar(select(Asset).where(Asset.symbol == symbol))
    candles = [
        Candle(ts=T0 + timedelta(days=1 + i), open=r[0], high=r[1],
               low=r[2], close=r[3], volume=1000.0)
        for i, r in enumerate(rows)
    ]
    upsert_bars(session, asset.id, "1d", candles)
    session.commit()


def seed(session, *symbols: str) -> None:
    for s in symbols:
        upsert_asset(session, symbol=s, name=s)
    session.commit()


@pytest.fixture()
def frictionless(params):
    """Zero costs so geometry assertions are exact."""
    p = params.model_copy(deep=True)
    p.backtest.fee_bps_per_side = 0.0
    p.backtest.slippage_bps = 0.0
    return PaperTrader(p)


@pytest.fixture()
def costed(params):
    """10 bps fee per side, 5 bps slippage — the shipped defaults."""
    return PaperTrader(params)


# ------------------------------------------------------------- fills


def test_signal_is_pending_until_next_bar(session, frictionless) -> None:
    seed(session, "AAA")
    frictionless.open_from_signals(session, [make_signal()])
    assert len(frictionless.pending_positions(session)) == 1
    assert frictionless.open_positions(session) == []


def test_fill_happens_at_next_bar_open_not_signal_close(session, frictionless) -> None:
    """Signal priced at 100 (close); next bar opens at 108 -> fill at 108."""
    seed(session, "AAA")
    frictionless.open_from_signals(session, [make_signal()])
    add_bars(session, "AAA", [(108, 110, 106, 109)])
    frictionless.update(session)

    trade = frictionless.open_positions(session)[0]
    assert trade.entry_price == pytest.approx(108.0)   # NOT 100
    assert trade.signal_price == pytest.approx(100.0)
    assert trade.quantity == pytest.approx(1_000 / 108.0)


def test_geometry_preserved_relative_to_actual_fill(session, frictionless) -> None:
    """Gapping up must not silently widen risk: stop/target ride the fill."""
    seed(session, "AAA")
    frictionless.open_from_signals(session, [make_signal()])
    add_bars(session, "AAA", [(108, 110, 106, 109)])
    frictionless.update(session)

    trade = frictionless.open_positions(session)[0]
    assert trade.stop_price == pytest.approx(98.0)     # 108 - 10 risk
    assert trade.target_price == pytest.approx(128.0)  # 108 + 20 reward
    risk = trade.entry_price - trade.stop_price
    reward = trade.target_price - trade.entry_price
    assert reward / risk == pytest.approx(2.0)


def test_no_bars_yet_means_no_fill(session, frictionless) -> None:
    """A fresh signal with no bars yet stays pending (not expired)."""
    seed(session, "AAA")
    fresh = make_signal().model_copy(
        update={"created_at": datetime.now(timezone.utc)}
    )
    frictionless.open_from_signals(session, [fresh])
    frictionless.update(session)
    assert len(frictionless.pending_positions(session)) == 1


# ------------------------------------------------------------- exits


def test_stop_beats_target_when_bar_spans_both(session, frictionless) -> None:
    seed(session, "AAA")
    frictionless.open_from_signals(session, [make_signal()])
    add_bars(session, "AAA", [(100, 101, 99, 100), (100, 125, 85, 110)])
    closed = frictionless.update(session)
    assert len(closed) == 1
    assert closed[0].exit_reason == "stop"
    assert closed[0].exit_price == pytest.approx(90.0)


def test_target_exit(session, frictionless) -> None:
    seed(session, "AAA")
    frictionless.open_from_signals(session, [make_signal()])
    add_bars(session, "AAA", [(100, 101, 99, 100), (110, 125, 108, 122)])
    closed = frictionless.update(session)
    assert closed[0].exit_reason == "target"
    assert closed[0].exit_price == pytest.approx(120.0)
    assert closed[0].pnl_usd == pytest.approx((120 - 100) * 10.0)


def test_time_stop(session, frictionless, params) -> None:
    seed(session, "AAA")
    frictionless.open_from_signals(session, [make_signal()])
    add_bars(session, "AAA", [(100, 101, 99, 100)] * (params.risk.max_holding_bars + 2))
    closed = frictionless.update(session)
    assert closed[0].exit_reason == "time"
    assert closed[0].bars_held == params.risk.max_holding_bars


def test_position_stays_open_without_trigger(session, frictionless) -> None:
    seed(session, "AAA")
    frictionless.open_from_signals(session, [make_signal()])
    add_bars(session, "AAA", [(100, 105, 95, 102)])
    assert frictionless.update(session) == []
    assert len(frictionless.open_positions(session)) == 1


def test_repeated_updates_do_not_double_count_bars(session, frictionless) -> None:
    seed(session, "AAA")
    frictionless.open_from_signals(session, [make_signal()])
    add_bars(session, "AAA", [(100, 105, 95, 102)] * 3)
    frictionless.update(session)
    frictionless.update(session)
    assert frictionless.open_positions(session)[0].bars_held == 3


# ------------------------------------------------------------- costs


def test_costs_are_charged_on_both_sides(session, costed) -> None:
    """10 bps/side + 5 bps slippage, hand-checked."""
    seed(session, "AAA")
    costed.open_from_signals(session, [make_signal()])
    add_bars(session, "AAA", [(100, 101, 99, 100), (110, 125, 108, 122)])
    closed = costed.update(session)
    trade = closed[0]

    fill = 100 * 1.0005                      # slippage against the buyer
    qty = 1_000.0 / fill
    target = fill + 20.0                     # geometry rides the fill
    exit_fill = target * 0.9995              # slippage against the seller
    entry_fee = qty * fill * 0.001
    exit_fee = qty * exit_fill * 0.001

    assert trade.entry_price == pytest.approx(fill)
    assert trade.exit_price == pytest.approx(exit_fill)
    assert trade.fees_usd == pytest.approx(entry_fee + exit_fee)
    assert trade.pnl_usd == pytest.approx(
        (exit_fill - fill) * qty - (entry_fee + exit_fee)
    )


def test_costs_make_results_worse_than_frictionless(session, params) -> None:
    """The whole point: an honest ledger reports less than a naive one."""
    results = {}
    for label, fee, slip in (("free", 0.0, 0.0), ("real", 10.0, 5.0)):
        p = params.model_copy(deep=True)
        p.backtest.fee_bps_per_side = fee
        p.backtest.slippage_bps = slip
        trader = PaperTrader(p)
        upsert_asset(session, symbol=label, name=label)
        session.commit()
        trader.open_from_signals(session, [make_signal(label)])
        add_bars(session, label, [(100, 101, 99, 100), (110, 125, 108, 122)])
        results[label] = trader.update(session)[0].pnl_usd

    assert results["real"] < results["free"]


# ------------------------------------------------------------- portfolio


def test_duplicate_symbol_not_reopened_while_pending(session, frictionless) -> None:
    seed(session, "AAA")
    frictionless.open_from_signals(session, [make_signal()])
    assert frictionless.open_from_signals(session, [make_signal()]) == []
    assert len(frictionless.live_positions(session)) == 1


def test_max_concurrent_enforced(session, frictionless, params) -> None:
    symbols = [f"S{i}" for i in range(7)]
    seed(session, *symbols)
    opened = frictionless.open_from_signals(
        session, [make_signal(s) for s in symbols]
    )
    assert len(opened) == params.risk.max_concurrent_positions


def test_ledger_stats(session, frictionless) -> None:
    seed(session, "AAA", "BBB")
    frictionless.open_from_signals(
        session, [make_signal("AAA"), make_signal("BBB")]
    )
    add_bars(session, "AAA", [(100, 101, 99, 100), (110, 125, 108, 122)])  # target
    add_bars(session, "BBB", [(100, 101, 99, 100), (95, 96, 85, 88)])      # stop
    frictionless.update(session)

    stats = frictionless.ledger_stats(session)
    assert stats["closed"] == 2
    assert stats["open"] == 0
    assert stats["win_rate"] == pytest.approx(0.5)
    assert stats["total_pnl_usd"] == pytest.approx(100.0)  # +200 and -100


# ------------------------------------------------------------- expiry


def test_pending_signal_expires_without_a_fill(session, params) -> None:
    """H-5 regression: a stale pending trade must not block forever."""
    from datetime import datetime as _dt

    p = params.model_copy(deep=True)
    p.risk.max_pending_hours = 1
    trader = PaperTrader(p)
    seed(session, "AAA")

    sig = make_signal()
    sig = sig.model_copy(update={"created_at": _dt.now(timezone.utc) - timedelta(days=5)})
    trader.open_from_signals(session, [sig])
    assert len(trader.pending_positions(session)) == 1

    trader.update(session)          # no bars ever arrive
    assert trader.pending_positions(session) == []
    assert trader.live_positions(session) == []


def test_expired_signal_unblocks_the_symbol(session, params) -> None:
    from datetime import datetime as _dt

    p = params.model_copy(deep=True)
    p.risk.max_pending_hours = 1
    trader = PaperTrader(p)
    seed(session, "AAA")

    old = make_signal().model_copy(
        update={"created_at": _dt.now(timezone.utc) - timedelta(days=5)}
    )
    trader.open_from_signals(session, [old])
    trader.update(session)
    # The symbol is free again
    assert trader.open_from_signals(session, [make_signal()])


def test_expired_trades_excluded_from_ledger_stats(session, params) -> None:
    """H-6 regression: non-events must not count as losing trades."""
    from datetime import datetime as _dt

    p = params.model_copy(deep=True)
    p.risk.max_pending_hours = 1
    trader = PaperTrader(p)
    seed(session, "AAA")

    old = make_signal().model_copy(
        update={"created_at": _dt.now(timezone.utc) - timedelta(days=5)}
    )
    trader.open_from_signals(session, [old])
    trader.update(session)

    stats = trader.ledger_stats(session)
    assert stats["closed"] == 0        # not counted as a trade
    assert stats["win_rate"] == 0.0
