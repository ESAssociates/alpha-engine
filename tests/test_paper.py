"""Paper ledger: next-open fills, cost accounting, exits, dedupe.

The ledger must model what was actually achievable. Two properties are
load-bearing and tested explicitly here: a signal formed on a bar close
fills at the NEXT bar's open, and every trade pays the same fees and
slippage the backtester charges.
"""

from __future__ import annotations

from contextlib import contextmanager
from datetime import datetime, timedelta, timezone

import pytest
from sqlalchemy import select

from alpha_engine.database.models import Asset
from alpha_engine.database.repository import upsert_asset, upsert_bars
from alpha_engine.market_data.schemas import Candle
from alpha_engine.signals.paper import PaperTrader, next_start
from alpha_engine.signals.schemas import OpenTrade, TradeSignal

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


def earned(trader: PaperTrader, session) -> list[tuple[str, float]]:
    """What each open trade has made so far."""
    return [(t.symbol, t.pnl_usd) for t in trader.open_trades(session)]


def open_trade(symbol: str, pnl: float, **changes) -> OpenTrade:
    return OpenTrade(symbol=symbol, entry=100.0, now=101.0, stop=90.0, target=120.0,
                     pnl_usd=pnl, **changes)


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


# ---------------------------------------------------------------- marking


def _opened_trade(session, trader, params, entry: float = 100.0, qty: float = 10.0):
    """An open position with a known entry, for mark-to-market tests."""
    from alpha_engine.database.models import PaperTrade
    from alpha_engine.database.repository import upsert_asset

    asset = upsert_asset(session, symbol="MRK", name="MRK")
    session.flush()
    trade = PaperTrade(
        asset_id=asset.id, status="open",
        signal_price=entry, entry_price=entry, quantity=qty,
        stop_price=entry * 0.95, target_price=entry * 1.10,
        size_usd=entry * qty, opened_at=T0, bars_held=1,
        regime_at_entry="neutral", composite_at_entry=80.0, confidence=0.6,
    )
    session.add(trade)
    session.commit()
    return asset, trade


def test_open_positions_are_marked_to_the_latest_close(session, params) -> None:
    """The bias this fixes: winners close, losers stay open.

    A realized-only headline reports the wins early and the losses never,
    and it looks better the longer a loser is held.
    """
    trader = PaperTrader(params)
    asset, _trade = _opened_trade(session, trader, params)
    upsert_bars(session, asset.id, params.scoring.timeframe, [
        Candle(ts=T0 + timedelta(days=i), open=100.0, high=101.0,
               low=89.0, close=90.0, volume=1e6)
        for i in range(1, 4)
    ])
    session.commit()

    stats = trader.ledger_stats(session)
    # 10 units bought at 100, marked at 90 => -100 gross, minus exit fee.
    assert stats["marked_positions"] == 1.0
    assert stats["unrealized_pnl_usd"] < -100.0
    assert stats["unrealized_pnl_usd"] > -102.0


def test_marking_charges_the_exit_fee(session, params) -> None:
    """A position closed at the mark would pay that fee to get out.

    Excluding it makes every open position look marginally better than
    it could actually be realized for.
    """
    trader = PaperTrader(params)
    asset, _ = _opened_trade(session, trader, params, entry=100.0, qty=10.0)
    upsert_bars(session, asset.id, params.scoring.timeframe, [
        Candle(ts=T0 + timedelta(days=i), open=100.0, high=101.0,
               low=99.0, close=100.0, volume=1e6)
        for i in range(1, 4)
    ])
    session.commit()

    stats = trader.ledger_stats(session)
    # Flat mark: gross PnL is exactly zero, so what remains IS the fee.
    fee = 10.0 * 100.0 * params.backtest.fee_bps_per_side / 10_000.0
    assert stats["unrealized_pnl_usd"] == pytest.approx(-fee)


def test_net_pnl_combines_realized_and_unrealized(session, params) -> None:
    trader = PaperTrader(params)
    asset, _trade = _opened_trade(session, trader, params)
    upsert_bars(session, asset.id, params.scoring.timeframe, [
        Candle(ts=T0 + timedelta(days=i), open=100.0, high=112.0,
               low=99.0, close=110.0, volume=1e6)
        for i in range(1, 4)
    ])
    session.commit()

    stats = trader.ledger_stats(session)
    assert stats["net_pnl_usd"] == pytest.approx(
        stats["total_pnl_usd"] + stats["unrealized_pnl_usd"]
    )
    assert stats["unrealized_pnl_usd"] > 0


def test_unpriced_positions_are_skipped_not_valued_at_zero(session, params) -> None:
    """A symbol with no bars must not be silently marked flat."""
    trader = PaperTrader(params)
    _opened_trade(session, trader, params)          # no bars written
    stats = trader.ledger_stats(session)
    assert stats["open"] == 1.0
    assert stats["marked_positions"] == 0.0
    assert stats["unrealized_pnl_usd"] == 0.0


def test_zero_cost_trades_are_counted_not_hidden(session, params) -> None:
    """Trades predating the fee fix are GROSS and must be surfaced."""
    from alpha_engine.database.models import PaperTrade
    from alpha_engine.database.repository import upsert_asset

    asset = upsert_asset(session, symbol="OLD", name="OLD")
    session.flush()
    session.add(PaperTrade(
        asset_id=asset.id, status="closed",
        signal_price=100.0, entry_price=100.0, quantity=1.0,
        stop_price=95.0, target_price=110.0, size_usd=100.0,
        opened_at=T0, closed_at=T0 + timedelta(days=2),
        pnl_usd=10.0, fees_usd=0.0, exit_reason="target", bars_held=2,
        regime_at_entry="neutral", composite_at_entry=80.0, confidence=0.6,
    ))
    session.commit()

    stats = PaperTrader(params).ledger_stats(session)
    assert stats["zero_cost_trades"] == 1.0


def test_cycle_message_shows_marks_and_the_small_sample_caveat() -> None:
    from alpha_engine.notifications.telegram import format_cycle_summary
    from alpha_engine.scoring.schemas import Regime, RegimeState

    regime = RegimeState(
        regime=Regime.NEUTRAL, close=100.0, sma_fast=99.0, sma_slow=98.0, as_of=T0
    )
    msg = format_cycle_summary(
        regime=regime, n_scored=100, n_signals=0, n_opened=0, n_closed=0,
        ledger={
            "open": 4.0, "pending": 1.0, "closed": 3.0, "win_rate": 1.0,
            "total_pnl_usd": 594.89, "total_fees_usd": 0.0,
            "unrealized_pnl_usd": -120.0, "marked_positions": 4.0,
            "zero_cost_trades": 3.0,
        },
        n_watchlist=4,
    )
    assert "realized $594.89" in msg
    assert "not yet meaningful" in msg
    assert "unrealized: $-120.00" in msg
    assert "net $474.89" in msg
    assert "shown GROSS" in msg


def test_cycle_message_omits_marks_when_nothing_is_priced() -> None:
    from alpha_engine.notifications.telegram import format_cycle_summary
    from alpha_engine.scoring.schemas import Regime, RegimeState

    regime = RegimeState(
        regime=Regime.BULL, close=100.0, sma_fast=99.0, sma_slow=98.0, as_of=T0
    )
    msg = format_cycle_summary(
        regime=regime, n_scored=10, n_signals=0, n_opened=0, n_closed=0,
        ledger={"open": 0.0, "closed": 40.0, "win_rate": 0.5,
                "total_pnl_usd": 10.0, "total_fees_usd": 1.0,
                "unrealized_pnl_usd": 0.0, "marked_positions": 0.0},
        n_watchlist=0,
    )
    assert "unrealized" not in msg
    assert "not yet meaningful" not in msg


# ---------------------------------------------------------------- declined signals


def test_capacity_block_is_recorded_not_just_logged(session, params) -> None:
    """"signals: 1 | paper opened: 0" must be explainable from the message.

    A full book declining a signal is a risk control working. Reporting
    only the counts makes correct behaviour look like a defect.
    """
    params.risk.max_concurrent_positions = 1
    trader = PaperTrader(params)
    for sym in ("AAA", "BBB"):
        asset = upsert_asset(session, symbol=sym, name=sym)
        upsert_bars(session, asset.id, params.scoring.timeframe, [
            Candle(ts=T0 + timedelta(days=i), open=100.0, high=101.0,
                   low=99.0, close=100.0, volume=1e6)
            for i in range(4)
        ])
    session.commit()

    trader.open_from_signals(session, [make_signal("AAA"), make_signal("BBB")])
    assert len(trader.last_skips) == 1
    symbol, reason = trader.last_skips[0]
    assert symbol == "BBB"
    assert "max concurrent positions" in reason


def test_duplicate_signal_records_its_reason(session, params) -> None:
    trader = PaperTrader(params)
    asset = upsert_asset(session, symbol="AAA", name="AAA")
    upsert_bars(session, asset.id, params.scoring.timeframe, [
        Candle(ts=T0 + timedelta(days=i), open=100.0, high=101.0,
               low=99.0, close=100.0, volume=1e6)
        for i in range(4)
    ])
    session.commit()

    trader.open_from_signals(session, [make_signal("AAA")])
    trader.open_from_signals(session, [make_signal("AAA")])
    assert trader.last_skips == [("AAA", "already live")]


def test_skips_reset_between_cycles(session, params) -> None:
    """Stale reasons must not accumulate into next cycle's message."""
    params.risk.max_concurrent_positions = 0
    trader = PaperTrader(params)
    asset = upsert_asset(session, symbol="AAA", name="AAA")
    upsert_bars(session, asset.id, params.scoring.timeframe, [
        Candle(ts=T0, open=100.0, high=101.0, low=99.0, close=100.0, volume=1e6)
    ])
    session.commit()

    trader.open_from_signals(session, [make_signal("AAA")])
    assert len(trader.last_skips) == 1
    trader.open_from_signals(session, [])
    assert trader.last_skips == []


def test_message_explains_a_declined_signal() -> None:
    from alpha_engine.notifications.telegram import format_cycle_summary
    from alpha_engine.scoring.schemas import Regime, RegimeState

    msg = format_cycle_summary(
        regime=RegimeState(regime=Regime.NEUTRAL, close=100.0, sma_fast=99.0,
                           sma_slow=98.0, as_of=T0),
        n_scored=101, n_signals=1, n_opened=0, n_closed=0,
        ledger={"open": 4.0, "pending": 1.0, "closed": 3.0, "win_rate": 1.0,
                "total_pnl_usd": 594.89, "total_fees_usd": 0.0,
                "unrealized_pnl_usd": 167.45, "marked_positions": 4.0},
        n_watchlist=0,
        skips=[("HYPE", "max concurrent positions (5) reached")],
    )
    assert "not opened: HYPE (max concurrent positions (5) reached)" in msg


def test_message_truncates_a_long_skip_list() -> None:
    from alpha_engine.notifications.telegram import format_cycle_summary
    from alpha_engine.scoring.schemas import Regime, RegimeState

    msg = format_cycle_summary(
        regime=RegimeState(regime=Regime.BULL, close=100.0, sma_fast=99.0,
                           sma_slow=98.0, as_of=T0),
        n_scored=10, n_signals=5, n_opened=0, n_closed=0,
        ledger={"open": 0.0, "closed": 0.0, "win_rate": 0.0,
                "total_pnl_usd": 0.0, "total_fees_usd": 0.0},
        skips=[(f"S{i}", "full") for i in range(5)],
    )
    assert "not opened: S0 (full); S1 (full); S2 (full) +2 more" in msg


# ---------------------------------------------------------------- audit command


@contextmanager
def _patched_session(session):
    """Point the CLI at the test session instead of the real database.

    The command is exercised end to end rather than through a refactored
    helper, because the thing being tested IS what the workflow runs.
    """
    import alpha_engine.cli as cli

    def _factory():
        @contextmanager
        def _ctx():
            yield session
        return _ctx()

    original_factory, original_init = cli.get_session_factory, cli.init_db
    cli.get_session_factory = lambda: (lambda: _factory())
    cli.init_db = lambda: None
    try:
        yield
    finally:
        cli.get_session_factory, cli.init_db = original_factory, original_init


def _closed_trade(session, symbol: str, entry: float, exit_px: float,
                  qty: float, fees: float, pnl: float | None = None,
                  reason: str = "target"):
    """A closed trade whose stored P&L can be made deliberately wrong."""
    from alpha_engine.database.models import PaperTrade

    asset = upsert_asset(session, symbol=symbol, name=symbol)
    session.flush()
    trade = PaperTrade(
        asset_id=asset.id, status="closed",
        signal_price=entry, entry_price=entry, quantity=qty,
        stop_price=entry * 0.95, target_price=entry * 1.10,
        size_usd=entry * qty, opened_at=T0, closed_at=T0 + timedelta(days=2),
        exit_price=exit_px, exit_reason=reason, bars_held=2,
        fees_usd=fees,
        pnl_usd=(exit_px - entry) * qty - fees if pnl is None else pnl,
        regime_at_entry="neutral", composite_at_entry=80.0, confidence=0.6,
    )
    session.add(trade)
    session.commit()
    return trade


def test_audit_passes_a_consistent_ledger(session, params, capsys) -> None:
    from alpha_engine.cli import cmd_trades

    _closed_trade(session, "AAA", entry=100.0, exit_px=110.0, qty=5.0, fees=1.05)
    with _patched_session(session):
        cmd_trades(audit=True, limit=50)
    out = capsys.readouterr().out
    assert "No discrepancies" in out
    assert "reproduces exactly" in out


def test_audit_catches_a_falsified_pnl(session, params, capsys) -> None:
    """The point of the command: stored figures must survive recomputation."""
    from alpha_engine.cli import cmd_trades

    _closed_trade(session, "BAD", entry=100.0, exit_px=90.0, qty=5.0,
                  fees=1.0, pnl=999.0)          # claims profit on a loss
    with _patched_session(session):
        cmd_trades(audit=True, limit=50)
    out = capsys.readouterr().out
    assert "stored P&L $999.00" in out
    assert "TOTAL MISMATCH" in out


def test_audit_flags_zero_cost_trades_as_gross(session, params, capsys) -> None:
    from alpha_engine.cli import cmd_trades

    _closed_trade(session, "OLD", entry=100.0, exit_px=110.0, qty=5.0, fees=0.0)
    with _patched_session(session):
        cmd_trades(audit=True, limit=50)
    assert "GROSS and overstated" in capsys.readouterr().out


def test_audit_flags_an_impossible_exit_reason(session, params, capsys) -> None:
    """A 'target' exit below entry means the exit logic is broken."""
    from alpha_engine.cli import cmd_trades

    _closed_trade(session, "ODD", entry=100.0, exit_px=80.0, qty=5.0,
                  fees=1.0, reason="target")
    with _patched_session(session):
        cmd_trades(audit=True, limit=50)
    assert "exited at 'target' below entry price" in capsys.readouterr().out


def test_audit_warns_on_small_samples(session, params, capsys) -> None:
    from alpha_engine.cli import cmd_trades

    _closed_trade(session, "AAA", entry=100.0, exit_px=110.0, qty=5.0, fees=1.05)
    with _patched_session(session):
        cmd_trades(audit=True, limit=50)
    out = capsys.readouterr().out
    assert "not what an edge looks like" in out


def test_audit_handles_an_empty_ledger(session, params, capsys) -> None:
    from alpha_engine.cli import cmd_trades

    with _patched_session(session):
        cmd_trades(audit=True, limit=50)
    assert "No paper trades recorded yet" in capsys.readouterr().out


# ---------------------------------------------------------------- naming positions


def test_open_positions_are_named_with_their_marks(session, params) -> None:
    """"2 open" without symbols leaves the ledger line unreadable."""
    trader = PaperTrader(params)
    asset, _trade = _opened_trade(session, trader, params, entry=100.0, qty=10.0)
    upsert_bars(session, asset.id, params.scoring.timeframe, [
        Candle(ts=T0 + timedelta(days=i), open=100.0, high=112.0,
               low=99.0, close=110.0, volume=1e6)
        for i in range(1, 4)
    ])
    session.commit()

    marks = earned(trader, session)
    assert len(marks) == 1
    symbol, pnl = marks[0]
    assert symbol == "MRK"
    assert 98.0 < pnl < 100.0          # +100 gross less the exit fee


def test_marks_and_total_agree(session, params) -> None:
    """The named figures must sum to the headline unrealized number."""
    trader = PaperTrader(params)
    asset, _trade = _opened_trade(session, trader, params, entry=100.0, qty=10.0)
    upsert_bars(session, asset.id, params.scoring.timeframe, [
        Candle(ts=T0 + timedelta(days=i), open=100.0, high=101.0,
               low=90.0, close=95.0, volume=1e6)
        for i in range(1, 4)
    ])
    session.commit()

    stats = trader.ledger_stats(session)
    marks = earned(trader, session)
    assert sum(p for _, p in marks) == pytest.approx(stats["unrealized_pnl_usd"])


def test_summary_lists_the_open_symbols() -> None:
    from alpha_engine.notifications.telegram import format_cycle_summary
    from alpha_engine.scoring.schemas import Regime, RegimeState

    msg = format_cycle_summary(
        regime=RegimeState(regime=Regime.NEUTRAL, close=100.0, sma_fast=99.0,
                           sma_slow=98.0, as_of=T0),
        n_scored=108, n_signals=1, n_opened=0, n_closed=0,
        ledger={"open": 2.0, "closed": 6.0, "win_rate": 0.83,
                "total_pnl_usd": 904.45, "total_fees_usd": 4.78,
                "unrealized_pnl_usd": 82.01, "marked_positions": 2.0},
        holding=[open_trade("BTC", 145.20), open_trade("HYPE", -63.19, note="no contract")],
    )
    levels = "entry 100.0000, now 101.0000, stop 90.0000, target 120.0000"
    assert (
        f"holding:\n  BTC: {levels}, so far +$145.20\n"
        f"  HYPE: {levels}, so far -$63.19 (no contract)"
    ) in msg


def test_summary_lists_every_open_trade() -> None:
    from alpha_engine.notifications.telegram import format_cycle_summary
    from alpha_engine.scoring.schemas import Regime, RegimeState

    msg = format_cycle_summary(
        regime=RegimeState(regime=Regime.BULL, close=100.0, sma_fast=99.0,
                           sma_slow=98.0, as_of=T0),
        n_scored=10, n_signals=0, n_opened=0, n_closed=0,
        ledger={"open": 8.0, "closed": 0.0, "win_rate": 0.0,
                "total_pnl_usd": 0.0, "total_fees_usd": 0.0},
        holding=[open_trade(f"S{i}", 1.0) for i in range(8)],
    )
    assert msg.count("so far +$1.00") == 8


def test_declined_signal_card_says_no_position_exists() -> None:
    """A full trade card for a trade that was never taken misleads."""
    from alpha_engine.notifications.telegram import format_signal

    card = format_signal(
        make_signal("SOL", entry=103.12),
        declined_reason="average correlation 0.76 with 2 open position(s)",
    )
    assert "[NOT TAKEN]" in card
    assert "NOT OPENED: average correlation 0.76" in card
    assert "No position exists" in card


def test_taken_signal_card_is_unchanged() -> None:
    from alpha_engine.notifications.telegram import format_signal

    card = format_signal(make_signal("SOL", entry=103.12))
    assert "[NOT TAKEN]" not in card
    assert "No position exists" not in card
    assert "LONG  (confidence" in card


def test_correlated_batch_is_gated_within_one_cycle(session, params) -> None:
    """Signals arriving TOGETHER must still be checked against each other.

    The Aug-2026 ledger opened BTC, PUMP and XMR on the same day and all
    three rallied together — three names, one bet. This pins the property
    that makes that a config question rather than a bug: a position opened
    earlier in the loop is visible to the gate judging the next signal.
    """
    import numpy as np

    params.concentration.enabled = True
    params.concentration.max_pairwise_correlation = 0.5
    params.concentration.lookback_bars = 30
    trader = PaperTrader(params)

    # Two symbols whose returns are near-identical by construction.
    rng = np.random.default_rng(0)
    steps = rng.normal(0, 0.02, 60)
    for sym in ("AAA", "BBB"):
        asset = upsert_asset(session, symbol=sym, name=sym)
        px = 100 * np.exp(np.cumsum(steps))
        upsert_bars(session, asset.id, params.scoring.timeframe, [
            Candle(ts=T0 + timedelta(days=i), open=float(px[i]),
                   high=float(px[i] * 1.01), low=float(px[i] * 0.99),
                   close=float(px[i]), volume=1e6)
            for i in range(60)
        ])
    session.commit()

    opened = trader.open_from_signals(
        session, [make_signal("AAA"), make_signal("BBB")]
    )
    assert len(opened) == 1, "the second correlated signal must be declined"
    assert trader.last_skips, "and the reason must be recorded"
    assert "correlat" in trader.last_skips[0][1]


def test_exposure_accumulates_within_one_cycle(session, params) -> None:
    """The total-exposure cap must see trades opened moments earlier."""
    params.concentration.enabled = False
    params.risk.max_concurrent_positions = 10
    params.risk.max_total_exposure_fraction = 0.15   # ~$1,500 of $10,000
    trader = PaperTrader(params)

    for sym in ("AAA", "BBB", "CCC"):
        asset = upsert_asset(session, symbol=sym, name=sym)
        upsert_bars(session, asset.id, params.scoring.timeframe, [
            Candle(ts=T0 + timedelta(days=i), open=100.0, high=101.0,
                   low=99.0, close=100.0, volume=1e6)
            for i in range(4)
        ])
    session.commit()

    signals = [make_signal(s) for s in ("AAA", "BBB", "CCC")]
    for sig in signals:
        sig.position_size_usd = 800.0
    opened = trader.open_from_signals(session, signals)
    assert len(opened) == 2, "the third must breach the 15% exposure cap"
    assert any("exposure" in why for _, why in trader.last_skips)


# ---------------------------------------------------------------- signal journal


def test_taken_and_declined_signals_are_both_journalled(session, params) -> None:
    """The declined half is the record of the risk controls working."""
    from alpha_engine.database.models import SignalLog

    params.risk.max_concurrent_positions = 1
    trader = PaperTrader(params)
    for sym in ("AAA", "BBB"):
        asset = upsert_asset(session, symbol=sym, name=sym)
        upsert_bars(session, asset.id, params.scoring.timeframe, [
            Candle(ts=T0 + timedelta(days=i), open=100.0, high=101.0,
                   low=99.0, close=100.0, volume=1e6)
            for i in range(4)
        ])
    session.commit()

    trader.open_from_signals(session, [make_signal("AAA"), make_signal("BBB")])
    rows = {r.symbol: r for r in session.scalars(select(SignalLog))}
    assert rows["AAA"].taken is True
    assert rows["AAA"].decline_reason == ""
    assert rows["BBB"].taken is False
    assert "max concurrent positions" in rows["BBB"].decline_reason


def test_journal_preserves_the_full_trade_geometry(session, params) -> None:
    """Entry, stop, target, size and hold must survive for later review."""
    from alpha_engine.database.models import SignalLog

    trader = PaperTrader(params)
    asset = upsert_asset(session, symbol="AAA", name="AAA")
    upsert_bars(session, asset.id, params.scoring.timeframe, [
        Candle(ts=T0 + timedelta(days=i), open=100.0, high=101.0,
               low=99.0, close=100.0, volume=1e6)
        for i in range(4)
    ])
    session.commit()

    sig = make_signal("AAA", entry=100.0)
    trader.open_from_signals(session, [sig])
    row = session.scalar(select(SignalLog))
    assert row.entry_price == sig.entry_price
    assert row.stop_price == sig.stop_price
    assert row.target_price == sig.target_price
    assert row.position_size_usd == sig.position_size_usd
    assert row.expected_holding_bars == sig.expected_holding_bars
    assert row.reasoning


def test_journal_command_separates_taken_from_declined(session, params, capsys) -> None:
    from alpha_engine.cli import cmd_journal

    params.risk.max_concurrent_positions = 1
    trader = PaperTrader(params)
    for sym in ("AAA", "BBB"):
        asset = upsert_asset(session, symbol=sym, name=sym)
        upsert_bars(session, asset.id, params.scoring.timeframe, [
            Candle(ts=T0 + timedelta(days=i), open=100.0, high=101.0,
                   low=99.0, close=100.0, volume=1e6)
            for i in range(4)
        ])
    session.commit()
    trader.open_from_signals(session, [make_signal("AAA"), make_signal("BBB")])

    with _patched_session(session):
        cmd_journal(limit=40, only="all")
    out = capsys.readouterr().out
    assert "1 taken, 1 declined" in out
    assert "DECLINED BY RISK CONTROL" in out
    assert "The levels above are hypothetical" in out
    assert "WHY SIGNALS WERE DECLINED" in out


def test_journal_command_explains_an_empty_history(session, params, capsys) -> None:
    """Declined signals before this feature existed cannot be recovered."""
    from alpha_engine.cli import cmd_journal

    with _patched_session(session):
        cmd_journal(limit=40, only="all")
    out = capsys.readouterr().out
    assert "No journalled signals yet" in out
    assert "cannot be recovered" in out


def test_journal_filter_selects_only_declined(session, params, capsys) -> None:
    from alpha_engine.cli import cmd_journal

    params.risk.max_concurrent_positions = 1
    trader = PaperTrader(params)
    for sym in ("AAA", "BBB"):
        asset = upsert_asset(session, symbol=sym, name=sym)
        upsert_bars(session, asset.id, params.scoring.timeframe, [
            Candle(ts=T0 + timedelta(days=i), open=100.0, high=101.0,
                   low=99.0, close=100.0, volume=1e6)
            for i in range(4)
        ])
    session.commit()
    trader.open_from_signals(session, [make_signal("AAA"), make_signal("BBB")])

    with _patched_session(session):
        cmd_journal(limit=40, only="declined")
    out = capsys.readouterr().out
    assert "BBB" in out
    assert "0 taken, 1 declined" in out


def test_journalling_failure_never_blocks_a_trade(session, params) -> None:
    """Record-keeping must not be able to stop the cycle."""
    trader = PaperTrader(params)
    asset = upsert_asset(session, symbol="AAA", name="AAA")
    upsert_bars(session, asset.id, params.scoring.timeframe, [
        Candle(ts=T0 + timedelta(days=i), open=100.0, high=101.0,
               low=99.0, close=100.0, volume=1e6)
        for i in range(4)
    ])
    session.commit()

    import alpha_engine.signals.paper as paper_mod

    def _explode(**kwargs):
        raise RuntimeError("journal table is unavailable")

    original = paper_mod.SignalLog
    paper_mod.SignalLog = _explode
    try:
        opened = trader.open_from_signals(session, [make_signal("AAA")])
    finally:
        paper_mod.SignalLog = original
    assert len(opened) == 1, "the trade must still be opened"


# ---------------------------------------------------------------- starting on time


def _day(offset: int, open_: float, high: float, low: float, close: float) -> Candle:
    return Candle(ts=T0 + timedelta(days=offset), open=open_, high=high, low=low,
                  close=close, volume=1000.0)


def test_a_trade_starts_as_soon_as_its_day_begins(session, params) -> None:
    """The opening price is final at once. Waiting a day for it helps nobody."""
    seed(session, "AAA")
    PaperTrader(params).open_from_signals(session, [make_signal()])
    asset = session.scalar(select(Asset).where(Asset.symbol == "AAA"))
    upsert_bars(session, asset.id, "1d", [_day(0, 99, 101, 98, 100)])     # the signal's own day
    trader = PaperTrader(params, today={"AAA": _day(1, 108, 112, 107, 111)})
    assert trader.update(session) == []
    trade = trader.open_positions(session)[0]
    assert trade.entry_price == pytest.approx(108 * 1.0005)
    assert trader.last_started == [(trade, T0 + timedelta(days=1))]
    # Announced once: the next update starts nothing.
    trader.update(session)
    assert trader.last_started == []


def test_a_day_already_running_when_the_signal_came_cannot_start_it(session, params) -> None:
    """Its opening price was in the past. Using it would be buying with hindsight."""
    seed(session, "AAA")
    later = make_signal().model_copy(update={"created_at": datetime.now(timezone.utc)})
    midnight = later.created_at.replace(hour=0, minute=0, second=0, microsecond=0)
    trader = PaperTrader(params, today={"AAA": _day(0, 90, 101, 89, 100).model_copy(
        update={"ts": midnight})})
    asset = session.scalar(select(Asset).where(Asset.symbol == "AAA"))
    upsert_bars(session, asset.id, "1d", [_day(0, 99, 101, 98, 100)])
    trader.open_from_signals(session, [later])
    trader.update(session)
    assert len(trader.pending_positions(session)) == 1
    assert trader.last_started == []


def test_starting_on_time_does_not_change_the_record(params, monkeypatch) -> None:
    """Same prices, seen early or a day late: every trade must come out identical."""
    import numpy as np

    from alpha_engine.database.models import PaperTrade
    from tests.conftest import _fresh_factory

    class Clock(datetime):
        """A waiting trade expires by the clock, so the clock must follow the story."""

        moment = T0

        @classmethod
        def now(cls, tz=None):
            return cls.moment

    monkeypatch.setattr("alpha_engine.signals.paper.datetime", Clock)
    rng = np.random.default_rng(3)
    close = 100 + np.cumsum(rng.normal(0, 4, 40))
    opens = np.r_[100.0, close[:-1]] + rng.normal(0, 1, 40)
    days = [
        _day(i + 1, float(o), float(max(o, c) + rng.uniform(0, 4)),
             float(min(o, c) - rng.uniform(0, 4)), float(c))
        for i, (o, c) in enumerate(zip(opens, close, strict=True))
    ]
    records = []
    for prompt in (False, True):
        with _fresh_factory()() as s:
            seed(s, "AAA")
            asset = s.scalar(select(Asset).where(Asset.symbol == "AAA"))
            upsert_bars(s, asset.id, "1d", [_day(0, 99, 101, 98, 100)])
            for i, today in enumerate(days):
                Clock.moment = T0 + timedelta(days=i + 1, minutes=17)  # the day has just begun
                trader = PaperTrader(params, today={"AAA": today} if prompt else None)
                trader.update(s)
                trader.open_from_signals(
                    s, [make_signal().model_copy(update={"created_at": Clock.moment})]
                )
                upsert_bars(s, asset.id, "1d", [today])            # and now it has ended
                s.commit()
            records.append([
                (t.opened_at, t.entry_price, t.stop_price, t.target_price, t.closed_at,
                 t.exit_price, t.exit_reason, t.bars_held, t.pnl_usd)
                for t in s.scalars(select(PaperTrade).where(PaperTrade.status == "closed"))
            ])
    late, prompt = records
    assert len(late) >= 3
    assert prompt == late


def test_open_trades_are_valued_at_the_price_now(session, frictionless, params) -> None:
    seed(session, "AAA")
    frictionless.open_from_signals(session, [make_signal()])
    add_bars(session, "AAA", [(100, 101, 99, 100)])
    frictionless.update(session)
    assert earned(frictionless, session) == [("AAA", pytest.approx(0.0))]

    p = params.model_copy(deep=True)
    p.backtest.fee_bps_per_side = p.backtest.slippage_bps = 0.0
    now = PaperTrader(p, today={"AAA": _day(2, 100, 108, 99, 107)})
    assert earned(now, session) == [("AAA", pytest.approx(70.0))]     # 10 units
    # An older candle than the stored close is not "now".
    stale = PaperTrader(p, today={"AAA": _day(0, 50, 51, 49, 50)})
    assert earned(stale, session) == [("AAA", pytest.approx(0.0))]


@pytest.mark.parametrize(("signalled", "starts"), [
    (timedelta(minutes=17), timedelta(days=1)),
    (timedelta(hours=23, minutes=59), timedelta(days=1)),
    (timedelta(0), timedelta(days=1)),              # exactly at the open: that price is gone
    (timedelta(days=1, seconds=1), timedelta(days=2)),
])
def test_a_trade_starts_at_the_next_daily_open(signalled, starts) -> None:
    assert next_start(T0 + signalled, "1d") == T0 + starts
