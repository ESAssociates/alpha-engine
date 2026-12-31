"""Engine correctness: no-lookahead, fills, stops, fees.

These tests use a scripted strategy and hand-built bars so every expected
number is computable by hand.
"""

from __future__ import annotations

from datetime import datetime, timedelta, timezone

import pandas as pd
import pytest

from alpha_engine.backtesting.engine import Backtester
from alpha_engine.backtesting.schemas import Signal, SignalAction
from alpha_engine.backtesting.strategy import Strategy
from alpha_engine.config.settings import BacktestParams

T0 = datetime(2026, 1, 1, tzinfo=timezone.utc)


def bars(rows: list[tuple[float, float, float, float]]) -> pd.DataFrame:
    """Build a DataFrame from (open, high, low, close) tuples, daily bars."""
    return pd.DataFrame(
        {
            "ts": [T0 + timedelta(days=i) for i in range(len(rows))],
            "open": [r[0] for r in rows],
            "high": [r[1] for r in rows],
            "low": [r[2] for r in rows],
            "close": [r[3] for r in rows],
            "volume": [1000.0] * len(rows),
        }
    )


class ScriptedStrategy(Strategy):
    """Emits a fixed signal when the bar index matches."""

    name = "scripted"

    def __init__(self, signals: dict[int, Signal]) -> None:
        self.signals = signals
        self.seen_lengths: list[int] = []

    def on_bar(self, history: pd.DataFrame, in_position: bool) -> Signal | None:
        self.seen_lengths.append(len(history))
        return self.signals.get(len(history) - 1)


def frictionless(**overrides) -> BacktestParams:
    """Zero-cost params so expected numbers are exact; override to add costs."""
    base = {
        "initial_capital_usd": 10_000.0,
        "fee_bps_per_side": 0.0,
        "slippage_bps": 0.0,
        "short_funding_bps_per_day": 0.0,
        "risk_per_trade_fraction": 0.01,
        "max_position_fraction": 0.25,
        "max_holding_bars": 100,
        "annualization_days": 365,
    }
    base.update(overrides)
    return BacktestParams(**base)


ENTRY = Signal(action=SignalAction.ENTER_LONG, stop_price=90.0, target_price=120.0)


def test_no_lookahead_fill_at_next_open() -> None:
    """Signal on bar 1 close must fill at bar 2's open — never bar 1's."""
    df = bars([(100, 101, 99, 100), (100, 101, 99, 100), (105, 106, 104, 105)])
    strat = ScriptedStrategy({1: ENTRY})
    result = Backtester(frictionless()).run(df, strat)
    assert len(result.trades) == 1
    trade = result.trades[0]
    assert trade.entry_price == pytest.approx(105.0)  # bar 2 open, NOT bar 1 close
    assert trade.entry_ts == df["ts"].iloc[2]


def test_strategy_never_sees_future_bars() -> None:
    """History length passed to the strategy grows one bar at a time."""
    df = bars([(100, 101, 99, 100)] * 5)
    strat = ScriptedStrategy({})
    Backtester(frictionless()).run(df, strat)
    assert strat.seen_lengths == [1, 2, 3, 4, 5]


def test_stop_hit_exits_at_stop_price() -> None:
    df = bars([(100, 101, 99, 100), (100, 101, 99, 100),
               (100, 101, 99, 100), (95, 96, 85, 88)])
    strat = ScriptedStrategy({1: ENTRY})
    result = Backtester(frictionless()).run(df, strat)
    trade = result.trades[0]
    assert trade.exit_reason == "stop"
    assert trade.exit_price == pytest.approx(90.0)


def test_stop_beats_target_when_both_touched() -> None:
    """Bar spans both stop (90) and target (120): pessimistic rule -> stop."""
    df = bars([(100, 101, 99, 100), (100, 101, 99, 100),
               (100, 101, 99, 100), (100, 125, 85, 110)])
    strat = ScriptedStrategy({1: ENTRY})
    result = Backtester(frictionless()).run(df, strat)
    assert result.trades[0].exit_reason == "stop"


def test_target_hit_exits_at_target() -> None:
    df = bars([(100, 101, 99, 100), (100, 101, 99, 100),
               (100, 101, 99, 100), (110, 125, 108, 122)])
    strat = ScriptedStrategy({1: ENTRY})
    result = Backtester(frictionless()).run(df, strat)
    trade = result.trades[0]
    assert trade.exit_reason == "target"
    assert trade.exit_price == pytest.approx(120.0)


def test_position_sizing_by_risk() -> None:
    """Risking 1% of $10k with $10/unit risk -> 10 units (cap not binding)."""
    df = bars([(100, 101, 99, 100), (100, 101, 99, 100), (100, 101, 99, 100)])
    strat = ScriptedStrategy({1: ENTRY})  # fill 100, stop 90 -> $10/unit
    result = Backtester(frictionless()).run(df, strat)
    assert result.trades[0].quantity == pytest.approx(10.0)


def test_max_position_cap_binds() -> None:
    """Tight stop would size huge; cap must limit to 25% of equity."""
    tight = Signal(action=SignalAction.ENTER_LONG, stop_price=99.9)
    df = bars([(100, 101, 99, 100), (100, 101, 99.95, 100), (100, 101, 99.95, 100)])
    strat = ScriptedStrategy({1: tight})
    result = Backtester(frictionless()).run(df, strat)
    qty = result.trades[0].quantity
    assert qty == pytest.approx(10_000 * 0.25 / 100.0)  # 25 units


def test_fees_and_slippage_charged() -> None:
    """10 bps fee/side + 10 bps slippage must reduce PnL by the exact amount."""
    df = bars([(100, 101, 99, 100), (100, 101, 99, 100),
               (100, 101, 99, 100), (110, 125, 108, 122)])
    strat = ScriptedStrategy({1: ENTRY})
    costed = frictionless(fee_bps_per_side=10.0, slippage_bps=10.0)
    result = Backtester(costed).run(df, strat)
    trade = result.trades[0]
    assert trade.entry_price == pytest.approx(100 * 1.001)   # slippage against buyer
    assert trade.exit_price == pytest.approx(120 * 0.999)    # slippage against seller
    expected_fees = trade.quantity * (trade.entry_price + trade.exit_price) * 0.001
    assert trade.fees_usd == pytest.approx(expected_fees)
    gross = (trade.exit_price - trade.entry_price) * trade.quantity
    assert trade.pnl_usd == pytest.approx(gross - expected_fees)


def test_time_stop_forces_exit() -> None:
    df = bars([(100, 101, 99, 100)] * 8)
    strat = ScriptedStrategy({1: ENTRY})
    result = Backtester(frictionless(max_holding_bars=3)).run(df, strat)
    trade = result.trades[0]
    assert trade.exit_reason == "time"
    assert trade.bars_held == 3


def test_exit_signal_fills_next_open() -> None:
    df = bars([(100, 101, 99, 100), (100, 101, 99, 100), (100, 101, 99, 100),
               (100, 101, 99, 100), (107, 108, 106, 107)])
    strat = ScriptedStrategy({1: ENTRY, 3: Signal(action=SignalAction.EXIT)})
    result = Backtester(frictionless()).run(df, strat)
    trade = result.trades[0]
    assert trade.exit_reason == "signal"
    assert trade.exit_price == pytest.approx(107.0)  # bar 4 open


def test_open_position_closed_at_end_of_data() -> None:
    df = bars([(100, 101, 99, 100), (100, 101, 99, 100),
               (100, 101, 99, 100), (102, 104, 101, 103)])
    strat = ScriptedStrategy({1: ENTRY})  # fills bar 2 open @100, 10 units
    result = Backtester(frictionless()).run(df, strat)
    assert result.trades[0].exit_reason == "end_of_data"
    assert result.trades[0].entry_price == pytest.approx(100.0)
    assert result.final_equity == pytest.approx(10_000 + 10 * 3.0)  # closed @103


# ---------------------------------------------------------------- shorts

SHORT = Signal(action=SignalAction.ENTER_SHORT, stop_price=110.0, target_price=80.0)


def test_a_short_wins_when_the_price_falls_to_its_target() -> None:
    df = bars([(100, 101, 99, 100), (100, 101, 99, 100),
               (100, 101, 99, 100), (90, 92, 78, 82)])
    result = Backtester(frictionless()).run(df, ScriptedStrategy({1: SHORT}))
    trade = result.trades[0]
    assert trade.side.value == "short"
    assert trade.exit_reason == "target"
    assert trade.exit_price == pytest.approx(80.0)
    assert trade.quantity == pytest.approx(10.0)       # $100 risk / $10 per unit
    assert trade.pnl_usd == pytest.approx(200.0)
    assert trade.r_multiple == pytest.approx(2.0)


def test_a_short_loses_one_risk_unit_when_the_price_rises_to_its_stop() -> None:
    df = bars([(100, 101, 99, 100), (100, 101, 99, 100),
               (100, 101, 99, 100), (105, 115, 104, 112)])
    trade = Backtester(frictionless()).run(df, ScriptedStrategy({1: SHORT})).trades[0]
    assert trade.exit_reason == "stop"
    assert trade.exit_price == pytest.approx(110.0)
    assert trade.pnl_usd == pytest.approx(-100.0)
    assert trade.r_multiple == pytest.approx(-1.0)


def test_a_short_is_stopped_when_one_bar_touches_both_levels() -> None:
    """The bar spans 80 and 110. The unlucky order is the one assumed."""
    df = bars([(100, 101, 99, 100), (100, 101, 99, 100),
               (100, 101, 99, 100), (100, 115, 75, 90)])
    trade = Backtester(frictionless()).run(df, ScriptedStrategy({1: SHORT})).trades[0]
    assert trade.exit_reason == "stop"


def test_a_short_pays_slippage_fees_and_funding() -> None:
    """Every cost by hand: 10 bps fee, 10 bps slippage, 3 bps a day funding."""
    df = bars([(100, 101, 99, 100), (100, 101, 99, 100),
               (100, 101, 99, 100), (90, 92, 78, 82)])
    costed = frictionless(
        fee_bps_per_side=10.0, slippage_bps=10.0, short_funding_bps_per_day=3.0
    )
    trade = Backtester(costed).run(df, ScriptedStrategy({1: SHORT})).trades[0]
    assert trade.entry_price == pytest.approx(99.9)        # sold a little cheaper
    assert trade.exit_price == pytest.approx(80.08)        # bought back a little dearer
    qty = 100.0 / (110.0 - 99.9)
    fees = qty * (99.9 + 80.08) * 0.001
    funding = qty * 99.9 * 0.0003 * 2                      # held over two days
    assert trade.quantity == pytest.approx(qty)
    assert trade.fees_usd == pytest.approx(fees + funding)
    assert trade.pnl_usd == pytest.approx((99.9 - 80.08) * qty - fees - funding)


def test_a_short_is_skipped_when_the_price_opens_above_its_stop() -> None:
    df = bars([(100, 101, 99, 100), (100, 101, 99, 100), (112, 113, 111, 112)])
    assert Backtester(frictionless()).run(df, ScriptedStrategy({1: SHORT})).trades == []


def test_a_short_needs_a_stop() -> None:
    with pytest.raises(ValueError, match="ENTER_SHORT"):
        Signal(action=SignalAction.ENTER_SHORT)


def test_open_short_is_marked_to_market_the_right_way_round() -> None:
    df = bars([(100, 101, 99, 100), (100, 101, 99, 100), (100, 101, 94, 95), (95, 96, 94, 95)])
    result = Backtester(frictionless()).run(df, ScriptedStrategy({1: SHORT}))
    assert result.equity_curve[2].equity == pytest.approx(10_050.0)     # 10 units x $5


def test_shorting_equals_buying_the_mirror_image() -> None:
    """The strongest check there is: flip the prices and nothing may change.

    If 200 - p rises by a dollar whenever p falls by one, a short on p and a
    long on 200 - p are the same trade. So their results must be identical on
    any price path, including the messy ones no hand-made example covers.
    """
    import numpy as np

    rng = np.random.default_rng(7)
    seen: dict[str, int] = {}
    for _ in range(300):
        close = 100 + np.cumsum(rng.normal(0, 3, 40))
        open_ = np.r_[100.0, close[:-1]] + rng.normal(0, 0.5, 40)
        high = np.maximum(open_, close) + rng.uniform(0, 3, 40)
        low = np.minimum(open_, close) - rng.uniform(0, 3, 40)
        if low.min() <= 30 or high.max() >= 170:
            continue
        rows = list(zip(open_, high, low, close, strict=True))
        flipped = [(200 - o, 200 - lo, 200 - hi, 200 - c) for o, hi, lo, c in rows]
        price = close[1]
        short = Signal(
            action=SignalAction.ENTER_SHORT, stop_price=price + 10, target_price=price - 20
        )
        long = Signal(
            action=SignalAction.ENTER_LONG,
            stop_price=200 - (price + 10), target_price=200 - (price - 20),
        )
        settings = frictionless(max_holding_bars=15, max_position_fraction=1.0,
                                risk_per_trade_fraction=0.0001)
        a = Backtester(settings).run(bars(rows), ScriptedStrategy({1: short})).trades
        b = Backtester(settings).run(bars(flipped), ScriptedStrategy({1: long})).trades
        assert len(a) == len(b)
        if not a:
            continue
        assert a[0].exit_reason == b[0].exit_reason
        assert a[0].bars_held == b[0].bars_held
        assert a[0].r_multiple == pytest.approx(b[0].r_multiple)
        seen[a[0].exit_reason] = seen.get(a[0].exit_reason, 0) + 1
    # The property proves little if every path ended the same way.
    assert min(seen.get(reason, 0) for reason in ("stop", "target", "time")) >= 10, seen

