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
