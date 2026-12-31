"""Trades that begin at a live price, in the middle of a day.

The danger here is quiet. A daily candle says how high a price went, never
when. Judge a trade on the whole of its first day and it can be stopped out by
a price from before it existed, or win on one. Both look perfectly normal in
the record. So the first day is tested harder than everything else, and the
whole ledger is compared with the backtester on hundreds of random markets.
"""

from __future__ import annotations

from datetime import datetime, timedelta, timezone

import numpy as np
import pandas as pd
import pytest
from sqlalchemy import select

from alpha_engine.backtesting.engine import Backtester
from alpha_engine.backtesting.schemas import Signal, SignalAction
from alpha_engine.backtesting.strategy import Strategy
from alpha_engine.config.settings import BacktestParams
from alpha_engine.core.side import Side
from alpha_engine.database.models import Asset, PaperTrade
from alpha_engine.database.repository import upsert_bars
from alpha_engine.market_data.schemas import Candle
from alpha_engine.signals.paper import PaperTrader
from alpha_engine.signals.rules import at_live_price
from alpha_engine.signals.schemas import TradeSignal
from tests.conftest import _fresh_factory
from tests.test_paper import make_signal, seed
from tests.test_shorts import make_short

DAY = datetime(2026, 1, 5, tzinfo=timezone.utc)
NOON = DAY + timedelta(hours=13)          # inside the candle that runs 12:00 to 16:00


def candle(ts: datetime, open_: float, high: float, low: float, close: float) -> Candle:
    return Candle(ts=ts, open=open_, high=high, low=low, close=close, volume=1000.0)


def store(session, timeframe: str, candles: list[Candle], symbol: str = "AAA") -> None:
    asset = session.scalar(select(Asset).where(Asset.symbol == symbol))
    upsert_bars(session, asset.id, timeframe, candles)
    session.commit()


def four_hourly(ranges: list[tuple[float, float]], day: datetime = DAY) -> list[Candle]:
    """Six candles from (low, high) pairs, opening and closing in the middle."""
    return [
        candle(day + timedelta(hours=4 * i), (lo + hi) / 2, hi, lo, (lo + hi) / 2)
        for i, (lo, hi) in enumerate(ranges)
    ]


def daily(ranges: list[tuple[float, float]], day: datetime = DAY) -> Candle:
    """The one candle those six add up to."""
    lows, highs = zip(*ranges, strict=True)
    middle = (ranges[-1][0] + ranges[-1][1]) / 2
    return candle(day, (ranges[0][0] + ranges[0][1]) / 2, max(highs), min(lows), middle)


@pytest.fixture()
def free(params):
    """No costs, and four-hour candles to look inside a day."""
    p = params.model_copy(deep=True)
    p.backtest.fee_bps_per_side = p.backtest.slippage_bps = 0.0
    p.backtest.short_funding_bps_per_day = 0.0
    p.market_data.timeframes = ["1d", "4h"]
    return p


def begin(session, params, signal: TradeSignal, when: datetime = NOON, price: float = 100.0):
    """Offer a signal at a live price and open it."""
    seed(session, signal.symbol)
    live, problem = at_live_price(signal.model_copy(update={"created_at": when}), price)
    assert problem == ""
    return PaperTrader(params).open_from_signals(session, [live])[0]


# ---------------------------------------------------------------- offering


def test_the_levels_move_with_the_price() -> None:
    buy, _ = at_live_price(make_signal(), 104.0)
    assert (buy.entry_price, buy.stop_price, buy.target_price) == (104.0, 94.0, 124.0)
    short, _ = at_live_price(make_short(), 104.0)
    assert (short.entry_price, short.stop_price, short.target_price) == (
        104.0, pytest.approx(114.0), pytest.approx(84.0))
    assert buy.chosen_at_close == short.chosen_at_close == 100.0
    assert buy.is_live and not make_signal().is_live


@pytest.mark.parametrize(("signal", "price", "why"), [
    (make_signal(), None, "no live price"),
    (make_signal(), 90.0, "already passed the stop"),
    (make_signal(), 120.0, "already passed the target"),
    (make_short(), 111.0, "already passed the stop"),
    (make_short(), 79.0, "already passed the target"),
])
def test_a_trade_that_makes_no_sense_any_more_is_not_offered(signal, price, why) -> None:
    offered, problem = at_live_price(signal, price)
    assert offered is None
    assert why in problem


def test_a_target_below_zero_is_not_offered() -> None:
    """Stop 190, target 1. Ten lower, the target would be -9."""
    wild = make_short().model_copy(update={"stop_price": 190.0, "target_price": 1.0})
    assert at_live_price(wild, 100.0)[0] is not None
    offered, problem = at_live_price(wild, 90.0)
    assert offered is None
    assert "below zero" in problem


# ---------------------------------------------------------------- beginning


def test_a_live_trade_begins_at_once(session, params) -> None:
    trade = begin(session, params, make_signal(), price=104.0)
    assert trade.status == "open"
    assert trade.started_at.replace(tzinfo=timezone.utc) == NOON
    assert trade.entry_price == pytest.approx(104.0 * 1.0005)
    assert trade.stop_price == pytest.approx(104.0 * 1.0005 - 10.0)
    assert trade.target_price == pytest.approx(104.0 * 1.0005 + 20.0)
    assert trade.fees_usd == pytest.approx(1.0)              # 10 bps of $1,000


def test_the_risk_limits_still_apply_to_live_trades(session, params) -> None:
    names = [f"C{i}" for i in range(params.risk.max_concurrent_positions + 1)]
    seed(session, *names)
    signals = [at_live_price(make_signal(n), 101.0)[0] for n in names]
    trader = PaperTrader(params)
    assert len(trader.open_from_signals(session, signals)) == len(names) - 1
    assert "concurrent" in trader.last_skips[0][1]
    assert trader.open_from_signals(session, signals[:1]) == []
    assert trader.last_skips == [("C0", "already live")]


# ---------------------------------------------------------------- the first day

QUIET = (99.0, 101.0)


def first_day(session, params, signal, ranges, with_4h=True) -> PaperTrade:
    """Begin at 13:00, let the day play out as six candles, and settle it."""
    trade = begin(session, params, signal)
    store(session, "1d", [daily(ranges)])
    if with_4h:
        store(session, "4h", four_hourly(ranges))
    PaperTrader(params).update(session)
    return trade


def test_a_crash_before_the_trade_began_does_not_stop_it(session, free) -> None:
    """The morning low was 80. The trade began at 13:00 and never saw it."""
    ranges = [QUIET, (80.0, 101.0), QUIET, QUIET, QUIET, QUIET]
    assert first_day(session, free, make_signal(), ranges).status == "open"


def test_a_spike_before_the_trade_began_is_not_a_win(session, free) -> None:
    ranges = [QUIET, (99.0, 130.0), QUIET, QUIET, QUIET, QUIET]
    assert first_day(session, free, make_signal(), ranges).status == "open"


def test_a_crash_after_the_trade_began_stops_it(session, free) -> None:
    ranges = [QUIET, QUIET, QUIET, QUIET, (85.0, 101.0), QUIET]
    trade = first_day(session, free, make_signal(), ranges)
    assert (trade.status, trade.exit_reason, trade.exit_price) == ("closed", "stop", 90.0)
    assert trade.bars_held == 1


def test_a_spike_after_the_trade_began_is_a_win(session, free) -> None:
    ranges = [QUIET, QUIET, QUIET, QUIET, (99.0, 125.0), QUIET]
    trade = first_day(session, free, make_signal(), ranges)
    assert (trade.status, trade.exit_reason, trade.exit_price) == ("closed", "target", 120.0)


def test_the_candle_already_running_counts_against_the_trade_only(session, free) -> None:
    """Between 12:00 and 16:00 the price touched both. The trade began at 13:00,

    so nobody can say what came before. The loss is assumed, the win is not.
    """
    lost = [QUIET, QUIET, QUIET, (85.0, 101.0), QUIET, QUIET]
    assert first_day(session, free, make_signal(), lost).exit_reason == "stop"
    with _fresh_factory()() as other:
        won = [QUIET, QUIET, QUIET, (99.0, 125.0), QUIET, QUIET]
        assert first_day(other, free, make_signal(), won).status == "open"


@pytest.mark.parametrize(("ranges", "outcome"), [
    ([QUIET, (99.0, 115.0), QUIET, QUIET, QUIET, QUIET], ""),         # before: ignored
    ([QUIET, QUIET, QUIET, QUIET, (99.0, 115.0), QUIET], "stop"),     # after: a loss
    ([QUIET, (75.0, 101.0), QUIET, QUIET, QUIET, QUIET], ""),         # before: no win
    ([QUIET, QUIET, QUIET, QUIET, QUIET, (75.0, 101.0)], "target"),   # after: a win
])
def test_the_first_day_of_a_short_is_the_mirror_image(session, free, ranges, outcome) -> None:
    assert first_day(session, free, make_short(), ranges).exit_reason == outcome


def test_without_finer_candles_the_whole_day_counts_against_the_trade(session, free) -> None:
    crash = [QUIET, (80.0, 101.0), QUIET, QUIET, QUIET, QUIET]
    assert first_day(session, free, make_signal(), crash, with_4h=False).exit_reason == "stop"
    with _fresh_factory()() as other:
        spike = [QUIET, QUIET, QUIET, QUIET, (99.0, 125.0), QUIET]
        trade = first_day(other, free, make_signal(), spike, with_4h=False)
        assert trade.status == "open"


def test_a_missing_candle_is_treated_as_the_worst(session, free) -> None:
    """The day fell to 80 but no stored four-hour candle shows it."""
    ranges = [QUIET, QUIET, QUIET, QUIET, (80.0, 101.0), QUIET]
    trade = begin(session, free, make_signal())
    store(session, "1d", [daily(ranges)])
    store(session, "4h", [c for c in four_hourly(ranges) if c.low > 90])
    PaperTrader(free).update(session)
    assert trade.exit_reason == "stop"


def test_the_first_day_is_not_judged_before_it_is_over(session, free) -> None:
    trade = begin(session, free, make_signal())
    store(session, "1d", [candle(DAY - timedelta(days=1), 100, 130, 70, 100)])
    store(session, "4h", four_hourly([QUIET, QUIET, QUIET, QUIET, (85.0, 101.0)]))
    assert PaperTrader(free).update(session) == []
    assert (trade.status, trade.bars_held) == ("open", 0)


def test_later_days_count_in_full(session, free) -> None:
    trade = begin(session, free, make_signal())
    calm = [QUIET] * 6
    store(session, "1d", [daily(calm), candle(DAY + timedelta(days=1), 100, 121, 99, 120)])
    store(session, "4h", four_hourly(calm))
    PaperTrader(free).update(session)
    assert (trade.exit_reason, trade.bars_held) == ("target", 2)
    assert trade.pnl_usd == pytest.approx(200.0)


def test_the_first_day_counts_towards_the_time_limit(session, free) -> None:
    free.risk.max_holding_bars = 3
    trade = begin(session, free, make_signal())
    store(session, "1d", [candle(DAY + timedelta(days=i), 100, 101, 99, 100 + i) for i in range(5)])
    PaperTrader(free).update(session)
    assert (trade.exit_reason, trade.bars_held, trade.exit_price) == ("time", 3, 102.0)


# ---------------------------------------------------------------- the details that lie quietly


def test_a_trade_never_ends_before_it_began(session, free) -> None:
    """A daily candle carries the time it opened: midnight, thirteen hours early."""
    ranges = [QUIET, QUIET, QUIET, QUIET, (85.0, 101.0), QUIET]
    trade = first_day(session, free, make_signal(), ranges)
    assert trade.closed_at.replace(tzinfo=timezone.utc) == NOON


def test_a_short_pays_funding_for_the_day_it_began_and_the_day_it_ended(session, free) -> None:
    free.backtest.short_funding_bps_per_day = 3.0
    trade = begin(session, free, make_short())
    calm = [QUIET] * 6
    store(session, "1d", [daily(calm), candle(DAY + timedelta(days=1), 100, 101, 79, 80)])
    store(session, "4h", four_hourly(calm))
    PaperTrader(free).update(session)
    assert trade.exit_reason == "target"
    assert trade.fees_usd == pytest.approx(1_000.0 * 0.0003 * 2)


def test_an_old_close_never_values_a_newer_trade(session, free) -> None:
    """Closed at 95 yesterday, bought at 100 today. That is not a $50 loss."""
    begin(session, free, make_signal())
    store(session, "1d", [candle(DAY - timedelta(days=1), 95, 96, 94, 95)])
    assert PaperTrader(free).open_position_marks(session) == [("AAA", pytest.approx(0.0))]
    now = PaperTrader(free, today={"AAA": candle(DAY, 95, 104, 94, 103)})
    assert now.open_position_marks(session) == [("AAA", pytest.approx(30.0))]
    store(session, "1d", [candle(DAY, 95, 104, 94, 102)])                  # the day has ended
    assert PaperTrader(free).open_position_marks(session) == [("AAA", pytest.approx(20.0))]


def test_the_start_time_survives_a_backup(session, params, tmp_path) -> None:
    from alpha_engine.signals.archive import export_trades, restore_trades

    begin(session, params, make_signal())
    path = tmp_path / "record.csv"
    export_trades(session, path)
    with _fresh_factory()() as other:
        restore_trades(other, path)
        back = other.scalars(select(PaperTrade)).one()
        assert back.started_at.replace(tzinfo=timezone.utc) == NOON


def test_an_older_backup_and_an_older_database_have_no_start_time(params) -> None:
    from pathlib import Path

    from sqlalchemy import create_engine, text
    from sqlalchemy.orm import Session

    from alpha_engine.database.engine import init_db
    from alpha_engine.signals.archive import restore_trades

    record = Path(__file__).resolve().parents[1] / "deploy" / "paper-trades-2026-11-05.csv"
    engine = create_engine("sqlite:///:memory:", future=True)
    init_db(engine)
    with Session(engine) as s:
        assert restore_trades(s, record) == 30
    with engine.begin() as conn:
        conn.execute(text("ALTER TABLE paper_trades DROP COLUMN started_at"))
    init_db(engine)
    with Session(engine) as s:
        assert {t.started_at for t in s.scalars(select(PaperTrade))} == {None}


# ---------------------------------------------------------------- the ledger is the backtest


class _EnterOnce(Strategy):
    """One entry on the close of the first bar."""

    name = "once"

    def __init__(self, signal: Signal) -> None:
        self._signal = signal

    def on_bar(self, history: pd.DataFrame, in_position: bool) -> Signal | None:
        return self._signal if len(history) == 1 else None


@pytest.mark.parametrize("side", list(Side))
def test_the_live_ledger_does_what_the_backtest_does(params, side) -> None:
    """The point of the change. Until now the live trade began a day later than

    the tested one. Offered minutes after the close, both must produce the same
    trade on any market: same exit, same day, same profit.
    """
    rng = np.random.default_rng(11)
    p = params.model_copy(deep=True)
    p.backtest.slippage_bps = 0.0
    p.market_data.timeframes = ["1d", "4h"]
    p.backtest.max_holding_bars = 12
    p.risk.max_holding_bars = 13                 # the ledger counts the first day as 1, not 0
    outcomes: dict[str, int] = {}
    with _fresh_factory()() as s:
        for run in range(150):
            symbol = f"R{run}"
            seed(s, symbol)
            close = 100 + np.cumsum(rng.normal(0, 4, 20))
            open_ = np.r_[100.0, close[:-1]]                       # trading never stops
            high = np.maximum(open_, close) + rng.uniform(0, 4, 20)
            low = np.minimum(open_, close) - rng.uniform(0, 4, 20)
            days = [
                candle(DAY + timedelta(days=i), *map(float, bar))
                for i, bar in enumerate(zip(open_, high, low, close, strict=True))
            ]
            price, sign = days[0].close, side.sign
            stop, target = price - sign * 10, price + sign * 20
            store(s, "1d", days, symbol)
            # The second day in detail: a quiet first candle, then all its range.
            second = days[1]
            store(s, "4h", [
                candle(second.ts, second.open, second.open, second.open, second.open),
                candle(second.ts + timedelta(hours=4), second.open, second.high, second.low,
                       second.close),
            ], symbol)

            frame = pd.DataFrame([d.model_dump() for d in days])
            action = SignalAction.ENTER_LONG if side is Side.LONG else SignalAction.ENTER_SHORT
            settings = BacktestParams(**p.backtest.model_dump())
            tested = Backtester(settings).run(frame, _EnterOnce(
                Signal(action=action, stop_price=stop, target_price=target))).trades
            tested = [t for t in tested if t.exit_reason != "end_of_data"]

            signal = TradeSignal(
                symbol=symbol, side=side, created_at=second.ts + timedelta(minutes=17),
                regime="bull", entry_price=price, stop_price=stop, target_price=target,
                risk_reward=2.0, composite_score=80.0, confidence=0.5,
                position_size_usd=1_000.0, position_fraction=0.1, expected_holding_bars=20,
            )
            trader = PaperTrader(p)
            trade = trader.open_from_signals(s, [at_live_price(signal, second.open)[0]])[0]
            trader.update(s)
            assert (trade.status == "closed") == bool(tested)
            if not tested:
                s.delete(trade)
                s.commit()
                continue
            expected = tested[0]
            assert trade.exit_reason == expected.exit_reason
            assert trade.bars_held == expected.bars_held + 1
            assert trade.entry_price == pytest.approx(expected.entry_price)
            assert trade.exit_price == pytest.approx(expected.exit_price)
            # Sizes differ, so compare profit per dollar held.
            assert trade.pnl_usd / trade.size_usd == pytest.approx(
                expected.pnl_usd / (expected.quantity * expected.entry_price)
            )
            outcomes[trade.exit_reason] = outcomes.get(trade.exit_reason, 0) + 1
    assert min(outcomes.get(k, 0) for k in ("stop", "target", "time")) >= 5, outcomes
