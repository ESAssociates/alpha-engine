"""The short-selling test, end to end: signal, paper trade, message, record.

Two promises are checked harder than the rest. A short must be recorded
correctly, because its arithmetic is the reverse of everything else here. And
the test must not disturb the buys, because a buy record that changes when an
experiment is switched on is no longer the record of the buy rule.
"""

from __future__ import annotations

from datetime import datetime, timedelta, timezone

import numpy as np
import pytest
from sqlalchemy import select

from alpha_engine.core.side import Side
from alpha_engine.database.models import Asset, PaperTrade, SignalLog
from alpha_engine.notifications.telegram import (
    ShortBook,
    format_position_event,
    format_short_book,
    format_signal,
)
from alpha_engine.pipeline import Pipeline
from alpha_engine.reporting.performance import compute_performance
from alpha_engine.scoring.engine import ScoringEngine
from alpha_engine.signals.generator import SignalGenerator
from alpha_engine.signals.paper import PaperTrader
from alpha_engine.signals.rules import side_score
from alpha_engine.signals.schemas import TradeSignal
from tests.test_paper import T0, add_bars, earned, make_signal, open_trade, seed
from tests.test_pipeline import CapturingNotifier
from tests.test_scoring import make_scan_params, seed_asset


def make_short(symbol: str = "AAA", entry: float = 100.0, size: float = 1_000.0) -> TradeSignal:
    """Mirror of ``make_signal``: stop 10% above, target 20% below."""
    return TradeSignal(
        symbol=symbol, side=Side.SHORT, created_at=T0, regime="bear",
        entry_price=entry, stop_price=entry * 1.1, target_price=entry * 0.8,
        risk_reward=2.0, composite_score=12.0, confidence=0.0,
        position_size_usd=size, position_fraction=size / 10_000,
        expected_holding_bars=20, reasoning=["weak"],
    )


@pytest.fixture()
def free(params):
    """No costs at all, so prices can be checked exactly."""
    p = params.model_copy(deep=True)
    p.backtest.fee_bps_per_side = 0.0
    p.backtest.slippage_bps = 0.0
    p.backtest.short_funding_bps_per_day = 0.0
    return PaperTrader(p)


def only_trade(session) -> PaperTrade:
    return session.scalars(select(PaperTrade)).one()


# ---------------------------------------------------------------- one paper short


def test_a_short_fills_at_the_next_open_and_keeps_its_shape(session, free) -> None:
    """Signal at 100, next bar opens at 95: stop and target move with the fill."""
    seed(session, "AAA")
    free.open_from_signals(session, [make_short()])
    add_bars(session, "AAA", [(95, 96, 94, 95)])
    free.update(session)
    trade = only_trade(session)
    assert (trade.side, trade.status) == ("short", "open")
    assert trade.entry_price == pytest.approx(95.0)
    assert trade.stop_price == pytest.approx(105.0)      # 95 + 10 risk
    assert trade.target_price == pytest.approx(75.0)     # 95 - 20 reward


def test_a_short_that_reaches_its_target_is_a_win(session, free) -> None:
    seed(session, "AAA")
    free.open_from_signals(session, [make_short()])
    add_bars(session, "AAA", [(100, 101, 99, 100), (90, 91, 78, 82)])
    closed = free.update(session)
    assert closed[0].exit_reason == "target"
    assert closed[0].exit_price == pytest.approx(80.0)
    assert closed[0].pnl_usd == pytest.approx(200.0)     # 10 units, 20 lower
    assert "CLOSED AAA short (paper test) — WIN" in format_position_event(closed[0], session)
    assert "+2.00R" in format_position_event(closed[0], session)


def test_a_short_that_reaches_its_stop_is_a_loss(session, free) -> None:
    seed(session, "AAA")
    free.open_from_signals(session, [make_short()])
    add_bars(session, "AAA", [(100, 101, 99, 100), (105, 112, 104, 111)])
    closed = free.update(session)
    assert closed[0].exit_reason == "stop"
    assert closed[0].exit_price == pytest.approx(110.0)
    assert closed[0].pnl_usd == pytest.approx(-100.0)
    assert "LOSS" in format_position_event(closed[0], session)
    assert "-1.00R" in format_position_event(closed[0], session)


def test_the_stop_wins_when_one_day_touches_both(session, free) -> None:
    seed(session, "AAA")
    free.open_from_signals(session, [make_short()])
    add_bars(session, "AAA", [(100, 101, 99, 100), (100, 115, 75, 80)])
    assert free.update(session)[0].exit_reason == "stop"


def test_every_cost_of_a_short_is_charged(session, params) -> None:
    """Shipped costs: 10 bps fee, 5 bps slippage, 3 bps a day funding."""
    seed(session, "AAA")
    trader = PaperTrader(params)
    trader.open_from_signals(session, [make_short()])
    add_bars(session, "AAA", [(100, 101, 99, 100), (90, 91, 78, 82)])
    trade = trader.update(session)[0]

    fill = 100 * 0.9995                      # sold a little cheaper
    qty = 1_000.0 / fill
    exit_fill = (fill - 20.0) * 1.0005       # bought back a little dearer
    fees = qty * fill * 0.001 + qty * exit_fill * 0.001
    funding = 1_000.0 * 0.0003 * 2           # the day it began and the day it ended
    assert trade.entry_price == pytest.approx(fill)
    assert trade.exit_price == pytest.approx(exit_fill)
    assert trade.fees_usd == pytest.approx(fees + funding)
    assert trade.pnl_usd == pytest.approx((fill - exit_fill) * qty - fees - funding)


def test_an_open_short_is_worth_more_when_the_price_is_lower(session, free) -> None:
    seed(session, "AAA")
    free.open_from_signals(session, [make_short()])
    add_bars(session, "AAA", [(100, 101, 99, 100), (100, 101, 93, 94)])
    free.update(session)
    assert earned(free, session) == [("AAA", pytest.approx(60.0))]
    assert free.ledger_stats(session, Side.SHORT)["unrealized_pnl_usd"] == pytest.approx(60.0)


def test_a_short_whose_target_falls_below_zero_is_never_opened(session, free) -> None:
    """Signal 100, target 80. The next open is 15, so the target would be -5."""
    seed(session, "AAA")
    free.open_from_signals(session, [make_short()])
    add_bars(session, "AAA", [(15, 16, 14, 15)])
    free.update(session)
    assert only_trade(session).status in {"invalid", "expired"}
    assert free.ledger_stats(session, Side.SHORT)["closed"] == 0


def test_a_short_with_its_levels_the_wrong_way_round_is_refused() -> None:
    with pytest.raises(ValueError, match="target < entry < stop"):
        make_short().model_validate(make_signal().model_dump() | {"side": "short"})


# ---------------------------------------------------------------- two separate books


def test_open_shorts_never_take_a_place_from_a_buy(session, free, params) -> None:
    """Five shorts fill their own book. A buy must still get in."""
    limit = params.risk.max_concurrent_positions
    names = [f"S{i}" for i in range(limit + 1)]
    seed(session, "BUY", *names)
    opened = free.open_from_signals(session, [make_short(n, size=100.0) for n in names])
    assert len(opened) == limit
    assert "concurrent" in free.last_skips[0][1]
    assert len(free.open_from_signals(session, [make_signal("BUY")])) == 1


def test_a_short_waits_when_the_buys_are_using_the_money(session, free) -> None:
    """Buys using 80% of capital leave none for the experiment."""
    seed(session, "B1", "B2", "B3", "B4", "S1")
    buys = [
        make_signal(f"B{i}").model_copy(update={"position_size_usd": 2_000.0})
        for i in range(1, 5)
    ]
    free.open_from_signals(session, buys)
    assert free.open_from_signals(session, [make_short("S1")]) == []
    assert "exposure" in free.last_skips[0][1]


def test_one_coin_is_never_held_both_ways(session, free) -> None:
    seed(session, "AAA")
    free.open_from_signals(session, [make_signal("AAA")])
    assert free.open_from_signals(session, [make_short("AAA")]) == []
    assert free.last_skips == [("AAA", "already live")]


def test_the_buy_record_is_the_same_with_and_without_shorts(params) -> None:
    """The promise that lets the experiment run beside the real record."""
    from tests.conftest import _fresh_factory

    results = []
    for with_shorts in (False, True):
        with _fresh_factory()() as s:
            seed(s, "BUY", "WEAK")
            trader = PaperTrader(params)
            signals = [make_signal("BUY")] + ([make_short("WEAK")] if with_shorts else [])
            trader.open_from_signals(s, signals)
            add_bars(s, "BUY", [(100, 101, 99, 100), (110, 125, 108, 122)])
            add_bars(s, "WEAK", [(100, 101, 99, 100), (105, 112, 104, 111)])
            trader.update(s)
            results.append(trader.ledger_stats(s, Side.LONG))
            shorts = trader.ledger_stats(s, Side.SHORT)
            assert shorts["closed"] == float(with_shorts)
            assert (shorts["total_pnl_usd"] < 0) == with_shorts
    assert results[0] == results[1]


def test_reports_never_mix_the_two_books(session, free) -> None:
    seed(session, "BUY", "WEAK")
    free.open_from_signals(session, [make_signal("BUY"), make_short("WEAK")])
    add_bars(session, "BUY", [(100, 101, 99, 100), (110, 125, 108, 122)])
    add_bars(session, "WEAK", [(100, 101, 99, 100), (105, 112, 104, 111)])
    free.update(session)
    buys = compute_performance(session, 10_000.0)
    shorts = compute_performance(session, 10_000.0, Side.SHORT)
    assert (buys.n_closed, buys.win_rate, buys.expectancy_r) == (1, 1.0, pytest.approx(2.0))
    assert (shorts.n_closed, shorts.win_rate, shorts.expectancy_r) == (1, 0.0, pytest.approx(-1.0))


# ---------------------------------------------------------------- choosing what to short


def seed_market(session, btc_drift: float) -> None:
    """Bitcoin plus coins from very strong (C0) to very weak (C7)."""
    rng = np.random.default_rng(5)
    n = 80
    jitter = lambda: 1 + rng.normal(0, 0.003, n)  # noqa: E731
    seed_asset(session, "BTC", 500 * btc_drift ** np.arange(n) * jitter())
    for i in range(8):
        seed_asset(session, f"C{i}", 50 * (1.02 - 0.005 * i) ** np.arange(n) * jitter())
    session.commit()


def short_params(params):
    p = make_scan_params(params)
    p.shorts.enabled = True
    p.shorts.top_n = 2
    p.shorts.min_score = {"bull": 101.0, "neutral": 60.0, "bear": 55.0}
    return p


def test_the_weakest_coins_are_shorted_in_a_falling_market(session, params) -> None:
    seed_market(session, btc_drift=0.985)
    p = short_params(params)
    p.signals.regime_confidence_mult = {"bull": 1.0, "neutral": 1.0, "bear": 1.0}
    scan = ScoringEngine(p).scan(session, persist=False)
    signals = SignalGenerator(p).generate(session, scan)
    assert scan.regime.regime.value == "bear"
    ranked = sorted(scan.scores, key=lambda s: -side_score(s, p, Side.SHORT))
    assert [s.symbol for s in signals] == [s.symbol for s in ranked[:2]]
    # The coins that fall. Bitcoin is one of them here, and is as shortable as any.
    assert {s.symbol for s in signals} <= {"BTC", "C5", "C6", "C7"}
    for s in signals:
        assert s.side is Side.SHORT
        assert s.target_price < s.entry_price < s.stop_price
        assert s.confidence == 0.0                         # none is claimed
        assert s.composite_score >= p.shorts.min_score["bear"]
        assert s.reasoning[0].startswith(f"Short score {s.composite_score:.0f} of 100")
        assert sum("(low is good for a short)" in r for r in s.reasoning) == 3
        assert sum("liquidity" in r and "(high is good for a short)" in r
                   for r in s.reasoning) == 1
        risk = s.stop_price - s.entry_price
        assert s.entry_price - s.target_price == pytest.approx(s.risk_reward * risk)
        # 1% of $10,000 is at risk between entry and stop, unless capped.
        at_risk = s.position_size_usd / s.entry_price * risk
        assert at_risk == pytest.approx(100.0) or s.position_fraction == pytest.approx(0.25)


def test_thin_coins_are_skipped_without_using_up_a_place(session, params) -> None:
    """The weakest coins are usually the thinnest. They must not fill the list."""
    seed_market(session, btc_drift=0.985)
    rng = np.random.default_rng(9)
    for name in ("THIN1", "THIN2"):                    # falls fastest, barely trades
        closes = 50 * 0.97 ** np.arange(80) * (1 + rng.normal(0, 0.003, 80))
        seed_asset(session, name, closes, volume=10.0)
    session.commit()
    p = short_params(params)
    p.shorts.shared_factors = []                       # make them the top candidates
    scan = ScoringEngine(p).scan(session, persist=False)
    ranked = sorted(scan.scores, key=lambda s: -side_score(s, p, Side.SHORT))
    assert {s.symbol for s in ranked[:2]} == {"THIN1", "THIN2"}
    signals = SignalGenerator(p).generate(session, scan)
    assert [s.symbol for s in signals] == [s.symbol for s in ranked[2:4]]


def test_nothing_is_shorted_in_a_rising_market(session, params) -> None:
    seed_market(session, btc_drift=1.01)
    p = short_params(params)
    scan = ScoringEngine(p).scan(session, persist=False)
    assert scan.regime.regime.value == "bull"
    assert all(s.side is Side.LONG for s in SignalGenerator(p).generate(session, scan))


def test_shorts_are_off_unless_switched_on(session, params) -> None:
    seed_market(session, btc_drift=0.985)
    p = short_params(params)
    p.shorts.enabled = False
    scan = ScoringEngine(p).scan(session, persist=False)
    assert SignalGenerator(p).generate(session, scan) == []


# ---------------------------------------------------------------- what the owner reads


def test_a_short_card_says_what_it_is_before_anything_else() -> None:
    text = format_signal(make_short(), warning="Paper test only. Do not copy it.")
    first, second, third = text.split("\n")[:3]
    assert first == "PAPER TEST — SHORT AAA"
    assert second == "Paper test only. Do not copy it."
    assert third == "A short earns if the price falls and loses if it rises."
    assert "above entry: the loss is taken here" in text
    assert "below entry: the profit is taken here" in text
    assert "confidence" not in text
    assert "LONG" not in text


def test_the_short_line_leaves_out_what_does_not_exist_yet() -> None:
    line = format_short_book(ShortBook(stats={"open": 0.0, "pending": 2.0, "closed": 0.0}))
    assert line == "shorts (paper test only): 0 open, 2 waiting to start, 0 closed"
    full = format_short_book(ShortBook(
        opened=1, closed=2,
        stats={"open": 1.0, "closed": 4.0, "win_rate": 0.25, "total_pnl_usd": -120.1,
               "marked_positions": 1.0, "unrealized_pnl_usd": 35.2},
        trades=[open_trade("CHZ", 35.2)],
    ))
    assert "4 closed, win rate 25%, realized $-120.10, open ones now $35.20" in full
    assert "this time: 1 new, 2 closed" in full
    assert "short on:\n  CHZ: entry 100.0000, now 101.0000" in full
    assert full.endswith("so far +$35.20")


def test_the_message_says_in_words_why_nothing_is_bought(session, params) -> None:
    """The owner asked this with "BEAR" and "signals: 0" already on screen."""
    seed_market(session, btc_drift=0.985)
    p = short_params(params)
    notifier = CapturingNotifier()
    summary = Pipeline(notifier=notifier, params=p).run(session)
    text = notifier.messages[0]
    assert "NOT BUYING: the market is falling. Bitcoin's last daily close was" in text
    assert "Buying can start again once it closes above that average." in text
    assert summary.n_signals == summary.n_paper_opened == 0       # these count buys only
    assert summary.n_shorts_opened == 2
    names = [m.split("\n")[0].split()[-1] for m in notifier.messages[1:3]]
    assert (f"shorts (paper test only): 0 open, 2 waiting to start ({', '.join(names)}), 0 closed"
            in text)


def test_why_no_buys_names_the_best_coin_and_the_score_it_needed(session, params) -> None:
    seed_market(session, btc_drift=1.01)
    p = make_scan_params(params)
    p.signals.min_composite = {"bull": 99.9, "neutral": 99.9, "bear": 101.0}
    scan = ScoringEngine(p).scan(session, persist=False)
    why = SignalGenerator(p).why_no_buys(scan)
    assert f"The best is {scan.scores[0].symbol}" in why
    assert "needs 100" in why


def test_an_idle_short_book_says_why(session, params) -> None:
    """Otherwise the next question is "why are we not shorting anything?"."""
    seed_market(session, btc_drift=0.985)
    p = short_params(params)
    p.shorts.min_score = {"bull": 101.0, "neutral": 99.9, "bear": 99.9}
    notifier = CapturingNotifier()
    Pipeline(notifier=notifier, params=p).run(session)
    assert "NOT SHORTING: no coin is weak enough. The closest is " in notifier.messages[0]
    assert "this market needs 100." in notifier.messages[0]

    p.liquidity_gate.min_adv_usd = 1e15
    scan = ScoringEngine(p).scan(session, persist=False)
    assert "traded enough" in SignalGenerator(p).why_no_shorts(session, scan)


def test_a_rising_market_explains_that_shorts_wait(session, params) -> None:
    seed_market(session, btc_drift=1.01)
    notifier = CapturingNotifier()
    Pipeline(notifier=notifier, params=short_params(params)).run(session)
    assert "NOT SHORTING: the market is rising" in notifier.messages[0]


def test_no_reason_is_given_while_shorts_are_live(session, params) -> None:
    seed_market(session, btc_drift=0.985)
    p = short_params(params)
    Pipeline(notifier=CapturingNotifier(), params=p).run(session)
    p.shorts.min_score = {"bull": 101.0, "neutral": 99.9, "bear": 99.9}
    notifier = CapturingNotifier()
    Pipeline(notifier=notifier, params=p).run(session)
    assert "NOT SHORTING" not in notifier.messages[0]


def test_a_short_is_announced_once_not_every_four_hours(session, params) -> None:
    """The same coins stay weakest for weeks. Repeating them teaches nobody."""
    seed_market(session, btc_drift=0.985)
    p = short_params(params)
    first, second = CapturingNotifier(), CapturingNotifier()
    Pipeline(notifier=first, params=p).run(session)
    Pipeline(notifier=second, params=p).run(session)
    assert sum("PAPER TEST — SHORT" in m for m in first.messages) == 2
    assert sum("PAPER TEST — SHORT" in m for m in second.messages) == 0
    assert "already live" not in second.messages[0]
    # ...but nothing is lost: the journal has both cycles.
    assert len(list(session.scalars(select(SignalLog).where(SignalLog.side == "short")))) == 4


def test_the_watchlist_is_still_shown_while_shorts_are_open(session, params) -> None:
    seed_market(session, btc_drift=0.985)
    p = short_params(params)
    p.signals.watchlist_min_composite = 0.0
    assert Pipeline(notifier=CapturingNotifier(), params=p).run(session).n_watchlist > 0


def test_switching_shorts_off_does_not_hide_their_results(session, free, params) -> None:
    seed_market(session, btc_drift=0.985)
    asset = session.scalar(select(Asset).where(Asset.symbol == "C7"))
    session.add(PaperTrade(
        asset_id=asset.id, side="short", status="closed", opened_at=T0,
        closed_at=T0 + timedelta(days=1), signal_price=100.0, entry_price=100.0,
        exit_price=110.0, stop_price=110.0, target_price=80.0, quantity=1.0, size_usd=100.0,
        fees_usd=0.2, pnl_usd=-10.2, exit_reason="stop", regime_at_entry="bear",
        composite_at_entry=10.0, confidence=0.0,
    ))
    session.commit()
    notifier = CapturingNotifier()
    Pipeline(notifier=notifier, params=make_scan_params(params)).run(session)
    assert "ledger: 0 open, 0 closed" in notifier.messages[0]      # that line is buys only
    assert "shorts (paper test only): 0 open, 1 closed" in notifier.messages[0]
    assert "realized $-10.20" in notifier.messages[0]


def test_a_message_without_shorts_does_not_mention_them(session, params) -> None:
    seed_market(session, btc_drift=1.01)
    notifier = CapturingNotifier()
    Pipeline(notifier=notifier, params=make_scan_params(params)).run(session)
    assert "short" not in notifier.messages[0].lower()


def test_the_weekly_report_keeps_shorts_in_their_own_section(session, params) -> None:
    from alpha_engine.dashboard.report import render_report

    seed_market(session, btc_drift=0.985)
    p = short_params(params)
    scan = ScoringEngine(p).scan(session, persist=False)
    signals = SignalGenerator(p).generate(session, scan)
    html = render_report(session, scan, signals, [], short_warning="Paper <b>test</b>")
    assert "Short selling — paper test only" in html
    assert "Paper &lt;b&gt;test&lt;/b&gt;" in html
    assert "No actionable signals" in html                   # there are no BUYS
    assert "— SHORT, paper test only" in html
    assert "Short selling" not in render_report(session, scan, [], [])


# ---------------------------------------------------------------- the ledger commands


def test_the_audit_recomputes_a_short_the_right_way_round(session, free, capsys) -> None:
    from alpha_engine.cli import cmd_trades
    from tests.test_paper import _patched_session

    seed(session, "AAA")
    free.open_from_signals(session, [make_short()])
    add_bars(session, "AAA", [(100, 101, 99, 100), (90, 91, 78, 82)])
    trade = free.update(session)[0]
    trade.fees_usd, trade.pnl_usd = 1.0, 199.0
    session.commit()
    with _patched_session(session):
        cmd_trades(audit=True, limit=50)
    out = capsys.readouterr().out
    shorts = out.split("SHORTS (paper test only)")[1]
    assert "No discrepancies" in shorts
    assert "recomputed $199.00" in shorts

    trade.pnl_usd = -201.0                                  # as if it had been a buy
    session.commit()
    with _patched_session(session):
        cmd_trades(audit=True, limit=50)
    shorts = capsys.readouterr().out.split("SHORTS (paper test only)")[1]
    assert "(entry 100.0000 - exit 80.0000)" in shorts
    assert "TOTAL MISMATCH" in shorts


def test_the_journal_describes_a_short_as_a_short(session, free, capsys) -> None:
    from alpha_engine.cli import cmd_journal
    from tests.test_paper import _patched_session

    seed(session, "AAA")
    free.open_from_signals(session, [make_short()])
    with _patched_session(session):
        cmd_journal(limit=10, only="all")
    out = capsys.readouterr().out
    assert "AAA SHORT (paper test)  —  TAKEN" in out
    assert "10.0% above entry" in out
    assert "risking $100" in out


def test_shorts_and_buys_are_printed_apart(session, free, capsys) -> None:
    from alpha_engine.cli import cmd_performance
    from tests.test_paper import _patched_session

    seed(session, "AAA")
    free.open_from_signals(session, [make_short()])
    add_bars(session, "AAA", [(100, 101, 99, 100), (105, 112, 104, 111)])
    free.update(session)
    with _patched_session(session):
        cmd_performance()
    out = capsys.readouterr().out
    assert "Paper ledger — 0 closed" in out
    assert "Shorts (paper test only) — 1 closed" in out


# ---------------------------------------------------------------- the past stays the past


def test_trades_from_before_shorts_existed_stay_buys() -> None:
    """The live database gets the new column on upgrade. Old rows must be longs."""
    from sqlalchemy import create_engine, text
    from sqlalchemy.orm import Session

    from alpha_engine.database.engine import init_db

    engine = create_engine("sqlite:///:memory:", future=True)
    init_db(engine)
    with Session(engine) as s:
        asset = Asset(symbol="OLD", first_seen_at=T0, updated_at=T0)
        s.add(asset)
        s.flush()
        s.add(PaperTrade(
            asset_id=asset.id, status="closed", opened_at=T0, entry_price=100.0,
            stop_price=90.0, target_price=120.0, quantity=1.0, size_usd=100.0, pnl_usd=20.0,
            regime_at_entry="bull", composite_at_entry=80.0, confidence=0.8,
        ))
        s.commit()
    with engine.begin() as conn:
        conn.execute(text("ALTER TABLE paper_trades DROP COLUMN side"))
        conn.execute(text("ALTER TABLE signal_log DROP COLUMN side"))

    init_db(engine)
    with Session(engine) as s:
        assert s.scalars(select(PaperTrade)).one().side == "long"
        assert compute_performance(s, 10_000.0).n_closed == 1
        assert compute_performance(s, 10_000.0, Side.SHORT).n_closed == 0


def test_the_previous_version_can_still_write_after_a_rollback() -> None:
    """An update that fails is rolled back, and the old code knows no ``side``."""
    from sqlalchemy import create_engine, text

    from alpha_engine.database.engine import init_db

    engine = create_engine("sqlite:///:memory:", future=True)
    init_db(engine)
    with engine.begin() as conn:
        conn.execute(text(
            "INSERT INTO signal_log (ts, symbol, actionable, taken, decline_reason, entry_price,"
            " stop_price, target_price, risk_reward, position_size_usd, position_fraction,"
            " expected_holding_bars, confidence, composite_score, regime, reasoning)"
            " VALUES ('2026-12-31', 'BTC', 1, 0, '', 1, 1, 1, 1, 1, 1, 1, 1, 1, 'bull', '')"
        ))
        assert conn.execute(text("SELECT side FROM signal_log")).scalar() == "long"


def test_now_is_not_needed_to_judge_a_short(session, free) -> None:
    """A short survives a scan with no new prices, exactly like a buy."""
    seed(session, "AAA")
    fresh = make_short().model_copy(update={"created_at": datetime.now(timezone.utc)})
    free.open_from_signals(session, [fresh])
    free.update(session)
    assert len(free.pending_positions(session, Side.SHORT)) == 1
