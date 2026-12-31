"""Signals for somebody who asks between two scans.

It must be the same answer that a scan would give, and it must leave no trace.
A look that opened a trade, or one that showed a coin the record had refused,
would make the message and the record disagree.
"""

from __future__ import annotations

from datetime import datetime, timezone

import pytest
from sqlalchemy import func, select

from alpha_engine.core.display import format_price
from alpha_engine.core.side import Side
from alpha_engine.database.models import PaperTrade, ScoreSnapshot, SignalLog
from alpha_engine.market_data.schemas import BinanceMarket, Listing
from alpha_engine.pipeline import Pipeline
from alpha_engine.signals.paper import PaperTrader
from tests.test_binance import _Binance, contract, falling_market, next_morning, on_futures, run
from tests.test_pipeline import (
    CapturingNotifier,
    _best_coin,
    _Ingestion,
    _live_params,
    _midnight,
    _today_candle,
    seed_bull,
)


def ask(session, p, today, market: BinanceMarket | None) -> list[str]:
    """The messages for somebody who asks now."""
    return Pipeline(
        ingestion=_Ingestion("success", today), notifier=CapturingNotifier(), params=p,
        binance=None if market is None else _Binance(market),
    ).signals_now(session)


def everything_stored(session) -> list:
    """Every trade, journal entry and score, to prove that nothing changed."""
    session.expire_all()
    trades = [
        (t.id, t.status, t.entry_price, t.stop_price, t.started_at, t.bars_held)
        for t in session.scalars(select(PaperTrade))
    ]
    return [trades, *(session.scalar(select(func.count()).select_from(table))
                      for table in (SignalLog, ScoreSnapshot))]


@pytest.fixture()
def waiting(session, params):
    """Two shorts chosen without a live price, waiting for the next morning."""
    p, today = falling_market(session, params)
    Pipeline(notifier=CapturingNotifier(), params=p).run(session)
    trades = PaperTrader(p).pending_positions(session, Side.SHORT)
    names = [symbol for _, symbol in PaperTrader(p).with_symbols(session, trades)]
    assert len(names) == 2
    return p, today, names


# ---------------------------------------------------------------- what is sent


def test_waiting_trades_are_shown_at_the_price_now(session, waiting) -> None:
    """The evening this was asked for: four shorts, and no numbers until morning."""
    p, today, names = waiting
    before = everything_stored(session)
    head, *cards = ask(session, p, today, on_futures(today))
    assert head.startswith("SIGNALS RIGHT NOW\n")
    assert "India time" in head.split("\n")[1]
    assert "SPOT: nothing to buy, because the market is falling. Bitcoin's last" in head
    assert f"BINANCE FUTURES: 2 to short: {', '.join(names)}. One message for each." in head
    assert "Left out" not in head and "Still running" not in head and "WARNING" not in head

    assert len(cards) == 2
    for name, text in zip(names, cards, strict=True):
        price = today[name].close
        assert text.startswith(f"PAPER TEST — SHORT {name}\nPaper test only.")
        assert f"BINANCE FUTURES: {name}USDT, short" in text
        assert f"entry   {price * 1.01:,.4f}  (price at " in text
        assert f"price the same trade is: entry {format_price(price)}, stop " in text
        assert "My own record starts this trade at " in text
        assert "5:30 AM India time." in text
    assert everything_stored(session) == before


def test_asking_just_before_a_scan_does_not_do_its_work(session, waiting) -> None:
    """At 5:35 AM the waiting trades could begin. That is for the scan at 5:47."""
    p, today, names = waiting
    morning = next_morning(today, names[0], today[names[0]].close, today[names[0]].close)
    before = everything_stored(session)
    _, *cards = ask(session, p, morning, on_futures(morning))
    assert len(cards) == 2
    assert all("My own record starts this trade at " in c for c in cards)
    assert everything_stored(session) == before


def test_only_the_coins_that_are_shown_are_asked_for(session, waiting) -> None:
    """Every extra price is another second of waiting."""
    p, today, names = waiting
    p.signals.watchlist_min_composite = 0.0
    prices = _Ingestion("success", today)
    Pipeline(ingestion=prices, notifier=CapturingNotifier(), params=p,
             binance=_Binance(on_futures(today))).signals_now(session)
    assert prices.asked == set(names)


def test_a_running_trade_says_since_when_and_from_which_price(session, params) -> None:
    p, today = falling_market(session, params)
    run(session, p, today, on_futures(today))
    later = {c: _today_candle(_midnight(), k.open, k.close * 0.98) for c, k in today.items()}
    before = everything_stored(session)
    _, *cards = ask(session, p, later, on_futures(later))
    trades = {s: t for t, s in PaperTrader(p).with_symbols(
        session, PaperTrader(p).open_positions(session))}
    assert len(cards) == len(trades) == 2
    for text in cards:
        name = text.split("\n")[0].split()[-1]
        assert f"entry   {later[name].close * 1.01:,.4f}  (price at " in text      # a new start
        assert "My own record has been in this trade since " in text
        assert f", from {format_price(trades[name].entry_price)}." in text
    assert everything_stored(session) == before


def test_a_buy_is_shown_for_both_markets(session, params) -> None:
    seed_bull(session)
    p = _live_params(params)
    p.signals.warning = "This rule has been losing."
    symbol, close = _best_coin(session, p)
    today = {symbol: _today_candle(_midnight(), close, close)}
    market = BinanceMarket(
        spot={symbol: Listing(symbol=f"{symbol}USDT", price=close)},
        futures={symbol: contract(close, symbol=f"{symbol}USDT")},
    )
    run(session, p, today, market)
    head, card = ask(session, p, today, market)
    assert f"SPOT: 1 to buy: {symbol}. See the next message." in head
    assert "Each buy can be made on spot or on futures. Take one, not both." in head
    assert "BINANCE FUTURES: nothing to short, because shorts are switched off." in head
    assert card.startswith(f"PAPER TEST — BUY {symbol}\nThis rule has been losing.")
    assert f"SPOT: buy {symbol}" in card and "long (buy first)" in card


# ---------------------------------------------------------------- what is not sent, and why


def test_a_coin_the_record_refused_is_named_but_not_recommended(session, params) -> None:
    p, today = falling_market(session, params)
    p.risk.max_concurrent_positions = 1
    first = run(session, p, today, on_futures(today))[1][1].split("\n")[0].split()[-1]
    head, *cards = ask(session, p, today, on_futures(today))
    assert [c.split("\n")[0].split()[-1] for c in cards] == [first]
    assert f"1 to short: {first}. See the next message." in head
    assert "Left out: " in head and "max concurrent positions (1)" in head


def test_the_newest_decision_counts_not_an_older_one(session, waiting) -> None:
    """Refused last week and chosen today, or the other way round."""
    p, today, names = waiting
    gone = session.scalars(select(PaperTrade)).first()
    session.delete(gone)
    for reason in ("the book was full", "too much like NEAR"):
        session.add(SignalLog(
            ts=datetime.now(timezone.utc), symbol=names[0], side="short", taken=False,
            decline_reason=reason, entry_price=1, stop_price=1, target_price=1, risk_reward=2,
            position_size_usd=1, position_fraction=0.1, expected_holding_bars=20, confidence=0,
            composite_score=70, regime="bear", reasoning="",
        ))
    session.commit()
    head, *cards = ask(session, p, today, on_futures(today))
    assert len(cards) == 1
    assert f"Left out: {names[0]} (too much like NEAR)" in head


def test_a_finished_trade_does_not_answer_for_a_new_one(session, params) -> None:
    """The coin was traded and is done. It qualifies again, which the scan will judge."""
    p, today = falling_market(session, params)
    run(session, p, today, on_futures(today))
    trade = session.scalars(select(PaperTrade)).first()
    trade.status = "closed"
    session.commit()
    [(_, symbol)] = PaperTrader(p).with_symbols(session, [trade])
    head, *cards = ask(session, p, today, on_futures(today))
    assert len(cards) == 1
    assert f"Left out: {symbol} (new, my next scan decides)" in head


def test_a_coin_nobody_has_judged_yet_waits_for_the_next_scan(session, params) -> None:
    p, today = falling_market(session, params)
    head, *cards = ask(session, p, today, on_futures(today))
    assert cards == []
    assert "nothing to short, because every coin that qualifies was left out." in head
    assert head.count("(new, my next scan decides)") == 2


def test_a_trade_that_would_not_be_started_today_is_only_named(session, params) -> None:
    """Weak when it was chosen, not weak enough now. Too late is not a signal."""
    p, today = falling_market(session, params)
    run(session, p, today, on_futures(today))
    names = sorted(t.symbol for t in PaperTrader(p).open_trades(session))
    p.shorts.min_score = {"bull": 101.0, "neutral": 99.9, "bear": 99.9}
    head, *cards = ask(session, p, today, on_futures(today))
    assert cards == []
    assert f"Still running, but too late to start now: {', '.join(names)}" in head
    assert "nothing to short, because no coin is weak enough." in head


def test_no_live_price_and_no_contract_are_named(session, waiting) -> None:
    p, today, (first, second) = waiting
    without = {c: k for c, k in today.items() if c != first}
    head, *cards = ask(session, p, without, on_futures(today))
    assert len(cards) == 1
    assert f"Left out: {first} (no live price right now)" in head

    head, *_ = ask(session, p, today, on_futures(today, second))
    assert f"{second} (Binance has no futures contract for {second})" in head
    assert "Still running" not in head                        # named once, not twice


def test_when_binance_is_silent_the_message_says_so(session, waiting) -> None:
    p, today, names = waiting
    down = BinanceMarket(spot_problem="it did not answer", futures_problem="it had an error")
    head, *cards = ask(session, p, today, down)
    assert "WARNING: Binance's spot prices could not be read: it did not answer." in head
    assert "WARNING: Binance's futures prices could not be read: it had an error." in head
    assert len(cards) == len(names)
    assert all("I could not read the price on Binance: it had an error." in c for c in cards)
    assert all("the same trade is: entry " in c for c in cards)


def test_without_binance_the_plain_card_is_sent(session, waiting) -> None:
    p, today, _ = waiting
    _, *cards = ask(session, p, today, None)
    assert len(cards) == 2
    for text in cards:
        assert "live price " in text and "BINANCE" not in text
        assert text.split("\n")[-1].startswith("My own record starts this trade at ")


def test_old_prices_are_said_out_loud(session, waiting) -> None:
    p, today, _ = waiting
    p.market_data.max_price_age_hours = 1.0
    assert "WARNING: newest price is from" in ask(session, p, today, on_futures(today))[0]


# ---------------------------------------------------------------- the command


@pytest.mark.parametrize(("arrived", "code"), [(3, 0), (2, 1)])
def test_the_command_prints_and_sends_them(session, waiting, monkeypatch, capsys, arrived, code):
    import typer

    from alpha_engine import cli
    from tests.test_paper import _patched_session

    p, today, _ = waiting
    sent: list[str] = []

    class Telegram:
        def send_many(self, messages: list[str]) -> int:
            sent.extend(messages)
            return arrived

    monkeypatch.setattr("alpha_engine.notifications.telegram.TelegramNotifier", Telegram)
    monkeypatch.setattr(cli, "_live_pipeline", lambda: Pipeline(
        ingestion=_Ingestion("success", today), notifier=CapturingNotifier(), params=p,
        binance=_Binance(on_futures(today)),
    ))
    with _patched_session(session):
        if code:
            with pytest.raises(typer.Exit) as caught:
                cli.cmd_send_signals(telegram=True)
            assert caught.value.exit_code == code
        else:
            cli.cmd_send_signals(telegram=True)
    out = capsys.readouterr().out
    assert len(sent) == 3 and all(m in out for m in sent)
    assert f"{arrived} of 3 messages sent to Telegram" in out

    sent.clear()
    with _patched_session(session):
        cli.cmd_send_signals(telegram=False)
    assert sent == []
