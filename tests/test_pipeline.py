"""Full-cycle orchestration on a synthetic database, notifier captured."""

from __future__ import annotations

from alpha_engine.pipeline import Pipeline
from alpha_engine.signals.paper import PaperTrader
from tests.test_scoring import make_scan_params, seed_asset


class CapturingNotifier:
    """Stands in for Telegram: records messages, always 'succeeds'."""

    def __init__(self) -> None:
        self.messages: list[str] = []

    def send_many(self, messages: list[str]) -> int:
        self.messages.extend(messages)
        return len(messages)


def seed_bull(session) -> None:
    import numpy as np

    rng = np.random.default_rng(12)
    n = 80
    jitter = lambda: 1 + rng.normal(0, 0.003, n)  # noqa: E731
    seed_asset(session, "BTC", 100 * 1.01 ** np.arange(n) * jitter())
    seed_asset(session, "AAA", 50 * 1.015 ** np.arange(n) * jitter())
    session.commit()


def test_full_cycle_offline(session, params) -> None:
    seed_bull(session)
    p = make_scan_params(params)
    p.signals.min_composite = {"bull": 10.0, "neutral": 80.0, "bear": 101.0}
    notifier = CapturingNotifier()

    summary = Pipeline(ingestion=None, notifier=notifier, params=p).run(session)

    assert summary.ingested is False           # offline run
    assert summary.regime == "bull"
    assert summary.n_scored >= 2
    assert summary.n_signals >= 1
    assert summary.n_paper_opened == summary.n_signals
    assert summary.notified is True
    # first message is the cycle summary; one card per signal follows
    assert len(notifier.messages) == 1 + summary.n_signals
    assert "cycle complete" in notifier.messages[0]


def test_cycle_is_idempotent_for_open_positions(session, params) -> None:
    seed_bull(session)
    p = make_scan_params(params)
    p.signals.min_composite = {"bull": 10.0, "neutral": 80.0, "bear": 101.0}
    pipeline = Pipeline(ingestion=None, notifier=CapturingNotifier(), params=p)

    first = pipeline.run(session)
    second = pipeline.run(session)

    assert first.n_paper_opened >= 1
    assert second.n_paper_opened == 0          # same symbols already live
    trader = PaperTrader(p)
    # Positions are pending until a bar prints after the signal.
    assert len(trader.live_positions(session)) == first.n_paper_opened


def test_cycle_report_renders(session, params) -> None:
    from alpha_engine.dashboard.report import render_report
    from alpha_engine.scoring.engine import ScoringEngine
    from alpha_engine.signals.generator import SignalGenerator

    seed_bull(session)
    p = make_scan_params(params)
    p.signals.min_composite = {"bull": 0.0, "neutral": 0.0, "bear": 101.0}
    scan = ScoringEngine(p).scan(session, persist=False)
    signals = SignalGenerator(p).generate(session, scan)
    html = render_report(session, scan, signals, [], starting_capital=10_000.0)

    assert "<html" in html
    for section in ["Market regime", "Signals", "Paper-trading performance",
                    "Scoreboard", "Excluded this scan"]:
        assert section in html, f"missing section: {section}"
    assert "not financial advice" in html
    assert "AAA" in html or "BTC" in html


def test_report_states_small_sample_caveat(session, params) -> None:
    """A report showing 1 trade must say the sample proves nothing."""
    from alpha_engine.dashboard.report import render_report
    from alpha_engine.scoring.engine import ScoringEngine
    from tests.test_performance import add_trade

    seed_bull(session)
    add_trade(session, "AAA", 250.0)
    p = make_scan_params(params)
    scan = ScoringEngine(p).scan(session, persist=False)
    html = render_report(session, scan, [], [], starting_capital=10_000.0)
    assert "too small to conclude" in html


# ---------------------------------------------------------------- old prices must be announced


class _Ingestion:
    """Stands in for the download stage with a fixed outcome."""

    def __init__(self, status: str, today: dict | None = None) -> None:
        self._status = status
        self.today = today or {}
        self.asked: set[str] = set()

    def refresh_today(self, session, symbols):
        self.asked = set(symbols)
        return self.today

    def run(self, session):
        from types import SimpleNamespace

        return SimpleNamespace(status=self._status)


def _first_message(session, params, ingestion) -> str:
    seed_bull(session)
    notifier = CapturingNotifier()
    p = make_scan_params(params)
    p.market_data.max_price_age_hours = params.market_data.max_price_age_hours
    Pipeline(ingestion=ingestion, notifier=notifier, params=p).run(session)
    return notifier.messages[0]


def test_failed_download_is_said_out_loud(session, params) -> None:
    msg = _first_message(session, params, _Ingestion("failed"))
    assert "WARNING: new prices could not be downloaded" in msg


def test_successful_download_of_fresh_prices_adds_no_warning(session, params) -> None:
    params.market_data.max_price_age_hours = 1e9          # synthetic bars are old
    msg = _first_message(session, params, _Ingestion("success"))
    assert "WARNING" not in msg


def test_old_prices_are_dated_even_when_the_download_claims_success(session, params) -> None:
    params.market_data.max_price_age_hours = 1.0
    msg = _first_message(session, params, _Ingestion("success"))
    assert "WARNING: newest price is from" in msg
    assert "out of date" in msg


# ---------------------------------------------------------------- the price on the card


def _today_candle(day, open_: float, last: float):
    """A day that has begun and not ended."""
    from alpha_engine.market_data.schemas import Candle

    return Candle(ts=day, open=open_, high=max(open_, last) * 1.01,
                  low=min(open_, last) * 0.99, close=last, volume=1e6)


def _live_params(params):
    from alpha_engine.config.settings import DisplayParams

    p = make_scan_params(params)
    p.signals.min_composite = {"bull": 10.0, "neutral": 80.0, "bear": 101.0}
    p.signals.top_n = 1
    p.display = DisplayParams(timezone="Asia/Kolkata", label="India time")
    return p


def _midnight():
    from datetime import datetime, timezone

    return datetime.now(timezone.utc).replace(hour=0, minute=0, second=0, microsecond=0)


def _best_coin(session, p) -> tuple[str, float]:
    """The coin that will be offered, and the close it is chosen from."""
    from alpha_engine.scoring.engine import ScoringEngine
    from alpha_engine.signals.generator import SignalGenerator

    scan = ScoringEngine(p).scan(session, persist=False)
    signal = SignalGenerator(p).generate(session, scan)[0]
    return signal.symbol, signal.entry_price


def _run(session, p, ingestion) -> list[str]:
    notifier = CapturingNotifier()
    Pipeline(ingestion=ingestion, notifier=notifier, params=p).run(session)
    return notifier.messages


def test_a_recommendation_is_made_and_recorded_at_the_live_price(session, params) -> None:
    """The owner was told to short ZRO at 0.568 while it traded at 0.60.

    0.568 was the close at 5:30 that morning. What a card offers must be the
    price now, and the paper trade must begin right then at that price.
    """
    from sqlalchemy import select

    from alpha_engine.core.display import format_price
    from alpha_engine.database.models import PaperTrade

    seed_bull(session)
    p = _live_params(params)
    symbol, close = _best_coin(session, p)
    live = close * 1.01
    ingestion = _Ingestion("success", {symbol: _today_candle(_midnight(), close, live)})
    messages = _run(session, p, ingestion)

    assert symbol in ingestion.asked                      # the price was asked for again
    trade = session.scalars(select(PaperTrade)).one()
    assert trade.status == "open"                         # not waiting for tomorrow
    assert trade.started_at is not None
    assert trade.entry_price == live * 1.0005
    card = messages[1]
    assert f"live price {format_price(live)} at " in card
    assert "India time" in card and "India time" in messages[0].split("\n")[1]
    # The card and the record agree to the last digit.
    for label, price in (("entry", trade.entry_price), ("stop", trade.stop_price),
                         ("target", trade.target_price)):
        assert f"{label:<8}{format_price(price)}" in card
    assert f"last daily close, {format_price(close)}; the price has risen 1.0% since" in card
    assert "starts" not in card
    assert not any(m.startswith("STARTED") for m in messages)
    assert "paper opened: 1" in messages[0]


def test_no_live_price_means_no_recommendation(session, params) -> None:
    from sqlalchemy import select

    from alpha_engine.database.models import PaperTrade, SignalLog

    seed_bull(session)
    p = _live_params(params)
    symbol, _ = _best_coin(session, p)
    messages = _run(session, p, _Ingestion("success", {}))
    assert list(session.scalars(select(PaperTrade))) == []
    assert not any("LONG" in m for m in messages)
    assert f"not opened: {symbol} (no live price right now)" in messages[0]
    # Nothing is hidden: the journal has it with the reason.
    assert session.scalars(select(SignalLog)).one().decline_reason == "no live price right now"


def test_a_failed_download_recommends_nothing_and_asks_no_more(session, params) -> None:
    from sqlalchemy import select

    from alpha_engine.database.models import PaperTrade

    seed_bull(session)
    p = _live_params(params)
    symbol, close = _best_coin(session, p)
    ingestion = _Ingestion("failed", {symbol: _today_candle(_midnight(), close, close)})
    messages = _run(session, p, ingestion)
    assert ingestion.asked == set()
    assert list(session.scalars(select(PaperTrade))) == []
    assert "WARNING: new prices could not be downloaded" in messages[0]


def test_a_price_that_ran_past_the_stop_is_not_offered(session, params) -> None:
    """The reason for the trade has already been proven wrong."""
    from sqlalchemy import select

    from alpha_engine.database.models import PaperTrade

    seed_bull(session)
    p = _live_params(params)
    symbol, close = _best_coin(session, p)
    crashed = {symbol: _today_candle(_midnight(), close, close * 0.5)}
    messages = _run(session, p, _Ingestion("success", crashed))
    assert list(session.scalars(select(PaperTrade))) == []
    assert f"{symbol} (the price has already passed the stop)" in messages[0]


def test_a_refused_buy_is_still_shown_at_the_live_price(session, params) -> None:
    from alpha_engine.core.display import format_price

    seed_bull(session)
    p = _live_params(params)
    symbol, close = _best_coin(session, p)
    p.risk.max_concurrent_positions = 0                   # the book is always full
    live = close * 1.01
    card = next(
        m for m in _run(session, p, _Ingestion(
            "success", {symbol: _today_candle(_midnight(), close, live)}))
        if m.startswith("[NOT TAKEN]")
    )
    assert f"live price {format_price(live)} at" in card
    assert f"entry   {format_price(live)}\n" in card
    assert "NOT OPENED" in card


def test_without_a_download_a_trade_waits_and_says_so(session, params) -> None:
    """Offline runs have no live price, so the old way is kept for them."""
    from sqlalchemy import select

    from alpha_engine.database.models import PaperTrade

    seed_bull(session)
    p = _live_params(params)
    card = _run(session, p, None)[1]
    trade = session.scalars(select(PaperTrade)).one()
    assert (trade.status, trade.started_at) == ("pending", None)
    assert "NOT a live price" in card
    assert "starts  " in card and "5:30 AM India time" in card


def test_a_trade_that_waited_is_announced_when_it_starts(session, params) -> None:
    """Those already waiting when live prices arrived still begin at the open."""
    from datetime import timedelta

    from sqlalchemy import select

    from alpha_engine.core.display import format_price
    from alpha_engine.database.models import PaperTrade

    seed_bull(session)
    p = _live_params(params)
    _run(session, p, None)
    trade = session.scalars(select(PaperTrade)).one()
    symbol, close = _best_coin(session, p)
    tomorrow = _midnight() + timedelta(days=1)
    opened = {symbol: _today_candle(tomorrow, close * 1.10, close * 1.11)}
    messages = _run(session, p, _Ingestion("success", opened))
    started = [m for m in messages if m.startswith("STARTED")]
    assert len(started) == 1
    assert started[0].startswith(f"STARTED {symbol} — paper trade")
    assert trade.entry_price == close * 1.10 * 1.0005
    for price in (trade.entry_price, trade.stop_price, trade.target_price):
        assert format_price(price) in started[0]
    assert "5:30 AM India time. These numbers are final." in started[0]
    # Announced once.
    again = _run(session, p, _Ingestion("success", opened))
    assert not any(m.startswith("STARTED") for m in again)
