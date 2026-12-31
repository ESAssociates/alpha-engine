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


def test_a_card_is_priced_now_and_the_trade_is_announced_when_it_starts(session, params) -> None:
    """The owner was told to short ZRO at 0.568 while it traded at 0.60.

    0.568 was the close at 5:30 that morning. The card must show the price at
    the moment it is sent, and the real numbers must follow once they exist.
    """
    from datetime import datetime, timedelta, timezone

    from sqlalchemy import select

    from alpha_engine.config.settings import DisplayParams
    from alpha_engine.core.display import format_price, format_time
    from alpha_engine.database.models import PaperTrade

    seed_bull(session)
    p = make_scan_params(params)
    p.signals.min_composite = {"bull": 10.0, "neutral": 80.0, "bear": 101.0}
    p.signals.top_n = 1
    p.display = DisplayParams(timezone="Asia/Kolkata", label="India time")

    first = CapturingNotifier()
    midnight = datetime.now(timezone.utc).replace(hour=0, minute=0, second=0, microsecond=0)
    Pipeline(ingestion=_Ingestion("success"), notifier=first, params=p).run(session)
    trade = session.scalars(select(PaperTrade)).one()
    close = trade.signal_price
    assert "today's price was not available" in first.messages[1]
    session.delete(trade)
    session.commit()

    symbol = first.messages[1].split(" ")[0]
    second = CapturingNotifier()
    moved = {symbol: _today_candle(midnight, close, close * 1.06)}
    Pipeline(ingestion=_Ingestion("success", moved), notifier=second, params=p).run(session)
    card = second.messages[1]
    assert f"entry   {format_price(close * 1.06)}  (the price now, 6.0% above" in card
    starts = format_time(midnight + timedelta(days=1), p.display)
    assert starts.endswith("5:30 AM India time")
    assert f"starts  {starts}" in card
    assert "India time" in second.messages[0].split("\n")[1]

    # The next day begins at a price of its own, and that is what is recorded.
    trade = session.scalars(select(PaperTrade)).one()
    third = CapturingNotifier()
    opened = {symbol: _today_candle(midnight + timedelta(days=1), close * 1.10, close * 1.11)}
    Pipeline(ingestion=_Ingestion("success", opened), notifier=third, params=p).run(session)
    started = [m for m in third.messages if m.startswith("STARTED")]
    assert len(started) == 1
    assert started[0].startswith(f"STARTED {symbol} — paper trade")
    assert trade.entry_price == close * 1.10 * 1.0005
    for price in (trade.entry_price, trade.stop_price, trade.target_price):
        assert format_price(price) in started[0]
    assert f"started {starts}" in started[0]
    # Announced once.
    fourth = CapturingNotifier()
    Pipeline(ingestion=_Ingestion("success", opened), notifier=fourth, params=p).run(session)
    assert not any(m.startswith("STARTED") for m in fourth.messages)
