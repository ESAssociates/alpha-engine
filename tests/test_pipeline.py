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

    def __init__(self, status: str) -> None:
        self._status = status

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
