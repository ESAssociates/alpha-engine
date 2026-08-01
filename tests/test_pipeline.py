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
    assert second.n_paper_opened == 0          # same symbols already open
    trader = PaperTrader(p)
    assert len(trader.open_positions(session)) == first.n_paper_opened


def test_cycle_report_renders(session, params) -> None:
    from alpha_engine.dashboard.report import render_report
    from alpha_engine.scoring.engine import ScoringEngine

    seed_bull(session)
    p = make_scan_params(params)
    scan = ScoringEngine(p).scan(session, persist=False)
    html = render_report(session, scan)
    assert "<html" in html and "Scoreboard" in html
    assert "AAA" in html or "BTC" in html
    assert "not financial advice" in html
