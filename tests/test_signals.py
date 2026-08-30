"""Signal generator and position sizing."""

from __future__ import annotations

from datetime import datetime, timezone

import numpy as np
import pytest

from alpha_engine.risk.sizing import portfolio_capacity, size_position
from alpha_engine.scoring.engine import ScoringEngine
from alpha_engine.signals.generator import SignalGenerator
from alpha_engine.signals.schemas import TradeSignal
from tests.test_scoring import make_scan_params, seed_asset

T0 = datetime(2026, 1, 1, tzinfo=timezone.utc)


# ---------------------------------------------------------------- sizing


def test_size_position_hand_computed(params) -> None:
    # $10k capital, 1% risk = $100 budget; entry 100, stop 90 -> 10 units
    sized = size_position(100.0, 90.0, 10_000.0, params.risk)
    assert sized is not None
    assert sized.quantity == pytest.approx(10.0)
    assert sized.size_usd == pytest.approx(1_000.0)
    assert sized.fraction == pytest.approx(0.10)


def test_size_position_cap_binds(params) -> None:
    # Tight stop would give huge size; 25% cap must bind
    sized = size_position(100.0, 99.9, 10_000.0, params.risk)
    assert sized is not None
    assert sized.size_usd == pytest.approx(2_500.0)
    assert sized.fraction == pytest.approx(0.25)


def test_size_position_invalid_geometry(params) -> None:
    assert size_position(100.0, 100.0, 10_000.0, params.risk) is None
    assert size_position(100.0, 110.0, 10_000.0, params.risk) is None


def test_portfolio_capacity_limits(params) -> None:
    ok, _ = portfolio_capacity(0, 0.0, 10_000.0, params.risk)
    assert ok
    blocked, reason = portfolio_capacity(5, 0.0, 10_000.0, params.risk)
    assert not blocked and "concurrent" in reason
    blocked, reason = portfolio_capacity(1, 8_000.0, 10_000.0, params.risk)
    assert not blocked and "exposure" in reason


# ---------------------------------------------------------------- schema


def test_signal_geometry_validated() -> None:
    with pytest.raises(ValueError):
        TradeSignal(
            symbol="BTC", created_at=T0, regime="bull",
            entry_price=100.0, stop_price=110.0, target_price=120.0,
            risk_reward=2.0, composite_score=80.0, confidence=0.8,
            position_size_usd=1000.0, position_fraction=0.1,
            expected_holding_bars=20,
        )


# ---------------------------------------------------------------- generator


def seed_bull_universe(session, extra_symbols: list[str] | None = None) -> None:
    rng = np.random.default_rng(6)
    n = 80
    jitter = lambda: 1 + rng.normal(0, 0.003, n)  # noqa: E731
    seed_asset(session, "BTC", 100 * 1.01 ** np.arange(n) * jitter())
    for i, sym in enumerate(extra_symbols or ["AAA", "BBB"]):
        seed_asset(session, sym, (50 + i) * 1.012 ** np.arange(n) * jitter())
    session.commit()


def test_pegged_asset_never_reaches_signals(session, params) -> None:
    """Regression: stablecoins swept the top ranks on the first live run."""
    rng = np.random.default_rng(21)
    n = 120
    seed_asset(session, "BTC", 100 * 1.01 ** np.arange(n) * (1 + rng.normal(0, 0.003, n)))
    seed_asset(session, "USDG", np.ones(n) * (1 + rng.normal(0, 0.0004, n)))
    session.commit()

    p = make_scan_params(params, n_bars_min=100)
    p.peg_screen.lookback_bars = 90
    p.signals.min_composite = {"bull": 0.0, "neutral": 0.0, "bear": 101.0}
    scan = ScoringEngine(p).scan(session, persist=False)

    assert "USDG" in scan.skipped
    assert "pegged" in scan.skipped["USDG"]
    assert all(s.symbol != "USDG" for s in scan.scores)
    signals = SignalGenerator(p).generate(session, scan)
    assert all(s.symbol != "USDG" for s in signals)


def test_generator_produces_valid_cards_in_bull(session, params) -> None:
    seed_bull_universe(session)
    p = make_scan_params(params)
    p.signals.min_composite = {"bull": 10.0, "neutral": 80.0, "bear": 101.0}
    scan = ScoringEngine(p).scan(session, persist=False)
    signals = SignalGenerator(p).generate(session, scan)

    assert signals, "bull regime + low threshold must produce signals"
    for s in signals:
        assert s.stop_price < s.entry_price < s.target_price
        assert s.risk_reward == pytest.approx(p.signals.target_risk_reward)
        assert 0 < s.confidence <= 1
        assert s.position_size_usd > 0
        assert len(s.reasoning) >= 2
        # target consistent with declared R:R
        risk = s.entry_price - s.stop_price
        assert s.target_price == pytest.approx(s.entry_price + s.risk_reward * risk)


def test_generator_respects_top_n(session, params) -> None:
    seed_bull_universe(session, ["AAA", "BBB", "CCC", "DDD"])
    p = make_scan_params(params)
    p.signals.min_composite = {"bull": 0.0, "neutral": 80.0, "bear": 101.0}
    p.signals.top_n = 2
    scan = ScoringEngine(p).scan(session, persist=False)
    signals = SignalGenerator(p).generate(session, scan)
    assert len(signals) <= 2


def test_generator_silent_in_bear_regime(session, params) -> None:
    rng = np.random.default_rng(8)
    n = 80
    jitter = lambda: 1 + rng.normal(0, 0.003, n)  # noqa: E731
    seed_asset(session, "BTC", 500 * 0.985 ** np.arange(n) * jitter())  # falling BTC
    seed_asset(session, "AAA", 50 * 1.02 ** np.arange(n) * jitter())    # rising alt
    session.commit()

    p = make_scan_params(params)
    p.signals.min_composite = {"bull": 0.0, "neutral": 0.0, "bear": 101.0}
    scan = ScoringEngine(p).scan(session, persist=False)
    assert scan.regime.regime.value == "bear"
    signals = SignalGenerator(p).generate(session, scan)
    assert signals == []  # rising alt is irrelevant: the regime gate closed


def test_watchlist_appears_only_in_blocked_regime(session, params) -> None:
    """Bear regime: no signals, but candidates are still published."""
    rng = np.random.default_rng(31)
    n = 80
    jitter = lambda: 1 + rng.normal(0, 0.003, n)  # noqa: E731
    seed_asset(session, "BTC", 500 * 0.985 ** np.arange(n) * jitter())  # falling
    seed_asset(session, "AAA", 50 * 1.02 ** np.arange(n) * jitter())    # rising
    session.commit()

    p = make_scan_params(params)
    p.signals.watchlist_min_composite = 0.0
    scan = ScoringEngine(p).scan(session, persist=False)
    assert scan.regime.regime.value == "bear"

    gen = SignalGenerator(p)
    assert gen.generate(session, scan) == []
    watch = gen.watchlist(session, scan)
    assert watch, "bear regime should still publish candidates"
    for w in watch:
        assert w.actionable is False
        assert w.confidence == 0.0
        assert "WATCHLIST ONLY" in w.reasoning[0]


def test_no_watchlist_when_signals_exist(session, params) -> None:
    """If actionable signals exist, near-misses are noise."""
    seed_bull_universe(session)
    p = make_scan_params(params)
    p.signals.min_composite = {"bull": 0.0, "neutral": 0.0, "bear": 101.0}
    scan = ScoringEngine(p).scan(session, persist=False)
    gen = SignalGenerator(p)
    signals = gen.generate(session, scan)
    assert signals
    assert gen.watchlist(session, scan, n_signals=len(signals)) == []


def test_near_miss_watchlist_when_threshold_not_met(session, params) -> None:
    """The silence bug: no signals AND no watchlist left nothing to read."""
    seed_bull_universe(session)
    p = make_scan_params(params)
    # Threshold nobody reaches, but near-misses should still surface.
    p.signals.min_composite = {"bull": 99.0, "neutral": 99.0, "bear": 101.0}
    p.signals.watchlist_min_composite = 0.0
    p.signals.watchlist_near_miss_margin = 99.0
    scan = ScoringEngine(p).scan(session, persist=False)

    gen = SignalGenerator(p)
    assert gen.generate(session, scan) == []
    watch = gen.watchlist(session, scan, n_signals=0)
    assert watch, "near-misses must be published when nothing qualifies"
    assert all(w.actionable is False for w in watch)
    assert "short by" in watch[0].reasoning[0]
    assert "threshold" in watch[0].reasoning[0]


def test_watchlist_states_regime_block_in_bear(session, params) -> None:
    rng = np.random.default_rng(41)
    n = 80
    jitter = lambda: 1 + rng.normal(0, 0.003, n)  # noqa: E731
    seed_asset(session, "BTC", 500 * 0.985 ** np.arange(n) * jitter())
    seed_asset(session, "AAA", 50 * 1.02 ** np.arange(n) * jitter())
    session.commit()

    p = make_scan_params(params)
    p.signals.watchlist_min_composite = 0.0
    scan = ScoringEngine(p).scan(session, persist=False)
    watch = SignalGenerator(p).watchlist(session, scan, n_signals=0)
    assert watch
    assert "BEAR regime blocks new longs" in watch[0].reasoning[0]


def test_watchlist_never_paper_traded(session, params) -> None:
    """Hard safety property: non-actionable ideas must not reach the ledger."""
    from alpha_engine.signals.paper import PaperTrader

    rng = np.random.default_rng(33)
    n = 80
    jitter = lambda: 1 + rng.normal(0, 0.003, n)  # noqa: E731
    seed_asset(session, "BTC", 500 * 0.985 ** np.arange(n) * jitter())
    seed_asset(session, "AAA", 50 * 1.02 ** np.arange(n) * jitter())
    session.commit()

    p = make_scan_params(params)
    p.signals.watchlist_min_composite = 0.0
    scan = ScoringEngine(p).scan(session, persist=False)
    watch = SignalGenerator(p).watchlist(session, scan)
    assert watch

    trader = PaperTrader(p)
    assert trader.open_from_signals(session, watch) == []
    assert trader.open_positions(session) == []


def test_illiquid_candidate_rejected(session, params) -> None:
    """Capacity gate: thin names never become signals."""
    rng = np.random.default_rng(35)
    n = 80
    jitter = lambda: 1 + rng.normal(0, 0.003, n)  # noqa: E731
    seed_asset(session, "BTC", 100 * 1.01 ** np.arange(n) * jitter())
    # $100 price x 100 units = $10k/day, far below the $5m ADV floor
    seed_asset(session, "THIN", 100 * 1.02 ** np.arange(n) * jitter(), volume=100.0)
    session.commit()

    p = make_scan_params(params)
    p.signals.min_composite = {"bull": 0.0, "neutral": 0.0, "bear": 101.0}
    scan = ScoringEngine(p).scan(session, persist=False)
    assert any(s.symbol == "THIN" for s in scan.scores)  # scored...
    signals = SignalGenerator(p).generate(session, scan)
    assert all(s.symbol != "THIN" for s in signals)      # ...but not tradeable


def test_generator_threshold_filters_low_scores(session, params) -> None:
    seed_bull_universe(session)
    p = make_scan_params(params)
    p.signals.min_composite = {"bull": 99.9, "neutral": 99.9, "bear": 101.0}
    scan = ScoringEngine(p).scan(session, persist=False)
    signals = SignalGenerator(p).generate(session, scan)
    assert all(s.composite_score >= 99.9 for s in signals)
