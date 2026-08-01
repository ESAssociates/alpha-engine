"""Scoring engine: composite math and end-to-end scan on a synthetic DB."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone

import numpy as np
import pytest

from alpha_engine.database.models import ScoreSnapshot
from alpha_engine.database.repository import upsert_asset, upsert_bars
from alpha_engine.market_data.schemas import Candle
from alpha_engine.scoring.engine import ScoringEngine
from alpha_engine.scoring.schemas import Regime
from alpha_engine.scoring.strategy_helpers import weighted_composite

# Far enough back that seeded history is comfortably older than the
# default min_listing_age_days; the age test overrides the threshold.
T0 = datetime(2025, 1, 1, tzinfo=timezone.utc)


# ---------------------------------------------------------------- composite


def test_composite_hand_computed() -> None:
    scores = {"trend": 80.0, "momentum": 60.0}
    weights = {"trend": 0.25, "momentum": 0.25, "volume": 0.5}
    # only trend+momentum present: (0.25*80 + 0.25*60) / 0.5 = 70
    assert weighted_composite(scores, weights) == pytest.approx(70.0)


def test_composite_renormalizes_missing_factors() -> None:
    full = weighted_composite({"a": 100.0, "b": 0.0}, {"a": 0.5, "b": 0.5})
    partial = weighted_composite({"a": 100.0}, {"a": 0.5, "b": 0.5})
    assert full == pytest.approx(50.0)
    assert partial == pytest.approx(100.0)  # judged only on what exists


def test_composite_empty_is_zero() -> None:
    assert weighted_composite({}, {"a": 1.0}) == 0.0
    assert weighted_composite({"x": 50.0}, {}) == 0.0


# ---------------------------------------------------------------- end-to-end


def seed_asset(session, symbol: str, closes: np.ndarray, volume: float = 1e6,
               start: datetime = T0):
    """Seed an asset. Default volume gives ample ADV for the capacity gate."""
    asset = upsert_asset(session, symbol=symbol, name=symbol,
                         market_cap_usd=1e10, market_cap_rank=1, daily_volume_usd=1e9)
    candles = [
        Candle(
            ts=start + timedelta(days=i),
            open=float(c), high=float(c) * 1.01, low=float(c) * 0.99,
            close=float(c), volume=volume,
        )
        for i, c in enumerate(closes)
    ]
    upsert_bars(session, asset.id, "1d", candles)
    return asset


def make_scan_params(params, n_bars_min: int = 60):
    """Shrink windows so tests need little synthetic history."""
    p = params.model_copy(deep=True)
    p.scoring.min_history_bars = n_bars_min
    p.peg_screen.lookback_bars = min(60, n_bars_min)
    p.factors.trend.sma_short = 5
    p.factors.trend.sma_mid = 10
    p.factors.trend.sma_long = 20
    p.factors.momentum.horizons = [5, 10]
    p.factors.momentum.vol_lookback = 10
    p.factors.volume.short_window = 5
    p.factors.volume.long_window = 15
    p.factors.volatility.lookback = 10
    p.factors.liquidity.window = 5
    p.regime.sma_fast = 10
    p.regime.sma_slow = 20
    return p


def test_scan_ranks_uptrend_above_downtrend(session, params) -> None:
    rng = np.random.default_rng(5)
    n = 80
    jitter = lambda: 1 + rng.normal(0, 0.003, n)  # noqa: E731
    seed_asset(session, "BTC", 100 * 1.01 ** np.arange(n) * jitter())
    seed_asset(session, "UPP", 50 * 1.015 ** np.arange(n) * jitter())
    seed_asset(session, "DWN", 500 * 0.985 ** np.arange(n) * jitter())
    session.commit()

    result = ScoringEngine(make_scan_params(params)).scan(session)

    symbols_ranked = [s.symbol for s in result.scores]
    assert symbols_ranked.index("UPP") < symbols_ranked.index("DWN")
    assert result.regime.regime is Regime.BULL  # BTC rising
    assert result.scores[0].rank == 1
    for score in result.scores:
        assert 0 <= score.composite <= 100
        assert set(score.factor_scores) <= {
            "trend", "momentum", "volume", "volatility", "liquidity"
        }


def test_scan_skips_young_listings(session, params) -> None:
    """min_listing_age_days must actually bite (it was dead config before)."""
    rng = np.random.default_rng(15)
    n = 80
    seed_asset(session, "BTC", 100 * 1.01 ** np.arange(n) * (1 + rng.normal(0, 0.003, n)))
    # NEW has enough bars, but they start only 80 days ago -> too young
    seed_asset(session, "NEW", 10 * 1.01 ** np.arange(n) * (1 + rng.normal(0, 0.02, n)),
               start=datetime.now(timezone.utc) - timedelta(days=n))
    session.commit()

    p = make_scan_params(params)
    p.universe.min_listing_age_days = 365
    result = ScoringEngine(p).scan(session, persist=False)

    assert "NEW" in result.skipped
    assert "listing age" in result.skipped["NEW"]
    assert all(s.symbol != "NEW" for s in result.scores)


def test_scan_keeps_old_enough_listings(session, params) -> None:
    rng = np.random.default_rng(16)
    n = 80
    seed_asset(session, "BTC", 100 * 1.01 ** np.arange(n) * (1 + rng.normal(0, 0.003, n)))
    session.commit()

    p = make_scan_params(params)
    p.universe.min_listing_age_days = 30  # T0-based history is far older
    result = ScoringEngine(p).scan(session, persist=False)
    assert any(s.symbol == "BTC" for s in result.scores)


def test_scan_skips_short_history(session, params) -> None:
    rng = np.random.default_rng(9)
    n = 80
    seed_asset(session, "BTC", 100 * 1.01 ** np.arange(n) * (1 + rng.normal(0, 0.003, n)))
    seed_asset(session, "NEW", 10 * np.ones(20))  # only 20 bars
    session.commit()

    result = ScoringEngine(make_scan_params(params)).scan(session)
    assert "NEW" in result.skipped
    assert all(s.symbol != "NEW" for s in result.scores)


def test_scan_persists_snapshots(session, params) -> None:
    rng = np.random.default_rng(3)
    n = 80
    seed_asset(session, "BTC", 100 * 1.01 ** np.arange(n) * (1 + rng.normal(0, 0.003, n)))
    session.commit()

    ScoringEngine(make_scan_params(params)).scan(session, persist=True)
    rows = session.query(ScoreSnapshot).all()
    assert len(rows) == 1
    assert rows[0].regime == "bull"
    assert 0 <= rows[0].composite <= 100


def test_scan_no_persist_writes_nothing(session, params) -> None:
    rng = np.random.default_rng(4)
    n = 80
    seed_asset(session, "BTC", 100 * 1.01 ** np.arange(n) * (1 + rng.normal(0, 0.003, n)))
    session.commit()

    ScoringEngine(make_scan_params(params)).scan(session, persist=False)
    assert session.query(ScoreSnapshot).count() == 0
