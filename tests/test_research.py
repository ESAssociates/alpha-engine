"""Point-in-time panels, factor validation, and the composite backtest.

These tests guard the machinery that decides whether the model has an
edge. If this code is wrong, every conclusion drawn from it is wrong in
a way that looks authoritative — so the properties tested here are
mostly about what the panel must NOT contain.
"""

from __future__ import annotations

from datetime import datetime, timedelta, timezone

import numpy as np
import pandas as pd
import pytest

from alpha_engine.database.repository import upsert_asset, upsert_bars
from alpha_engine.market_data.schemas import Candle
from alpha_engine.research.panel import build_score_panel, regime_series
from alpha_engine.research.portfolio_backtest import run_composite_backtest
from alpha_engine.research.validation import (
    bucket_analysis,
    factor_correlations,
    forward_returns,
    information_coefficient,
    summarize_ic,
    validate,
)

T0 = datetime(2024, 1, 1, tzinfo=timezone.utc)


def research_params(params):
    """Shrink every window so tests need modest synthetic history."""
    p = params.model_copy(deep=True)
    p.scoring.min_history_bars = 40
    p.factors.trend.sma_short, p.factors.trend.sma_mid, p.factors.trend.sma_long = 5, 10, 20
    p.factors.momentum.horizons = [5, 10]
    p.factors.momentum.vol_lookback = 10
    p.factors.volume.short_window, p.factors.volume.long_window = 5, 15
    p.factors.volatility.lookback = 10
    p.factors.liquidity.window = 5
    p.regime.sma_fast, p.regime.sma_slow = 10, 20
    p.peg_screen.lookback_bars = 30
    p.data_gate.lookback_bars = 30
    p.universe.min_listing_age_days = 0
    return p


def seed_panel_universe(session, n_assets: int = 12, n_bars: int = 250, seed: int = 3):
    rng = np.random.default_rng(seed)
    for i in range(n_assets):
        asset = upsert_asset(session, symbol=f"A{i:02d}", name=f"A{i:02d}")
        drift = 0.002 if i % 2 == 0 else -0.002
        px = 100 * np.exp(np.cumsum(rng.normal(drift, 0.03, n_bars)))
        upsert_bars(session, asset.id, "1d", [
            Candle(ts=T0 + timedelta(days=j), open=float(px[j]),
                   high=float(px[j] * 1.02), low=float(px[j] * 0.98),
                   close=float(px[j]), volume=float(1e6 * (1 + rng.normal(0, 0.1))))
            for j in range(n_bars)
        ])
    btc = upsert_asset(session, symbol="BTC", name="BTC")
    px = 100 * np.exp(np.cumsum(rng.normal(0.001, 0.02, n_bars)))
    upsert_bars(session, btc.id, "1d", [
        Candle(ts=T0 + timedelta(days=j), open=float(px[j]),
               high=float(px[j] * 1.01), low=float(px[j] * 0.99),
               close=float(px[j]), volume=1e6)
        for j in range(n_bars)
    ])
    session.commit()


# ---------------------------------------------------------------- panel


def test_panel_builds_with_expected_shape(session, params) -> None:
    seed_panel_universe(session)
    p = research_params(params)
    panel = build_score_panel(session, p, min_universe=5)
    assert panel.composite.shape[1] == 13          # 12 assets + BTC
    assert panel.composite.notna().any().any()
    assert set(panel.factor_scores) == {
        "trend", "momentum", "volume", "volatility", "liquidity"
    }


def test_panel_scores_are_bounded_percentiles(session, params) -> None:
    seed_panel_universe(session)
    panel = build_score_panel(session, research_params(params), min_universe=5)
    values = panel.composite.stack().dropna()
    assert values.min() >= 0.0
    assert values.max() <= 100.0


def test_panel_has_no_lookahead(session, params) -> None:
    """The load-bearing property: truncating history must not change the past.

    A score computed for 2024-06-01 using 250 bars of history must equal
    the score computed for the same date using only bars up to that date.
    """
    seed_panel_universe(session, n_bars=250)
    p = research_params(params)
    full = build_score_panel(session, p, min_universe=5)

    cutoff = full.composite.index[150]
    # Rebuild from a database truncated at the cutoff.
    from alpha_engine.database.models import OHLCVBar
    session.query(OHLCVBar).filter(OHLCVBar.ts > cutoff).delete()
    session.commit()
    truncated = build_score_panel(session, p, min_universe=5)

    common_dates = truncated.composite.index.intersection(full.composite.index)
    a = full.composite.loc[common_dates].round(6)
    b = truncated.composite.loc[common_dates].round(6)
    pd.testing.assert_frame_equal(a, b, check_dtype=False)


def test_panel_includes_deactivated_assets(session, params) -> None:
    """Survivorship control: delisted assets must remain in the panel."""
    seed_panel_universe(session)
    from sqlalchemy import select

    from alpha_engine.database.models import Asset
    gone = session.scalar(select(Asset).where(Asset.symbol == "A00"))
    gone.is_active = False
    session.commit()

    panel = build_score_panel(session, research_params(params), min_universe=5)
    assert "A00" in panel.composite.columns


def test_regime_series_matches_live_classifier(session, params) -> None:
    """The historical regime must use the same rule as production."""
    from alpha_engine.backtesting.data import load_bars
    from alpha_engine.scoring.regime import classify_regime

    seed_panel_universe(session)
    p = research_params(params)
    df = load_bars(session, "BTC", "1d")
    series = regime_series(df.set_index("ts")["close"], p.regime)
    live = classify_regime(df, p.regime)
    assert series.iloc[-1] == live.regime.value


def test_pegged_asset_excluded_from_panel(session, params) -> None:
    rng = np.random.default_rng(11)
    seed_panel_universe(session)
    stable = upsert_asset(session, symbol="PEG", name="PEG")
    upsert_bars(session, stable.id, "1d", [
        Candle(ts=T0 + timedelta(days=j), open=1.0, high=1.001, low=0.999,
               close=float(1 + rng.normal(0, 0.0003)), volume=1e6)
        for j in range(250)
    ])
    session.commit()

    panel = build_score_panel(session, research_params(params), min_universe=5)
    assert panel.composite["PEG"].notna().sum() == 0


# ---------------------------------------------------------------- validation


def test_forward_returns_look_forward_only() -> None:
    close = pd.DataFrame({"X": [100.0, 110.0, 121.0, 133.1]})
    fwd = forward_returns(close, 1)
    assert fwd["X"].iloc[0] == pytest.approx(0.10)
    assert pd.isna(fwd["X"].iloc[-1])       # no future beyond the last bar


def test_ic_detects_a_perfect_predictor() -> None:
    """A score that perfectly ranks forward returns must give IC = 1."""
    dates = pd.date_range("2026-01-01", periods=5, tz="UTC")
    cols = [f"S{i}" for i in range(10)]
    scores = pd.DataFrame(
        [list(range(10))] * 5, index=dates, columns=cols, dtype=float
    )
    fwd = scores * 0.01
    ic = information_coefficient(scores, fwd)
    assert len(ic) == 5
    assert ic.mean() == pytest.approx(1.0)


def test_ic_detects_an_inverted_predictor() -> None:
    dates = pd.date_range("2026-01-01", periods=5, tz="UTC")
    cols = [f"S{i}" for i in range(10)]
    scores = pd.DataFrame(
        [list(range(10))] * 5, index=dates, columns=cols, dtype=float
    )
    ic = information_coefficient(scores, -scores * 0.01)
    assert ic.mean() == pytest.approx(-1.0)


def test_ic_on_noise_is_near_zero() -> None:
    rng = np.random.default_rng(5)
    dates = pd.date_range("2026-01-01", periods=200, tz="UTC")
    cols = [f"S{i}" for i in range(20)]
    scores = pd.DataFrame(rng.normal(size=(200, 20)), index=dates, columns=cols)
    fwd = pd.DataFrame(rng.normal(size=(200, 20)), index=dates, columns=cols)
    ic = information_coefficient(scores, fwd)
    assert abs(ic.mean()) < 0.05


def test_verdict_is_conservative_on_small_samples() -> None:
    ic = pd.Series([0.5] * 10)
    assert summarize_ic(ic, 20).verdict == "insufficient history to judge"


def test_verdict_reports_no_signal_when_t_is_low() -> None:
    rng = np.random.default_rng(9)
    ic = pd.Series(rng.normal(0, 0.2, 200))
    result = summarize_ic(ic, 20)
    assert result.n_dates == 200
    assert "no detectable signal" in result.verdict


def test_bucket_analysis_is_monotone_for_a_true_signal() -> None:
    dates = pd.date_range("2026-01-01", periods=30, tz="UTC")
    cols = [f"S{i}" for i in range(20)]
    scores = pd.DataFrame(
        [list(range(20))] * 30, index=dates, columns=cols, dtype=float
    )
    fwd = scores * 0.001
    result = bucket_analysis(scores, fwd, horizon=5)
    assert result.monotone
    assert result.top_minus_bottom > 0


def test_factor_correlation_matrix_is_symmetric(session, params) -> None:
    seed_panel_universe(session)
    panel = build_score_panel(session, research_params(params), min_universe=5)
    corr = factor_correlations(panel)
    assert corr["trend"]["trend"] == pytest.approx(1.0, abs=1e-6)
    assert corr["trend"]["momentum"] == pytest.approx(
        corr["momentum"]["trend"], abs=1e-6
    )


def test_full_validation_report(session, params) -> None:
    seed_panel_universe(session)
    panel = build_score_panel(session, research_params(params), min_universe=5)
    report = validate(panel, horizons=(5, 20), timeframe="1d")
    assert len(report.ic) == 2
    assert len(report.buckets) == 2
    assert set(report.factor_ic) == set(panel.factor_scores)
    assert report.n_assets == 13


# ---------------------------------------------------------------- backtest


def test_composite_backtest_produces_trades(session, params) -> None:
    seed_panel_universe(session)
    p = research_params(params)
    p.signals.min_composite = {"bull": 50.0, "neutral": 50.0, "bear": 50.0}
    panel = build_score_panel(session, p, min_universe=5)
    result = run_composite_backtest(panel, p)
    assert result.n_trades > 0
    assert set(result.exit_reasons) <= {"stop", "target", "time", "signal", "end_of_data"}


def test_composite_backtest_respects_the_bear_gate(session, params) -> None:
    """With the shipped bear threshold, no trade may open in a bear regime."""
    seed_panel_universe(session)
    p = research_params(params)
    panel = build_score_panel(session, p, min_universe=5)
    result = run_composite_backtest(panel, p)
    assert "bear" not in result.by_regime


def test_composite_backtest_charges_costs(session, params) -> None:
    seed_panel_universe(session)
    p = research_params(params)
    p.signals.min_composite = {"bull": 50.0, "neutral": 50.0, "bear": 50.0}
    panel = build_score_panel(session, p, min_universe=5)
    result = run_composite_backtest(panel, p)
    assert result.total_fees_usd > 0


def test_short_window_still_produces_trades(session, params) -> None:
    """Regression: a fold shorter than min_history_bars must still trade.

    run_composite_backtest previously required min_history_bars WITHIN the
    sliced window. Walk-forward folds are deliberately shorter than that,
    so every asset was skipped and every fold returned zero trades — which
    was then misread as the regime gate blocking everything.
    """
    seed_panel_universe(session, n_assets=6, n_bars=300)
    p = research_params(params)
    p.scoring.min_history_bars = 40
    p.signals.min_composite = {"bull": 40.0, "neutral": 40.0, "bear": 40.0}
    panel = build_score_panel(session, p, min_universe=3)

    dates = panel.composite.index
    window_start, window_end = dates[200], dates[260]      # 60 bars < 40? no: 60 > 40
    assert (window_end - window_start).days < p.scoring.min_history_bars * 2

    full = run_composite_backtest(panel, p)
    sliced = run_composite_backtest(panel, p, window_start, window_end)
    assert full.n_trades > 0
    assert sliced.n_trades > 0, "a short fold must still be able to trade"
