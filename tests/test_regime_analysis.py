"""Separating alpha from beta.

The question these tests guard: when a factor shows a positive
information coefficient, is it selecting better assets, or is it just
holding whatever falls least in a falling market? Getting this wrong
would lead to weighting up a short-beta bet and being surprised when
the market turns.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from alpha_engine.research.regime_analysis import (
    FactorVerdict,
    analyse,
    analyse_factor,
    beta_residual_returns,
    market_neutral_returns,
)

DATES = pd.date_range("2025-01-01", periods=200, freq="D", tz="UTC")
COLS = [f"S{i}" for i in range(20)]


def panel_frame(values: np.ndarray) -> pd.DataFrame:
    return pd.DataFrame(values, index=DATES, columns=COLS)


# ---------------------------------------------------------------- demeaning


def test_market_neutral_removes_the_common_move() -> None:
    fwd = panel_frame(np.tile(np.arange(20, dtype=float), (200, 1)))
    fwd = fwd.add(np.linspace(-0.5, 0.5, 200), axis=0)   # big market swings
    neutral = market_neutral_returns(fwd)
    assert neutral.mean(axis=1).abs().max() < 1e-12      # each date sums to zero


def test_demeaning_preserves_relative_ordering() -> None:
    fwd = panel_frame(np.tile(np.arange(20, dtype=float), (200, 1)))
    neutral = market_neutral_returns(fwd)
    row = neutral.iloc[0]
    assert row.idxmax() == "S19"
    assert row.idxmin() == "S0"


# ---------------------------------------------------------------- diagnosis


def test_multiplicative_beta_is_caught_by_the_regime_split() -> None:
    """Low-volatility scoring wins in bear, loses in bull — the sign flips.

    This is the real-world case: a volatility factor with a flattering
    headline IC that is only ever a short-beta bet.
    """
    rng = np.random.default_rng(3)
    betas = np.linspace(0.2, 2.0, 20)
    scores = panel_frame(np.tile(100 - betas * 40, (200, 1)))   # low beta scores high

    market = np.concatenate([
        rng.normal(-0.03, 0.01, 100),    # first half falls
        rng.normal(+0.03, 0.01, 100),    # second half rises
    ])
    fwd = panel_frame(np.outer(market, betas))
    regime = pd.Series(["bear"] * 100 + ["bull"] * 100, index=DATES)

    verdict = analyse_factor(
        "vol_like", scores, fwd, market_neutral_returns(fwd), regime
    )
    assert verdict.ic_by_regime["bear"] > 0.5     # wins while the market falls
    assert verdict.ic_by_regime["bull"] < -0.5    # loses while it rises
    assert verdict.sign_flips
    assert "short-beta" in verdict.diagnosis


def test_demeaning_cannot_change_a_rank_correlation() -> None:
    """The void diagnostic, pinned so it is never reintroduced.

    Spearman uses ranks only. Subtracting a per-date constant from every
    asset cannot reorder that date's cross-section, so the demeaned IC
    equals the raw IC EXACTLY — for any input. An earlier version of this
    module reported that number as a beta diagnostic; it carried no
    information whatsoever.
    """
    from alpha_engine.research.validation import information_coefficient

    rng = np.random.default_rng(17)
    scores = panel_frame(rng.normal(size=(200, 20)))
    fwd = panel_frame(rng.normal(size=(200, 20)))

    raw = information_coefficient(scores, fwd)
    demeaned = information_coefficient(scores, market_neutral_returns(fwd))
    pd.testing.assert_series_equal(raw, demeaned)


def test_beta_residuals_remove_multiplicative_exposure() -> None:
    """Residualising against the market must kill a pure-beta signal."""
    rng = np.random.default_rng(3)
    n = 400
    dates = pd.date_range("2025-01-01", periods=n, freq="D", tz="UTC")
    betas = np.linspace(0.3, 2.0, 10)
    market_daily = rng.normal(-0.001, 0.03, n)

    prices = {}
    for i, beta in enumerate(betas):
        prices[f"S{i}"] = 100 * np.exp(np.cumsum(beta * market_daily))
    prices["BTC"] = 100 * np.exp(np.cumsum(market_daily))
    close = pd.DataFrame(prices, index=dates)

    from alpha_engine.research.validation import forward_returns

    fwd = forward_returns(close, 20)
    residual = beta_residual_returns(close, fwd, "BTC", lookback=120)

    # Returns are pure beta, so residuals must be ~0 once betas are known.
    settled = residual.iloc[150:-25].abs().stack().dropna()
    assert settled.median() < 0.02


def test_beta_residual_requires_the_market_column() -> None:
    close = panel_frame(np.ones((200, 20)))
    with pytest.raises(ValueError, match="not in panel"):
        beta_residual_returns(close, close, "BTC")


def test_sign_flip_across_regimes_is_flagged() -> None:
    verdict = FactorVerdict(
        factor="v", ic_overall=0.11,
        ic_by_regime={"bull": -0.08, "bear": 0.20},
        ic_residual=0.08,       # retention 0.73, so not a beta artefact
        sign_flips=True,
    )
    assert "REGIME-DEPENDENT" in verdict.diagnosis
    assert "works only in bear" in verdict.diagnosis


def test_genuine_cross_sectional_factor_is_credited() -> None:
    verdict = FactorVerdict(
        factor="real", ic_overall=0.06,
        ic_by_regime={"bull": 0.05, "bear": 0.07},
        ic_residual=0.055,
    )
    assert "survives beta removal" in verdict.diagnosis


def test_no_signal_is_reported_plainly() -> None:
    verdict = FactorVerdict(factor="dead", ic_overall=0.001, ic_residual=0.0)
    assert verdict.diagnosis == "no signal"


def test_vanishing_after_demeaning_is_called_beta() -> None:
    verdict = FactorVerdict(
        factor="v", ic_overall=0.11,
        ic_by_regime={"bull": 0.10, "bear": 0.12},
        ic_residual=0.002,
    )
    assert "BETA ARTEFACT" in verdict.diagnosis
    assert verdict.retention < 0.05


# ---------------------------------------------------------------- end to end


def test_analyse_runs_over_a_panel(session, params) -> None:
    from alpha_engine.research.panel import build_score_panel
    from tests.test_research import research_params, seed_panel_universe

    seed_panel_universe(session)
    panel = build_score_panel(session, research_params(params), min_universe=5)
    result = analyse(panel, horizon=20)

    assert result.horizon == 20
    assert result.composite.factor == "composite"
    assert {v.factor for v in result.factors} == set(panel.factor_scores)
    for verdict in [result.composite, *result.factors]:
        assert isinstance(verdict.diagnosis, str) and verdict.diagnosis


def test_regime_counts_are_reported(session, params) -> None:
    from alpha_engine.research.panel import build_score_panel
    from tests.test_research import research_params, seed_panel_universe

    seed_panel_universe(session)
    panel = build_score_panel(session, research_params(params), min_universe=5)
    result = analyse(panel, horizon=20)
    total = sum(result.composite.n_by_regime.values())
    assert total > 0


def test_thin_regime_yields_no_ic_rather_than_a_wrong_one(session, params) -> None:
    """Fewer than 20 dates in a regime must produce no number at all."""
    from alpha_engine.research.panel import build_score_panel
    from tests.test_research import research_params, seed_panel_universe

    seed_panel_universe(session)
    panel = build_score_panel(session, research_params(params), min_universe=5)
    # Force a regime that appears on only a handful of dates.
    forced = panel.regime.copy()
    forced.iloc[:] = "bear"
    forced.iloc[:5] = "bull"
    panel.regime = forced

    result = analyse(panel, horizon=20)
    assert "bull" not in result.composite.ic_by_regime
    assert result.composite.n_by_regime["bull"] <= 5


def test_mean_forward_return_by_regime_is_computed(session, params) -> None:
    from alpha_engine.research.panel import build_score_panel
    from tests.test_research import research_params, seed_panel_universe

    seed_panel_universe(session)
    panel = build_score_panel(session, research_params(params), min_universe=5)
    result = analyse(panel, horizon=20)
    assert result.mean_forward_return_by_regime
    assert all(
        isinstance(v, float) for v in result.mean_forward_return_by_regime.values()
    )


def test_perfect_cross_sectional_signal_survives_demeaning() -> None:
    """A true stock-picking factor must keep its IC after demeaning."""
    scores = panel_frame(np.tile(np.arange(20, dtype=float), (200, 1)))
    rng = np.random.default_rng(9)
    market = rng.normal(0, 0.05, 200)
    # Returns = common market move PLUS a genuine per-asset tilt.
    fwd = panel_frame(np.outer(market, np.ones(20)) + np.tile(
        np.arange(20, dtype=float) * 0.001, (200, 1)
    ))
    verdict = analyse_factor(
        "real", scores, fwd, market_neutral_returns(fwd),
        pd.Series("bull", index=DATES),
    )
    assert verdict.ic_residual == pytest.approx(1.0, abs=0.01)
    assert "survives beta removal" in verdict.diagnosis
