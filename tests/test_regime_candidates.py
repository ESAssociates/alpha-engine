"""Candidate regime definitions, scored on the only property that matters.

A regime gate earns its place if the periods it calls BULL actually
precede better returns than the ones it calls BEAR. That is measurable
without any trading assumptions, so these tests use constructed series
where the correct answer is known in advance.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from alpha_engine.research.regime_candidates import (
    RegimeCandidate,
    candidate_signals,
    evaluate_candidates,
)

DATES = pd.date_range("2024-01-01", periods=500, freq="D", tz="UTC")


# ---------------------------------------------------------------- signals


def test_every_candidate_is_point_in_time() -> None:
    """Truncating the series must not change earlier labels."""
    rng = np.random.default_rng(4)
    close = pd.Series(100 * np.exp(np.cumsum(rng.normal(0, 0.02, 500))), index=DATES)

    full = candidate_signals(close)
    partial = candidate_signals(close.iloc[:300])
    for name in full:
        pd.testing.assert_series_equal(
            full[name][1].iloc[:300], partial[name][1], check_names=False
        )


def test_control_never_gates() -> None:
    close = pd.Series(np.linspace(100, 50, 500), index=DATES)   # falling hard
    labels = candidate_signals(close)["always_bull"][1]
    assert (labels == "bull").all()


def test_uptrend_is_labelled_bull_by_every_trend_signal() -> None:
    close = pd.Series(100 * 1.003 ** np.arange(500), index=DATES)
    signals = candidate_signals(close)
    for name in ("sma_50_200", "sma_20_50", "price_vs_50", "momentum_20"):
        settled = signals[name][1].iloc[250:]
        assert (settled == "bull").mean() > 0.95, name


def test_downtrend_is_labelled_bear_by_every_trend_signal() -> None:
    close = pd.Series(100 * 0.997 ** np.arange(500), index=DATES)
    signals = candidate_signals(close)
    for name in ("sma_50_200", "sma_20_50", "price_vs_50", "momentum_20"):
        settled = signals[name][1].iloc[250:]
        assert (settled == "bear").mean() > 0.95, name


def test_warmup_is_marked_unknown_not_guessed() -> None:
    rng = np.random.default_rng(6)
    close = pd.Series(100 * np.exp(np.cumsum(rng.normal(0, 0.02, 500))), index=DATES)
    labels = candidate_signals(close)["sma_50_200"][1]
    assert (labels.iloc[:199] == "unknown").all()


def test_faster_signal_reacts_sooner_than_the_shipped_one() -> None:
    """The whole hypothesis: 50/200 is slow to turn."""
    close = pd.Series(
        np.concatenate([100 * 0.997 ** np.arange(250),
                        100 * 0.997 ** 249 * 1.01 ** np.arange(250)]),
        index=DATES,
    )
    signals = candidate_signals(close)
    fast = signals["sma_20_50"][1]
    slow = signals["sma_50_200"][1]

    def first_bull(labels: pd.Series) -> int:
        bulls = np.flatnonzero((labels == "bull").to_numpy())
        return int(bulls[bulls >= 250][0]) if (bulls >= 250).any() else 10**9

    assert first_bull(fast) < first_bull(slow)


# ---------------------------------------------------------------- verdicts


def _candidate(sep: float, n: int = 100) -> RegimeCandidate:
    return RegimeCandidate(
        name="x", description="", n_bull=n, n_bear=n,
        mean_fwd_bull=sep, mean_fwd_bear=0.0,
        median_fwd_bull=sep, median_fwd_bear=0.0,
    )


def test_separation_is_bull_minus_bear() -> None:
    assert _candidate(0.05).separation == pytest.approx(0.05)


def test_good_separation_is_credited() -> None:
    assert "separates well" in _candidate(0.05).verdict


def test_inverted_signal_is_named_as_such() -> None:
    assert "INVERTED" in _candidate(-0.05).verdict


def test_no_separation_is_stated_plainly() -> None:
    assert "no separation" in _candidate(0.0).verdict


def test_thin_regime_refuses_to_judge() -> None:
    assert "too few dates" in _candidate(0.05, n=10).verdict


# ---------------------------------------------------------------- end to end


def test_study_scores_every_candidate(session, params) -> None:
    from alpha_engine.research.panel import build_score_panel
    from tests.test_research import research_params, seed_panel_universe

    seed_panel_universe(session, n_assets=4, n_bars=260)
    panel = build_score_panel(session, research_params(params), min_universe=3)

    study = evaluate_candidates(panel, "BTC", horizon=20)
    assert {c.name for c in study.candidates} == {
        "sma_50_200", "sma_20_50", "price_vs_50", "momentum_20", "always_bull"
    }
    assert study.verdict


def test_study_requires_the_market_symbol(session, params) -> None:
    from alpha_engine.research.panel import build_score_panel
    from tests.test_research import research_params, seed_panel_universe

    seed_panel_universe(session, n_assets=4, n_bars=260)
    panel = build_score_panel(session, research_params(params), min_universe=3)
    with pytest.raises(ValueError, match="not in panel"):
        evaluate_candidates(panel, "NOPE", horizon=20)


def test_verdict_recommends_removal_when_nothing_separates() -> None:
    from alpha_engine.research.regime_candidates import RegimeStudy, _study_verdict

    study = RegimeStudy(horizon=20)
    study.candidates = [
        RegimeCandidate(
            name=name, description="", n_bull=100, n_bear=100,
            mean_fwd_bull=0.0, mean_fwd_bear=0.0,
            median_fwd_bull=0.0, median_fwd_bear=0.0,
        )
        for name in ("sma_50_200", "sma_20_50")
    ]
    verdict = _study_verdict(study)
    assert "removing the filter is better supported" in verdict


def test_verdict_calls_out_an_inverted_shipped_signal() -> None:
    from alpha_engine.research.regime_candidates import RegimeStudy, _study_verdict

    study = RegimeStudy(horizon=20)
    study.candidates = [
        RegimeCandidate(
            name="sma_50_200", description="", n_bull=100, n_bear=100,
            mean_fwd_bull=-0.02, mean_fwd_bear=0.01,
            median_fwd_bull=0.0, median_fwd_bear=0.0,
        ),
        RegimeCandidate(
            name="sma_20_50", description="", n_bull=100, n_bear=100,
            mean_fwd_bull=0.04, mean_fwd_bear=0.0,
            median_fwd_bull=0.0, median_fwd_bear=0.0,
        ),
    ]
    verdict = _study_verdict(study)
    assert "sma_20_50 separates best" in verdict
    assert "pointing the wrong way" in verdict
