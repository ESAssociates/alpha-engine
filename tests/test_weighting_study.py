"""Out-of-sample weighting comparison.

The purpose of this study is to stop me from reweighting the model on
the strength of in-sample numbers. These tests therefore guard the
properties that make it honest: folds are strictly out of sample, every
weighting is compared on identical opportunities, a zero-signal control
is always present, and the verdict refuses to overclaim.
"""

from __future__ import annotations

from itertools import pairwise

import numpy as np
import pandas as pd
import pytest

from alpha_engine.research.panel import build_score_panel
from alpha_engine.research.weighting_study import (
    WeightingResult,
    adaptive_windows,
    candidate_weightings,
    reweight_panel,
    run_weighting_study,
)
from tests.test_research import research_params, seed_panel_universe

# ---------------------------------------------------------------- windows


def test_adaptive_windows_produce_the_requested_folds() -> None:
    train, test, windows = adaptive_windows(600, min_folds=4)
    assert len(windows) >= 4
    assert train > 0 and test >= 40


def test_windows_are_contiguous_and_ordered() -> None:
    _, test, windows = adaptive_windows(600, min_folds=4)
    for (a_lo, a_hi), (b_lo, _) in pairwise(windows):
        assert a_hi == b_lo            # no gaps, no overlap
        assert a_hi - a_lo == test


def test_first_test_window_starts_after_training() -> None:
    train, _, windows = adaptive_windows(600, min_folds=4)
    assert windows[0][0] >= train      # nothing tested on trained data


def test_windows_never_exceed_the_data() -> None:
    n = 537
    _, _, windows = adaptive_windows(n, min_folds=4)
    assert all(hi <= n for _, hi in windows)


def test_short_history_yields_no_folds_rather_than_one_bad_one() -> None:
    """The failure that motivated this module: a single useless fold."""
    train, test, windows = adaptive_windows(90, min_folds=4)
    assert windows == []
    assert train == 0 and test == 0


# ---------------------------------------------------------------- reweighting


def test_reweighting_changes_the_composite(session, params) -> None:
    seed_panel_universe(session, n_assets=5, n_bars=200)
    p = research_params(params)
    panel = build_score_panel(session, p, min_universe=3)

    vol_only = reweight_panel(panel, {"volatility": 1.0})
    assert not vol_only.equals(panel.composite)


def test_single_factor_weighting_reproduces_that_factor(session, params) -> None:
    """All weight on one factor must return that factor's own scores."""
    seed_panel_universe(session, n_assets=5, n_bars=200)
    p = research_params(params)
    panel = build_score_panel(session, p, min_universe=3)

    vol_only = reweight_panel(panel, {"volatility": 1.0})
    expected = panel.factor_scores["volatility"].where(panel.composite.notna())
    pd.testing.assert_frame_equal(
        vol_only.dropna(how="all"), expected.dropna(how="all"), check_dtype=False
    )


def test_every_weighting_scores_the_same_opportunities(session, params) -> None:
    """Comparisons are only fair on an identical opportunity set."""
    seed_panel_universe(session, n_assets=5, n_bars=200)
    p = research_params(params)
    panel = build_score_panel(session, p, min_universe=3)

    base = panel.composite.notna()
    for weights in ({"volatility": 1.0}, {"momentum": 1.0}, dict(p.scoring.weights)):
        assert reweight_panel(panel, weights).notna().equals(base)


def test_reweighted_scores_stay_in_range(session, params) -> None:
    seed_panel_universe(session, n_assets=5, n_bars=200)
    p = research_params(params)
    panel = build_score_panel(session, p, min_universe=3)
    values = reweight_panel(panel, {"volatility": 1.0}).stack().dropna()
    assert values.min() >= 0.0
    assert values.max() <= 100.0


# ---------------------------------------------------------------- candidates


def test_control_weighting_is_always_present(params) -> None:
    """A zero-signal control is what exposes noise; it must not be dropped."""
    candidates = candidate_weightings(params)
    assert "momentum" in candidates
    assert "control" in candidates["momentum"][0]


def test_equal_weighting_sums_to_one(params) -> None:
    _, weights = candidate_weightings(params)["equal"]
    assert sum(weights.values()) == pytest.approx(1.0)


def test_current_weighting_matches_configuration(params) -> None:
    _, weights = candidate_weightings(params)["current"]
    assert weights == dict(params.scoring.weights)


# ---------------------------------------------------------------- verdicts


def _result(name: str, exp: float, trades: int, pos: int, folds: int) -> WeightingResult:
    from alpha_engine.research.weighting_study import FoldResult

    return WeightingResult(
        name=name, description="", weights={}, n_trades=trades,
        expectancy_r=exp, folds_positive=pos,
        folds=[
            FoldResult(fold=i, start="a", end="b", n_trades=1,
                       win_rate=0.5, expectancy_r=exp, total_r=exp)
            for i in range(folds)
        ],
    )


def test_consistency_requires_most_folds_positive() -> None:
    assert _result("x", 0.3, 100, 4, 5).consistent
    assert not _result("x", 0.3, 100, 2, 5).consistent      # 40% is not enough
    assert not _result("x", 0.3, 100, 2, 2).consistent      # too few folds


def test_verdict_refuses_to_conclude_on_thin_samples(session, params) -> None:
    """Thin trade sample AND no ranking signal -> conclude nothing."""
    from alpha_engine.research.weighting_study import WeightingStudy, _verdict

    study = WeightingStudy(n_folds=4, train_bars=100, test_bars=40, horizon=20)
    study.results = [_result("current", 0.5, 10, 4, 4)]   # ic_out_of_sample = 0
    verdict = _verdict(study)
    assert "10 out-of-sample trades" in verdict
    assert "nothing can be concluded" in verdict


def test_verdict_calls_noise_when_the_control_keeps_up() -> None:
    from alpha_engine.research.weighting_study import WeightingStudy, _verdict

    study = WeightingStudy(n_folds=4, train_bars=100, test_bars=40, horizon=20)
    study.results = [
        _result("volatility", 0.20, 100, 4, 4),
        _result("momentum", 0.18, 100, 3, 4),     # control nearly matches
    ]
    verdict = _verdict(study)
    assert "noise" in verdict
    assert "no reweighting is justified" in verdict


def test_verdict_flags_inconsistency_even_when_leading() -> None:
    from alpha_engine.research.weighting_study import WeightingStudy, _verdict

    study = WeightingStudy(n_folds=5, train_bars=100, test_bars=40, horizon=20)
    study.results = [
        _result("volatility", 0.40, 100, 1, 5),   # one lucky fold
        _result("momentum", 0.05, 100, 2, 5),
    ]
    assert "not consistent enough to act on" in _verdict(study)


def test_verdict_still_demands_more_evidence_when_a_winner_emerges() -> None:
    from alpha_engine.research.weighting_study import WeightingStudy, _verdict

    study = WeightingStudy(n_folds=5, train_bars=100, test_bars=40, horizon=20)
    study.results = [
        _result("volatility", 0.40, 120, 4, 5),
        _result("momentum", 0.02, 120, 2, 5),
    ]
    verdict = _verdict(study)
    assert "leads out of sample" in verdict
    assert "before changing production weights" in verdict


# ---------------------------------------------------------------- end to end


def test_study_runs_and_reports_insufficient_history(session, params) -> None:
    seed_panel_universe(session, n_assets=6, n_bars=150)
    p = research_params(params)
    panel = build_score_panel(session, p, min_universe=3)

    study = run_weighting_study(panel, p, horizon=20, min_folds=4)
    if study.n_folds == 0:
        assert "insufficient history" in study.verdict
    else:
        assert len(study.results) == 4


def test_study_compares_all_candidates(session, params) -> None:
    seed_panel_universe(session, n_assets=4, n_bars=260)
    p = research_params(params)
    p.signals.min_composite = {"bull": 40.0, "neutral": 40.0, "bear": 40.0}
    panel = build_score_panel(session, p, min_universe=3)

    study = run_weighting_study(panel, p, horizon=20, min_folds=4)
    assert study.n_folds >= 4
    assert {r.name for r in study.results} == {
        "current", "volatility", "equal", "momentum"
    }
    for result in study.results:
        assert len(result.folds) == study.n_folds
        assert np.isfinite(result.expectancy_r)
    assert study.verdict


# ---------------------------------------------------------------- gate isolation


def test_gate_isolation_is_recorded_and_non_mutating(session, params) -> None:
    """The gate absorbed the entire experiment once; it must not again.

    One test covers both properties because run_weighting_study executes
    four weightings across four folds, and a slow suite stops being run.
    """
    seed_panel_universe(session, n_assets=4, n_bars=260)
    p = research_params(params)
    panel = build_score_panel(session, p, min_universe=3)
    before = dict(p.signals.min_composite)

    off = run_weighting_study(panel, p, horizon=20, min_folds=4, disable_gate=True)
    assert off.gate_disabled is True
    assert p.signals.min_composite == before        # caller config untouched

    on = run_weighting_study(panel, p, horizon=20, min_folds=4, disable_gate=False)
    assert on.gate_disabled is False


# ---------------------------------------------------------------- IC fallback


def test_verdict_uses_ic_when_no_trades_occurred() -> None:
    """The regression: a replicated OOS IC was hidden behind 'no trades'."""
    from alpha_engine.research.weighting_study import WeightingStudy, _verdict

    study = WeightingStudy(n_folds=4, train_bars=100, test_bars=40, horizon=20)
    vol = _result("volatility", 0.0, 0, 0, 4)
    vol.ic_out_of_sample = 0.115
    control = _result("momentum", 0.0, 0, 0, 4)
    control.ic_out_of_sample = 0.008
    study.results = [vol, control]

    verdict = _verdict(study)
    assert "RANKING evidence is clear" in verdict
    assert "volatility" in verdict
    assert "NOT the trading rules" in verdict


def test_ic_fallback_still_defers_to_the_control() -> None:
    from alpha_engine.research.weighting_study import WeightingStudy, _verdict

    study = WeightingStudy(n_folds=4, train_bars=100, test_bars=40, horizon=20)
    vol = _result("volatility", 0.0, 0, 0, 4)
    vol.ic_out_of_sample = 0.030
    control = _result("momentum", 0.0, 0, 0, 4)
    control.ic_out_of_sample = 0.025      # within 0.02 of the leader
    study.results = [vol, control]

    assert "noise" in _verdict(study)


def test_ic_fallback_reports_nothing_when_there_is_nothing() -> None:
    from alpha_engine.research.weighting_study import WeightingStudy, _verdict

    study = WeightingStudy(n_folds=4, train_bars=100, test_bars=40, horizon=20)
    study.results = [_result("current", 0.0, 0, 0, 4)]
    assert "nothing can be concluded" in _verdict(study)
