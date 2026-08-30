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

    study = run_weighting_study(panel, p, horizon=20, min_folds=4, n_random_controls=0,
                               n_persistent_controls=0, stale_lag_bars=0)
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


# ---------------------------------------------------------------- random control


def test_random_panel_has_the_same_opportunity_set(session, params) -> None:
    """Random scores must compete on identical dates and assets."""
    from alpha_engine.research.weighting_study import random_score_panel

    seed_panel_universe(session, n_assets=5, n_bars=200)
    p = research_params(params)
    panel = build_score_panel(session, p, min_universe=3)

    rand = random_score_panel(panel, seed=1)
    assert rand.notna().equals(panel.composite.notna())
    values = rand.stack().dropna()
    assert values.min() >= 0.0
    assert values.max() <= 100.0


def test_random_panels_differ_by_seed(session, params) -> None:
    from alpha_engine.research.weighting_study import random_score_panel

    seed_panel_universe(session, n_assets=5, n_bars=200)
    p = research_params(params)
    panel = build_score_panel(session, p, min_universe=3)
    assert not random_score_panel(panel, 1).equals(random_score_panel(panel, 2))


def test_random_panel_is_reproducible(session, params) -> None:
    from alpha_engine.research.weighting_study import random_score_panel

    seed_panel_universe(session, n_assets=5, n_bars=200)
    p = research_params(params)
    panel = build_score_panel(session, p, min_universe=3)
    pd.testing.assert_frame_equal(
        random_score_panel(panel, 7), random_score_panel(panel, 7)
    )


def test_random_control_carries_no_information(session, params) -> None:
    """Sanity: random scores must have IC indistinguishable from zero."""
    from alpha_engine.research.validation import (
        forward_returns,
        information_coefficient,
    )
    from alpha_engine.research.weighting_study import random_score_panel

    seed_panel_universe(session, n_assets=12, n_bars=300)
    p = research_params(params)
    panel = build_score_panel(session, p, min_universe=5)

    rand = random_score_panel(panel, seed=99)
    ic = information_coefficient(rand, forward_returns(panel.close, 20))
    assert abs(ic.mean()) < 0.1


def test_random_arms_are_included_in_the_study(session, params) -> None:
    seed_panel_universe(session, n_assets=4, n_bars=260)
    p = research_params(params)
    p.signals.min_composite = {"bull": 40.0, "neutral": 40.0, "bear": 40.0}
    panel = build_score_panel(session, p, min_universe=3)

    study = run_weighting_study(panel, p, horizon=20, min_folds=4, n_random_controls=2)
    names = {r.name for r in study.results}
    assert {"random_1", "random_2"} <= names



# ------------------------------------------------- turnover-matched controls


def test_matched_control_has_comparable_persistence(session, params) -> None:
    """The whole point: the surrogate must churn like the real thing.

    The first random control opened ~5x the trades of the real arms
    because it re-drew every bar. Matching lag-1 autocorrelation is what
    makes the expectancy comparison legitimate.
    """
    from alpha_engine.research.weighting_study import (
        mean_autocorrelation,
        persistent_random_panel,
        random_score_panel,
    )

    seed_panel_universe(session, n_assets=8, n_bars=300)
    p = research_params(params)
    panel = build_score_panel(session, p, min_universe=4)

    real = mean_autocorrelation(panel.composite)
    matched = mean_autocorrelation(persistent_random_panel(panel, seed=1))
    churny = mean_autocorrelation(random_score_panel(panel, seed=1))

    assert abs(matched - real) < 0.20, (matched, real)
    assert churny < matched          # the unmatched control is far less sticky


def test_matched_control_carries_no_information(session, params) -> None:
    from alpha_engine.research.validation import (
        forward_returns,
        information_coefficient,
    )
    from alpha_engine.research.weighting_study import persistent_random_panel

    seed_panel_universe(session, n_assets=12, n_bars=300)
    p = research_params(params)
    panel = build_score_panel(session, p, min_universe=5)

    ic = information_coefficient(
        persistent_random_panel(panel, seed=7), forward_returns(panel.close, 20)
    )
    assert abs(ic.mean()) < 0.1


def test_matched_control_respects_the_opportunity_set(session, params) -> None:
    from alpha_engine.research.weighting_study import persistent_random_panel

    seed_panel_universe(session, n_assets=6, n_bars=250)
    p = research_params(params)
    panel = build_score_panel(session, p, min_universe=3)

    surrogate = persistent_random_panel(panel, seed=3)
    assert surrogate.notna().equals(panel.composite.notna())
    values = surrogate.stack().dropna()
    assert values.min() >= 0.0 and values.max() <= 100.0


def test_stale_control_uses_only_past_scores(session, params) -> None:
    """A forward shift would leak the future and flatter the control."""
    from alpha_engine.research.weighting_study import stale_score_panel

    seed_panel_universe(session, n_assets=5, n_bars=250)
    p = research_params(params)
    panel = build_score_panel(session, p, min_universe=3)

    stale = stale_score_panel(panel, lag_bars=10)
    col = panel.composite.columns[0]
    for t in range(50, 60):
        if pd.notna(stale[col].iloc[t]):
            assert stale[col].iloc[t] == panel.composite[col].iloc[t - 10]


def test_stale_control_rejects_a_zero_lag(session, params) -> None:
    from alpha_engine.research.weighting_study import stale_score_panel

    seed_panel_universe(session, n_assets=4, n_bars=200)
    p = research_params(params)
    panel = build_score_panel(session, p, min_universe=3)
    with pytest.raises(ValueError, match="zero shift is the live model"):
        stale_score_panel(panel, lag_bars=0)


def test_all_control_arms_appear_in_the_study(session, params) -> None:
    seed_panel_universe(session, n_assets=4, n_bars=260)
    p = research_params(params)
    p.signals.min_composite = {"bull": 40.0, "neutral": 40.0, "bear": 40.0}
    panel = build_score_panel(session, p, min_universe=3)

    study = run_weighting_study(
        panel, p, horizon=20, min_folds=4,
        n_random_controls=1, n_persistent_controls=1, stale_lag_bars=30,
    )
    names = {r.name for r in study.results}
    assert {"random_1", "persist_random_1", "stale_30"} <= names
    assert all(r.autocorrelation != 0.0 for r in study.results if r.n_trades)


def test_controls_are_never_treated_as_shippable() -> None:
    from alpha_engine.research.weighting_study import is_control

    assert is_control("random_1")
    assert is_control("persist_random_2")
    assert is_control("stale_60")
    assert not is_control("current")
    assert not is_control("momentum")


# ------------------------------------------------- the three verdict questions


def test_verdict_reports_when_selection_adds_nothing() -> None:
    """The result that would matter most, stated without hedging."""
    from alpha_engine.research.weighting_study import WeightingStudy, _verdict

    study = WeightingStudy(n_folds=4, train_bars=100, test_bars=40, horizon=20)
    study.results = [
        _result("current", 0.12, 200, 3, 4),
        _result("persist_random_1", 0.15, 210, 3, 4),
    ]
    verdict = _verdict(study)
    assert "SELECTION ADDS NOTHING" in verdict
    assert "trade structure" in verdict


def test_verdict_credits_selection_over_a_matched_control() -> None:
    from alpha_engine.research.weighting_study import WeightingStudy, _verdict

    study = WeightingStudy(n_folds=4, train_bars=100, test_bars=40, horizon=20)
    study.results = [
        _result("current", 0.18, 210, 3, 4),
        _result("momentum", 0.17, 238, 4, 4),
        _result("persist_random_1", 0.02, 220, 2, 4),
    ]
    verdict = _verdict(study)
    assert "beats a turnover-matched coin flip" in verdict
    assert "WEIGHTING does not matter" in verdict


def test_verdict_calls_a_narrow_win_over_the_matched_control_noise() -> None:
    from alpha_engine.research.weighting_study import WeightingStudy, _verdict

    study = WeightingStudy(n_folds=4, train_bars=100, test_bars=40, horizon=20)
    study.results = [
        _result("current", 0.18, 210, 3, 4),
        _result("persist_random_1", 0.16, 220, 3, 4),
    ]
    assert "inside the noise band" in _verdict(study)


def test_verdict_warns_when_a_stale_ranking_does_just_as_well() -> None:
    """If two-month-old scores work, the daily scan is theatre."""
    from alpha_engine.research.weighting_study import WeightingStudy, _verdict

    study = WeightingStudy(n_folds=4, train_bars=100, test_bars=40, horizon=20)
    study.results = [
        _result("current", 0.18, 210, 3, 4),
        _result("persist_random_1", 0.02, 220, 2, 4),
        _result("stale_60", 0.19, 205, 3, 4),
    ]
    verdict = _verdict(study)
    assert "STALE ranking" in verdict
    assert "scan cadence is doing no work" in verdict


def test_verdict_credits_timeliness_when_stale_scores_decay() -> None:
    from alpha_engine.research.weighting_study import WeightingStudy, _verdict

    study = WeightingStudy(n_folds=4, train_bars=100, test_bars=40, horizon=20)
    study.results = [
        _result("current", 0.18, 210, 3, 4),
        _result("persist_random_1", 0.02, 220, 2, 4),
        _result("stale_60", 0.04, 205, 2, 4),
    ]
    assert "timeliness contributes" in _verdict(study)


def test_a_leading_weighting_is_called_a_hypothesis_not_a_change() -> None:
    from alpha_engine.research.weighting_study import WeightingStudy, _verdict

    study = WeightingStudy(n_folds=5, train_bars=100, test_bars=40, horizon=20)
    study.results = [
        _result("volatility", 0.45, 200, 4, 5),
        _result("momentum", 0.05, 200, 2, 5),
        _result("persist_random_1", 0.03, 210, 2, 5),
    ]
    verdict = _verdict(study)
    assert "hypothesis" in verdict
    assert "not a change to make now" in verdict


def test_verdict_flags_inconsistency_even_when_leading() -> None:
    from alpha_engine.research.weighting_study import WeightingStudy, _verdict

    study = WeightingStudy(n_folds=5, train_bars=100, test_bars=40, horizon=20)
    study.results = [
        _result("volatility", 0.45, 200, 1, 5),
        _result("momentum", 0.05, 200, 1, 5),
        _result("persist_random_1", 0.03, 210, 2, 5),
    ]
    assert "positive in only 1/5 folds" in _verdict(study)


def test_thin_controls_cannot_decide_the_verdict() -> None:
    """A control that barely traded proves nothing either way."""
    from alpha_engine.research.weighting_study import WeightingStudy, _verdict

    study = WeightingStudy(n_folds=5, train_bars=100, test_bars=40, horizon=20)
    study.results = [
        _result("volatility", 0.40, 200, 4, 5),
        _result("momentum", 0.02, 200, 2, 5),
        _result("persist_random_1", 0.90, 3, 3, 5),     # 3 trades — meaningless
    ]
    verdict = _verdict(study)
    assert "SELECTION ADDS NOTHING" not in verdict
    assert "coin flip" not in verdict


def test_effective_phi_matches_persistence_at_the_longer_horizon(session, params) -> None:
    """Lag-1 calibration under-persists: rho(k) = phi**k decays too fast.

    A phi fitted to adjacent bars reproduced only 0.93**20 = 0.23 of the
    real 20-bar persistence, so the surrogate re-qualified assets about
    twice as often as the real scores and traded twice as much.
    """
    from alpha_engine.research.weighting_study import (
        effective_phi,
        mean_autocorrelation,
        persistent_random_panel,
    )

    seed_panel_universe(session, n_assets=8, n_bars=400)
    p = research_params(params)
    panel = build_score_panel(session, p, min_universe=4)

    phi_long = effective_phi(panel.composite, lag=20)
    phi_short = mean_autocorrelation(panel.composite, lag=1)
    assert phi_long >= phi_short - 0.02      # never LESS sticky

    real_20 = mean_autocorrelation(panel.composite, 20)
    surrogate_20 = mean_autocorrelation(persistent_random_panel(panel, seed=1), 20)
    naive_20 = phi_short**20
    assert abs(surrogate_20 - real_20) < abs(naive_20 - real_20) + 0.05


def test_effective_phi_recovers_a_known_ar1() -> None:
    """Constructed AR(1): the estimator must return the phi it was built with."""
    import numpy as np

    from alpha_engine.research.weighting_study import effective_phi

    rng = np.random.default_rng(0)
    phi = 0.9
    n = 4000
    x = np.empty(n)
    x[0] = rng.normal()
    for t in range(1, n):
        x[t] = phi * x[t - 1] + rng.normal() * np.sqrt(1 - phi**2)
    frame = pd.DataFrame({f"A{i}": x for i in range(3)})
    assert abs(effective_phi(frame, lag=20) - phi) < 0.05


def test_effective_phi_falls_back_when_memory_is_absent() -> None:
    """White noise has no 20-bar persistence; the estimator must not blow up."""
    import numpy as np

    from alpha_engine.research.weighting_study import effective_phi

    rng = np.random.default_rng(1)
    frame = pd.DataFrame(rng.normal(size=(500, 4)), columns=list("abcd"))
    phi = effective_phi(frame, lag=20)
    assert -0.99 <= phi <= 0.99
    assert phi < 0.5
