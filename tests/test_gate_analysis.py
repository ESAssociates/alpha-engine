"""Testing the regime gate itself.

The gate blocks 100% of signals in a bear regime and has never been
measured. These tests guard the machinery that measures it — because a
faulty gate study could argue for removing a risk control that is
actually working, which is a far more expensive mistake than leaving a
mediocre control in place.

Note on speed: ``analyse_gate`` runs three full backtests per call, so
these tests share one small panel. A slow suite stops being run, and a
suite that is not run protects nothing.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from alpha_engine.research.gate_analysis import (
    _variant_params,
    analyse_gate,
    regime_return_stats,
)
from alpha_engine.research.panel import build_score_panel
from tests.test_research import research_params, seed_panel_universe


@pytest.fixture()
def gate_panel(session, params):
    """One small panel, shared across the expensive tests."""
    seed_panel_universe(session, n_assets=6, n_bars=160)
    p = research_params(params)
    p.signals.min_composite = {"bull": 50.0, "neutral": 50.0, "bear": 101.0}
    return build_score_panel(session, p, min_universe=3), p


# ---------------------------------------------------------------- variants


def test_off_variant_permits_every_regime(params) -> None:
    p = _variant_params(params, "off")
    thresholds = set(p.signals.min_composite.values())
    assert len(thresholds) == 1
    assert thresholds.pop() == params.signals.min_composite["bull"]


def test_inverted_variant_swaps_bull_and_bear(params) -> None:
    base = params.signals.min_composite
    p = _variant_params(params, "inverted")
    assert p.signals.min_composite["bull"] == base["bear"]
    assert p.signals.min_composite["bear"] == base["bull"]
    assert p.signals.min_composite["neutral"] == base["neutral"]


def test_on_variant_is_unchanged(params) -> None:
    p = _variant_params(params, "on")
    assert p.signals.min_composite == params.signals.min_composite


def test_variants_do_not_mutate_the_original(params) -> None:
    """A study must never alter the configuration it is studying."""
    before = dict(params.signals.min_composite)
    _variant_params(params, "off")
    _variant_params(params, "inverted")
    assert params.signals.min_composite == before


@pytest.mark.parametrize("mode", ["on", "off", "inverted"])
def test_every_variant_keeps_thresholds_valid(params, mode) -> None:
    p = _variant_params(params, mode)
    assert set(p.signals.min_composite) == {"bull", "neutral", "bear"}
    assert all(v >= 0 for v in p.signals.min_composite.values())


# ---------------------------------------------------------------- stats


def test_regime_return_stats_are_computed(gate_panel) -> None:
    panel, _ = gate_panel
    stats = regime_return_stats(panel, horizon=20)

    assert stats, "expected at least one regime with enough dates"
    for stat in stats:
        assert stat.regime in {"bull", "neutral", "bear"}
        assert stat.n_dates >= 20
        assert 0.0 <= stat.share_positive <= 1.0


def test_thin_regimes_are_omitted_not_guessed(gate_panel) -> None:
    panel, _ = gate_panel
    forced = panel.regime.copy()
    forced.iloc[:] = "bear"
    forced.iloc[:3] = "bull"          # far too few to measure
    panel.regime = forced

    stats = regime_return_stats(panel, horizon=20)
    assert all(s.regime != "bull" for s in stats)


# ---------------------------------------------------------------- analysis


def test_gate_analysis_runs_all_three_variants(gate_panel) -> None:
    panel, p = gate_panel
    result = analyse_gate(panel, p, horizon=20)

    assert {v.name for v in result.variants} == {"on", "off", "inverted"}
    for variant in result.variants:
        assert variant.n_trades >= 0
        assert variant.description


def test_off_variant_trades_at_least_as_often_as_on(gate_panel) -> None:
    """Removing a filter cannot reduce the number of opportunities."""
    panel, p = gate_panel
    by_name = {v.name: v for v in analyse_gate(panel, p, horizon=20).variants}
    assert by_name["off"].n_trades >= by_name["on"].n_trades


def test_inversion_flag_matches_the_underlying_returns(gate_panel) -> None:
    panel, p = gate_panel
    result = analyse_gate(panel, p, horizon=20)
    stats = {s.regime: s.mean_forward_return for s in result.by_regime}

    if "bull" in stats and "bear" in stats:
        assert result.gate_appears_inverted is (stats["bear"] > stats["bull"])
        if result.gate_appears_inverted:
            assert "lagging trend filter" in result.note
        else:
            assert result.note == ""
    else:
        assert result.gate_appears_inverted is False


def test_results_serialize_without_infinities(gate_panel) -> None:
    """Infinite profit factor must not leak into a serializable model."""
    panel, p = gate_panel
    result = analyse_gate(panel, p, horizon=20)
    for variant in result.variants:
        assert not np.isinf(variant.profit_factor)
    assert result.model_dump_json()


def test_horizon_is_recorded_and_panel_untouched(gate_panel) -> None:
    panel, p = gate_panel
    before = panel.composite.copy()
    result = analyse_gate(panel, p, horizon=15)

    assert result.horizon == 15
    pd.testing.assert_frame_equal(before, panel.composite)
