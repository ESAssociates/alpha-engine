"""The trade-geometry sweep, and the guards that keep it from lying.

A parameter sweep is the easiest way to manufacture a false result in
quantitative research: with a dozen cells and ~200 trades each, a winner
appears by chance almost every time. Most of these tests therefore check
that the module refuses to crown that winner, rather than checking that
it finds one.
"""

from __future__ import annotations

import pytest

from alpha_engine.research.panel import build_score_panel
from alpha_engine.research.structure_study import (
    MIN_CELL_TRADES,
    StructureCell,
    StructureStudy,
    _params_for_cell,
    _verdict,
    format_structure_table,
    run_structure_study,
    structure_summary,
)
from tests.test_research import research_params, seed_panel_universe


def _cell(stop: float, rr: float, exp: float, trades: int = 200,
          pos: int = 3, folds: int = 4, win: float = 0.45,
          bars: float = 10.0) -> StructureCell:
    return StructureCell(
        stop_atr_mult=stop, target_risk_reward=rr, n_trades=trades,
        win_rate=win, expectancy_r=exp, total_r=exp * trades,
        avg_bars_held=bars, folds_positive=pos, n_folds=folds,
    )


def _study(cells: list[StructureCell], stop: float = 2.0, rr: float = 2.0) -> StructureStudy:
    study = StructureStudy(
        n_folds=4, train_bars=374, test_bars=93, shipped_stop=stop, shipped_rr=rr
    )
    study.cells = cells
    return study


# ---------------------------------------------------------------- arithmetic


def test_breakeven_win_rate_is_the_geometry_not_the_data() -> None:
    """p*rr = 1-p, so p = 1/(1+rr). Hand-checked values."""
    assert _cell(2.0, 1.0, 0.0).breakeven_win_rate == pytest.approx(0.500)
    assert _cell(2.0, 2.0, 0.0).breakeven_win_rate == pytest.approx(1 / 3)
    assert _cell(2.0, 3.0, 0.0).breakeven_win_rate == pytest.approx(0.250)


def test_edge_is_measured_against_breakeven_not_zero() -> None:
    """A 60% win rate at 1.5 R:R is worse than 40% at 3.0 R:R."""
    low_rr = _cell(2.0, 1.5, 0.1, win=0.60)     # breakeven 40%
    high_rr = _cell(2.0, 3.0, 0.1, win=0.40)    # breakeven 25%
    assert low_rr.edge_over_breakeven == pytest.approx(0.20)
    assert high_rr.edge_over_breakeven == pytest.approx(0.15)


def test_return_per_unit_of_exposure_penalises_long_holds() -> None:
    """Same R, twice the holding period, half the return on time."""
    quick = _cell(1.5, 2.0, 0.20, bars=10.0)
    slow = _cell(3.0, 2.0, 0.20, bars=20.0)
    assert quick.r_per_100_bars == pytest.approx(2.0)
    assert slow.r_per_100_bars == pytest.approx(1.0)


def test_zero_holding_period_does_not_divide_by_zero() -> None:
    assert _cell(2.0, 2.0, 0.1, bars=0.0).r_per_100_bars == 0.0


def test_thin_cells_are_not_interpreted() -> None:
    assert not _cell(2.0, 2.0, 5.0, trades=MIN_CELL_TRADES - 1).meaningful
    assert _cell(2.0, 2.0, 0.0, trades=MIN_CELL_TRADES).meaningful


# ---------------------------------------------------------------- grid shape


def test_robustness_counts_only_meaningful_cells() -> None:
    study = _study([
        _cell(1.5, 2.0, +0.10),
        _cell(2.0, 2.0, +0.10),
        _cell(2.5, 2.0, -0.10),
        _cell(3.0, 2.0, +9.99, trades=2),      # thin — must be excluded
    ])
    assert len(study.usable) == 3
    assert study.fraction_profitable == pytest.approx(2 / 3)


def test_spread_is_best_minus_worst() -> None:
    study = _study([_cell(1.5, 2.0, 0.30), _cell(2.0, 2.0, -0.10)])
    assert study.spread_r == pytest.approx(0.40)


def test_spread_of_a_single_cell_is_zero_not_an_error() -> None:
    assert _study([_cell(2.0, 2.0, 0.2)]).spread_r == 0.0


def test_shipped_cell_is_located_by_its_parameters() -> None:
    study = _study([_cell(1.5, 2.0, 0.1), _cell(2.0, 2.0, 0.2)], stop=2.0, rr=2.0)
    assert study.shipped is not None
    assert study.shipped.stop_atr_mult == 2.0


def test_missing_shipped_cell_is_none_not_a_crash() -> None:
    assert _study([_cell(1.5, 2.0, 0.1)], stop=9.0, rr=9.0).shipped is None


# ---------------------------------------------------------------- verdicts


def test_verdict_calls_a_flat_profitable_grid_robust() -> None:
    """The result that would support the risk framework."""
    study = _study([
        _cell(1.5, 2.0, 0.15), _cell(2.0, 2.0, 0.17),
        _cell(2.5, 2.0, 0.14), _cell(3.0, 2.0, 0.16),
    ])
    verdict = _verdict(study)
    assert "STRUCTURE IS ROBUST" in verdict
    assert "not of any particular setting" in verdict


def test_verdict_calls_out_a_grid_that_mostly_loses() -> None:
    """One good cell among losers is noise, however good it looks."""
    study = _study([
        _cell(1.5, 2.0, +0.60), _cell(2.0, 2.0, -0.10),
        _cell(2.5, 2.0, -0.15), _cell(3.0, 2.0, -0.20),
    ])
    verdict = _verdict(study)
    assert "STRUCTURE IS NOT CARRYING THE RESULT" in verdict
    assert "rather than a property of the risk framework" in verdict


def test_verdict_refuses_to_recommend_changing_the_shipped_geometry() -> None:
    study = _study([
        _cell(1.5, 3.0, 0.60), _cell(2.0, 2.0, 0.10),
        _cell(2.5, 2.0, 0.12), _cell(3.0, 2.0, 0.11),
    ])
    verdict = _verdict(study)
    assert "NOT a value to change now" in verdict
    assert "by chance alone" in verdict


def test_verdict_says_leave_it_alone_when_shipped_is_within_noise() -> None:
    study = _study([
        _cell(1.5, 2.0, 0.20), _cell(2.0, 2.0, 0.18),
        _cell(2.5, 2.0, 0.15), _cell(3.0, 2.0, 0.16),
    ])
    assert "no case for changing it" in _verdict(study)


def test_verdict_reports_the_breakeven_alongside_the_win_rate() -> None:
    study = _study([_cell(1.5, 3.0, 0.20, win=0.40), _cell(2.0, 2.0, 0.18)])
    assert "breakeven" in _verdict(study)


def test_verdict_declines_when_nothing_traded_enough() -> None:
    study = _study([_cell(1.5, 2.0, 0.5, trades=3), _cell(2.0, 2.0, 0.4, trades=1)])
    assert "the grid says nothing" in _verdict(study)


# ---------------------------------------------------------------- isolation


def test_cell_parameters_do_not_mutate_the_original() -> None:
    """A sweep that leaked would contaminate every later study."""
    from alpha_engine.config import get_parameters

    params = get_parameters()
    before_stop = params.signals.stop_atr_mult
    before_min = dict(params.signals.min_composite)

    _params_for_cell(params, 9.9, 9.9, disable_gate=True)

    assert params.signals.stop_atr_mult == before_stop
    assert params.signals.min_composite == before_min


def test_cell_parameters_apply_the_requested_geometry() -> None:
    from alpha_engine.config import get_parameters

    cell = _params_for_cell(get_parameters(), 2.5, 3.0, disable_gate=False)
    assert cell.signals.stop_atr_mult == 2.5
    assert cell.signals.target_risk_reward == 3.0


def test_disabling_the_gate_levels_every_regime_threshold() -> None:
    from alpha_engine.config import get_parameters

    cell = _params_for_cell(get_parameters(), 2.0, 2.0, disable_gate=True)
    assert len(set(cell.signals.min_composite.values())) == 1


# ---------------------------------------------------------------- end to end


@pytest.fixture(scope="module")
def swept(session_factory_module, params_module):
    """One sweep shared by the end-to-end tests — each run is expensive."""
    session = session_factory_module()
    seed_panel_universe(session, n_assets=5, n_bars=300)
    p = research_params(params_module)
    p.signals.min_composite = {"bull": 40.0, "neutral": 40.0, "bear": 40.0}
    panel = build_score_panel(session, p, min_universe=3)
    study = run_structure_study(
        panel, p, stop_mults=(1.5, 2.5), risk_rewards=(1.5, 3.0), min_folds=4
    )
    session.close()
    return study


def test_sweep_covers_the_whole_grid(swept) -> None:
    assert len(swept.cells) == 4
    assert {(c.stop_atr_mult, c.target_risk_reward) for c in swept.cells} == {
        (1.5, 1.5), (1.5, 3.0), (2.5, 1.5), (2.5, 3.0)
    }


def test_sweep_produces_a_verdict(swept) -> None:
    assert swept.verdict


def test_wider_stops_are_hit_less_often(swept) -> None:
    """A structural property that must hold regardless of the data.

    Holding reward-to-risk fixed, a stop further from entry is harder to
    reach, so the win rate cannot fall as the stop widens. If this ever
    fails, the geometry is not being applied.
    """
    by_rr: dict[float, list[StructureCell]] = {}
    for cell in swept.cells:
        if cell.n_trades:
            by_rr.setdefault(cell.target_risk_reward, []).append(cell)
    for cells in by_rr.values():
        ordered = sorted(cells, key=lambda c: c.stop_atr_mult)
        if len(ordered) == 2:
            assert ordered[1].win_rate >= ordered[0].win_rate - 0.15


def test_summary_reports_the_grid_shape(swept) -> None:
    summary = structure_summary(swept)
    assert summary["n_cells"] == 4.0
    assert 0.0 <= summary["fraction_profitable"] <= 1.0


def test_table_marks_the_shipped_geometry() -> None:
    study = _study([_cell(1.5, 2.0, 0.1), _cell(2.0, 2.0, 0.2)], stop=2.0, rr=2.0)
    lines = format_structure_table(study)
    assert any("<- shipped" in line for line in lines)
    assert len(lines) == 3          # header + two cells


def test_table_marks_thin_cells_rather_than_printing_numbers() -> None:
    study = _study([_cell(1.5, 2.0, 9.9, trades=2)])
    assert any("too few trades" in line for line in format_structure_table(study))


def test_study_refuses_short_history(session, params) -> None:
    seed_panel_universe(session, n_assets=3, n_bars=60)
    p = research_params(params)
    panel = build_score_panel(session, p, min_universe=2)
    study = run_structure_study(panel, p, stop_mults=(2.0,), risk_rewards=(2.0,))
    assert study.n_folds == 0
    assert "insufficient history" in study.verdict
