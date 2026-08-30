"""Does the money come from picking assets, or from how trades are shaped?

The weighting study returned an uncomfortable pair of results. A factor
with an out-of-sample IC of 0.008 (momentum) earned +0.17R and was
positive in every fold, while the factor with 14x the IC (volatility)
earned less. Meanwhile every real arm beat a random one. Read together
those say: selection contributes *something*, but nothing like enough to
explain the whole +0.15R, and the remainder must come from the only other
thing the strategy does — the trade structure.

Structure here means three numbers that have never been tested:

    stop_atr_mult          how far the stop sits from entry, in ATR
    target_risk_reward     how far the target sits, in multiples of risk
    (implied) breakeven    1 / (1 + rr) — the win rate needed to break even

The shipped values (2.0 ATR, 2.0 R:R) were chosen as reasonable defaults.
They were never measured, which makes them exactly the kind of unexamined
prior this platform is supposed to refuse.

**Why this module is dangerous, and how it is built to be less so.**

Sweeping a parameter grid and shipping the best cell is textbook
overfitting. With roughly 200 out-of-sample trades, the standard error on
expectancy is near 0.09R, so a grid of a dozen cells will produce an
apparent winner by chance alone almost every time.

So this study does not ask "which cell wins?". It asks:

    1. How many cells are profitable? Robustness across the grid is
       evidence that structure genuinely helps. A single profitable cell
       in a sea of losses is evidence of noise, no matter how good it looks.
    2. How wide is the spread? A grid that is flat says structure barely
       matters. A grid with one spike says the spike is probably luck.
    3. Does the best cell win in most folds, or in one?

The verdict reports the grid's shape first and only then names a leader,
and it never recommends changing production values on one sample.
"""

from __future__ import annotations

import numpy as np
from pydantic import BaseModel, ConfigDict, Field

from alpha_engine.config import Parameters
from alpha_engine.core.logging import get_logger
from alpha_engine.research.panel import ScorePanel
from alpha_engine.research.portfolio_backtest import run_composite_backtest
from alpha_engine.research.weighting_study import adaptive_windows

log = get_logger(__name__)

#: Grid values. Fixed hypotheses chosen for coverage, not tuned. The
#: shipped configuration (2.0, 2.0) is included so it can be beaten or not.
DEFAULT_STOP_MULTS: tuple[float, ...] = (1.5, 2.0, 2.5, 3.0)
DEFAULT_RISK_REWARDS: tuple[float, ...] = (1.5, 2.0, 3.0)

#: Below this many out-of-sample trades a cell is not interpreted at all.
MIN_CELL_TRADES = 30

#: One standard error of expectancy at ~200 trades with R dispersion ~1.3.
#: Differences smaller than this are not distinguishable from noise.
NOISE_R = 0.09


class StructureCell(BaseModel):
    """One (stop, reward-to-risk) combination, out of sample."""

    stop_atr_mult: float
    target_risk_reward: float
    n_trades: int = 0
    win_rate: float = 0.0
    expectancy_r: float = 0.0
    total_r: float = 0.0
    avg_bars_held: float = 0.0
    folds_positive: int = 0
    n_folds: int = 0

    @property
    def breakeven_win_rate(self) -> float:
        """Win rate at which this geometry makes exactly nothing.

        A target at ``rr`` times risk pays ``rr`` on a win and costs 1 on a
        loss, so ``p * rr = (1 - p)`` gives ``p = 1 / (1 + rr)``. Every
        result below should be read against this line, not against zero.
        """
        return 1.0 / (1.0 + self.target_risk_reward)

    @property
    def edge_over_breakeven(self) -> float:
        """Percentage points of win rate above the arithmetic breakeven.

        This is the honest measure of whether a cell is doing anything.
        A 60% win rate at 1.5 R:R is worse than a 40% win rate at 3.0.
        """
        return self.win_rate - self.breakeven_win_rate

    @property
    def r_per_100_bars(self) -> float:
        """Expectancy per unit of exposure time.

        A wide stop earns the same R while holding the position far longer.
        Capital committed for twice as long at the same R is half the
        return on time, and comparing raw expectancy hides that entirely.
        """
        if self.avg_bars_held <= 0:
            return 0.0
        return self.expectancy_r / self.avg_bars_held * 100.0

    @property
    def meaningful(self) -> bool:
        return self.n_trades >= MIN_CELL_TRADES

    @property
    def consistent(self) -> bool:
        return self.n_folds >= 3 and self.folds_positive / self.n_folds >= 0.6


class StructureStudy(BaseModel):
    """The full out-of-sample sweep over trade geometry."""

    model_config = ConfigDict(arbitrary_types_allowed=True)

    n_folds: int
    train_bars: int
    test_bars: int
    shipped_stop: float
    shipped_rr: float
    cells: list[StructureCell] = Field(default_factory=list)
    verdict: str = ""

    @property
    def usable(self) -> list[StructureCell]:
        return [c for c in self.cells if c.meaningful]

    @property
    def shipped(self) -> StructureCell | None:
        """The cell the platform is actually running today."""
        return next(
            (
                c
                for c in self.cells
                if c.stop_atr_mult == self.shipped_stop
                and c.target_risk_reward == self.shipped_rr
            ),
            None,
        )

    @property
    def fraction_profitable(self) -> float:
        """Share of usable cells with positive expectancy.

        The headline robustness number. If most of the grid makes money,
        the structure is doing real work. If one cell does, it is noise.
        """
        cells = self.usable
        if not cells:
            return 0.0
        return sum(1 for c in cells if c.expectancy_r > 0) / len(cells)

    @property
    def spread_r(self) -> float:
        """Best minus worst expectancy across usable cells."""
        cells = self.usable
        if len(cells) < 2:
            return 0.0
        values = [c.expectancy_r for c in cells]
        return max(values) - min(values)


def _params_for_cell(
    params: Parameters, stop_mult: float, risk_reward: float, disable_gate: bool
) -> Parameters:
    """Clone the configuration with one geometry substituted in.

    Deep-copied every time: a sweep that mutated the shared parameters
    would silently contaminate every later study in the same process.
    """
    p = params.model_copy(deep=True)
    p.signals.stop_atr_mult = stop_mult
    p.signals.target_risk_reward = risk_reward
    if disable_gate:
        permissive = min(p.signals.min_composite.values())
        p.signals.min_composite = dict.fromkeys(p.signals.min_composite, permissive)
    return p


def run_structure_study(
    panel: ScorePanel,
    params: Parameters,
    stop_mults: tuple[float, ...] = DEFAULT_STOP_MULTS,
    risk_rewards: tuple[float, ...] = DEFAULT_RISK_REWARDS,
    min_folds: int = 4,
    disable_gate: bool = True,
) -> StructureStudy:
    """Sweep stop distance and reward-to-risk on out-of-sample folds.

    Entries are held constant across the grid — the same panel, the same
    scores, the same eligibility — so the only thing varying is the shape
    of the trade once it is opened.

    Args:
        panel: Point-in-time scores and prices.
        params: Full configuration; the shipped geometry is read from it.
        stop_mults / risk_rewards: Fixed grid values, not optimised.
        min_folds: Refuse to report on fewer folds than this.
        disable_gate: Match the weighting study, where the shipped bear
            gate absorbed every trade and left nothing to measure.
    """
    dates = panel.composite.index
    train, test, windows = adaptive_windows(len(dates), min_folds=min_folds)
    study = StructureStudy(
        n_folds=len(windows),
        train_bars=train,
        test_bars=test,
        shipped_stop=params.signals.stop_atr_mult,
        shipped_rr=params.signals.target_risk_reward,
    )
    if not windows:
        study.verdict = (
            f"insufficient history: {len(dates)} scored dates cannot support "
            f"{min_folds} out-of-sample folds"
        )
        return study

    for stop_mult in stop_mults:
        for risk_reward in risk_rewards:
            cell_params = _params_for_cell(params, stop_mult, risk_reward, disable_gate)
            cell = StructureCell(
                stop_atr_mult=stop_mult,
                target_risk_reward=risk_reward,
                n_folds=len(windows),
            )
            r_total = 0.0
            trades = 0
            wins = 0.0
            bar_total = 0.0

            for lo, hi in windows:
                pooled = run_composite_backtest(
                    panel, cell_params, dates[lo], dates[hi - 1]
                )
                if pooled.n_trades:
                    r_total += pooled.expectancy_r * pooled.n_trades
                    wins += pooled.win_rate * pooled.n_trades
                    bar_total += pooled.avg_bars_held * pooled.n_trades
                    trades += pooled.n_trades
                    if pooled.expectancy_r > 0:
                        cell.folds_positive += 1

            cell.n_trades = trades
            if trades:
                cell.expectancy_r = r_total / trades
                cell.win_rate = wins / trades
                cell.avg_bars_held = bar_total / trades
                cell.total_r = r_total
            study.cells.append(cell)
            log.info(
                "structure cell stop=%.1f rr=%.1f: %d trades, exp %+.3fR",
                stop_mult,
                risk_reward,
                cell.n_trades,
                cell.expectancy_r,
            )

    study.verdict = _verdict(study)
    return study


def _verdict(study: StructureStudy) -> str:
    """Describe the grid's shape before naming any winner.

    The order is deliberate. Naming a best cell first invites the reader
    to treat it as a setting; describing robustness first makes clear
    whether there is anything to name.
    """
    cells = study.usable
    if not cells:
        return (
            f"no cell reached {MIN_CELL_TRADES} out-of-sample trades — "
            f"the grid says nothing"
        )

    profitable = study.fraction_profitable
    spread = study.spread_r
    best = max(cells, key=lambda c: c.expectancy_r)
    shipped = study.shipped

    if profitable < 0.5:
        head = (
            f"STRUCTURE IS NOT CARRYING THE RESULT: only "
            f"{profitable:.0%} of {len(cells)} geometries are profitable, so the "
            f"positive expectancy reported elsewhere is specific to a few "
            f"settings rather than a property of the risk framework"
        )
    elif profitable >= 0.8 and spread < 2 * NOISE_R:
        head = (
            f"STRUCTURE IS ROBUST: {profitable:.0%} of {len(cells)} geometries "
            f"are profitable and the spread between best and worst is only "
            f"{spread:.2f}R — within noise. The expectancy is a property of "
            f"the stop-and-target framework, not of any particular setting"
        )
    else:
        head = (
            f"{profitable:.0%} of {len(cells)} geometries are profitable, "
            f"spread {spread:.2f}R"
        )

    detail = (
        f"best is stop {best.stop_atr_mult:.1f} ATR at {best.target_risk_reward:.1f} "
        f"R:R ({best.expectancy_r:+.2f}R, win {best.win_rate:.0%} against a "
        f"{best.breakeven_win_rate:.0%} breakeven, {best.folds_positive}/"
        f"{best.n_folds} folds)"
    )

    if shipped is not None and shipped.meaningful:
        margin = best.expectancy_r - shipped.expectancy_r
        if margin < NOISE_R:
            compare = (
                f"the shipped {shipped.stop_atr_mult:.1f}/{shipped.target_risk_reward:.1f} "
                f"geometry ({shipped.expectancy_r:+.2f}R) is within one standard "
                f"error of the best cell — there is no case for changing it"
            )
        else:
            compare = (
                f"the shipped {shipped.stop_atr_mult:.1f}/{shipped.target_risk_reward:.1f} "
                f"geometry earns {shipped.expectancy_r:+.2f}R, {margin:.2f}R behind. "
                f"That is a hypothesis to test on a later out-of-sample period, "
                f"NOT a value to change now — a grid this size produces a "
                f"{NOISE_R:.2f}R winner by chance alone"
            )
    else:
        compare = "the shipped geometry did not trade enough to compare"

    return f"{head}; {detail}; {compare}"


def format_structure_table(study: StructureStudy) -> list[str]:
    """Render the grid for the validation report."""
    lines = [
        f"{'stop':>5} {'R:R':>5} {'trades':>7} {'win':>6} {'b/e':>6} "
        f"{'edge':>7} {'exp R':>8} {'R/100bar':>9} {'+folds':>8}"
    ]
    for cell in sorted(
        study.cells, key=lambda c: (c.stop_atr_mult, c.target_risk_reward)
    ):
        flag = " <- shipped" if cell is study.shipped else ""
        if not cell.meaningful:
            lines.append(
                f"{cell.stop_atr_mult:>5.1f} {cell.target_risk_reward:>5.1f} "
                f"{cell.n_trades:>7}   — too few trades to interpret —{flag}"
            )
            continue
        lines.append(
            f"{cell.stop_atr_mult:>5.1f} {cell.target_risk_reward:>5.1f} "
            f"{cell.n_trades:>7} {cell.win_rate:>5.0%} "
            f"{cell.breakeven_win_rate:>5.0%} {cell.edge_over_breakeven:>+6.1%} "
            f"{cell.expectancy_r:>+8.2f} {cell.r_per_100_bars:>+9.2f} "
            f"{cell.folds_positive:>4}/{cell.n_folds:<3}{flag}"
        )
    return lines


def structure_summary(study: StructureStudy) -> dict[str, float]:
    """Machine-readable headline numbers, for tests and reports."""
    return {
        "n_cells": float(len(study.cells)),
        "n_usable": float(len(study.usable)),
        "fraction_profitable": study.fraction_profitable,
        "spread_r": study.spread_r,
        "best_expectancy_r": float(
            max((c.expectancy_r for c in study.usable), default=np.nan)
        ),
    }
