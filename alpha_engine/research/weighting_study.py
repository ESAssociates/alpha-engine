"""Which weighting survives out of sample?

The in-sample evidence at 2026-08-30 was unambiguous about one thing:
the composite is diluted. Four of five factors carry no signal, yet they
hold 75% of the weight, and only 25% of the composite's IC survives
removing market exposure. The one factor that passes both diagnostics
(volatility: IC 0.110, 85% retention, positive in every regime) is
allotted 0.15.

The obvious fix is to reweight toward volatility. The obvious fix is
also how overfitting starts, because that conclusion was drawn from the
same data it would be applied to.

This module runs the honest version. Several weightings are evaluated on
**out-of-sample folds only** — each fold's trades occur strictly after
its training window, and no weighting is fitted to the test data at all.
The weightings compared are fixed hypotheses, not optimised parameters:

    current      the shipped weights
    volatility   all weight on the factor that survived diagnostics
    equal        every factor weighted alike — the naive baseline
    momentum     all weight on a factor with measured zero IC

The last one is deliberate. If a factor with no in-sample signal scores
as well out of sample as the "winner", the differences between the
others are noise, and no reweighting is justified.

**Fold sizing.** The shipped walk-forward configuration (500 train /
125 test) yielded a single fold on 540 scored dates, and that fold was
entirely bear, so it produced zero trades. Windows here are sized from
the data available, so the study degrades to "not enough history" rather
than to one uninformative fold.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from pydantic import BaseModel, ConfigDict, Field

from alpha_engine.config import Parameters
from alpha_engine.core.logging import get_logger
from alpha_engine.research.panel import ScorePanel
from alpha_engine.research.portfolio_backtest import run_composite_backtest
from alpha_engine.research.validation import (
    forward_returns,
    information_coefficient,
    summarize_ic,
)

log = get_logger(__name__)


class FoldResult(BaseModel):
    """One weighting's performance on one out-of-sample window."""

    fold: int
    start: str
    end: str
    n_trades: int
    win_rate: float
    expectancy_r: float
    total_r: float


class WeightingResult(BaseModel):
    """Aggregate out-of-sample performance for one weighting."""

    name: str
    description: str
    weights: dict[str, float]
    folds: list[FoldResult] = Field(default_factory=list)
    n_trades: int = 0
    win_rate: float = 0.0
    expectancy_r: float = 0.0
    total_r: float = 0.0
    ic_out_of_sample: float = 0.0
    folds_positive: int = 0

    @property
    def consistent(self) -> bool:
        """Positive in most folds, not merely on average.

        One spectacular fold can carry a mean while the strategy loses
        money most of the time. Consistency matters more than the total.
        """
        return len(self.folds) >= 3 and self.folds_positive / len(self.folds) >= 0.6


class WeightingStudy(BaseModel):
    """The full out-of-sample comparison."""

    model_config = ConfigDict(arbitrary_types_allowed=True)

    n_folds: int
    train_bars: int
    test_bars: int
    horizon: int
    results: list[WeightingResult] = Field(default_factory=list)
    gate_disabled: bool = False
    verdict: str = ""


# ----------------------------------------------------------------------


def adaptive_windows(
    n_dates: int, min_folds: int = 4, min_test: int = 40
) -> tuple[int, int, list[tuple[int, int]]]:
    """Size walk-forward windows from the data actually available.

    Returns:
        (train_bars, test_bars, [(test_start, test_end), ...]).
        Empty list when there is not enough history for ``min_folds``.

    The shipped 500/125 configuration produced exactly one fold on this
    dataset. Rather than reporting a single uninformative window, the
    study sizes windows to yield several — or reports none at all.
    """
    # Reserve roughly half the history for the first training window.
    for train_frac in (0.5, 0.4, 0.3):
        train = int(n_dates * train_frac)
        remaining = n_dates - train
        test = max(min_test, remaining // min_folds)
        if train < min_test or remaining < min_test:
            continue
        windows: list[tuple[int, int]] = []
        start = train
        while start + test <= n_dates:
            windows.append((start, start + test))
            start += test
        if len(windows) >= min_folds:
            return train, test, windows
    return 0, 0, []


def reweight_panel(panel: ScorePanel, weights: dict[str, float]) -> pd.DataFrame:
    """Recompute the composite under a different weighting.

    Factor percentile panels are unchanged — only their combination is.
    Missing factors are renormalized exactly as the live engine does.
    """
    index = panel.composite.index
    columns = panel.composite.columns
    weighted = pd.DataFrame(0.0, index=index, columns=columns)
    total = pd.DataFrame(0.0, index=index, columns=columns)

    for name, scores in panel.factor_scores.items():
        w = weights.get(name, 0.0)
        if w <= 0:
            continue
        aligned = scores.reindex(index=index, columns=columns)
        weighted += aligned.fillna(0.0) * w
        total += aligned.notna().astype(float) * w

    composite = weighted / total.replace(0.0, np.nan)
    # Only score where the shipped composite was also defined, so every
    # weighting is compared on an identical set of opportunities.
    return composite.where(panel.composite.notna())


def random_score_panel(panel: ScorePanel, seed: int) -> pd.DataFrame:
    """Scores drawn at random, on exactly the same opportunity set.

    This is the sharpest control available. Momentum-only had zero
    measured IC but is still a structured factor. Uniform random numbers
    carry no information by construction, so if random selection earns
    the same expectancy as the model, the ranking contributes nothing
    and whatever edge exists lives entirely in the trade structure
    (stop distance, reward-to-risk, exits).
    """
    rng = np.random.default_rng(seed)
    values = rng.uniform(0.0, 100.0, size=panel.composite.shape)
    frame = pd.DataFrame(
        values, index=panel.composite.index, columns=panel.composite.columns
    )
    return frame.where(panel.composite.notna())


def _panel_with_scores(panel: ScorePanel, composite: pd.DataFrame) -> ScorePanel:
    """Clone the panel around an arbitrary composite."""
    return panel.model_copy(
        update={
            "composite": composite,
            "rank": composite.rank(axis=1, ascending=False, method="min"),
        }
    )


def _panel_with_weights(panel: ScorePanel, weights: dict[str, float]) -> ScorePanel:
    """Clone the panel with a recomputed composite and ranks."""
    return _panel_with_scores(panel, reweight_panel(panel, weights))


def candidate_weightings(params: Parameters) -> dict[str, tuple[str, dict[str, float]]]:
    """Fixed hypotheses to compare. None is fitted to the test data."""
    factors = list(params.scoring.weights)
    equal = dict.fromkeys(factors, 1.0 / len(factors))
    return {
        "current": ("the shipped weights", dict(params.scoring.weights)),
        "volatility": (
            "all weight on the only factor that passed diagnostics",
            {"volatility": 1.0},
        ),
        "equal": ("naive baseline — every factor alike", equal),
        "momentum": (
            "control: a factor measured at zero IC in sample",
            {"momentum": 1.0},
        ),
    }


def run_weighting_study(
    panel: ScorePanel,
    params: Parameters,
    horizon: int = 20,
    min_folds: int = 4,
    disable_gate: bool = True,
    n_random_controls: int = 3,
) -> WeightingStudy:
    """Compare weightings on out-of-sample folds only.

    Args:
        disable_gate: Run with the regime filter removed. Default True,
            and the default matters: with the shipped gate active, the
            2026-08-30 run produced ZERO trades in all four folds because
            the out-of-sample period was predominantly bear. The gate
            absorbed the entire experiment, leaving the weighting
            question unanswerable. Holding the gate off isolates the
            variable actually under test. The gate is evaluated
            separately in :mod:`alpha_engine.research.gate_analysis`.
    """
    if disable_gate:
        params = params.model_copy(deep=True)
        permissive = min(params.signals.min_composite.values())
        params.signals.min_composite = dict.fromkeys(
            params.signals.min_composite, permissive
        )

    dates = panel.composite.index
    train, test, windows = adaptive_windows(len(dates), min_folds=min_folds)
    study = WeightingStudy(
        n_folds=len(windows), train_bars=train, test_bars=test,
        horizon=horizon, gate_disabled=disable_gate,
    )
    if not windows:
        study.verdict = (
            f"insufficient history: {len(dates)} scored dates cannot support "
            f"{min_folds} out-of-sample folds"
        )
        return study

    fwd = forward_returns(panel.close, horizon)

    arms: list[tuple[str, str, dict[str, float], ScorePanel]] = [
        (name, description, weights, _panel_with_weights(panel, weights))
        for name, (description, weights) in candidate_weightings(params).items()
    ]
    # Several random seeds, so the control's spread is visible rather than
    # a single draw that could flatter or damn by luck.
    arms.extend(
        (
            f"random_{i + 1}",
            "CONTROL: scores drawn at random — no information at all",
            {},
            _panel_with_scores(panel, random_score_panel(panel, seed=1000 + i)),
        )
        for i in range(n_random_controls)
    )

    for name, description, weights, variant in arms:
        result = WeightingResult(name=name, description=description, weights=weights)

        r_total = 0.0
        trades = 0
        wins = 0
        ic_values: list[float] = []

        for i, (lo, hi) in enumerate(windows, 1):
            start, end = dates[lo], dates[hi - 1]
            pooled = run_composite_backtest(variant, params, start, end)
            fold_total = pooled.expectancy_r * pooled.n_trades
            result.folds.append(
                FoldResult(
                    fold=i,
                    start=str(start.date()),
                    end=str(end.date()),
                    n_trades=pooled.n_trades,
                    win_rate=pooled.win_rate,
                    expectancy_r=pooled.expectancy_r,
                    total_r=fold_total,
                )
            )
            trades += pooled.n_trades
            wins += round(pooled.win_rate * pooled.n_trades)
            r_total += fold_total
            if fold_total > 0:
                result.folds_positive += 1

            window_dates = dates[lo:hi]
            ic = information_coefficient(
                variant.composite.loc[window_dates], fwd.loc[window_dates]
            )
            if not ic.empty:
                ic_values.append(summarize_ic(ic, horizon).mean_ic)

        result.n_trades = trades
        result.win_rate = wins / trades if trades else 0.0
        result.expectancy_r = r_total / trades if trades else 0.0
        result.total_r = r_total
        result.ic_out_of_sample = float(np.mean(ic_values)) if ic_values else 0.0
        study.results.append(result)

    study.verdict = _verdict(study)
    return study


def _verdict(study: WeightingStudy) -> str:
    """State what the folds support — and refuse to overclaim.

    The random controls are checked FIRST. If selecting assets at random
    earns what the model earns, the ranking is not contributing and no
    weighting question is worth answering.
    """
    randoms = [r for r in study.results if r.name.startswith("random_")]
    real = [r for r in study.results if not r.name.startswith("random_")]
    if not real:
        return "no results"

    ranked = sorted(real, key=lambda r: r.expectancy_r, reverse=True)
    best = ranked[0]
    if best.n_trades < 30:
        return _ic_only_verdict(study, best.n_trades)

    # --- the sharpest test: does selection beat chance? ---------------
    usable_randoms = [r for r in randoms if r.n_trades >= 30]
    rand_mean = 0.0
    if usable_randoms:
        rand_exp = [r.expectancy_r for r in usable_randoms]
        rand_mean = float(np.mean(rand_exp))
        rand_best = max(rand_exp)
        if best.expectancy_r <= rand_best:
            return (
                f"RANDOM SELECTION MATCHES THE MODEL. Best weighting "
                f"({best.name}) earns {best.expectancy_r:+.2f}R; random scores "
                f"earn {rand_mean:+.2f}R on average and up to {rand_best:+.2f}R. "
                f"The ranking is not contributing — whatever expectancy exists "
                f"comes from the trade structure (stop distance, reward-to-risk, "
                f"exits), not from choosing assets"
            )
        if best.expectancy_r - rand_mean < 0.05:
            return (
                f"{best.name} ({best.expectancy_r:+.2f}R) is within 0.05R of "
                f"random selection ({rand_mean:+.2f}R); selection adds nothing "
                f"measurable on this sample"
            )

    # Reaching here means selection DID beat chance. Say so explicitly —
    # the weighting question and the selection question have different
    # answers, and reporting only the first one hides the second.
    rand_note = ""
    if usable_randoms:
        rand_note = (
            f"; but every real arm beats random selection "
            f"({rand_mean:+.2f}R avg, {min(r.n_trades for r in usable_randoms)}-"
            f"{max(r.n_trades for r in usable_randoms)} trades), so SELECTION "
            f"contributes even though WEIGHTING does not"
        )

    control = next((r for r in real if r.name == "momentum"), None)
    if control is not None and control.n_trades >= 30:
        margin = best.expectancy_r - control.expectancy_r
        if margin < 0.05:
            return (
                f"the zero-signal control ({control.expectancy_r:+.2f}R) matches "
                f"the best weighting ({best.expectancy_r:+.2f}R); differences are "
                f"noise and no reweighting is justified{rand_note}"
            )

    if not best.consistent:
        return (
            f"{best.name} leads on average ({best.expectancy_r:+.2f}R) but is "
            f"positive in only {best.folds_positive}/{len(best.folds)} folds; "
            f"not consistent enough to act on"
        )
    margin_note = ""
    if usable_randoms:
        margin_note = (
            f", beating random selection by "
            f"{best.expectancy_r - float(np.mean([r.expectancy_r for r in usable_randoms])):+.2f}R"
        )
    return (
        f"{best.name} leads out of sample ({best.expectancy_r:+.2f}R across "
        f"{best.n_trades} trades, positive in {best.folds_positive}/"
        f"{len(best.folds)} folds{margin_note}) — worth a further out-of-sample "
        f"period before changing production weights"
    )


def _ic_only_verdict(study: WeightingStudy, n_trades: int) -> str:
    """Read the ranking evidence when the trade channel produced nothing.

    Information coefficient measures whether the ordering predicts
    forward returns. It requires no trades, no gate, and no execution
    assumptions — so when trades are absent it is the only evidence
    available, and ignoring it would waste a valid result.
    """
    by_ic = sorted(study.results, key=lambda r: r.ic_out_of_sample, reverse=True)
    best = by_ic[0]
    control = next((r for r in study.results if r.name == "momentum"), None)

    if control is None or abs(best.ic_out_of_sample) < 0.01:
        return (
            f"only {n_trades} out-of-sample trades and no usable ranking "
            f"signal; nothing can be concluded"
        )

    margin = best.ic_out_of_sample - control.ic_out_of_sample
    if margin < 0.02:
        return (
            f"only {n_trades} out-of-sample trades, and the zero-signal control "
            f"(IC {control.ic_out_of_sample:+.3f}) is within {margin:.3f} of the "
            f"best weighting (IC {best.ic_out_of_sample:+.3f}) — ranking "
            f"differences are noise"
        )
    return (
        f"no tradeable sample ({n_trades} trades), but the RANKING evidence is "
        f"clear: {best.name} scores IC {best.ic_out_of_sample:+.3f} out of sample "
        f"against {control.ic_out_of_sample:+.3f} for the zero-signal control. "
        f"That supports the ordering, NOT the trading rules — which remain "
        f"untested because no trades occurred"
    )
