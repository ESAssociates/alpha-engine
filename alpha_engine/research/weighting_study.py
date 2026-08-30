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
    autocorrelation: float = 0.0
    """Lag-1 persistence of this arm's scores — the driver of turnover.

    Printed so a reader can verify that a control's trade count is
    comparable for the right reason, rather than taking it on trust.
    """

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


def mean_autocorrelation(frame: pd.DataFrame, lag: int = 1) -> float:
    """Average lag-``lag`` autocorrelation of each asset's score path.

    This is the number that governs TURNOVER. A score that barely moves
    keeps the same assets qualified for weeks; a score that re-draws every
    bar re-qualifies constantly. The first random control ignored this and
    opened roughly five times as many trades as the real arms, which made
    its expectancy incomparable.
    """
    values = [
        col.dropna().autocorr(lag)
        for _, col in frame.items()
        if col.notna().sum() > lag + 2
    ]
    usable = [v for v in values if np.isfinite(v)]
    return float(np.mean(usable)) if usable else 0.0


def effective_phi(frame: pd.DataFrame, lag: int = 20) -> float:
    """AR(1) coefficient that reproduces persistence at a LONGER horizon.

    Calibrating on lag 1 was not enough. The first matched control still
    opened 410 trades against the real arms' 210, because real scores have
    longer memory than an AR(1) fitted to adjacent bars: for a true AR(1),
    rho(k) = phi**k, so a phi of 0.93 decays to 0.23 over 20 bars while the
    real composite stays far stickier than that. The surrogate therefore
    crossed the qualifying threshold about twice as often.

    Matching at the horizon that governs re-qualification fixes it:
    ``phi = rho(lag) ** (1 / lag)``. This is calibrated on the score paths
    alone and never on returns or trade outcomes, so it tunes the null's
    turnover without tuning its performance.
    """
    rho = mean_autocorrelation(frame, lag)
    if not np.isfinite(rho) or rho <= 0.0:
        return float(np.clip(mean_autocorrelation(frame, 1), -0.99, 0.99))
    return float(np.clip(rho ** (1.0 / lag), -0.999, 0.999))


def _percentile_rank_rows(frame: pd.DataFrame) -> pd.DataFrame:
    """Cross-sectional percentile per date, matching how scores are built."""
    ranks = frame.rank(axis=1, pct=True)
    return (ranks * 100.0).where(frame.notna())


def persistent_random_panel(
    panel: ScorePanel, seed: int, calibration_lag: int = 20
) -> pd.DataFrame:
    """Random scores with the SAME persistence as the real composite.

    Uniform random scores carry no information but also no memory, so they
    churn. This surrogate fixes that: an AR(1) path per asset, with phi
    calibrated to the real composite's lag-1 autocorrelation, then
    percentile-ranked per date exactly as the real scores are.

    The result has zero information by construction AND comparable turnover,
    which is the only way an expectancy comparison against the real arms is
    apples to apples.
    """
    rng = np.random.default_rng(seed)
    phi = effective_phi(panel.composite, calibration_lag)
    n_rows, n_cols = panel.composite.shape

    noise = rng.normal(size=(n_rows, n_cols)) * np.sqrt(max(1.0 - phi**2, 1e-9))
    path = np.empty((n_rows, n_cols))
    path[0] = rng.normal(size=n_cols)
    for t in range(1, n_rows):
        path[t] = phi * path[t - 1] + noise[t]

    frame = pd.DataFrame(
        path, index=panel.composite.index, columns=panel.composite.columns
    ).where(panel.composite.notna())
    return _percentile_rank_rows(frame)


def stale_score_panel(panel: ScorePanel, lag_bars: int) -> pd.DataFrame:
    """The real composite, shifted BACKWARD in time by ``lag_bars``.

    Today's decision is made on a score computed ``lag_bars`` ago. Every
    property of the real signal is preserved — distribution, persistence,
    turnover, factor structure — except its timeliness.

    The shift is strictly backward. A forward shift would leak future
    information into the control and make it look artificially strong.

    This answers a question the random arms cannot: is the signal's value
    in *when* it fires, or would a two-month-old ranking do just as well?
    A control that matches the live model means the scores are not decaying,
    which would in turn mean the daily scan cadence is unnecessary.
    """
    if lag_bars < 1:
        raise ValueError("lag_bars must be >= 1 — a zero shift is the live model")
    shifted = panel.composite.shift(lag_bars)
    return shifted.where(panel.composite.notna())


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
    n_random_controls: int = 2,
    n_persistent_controls: int = 2,
    stale_lag_bars: int = 60,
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
            "CONTROL: random, no memory — churns, so trade count is NOT matched",
            {},
            _panel_with_scores(panel, random_score_panel(panel, seed=1000 + i)),
        )
        for i in range(n_random_controls)
    )
    # The controls that actually settle the question. Matched persistence
    # means matched turnover, so expectancy is comparable to the real arms.
    arms.extend(
        (
            f"persist_random_{i + 1}",
            "CONTROL: random with MATCHED persistence — the fair coin flip",
            {},
            _panel_with_scores(panel, persistent_random_panel(panel, seed=2000 + i)),
        )
        for i in range(n_persistent_controls)
    )
    if stale_lag_bars:
        arms.append(
            (
                f"stale_{stale_lag_bars}",
                f"CONTROL: the real composite, {stale_lag_bars} bars out of date",
                {},
                _panel_with_scores(panel, stale_score_panel(panel, stale_lag_bars)),
            )
        )

    for name, description, weights, variant in arms:
        result = WeightingResult(
            name=name,
            description=description,
            weights=weights,
            autocorrelation=mean_autocorrelation(variant.composite),
        )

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


CONTROL_PREFIXES = ("random_", "persist_random_", "stale_")
MIN_CONTROL_TRADES = 30
NOISE_MARGIN_R = 0.05


def is_control(name: str) -> bool:
    """Control arms measure the null; they are never candidates to ship."""
    return name.startswith(CONTROL_PREFIXES)


def _verdict(study: WeightingStudy) -> str:
    """State what the folds support — and refuse to overclaim.

    Three questions, answered in order of how much they matter:

    1. Does selection beat an equally-persistent coin flip? If not,
       nothing else in this study is worth reading.
    2. Is the signal timely, or would a stale ranking do as well?
    3. Does the choice of weights matter among the real arms?

    They can have different answers. The 2026-08-30 run found yes to (1)
    and no to (3), and reporting only (3) buried the more useful result.
    """
    real = [r for r in study.results if not is_control(r.name)]
    if not real:
        return "no results"

    ranked = sorted(real, key=lambda r: r.expectancy_r, reverse=True)
    best = ranked[0]
    if best.n_trades < MIN_CONTROL_TRADES:
        return _ic_only_verdict(study, best.n_trades)

    def usable(prefix: str) -> list[WeightingResult]:
        return [
            r
            for r in study.results
            if r.name.startswith(prefix) and r.n_trades >= MIN_CONTROL_TRADES
        ]

    parts: list[str] = []

    # --- 1. selection vs a turnover-matched coin flip -----------------
    matched = usable("persist_random_")
    if matched:
        best_matched = max(matched, key=lambda r: r.expectancy_r)
        margin = best.expectancy_r - best_matched.expectancy_r
        if margin <= 0:
            return (
                f"SELECTION ADDS NOTHING. The best weighting ({best.name}, "
                f"{best.expectancy_r:+.2f}R) does not beat a random score with "
                f"matched persistence ({best_matched.expectancy_r:+.2f}R over "
                f"{best_matched.n_trades} trades). Whatever expectancy exists "
                f"comes from the trade structure — stop distance, reward-to-risk, "
                f"exits — not from choosing assets"
            )
        if margin < NOISE_MARGIN_R:
            parts.append(
                f"selection beats a turnover-matched coin flip by only "
                f"{margin:+.2f}R — inside the noise band"
            )
        else:
            parts.append(
                f"selection beats a turnover-matched coin flip by {margin:+.2f}R "
                f"({best.expectancy_r:+.2f}R vs {best_matched.expectancy_r:+.2f}R)"
            )

    # --- 2. is the signal timely? -------------------------------------
    stale = usable("stale_")
    if stale:
        st = stale[0]
        if st.expectancy_r >= best.expectancy_r:
            parts.append(
                f"but a STALE ranking ({st.name}) does just as well "
                f"({st.expectancy_r:+.2f}R) — the scores are not decaying, so "
                f"the scan cadence is doing no work"
            )
        else:
            parts.append(
                f"the stale control decays to {st.expectancy_r:+.2f}R, so "
                f"timeliness contributes"
            )

    # --- 3. does the weighting matter? --------------------------------
    control = next((r for r in real if r.name == "momentum"), None)
    if control is not None and control.n_trades >= MIN_CONTROL_TRADES:
        if best.expectancy_r - control.expectancy_r < NOISE_MARGIN_R:
            parts.append(
                f"WEIGHTING does not matter: the zero-IC arm ({control.name}, "
                f"{control.expectancy_r:+.2f}R) matches the best "
                f"({best.expectancy_r:+.2f}R), so no reweighting is justified"
            )
        elif best.consistent:
            parts.append(
                f"{best.name} leads ({best.expectancy_r:+.2f}R, positive in "
                f"{best.folds_positive}/{len(best.folds)} folds) — a hypothesis "
                f"for the next out-of-sample period, not a change to make now"
            )
        else:
            parts.append(
                f"{best.name} leads on average ({best.expectancy_r:+.2f}R) but is "
                f"positive in only {best.folds_positive}/{len(best.folds)} folds"
            )

    return "; ".join(parts) if parts else "no usable comparison"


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
