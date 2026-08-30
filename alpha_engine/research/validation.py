"""Does the composite score actually predict anything?

This module answers the question the platform was built to answer and
had, until now, never asked. Three independent tests, in increasing
order of strictness:

1. **Information coefficient (IC).** The rank correlation between the
   composite score on day *t* and the forward return over the next *N*
   days, averaged across dates. This is the cleanest measure of whether
   the ranking carries information at all. It ignores trading costs,
   position sizing, and stops — so a model that fails here cannot be
   rescued by better execution.

2. **Bucket monotonicity.** Sort each date's universe into quintiles by
   composite and measure mean forward return per bucket. A model with
   real information produces a monotone ladder. A model with none
   produces noise that happens to have a top and a bottom.

3. **Walk-forward trade simulation.** Run the actual entry rules,
   regime gate, stops, targets, fees, and slippage over history. This is
   the strictest test and the only one that reflects what you would have
   experienced.

Interpretation guidance is deliberately conservative. In equity factor
research a mean IC of 0.02-0.05 is considered meaningful when it is
stable; crypto is noisier and shorter-sampled, so a single flattering
number here is not evidence of anything.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from pydantic import BaseModel, ConfigDict, Field

from alpha_engine.core.logging import get_logger
from alpha_engine.research.panel import ScorePanel

log = get_logger(__name__)


class ICResult(BaseModel):
    """Information-coefficient statistics for one horizon."""

    horizon: int
    n_dates: int
    mean_ic: float
    median_ic: float
    std_ic: float
    t_stat: float
    hit_rate: float          # fraction of dates with positive IC
    ic_ir: float             # mean / std — information ratio of the IC

    @property
    def verdict(self) -> str:
        """Deliberately conservative reading of the numbers."""
        if self.n_dates < 60:
            return "insufficient history to judge"
        if abs(self.t_stat) < 2.0:
            return "no detectable signal (|t| < 2)"
        if self.mean_ic > 0:
            return "weak positive signal — needs out-of-sample confirmation"
        return "negative signal — the ranking is inverted or broken"


class BucketResult(BaseModel):
    """Mean forward return by composite-score bucket."""

    horizon: int
    n_buckets: int
    mean_forward_return: dict[str, float]
    monotone: bool
    top_minus_bottom: float


class ValidationReport(BaseModel):
    """Everything the validation run produced."""

    model_config = ConfigDict(arbitrary_types_allowed=True)

    timeframe: str
    start: str
    end: str
    n_dates: int
    n_assets: int
    median_breadth: float
    ic: list[ICResult] = Field(default_factory=list)
    buckets: list[BucketResult] = Field(default_factory=list)
    factor_ic: dict[str, float] = Field(default_factory=dict)
    factor_correlation: dict[str, dict[str, float]] = Field(default_factory=dict)
    regime_distribution: dict[str, int] = Field(default_factory=dict)


# ----------------------------------------------------------------------


def forward_returns(close: pd.DataFrame, horizon: int) -> pd.DataFrame:
    """Return over the NEXT ``horizon`` bars, aligned to the decision date.

    Uses ``shift(-horizon)`` so the value at row *t* is the return an
    investor would earn by acting on day *t*'s information. This is the
    only place in the codebase that looks forward, and it does so
    deliberately: it is the outcome being predicted, never an input.
    """
    return close.shift(-horizon) / close - 1.0


def _spearman(a: pd.Series, b: pd.Series) -> float:
    """Rank correlation without a SciPy dependency.

    Spearman rank correlation is Pearson correlation computed on ranks, so ranking
    both series and taking Pearson gives the identical result while
    keeping the dependency footprint minimal.
    """
    if len(a) < 3:
        return float("nan")
    return float(a.rank().corr(b.rank(), method="pearson"))


def information_coefficient(
    scores: pd.DataFrame, fwd: pd.DataFrame, min_breadth: int = 10
) -> pd.Series:
    """Per-date Spearman rank correlation between score and forward return."""
    ics: dict[pd.Timestamp, float] = {}
    for ts in scores.index:
        s = scores.loc[ts].dropna()
        f = fwd.loc[ts].dropna()
        common = s.index.intersection(f.index)
        if len(common) < min_breadth:
            continue
        ic = _spearman(s[common], f[common])
        if pd.notna(ic):
            ics[ts] = float(ic)
    return pd.Series(ics).sort_index()


def summarize_ic(ic: pd.Series, horizon: int) -> ICResult:
    """Aggregate a per-date IC series into interpretable statistics."""
    n = len(ic)
    if n == 0:
        return ICResult(
            horizon=horizon, n_dates=0, mean_ic=0.0, median_ic=0.0,
            std_ic=0.0, t_stat=0.0, hit_rate=0.0, ic_ir=0.0,
        )
    mean = float(ic.mean())
    std = float(ic.std(ddof=1)) if n > 1 else 0.0
    # Naive t-stat. Overlapping forward windows induce autocorrelation,
    # so this OVERSTATES significance — treat |t| = 2 as a floor, not a
    # threshold of proof.
    t_stat = mean / (std / np.sqrt(n)) if std > 0 else 0.0
    return ICResult(
        horizon=horizon,
        n_dates=n,
        mean_ic=mean,
        median_ic=float(ic.median()),
        std_ic=std,
        t_stat=float(t_stat),
        hit_rate=float((ic > 0).mean()),
        ic_ir=float(mean / std) if std > 0 else 0.0,
    )


def bucket_analysis(
    scores: pd.DataFrame, fwd: pd.DataFrame, horizon: int, n_buckets: int = 5
) -> BucketResult:
    """Mean forward return per composite-score bucket, per date, pooled."""
    sums = {i: [] for i in range(n_buckets)}
    for ts in scores.index:
        s = scores.loc[ts].dropna()
        f = fwd.loc[ts].dropna()
        common = s.index.intersection(f.index)
        if len(common) < n_buckets * 2:
            continue
        s, f = s[common], f[common]
        labels = pd.qcut(s.rank(method="first"), n_buckets, labels=False)
        for b in range(n_buckets):
            members = labels[labels == b].index
            if len(members):
                sums[b].append(float(f[members].mean()))

    means = {
        f"Q{b + 1}": float(np.mean(v)) if v else 0.0 for b, v in sums.items()
    }
    ordered = [means[f"Q{b + 1}"] for b in range(n_buckets)]
    monotone = all(ordered[i] <= ordered[i + 1] for i in range(len(ordered) - 1))
    return BucketResult(
        horizon=horizon,
        n_buckets=n_buckets,
        mean_forward_return=means,
        monotone=monotone,
        top_minus_bottom=ordered[-1] - ordered[0],
    )


def factor_correlations(panel: ScorePanel) -> dict[str, dict[str, float]]:
    """Average cross-sectional correlation between factor scores.

    Addresses audit finding C-2: the composite is presented as five
    independent dimensions. This measures whether it is.
    """
    names = list(panel.factor_scores)
    per_date: dict[tuple[str, str], list[float]] = {
        (a, b): [] for a in names for b in names
    }
    for ts in panel.composite.index:
        row = {n: panel.factor_scores[n].loc[ts] for n in names}
        frame = pd.DataFrame(row).dropna()
        if len(frame) < 10:
            continue
        corr = frame.rank().corr(method="pearson")   # Spearman via ranks
        for a in names:
            for b in names:
                value = corr.loc[a, b]
                if pd.notna(value):
                    per_date[(a, b)].append(float(value))

    out: dict[str, dict[str, float]] = {a: {} for a in names}
    for (a, b), values in per_date.items():
        out[a][b] = float(np.mean(values)) if values else float("nan")
    return out


# ----------------------------------------------------------------------


def validate(
    panel: ScorePanel,
    horizons: tuple[int, ...] = (5, 20, 60),
    timeframe: str = "1d",
) -> ValidationReport:
    """Run the full validation battery over a score panel."""
    report = ValidationReport(
        timeframe=timeframe,
        start=str(panel.composite.index[0].date()),
        end=str(panel.composite.index[-1].date()),
        n_dates=int(panel.composite.notna().any(axis=1).sum()),
        n_assets=int(panel.composite.shape[1]),
        median_breadth=float(panel.n_eligible.median()),
        regime_distribution={
            str(k): int(v) for k, v in panel.regime.value_counts().items()
        },
    )

    for horizon in horizons:
        fwd = forward_returns(panel.close, horizon)
        ic = information_coefficient(panel.composite, fwd)
        report.ic.append(summarize_ic(ic, horizon))
        report.buckets.append(bucket_analysis(panel.composite, fwd, horizon))

    # Per-factor IC at the middle horizon — which factors carry the load?
    mid = horizons[len(horizons) // 2]
    fwd_mid = forward_returns(panel.close, mid)
    for name, scores in panel.factor_scores.items():
        ic = information_coefficient(scores, fwd_mid)
        report.factor_ic[name] = summarize_ic(ic, mid).mean_ic

    report.factor_correlation = factor_correlations(panel)
    return report
