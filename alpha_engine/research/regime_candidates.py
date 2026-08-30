"""Alternative regime definitions, measured against the shipped one.

The 50/200 SMA crossover was chosen by convention, never tested. The
2026-08-30 validation showed why that matters: periods it labels BULL
were followed by -2.15% mean 20-day returns while BEAR periods were
followed by +0.54%, and the gate blocked every out-of-sample fold,
making the strategy impossible to evaluate at all.

A trend filter that arrives late is worse than none: it permits trading
after the move and forbids it before the recovery. The obvious suspect
is the 200-bar lookback, which cannot turn quickly.

This module scores several candidate definitions on the same question:
**do the periods this signal calls BULL actually precede better returns
than the ones it calls BEAR?** That is the only property a regime gate
needs to have, and it is measurable without any trading assumptions.

    sma_50_200      the shipped signal
    sma_20_50       a faster crossover
    price_vs_50     price above its own 50-bar average
    momentum_20     20-bar return sign
    always_bull     control: never gates anything

``always_bull`` is the honest baseline. If no candidate separates
returns better than a signal that does nothing, then regime filtering
adds nothing on this data and the gate should be removed rather than
retuned.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from pydantic import BaseModel, Field

from alpha_engine.core.logging import get_logger
from alpha_engine.research.panel import ScorePanel
from alpha_engine.research.validation import forward_returns

log = get_logger(__name__)


class RegimeCandidate(BaseModel):
    """How well one regime definition separates good periods from bad."""

    name: str
    description: str
    n_bull: int
    n_bear: int
    mean_fwd_bull: float
    mean_fwd_bear: float
    median_fwd_bull: float
    median_fwd_bear: float

    @property
    def separation(self) -> float:
        """Bull-minus-bear mean forward return.

        Positive means the signal identifies genuinely better periods.
        Negative means it is inverted — it forbids trading exactly when
        conditions were most favourable.
        """
        return self.mean_fwd_bull - self.mean_fwd_bear

    @property
    def verdict(self) -> str:
        if min(self.n_bull, self.n_bear) < 30:
            return "too few dates in one regime to judge"
        if self.separation > 0.02:
            return "separates well — bull periods clearly better"
        if self.separation > 0.005:
            return "weak separation"
        if self.separation < -0.02:
            return "INVERTED — bear periods were the better ones"
        return "no separation — the label carries no information"


class RegimeStudy(BaseModel):
    """Comparison of every candidate regime definition."""

    horizon: int
    candidates: list[RegimeCandidate] = Field(default_factory=list)
    verdict: str = ""


# ----------------------------------------------------------------------


def candidate_signals(close: pd.Series) -> dict[str, tuple[str, pd.Series]]:
    """Build each candidate's bull/bear labelling from the market series.

    Every definition uses only trailing data, so each label is one the
    system could genuinely have known on that date.
    """
    sma20 = close.rolling(20).mean()
    sma50 = close.rolling(50).mean()
    sma200 = close.rolling(200).mean()
    ret20 = close / close.shift(20) - 1

    def label(is_bull: pd.Series, valid: pd.Series) -> pd.Series:
        out = pd.Series("bear", index=close.index, dtype=object)
        out[is_bull] = "bull"
        out[~valid] = "unknown"
        return out

    return {
        "sma_50_200": (
            "shipped: close > SMA200 and SMA50 > SMA200",
            label((close > sma200) & (sma50 > sma200), sma200.notna()),
        ),
        "sma_20_50": (
            "faster crossover: close > SMA50 and SMA20 > SMA50",
            label((close > sma50) & (sma20 > sma50), sma50.notna()),
        ),
        "price_vs_50": (
            "price above its own 50-bar average",
            label(close > sma50, sma50.notna()),
        ),
        "momentum_20": (
            "20-bar return positive",
            label(ret20 > 0, ret20.notna()),
        ),
        "always_bull": (
            "control: never gates anything",
            pd.Series("bull", index=close.index, dtype=object),
        ),
    }


def evaluate_candidates(
    panel: ScorePanel, market_symbol: str = "BTC", horizon: int = 20
) -> RegimeStudy:
    """Score every candidate on how well it separates forward returns."""
    if market_symbol not in panel.close.columns:
        raise ValueError(f"market symbol {market_symbol!r} not in panel")

    fwd = forward_returns(panel.close, horizon)
    study = RegimeStudy(horizon=horizon)

    for name, (description, labels) in candidate_signals(
        panel.close[market_symbol]
    ).items():
        aligned = labels.reindex(fwd.index)
        stats: dict[str, tuple[float, float, int]] = {}
        for state in ("bull", "bear"):
            dates = aligned[aligned == state].index
            values = fwd.loc[dates].stack().dropna() if len(dates) else pd.Series(
                dtype=float
            )
            stats[state] = (
                float(values.mean()) if not values.empty else float("nan"),
                float(values.median()) if not values.empty else float("nan"),
                len(dates),
            )

        bull_mean, bull_median, n_bull = stats["bull"]
        bear_mean, bear_median, n_bear = stats["bear"]
        study.candidates.append(
            RegimeCandidate(
                name=name,
                description=description,
                n_bull=n_bull,
                n_bear=n_bear,
                mean_fwd_bull=0.0 if np.isnan(bull_mean) else bull_mean,
                mean_fwd_bear=0.0 if np.isnan(bear_mean) else bear_mean,
                median_fwd_bull=0.0 if np.isnan(bull_median) else bull_median,
                median_fwd_bear=0.0 if np.isnan(bear_median) else bear_median,
            )
        )

    study.verdict = _study_verdict(study)
    return study


def _study_verdict(study: RegimeStudy) -> str:
    """State whether ANY candidate earns its place in the pipeline."""
    usable = [
        c for c in study.candidates
        if c.name != "always_bull" and min(c.n_bull, c.n_bear) >= 30
    ]
    if not usable:
        return "no candidate has enough dates in both regimes to judge"

    best = max(usable, key=lambda c: c.separation)
    shipped = next((c for c in study.candidates if c.name == "sma_50_200"), None)

    if best.separation <= 0.005:
        return (
            "no regime definition separates good periods from bad on this "
            "sample. Gating adds nothing measurable — removing the filter is "
            "better supported than retuning it"
        )
    detail = ""
    if shipped is not None and shipped.separation < 0:
        detail = (
            f" The shipped signal is inverted here ({shipped.separation:+.2%}), "
            f"so it is not merely weaker — it is pointing the wrong way."
        )
    return (
        f"{best.name} separates best ({best.separation:+.2%} bull minus bear)."
        f"{detail} Confirm on a further period before adopting it"
    )
