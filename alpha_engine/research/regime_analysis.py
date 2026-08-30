"""Is it alpha, or is it beta wearing a costume?

The 2026-08-30 validation run produced one striking number: the
volatility factor scored an information coefficient of +0.110 while the
other four scored approximately zero. The tempting conclusion is "we
found the factor". The disciplined conclusion is "we found something,
and we do not yet know what".

The suspicion is specific. The sample period is predominantly falling
(291 bear days against 181 bull), and every 60-day return quintile is
negative. In a falling market, low-volatility assets outperform
mechanically — they decline less. An IC earned that way is a
*directional bet on the market* dressed as a cross-sectional edge, and
it will reverse when the market turns.

Two tests are applied, and they catch **different** kinds of artefact.
This distinction was learned the hard way while writing the tests, and
getting it wrong would have produced a falsely reassuring diagnostic:

1. **Regime-conditional IC** — the decisive test for BETA. Market
   exposure is *multiplicative*: a high-beta asset returns beta x market.
   A low-volatility factor therefore wins whenever the market falls and
   loses whenever it rises, so its IC flips sign between bear and bull.
   Nothing else detects this reliably.

2. **Market-neutral (demeaned) IC** — catches *additive* common shocks,
   where every asset moves by the same amount. Subtracting each date's
   cross-sectional mean removes that component.

   **Important limitation:** demeaning does NOT remove multiplicative
   beta. If returns are `beta_i x market_t`, subtracting the cross-
   sectional mean leaves `(beta_i - beta_mean) x market_t`, which
   preserves the ordering exactly. Retention near 1.0 is therefore
   *not* evidence of genuine alpha when betas differ across assets.

The practical rule: a factor that flips sign between bull and bear is
short-beta regardless of how well it retains after demeaning. It must
not be weighted up, however attractive its headline number.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from pydantic import BaseModel, Field

from alpha_engine.core.logging import get_logger
from alpha_engine.research.panel import ScorePanel
from alpha_engine.research.validation import (
    forward_returns,
    information_coefficient,
    summarize_ic,
)

log = get_logger(__name__)


class FactorVerdict(BaseModel):
    """What a single factor's numbers actually support."""

    factor: str
    ic_overall: float
    ic_by_regime: dict[str, float] = Field(default_factory=dict)
    n_by_regime: dict[str, int] = Field(default_factory=dict)
    ic_market_neutral: float = 0.0
    sign_flips: bool = False

    #: Fraction of raw IC that must survive demeaning for the signal to be
    #: considered cross-sectional rather than a market-timing artefact.
    #: Relative, not absolute: an absolute floor cannot distinguish
    #: "the signal vanished" from "the estimate is noisy".
    RETENTION_THRESHOLD: float = 0.35

    @property
    def retention(self) -> float:
        """How much of the raw IC survives removing the market move."""
        if abs(self.ic_overall) < 1e-9:
            return 0.0
        return abs(self.ic_market_neutral) / abs(self.ic_overall)

    @property
    def diagnosis(self) -> str:
        """Plain-language reading, deliberately unflattering by default."""
        bull = self.ic_by_regime.get("bull")
        bear = self.ic_by_regime.get("bear")

        if abs(self.ic_overall) < 0.01:
            return "no signal"
        # Regime sign-flip is checked FIRST: it is the only reliable
        # detector of multiplicative beta, which demeaning cannot remove.
        if bull is not None and bear is not None and bull * bear < 0:
            direction = "works only in bear" if bear > 0 else "works only in bull"
            return f"REGIME-DEPENDENT — {direction}, sign flips (short-beta)"
        if self.retention < self.RETENTION_THRESHOLD:
            return (
                f"BETA ARTEFACT — only {self.retention:.0%} of the signal "
                f"survives removing the common market move"
            )
        if abs(self.ic_market_neutral) >= 0.02:
            return "survives demeaning — candidate genuine cross-sectional signal"
        return "weak and unstable"


class RegimeAnalysis(BaseModel):
    """Regime-conditional and market-neutral diagnostics."""

    horizon: int
    composite: FactorVerdict
    factors: list[FactorVerdict] = Field(default_factory=list)
    mean_forward_return_by_regime: dict[str, float] = Field(default_factory=dict)


def market_neutral_returns(fwd: pd.DataFrame) -> pd.DataFrame:
    """Strip the common market move from each date's cross-section.

    Subtracting the cross-sectional mean leaves only how an asset
    performed RELATIVE to its peers. A factor that predicts the residual
    is selecting assets; one that only predicted the raw return was
    timing the market.
    """
    return fwd.sub(fwd.mean(axis=1), axis=0)


def _ic_within(
    scores: pd.DataFrame, fwd: pd.DataFrame, mask: pd.Series
) -> tuple[float, int]:
    """Mean IC restricted to the dates where ``mask`` is True."""
    dates = mask[mask].index.intersection(scores.index)
    if len(dates) < 20:
        return float("nan"), len(dates)
    ic = information_coefficient(scores.loc[dates], fwd.loc[dates])
    if ic.empty:
        return float("nan"), 0
    return float(ic.mean()), len(ic)


def analyse_factor(
    name: str,
    scores: pd.DataFrame,
    fwd: pd.DataFrame,
    fwd_neutral: pd.DataFrame,
    regime: pd.Series,
) -> FactorVerdict:
    """Full diagnostic for one score panel."""
    overall = summarize_ic(information_coefficient(scores, fwd), 0).mean_ic
    neutral = summarize_ic(information_coefficient(scores, fwd_neutral), 0).mean_ic

    by_regime: dict[str, float] = {}
    n_by_regime: dict[str, int] = {}
    for label in ("bull", "neutral", "bear"):
        value, n = _ic_within(scores, fwd, regime == label)
        if not np.isnan(value):
            by_regime[label] = value
        n_by_regime[label] = n

    bull, bear = by_regime.get("bull"), by_regime.get("bear")
    flips = bull is not None and bear is not None and bull * bear < 0

    return FactorVerdict(
        factor=name,
        ic_overall=overall,
        ic_by_regime=by_regime,
        n_by_regime=n_by_regime,
        ic_market_neutral=neutral,
        sign_flips=flips,
    )


def analyse(panel: ScorePanel, horizon: int = 20) -> RegimeAnalysis:
    """Run regime-conditional and market-neutral diagnostics."""
    fwd = forward_returns(panel.close, horizon)
    fwd_neutral = market_neutral_returns(fwd)
    regime = panel.regime.reindex(panel.composite.index)

    mean_by_regime: dict[str, float] = {}
    for label in ("bull", "neutral", "bear"):
        dates = regime[regime == label].index.intersection(fwd.index)
        if len(dates):
            value = fwd.loc[dates].stack().mean()
            if pd.notna(value):
                mean_by_regime[label] = float(value)

    return RegimeAnalysis(
        horizon=horizon,
        composite=analyse_factor(
            "composite", panel.composite, fwd, fwd_neutral, regime
        ),
        factors=[
            analyse_factor(name, scores, fwd, fwd_neutral, regime)
            for name, scores in panel.factor_scores.items()
        ],
        mean_forward_return_by_regime=mean_by_regime,
    )
