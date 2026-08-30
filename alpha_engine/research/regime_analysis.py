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

2. **Beta-residual IC** — correlate the score against each asset's
   return *after removing its own market exposure*. For every asset a
   trailing regression `r_i = alpha_i + beta_i x r_market` is fitted;
   the residual is what the asset did that the market does not explain.
   A factor that still predicts the residual is selecting assets; one
   that collapses was riding market direction.

**A discarded approach, documented so it is not reinvented.** An earlier
version subtracted each date's cross-sectional mean return and called
that "market-neutral". That diagnostic is *mathematically void* for a
rank correlation: subtracting the same scalar from every asset on a date
cannot change their ordering, so the demeaned IC is guaranteed to equal
the raw IC exactly. It looked informative and carried no information.
Pinned by ``test_demeaning_cannot_change_a_rank_correlation``.

The practical rule: a factor that flips sign between bull and bear is
short-beta regardless of its headline number, and a factor whose IC
collapses against residuals was never selecting assets at all.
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
    ic_residual: float = 0.0
    sign_flips: bool = False

    #: Fraction of raw IC that must survive beta removal for the signal
    #: to count as cross-sectional rather than market-timing. Relative,
    #: not absolute: an absolute floor cannot distinguish "the signal
    #: vanished" from "the estimate is noisy".
    RETENTION_THRESHOLD: float = 0.35

    @property
    def retention(self) -> float:
        """How much of the raw IC survives removing market exposure."""
        if abs(self.ic_overall) < 1e-9:
            return 0.0
        return abs(self.ic_residual) / abs(self.ic_overall)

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
                f"survives removing each asset's market exposure"
            )
        if abs(self.ic_residual) >= 0.02:
            return "survives beta removal — candidate genuine cross-sectional signal"
        return "weak and unstable"


class RegimeAnalysis(BaseModel):
    """Regime-conditional and market-neutral diagnostics."""

    horizon: int
    composite: FactorVerdict
    factors: list[FactorVerdict] = Field(default_factory=list)
    mean_forward_return_by_regime: dict[str, float] = Field(default_factory=dict)


def market_neutral_returns(fwd: pd.DataFrame) -> pd.DataFrame:
    """Cross-sectionally demeaned returns.

    .. warning::
       **Useless as a beta diagnostic under rank correlation.** Removing
       a per-date constant cannot reorder that date's cross-section, so
       Spearman IC against these returns is identical to the raw IC by
       construction. Retained only because it is a correct definition of
       relative return, and because a test pins the identity so the
       mistake is not repeated. Use :func:`beta_residual_returns`.
    """
    return fwd.sub(fwd.mean(axis=1), axis=0)


def beta_residual_returns(
    close: pd.DataFrame,
    fwd: pd.DataFrame,
    market_symbol: str,
    lookback: int = 120,
) -> pd.DataFrame:
    """Forward returns with each asset's own market exposure removed.

    For every asset, a trailing OLS of its daily returns on the market's
    daily returns gives a point-in-time beta. The residual forward
    return is then:

        residual_i,t = fwd_i,t - beta_i,t x fwd_market,t

    Unlike cross-sectional demeaning, this genuinely strips
    *multiplicative* beta, because it scales the market move by each
    asset's own sensitivity before subtracting it.

    Args:
        close: Aligned close prices, one column per asset.
        fwd: Forward returns over the evaluation horizon.
        market_symbol: Column to treat as the market (typically BTC).
        lookback: Trailing window for the rolling beta estimate.

    Returns:
        Residual forward returns, NaN during beta warmup.
    """
    if market_symbol not in close.columns:
        raise ValueError(f"market symbol {market_symbol!r} not in panel")

    daily = np.log(close / close.shift(1))
    market_daily = daily[market_symbol]
    market_var = market_daily.rolling(lookback).var()

    residual = pd.DataFrame(index=fwd.index, columns=fwd.columns, dtype=float)
    market_fwd = fwd[market_symbol]
    for symbol in fwd.columns:
        cov = daily[symbol].rolling(lookback).cov(market_daily)
        beta = cov / market_var.replace(0.0, np.nan)
        residual[symbol] = fwd[symbol] - beta * market_fwd
    return residual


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
    fwd_residual: pd.DataFrame,
    regime: pd.Series,
) -> FactorVerdict:
    """Full diagnostic for one score panel."""
    overall = summarize_ic(information_coefficient(scores, fwd), 0).mean_ic
    residual = summarize_ic(information_coefficient(scores, fwd_residual), 0).mean_ic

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
        ic_residual=residual,
        sign_flips=flips,
    )


def analyse(
    panel: ScorePanel, horizon: int = 20, market_symbol: str = "BTC"
) -> RegimeAnalysis:
    """Run regime-conditional and beta-residual diagnostics."""
    fwd = forward_returns(panel.close, horizon)
    if market_symbol in panel.close.columns:
        fwd_residual = beta_residual_returns(panel.close, fwd, market_symbol)
    else:
        log.warning(
            "market symbol %s absent; falling back to cross-sectional demeaning, "
            "which cannot detect beta", market_symbol,
        )
        fwd_residual = market_neutral_returns(fwd)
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
            "composite", panel.composite, fwd, fwd_residual, regime
        ),
        factors=[
            analyse_factor(name, scores, fwd, fwd_residual, regime)
            for name, scores in panel.factor_scores.items()
        ],
        mean_forward_return_by_regime=mean_by_regime,
    )
