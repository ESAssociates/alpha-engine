"""Does the regime gate help, or does it cost?

The gate is the single most consequential rule in the platform. It
blocks 100% of signals in a bear regime, and in the 2026-08-30
validation it produced zero out-of-sample trades across a 125-day fold.
A rule that powerful has never been tested.

The first run produced a result that demands investigation:

    mean forward return by regime (h=20):
        bull -2.15%   neutral -0.06%   bear +0.54%

Periods the gate labels BULL — the only ones in which it permits
trading — were followed by the *worst* forward returns. Periods it
labels BEAR, where it forbids everything, were followed by the best.

That is the signature of a lagging indicator. A 50/200-SMA crossover
confirms a trend only after much of the move has happened, so "bull"
tends to arrive near exhaustion and "bear" near capitulation.

This module tests three configurations on identical data:

    ON        the shipped gate
    OFF       no regime filter at all
    INVERTED  trade the regimes the gate currently forbids

Two measurements are taken. Forward-return statistics answer "when was
it good to be long?" without any trading assumptions. Pooled trade
simulation answers "what would the entry rules actually have produced?"
under real fees and slippage.

Nothing here recommends inverting the gate. A single two-year sample,
mostly falling, on one venue is not grounds for reversing a risk
control — it is grounds for measuring one.
"""

from __future__ import annotations

import numpy as np
from pydantic import BaseModel, Field

from alpha_engine.config import Parameters
from alpha_engine.core.logging import get_logger
from alpha_engine.research.panel import ScorePanel
from alpha_engine.research.portfolio_backtest import run_composite_backtest
from alpha_engine.research.validation import forward_returns

log = get_logger(__name__)


class RegimeReturnStats(BaseModel):
    """Forward-return behaviour under one regime label."""

    regime: str
    n_dates: int
    mean_forward_return: float
    median_forward_return: float
    share_positive: float


class GateVariant(BaseModel):
    """Pooled trade results for one gate configuration."""

    name: str
    description: str
    n_trades: int
    win_rate: float
    expectancy_r: float
    profit_factor: float
    total_fees_usd: float


class GateAnalysis(BaseModel):
    """Everything the gate study produced."""

    horizon: int
    by_regime: list[RegimeReturnStats] = Field(default_factory=list)
    variants: list[GateVariant] = Field(default_factory=list)
    gate_appears_inverted: bool = False
    note: str = ""


def regime_return_stats(
    panel: ScorePanel, horizon: int = 20
) -> list[RegimeReturnStats]:
    """Forward-return distribution under each regime label.

    Trading-free: measures only whether the labelled periods were
    actually good or bad times to be long.
    """
    fwd = forward_returns(panel.close, horizon)
    regime = panel.regime.reindex(fwd.index)

    out: list[RegimeReturnStats] = []
    for label in ("bull", "neutral", "bear"):
        dates = regime[regime == label].index
        if len(dates) < 20:
            continue
        values = fwd.loc[dates].stack().dropna()
        if values.empty:
            continue
        out.append(
            RegimeReturnStats(
                regime=label,
                n_dates=len(dates),
                mean_forward_return=float(values.mean()),
                median_forward_return=float(values.median()),
                share_positive=float((values > 0).mean()),
            )
        )
    return out


def _variant_params(params: Parameters, mode: str) -> Parameters:
    """Clone configuration with the regime gate reconfigured."""
    p = params.model_copy(deep=True)
    base = params.signals.min_composite
    if mode == "off":
        # Permit every regime at the bull threshold.
        permissive = base["bull"]
        p.signals.min_composite = dict.fromkeys(base, permissive)
    elif mode == "inverted":
        # Swap what is allowed and what is forbidden.
        p.signals.min_composite = {
            "bull": base["bear"],
            "neutral": base["neutral"],
            "bear": base["bull"],
        }
    return p


def analyse_gate(
    panel: ScorePanel, params: Parameters, horizon: int = 20
) -> GateAnalysis:
    """Compare gate ON / OFF / INVERTED on identical data."""
    stats = regime_return_stats(panel, horizon)
    by_label = {s.regime: s.mean_forward_return for s in stats}

    variants: list[GateVariant] = []
    for mode, description in (
        ("on", "shipped gate — longs only in bull/neutral"),
        ("off", "no regime filter — bull threshold everywhere"),
        ("inverted", "regimes swapped — trade what the gate forbids"),
    ):
        result = run_composite_backtest(panel, _variant_params(params, mode))
        pf = result.profit_factor
        variants.append(
            GateVariant(
                name=mode,
                description=description,
                n_trades=result.n_trades,
                win_rate=result.win_rate,
                expectancy_r=result.expectancy_r,
                profit_factor=0.0 if np.isinf(pf) else pf,
                total_fees_usd=result.total_fees_usd,
            )
        )

    bull, bear = by_label.get("bull"), by_label.get("bear")
    inverted = bull is not None and bear is not None and bear > bull

    note = ""
    if inverted:
        note = (
            f"Forward returns after BEAR ({bear:+.2%}) exceed those after "
            f"BULL ({bull:+.2%}). The gate permits trading in the worse "
            f"periods and forbids it in the better ones — consistent with a "
            f"lagging trend filter. One sample; not grounds for reversing a "
            f"risk control."
        )
    return GateAnalysis(
        horizon=horizon,
        by_regime=stats,
        variants=variants,
        gate_appears_inverted=inverted,
        note=note,
    )
