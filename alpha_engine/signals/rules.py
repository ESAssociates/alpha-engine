"""When does a coin qualify, and where do its stop and target go?

The live signal generator and the research backtest both use this module.
Two copies of the same rule drift apart, and then the backtest is testing
something the live model does not do.

The short rule is the buy rule turned over, using the buy rule's own limits:

    buy     the market is rising    score 70 or more     strong coins
    short   the market is falling   score 70 or more     weak coins

Turning over the SCORE needs one exception. A plain reversal says the best
coin to short is weak, unloved and hard to trade, because being easy to trade
counts in favour of a buy. But being easy to trade is just as useful to a
short: a thin coin can jump far past its stop. So the factors listed in
``shorts.shared_factors`` keep their direction and all others are reversed.
"""

from __future__ import annotations

from dataclasses import dataclass

from alpha_engine.config import Parameters
from alpha_engine.core.side import (
    Side,
    geometry_ok,
    stop_hit,
    stop_price,
    target_hit,
    target_price,
)
from alpha_engine.scoring.schemas import AssetScore
from alpha_engine.scoring.strategy_helpers import weighted_composite
from alpha_engine.signals.schemas import TradeSignal


@dataclass(frozen=True)
class EntryRule:
    """Which coins may open a trade in one direction."""

    side: Side
    top_n: int
    """How many coins may qualify in one scan, best first."""
    limits: dict[str, float]
    """Regime -> lowest score that qualifies. Above 100 means never."""
    tradeable_only: bool = False
    """Give places only to coins that pass the liquidity gate.

    Strong coins are nearly always easy to trade, so for buys it hardly
    matters. Weak coins usually are not: on two years of prices, nine in ten
    of the weakest five were too thin, and they took every place.
    """

    def allows(self, score: float, regime: str) -> bool:
        """Is this score high enough for this market?"""
        limit = self.limits.get(regime)
        return limit is not None and score >= limit

    def blocked_in(self, regime: str) -> bool:
        """True when no possible score could qualify in this regime."""
        limit = self.limits.get(regime)
        return limit is None or limit > 100


def entry_rule(params: Parameters, side: Side) -> EntryRule:
    """The configured rule for one direction."""
    if side is Side.LONG:
        return EntryRule(side, params.signals.top_n, dict(params.signals.min_composite))
    return EntryRule(
        side, params.shorts.top_n, dict(params.shorts.min_score), tradeable_only=True
    )


def turned_over(factor: str, params: Parameters) -> bool:
    """True when a LOW value of this factor is what makes a good short."""
    return factor not in params.shorts.shared_factors


def side_score(score: AssetScore, params: Parameters, side: Side) -> float:
    """How good a candidate this coin is, 0 to 100, for one direction."""
    if side is Side.LONG:
        return score.composite
    return weighted_composite(
        {
            name: 100.0 - value if turned_over(name, params) else value
            for name, value in score.factor_scores.items()
        },
        params.scoring.weights,
    )


def trade_levels(
    side: Side, price: float, atr: float, stop_atr_mult: float, risk_reward: float
) -> tuple[float, float] | None:
    """Stop and target for a trade opened at ``price``.

    Returns None when the result is not tradeable. For a long that means a
    stop at or below zero; for a short, a target at or below zero.
    """
    distance = stop_atr_mult * atr
    stop = stop_price(side, price, distance)
    target = target_price(side, price, distance * risk_reward)
    return (stop, target) if geometry_ok(side, price, stop, target) else None


def at_live_price(
    signal: TradeSignal, price: float | None
) -> tuple[TradeSignal | None, str]:
    """The same trade, offered at the price now.

    Coins are CHOSEN from finished days, because that is what was tested. But
    nobody can trade at a close from hours ago, so the entry must be the price
    now, with the stop and target the same distance away as before.

    Returns:
        (signal, "") or (None, why it cannot be offered).
    """
    if price is None:
        return None, "no live price right now"
    if stop_hit(signal.side, price, price, signal.stop_price):
        return None, "the price has already passed the stop"
    if target_hit(signal.side, price, price, signal.target_price):
        return None, "the price has already passed the target"
    moved = price - signal.entry_price
    stop, target = signal.stop_price + moved, signal.target_price + moved
    if not geometry_ok(signal.side, price, stop, target):
        return None, "the stop or target would be below zero"
    return (
        signal.model_copy(
            update={
                "entry_price": price,
                "stop_price": stop,
                "target_price": target,
                "chosen_at_close": signal.entry_price,
            }
        ),
        "",
    )
