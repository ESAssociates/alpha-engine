"""Long and short arithmetic, in one place.

A short trade is a mirror image: it sells first and buys back later, so it
earns when the price FALLS. Every sign flips with it: the stop sits above
the entry, the target below, and slippage makes the sale cheaper and the
buy-back dearer.

Getting one of those signs wrong produces a ledger that looks healthy and
is nonsense. So the backtester, the paper ledger, the sizer and the reports
all call these functions, and none of them does the arithmetic itself.
"""

from __future__ import annotations

from datetime import datetime
from enum import Enum


class Side(str, Enum):
    """Direction of a trade."""

    LONG = "long"
    SHORT = "short"

    @property
    def sign(self) -> int:
        """+1 when a rising price earns money, -1 when a falling one does."""
        return 1 if self is Side.LONG else -1


def entry_fill(side: Side, price: float, slippage: float) -> float:
    """Price achieved when opening: longs pay up, shorts sell lower."""
    return price * (1 + side.sign * slippage)


def exit_fill(side: Side, price: float, slippage: float) -> float:
    """Price achieved when closing: longs sell lower, shorts buy back higher."""
    return price * (1 - side.sign * slippage)


def risk_per_unit(side: Side, entry: float, stop: float) -> float:
    """Loss per unit if the stop is hit. Zero or less means a broken setup."""
    return (entry - stop) * side.sign


def gross_pnl(side: Side, entry: float, exit_price: float, quantity: float) -> float:
    """Profit before fees and funding."""
    return (exit_price - entry) * quantity * side.sign


def stop_price(side: Side, entry: float, distance: float) -> float:
    """Stop at ``distance`` on the losing side of ``entry``."""
    return entry - side.sign * distance


def target_price(side: Side, entry: float, distance: float) -> float:
    """Target at ``distance`` on the winning side of ``entry``."""
    return entry + side.sign * distance


def stop_hit(side: Side, low: float, high: float, stop: float) -> bool:
    """Did this bar trade through the stop?"""
    return low <= stop if side is Side.LONG else high >= stop


def target_hit(side: Side, low: float, high: float, target: float) -> bool:
    """Did this bar trade through the target?"""
    return high >= target if side is Side.LONG else low <= target


def geometry_ok(side: Side, entry: float, stop: float, target: float) -> bool:
    """Stop on the losing side, target on the winning side, all above zero.

    A short on a very volatile coin can place its target below zero, which
    is a price that cannot exist, so positivity is part of the check.
    """
    if min(entry, stop, target) <= 0:
        return False
    return risk_per_unit(side, entry, stop) > 0 and gross_pnl(side, entry, target, 1.0) > 0


def funding_cost(
    side: Side,
    notional_usd: float,
    opened: datetime,
    closed: datetime,
    bps_per_day: float,
) -> float:
    """Cost of holding a futures short, in dollars.

    Longs here are spot purchases and pay nothing to hold. A short needs a
    futures contract, which charges or pays "funding" several times a day.
    It often pays shorts, but it can also cost them, most of all when a coin
    is falling hard and everyone is short. The model always assumes a cost.

    Every calendar day touched is charged in full.
    """
    if side is Side.LONG or bps_per_day <= 0:
        return 0.0
    days = max((closed.date() - opened.date()).days, 0) + 1
    return notional_usd * bps_per_day / 10_000.0 * days
