"""Position sizing and portfolio-level risk limits.

Sizing is risk-based, never conviction-based: the dollar risk of every
trade (entry -> stop) is the same configured fraction of capital. What
varies with the stop distance is the position SIZE, not the risk.
"""

from __future__ import annotations

from pydantic import BaseModel

from alpha_engine.config.settings import RiskParams
from alpha_engine.core.side import Side, risk_per_unit


class SizedPosition(BaseModel):
    """Output of the sizer for one candidate trade."""

    size_usd: float
    fraction: float
    quantity: float


def size_position(
    entry_price: float,
    stop_price: float,
    capital_usd: float,
    params: RiskParams,
    side: Side = Side.LONG,
) -> SizedPosition | None:
    """Compute position size from risk fraction and stop distance.

    Returns:
        SizedPosition, or None if the geometry is untradeable
        (stop on the wrong side of the entry, or on top of it).
    """
    per_unit_risk = risk_per_unit(side, entry_price, stop_price)
    if per_unit_risk <= 0 or entry_price <= 0:
        return None

    risk_budget = capital_usd * params.risk_per_trade_fraction
    qty_by_risk = risk_budget / per_unit_risk
    qty_by_cap = capital_usd * params.max_position_fraction / entry_price
    qty = min(qty_by_risk, qty_by_cap)
    size_usd = qty * entry_price
    return SizedPosition(
        size_usd=size_usd,
        fraction=size_usd / capital_usd,
        quantity=qty,
    )


def portfolio_capacity(
    open_positions: int,
    open_exposure_usd: float,
    capital_usd: float,
    params: RiskParams,
) -> tuple[bool, str]:
    """Check portfolio-level limits before opening another position.

    Returns:
        (allowed, reason_if_not).
    """
    if open_positions >= params.max_concurrent_positions:
        return False, f"max concurrent positions ({params.max_concurrent_positions}) reached"
    if open_exposure_usd / capital_usd >= params.max_total_exposure_fraction:
        return False, (
            f"total exposure {open_exposure_usd / capital_usd:.0%} >= "
            f"cap {params.max_total_exposure_fraction:.0%}"
        )
    return True, ""
