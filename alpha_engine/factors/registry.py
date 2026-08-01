"""Factor registry: the single place that knows which factors exist.

Phase 5's scoring engine iterates this registry; adding a factor to the
platform means adding a class and one line here.
"""

from __future__ import annotations

from alpha_engine.config.settings import FactorsParams
from alpha_engine.factors.base import Factor
from alpha_engine.factors.price_factors import (
    LiquidityFactor,
    MomentumFactor,
    TrendFactor,
    VolatilityFactor,
    VolumeFactor,
)


def build_factors(params: FactorsParams) -> list[Factor]:
    """Instantiate every registered factor from configuration."""
    return [
        TrendFactor(params.trend),
        MomentumFactor(params.momentum),
        VolumeFactor(params.volume),
        VolatilityFactor(params.volatility),
        LiquidityFactor(params.liquidity),
    ]
