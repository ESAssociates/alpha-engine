"""Typed outputs of the scoring engine."""

from __future__ import annotations

from datetime import datetime
from enum import Enum

from pydantic import BaseModel, Field


class Regime(str, Enum):
    """Bitcoin market regime — the master context for all signals."""

    BULL = "bull"
    NEUTRAL = "neutral"
    BEAR = "bear"


class RegimeState(BaseModel):
    """Classified regime plus the evidence behind it (explainability)."""

    regime: Regime
    close: float
    sma_fast: float
    sma_slow: float
    as_of: datetime

    @property
    def description(self) -> str:
        return (
            f"{self.regime.value.upper()}: close {self.close:,.0f}, "
            f"fast SMA {self.sma_fast:,.0f}, slow SMA {self.sma_slow:,.0f}"
        )


class AssetScore(BaseModel):
    """One asset's full scoring breakdown for one scan."""

    symbol: str
    composite: float = Field(ge=0, le=100)
    factor_scores: dict[str, float]     # factor name -> 0-100 percentile
    factor_raw: dict[str, float]        # factor name -> raw value (evidence)
    rank: int = 0


class ScanResult(BaseModel):
    """Everything one universe scan produced."""

    as_of: datetime
    timeframe: str
    regime: RegimeState
    scores: list[AssetScore]            # sorted by composite, descending
    skipped: dict[str, str]             # symbol -> reason not scored
