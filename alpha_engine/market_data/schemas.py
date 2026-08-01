"""Typed data-transfer objects for the market-data layer.

Providers return these; the DB layer consumes them. No raw dicts cross
module boundaries.
"""

from __future__ import annotations

from datetime import datetime
from enum import Enum

from pydantic import BaseModel, Field, field_validator


class Candle(BaseModel):
    """One OHLCV bar. ``ts`` is the bar OPEN time in UTC."""

    ts: datetime
    open: float = Field(gt=0)
    high: float = Field(gt=0)
    low: float = Field(gt=0)
    close: float = Field(gt=0)
    volume: float = Field(ge=0)

    @field_validator("ts")
    @classmethod
    def _require_utc(cls, v: datetime) -> datetime:
        if v.tzinfo is None:
            raise ValueError("Candle.ts must be timezone-aware (UTC)")
        return v


class CoinListing(BaseModel):
    """Market metadata for one coin from a listings provider (CoinGecko)."""

    coingecko_id: str
    symbol: str          # upper-case base symbol, e.g. "BTC"
    name: str
    market_cap_usd: float = Field(ge=0)
    market_cap_rank: int = Field(ge=0)
    daily_volume_usd: float = Field(ge=0)
    is_stablecoin: bool = False
    is_wrapped: bool = False
    listing_age_days: int | None = None  # None = unknown


class IssueSeverity(str, Enum):
    """How bad a data-quality finding is."""

    WARNING = "warning"   # usable, but flagged
    ERROR = "error"       # series should be excluded until fixed


class QualityIssue(BaseModel):
    """A single data-quality finding on a candle series."""

    code: str             # e.g. "GAP", "OUTLIER_RETURN", "OHLC_INVARIANT", "STALE"
    severity: IssueSeverity
    message: str
    ts: datetime | None = None
