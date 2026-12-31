"""Typed data-transfer objects for the market-data layer.

Providers return these; the DB layer consumes them. No raw dicts cross
module boundaries.
"""

from __future__ import annotations

from datetime import datetime
from decimal import Decimal
from enum import Enum

from pydantic import BaseModel, ConfigDict, Field, field_validator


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


class Listing(BaseModel):
    """One coin on one Binance market, at its price now."""

    model_config = ConfigDict(allow_inf_nan=False)

    symbol: str
    """Its name there, for example "ETHUSDT" or "1000PEPEUSDT"."""
    units: int = Field(default=1, ge=1)
    """Coins the price is for: 1,000 for "1000PEPEUSDT"."""
    price: float = Field(gt=0)


class FuturesContract(Listing):
    """A futures contract without an end date, so it can be held like a coin."""

    tick: Decimal = Field(gt=0)
    """Smallest step in its price. Orders at a price in between are refused."""
    min_order_usd: float = Field(gt=0)
    funding_rate: float
    """Paid by buyers to short sellers each time. Below zero, the other way."""
    funding_hours: float = Field(gt=0)
    ends_at: datetime
    """Far in the future, unless Binance is about to remove the contract."""


class BinanceMarket(BaseModel):
    """What Binance offered when it was last asked, by coin.

    None means that half could not be read, which is not the same as empty.
    """

    spot: dict[str, Listing] | None = None
    futures: dict[str, FuturesContract] | None = None
    spot_problem: str = ""
    futures_problem: str = ""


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
