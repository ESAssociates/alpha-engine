"""Provider abstractions.

Any data source — exchange, aggregator, on-chain API — implements one of
these interfaces. The rest of the platform depends only on the interface,
so adding Glassnode/CryptoQuant later means writing one new class, not
touching the pipeline.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Sequence
from datetime import datetime

from alpha_engine.market_data.schemas import Candle, CoinListing


class OHLCVProvider(ABC):
    """Source of candle data (exchanges via ccxt, etc.)."""

    @abstractmethod
    def fetch_ohlcv(
        self,
        symbol: str,
        timeframe: str,
        since: datetime,
        limit: int,
    ) -> list[Candle]:
        """Fetch candles for ``symbol`` starting at ``since`` (UTC).

        Implementations must return candles sorted ascending by timestamp
        and must raise ``ProviderError`` after exhausting retries.
        """

    @abstractmethod
    def list_symbols(self, quote_currencies: Sequence[str]) -> list[str]:
        """Return tradeable spot symbols quoted in any of ``quote_currencies``."""


class ListingsProvider(ABC):
    """Source of market metadata for universe construction."""

    @abstractmethod
    def top_coins(self, max_rank: int) -> list[CoinListing]:
        """Return the top ``max_rank`` coins by market capitalization."""
