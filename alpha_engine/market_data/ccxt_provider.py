"""CCXT-backed OHLCV provider.

Public OHLCV endpoints need no API keys. Rate limiting is enforced both
by ccxt's built-in throttle and our configured requests-per-minute cap.
"""

from __future__ import annotations

import time
from collections.abc import Sequence
from datetime import datetime, timezone

import ccxt
from tenacity import retry, retry_if_exception_type, stop_after_attempt, wait_exponential

from alpha_engine.config import get_parameters, get_settings
from alpha_engine.core.exceptions import ProviderError
from alpha_engine.core.logging import get_logger
from alpha_engine.market_data.base import OHLCVProvider
from alpha_engine.market_data.schemas import Candle

log = get_logger(__name__)

_RETRYABLE = (ccxt.NetworkError, ccxt.ExchangeNotAvailable, ccxt.RequestTimeout)


class CCXTProvider(OHLCVProvider):
    """OHLCV provider over any ccxt-supported exchange."""

    def __init__(self, exchange_id: str | None = None) -> None:
        """Create the provider.

        Args:
            exchange_id: ccxt exchange id (e.g. "binance"). Defaults to
                the ``EXCHANGE_ID`` environment setting.
        """
        settings = get_settings()
        params = get_parameters().market_data
        self._exchange_id = exchange_id or settings.exchange_id
        exchange_cls = getattr(ccxt, self._exchange_id)
        self._exchange = exchange_cls({"enableRateLimit": True})
        self._min_interval = 60.0 / params.requests_per_minute
        self._last_request = 0.0
        self._retry = params.retry

    # ------------------------------------------------------------------
    def _throttle(self) -> None:
        """Client-side throttle on top of ccxt's own rate limiter."""
        elapsed = time.monotonic() - self._last_request
        if elapsed < self._min_interval:
            time.sleep(self._min_interval - elapsed)
        self._last_request = time.monotonic()

    def fetch_ohlcv(
        self,
        symbol: str,
        timeframe: str,
        since: datetime,
        limit: int,
    ) -> list[Candle]:
        """Fetch candles, paginating until ``limit`` or now is reached."""
        retry_cfg = self._retry

        @retry(
            retry=retry_if_exception_type(_RETRYABLE),
            stop=stop_after_attempt(retry_cfg.max_attempts),
            wait=wait_exponential(
                multiplier=retry_cfg.backoff_base_seconds, max=retry_cfg.backoff_max_seconds
            ),
            reraise=True,
        )
        def _fetch(since_ms: int) -> list[list[float]]:
            self._throttle()
            return self._exchange.fetch_ohlcv(symbol, timeframe, since=since_ms, limit=limit)

        try:
            raw = _fetch(int(since.timestamp() * 1000))
        except _RETRYABLE as exc:
            raise ProviderError(f"{self._exchange_id} fetch_ohlcv({symbol}) failed: {exc}") from exc
        except ccxt.BaseError as exc:
            raise ProviderError(f"{self._exchange_id} fetch_ohlcv({symbol}) error: {exc}") from exc

        candles = [
            Candle(
                ts=datetime.fromtimestamp(row[0] / 1000, tz=timezone.utc),
                open=row[1],
                high=row[2],
                low=row[3],
                close=row[4],
                volume=row[5],
            )
            for row in raw
            if row[1] and row[2] and row[3] and row[4] is not None
        ]
        candles.sort(key=lambda c: c.ts)
        return candles

    def list_symbols(self, quote_currencies: Sequence[str]) -> list[str]:
        """All active spot symbols quoted in any accepted currency."""
        wanted = {q.upper() for q in quote_currencies}
        try:
            markets = self._exchange.load_markets()
        except ccxt.BaseError as exc:
            raise ProviderError(f"{self._exchange_id} load_markets failed: {exc}") from exc
        return sorted(
            m["symbol"]
            for m in markets.values()
            if m.get("spot")
            and m.get("active")
            and str(m.get("quote", "")).upper() in wanted
        )
