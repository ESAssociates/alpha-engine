"""CoinGecko listings provider (free tier compatible).

Used for universe construction: market caps, ranks, volumes. Stablecoin
and wrapped-asset detection uses CoinGecko category data when available
plus symbol heuristics as a fallback.
"""

from __future__ import annotations

import httpx
from tenacity import retry, retry_if_exception_type, stop_after_attempt, wait_exponential

from alpha_engine.config import get_parameters, get_settings
from alpha_engine.core.exceptions import ProviderError
from alpha_engine.core.logging import get_logger
from alpha_engine.market_data.base import ListingsProvider
from alpha_engine.market_data.schemas import CoinListing

log = get_logger(__name__)

_BASE_URL = "https://api.coingecko.com/api/v3"
_PER_PAGE = 250  # CoinGecko max page size

# Symbol-level heuristics; category data refines this when present.
_STABLE_HINTS = {"usdt", "usdc", "dai", "tusd", "fdusd", "usde", "usdd", "pyusd", "gusd", "frax"}
_WRAPPED_PREFIXES = ("w", "st", "cb", "r")
_WRAPPED_KNOWN = {"wbtc", "weth", "steth", "wsteth", "wbeth", "cbbtc", "cbeth", "reth"}


class CoinGeckoProvider(ListingsProvider):
    """Market listings via the CoinGecko REST API."""

    def __init__(self, api_key: str | None = None, timeout_seconds: float = 30.0) -> None:
        settings = get_settings()
        self._api_key = api_key if api_key is not None else settings.coingecko_api_key
        self._timeout = timeout_seconds
        self._retry = get_parameters().market_data.retry

    def _headers(self) -> dict[str, str]:
        headers = {"Accept": "application/json"}
        if self._api_key:
            headers["x-cg-demo-api-key"] = self._api_key
        return headers

    def top_coins(self, max_rank: int) -> list[CoinListing]:
        """Fetch top-N coins by market cap, paginating as needed."""
        retry_cfg = self._retry

        @retry(
            retry=retry_if_exception_type(httpx.TransportError),
            stop=stop_after_attempt(retry_cfg.max_attempts),
            wait=wait_exponential(
                multiplier=retry_cfg.backoff_base_seconds, max=retry_cfg.backoff_max_seconds
            ),
            reraise=True,
        )
        def _get(page: int) -> list[dict]:
            resp = httpx.get(
                f"{_BASE_URL}/coins/markets",
                params={
                    "vs_currency": "usd",
                    "order": "market_cap_desc",
                    "per_page": _PER_PAGE,
                    "page": page,
                    "sparkline": "false",
                },
                headers=self._headers(),
                timeout=self._timeout,
            )
            resp.raise_for_status()
            return resp.json()

        listings: list[CoinListing] = []
        pages = (max_rank + _PER_PAGE - 1) // _PER_PAGE
        try:
            for page in range(1, pages + 1):
                for raw in _get(page):
                    listings.append(self._parse(raw))
                    if len(listings) >= max_rank:
                        return listings
        except (httpx.TransportError, httpx.HTTPStatusError) as exc:
            raise ProviderError(f"CoinGecko top_coins failed: {exc}") from exc
        return listings

    @staticmethod
    def _parse(raw: dict) -> CoinListing:
        """Map a raw CoinGecko market row to a validated CoinListing."""
        symbol = str(raw.get("symbol", "")).lower()
        return CoinListing(
            coingecko_id=str(raw.get("id", "")),
            symbol=symbol.upper(),
            name=str(raw.get("name", "")),
            market_cap_usd=float(raw.get("market_cap") or 0.0),
            market_cap_rank=int(raw.get("market_cap_rank") or 0),
            daily_volume_usd=float(raw.get("total_volume") or 0.0),
            is_stablecoin=symbol in _STABLE_HINTS,
            is_wrapped=symbol in _WRAPPED_KNOWN,
            listing_age_days=None,  # requires per-coin endpoint; resolved lazily later
        )
