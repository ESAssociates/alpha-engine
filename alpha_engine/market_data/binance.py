"""Binance's spot and futures prices, read from its public addresses.

The model scans another exchange, because that is where its tested history
comes from. But the owner trades on Binance, and a recommendation has to be
given at the price he will see there, on a market he can really use.

Nothing here needs an account or a key. Spot and futures are read separately,
so one can fail without the other, and a failure is described in words that can
go straight into a message.
"""

from __future__ import annotations

from collections.abc import Callable
from datetime import datetime, timezone
from decimal import ROUND_CEILING, Decimal
from typing import Any, TypeVar

import httpx
from tenacity import retry, retry_if_exception_type, stop_after_attempt, wait_exponential

from alpha_engine.config import Parameters, get_parameters
from alpha_engine.core.exceptions import ProviderError
from alpha_engine.core.logging import get_logger
from alpha_engine.market_data.schemas import BinanceMarket, FuturesContract, Listing

log = get_logger(__name__)

_L = TypeVar("_L", bound=Listing)

_REFUSALS = {
    403: "it refuses this computer",
    418: "it has blocked this computer for asking too often",
    429: "it was asked too often",
    451: "it does not serve the place this computer is in",
}

_NONSENSE = "its answer made no sense"

# What unexpected contents can raise. One bad entry in a long list is left out.
_UNREADABLE = (KeyError, TypeError, ValueError, AttributeError, ArithmeticError)


class BinanceReader:
    """Reads both markets once per scan."""

    def __init__(
        self, params: Parameters | None = None, client: httpx.Client | None = None
    ) -> None:
        """Args:
        params: Configuration root.
        client: Replaces the internet connection in tests.
        """
        root = params or get_parameters()
        self._params = root.binance
        self._retry = root.market_data.retry
        self._client = client or httpx.Client(timeout=self._params.timeout_seconds)

    def read(self) -> BinanceMarket:
        """Everything that can be traded now. Never raises."""
        spot, spot_problem = self._attempt(self._read_spot)
        futures, futures_problem = self._attempt(self._read_futures)
        log.info(
            "Binance: %s spot coins, %s futures contracts",
            "no" if spot is None else len(spot), "no" if futures is None else len(futures),
        )
        return BinanceMarket(
            spot=spot, futures=futures,
            spot_problem=spot_problem, futures_problem=futures_problem,
        )

    # ------------------------------------------------------------------
    @staticmethod
    def _attempt(reader: Callable[[], dict[str, _L]]) -> tuple[dict[str, _L] | None, str]:
        """(what was read, "") or (None, why not)."""
        try:
            found = reader()
        except ProviderError as exc:
            log.warning("Binance could not be read: %s", exc)
            return None, str(exc)
        except _UNREADABLE as exc:
            log.warning("Binance sent something unexpected: %r", exc)
            return None, _NONSENSE
        # A real answer is never empty, so this one was not understood.
        return (found, "") if found else (None, _NONSENSE)

    def _read_spot(self) -> dict[str, Listing]:
        quote = self._params.quote
        found: dict[str, Listing] = {}
        rows = self._get(self._params.spot_url, "/api/v3/ticker/price", symbolStatus="TRADING")
        for row in rows:
            try:
                if not row["symbol"].endswith(quote):
                    continue
                coin, units = self._coin(row["symbol"].removesuffix(quote))
                listing = Listing(symbol=row["symbol"], units=units, price=float(row["price"]))
            except _UNREADABLE as exc:
                log.debug("Binance spot entry left out: %r", exc)
                continue
            self._keep(found, coin, listing)
        return found

    def _read_futures(self) -> dict[str, FuturesContract]:
        url = self._params.futures_url
        contracts = self._get(url, "/fapi/v1/exchangeInfo")["symbols"]
        hours = {
            row["symbol"]: float(row["fundingIntervalHours"])
            for row in self._get(url, "/fapi/v1/fundingInfo")
        }
        # Asked for last, because only the prices are out of date in seconds.
        prices = {row["symbol"]: row for row in self._get(url, "/fapi/v1/premiumIndex")}
        found: dict[str, FuturesContract] = {}
        for row in contracts:
            try:
                # Contracts on shares and metals have a contract type of their own.
                if (row["contractType"], row["status"], row["quoteAsset"]) != (
                    "PERPETUAL", "TRADING", self._params.quote,
                ):
                    continue
                symbol = row["symbol"]
                coin, units = self._coin(row["baseAsset"])
                contract = self._contract(
                    row, prices[symbol], units,
                    hours.get(symbol, self._params.default_funding_hours),
                )
            except _UNREADABLE as exc:
                log.debug("Binance futures entry left out: %r", exc)
                continue
            self._keep(found, coin, contract)
        return found

    # ------------------------------------------------------------------
    @staticmethod
    def _contract(
        row: dict[str, Any], price: dict[str, Any], units: int, funding_hours: float
    ) -> FuturesContract:
        """One contract from its description and its price."""

        def rule(key: str) -> Decimal:
            """The strictest value of one trading rule; some are listed twice."""
            return max(Decimal(f[key]) for f in row["filters"] if key in f)

        mark = Decimal(price["markPrice"])
        step = rule("stepSize")
        steps = max(rule("notional") / mark, rule("minQty")) / step
        smallest = steps.to_integral_value(ROUND_CEILING) * step * mark
        return FuturesContract(
            symbol=row["symbol"],
            units=units,
            price=float(mark),
            tick=rule("tickSize"),
            min_order_usd=float(smallest),
            funding_rate=float(price["lastFundingRate"]),
            funding_hours=funding_hours,
            ends_at=datetime.fromtimestamp(row["deliveryDate"] / 1000, tz=timezone.utc),
        )

    def _coin(self, name: str) -> tuple[str, int]:
        """("PEPE", 1000) for "1000PEPE", and ("ETH", 1) for "ETH"."""
        for prefix in sorted(self._params.unit_prefixes, key=len, reverse=True):
            if name.startswith(prefix) and len(name) > len(prefix):
                return name.removeprefix(prefix), self._params.unit_prefixes[prefix]
        return name, 1

    @staticmethod
    def _keep(found: dict[str, _L], coin: str, listing: _L) -> None:
        """If a coin is listed twice, keep the one with the simpler price."""
        if coin not in found or listing.units < found[coin].units:
            found[coin] = listing

    # ------------------------------------------------------------------
    def _get(self, url: str, path: str, **query: str) -> Any:
        """One public address, decoded. Raises ProviderError in plain words."""

        @retry(
            retry=retry_if_exception_type(httpx.TransportError),
            stop=stop_after_attempt(self._retry.max_attempts),
            wait=wait_exponential(
                multiplier=self._retry.backoff_base_seconds, max=self._retry.backoff_max_seconds
            ),
            reraise=True,
        )
        def _ask() -> httpx.Response:
            return self._client.get(f"{url}{path}", params=query)

        try:
            response = _ask()
            response.raise_for_status()
            return response.json()
        except httpx.TransportError as exc:
            log.warning("%s%s: %r", url, path, exc)
            raise ProviderError("it did not answer") from exc
        except httpx.HTTPStatusError as exc:
            code = exc.response.status_code
            why = _REFUSALS.get(code, "it had an error")
            raise ProviderError(f"{why} (code {code})") from exc
        except (httpx.RequestError, ValueError) as exc:
            raise ProviderError(_NONSENSE) from exc
