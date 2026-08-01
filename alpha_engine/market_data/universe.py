"""Universe construction.

The universe defines *what we are allowed to research*. Filtering out
illiquid, synthetic, and pegged assets before any factor computation is
the first risk-management decision of the whole platform.
"""

from __future__ import annotations

from collections.abc import Sequence

from alpha_engine.config.settings import UniverseParams
from alpha_engine.core.logging import get_logger
from alpha_engine.market_data.schemas import CoinListing

log = get_logger(__name__)


def filter_universe(
    listings: Sequence[CoinListing],
    params: UniverseParams,
    tradeable_bases: set[str] | None = None,
) -> list[CoinListing]:
    """Apply all inclusion filters to raw listings.

    Args:
        listings: Raw coin listings ordered by market cap.
        params: Filter thresholds from configuration.
        tradeable_bases: If provided, only keep coins whose base symbol is
            tradeable on the configured exchange (e.g. has a /USDT pair).

    Returns:
        Listings that pass ALL filters, preserving market-cap order.
    """
    blacklist = {s.upper() for s in params.blacklist}
    kept: list[CoinListing] = []
    for coin in listings:
        if coin.market_cap_rank == 0 or coin.market_cap_rank > params.max_rank:
            continue
        if coin.symbol.upper() in blacklist:
            continue
        if params.exclude_stablecoins and coin.is_stablecoin:
            continue
        if params.exclude_wrapped and coin.is_wrapped:
            continue
        if coin.market_cap_usd < params.min_market_cap_usd:
            continue
        if coin.daily_volume_usd < params.min_daily_volume_usd:
            continue
        # NOTE: listing age is NOT checked here. The listings endpoint does
        # not return it, so this filter silently passed everything. Age is
        # now enforced in the scoring engine from actual stored bar history
        # (see _listing_age_days), which is both free and more meaningful.
        if (
            coin.listing_age_days is not None
            and coin.listing_age_days < params.min_listing_age_days
        ):
            continue
        if tradeable_bases is not None and coin.symbol.upper() not in tradeable_bases:
            continue
        kept.append(coin)

    log.info("universe filter: %d in -> %d kept", len(listings), len(kept))
    return kept


def bases_from_symbols(symbols: Sequence[str]) -> set[str]:
    """Extract base assets from exchange symbols like 'BTC/USDT' -> {'BTC'}."""
    return {s.split("/")[0].upper() for s in symbols if "/" in s}


def resolve_pairs(
    symbols: Sequence[str], quote_currencies: Sequence[str]
) -> dict[str, str]:
    """Map each base asset to its best available exchange pair.

    Quotes are tried in configured order, so a USDT-dominant exchange
    (Binance) and a USD-dominant one (Kraken, Coinbase) both yield a
    full universe from the same configuration.

    Args:
        symbols: Exchange symbols, e.g. ["BTC/USDT", "ETH/USD"].
        quote_currencies: Preferred quotes, most preferred first.

    Returns:
        base symbol -> chosen pair, e.g. {"BTC": "BTC/USDT"}.
    """
    by_quote: dict[str, set[str]] = {q.upper(): set() for q in quote_currencies}
    for sym in symbols:
        if "/" not in sym:
            continue
        base, _, quote = sym.partition("/")
        quote = quote.upper()
        if quote in by_quote:
            by_quote[quote].add(base.upper())

    pairs: dict[str, str] = {}
    for quote in (q.upper() for q in quote_currencies):
        for base in by_quote[quote]:
            pairs.setdefault(base, f"{base}/{quote}")
    return pairs
