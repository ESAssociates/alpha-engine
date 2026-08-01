"""Universe filters: each rule excludes exactly what it should."""

from alpha_engine.market_data.schemas import CoinListing
from alpha_engine.market_data.universe import (
    bases_from_symbols,
    filter_universe,
    resolve_pairs,
)


def listing(**kw) -> CoinListing:
    base = {
        "coingecko_id": "bitcoin",
        "symbol": "BTC",
        "name": "Bitcoin",
        "market_cap_usd": 1e12,
        "market_cap_rank": 1,
        "daily_volume_usd": 2e10,
        "is_stablecoin": False,
        "is_wrapped": False,
        "listing_age_days": 5000,
    }
    base.update(kw)
    return CoinListing(**base)


def test_passing_asset_kept(params) -> None:
    assert filter_universe([listing()], params.universe) == [listing()]


def test_low_mcap_excluded(params) -> None:
    assert filter_universe([listing(market_cap_usd=1e6)], params.universe) == []


def test_low_volume_excluded(params) -> None:
    assert filter_universe([listing(daily_volume_usd=1e5)], params.universe) == []


def test_stablecoin_excluded(params) -> None:
    assert filter_universe([listing(symbol="USDD", is_stablecoin=True)], params.universe) == []


def test_wrapped_excluded(params) -> None:
    assert filter_universe([listing(symbol="STETH", is_wrapped=True)], params.universe) == []


def test_blacklist_excluded(params) -> None:
    assert filter_universe([listing(symbol="WBTC")], params.universe) == []


def test_young_listing_excluded(params) -> None:
    assert filter_universe([listing(listing_age_days=10)], params.universe) == []


def test_unknown_age_tolerated(params) -> None:
    # Age unknown -> do not exclude (checked lazily later)
    assert len(filter_universe([listing(listing_age_days=None)], params.universe)) == 1


def test_rank_beyond_max_excluded(params) -> None:
    assert filter_universe([listing(market_cap_rank=301)], params.universe) == []


def test_not_tradeable_excluded(params) -> None:
    kept = filter_universe([listing()], params.universe, tradeable_bases={"ETH"})
    assert kept == []


def test_bases_from_symbols() -> None:
    assert bases_from_symbols(["BTC/USDT", "ETH/USDT", "BAD"]) == {"BTC", "ETH"}


def test_resolve_pairs_prefers_first_quote() -> None:
    pairs = resolve_pairs(["BTC/USDT", "BTC/USD", "ETH/USD"], ["USDT", "USD"])
    assert pairs == {"BTC": "BTC/USDT", "ETH": "ETH/USD"}


def test_resolve_pairs_usd_only_exchange() -> None:
    """Kraken-style listing: USD quotes must still yield a full universe."""
    pairs = resolve_pairs(["BTC/USD", "ETH/USD", "SOL/USD"], ["USDT", "USD"])
    assert set(pairs) == {"BTC", "ETH", "SOL"}
    assert all(p.endswith("/USD") for p in pairs.values())


def test_resolve_pairs_ignores_other_quotes() -> None:
    pairs = resolve_pairs(["BTC/EUR", "ETH/BTC", "SOL/USD"], ["USDT", "USD"])
    assert pairs == {"SOL": "SOL/USD"}
