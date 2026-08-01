"""Ingestion service with fully mocked providers — no network."""

from datetime import datetime, timedelta, timezone

from alpha_engine.database.models import OHLCVBar
from alpha_engine.market_data.base import ListingsProvider, OHLCVProvider
from alpha_engine.market_data.ingestion import IngestionService
from alpha_engine.market_data.schemas import Candle, CoinListing
from tests.conftest import make_candles


class FakeOHLCV(OHLCVProvider):
    """Serves a fixed synthetic series ending 'now'."""

    def __init__(self, n: int = 40) -> None:
        end = datetime.now(timezone.utc).replace(minute=0, second=0, microsecond=0)
        start = end - timedelta(days=n)
        self.candles = make_candles(n, start=start)

    def fetch_ohlcv(self, symbol: str, timeframe: str, since: datetime, limit: int) -> list[Candle]:
        return [c for c in self.candles if c.ts >= since][:limit]

    def list_symbols(self, quote_currencies) -> list[str]:
        quote = quote_currencies[0]
        return [f"BTC/{quote}", f"ETH/{quote}"]


class FakeListings(ListingsProvider):
    def top_coins(self, max_rank: int) -> list[CoinListing]:
        return [
            CoinListing(
                coingecko_id="bitcoin", symbol="BTC", name="Bitcoin",
                market_cap_usd=1e12, market_cap_rank=1, daily_volume_usd=2e10,
            ),
            CoinListing(
                coingecko_id="ethereum", symbol="ETH", name="Ethereum",
                market_cap_usd=4e11, market_cap_rank=2, daily_volume_usd=1e10,
            ),
            CoinListing(  # fails volume filter -> must be excluded
                coingecko_id="tinycoin", symbol="TINY", name="Tiny",
                market_cap_usd=2e8, market_cap_rank=250, daily_volume_usd=1e5,
            ),
        ]


def test_full_run_ingests_universe(session, params) -> None:
    # Backfill window must cover the whole 40-bar synthetic series so the
    # expected count is deterministic: 40 fetched - 1 forming = 39 per asset.
    params.market_data.backfill_days = {"1d": 100}
    service = IngestionService(FakeOHLCV(), FakeListings(), params=params)
    run = service.run(session)

    assert run.status == "success"
    assert run.assets_processed == 2  # TINY excluded
    # last (possibly forming) candle dropped -> 39 bars per asset
    assert session.query(OHLCVBar).count() == 2 * 39
    assert run.bars_written == 2 * 39


def test_second_run_is_incremental_and_idempotent(session, params) -> None:
    service = IngestionService(FakeOHLCV(), FakeListings(), params=params)
    service.run(session)
    before = session.query(OHLCVBar).count()
    run2 = service.run(session)
    assert run2.status == "success"
    assert session.query(OHLCVBar).count() == before  # no duplicates


def test_universe_deactivation(session, params) -> None:
    service = IngestionService(FakeOHLCV(), FakeListings(), params=params)
    service.run(session)

    class ShrunkListings(FakeListings):
        def top_coins(self, max_rank: int) -> list[CoinListing]:
            return super().top_coins(max_rank)[:1]  # only BTC remains

    service2 = IngestionService(FakeOHLCV(), ShrunkListings(), params=params)
    service2.sync_universe(session)
    from alpha_engine.database.repository import get_active_assets

    active = {a.symbol for a in get_active_assets(session)}
    assert active == {"BTC"}
