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


# ---------------------------------------------------------------- live trades must stay priced


def _open_paper_trade(session, symbol: str, status: str = "open") -> None:
    from alpha_engine.database.models import PaperTrade
    from alpha_engine.database.repository import upsert_asset

    asset = upsert_asset(session, symbol=symbol, name=symbol)
    asset.is_active = False
    session.add(PaperTrade(
        asset_id=asset.id, status=status, opened_at=datetime.now(timezone.utc),
        signal_price=1.0, entry_price=1.0, stop_price=0.9, target_price=1.2,
        quantity=10.0, size_usd=10.0, regime_at_entry="bull",
        composite_at_entry=80.0, confidence=0.7,
    ))
    session.commit()


class ExchangeStillListsZro(FakeOHLCV):
    """ZRO fell out of the universe but still trades on the exchange."""

    def list_symbols(self, quote_currencies) -> list[str]:
        return [*super().list_symbols(quote_currencies), f"ZRO/{quote_currencies[0]}"]


def _bars_for(session, symbol: str) -> int:
    from alpha_engine.database.models import Asset

    return (
        session.query(OHLCVBar).join(Asset, Asset.id == OHLCVBar.asset_id)
        .filter(Asset.symbol == symbol).count()
    )


def test_a_coin_that_left_the_universe_is_still_priced_while_held(session, params) -> None:
    """A crash is exactly when a coin fails the size filter AND hits its stop.

    If pricing stopped there, the losing trade would stay open for ever and
    the record would quietly omit the worst losses.
    """
    from alpha_engine.database.models import Asset

    _open_paper_trade(session, "ZRO")
    run = IngestionService(ExchangeStillListsZro(), FakeListings(), params=params).run(session)

    assert run.status == "success"
    assert _bars_for(session, "ZRO") > 0
    # Priced, but not back on the buy list.
    assert session.query(Asset).filter_by(symbol="ZRO").one().is_active is False


def test_a_closed_trade_does_not_keep_a_dead_coin_alive(session, params) -> None:
    _open_paper_trade(session, "ZRO", status="closed")
    IngestionService(ExchangeStillListsZro(), FakeListings(), params=params).run(session)
    assert _bars_for(session, "ZRO") == 0


def test_a_held_coin_with_no_market_is_skipped_not_fatal(session, params) -> None:
    _open_paper_trade(session, "ZRO")                 # FakeOHLCV does not list ZRO
    run = IngestionService(FakeOHLCV(), FakeListings(), params=params).run(session)
    assert run.status == "success"
    assert run.assets_processed == 2


# ---------------------------------------------------------------- a dead exchange is not a success


class DeadExchange(FakeOHLCV):
    def fetch_ohlcv(self, symbol, timeframe, since, limit) -> list[Candle]:
        from alpha_engine.core.exceptions import ProviderError

        raise ProviderError("connection refused")


class HalfDeadExchange(FakeOHLCV):
    def fetch_ohlcv(self, symbol, timeframe, since, limit) -> list[Candle]:
        from alpha_engine.core.exceptions import ProviderError

        if symbol.startswith("ETH"):
            raise ProviderError("connection refused")
        return super().fetch_ohlcv(symbol, timeframe, since, limit)


def test_total_download_failure_is_reported_as_failure(session, params) -> None:
    """It used to say 'success' with zero bars, and the model traded on old prices."""
    run = IngestionService(DeadExchange(), FakeListings(), params=params).run(session)
    assert run.status == "failed"
    assert run.detail == "every price download failed"


def test_one_coin_failing_is_still_a_success(session, params) -> None:
    run = IngestionService(HalfDeadExchange(), FakeListings(), params=params).run(session)
    assert run.status == "success"
    assert run.quality_issues >= 1


# ---------------------------------------------------------------- today's unfinished candle


class LiveOHLCV(FakeOHLCV):
    """A real exchange: the last candle belongs to a period still going on."""

    def __init__(self, n: int = 40, step: timedelta = timedelta(days=1)) -> None:
        epoch = datetime(1970, 1, 1, tzinfo=timezone.utc)
        current = epoch + (datetime.now(timezone.utc) - epoch) // step * step
        self.candles = make_candles(n, start=current - step * (n - 1), step=step)


def test_todays_candle_is_kept_for_messages_but_never_stored(session, params) -> None:
    provider = LiveOHLCV()
    service = IngestionService(provider, FakeListings(), params=params)
    service.run(session)
    unfinished = provider.candles[-1]
    assert service.today == {"BTC": unfinished, "ETH": unfinished}
    stored = {bar.ts.replace(tzinfo=timezone.utc) for bar in session.query(OHLCVBar)}
    assert unfinished.ts not in stored
    assert provider.candles[-2].ts in stored


def test_a_finished_candle_is_never_called_today(session, params) -> None:
    """A thinly traded coin may have no candle for today yet."""
    service = IngestionService(FakeOHLCV(), FakeListings(), params=params)
    service.run(session)
    assert service.today == {}


def test_only_the_scored_timeframe_sets_todays_candle(session, params) -> None:
    """A four-hour candle opens at a different price from the day."""
    params.market_data.timeframes = ["4h"]
    params.market_data.backfill_days = {"4h": 100}
    provider = LiveOHLCV(step=timedelta(hours=4))
    service = IngestionService(provider, FakeListings(), params=params)
    assert service.run(session).bars_written > 0
    assert service.today == {}


def test_a_failed_download_leaves_no_old_price_behind(session, params) -> None:
    """Showing yesterday's quote as the price now would repeat the mistake."""
    from alpha_engine.core.exceptions import ProviderError

    provider = LiveOHLCV()
    service = IngestionService(provider, FakeListings(), params=params)
    service.run(session)
    assert service.today

    def broken(*args, **kwargs):
        raise ProviderError("exchange down")

    provider.fetch_ohlcv = broken
    assert service.run(session).status == "failed"
    assert service.today == {}


# ---------------------------------------------------------------- asking once more


def test_a_price_is_asked_for_again_before_it_is_used(session, params) -> None:
    """The first coin of a full download is minutes old by the end of it."""
    provider = LiveOHLCV()
    service = IngestionService(provider, FakeListings(), params=params)
    service.run(session)
    old = service.today["BTC"].close
    provider.candles[-1] = provider.candles[-1].model_copy(update={"close": old * 1.03})
    today = service.refresh_today(session, ["BTC"])
    assert today["BTC"].close == old * 1.03
    assert today["ETH"].close == old                      # not asked for, not touched


def test_a_coin_that_cannot_be_reached_keeps_its_last_price(session, params) -> None:
    from alpha_engine.core.exceptions import ProviderError

    provider = LiveOHLCV()
    service = IngestionService(provider, FakeListings(), params=params)
    service.run(session)
    before = dict(service.today)

    def broken(*args, **kwargs):
        raise ProviderError("timeout")

    provider.fetch_ohlcv = broken
    assert service.refresh_today(session, ["BTC", "UNKNOWN"]) == before
