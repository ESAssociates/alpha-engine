"""Ingestion orchestrator: universe sync + OHLCV backfill/update.

Flow per run:
    1. Pull top-N listings (CoinGecko) and exchange symbols (ccxt).
    2. Filter to the research universe (config-driven).
    3. Upsert assets; deactivate assets that fell out of the universe.
    4. For each asset x timeframe: fetch new candles since the last
       stored bar (or configured backfill depth), validate quality,
       store clean data, log issues.
    5. Record an IngestionRun audit row.
"""

from __future__ import annotations

from collections.abc import Iterable
from datetime import datetime, timedelta, timezone

from sqlalchemy import select
from sqlalchemy.orm import Session

from alpha_engine.config import Parameters, get_parameters
from alpha_engine.core.exceptions import ProviderError
from alpha_engine.core.logging import get_logger
from alpha_engine.database.models import Asset, IngestionRun, PaperTrade
from alpha_engine.database.repository import latest_bar_ts, upsert_asset, upsert_bars
from alpha_engine.market_data.base import ListingsProvider, OHLCVProvider
from alpha_engine.market_data.quality import (
    TIMEFRAME_DELTAS,
    has_blocking_errors,
    validate_series,
)
from alpha_engine.market_data.schemas import Candle
from alpha_engine.market_data.universe import filter_universe, resolve_pairs

log = get_logger(__name__)


class IngestionService:
    """Coordinates providers, validation, and persistence."""

    def __init__(
        self,
        ohlcv_provider: OHLCVProvider,
        listings_provider: ListingsProvider,
        params: Parameters | None = None,
    ) -> None:
        self._ohlcv = ohlcv_provider
        self._listings = listings_provider
        self._params = params or get_parameters()
        #: Today's unfinished candle per coin, from the latest run. It says
        #: what a coin costs right now. It is never stored or scored, because
        #: everything about it except its opening price can still change.
        self.today: dict[str, Candle] = {}

    # ------------------------------------------------------------------
    def sync_universe(self, session: Session) -> list[Asset]:
        """Refresh the asset universe from listings + exchange symbols."""
        uni = self._params.universe
        listings = self._listings.top_coins(uni.max_rank)
        symbols = self._ohlcv.list_symbols(uni.quote_currencies)
        # base -> best available pair, honouring quote preference order
        pairs = resolve_pairs(symbols, uni.quote_currencies)
        kept = filter_universe(listings, uni, tradeable_bases=set(pairs))

        active_symbols: set[str] = set()
        assets: list[Asset] = []
        for coin in kept:
            asset = upsert_asset(
                session,
                symbol=coin.symbol,
                name=coin.name,
                coingecko_id=coin.coingecko_id,
                exchange_symbol=pairs[coin.symbol],
                market_cap_usd=coin.market_cap_usd,
                market_cap_rank=coin.market_cap_rank,
                daily_volume_usd=coin.daily_volume_usd,
            )
            asset.is_active = True
            active_symbols.add(coin.symbol)
            assets.append(asset)

        # Deactivate (never delete — history stays) assets out of universe.
        for asset in session.scalars(select(Asset).where(Asset.is_active.is_(True))):
            if asset.symbol not in active_symbols:
                asset.is_active = False
                log.info("deactivated %s (left universe)", asset.symbol)

        session.flush()
        for asset in self.held_outside_universe(session):
            asset.exchange_symbol = pairs.get(asset.symbol, asset.exchange_symbol)
        session.flush()
        return assets

    # ------------------------------------------------------------------
    def held_outside_universe(self, session: Session) -> list[Asset]:
        """Coins that left the universe while a paper trade is still live.

        They are never bought again, but they must keep receiving prices.
        Without that, a coin that collapses far enough to fail the size
        filters stops being priced just as its stop is hit. The trade then
        stays open for ever at an old price: the worst losers never reach
        the record, and each one occupies a position slot.
        """
        live = select(PaperTrade.asset_id).where(
            PaperTrade.status.in_(("pending", "open"))
        )
        return list(
            session.scalars(
                select(Asset).where(Asset.is_active.is_(False), Asset.id.in_(live))
            )
        )

    # ------------------------------------------------------------------
    def ingest_asset(self, session: Session, asset: Asset, timeframe: str) -> tuple[int, int]:
        """Fetch, validate, and store candles for one asset/timeframe.

        Returns:
            (bars_written, quality_issue_count)
        """
        md = self._params.market_data
        since = latest_bar_ts(session, asset.id, timeframe)
        if since is None:
            backfill = md.backfill_days.get(timeframe, 0)
            since = datetime.now(timezone.utc) - timedelta(days=backfill)

        candles = self._ohlcv.fetch_ohlcv(
            asset.exchange_symbol, timeframe, since=since, limit=md.fetch_limit
        )
        # Drop the (possibly still-forming) last candle: incomplete bars
        # must never enter the research database.
        if candles:
            self._remember_today(asset.symbol, candles[-1], timeframe)
            candles = candles[:-1]
        if not candles:
            return 0, 0

        issues = validate_series(candles, timeframe, self._params.data_quality)
        for issue in issues:
            log.warning("%s %s [%s] %s", asset.symbol, timeframe, issue.code, issue.message)
        if has_blocking_errors(issues):
            log.error("%s %s: blocking quality errors, series NOT stored", asset.symbol, timeframe)
            return 0, len(issues)

        written = upsert_bars(
            session,
            asset.id,
            timeframe,
            candles,
            chunk_size=self._params.database.upsert_chunk_size,
        )
        return written, len(issues)

    # ------------------------------------------------------------------
    def _remember_today(self, symbol: str, newest: Candle, timeframe: str) -> None:
        """Keep the newest candle if its day is still going on."""
        unfinished = newest.ts + TIMEFRAME_DELTAS[timeframe] > datetime.now(timezone.utc)
        if unfinished and timeframe == self._params.scoring.timeframe:
            self.today[symbol] = newest

    def refresh_today(self, session: Session, symbols: Iterable[str]) -> dict[str, Candle]:
        """Ask the exchange once more for these coins and return today's candles.

        A full download takes minutes, so its first prices are minutes old by
        the time a recommendation is written. This makes them seconds old. A
        coin that cannot be reached keeps the price from the download.
        """
        timeframe = self._params.scoring.timeframe
        since = datetime.now(timezone.utc) - TIMEFRAME_DELTAS[timeframe]
        wanted = select(Asset).where(Asset.symbol.in_(sorted(set(symbols))))
        for asset in session.scalars(wanted):
            try:
                candles = self._ohlcv.fetch_ohlcv(
                    asset.exchange_symbol, timeframe, since=since,
                    limit=self._params.market_data.fetch_limit,
                )
            except ProviderError as exc:
                log.warning("%s: live price not refreshed: %s", asset.symbol, exc)
                continue
            if candles:
                self._remember_today(asset.symbol, candles[-1], timeframe)
        return self.today

    # ------------------------------------------------------------------
    def run(self, session: Session) -> IngestionRun:
        """Execute a full ingestion cycle and record the audit row."""
        self.today = {}
        run = IngestionRun(started_at=datetime.now(timezone.utc))
        session.add(run)
        session.flush()

        total_bars = 0
        total_issues = 0
        processed = 0
        attempts = 0
        failures = 0
        try:
            assets = [*self.sync_universe(session), *self.held_outside_universe(session)]
            for asset in assets:
                if not asset.exchange_symbol:
                    log.warning(
                        "%s has a live paper trade but no market on this exchange; "
                        "it cannot be priced", asset.symbol,
                    )
                    continue
                for timeframe in self._params.market_data.timeframes:
                    attempts += 1
                    try:
                        written, issues = self.ingest_asset(session, asset, timeframe)
                        total_bars += written
                        total_issues += issues
                    except ProviderError as exc:
                        total_issues += 1
                        failures += 1
                        log.error("provider failure %s %s: %s", asset.symbol, timeframe, exc)
                processed += 1
                session.commit()  # commit per asset: partial progress survives crashes
            # One coin failing is normal. Every coin failing means the
            # exchange is unreachable, and calling that a success would let
            # the model trade on old prices without anyone noticing.
            if attempts and failures == attempts:
                run.status = "failed"
                run.detail = "every price download failed"
            else:
                run.status = "success"
        except Exception as exc:
            run.status = "failed"
            run.detail = str(exc)
            log.exception("ingestion run failed")
        finally:
            run.assets_processed = processed
            run.bars_written = total_bars
            run.quality_issues = total_issues
            run.finished_at = datetime.now(timezone.utc)
            session.commit()

        log.info(
            "ingestion %s: %d assets, %d bars, %d issues",
            run.status,
            processed,
            total_bars,
            total_issues,
        )
        return run
