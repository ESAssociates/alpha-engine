"""Repositories: the only layer allowed to touch the ORM directly.

Pipeline code depends on these functions, never on raw sessions, which
keeps persistence swappable and testable.
"""

from __future__ import annotations

from collections.abc import Sequence
from datetime import datetime, timezone

from sqlalchemy import select
from sqlalchemy.dialects.postgresql import insert as pg_insert
from sqlalchemy.dialects.sqlite import insert as sqlite_insert
from sqlalchemy.orm import Session

from alpha_engine.database.models import Asset, OHLCVBar
from alpha_engine.market_data.schemas import Candle


def _utcnow() -> datetime:
    return datetime.now(timezone.utc)


def upsert_asset(
    session: Session,
    *,
    symbol: str,
    name: str = "",
    coingecko_id: str = "",
    exchange_symbol: str = "",
    market_cap_usd: float = 0.0,
    market_cap_rank: int = 0,
    daily_volume_usd: float = 0.0,
) -> Asset:
    """Insert or update an asset keyed by symbol. Returns the ORM row."""
    asset = session.scalar(select(Asset).where(Asset.symbol == symbol))
    now = _utcnow()
    if asset is None:
        asset = Asset(symbol=symbol, first_seen_at=now, updated_at=now)
        session.add(asset)
    asset.name = name or asset.name
    asset.coingecko_id = coingecko_id or asset.coingecko_id
    asset.exchange_symbol = exchange_symbol or asset.exchange_symbol
    asset.market_cap_usd = market_cap_usd
    asset.market_cap_rank = market_cap_rank
    asset.daily_volume_usd = daily_volume_usd
    asset.updated_at = now
    session.flush()
    return asset


def upsert_bars(
    session: Session,
    asset_id: int,
    timeframe: str,
    candles: Sequence[Candle],
    chunk_size: int = 5000,
) -> int:
    """Bulk-upsert OHLCV bars. Idempotent on (asset_id, timeframe, ts).

    Args:
        session: Active DB session.
        asset_id: FK of the asset the candles belong to.
        timeframe: e.g. "1d".
        candles: Validated candles to persist.
        chunk_size: Rows per INSERT statement.

    Returns:
        Number of rows submitted for writing.
    """
    if not candles:
        return 0

    dialect = session.get_bind().dialect.name
    insert_fn = pg_insert if dialect == "postgresql" else sqlite_insert

    rows = [
        {
            "asset_id": asset_id,
            "timeframe": timeframe,
            "ts": c.ts,
            "open": c.open,
            "high": c.high,
            "low": c.low,
            "close": c.close,
            "volume": c.volume,
        }
        for c in candles
    ]

    for start in range(0, len(rows), chunk_size):
        chunk = rows[start : start + chunk_size]
        stmt = insert_fn(OHLCVBar).values(chunk)
        stmt = stmt.on_conflict_do_update(
            index_elements=["asset_id", "timeframe", "ts"],
            set_={
                "open": stmt.excluded.open,
                "high": stmt.excluded.high,
                "low": stmt.excluded.low,
                "close": stmt.excluded.close,
                "volume": stmt.excluded.volume,
            },
        )
        session.execute(stmt)
    session.flush()
    return len(rows)


def latest_bar_ts(session: Session, asset_id: int, timeframe: str) -> datetime | None:
    """Return the newest stored bar timestamp for incremental fetching."""
    stmt = (
        select(OHLCVBar.ts)
        .where(OHLCVBar.asset_id == asset_id, OHLCVBar.timeframe == timeframe)
        .order_by(OHLCVBar.ts.desc())
        .limit(1)
    )
    ts = session.scalar(stmt)
    if ts is not None and ts.tzinfo is None:  # sqlite drops tzinfo
        ts = ts.replace(tzinfo=timezone.utc)
    return ts


def get_active_assets(session: Session) -> list[Asset]:
    """All assets currently in the research universe."""
    return list(session.scalars(select(Asset).where(Asset.is_active.is_(True))))
