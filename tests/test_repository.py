"""Repository layer: upsert idempotency and incremental-fetch support."""

from datetime import timezone

from alpha_engine.database.models import OHLCVBar
from alpha_engine.database.repository import (
    get_active_assets,
    latest_bar_ts,
    upsert_asset,
    upsert_bars,
)
from tests.conftest import make_candles


def test_upsert_asset_insert_then_update(session) -> None:
    a1 = upsert_asset(session, symbol="BTC", name="Bitcoin", market_cap_rank=1)
    a2 = upsert_asset(session, symbol="BTC", name="Bitcoin", market_cap_rank=2)
    assert a1.id == a2.id
    assert a2.market_cap_rank == 2
    assert len(get_active_assets(session)) == 1


def test_upsert_bars_idempotent(session) -> None:
    asset = upsert_asset(session, symbol="BTC")
    candles = make_candles(10)
    upsert_bars(session, asset.id, "1d", candles)
    upsert_bars(session, asset.id, "1d", candles)  # re-ingest same data
    count = session.query(OHLCVBar).count()
    assert count == 10


def test_upsert_bars_updates_on_conflict(session) -> None:
    asset = upsert_asset(session, symbol="BTC")
    candles = make_candles(5)
    upsert_bars(session, asset.id, "1d", candles)
    revised = [c.model_copy(update={"close": c.close * 2}) for c in candles]
    upsert_bars(session, asset.id, "1d", revised)
    stored = session.query(OHLCVBar).order_by(OHLCVBar.ts).all()
    assert len(stored) == 5
    assert abs(stored[0].close - candles[0].close * 2) < 1e-9


def test_latest_bar_ts(session) -> None:
    asset = upsert_asset(session, symbol="BTC")
    assert latest_bar_ts(session, asset.id, "1d") is None
    candles = make_candles(7)
    upsert_bars(session, asset.id, "1d", candles)
    ts = latest_bar_ts(session, asset.id, "1d")
    assert ts is not None
    assert ts.astimezone(timezone.utc) == candles[-1].ts
