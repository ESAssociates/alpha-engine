"""Load stored OHLCV bars into DataFrames for backtesting."""

from __future__ import annotations

import pandas as pd
from sqlalchemy import select
from sqlalchemy.orm import Session

from alpha_engine.database.models import Asset, OHLCVBar


def load_bars(session: Session, symbol: str, timeframe: str) -> pd.DataFrame:
    """Return all stored bars for ``symbol``/``timeframe``, oldest first.

    Raises:
        ValueError: If the asset is unknown or has no stored bars.
    """
    asset = session.scalar(select(Asset).where(Asset.symbol == symbol))
    if asset is None:
        raise ValueError(f"unknown asset '{symbol}' — run `alpha ingest` first")

    stmt = (
        select(OHLCVBar.ts, OHLCVBar.open, OHLCVBar.high, OHLCVBar.low,
               OHLCVBar.close, OHLCVBar.volume)
        .where(OHLCVBar.asset_id == asset.id, OHLCVBar.timeframe == timeframe)
        .order_by(OHLCVBar.ts)
    )
    df = pd.DataFrame(session.execute(stmt).all(),
                      columns=["ts", "open", "high", "low", "close", "volume"])
    if df.empty:
        raise ValueError(f"no {timeframe} bars stored for {symbol} — run `alpha ingest`")
    df["ts"] = pd.to_datetime(df["ts"], utc=True)
    return df
