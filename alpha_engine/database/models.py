"""SQLAlchemy ORM models for the market-data core.

Design notes:
- ``OHLCVBar`` uses a composite unique key (asset, timeframe, ts) so
  re-ingestion is idempotent via upsert.
- Timestamps are stored as timezone-aware UTC datetimes. All pipeline
  code must operate in UTC; conversion to local time is a display concern.
- ``IngestionRun`` is the audit trail: every pipeline run records what it
  fetched and what quality issues it found. Institutional research is
  reproducible research.
"""

from __future__ import annotations

from datetime import datetime

from sqlalchemy import (
    BigInteger,
    Boolean,
    DateTime,
    Float,
    ForeignKey,
    Index,
    Integer,
    String,
    Text,
    UniqueConstraint,
)
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column, relationship


class Base(DeclarativeBase):
    """Declarative base for all ORM models."""


class Asset(Base):
    """A tradeable asset in the research universe."""

    __tablename__ = "assets"

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    symbol: Mapped[str] = mapped_column(String(32), unique=True, index=True)  # e.g. "BTC"
    name: Mapped[str] = mapped_column(String(128), default="")
    coingecko_id: Mapped[str] = mapped_column(String(128), default="", index=True)
    exchange_symbol: Mapped[str] = mapped_column(String(64), default="")  # e.g. "BTC/USDT"
    market_cap_usd: Mapped[float] = mapped_column(Float, default=0.0)
    market_cap_rank: Mapped[int] = mapped_column(Integer, default=0)
    daily_volume_usd: Mapped[float] = mapped_column(Float, default=0.0)
    is_active: Mapped[bool] = mapped_column(Boolean, default=True)
    first_seen_at: Mapped[datetime] = mapped_column(DateTime(timezone=True))
    updated_at: Mapped[datetime] = mapped_column(DateTime(timezone=True))

    bars: Mapped[list[OHLCVBar]] = relationship(back_populates="asset")

    def __repr__(self) -> str:
        return f"<Asset {self.symbol} rank={self.market_cap_rank}>"


class OHLCVBar(Base):
    """A single OHLCV candle for an asset at a given timeframe."""

    __tablename__ = "ohlcv_bars"
    __table_args__ = (
        UniqueConstraint("asset_id", "timeframe", "ts", name="uq_ohlcv_asset_tf_ts"),
        Index("ix_ohlcv_asset_tf_ts", "asset_id", "timeframe", "ts"),
    )

    id: Mapped[int] = mapped_column(BigInteger().with_variant(Integer, "sqlite"), primary_key=True)
    asset_id: Mapped[int] = mapped_column(ForeignKey("assets.id"), index=True)
    timeframe: Mapped[str] = mapped_column(String(8))  # "1d", "4h", ...
    ts: Mapped[datetime] = mapped_column(DateTime(timezone=True))  # bar OPEN time, UTC
    open: Mapped[float] = mapped_column(Float)
    high: Mapped[float] = mapped_column(Float)
    low: Mapped[float] = mapped_column(Float)
    close: Mapped[float] = mapped_column(Float)
    volume: Mapped[float] = mapped_column(Float)

    asset: Mapped[Asset] = relationship(back_populates="bars")


class ScoreSnapshot(Base):
    """One asset's scoring result from one universe scan.

    The snapshot history is the raw material for the feedback loop:
    factor weights get re-estimated from how well past scores predicted
    subsequent returns.
    """

    __tablename__ = "score_snapshots"
    __table_args__ = (
        Index("ix_scores_asset_ts", "asset_id", "as_of"),
        Index("ix_scores_ts", "as_of"),
    )

    id: Mapped[int] = mapped_column(
        BigInteger().with_variant(Integer, "sqlite"), primary_key=True
    )
    asset_id: Mapped[int] = mapped_column(ForeignKey("assets.id"), index=True)
    as_of: Mapped[datetime] = mapped_column(DateTime(timezone=True))
    timeframe: Mapped[str] = mapped_column(String(8))
    composite: Mapped[float] = mapped_column(Float)
    rank: Mapped[int] = mapped_column(Integer)
    factor_scores_json: Mapped[str] = mapped_column(Text, default="{}")
    factor_raw_json: Mapped[str] = mapped_column(Text, default="{}")
    regime: Mapped[str] = mapped_column(String(16))


class PaperTrade(Base):
    """One simulated position in the paper-trading ledger.

    The ledger is the platform's verified live track record: every
    qualified signal opens a paper position, and its outcome is measured
    against the exact stop/target the signal declared.
    """

    __tablename__ = "paper_trades"
    __table_args__ = (
        Index("ix_paper_status", "status"),
        Index("ix_paper_asset_status", "asset_id", "status"),
        Index("ix_paper_opened_at", "opened_at"),
    )

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    asset_id: Mapped[int] = mapped_column(ForeignKey("assets.id"), index=True)
    # pending -> awaiting the next bar's open (no fill yet)
    # open    -> filled and being managed
    # closed  -> realized; counts toward performance statistics
    # expired -> never filled within max_pending_hours; excluded from stats
    # invalid -> broken geometry at fill time; excluded from stats
    status: Mapped[str] = mapped_column(String(8), default="pending")
    #: "long" or "short". The database default matters: every trade made
    #: before shorts existed was a long, and must stay one after an upgrade.
    side: Mapped[str] = mapped_column(String(8), default="long", server_default="long")

    opened_at: Mapped[datetime] = mapped_column(DateTime(timezone=True))
    #: When the trade began, if it began at a live price. Empty for a trade
    #: that waited for the next daily open, as all did until 31 December 2026.
    started_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)
    #: Price the trade was offered at: the live price, or the last daily
    #: close for a trade that waited for the next open. Kept for analysis of
    #: the gap between the offered and the achieved price.
    signal_price: Mapped[float] = mapped_column(Float, default=0.0)
    #: Actual fill price including slippage. Zero while pending.
    entry_price: Mapped[float] = mapped_column(Float)
    #: Round-trip costs charged to this trade, plus funding for a short.
    fees_usd: Mapped[float] = mapped_column(Float, default=0.0)
    stop_price: Mapped[float] = mapped_column(Float)
    target_price: Mapped[float] = mapped_column(Float)
    quantity: Mapped[float] = mapped_column(Float)
    size_usd: Mapped[float] = mapped_column(Float)
    regime_at_entry: Mapped[str] = mapped_column(String(16))
    composite_at_entry: Mapped[float] = mapped_column(Float)
    confidence: Mapped[float] = mapped_column(Float)
    reasoning: Mapped[str] = mapped_column(Text, default="")
    bars_held: Mapped[int] = mapped_column(Integer, default=0)

    closed_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)
    exit_price: Mapped[float | None] = mapped_column(Float, nullable=True)
    exit_reason: Mapped[str] = mapped_column(String(16), default="")
    pnl_usd: Mapped[float | None] = mapped_column(Float, nullable=True)


class NotificationState(Base):
    """What was last announced, so repeats can be suppressed.

    A channel that repeats identical content six times a day trains the
    reader to ignore it — at which point the one message that mattered
    is missed too. This table lets the notifier speak only on change.
    """

    __tablename__ = "notification_state"

    key: Mapped[str] = mapped_column(String(64), primary_key=True)
    value: Mapped[str] = mapped_column(Text, default="")
    updated_at: Mapped[datetime] = mapped_column(DateTime(timezone=True))


class IngestionRun(Base):
    """Audit record for one ingestion pipeline execution."""

    __tablename__ = "ingestion_runs"

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    started_at: Mapped[datetime] = mapped_column(DateTime(timezone=True))
    finished_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)
    status: Mapped[str] = mapped_column(String(16), default="running")  # running|success|failed
    assets_processed: Mapped[int] = mapped_column(Integer, default=0)
    bars_written: Mapped[int] = mapped_column(Integer, default=0)
    quality_issues: Mapped[int] = mapped_column(Integer, default=0)
    detail: Mapped[str] = mapped_column(Text, default="")


class SignalLog(Base):
    """Every qualified signal, taken or not, with the reason.

    Until this existed the record was one-sided. A signal that became a
    position was written to ``paper_trades`` and kept forever; a signal
    the risk gates declined was announced once on Telegram and then
    forgotten. That makes the ledger look like the whole story when it is
    only the half that got through.

    The declined half is the more informative half. It says what the
    gates are actually doing — how often concentration bites, how often
    the book is simply full — and none of that could be reviewed after
    the fact.

    Rows are append-only and never updated. ``taken`` records the
    decision at the moment it was made; the outcome lives in
    ``paper_trades`` and is joined on symbol and timestamp.
    """

    __tablename__ = "signal_log"
    __table_args__ = (
        Index("ix_signal_log_ts", "ts"),
        Index("ix_signal_log_symbol", "symbol"),
    )

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    ts: Mapped[datetime] = mapped_column(DateTime(timezone=True))
    symbol: Mapped[str] = mapped_column(String(32))
    side: Mapped[str] = mapped_column(String(8), default="long", server_default="long")
    #: False for watchlist entries — analysis, never candidates to trade.
    actionable: Mapped[bool] = mapped_column(Boolean, default=True)
    #: True if a paper position was opened from this signal.
    taken: Mapped[bool] = mapped_column(Boolean, default=False)
    #: Empty when taken; otherwise which gate refused and why.
    decline_reason: Mapped[str] = mapped_column(Text, default="")

    entry_price: Mapped[float] = mapped_column(Float, default=0.0)
    stop_price: Mapped[float] = mapped_column(Float, default=0.0)
    target_price: Mapped[float] = mapped_column(Float, default=0.0)
    risk_reward: Mapped[float] = mapped_column(Float, default=0.0)
    position_size_usd: Mapped[float] = mapped_column(Float, default=0.0)
    position_fraction: Mapped[float] = mapped_column(Float, default=0.0)
    expected_holding_bars: Mapped[int] = mapped_column(Integer, default=0)
    confidence: Mapped[float] = mapped_column(Float, default=0.0)
    composite_score: Mapped[float] = mapped_column(Float, default=0.0)
    regime: Mapped[str] = mapped_column(String(16), default="")
    #: The full explainability text, one reason per line.
    reasoning: Mapped[str] = mapped_column(Text, default="")
