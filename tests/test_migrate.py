"""Additive schema migration for databases that predate a model change."""

from __future__ import annotations

from sqlalchemy import create_engine, inspect, text

from alpha_engine.database.engine import init_db
from alpha_engine.database.migrate import ensure_columns
from alpha_engine.database.models import Base


def test_missing_column_is_added() -> None:
    """Simulates the live cache: an old table gains a new model column."""
    engine = create_engine("sqlite:///:memory:", future=True)
    Base.metadata.create_all(engine)
    with engine.begin() as conn:
        conn.execute(text("ALTER TABLE paper_trades DROP COLUMN fees_usd"))

    assert "fees_usd" not in {
        c["name"] for c in inspect(engine).get_columns("paper_trades")
    }
    added = ensure_columns(engine)

    assert "paper_trades.fees_usd" in added
    assert "fees_usd" in {
        c["name"] for c in inspect(engine).get_columns("paper_trades")
    }


def test_migration_is_idempotent() -> None:
    engine = create_engine("sqlite:///:memory:", future=True)
    Base.metadata.create_all(engine)
    assert ensure_columns(engine) == []
    assert ensure_columns(engine) == []


def test_init_db_runs_migration() -> None:
    engine = create_engine("sqlite:///:memory:", future=True)
    Base.metadata.create_all(engine)
    with engine.begin() as conn:
        conn.execute(text("ALTER TABLE paper_trades DROP COLUMN signal_price"))
    init_db(engine)
    assert "signal_price" in {
        c["name"] for c in inspect(engine).get_columns("paper_trades")
    }


def test_migration_never_drops_data() -> None:
    """Additive only: existing rows must survive untouched."""
    engine = create_engine("sqlite:///:memory:", future=True)
    Base.metadata.create_all(engine)
    with engine.begin() as conn:
        conn.execute(
            text(
                "INSERT INTO assets (symbol, name, coingecko_id, exchange_symbol,"
                " market_cap_usd, market_cap_rank, daily_volume_usd, is_active,"
                " first_seen_at, updated_at) VALUES"
                " ('BTC','Bitcoin','bitcoin','BTC/USD',1,1,1,1,"
                " '2026-01-01','2026-01-01')"
            )
        )
        conn.execute(text("ALTER TABLE paper_trades DROP COLUMN fees_usd"))

    ensure_columns(engine)
    with engine.begin() as conn:
        count = conn.execute(text("SELECT COUNT(*) FROM assets")).scalar()
    assert count == 1
