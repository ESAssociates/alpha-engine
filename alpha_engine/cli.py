"""Command-line entry points.

    alpha init-db          create tables
    alpha sync-universe    refresh the asset universe only
    alpha ingest           full cycle: universe + OHLCV backfill/update
    alpha status           show latest ingestion runs
"""

from __future__ import annotations

import typer
from sqlalchemy import select

import alpha_engine.database.repository  # noqa: F401 — ensure models registered
from alpha_engine.core.logging import get_logger
from alpha_engine.database.engine import get_session_factory, init_db
from alpha_engine.database.models import IngestionRun

app = typer.Typer(help="Alpha Engine — crypto research platform CLI", no_args_is_help=True)
log = get_logger(__name__)


@app.command("init-db")
def cmd_init_db() -> None:
    """Create all database tables (idempotent)."""
    init_db()
    typer.echo("Database initialized.")


@app.command("sync-universe")
def cmd_sync_universe() -> None:
    """Refresh the research universe from CoinGecko + exchange listings."""
    from alpha_engine.market_data.ccxt_provider import CCXTProvider
    from alpha_engine.market_data.coingecko_provider import CoinGeckoProvider
    from alpha_engine.market_data.ingestion import IngestionService

    init_db()
    service = IngestionService(CCXTProvider(), CoinGeckoProvider())
    with get_session_factory()() as session:
        assets = service.sync_universe(session)
        session.commit()
    typer.echo(f"Universe synced: {len(assets)} active assets.")


@app.command("ingest")
def cmd_ingest() -> None:
    """Run a full ingestion cycle (universe + OHLCV)."""
    from alpha_engine.market_data.ccxt_provider import CCXTProvider
    from alpha_engine.market_data.coingecko_provider import CoinGeckoProvider
    from alpha_engine.market_data.ingestion import IngestionService

    init_db()
    service = IngestionService(CCXTProvider(), CoinGeckoProvider())
    with get_session_factory()() as session:
        run = service.run(session)
    typer.echo(
        f"Run {run.status}: {run.assets_processed} assets, "
        f"{run.bars_written} bars, {run.quality_issues} issues."
    )


@app.command("status")
def cmd_status(limit: int = typer.Option(5, help="Number of runs to show")) -> None:
    """Show the most recent ingestion runs."""
    init_db()
    with get_session_factory()() as session:
        runs = session.scalars(
            select(IngestionRun).order_by(IngestionRun.started_at.desc()).limit(limit)
        ).all()
    if not runs:
        typer.echo("No ingestion runs yet.")
        return
    for r in runs:
        typer.echo(
            f"[{r.started_at:%Y-%m-%d %H:%M}] {r.status:8s} "
            f"assets={r.assets_processed} bars={r.bars_written} issues={r.quality_issues}"
        )


if __name__ == "__main__":
    app()
