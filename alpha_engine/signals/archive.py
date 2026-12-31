"""A copy of the paper-trade record that outlives any one machine.

The trade record is the only thing in this platform that cannot be
downloaded again. Prices can be fetched from the exchange a second time;
a ledger cannot. In November 2026 the database existed only in GitHub's
temporary cache. The schedule stopped, the cache was deleted a week
later, and every trade went with it. They were recovered by hand from a
run log, which would itself have expired in February.

This module gives the record a life outside the database:

- :func:`export_trades` writes every trade to a plain CSV.
- :func:`restore_trades` loads that same file into an empty ledger.
- :func:`backup_database` copies a live SQLite file safely.

Export and restore share one column list, so any backup ever sent out
can be loaded back with the same command.
"""

from __future__ import annotations

import csv
import gzip
import os
import shutil
import sqlite3
from contextlib import closing
from datetime import date, datetime, timezone
from pathlib import Path

from sqlalchemy import func, select
from sqlalchemy.orm import Session

from alpha_engine.core.logging import get_logger
from alpha_engine.core.side import Side
from alpha_engine.database.models import Asset, PaperTrade

log = get_logger(__name__)

_FLOATS = (
    "signal_price", "entry_price", "exit_price", "stop_price", "target_price",
    "quantity", "size_usd", "fees_usd", "pnl_usd", "composite_at_entry", "confidence",
)
_TIMES = ("opened_at", "started_at", "closed_at")
_NULLABLE = {"started_at", "closed_at", "exit_price", "pnl_usd"}

#: One row per trade. ``symbol`` replaces the database's internal asset id,
#: which means nothing in any other database.
TRADE_COLUMNS: tuple[str, ...] = (
    "symbol", "side", "status", "opened_at", "started_at", "closed_at",
    "signal_price", "entry_price", "exit_price", "stop_price", "target_price",
    "quantity", "size_usd", "fees_usd", "pnl_usd", "bars_held", "exit_reason",
    "regime_at_entry", "composite_at_entry", "confidence", "reasoning",
)

VALID_STATUSES = {"pending", "open", "closed", "expired", "invalid"}

#: Columns added after the first backups were sent out, and what their
#: absence means. A file saved before shorts existed holds only longs, and
#: one saved before live prices holds only trades that waited for an open.
_LATER_COLUMNS = {"side": Side.LONG.value, "started_at": ""}

_BACKUP_PREFIX = "alpha_engine-"
_BACKUP_SUFFIX = ".sqlite3.gz"


class LedgerNotEmptyError(ValueError):
    """Restoring would mix two histories, so it is refused."""


def _utc(value: datetime) -> datetime:
    """SQLite drops tzinfo; every stored time is UTC."""
    return value if value.tzinfo else value.replace(tzinfo=timezone.utc)


def export_trades(session: Session, path: Path) -> int:
    """Write every paper trade to ``path``. Returns the number of rows.

    Floats are written with ``repr`` so the file reproduces the database
    exactly. The run log printed four decimals, which was enough to read
    but turned a PEPE price of 0.00000495 into 0.0000.
    """
    symbols = {a.id: a.symbol for a in session.scalars(select(Asset))}
    trades = list(session.scalars(select(PaperTrade).order_by(PaperTrade.opened_at)))

    path.parent.mkdir(parents=True, exist_ok=True)
    partial = path.with_name(path.name + ".partial")
    with open(partial, "w", newline="", encoding="utf-8") as fh:
        writer = csv.writer(fh, lineterminator="\n")
        writer.writerow(TRADE_COLUMNS)
        for trade in trades:
            row: list[str] = []
            for column in TRADE_COLUMNS:
                if column == "symbol":
                    row.append(symbols[trade.asset_id])
                    continue
                value = getattr(trade, column)
                if value is None:
                    row.append("")
                elif column in _TIMES:
                    row.append(_utc(value).isoformat())
                elif column in _FLOATS:
                    row.append(repr(float(value)))
                else:
                    row.append(str(value))
            writer.writerow(row)
    # Rename last, so an interrupted export never replaces a good file
    # with half of one.
    os.replace(partial, path)
    return len(trades)


def _parse_row(raw: dict[str, str], line: int) -> tuple[str, dict[str, object]]:
    """Turn one CSV row into (symbol, PaperTrade fields), or explain why not."""
    symbol = (raw["symbol"] or "").strip().upper()
    if not symbol:
        raise ValueError(f"line {line}: missing symbol")
    if raw["status"] not in VALID_STATUSES:
        raise ValueError(f"line {line}: unknown status '{raw['status']}'")
    if raw["side"] not in {s.value for s in Side}:
        raise ValueError(f"line {line}: unknown side '{raw['side']}'")

    fields: dict[str, object] = {}
    for column in TRADE_COLUMNS[1:]:
        text = raw[column]
        if text == "" and column in _NULLABLE:
            fields[column] = None
        elif column in _TIMES:
            fields[column] = _utc(datetime.fromisoformat(text))
        elif column in _FLOATS:
            fields[column] = float(text)
        elif column == "bars_held":
            fields[column] = int(text)
        else:
            fields[column] = text
    return symbol, fields


def restore_trades(session: Session, path: Path) -> int:
    """Load an exported trade record into an EMPTY ledger.

    Returns the number of trades restored.

    Raises:
        LedgerNotEmptyError: If the ledger already holds trades. Merging
            two histories could double-count, so this never tries.
        ValueError: If the file is not a trade export or a row is broken.
            Nothing is written in that case: it is all rows or none.
    """
    existing = session.scalar(select(func.count()).select_from(PaperTrade)) or 0
    if existing:
        raise LedgerNotEmptyError(f"the ledger already has {existing} trades")

    with open(path, newline="", encoding="utf-8-sig") as fh:
        reader = csv.DictReader(fh)
        present = set(reader.fieldnames or [])
        missing = set(TRADE_COLUMNS) - present - set(_LATER_COLUMNS)
        if missing:
            raise ValueError(f"not a trade export: missing {', '.join(sorted(missing))}")
        absent = {c: v for c, v in _LATER_COLUMNS.items() if c not in present}
        rows = [_parse_row(raw | absent, line) for line, raw in enumerate(reader, start=2)]

    assets = {a.symbol: a for a in session.scalars(select(Asset))}
    now = datetime.now(timezone.utc)
    for symbol, fields in rows:
        asset = assets.get(symbol)
        if asset is None:
            # Inactive on purpose. Restoring an old trade must not put its
            # coin back on the buy list; the next universe sync decides that.
            asset = Asset(symbol=symbol, is_active=False, first_seen_at=now, updated_at=now)
            session.add(asset)
            session.flush()
            assets[symbol] = asset
        session.add(PaperTrade(asset_id=asset.id, **fields))
    session.commit()
    log.info("restored %d paper trades from %s", len(rows), path.name)
    return len(rows)


def sqlite_path(database_url: str) -> Path:
    """Path of the SQLite file behind ``database_url``.

    Raises:
        ValueError: For any other database, which needs its own backup tool.
    """
    prefix = "sqlite:///"
    if not database_url.startswith(prefix) or database_url.endswith(":memory:"):
        raise ValueError("backups are only supported for a SQLite file database")
    return Path(database_url[len(prefix):])


def backup_database(
    database_url: str, dest_dir: Path, keep: int, today: date | None = None
) -> Path:
    """Write today's compressed copy of the database and prune old ones.

    Uses SQLite's own online backup rather than copying the file, because
    a plain copy taken while a scan is writing can be corrupt.

    Args:
        database_url: The live database.
        dest_dir: Folder for backups, created if missing.
        keep: How many daily copies to retain.
        today: Override for tests.
    """
    if keep < 1:
        raise ValueError("keep must be at least 1")
    source = sqlite_path(database_url)
    if not source.exists():
        raise ValueError(f"no database at {source}")

    dest_dir.mkdir(parents=True, exist_ok=True)
    stamp = (today or datetime.now(timezone.utc).date()).isoformat()
    target = dest_dir / f"{_BACKUP_PREFIX}{stamp}{_BACKUP_SUFFIX}"
    copy = dest_dir / ".copy.partial"
    packed = dest_dir / ".packed.partial"
    try:
        with closing(sqlite3.connect(source)) as src, closing(sqlite3.connect(copy)) as dst:
            src.backup(dst)
        with open(copy, "rb") as raw, gzip.open(packed, "wb", compresslevel=6) as zipped:
            shutil.copyfileobj(raw, zipped)
        os.replace(packed, target)
    finally:
        copy.unlink(missing_ok=True)
        packed.unlink(missing_ok=True)

    # The date is in the name, so name order is age order.
    copies = sorted(dest_dir.glob(f"{_BACKUP_PREFIX}*{_BACKUP_SUFFIX}"))
    for old in copies[:-keep]:
        old.unlink()
    return target
