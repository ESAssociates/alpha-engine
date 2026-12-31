"""The trade record must survive the loss of the machine it was made on.

In November 2026 it did not: the database lived in a cache that was
deleted, and thirty trades had to be recovered from a log. These tests
hold the replacement to the standard that failure set. What comes back
must equal what went out, a restore must never merge or half-finish, and
a trade that was open when the record was saved must still be able to
close properly afterwards.
"""

from __future__ import annotations

import csv
import gzip
import sqlite3
from datetime import date, datetime, timedelta, timezone
from pathlib import Path

import pytest
from sqlalchemy import select

from alpha_engine.database.models import Asset, PaperTrade
from alpha_engine.database.repository import upsert_asset, upsert_bars
from alpha_engine.market_data.schemas import Candle
from alpha_engine.signals.archive import (
    TRADE_COLUMNS,
    LedgerNotEmptyError,
    backup_database,
    export_trades,
    restore_trades,
    sqlite_path,
)
from alpha_engine.signals.paper import PaperTrader
from tests.conftest import _fresh_factory

T0 = datetime(2026, 10, 30, 12, tzinfo=timezone.utc)
SEED = Path(__file__).resolve().parents[1] / "deploy" / "paper-trades-2026-11-05.csv"


def _trade(asset_id: int, **overrides) -> PaperTrade:
    fields: dict = {
        "status": "closed", "opened_at": T0, "closed_at": T0 + timedelta(days=3),
        "signal_price": 100.1, "entry_price": 100.05, "exit_price": 110.123456789,
        "stop_price": 95.0, "target_price": 110.15, "quantity": 1.5, "size_usd": 150.075,
        "fees_usd": 0.31, "pnl_usd": 14.8, "bars_held": 3, "exit_reason": "target",
        "regime_at_entry": "bull", "composite_at_entry": 81.5, "confidence": 0.7,
        "reasoning": 'Composite 81 (rank 1)\nmomentum "very strong", 93/100',
    }
    return PaperTrade(asset_id=asset_id, **(fields | overrides))


def _values(session) -> list[tuple]:
    """Every exported field of every trade, for whole-record comparison."""
    names = {a.id: a.symbol for a in session.scalars(select(Asset))}
    rows = []
    for t in session.scalars(select(PaperTrade).order_by(PaperTrade.id)):
        rows.append((names[t.asset_id], *(
            v.replace(tzinfo=None) if isinstance(v := getattr(t, c), datetime) else v
            for c in TRADE_COLUMNS[1:]
        )))
    return rows


# ---------------------------------------------------------------- round trip


def test_what_comes_back_equals_what_went_out(session, tmp_path) -> None:
    """Including a sub-cent coin, blanks, quotes and line breaks."""
    aaa, pepe = (upsert_asset(session, symbol=s, name=s) for s in ("AAA", "PEPE"))
    session.add_all([
        _trade(aaa.id),
        _trade(pepe.id, status="open", closed_at=None, exit_price=None, pnl_usd=None,
               exit_reason="", entry_price=4.9534755e-06, stop_price=3.8294755e-06,
               quantity=88_043_434.6433),
        _trade(aaa.id, status="pending", closed_at=None, exit_price=None, pnl_usd=None,
               exit_reason="", entry_price=0.0, quantity=0.0),
    ])
    session.commit()

    path = tmp_path / "record.csv"
    assert export_trades(session, path) == 3
    with _fresh_factory()() as other:
        assert restore_trades(other, path) == 3
        assert _values(other) == _values(session)


def test_a_short_comes_back_as_a_short(session, tmp_path) -> None:
    asset = upsert_asset(session, symbol="AAA", name="AAA")
    session.add_all([_trade(asset.id), _trade(asset.id, side="short", stop_price=105.0)])
    session.commit()
    path = tmp_path / "record.csv"
    export_trades(session, path)
    with _fresh_factory()() as other:
        restore_trades(other, path)
        assert [t.side for t in other.scalars(select(PaperTrade).order_by(PaperTrade.id))] == [
            "long", "short",
        ]


def test_a_backup_made_before_shorts_existed_still_restores_as_buys(session, tmp_path) -> None:
    """Copies already sitting in the Telegram chat have no ``side`` column."""
    asset = upsert_asset(session, symbol="AAA", name="AAA")
    session.add(_trade(asset.id))
    session.commit()
    path = tmp_path / "record.csv"
    export_trades(session, path)
    rows = list(csv.DictReader(path.open(encoding="utf-8")))
    old_columns = [c for c in TRADE_COLUMNS if c != "side"]
    with path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, old_columns, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)

    with _fresh_factory()() as other:
        assert restore_trades(other, path) == 1
        assert _values(other) == _values(session)
        assert other.scalars(select(PaperTrade)).one().side == "long"


def test_an_empty_ledger_round_trips(session, tmp_path) -> None:
    path = tmp_path / "record.csv"
    assert export_trades(session, path) == 0
    with _fresh_factory()() as other:
        assert restore_trades(other, path) == 0


# ---------------------------------------------------------------- refusing to do harm


def test_restore_refuses_a_ledger_that_already_has_trades(session, tmp_path) -> None:
    """Merging two histories would count trades twice."""
    asset = upsert_asset(session, symbol="AAA", name="AAA")
    session.add(_trade(asset.id))
    session.commit()
    path = tmp_path / "record.csv"
    export_trades(session, path)

    with pytest.raises(LedgerNotEmptyError, match="already has 1 trades"):
        restore_trades(session, path)
    assert len(_values(session)) == 1


@pytest.mark.parametrize(("column", "bad", "message"), [
    ("status", "maybe", "line 3: unknown status"),
    ("symbol", "", "line 3: missing symbol"),
    ("side", "up", "line 3: unknown side"),
    ("entry_price", "abc", "could not convert"),
])
def test_one_broken_row_restores_nothing(session, tmp_path, column, bad, message) -> None:
    """All rows or none: half a history looks complete and is not."""
    asset = upsert_asset(session, symbol="AAA", name="AAA")
    session.add_all([_trade(asset.id), _trade(asset.id)])
    session.commit()
    path = tmp_path / "record.csv"
    export_trades(session, path)
    rows = list(csv.DictReader(path.open(encoding="utf-8")))
    rows[1][column] = bad
    with path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, TRADE_COLUMNS)
        writer.writeheader()
        writer.writerows(rows)

    with _fresh_factory()() as other:
        with pytest.raises(ValueError, match=message):
            restore_trades(other, path)
        assert _values(other) == []


def test_restore_rejects_an_unrelated_file(session, tmp_path) -> None:
    path = tmp_path / "other.csv"
    path.write_text("Coin,Status\nBTC,open\n", encoding="utf-8")
    with pytest.raises(ValueError, match="not a trade export"):
        restore_trades(session, path)


def test_restored_coins_are_not_put_back_on_the_buy_list(session, tmp_path) -> None:
    asset = upsert_asset(session, symbol="GONE", name="GONE")
    session.add(_trade(asset.id))
    session.commit()
    path = tmp_path / "record.csv"
    export_trades(session, path)
    with _fresh_factory()() as other:
        restore_trades(other, path)
        assert other.scalar(select(Asset)).is_active is False


# ---------------------------------------------------------------- the real recovered record


def test_the_recovered_record_matches_the_last_published_totals(session) -> None:
    """Totals printed by the final GitHub run on 5 Nov 2026."""
    assert restore_trades(session, SEED) == 30
    stats = PaperTrader().ledger_stats(session)
    assert stats["closed"] == 24
    assert stats["open"] == 4
    assert stats["pending"] == 1
    assert stats["total_pnl_usd"] == pytest.approx(825.52, abs=0.005)
    assert stats["win_rate"] == pytest.approx(11 / 24)


def test_a_restored_open_trade_still_closes_at_its_stop(session, params) -> None:
    """The point of restoring open trades: the gap must not lose the outcome.

    Bars are real Kraken HYPE/USD days. The stop was hit on 5 Nov, hours
    after the last run ever looked.
    """
    restore_trades(session, SEED)
    hype = session.scalar(select(Asset).where(Asset.symbol == "HYPE"))
    days = [  # 31 Oct .. 6 Nov 2026: open, high, low, close
        (89.83, 90.04, 86.19, 87.88), (87.83, 88.58, 86.53, 87.78),
        (87.75, 88.88, 82.71, 83.95), (83.96, 87.79, 82.51, 85.02),
        (85.08, 88.82, 81.00, 83.73), (83.75, 84.84, 76.09, 76.55),
        (76.56, 79.36, 76.46, 78.44),
    ]
    start = datetime(2026, 10, 31, tzinfo=timezone.utc)
    upsert_bars(session, hype.id, params.scoring.timeframe, [
        Candle(ts=start + timedelta(days=i), open=o, high=h, low=lo, close=c, volume=1.0)
        for i, (o, h, lo, c) in enumerate(days)
    ])
    session.commit()

    closed = PaperTrader(params).update(session)
    trade = next(t for t in closed if t.asset_id == hype.id)
    assert trade.exit_reason == "stop"
    assert trade.closed_at.date() == date(2026, 11, 5)
    assert trade.pnl_usd == pytest.approx(-101.0, abs=0.5)


# ---------------------------------------------------------------- machine backups


def _live_database(path: Path) -> str:
    with sqlite3.connect(path) as con:
        con.execute("create table t (x integer)")
        con.execute("insert into t values (42)")
    return f"sqlite:///{path}"


def test_backup_is_a_readable_copy(tmp_path) -> None:
    url = _live_database(tmp_path / "live.sqlite3")
    made = backup_database(url, tmp_path / "backups", keep=3, today=date(2026, 12, 31))
    assert made.name == "alpha_engine-2026-12-31.sqlite3.gz"

    unpacked = tmp_path / "check.sqlite3"
    unpacked.write_bytes(gzip.decompress(made.read_bytes()))
    with sqlite3.connect(unpacked) as con:
        assert con.execute("select x from t").fetchone() == (42,)


def test_backup_keeps_only_the_newest_and_leaves_no_debris(tmp_path) -> None:
    url = _live_database(tmp_path / "live.sqlite3")
    folder = tmp_path / "backups"
    for day in range(1, 6):
        backup_database(url, folder, keep=2, today=date(2027, 1, day))
    backup_database(url, folder, keep=2, today=date(2027, 1, 5))      # same day again
    assert sorted(p.name for p in folder.iterdir()) == [
        "alpha_engine-2027-01-04.sqlite3.gz", "alpha_engine-2027-01-05.sqlite3.gz",
    ]


def test_backup_refuses_what_it_cannot_copy(tmp_path) -> None:
    with pytest.raises(ValueError, match="only supported for a SQLite"):
        sqlite_path("postgresql://user@host/db")
    with pytest.raises(ValueError, match="no database at"):
        backup_database(f"sqlite:///{tmp_path / 'missing.sqlite3'}", tmp_path, keep=1)
    with pytest.raises(ValueError, match="at least 1"):
        backup_database("sqlite:///x", tmp_path, keep=0)
